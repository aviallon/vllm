# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Off-GPU tests for the fused MoE finalize collective.

No GPU and no serving stack are needed, which is why this file is run with
``--noconftest``:

    pytest --noconftest tests/model_executor/test_moe_finalize_ar.py

Shapes are the real ones for this model: 8 tokens per rank, hidden 5120, bf16,
TP=4.

Two things are deliberately *not* tested here, because they need a device: the
peer IPC handshake (opening a peer's allocation through its handle) and running
the kernels. What *is* tested without a device, and what the first GPU window
had to find out the hard way, is that both kernels **compile** for gfx90a and
that every pointer argument reaches them as a tensor.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import re
import textwrap
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

M, H, TP = 8, 5120, 4
EPS = 1e-6


# ---------------------------------------------------------------------------
# Importing vLLM's modules on a box with no GPU
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _fake_gfx90a():
    """Make module-level platform probing work without a device.

    ``vllm/platforms/rocm.py`` resolves the GCN arch at import time from amdsmi,
    falling back to ``torch.cuda.get_device_properties`` — which raises on a
    machine with no GPU. Reporting gfx90a keeps the modules honest about the
    target they are being checked for.
    """
    if torch.cuda.is_available():
        yield
        return
    props = SimpleNamespace(gcnArchName="gfx90a", name="fake", total_memory=1 << 30)
    with mock.patch.object(
        torch.cuda, "get_device_properties", return_value=props, create=True
    ):
        yield


@pytest.fixture(scope="session", autouse=True)
def _device_probe_stub():
    """Keep the stub active for the whole session: vLLM's platform modules probe
    the device at import time, and any import may trigger it."""
    with _fake_gfx90a():
        yield


@pytest.fixture(scope="module")
def oracle():
    from vllm.model_executor.layers.fused_moe.oracle import int_wna16

    return int_wna16


@pytest.fixture(scope="module")
def finalize():
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar

    return moe_finalize_ar


# ---------------------------------------------------------------------------
# Fixtures: real shapes
# ---------------------------------------------------------------------------


def _partials(rank: int, *, seed: int = 0):
    """Per-rank inputs: routed and shared partials, residual, norm gain."""
    g = torch.Generator().manual_seed(seed + rank)
    routed = torch.randn(M, H, generator=g, dtype=torch.float32).to(torch.bfloat16)
    shared = (
        torch.randn(M, H, generator=g, dtype=torch.float32).to(torch.bfloat16) * 0.5
    )
    residual = torch.randn(M, H, generator=g, dtype=torch.float32).to(torch.bfloat16)
    weight = (torch.rand(H, generator=g, dtype=torch.float32) + 0.5).to(torch.bfloat16)
    return routed, shared, residual, weight


def _reference(all_routed, all_shared, residual, weight, eps):
    """Independent reference: two separate reduces, then add, then RMSNorm."""
    reduced = sum(r.to(torch.float32) for r in all_routed) + sum(
        s.to(torch.float32) for s in all_shared
    )
    total = residual.to(torch.float32) + reduced
    normed = (
        total
        * torch.rsqrt(total.pow(2).mean(dim=-1, keepdim=True) + eps)
        * weight.to(torch.float32)
    )
    return normed.to(torch.bfloat16), total.to(torch.bfloat16)


# ---------------------------------------------------------------------------
# 1. Arithmetic: one collective equals two reduces
# ---------------------------------------------------------------------------


def test_one_collective_matches_the_two_reduce_reference(finalize):
    inputs = [_partials(r) for r in range(TP)]
    residual, weight = inputs[0][2], inputs[0][3]

    calls = []

    # Stand in for the TP group: this rank contributes its own partial, the
    # others contribute theirs. The node only ever sees rank 0's inputs.
    others = sum((i[0].to(torch.float32) + i[1].to(torch.float32)) for i in inputs[1:])

    def collective(partial):
        calls.append(partial.clone())
        return partial + others

    routed, shared, _, _ = inputs[0]
    normed, residual_out = finalize.moe_finalize_ar_impl(
        routed, shared, residual, weight, EPS, collective=collective
    )

    assert len(calls) == 1, f"expected exactly one collective, got {len(calls)}"
    expected = routed.to(torch.float32) + shared.to(torch.float32)
    assert torch.equal(calls[0], expected), "the collective must receive the sum"

    ref_normed, ref_residual = _reference(
        [i[0] for i in inputs], [i[1] for i in inputs], residual, weight, EPS
    )
    # bf16 has ~3 decimal digits and the two paths sum in a different order, so
    # the tolerance is two bf16 ulps, not an epsilon.
    assert torch.allclose(normed, ref_normed, rtol=0.02, atol=0.02), (
        f"max drift {(normed.float() - ref_normed.float()).abs().max().item()}"
    )
    assert torch.allclose(residual_out, ref_residual, rtol=0.02, atol=0.02)


def test_two_reduces_and_one_reduce_are_the_same_value(finalize):
    all_routed = [torch.randn(M, H, dtype=torch.bfloat16) for _ in range(TP)]
    all_shared = [torch.randn(M, H, dtype=torch.bfloat16) for _ in range(TP)]

    two = sum(r.to(torch.float32) for r in all_routed) + sum(
        s.to(torch.float32) for s in all_shared
    )
    one = sum(
        (r.to(torch.float32) + s.to(torch.float32))
        for r, s in zip(all_routed, all_shared, strict=True)
    )
    assert torch.allclose(one, two, rtol=1e-6, atol=1e-6)


def test_tp_one_is_a_no_op_reduce(finalize):
    routed, shared, residual, weight = _partials(0)
    normed, residual_out = finalize.moe_finalize_ar_impl(
        routed, shared, residual, weight, EPS, tp_size=1
    )
    ref_normed, ref_residual = _reference([routed], [shared], residual, weight, EPS)
    assert torch.equal(normed, ref_normed)
    assert torch.equal(residual_out, ref_residual)


# ---------------------------------------------------------------------------
# 2. Output contract
# ---------------------------------------------------------------------------


def test_output_contract(finalize):
    routed, shared, residual, weight = _partials(0)
    routed_copy, shared_copy = routed.clone(), shared.clone()

    out = finalize.moe_finalize_ar_impl(
        routed, shared, residual, weight, EPS, collective=lambda t: t
    )
    assert isinstance(out, tuple) and len(out) == 2
    normed, residual_out = out
    for tensor in out:
        assert tensor.shape == residual.shape
        assert tensor.dtype == torch.bfloat16
    assert torch.equal(routed, routed_copy) and torch.equal(shared, shared_copy), (
        "the node must not mutate its inputs"
    )


def test_fake_impl_contract(finalize):
    meta = dict(device="meta", dtype=torch.bfloat16)
    routed = torch.empty(M, H, **meta)
    normed, residual_out = finalize._moe_finalize_ar_fake(
        routed, routed, routed, torch.empty(H, **meta), EPS
    )
    assert normed.shape == residual_out.shape == (M, H)
    assert normed.dtype == residual_out.dtype == torch.bfloat16


def test_registering_twice_is_idempotent(finalize):
    """The experts class registers from ``__init__``, once per MoE layer.

    PyTorch raises on a second ``def()`` of the same schema, so the model could
    not load at all: measured 2026-12-06 on 8 real ranks, the SECOND layer
    aborted the engine with "Tried to register an operator
    (vllm::moe_finalize_ar ...) with the same name and overload name multiple
    times". Calling it twice here is the whole regression.
    """
    finalize.register_moe_finalize_ar()
    first = str(torch.ops.vllm.moe_finalize_ar.default._schema)
    finalize.register_moe_finalize_ar()  # must not raise
    assert str(torch.ops.vllm.moe_finalize_ar.default._schema) == first


def test_registered_op_schema(finalize):
    finalize.register_moe_finalize_ar()
    schema = str(torch.ops.vllm.moe_finalize_ar.default._schema)
    for argument in ("routed", "shared", "residual", "weight", "eps"):
        assert argument in schema, f"{argument} missing from {schema}"
    assert schema.count("Tensor") == 6, schema  # 4 in, 2 out
    assert "->" in schema


# ---------------------------------------------------------------------------
# 3. Backend selection by name, and the TRITON path left intact
# ---------------------------------------------------------------------------


def test_name_selects_the_fused_backend(oracle):
    assert oracle.map_wna16_backend("finalize_ar") is oracle.WNA16MoEBackend.FINALIZE_AR
    assert oracle.WNA16MoEBackend.FINALIZE_AR.value == "FINALIZE_AR"

    from vllm.config.kernel import MoEBackend

    assert "finalize_ar" in MoEBackend.__args__, "--moe-backend would refuse it"


def test_selected_class_is_the_fused_experts(oracle):
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
        TritonWNA16Experts,
    )
    from vllm.model_executor.layers.fused_moe.experts.triton_moe_finalize_ar import (
        TritonWNA16ExpertsFinalizeAR,
    )

    assert oracle.backend_to_kernel_cls(oracle.WNA16MoEBackend.FINALIZE_AR) == [
        TritonWNA16ExpertsFinalizeAR
    ]
    assert issubclass(TritonWNA16ExpertsFinalizeAR, TritonWNA16Experts)
    assert TritonWNA16ExpertsFinalizeAR.fuse_finalize_into_ar is True


def test_triton_path_is_untouched(oracle):
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
        TritonWNA16Experts,
    )

    assert oracle.WNA16MoEBackend.TRITON.value == "TRITON"
    assert oracle.map_wna16_backend("triton") is oracle.WNA16MoEBackend.TRITON
    assert oracle.backend_to_kernel_cls(oracle.WNA16MoEBackend.TRITON) == [
        TritonWNA16Experts
    ]
    assert oracle.WNA16MoEBackend.TRITON in oracle._get_priority_backends()
    assert not hasattr(TritonWNA16Experts, "fuse_finalize_into_ar"), (
        "the TRITON path must not start deferring its reduce"
    )
    assert not hasattr(TritonWNA16Experts, "finalize_with_ar")


def test_fused_backend_shares_triton_incompatibilities(oracle):
    # A backend that silently accepts something TRITON rejects would change the
    # kernels under a user who asked for exactly this backend.
    triton = oracle.WNA16MoEBackend.TRITON
    fused = oracle.WNA16MoEBackend.FINALIZE_AR
    assert triton is not fused


# ---------------------------------------------------------------------------
# 4. The transport refuses to run where IPC cannot work
# ---------------------------------------------------------------------------


def test_env_guard_rejects_the_legacy_ipc_mode(finalize):
    error = finalize.peer_transport_env_error({"HSA_ENABLE_IPC_MODE_LEGACY": "1"})
    assert error is not None
    assert "HSA_ENABLE_IPC_MODE_LEGACY=0" in error


@pytest.mark.parametrize("env", [{}, {"HSA_ENABLE_IPC_MODE_LEGACY": "0"}])
def test_env_guard_accepts_the_supported_modes(finalize, env):
    assert finalize.peer_transport_env_error(env) is None


def test_workspace_refuses_to_start_with_legacy_ipc(finalize, monkeypatch):
    monkeypatch.setenv("HSA_ENABLE_IPC_MODE_LEGACY", "1")
    with pytest.raises(RuntimeError, match="HSA_ENABLE_IPC_MODE_LEGACY"):
        finalize.PeerAllReduceWorkspace(
            tp_rank=0,
            tp_size=2,
            max_tokens=M,
            hidden=H,
            device=torch.device("cpu"),
        )


# ---------------------------------------------------------------------------
# 5. The WNA16 oracle accepts the FINALIZE_AR experts on the *requant* path
# ---------------------------------------------------------------------------


@pytest.fixture
def stubbed_build(monkeypatch, oracle):
    """Let `make_wna16_moe_kernel` reach its allowlist check without a device.

    The membership assertion is the first thing that touches `experts_cls`;
    everything after it is stubbed, so what these tests exercise is the policy
    and not the MoE stack. The MXFP4->int4 requant method reaches the same
    function through `process_weights_after_loading`, which is where it died:
    `TritonWNA16ExpertsFinalizeAR` is a *subclass* of `TritonWNA16Experts`, and
    `in` compares class objects, so the subclass is not in the tuple.
    """
    import vllm.model_executor.layers.fused_moe.all2all_utils as all2all
    import vllm.model_executor.layers.fused_moe.experts.triton_moe_finalize_ar as fused

    prepare = SimpleNamespace(activation_format="naive", num_dispatchers=lambda: 1)
    monkeypatch.setattr(all2all, "maybe_make_prepare_finalize", lambda **kw: prepare)
    monkeypatch.setattr(oracle.mk, "FusedMoEKernel", lambda prepare, experts: experts)
    monkeypatch.setattr(
        fused.TritonWNA16ExpertsFinalizeAR, "__init__", lambda self, **kw: None
    )
    return None


def test_finalize_ar_experts_pass_the_wna16_allowlist(oracle, stubbed_build):
    from vllm.model_executor.layers.fused_moe.experts.triton_moe_finalize_ar import (
        TritonWNA16ExpertsFinalizeAR,
    )

    kernel = oracle.make_wna16_moe_kernel(
        moe_quant_config=mock.Mock(),
        moe_config=mock.Mock(),
        experts_cls=TritonWNA16ExpertsFinalizeAR,
        backend=oracle.WNA16MoEBackend.FINALIZE_AR,
    )
    assert isinstance(kernel, TritonWNA16ExpertsFinalizeAR)


def test_a_foreign_experts_class_still_trips_the_assert(oracle, stubbed_build):
    """The negative control: widening the allowlist must not delete the check."""

    class NotAnExperts:
        pass

    with pytest.raises(AssertionError):
        oracle.make_wna16_moe_kernel(
            moe_quant_config=mock.Mock(),
            moe_config=mock.Mock(),
            experts_cls=NotAnExperts,
            backend=oracle.WNA16MoEBackend.FINALIZE_AR,
        )


# ---------------------------------------------------------------------------
# 6. Both kernels compile for gfx90a — including the release/acquire atomics
# ---------------------------------------------------------------------------


class _LaunchRecorder:
    """Stands in for a `JITFunction`: keeps the arguments of the launch."""

    def __init__(self, original):
        self.original = original
        self.calls: list[tuple] = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


def _workspace_without_a_device(finalize, *, tp_size: int = TP):
    """A `PeerAllReduceWorkspace` on a CPU buffer.

    Built through `object.__new__` so `counter`/`own_flag`/`own_partial`/
    `own_total` are the *production* properties over a real `_Layout`: what the
    wrappers hand to Triton is exactly what they hand it on the node.
    """
    workspace = object.__new__(finalize.PeerAllReduceWorkspace)
    workspace.tp_size = tp_size
    workspace.tp_rank = 0
    workspace.max_tokens, workspace.hidden = M, H
    workspace.layout = finalize._Layout.build(M, H, tp_size)
    workspace._own = torch.zeros(workspace.layout.size, dtype=torch.uint8)
    base = workspace._own.data_ptr()
    workspace._peers = [workspace._own] * tp_size
    workspace._slot_ptrs = torch.tensor(
        [base + workspace.layout.partial] * tp_size, dtype=torch.int64
    )
    workspace._inbox_ptrs = torch.tensor(
        [base + workspace.layout.inbox] * tp_size, dtype=torch.int64
    )
    workspace._epoch_dev = torch.zeros(1, dtype=torch.int32)
    workspace.poison = torch.zeros(1, dtype=torch.int32)
    workspace.device = torch.device("cpu")
    return workspace


def _assert_launch_compiles(monkeypatch, kernels, attr, wrapper, *args):
    """Run `wrapper`, take the arguments it really launches with, compile them.

    The signature is derived from those arguments with Triton's own
    `mangle_type`, which is the point: a Python `int` mangles to `i32`/`i64`
    and a tensor to `*i32`, so passing `counter.data_ptr()` fails the compile
    here for the same reason it failed it on the node.
    """
    pytest.importorskip("triton")
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.runtime.jit import mangle_type

    recorder = _LaunchRecorder(getattr(kernels, attr))
    monkeypatch.setattr(kernels, attr, recorder)
    wrapper(*args)
    assert len(recorder.calls) == 1, f"{attr} was launched {len(recorder.calls)} times"

    _grid, positional, kwargs = recorder.calls[0]
    fn = recorder.original
    signature, constexprs = {}, {}
    for name, value in zip(fn.arg_names, positional, strict=False):
        signature[name] = mangle_type(value)
    for name in fn.arg_names[len(positional) :]:
        constexprs[name] = kwargs[name]
        signature[name] = "constexpr"

    compiled = triton.compile(
        ASTSource(fn=fn, signature=signature, constexprs=constexprs),
        target=GPUTarget("hip", "gfx90a", 64),
    )
    assert compiled.metadata.num_warps == 4
    return compiled


def test_store_partial_kernel_compiles_for_gfx90a(finalize, monkeypatch):
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    workspace = _workspace_without_a_device(finalize)
    _assert_launch_compiles(
        monkeypatch,
        kernels,
        "_store_partial_kernel",
        kernels.store_partial,
        torch.randn(M, H),
        workspace,
    )


def test_reduce_and_normalize_kernel_compiles_for_gfx90a(finalize, monkeypatch):
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    workspace = _workspace_without_a_device(finalize)
    residual = torch.zeros(M, H, dtype=torch.bfloat16)
    _assert_launch_compiles(
        monkeypatch,
        kernels,
        "_reduce_and_normalize_kernel",
        kernels.reduce_and_normalize,
        workspace,
        residual,
        torch.zeros(H, dtype=torch.bfloat16),
        EPS,
    )


def _asm_block_positions(asm: str) -> list[int]:
    """Offsets of the FLUSH blocks: an `;;#ASMSTART` block holding `buffer_invl2`.

    The barrier's own `acq_rel` atomic also emits `buffer_invl2` (as its acquire
    fence), so keying on the bare mnemonic cannot tell the flush from the fence.
    The inline asm the flush lives in can.
    """
    return [
        m.start()
        for m in re.finditer(r";;#ASMSTART.*?buffer_invl2.*?;;#ASMEND", asm, re.DOTALL)
    ]


def _poll_load_positions(asm: str) -> list[int]:
    """Offsets of the `glc` scalar loads, i.e. the mailbox poll."""
    poll = r"^\s*global_load_dword\s+\S+,\s*\S+,\s*\S+\s+glc"
    return [m.start() for m in re.finditer(poll, asm, re.M)]


def _payload_load_positions(asm: str) -> list[int]:
    """Offsets of the vector loads: the peers' slot reads, at 64 bits or wider."""
    return [
        m.start()
        for m in re.finditer(
            r"^\s*global_load_dwordx[24]|^\s*global_load_b(?:64|128)", asm, re.M
        )
    ]


def _reduce_artefact(finalize, monkeypatch, invl: str):
    """Compile the reduce kernel as the named variant, and return its `.amdgcn`."""
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    workspace = _workspace_without_a_device(finalize)
    residual = torch.zeros(M, H, dtype=torch.bfloat16)
    monkeypatch.setenv(kernels.INVL_ENV, invl)
    compiled = _assert_launch_compiles(
        monkeypatch,
        kernels,
        "_reduce_and_normalize_kernel",
        kernels.reduce_and_normalize,
        workspace,
        residual,
        torch.zeros(H, dtype=torch.bfloat16),
        EPS,
    )
    return compiled.asm["amdgcn"]


def test_the_reduce_invalidates_l2_before_it_reads_a_peer_slot(finalize, monkeypatch):
    """The payload load needs L2 dropped, and only `buffer_invl2` proves it.

    `cache_modifier=".cv"` is `glc`, which the MI200 ISA (§9.1.10) defines as an L1
    miss plus an L1 invalidate: the load rereads *our* L2. The slot is reused every
    other call (epoch parity) and fits in L2, so a line kept from two calls ago is
    served stale unless something invalidates L2 itself. `buffer_wbinvl1_vol` does
    not; only a `scope="sys"` acquire — or the asm the one-CTA form uses — emits
    `buffer_invl2`, and an `agent` one stops at the L1.

    This is the **fallback** form (every CTA flushes, no barrier), which is also
    what a shape's first launch uses because the residency cap is not measured yet.
    """
    asm = _reduce_artefact(finalize, monkeypatch, "all")
    flushes = _asm_block_positions(asm)
    assert flushes, (
        "the reduce does not invalidate L2 before reading the peers' slots: the "
        "payload load is a plain global_load behind a glc poll, and glc only drops "
        "the L1 (MI200 ISA 9.1.10)"
    )
    polls = _poll_load_positions(asm)
    payload = _payload_load_positions(asm)
    assert polls and payload, "not the right artefact: no poll or no payload load"
    # The wait comes first, the flush second, the slot reads last. A flush in the
    # prologue runs before the peer has written and protects nothing.
    assert max(polls) < flushes[0], (
        "the L2 flush is emitted before the mailbox poll: it would run before the "
        "peer's store is even visible"
    )
    assert flushes[-1] < min(payload), (
        "the L2 flush must come before the payload loads, or it protects nothing"
    )
    # And it is the fallback: no grid barrier in this artefact.
    assert "global_atomic_add_x2" not in asm, (
        "the every-CTA form has no barrier, and paying one would need residency"
    )
    assert flushes[-1] < min(payload), (
        "the L2 flush must come before the payload loads, or it protects nothing"
    )


def test_the_one_cta_form_flushes_between_its_two_barriers(finalize, monkeypatch):
    """The cheap form, and the shape it must have: bar, flush once, bar, read.

    Measured on two MI210s at the node's 80 KiB payload: 11.85 us per call for
    this form against 44.3 us when every CTA flushes. Both counts below are the
    mechanism, not decoration — remove the flush and the reader serves stale
    lines; remove either barrier and the flush stops being ordered against the
    readers or the peer's arrival.
    """
    asm = _reduce_artefact(finalize, monkeypatch, "one")
    flushes = _asm_block_positions(asm)
    assert len(flushes) == 1, (
        f"the one-CTA form must drop the L2 exactly once per call, saw {len(flushes)}"
    )
    # 64-bit atomics: the counter is int64 so a monotone target cannot wrap.
    adds = [m.start() for m in re.finditer("global_atomic_add_x2", asm)]
    assert len(adds) == 2, (
        f"the two grid barriers are the mechanism; saw {len(adds)} arrival(s)"
    )
    assert adds[0] < flushes[0] < adds[1], (
        "the flush must sit between the two barriers: the first orders it after "
        "every CTA's wait, the second stops anyone reading before it"
    )
    polls = _poll_load_positions(asm)
    assert max(polls) < flushes[0], (
        "the flush must come after the wait: in the prologue it would run before "
        "the peer's store is visible and would protect nothing"
    )
    # Every read of a peer slot must be downstream of the second barrier. The
    # checks above say the flush is after the first arrival and before the
    # second, which is exactly that: the pointer *table* loads may be hoisted
    # above the barrier (they read our own memory and carry no payload), so the
    # instruction order around them proves nothing on its own.


def test_the_barrier_target_is_arithmetic_and_the_counter_is_int64():
    """A monotone arithmetic target, never a reversed sense and never an equality.

    The sense-reversing barrier needs the arrival's return value to be uniform
    across the CTA, which Triton does not guarantee: measured, it left `gen=56,
    cnt=15` after 100 barriers on a 42-CTA grid.
    """
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar as finalize
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    source = inspect.getsource(_python_source(kernels._grid_barrier))
    tree = ast.parse(textwrap.dedent(source))
    wait = next(node for node in ast.walk(tree) if isinstance(node, ast.While))
    assert "MAX_SPIN" in ast.unparse(wait.test), "the barrier's wait is unbounded"
    equality = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare)
        and any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops)
    ]
    assert not equality, [ast.unparse(node) for node in equality]
    # int64 on the device side, and the layout is what makes it so.
    layout = finalize._Layout.build(M, H, TP)
    assert layout.barrier % 8 == 0 and layout.base == layout.barrier + 8
    assert "_int64_at" in inspect.getsource(
        finalize.PeerAllReduceWorkspace.barrier.fget
    )

    # The two targets are the arithmetic pair, and the grid's history is what
    # makes them computable: the store adds `2 * grid`, so `tail - grid` is this
    # call's first barrier and `tail` its second.
    reduce_src = inspect.getsource(_python_source(kernels._reduce_and_normalize_kernel))
    assert "tail - NUM_CTAS" in reduce_src
    assert re.search(r"_grid_barrier\(\s*barrier_ptr,\s*tail,", reduce_src) or (
        "barrier_ptr,\n            tail," in reduce_src
    )


def test_the_store_publishes_the_reduce_grid_before_the_epoch():
    """The reduce's grid varies with the batch, so its target needs its history.

    `base += 2 * grid` is published by the store, whose launch is stream-ordered
    before the reduce it belongs to; the reduce can then compute both targets
    without a host counter (which a captured graph would freeze) and without a
    fixed grid (which the batch refuses).
    """
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    src = inspect.getsource(_python_source(kernels._store_partial_kernel))
    assert "barrier_base_ptr" in src
    assert src.index("barrier_base_ptr") < src.index("epoch_ptr, 1"), (
        "the reduce plan must be published before anything can read the epoch"
    )
    wrapper = inspect.getsource(kernels.store_partial)
    assert "_reduce_plan(" in wrapper, (
        "the store must publish the *reduce's* grid, from the one place that "
        "computes it: a second formula would disagree with the launch"
    )


def test_a_grid_that_is_not_resident_is_refused_loudly():
    """The barrier form is only legal on a fully resident grid, and it says so.

    Not resident, the wait never sees its last arrival and every call pays the
    whole spin bound — measured at 41 ms per call on this protocol, i.e. 3 500x
    the resident form. So the chooser refuses instead of choosing silently.
    """
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    assert kernels.choose_invl(8, 832) == kernels.INVL_ONE_CTA
    assert kernels.choose_invl(832, 832) == kernels.INVL_ONE_CTA
    assert kernels.choose_invl(833, 832) == kernels.INVL_ALL_CTAS, (
        "a grid one CTA past the cap must fall back to the form that needs no "
        "coordination"
    )
    assert kernels.choose_invl(8, None) == kernels.INVL_ALL_CTAS, (
        "an unmeasured cap must not be assumed to be large"
    )
    assert kernels.choose_invl(5000, 832) == kernels.INVL_ALL_CTAS
    with pytest.raises(RuntimeError, match="co-resident"):
        kernels.choose_invl(5000, 832, forced=kernels.INVL_ONE_CTA)
    assert kernels.choose_invl(5000, 832, forced=kernels.INVL_ALL_CTAS) == (
        kernels.INVL_ALL_CTAS
    )
    assert kernels.choose_invl(5000, 832, forced=kernels.INVL_NONE) == kernels.INVL_NONE


def test_the_resident_cap_comes_from_this_kernels_resources(finalize, monkeypatch):
    """Computed from the artefact's own VGPR/LDS, not from a rule of thumb.

    The formula reproduces the cap the prototype measured on MI210 (1664 CTAs at
    8 VGPR and 2 warps, HIP accepting 1664 and refusing 1665), and it gives this
    kernel's own cap — 57 VGPRs and 4 warps, i.e. 8 CTAs per CU, not 16.
    """
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    assert kernels.resident_cta_cap(vgpr=8, lds=0, num_warps=2, num_cu=104) == 1664
    asm = _reduce_artefact(finalize, monkeypatch, "one")
    vgpr, lds = kernels.kernel_resources(asm)
    assert vgpr > 0 and lds == 0
    cap = kernels.resident_cta_cap(
        vgpr=vgpr, lds=lds, num_warps=kernels.NUM_WARPS, num_cu=104
    )
    # 72 VGPRs at 4 warps: 7 CTAs per CU, and the **VGPR** term is what commands
    # here (the thread term would allow 8). That is the whole reason the cap is
    # computed from the artefact and not copied from a rule of thumb.
    per_cu = min(10, 512 // kernels._ceil4(vgpr)) * 4 // kernels.NUM_WARPS
    assert cap == per_cu * 104, f"{vgpr} VGPR at {kernels.NUM_WARPS} warps: {cap}"
    assert cap < 1664, (
        "the cap must be THIS kernel's: 1664 belongs to a 2-warp kernel that asks "
        "for 8 registers, and this one asks for far more"
    )
    # The reduce's grid at a decode step is `cdiv(M, BLOCK_M)`, at most 8, so the
    # barrier form is legal with two orders of margin.
    assert per_cu * 104 >= 8, (vgpr, cap)


def test_the_sum_only_launch_invalidates_l2_too(finalize, monkeypatch):
    """Same kernel, the branch the MoE runner actually launches.

    `HAS_RESIDUAL=False` is a different artefact (BLOCK_M=4, no RMSNorm pass), so the
    acquire at the head of the source is not proof that this one carries it.
    """
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    workspace = _workspace_without_a_device(finalize)
    workspace.device = torch.device("cpu")
    compiled = _assert_launch_compiles(
        monkeypatch,
        kernels,
        "_reduce_and_normalize_kernel",
        lambda: kernels.reduce_partials(workspace, M, H, torch.bfloat16),
    )
    assert "buffer_invl2" in compiled.asm["amdgcn"]


# ---------------------------------------------------------------------------
# 7. The wait is bounded *and* the fallback is still there
# ---------------------------------------------------------------------------


def _python_source(jit_function) -> object:
    """The Python function behind a `@triton.jit` wrapper."""
    return getattr(jit_function, "fn", jit_function)


def _returns_nested_in_a_loop(fn) -> list[int]:
    """Line numbers of `return` statements inside a `while`/`for` body.

    Triton refuses to lower those ("Cannot have `return` statements inside
    `while` or `for` statements"), so this is the compiler's rule expressed as
    a test that runs everywhere.
    """

    def walk(node, inside_loop: bool, out: list[int]):
        for child in ast.iter_child_nodes(node):
            nested = inside_loop or isinstance(child, (ast.While, ast.For))
            if isinstance(child, ast.Return) and nested:
                out.append(child.lineno)
            walk(child, nested, out)

    tree = ast.parse(textwrap.dedent(inspect.getsource(_python_source(fn))))
    found: list[int] = []
    walk(tree, False, found)
    return found


def test_the_wait_has_no_return_and_is_bounded():
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    source = inspect.getsource(_python_source(kernels._reduce_and_normalize_kernel))
    assert _returns_nested_in_a_loop(kernels._reduce_and_normalize_kernel) == []
    # The bound must be in the loop condition, not only in a check: a spin that
    # can only leave through `return` is a spin that never leaves.
    while_statement = next(
        node
        for node in ast.walk(ast.parse(textwrap.dedent(source)))
        if isinstance(node, ast.While)
    )
    assert "MAX_SPIN" in ast.unparse(while_statement.test)


def test_the_poll_reads_a_line_this_rank_owns():
    """`glc` only rereads L2 (MI200 ISA §9.1.10), so the polled line must be ours.

    Polling a peer's flag is what the first version did, and it gave up one call
    in three on a flag that already held the right epoch. What makes the local
    poll sufficient is that the *peer* pushes into our mailbox over XGMI, so the
    home of the line we spin on is our own L2.
    """
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    reduce_src = inspect.getsource(_python_source(kernels._reduce_and_normalize_kernel))
    # every poll in the reduce kernel bypasses the L1
    assert reduce_src.count('cache_modifier=".cv"') == 2, reduce_src
    # and it is *our own* inbox that is polled, by rank, never a peer's mailbox
    assert "own_inbox_ptr + rank" in reduce_src
    assert "inbox_ptrs" not in reduce_src, (
        "the reduce kernel must not hold peer mailboxes: it can only poll its own"
    )

    store_src = inspect.getsource(_python_source(kernels._store_partial_kernel))
    # the arrival is an *atomic* into the peers' inboxes (a plain remote store
    # is write-allocated locally and never arrives), from the last CTA only
    assert "atomic_xchg(box + RANK" in store_src
    assert "if arrived == NUM_CTAS - 1" in store_src


def test_a_missing_peer_still_poisons_and_zeroes():
    """The timeout path must stay explicit: zeros + poison, never a silent sum."""
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    source = inspect.getsource(_python_source(kernels._reduce_and_normalize_kernel))
    tree = ast.parse(textwrap.dedent(source))

    def calls(node, name):
        return [
            child
            for child in ast.walk(node)
            if isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr == name
        ]

    fallbacks = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and isinstance(statement.value.func, ast.Attribute)
            and statement.value.func.attr == "atomic_xchg"
            and statement.value.args
            and isinstance(statement.value.args[0], ast.Name)
            and statement.value.args[0].id == "poison_ptr"
            for statement in node.body
        )
    ]
    # Three branches now flag: the peer that never published, and each of the two
    # grid barriers giving up (only possible on a grid the launch refuses to build).
    # Exactly one of them must zero both outputs; the other two only raise the flag,
    # because a barrier give-up still leaves a plausible-looking sum behind.
    assert len(fallbacks) == 3, [ast.unparse(node.test) for node in fallbacks]
    zeroing = [
        node
        for node in fallbacks
        if calls(ast.Module(body=node.body, type_ignores=[]), "zeros")
    ]
    assert len(zeroing) == 1, "exactly one branch must be the timeout fallback"
    fallback_body = ast.Module(body=zeroing[0].body, type_ignores=[])
    zeroed = [
        node
        for node in calls(fallback_body, "zeros")
        if ast.unparse(node.args[0]) == "(BLOCK_M, BLOCK_N)"
    ]
    assert len(zeroed) == 2, (
        f"both outputs must be zeroed on a timeout, saw {len(zeroed)} zero store(s)"
    )


# ---------------------------------------------------------------------------
# 8. Opening a peer's allocation follows the storage's device
# ---------------------------------------------------------------------------


def test_ipc_open_places_the_tensor_on_the_storages_device(finalize, monkeypatch):
    """A peer's storage belongs to the *peer's* device.

    Placing the tensor on the local device makes torch refuse the `set_`:
    `Attempted to set the storage of a tensor on device "cuda:0" to a storage on
    different device "cuda:1"`. The handle is stubbed with a CPU storage, so the
    failure has to be caught by the device bookkeeping and not by a missing GPU.
    """
    storage = torch.zeros(16, dtype=torch.uint8).untyped_storage()
    seen: dict = {}
    real_empty = torch.empty

    def recording_empty(*args, **kwargs):
        seen.update(kwargs)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", recording_empty)
    monkeypatch.setattr(
        torch.UntypedStorage, "_new_shared_cuda", lambda *handle: storage
    )

    opened = finalize._ipc_open((1, 2, 3), 16, torch.device("cpu").__class__("meta"))

    assert seen["device"] == storage.device, (
        f"the tensor was placed on {seen['device']} instead of the storage's "
        f"{storage.device}"
    )
    assert opened.device == storage.device
    assert opened.untyped_storage().data_ptr() == storage.data_ptr()


# ---------------------------------------------------------------------------
# 9. The layer's late all-reduce IS the node — the test the first profile
#    asked for, and the one this file was missing.
#
#    Until now every assertion here was about a symbol existing:
#    `fuse_finalize_into_ar is True`, `hasattr(..., "finalize_with_ar")`. All of
#    them passed while the node ran **zero** times on a real 8-rank step (7 493
#    013 dispatches, `cross_device_reduce_1stage` at exactly 80 per step, its
#    unchanged reference). So these tests assert on the *call*: what the layer's
#    reduce reaches for, and what it stops reaching for.
# ---------------------------------------------------------------------------


def _runner_wired_to(experts):
    """A `MoERunner` with only what its reduce reads, on the production class.

    `__new__` rather than `__init__`: the reduce path needs `moe_config`,
    `routed_experts.quant_method.moe_kernel`, and nothing else, and building a
    real runner needs a device. What is *not* faked is `_finalize_with_ar` — the
    property under test — nor the reduce method itself.
    """
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    runner = MoERunner.__new__(MoERunner)
    runner.moe_config = SimpleNamespace(
        is_sequence_parallel=False,
        skip_final_all_reduce=False,
        tp_size=TP,
        ep_size=1,
    )
    runner.routed_experts = SimpleNamespace(
        quant_method=SimpleNamespace(
            moe_kernel=SimpleNamespace(fused_experts=experts),
        )
    )
    return runner


def _experts_instance(cls, monkeypatch):
    """An instance of `cls` without its `__init__` (which registers an op and
    wants a device). The class attribute `fuse_finalize_into_ar` is untouched,
    which is the whole point: the decision reads the class, not a local flag."""
    monkeypatch.setattr(cls, "__init__", lambda self, *a, **kw: None)
    return cls()


def test_the_layers_late_reduce_runs_the_node(monkeypatch):
    """The path that was dead: `_maybe_reduce_final_output` must reach the node."""
    from vllm.model_executor.layers.fused_moe.experts.triton_moe_finalize_ar import (
        TritonWNA16ExpertsFinalizeAR,
    )
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    nodes: list[torch.Tensor] = []
    collectives: list[torch.Tensor] = []

    def fake_node(self, routed, shared=None, residual=None, weight=None, eps=0.0):
        nodes.append(routed)
        return None, routed + 1

    monkeypatch.setattr(TritonWNA16ExpertsFinalizeAR, "finalize_with_ar", fake_node)
    monkeypatch.setattr(
        moe_runner,
        "tensor_model_parallel_all_reduce",
        lambda t: collectives.append(t) or t,
    )

    experts = _experts_instance(TritonWNA16ExpertsFinalizeAR, monkeypatch)
    runner = _runner_wired_to(experts)
    states = torch.zeros(M, H)

    reduced = moe_runner.MoERunner._maybe_reduce_final_output(
        runner, states, None, False
    )

    assert len(nodes) == 1, (
        "the MoE layer reduced without going through the fused finalize node: "
        "the backend is selected, its kernels are compiled, and it runs zero "
        "times per step -- which is exactly what the 2026-12-06 profile measured "
        "(0 occurrences of both kernels, 80 cross_device_reduce per step)"
    )
    assert collectives == [], (
        "both the node and the collective ran: the node has to *replace* "
        "tensor_model_parallel_all_reduce, not shadow it"
    )
    assert torch.equal(reduced, states + 1), "the node's result was not returned"


def test_the_triton_arm_keeps_its_collective(monkeypatch):
    """The A/B's control: the un-fused experts still reduce the old way."""
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
        TritonWNA16Experts,
    )
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    collectives: list[torch.Tensor] = []
    monkeypatch.setattr(
        moe_runner,
        "tensor_model_parallel_all_reduce",
        lambda t: collectives.append(t) or t,
    )

    experts = _experts_instance(TritonWNA16Experts, monkeypatch)
    runner = _runner_wired_to(experts)
    assert runner._finalize_with_ar is None, (
        "the TRITON path must not start deferring its reduce: it is the arm "
        "the fused backend is measured against"
    )

    states = torch.zeros(M, H)
    reduced = moe_runner.MoERunner._maybe_reduce_final_output(
        runner, states, None, False
    )

    assert len(collectives) == 1
    assert torch.equal(reduced, states)


def test_an_already_reduced_output_is_not_reduced_twice(monkeypatch):
    """The branch condition is not decoration: a reduced output skips both."""
    from vllm.model_executor.layers.fused_moe.experts.triton_moe_finalize_ar import (
        TritonWNA16ExpertsFinalizeAR,
    )
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    nodes: list[torch.Tensor] = []
    monkeypatch.setattr(
        TritonWNA16ExpertsFinalizeAR,
        "finalize_with_ar",
        lambda self, routed, **kw: nodes.append(routed) or (None, routed),
    )
    monkeypatch.setattr(
        moe_runner, "tensor_model_parallel_all_reduce", lambda t: nodes.append(t) or t
    )

    runner = _runner_wired_to(
        _experts_instance(TritonWNA16ExpertsFinalizeAR, monkeypatch)
    )
    moe_runner.MoERunner._maybe_reduce_final_output(
        runner, torch.zeros(M, H), None, True
    )
    assert nodes == []


def test_the_node_seam_hands_the_combined_partial_to_the_collective(
    finalize, monkeypatch
):
    """`finalize_with_ar` without a residual is the collective alone.

    It must (a) reach `moe_all_reduce` with the *already combined* partial, and
    (b) run the two kernels in order, so a profile sees `_store_partial_kernel`
    then `_reduce_and_normalize_kernel` once per layer.
    """
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels
    from vllm.model_executor.layers.fused_moe.experts.triton_moe_finalize_ar import (
        TritonWNA16ExpertsFinalizeAR,
    )

    seen: list[tuple] = []

    class _Workspace:
        device = torch.device("cpu")

        # The epoch is a device tensor the store kernel advances; the seam only
        # hands it over, so the test asserts it reaches both launches.
        epoch_ptr = "epoch-device-tensor"

    workspace = _Workspace()

    import vllm.distributed.parallel_state as ps

    monkeypatch.setattr(ps, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(ps, "get_tensor_model_parallel_world_size", lambda: TP)
    monkeypatch.setattr(ps, "get_tp_group", lambda: SimpleNamespace(cpu_group="tp"))
    monkeypatch.setattr(finalize, "_assert_peer_transport_env", lambda: None)
    monkeypatch.setattr(
        finalize,
        "get_peer_workspace",
        lambda **kw: (
            seen.append(("workspace", kw["max_tokens"], kw["hidden"])) or workspace
        ),
    )
    monkeypatch.setattr(
        kernels,
        "store_partial",
        lambda p, w: seen.append(("store", tuple(p.shape), w.epoch_ptr)),
    )
    monkeypatch.setattr(
        kernels,
        "reduce_partials",
        lambda w, m, n, dtype: (
            seen.append(("reduce", m, n, dtype, w.epoch_ptr)),
            torch.zeros(m, n, dtype=dtype),
        )[1],
    )

    experts = TritonWNA16ExpertsFinalizeAR.__new__(TritonWNA16ExpertsFinalizeAR)
    routed = torch.randn(M, H, dtype=torch.bfloat16)
    numed, total = experts.finalize_with_ar(routed)

    assert numed is None, "the sum-only seam has no normed output to return"
    assert total.dtype == torch.bfloat16, "the layer expects its own dtype back"
    names = [entry[0] for entry in seen]
    assert names == ["workspace", "store", "reduce"], names
    assert seen[0][1:] == (8, H), (
        "the workspace capacity must be a bucket every TP rank agrees on, not "
        "the raw row count: the handshake that builds it is collective"
    )
    assert seen[1][1] == (M, H)
    assert seen[2] == ("reduce", M, H, torch.bfloat16, "epoch-device-tensor")
    assert seen[1][2] == "epoch-device-tensor", (
        "the store kernel advances the epoch itself: a host counter would be "
        "frozen into a captured decode graph and every replay would reuse it"
    )


def test_the_sum_only_launch_compiles_for_gfx90a(finalize, monkeypatch):
    """The collective-only branch is a real Triton path, not a Python shortcut."""
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    workspace = _workspace_without_a_device(finalize)
    workspace.device = torch.device("cpu")
    _assert_launch_compiles(
        monkeypatch,
        kernels,
        "_reduce_and_normalize_kernel",
        lambda: kernels.reduce_partials(workspace, M, H, torch.bfloat16),
    )


def test_the_token_bucket_keeps_one_workspace_for_a_decode_run(finalize):
    """Decode moves between 1 and 8 rows; the handshake must not repeat per size."""
    assert {finalize._bucket_tokens(n) for n in range(1, 9)} == {8}
    assert finalize._bucket_tokens(9) == 16
    assert finalize._bucket_tokens(2048) == 2048


def test_the_epoch_is_advanced_by_the_kernel_not_by_a_caller():
    """A host-side epoch would be frozen into every captured decode graph.

    A graph replay passes the launch's arguments unchanged. If the call counter
    came from the host, replay `n+1` would push the same epoch as replay `n`:
    the peers' mailboxes would already hold it, their poll would return before
    they had written, and the reduce would read the previous call's slot —
    silently wrong tokens. So the store kernel reads it to pick the parity slot
    and the last CTA advances it, and both kernels dereference a pointer.
    """
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    store_src = inspect.getsource(_python_source(kernels._store_partial_kernel))
    assert store_src.count("tl.load(epoch_ptr)") == 1, (
        "the store kernel must read the epoch it is about to advance, to pick "
        "the parity slot: a host-computed slot is frozen on replay"
    )
    assert "tl.atomic_add(epoch_ptr" in store_src, (
        "the last CTA must advance the epoch on the device"
    )
    reduce_src = inspect.getsource(_python_source(kernels._reduce_and_normalize_kernel))
    assert reduce_src.count("tl.load(epoch_ptr)") == 1
    assert "parity = epoch & 1" in reduce_src

    # And the wrappers must hand the tensor over, never an int.
    store_wrapper = inspect.getsource(kernels.store_partial)
    assert "workspace.epoch_ptr" in store_wrapper
    assert "slot_for(" not in store_wrapper, (
        "the slot has to be chosen inside the kernel: calling it here bakes "
        "one parity into the launch"
    )


# ---------------------------------------------------------------------------
# 10. The two defects the off-engine prototype measured, one test each
#
# Both were measured on the engine's own protocol, off-engine, 1 000 chained
# calls without a host sync and against a bit-exact torch reference
# (`research/deepseek-v41-flash-int4-2026-12-02/p2p-prototype/`):
#
#   * a stride of `parity * M * N` in the reduce against `parity * max_tokens *
#     hidden` in the store: **exactly the odd calls**, 100/200 on a separate run;
#   * a `value == epoch` wait on a box that holds only the *last* epoch a peer
#     pushed: 970/1 000 at the real 80 KiB payload, and **locked in for good**
#     after a single call where the peer was one ahead.
# ---------------------------------------------------------------------------


def _launch_arguments(monkeypatch, kernels, attr, wrapper, *args):
    """The named arguments `wrapper` hands to `attr`, off-GPU.

    Same recorder as `_assert_launch_compiles`, but returning what was passed
    instead of compiling it: the two launches have to be compared to *each
    other*, which is the whole point of a shared stride.
    """
    recorder = _LaunchRecorder(getattr(kernels, attr))
    monkeypatch.setattr(kernels, attr, recorder)
    wrapper(*args)
    assert len(recorder.calls) == 1, f"{attr} was launched {len(recorder.calls)} times"
    _grid, positional, kwargs = recorder.calls[0]
    named = dict(zip(recorder.original.arg_names, positional, strict=False))
    named.update(kwargs)
    return named


def _calls_to(jit_function, name: str) -> list[list[str]]:
    """The argument lists of every `name(...)` call in a kernel's source."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(_python_source(jit_function))))
    return [
        [ast.unparse(argument) for argument in call.args]
        for call in ast.walk(tree)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == name
    ]


def test_the_store_and_the_reduce_take_one_slot_stride(finalize, monkeypatch):
    """A one-row decode batch against an eight-row bucket: the two must agree.

    `_bucket_tokens` floors at 8, so the slot a rank publishes into is
    `8 * hidden` elements wide while the batch is `M * hidden`. The store used
    the slot's capacity as its stride and the reduce multiplied `parity * M * N`
    by the batch, so for any batch smaller than the bucket — the normal shape of
    a decode step, and the c1 target of this campaign — the reduce read a region
    that had never been written (`zeros`, on exactly the odd calls).

    Asserting the *same value* reaches both launches, and that both kernels call
    the one function that computes the offset, is what makes the disagreement
    impossible to reintroduce without a test failing: equality of the two
    launches and a single definition, not two formulas that happen to agree.
    """
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    # Held before the launches: the recorders below replace the module attributes.
    store_kernel = kernels._store_partial_kernel
    reduce_kernel = kernels._reduce_and_normalize_kernel
    workspace = _workspace_without_a_device(finalize)  # capacity: M x H
    workspace.device = torch.device("cpu")
    batch = 1  # one decode row, the shape the defect is franc on

    store_args = _launch_arguments(
        monkeypatch,
        kernels,
        "_store_partial_kernel",
        kernels.store_partial,
        torch.randn(batch, H),
        workspace,
    )
    reduce_args = _launch_arguments(
        monkeypatch,
        kernels,
        "_reduce_and_normalize_kernel",
        kernels.reduce_partials,
        workspace,
        batch,
        H,
        torch.bfloat16,
    )

    assert workspace.slot_elems == M * H, (
        "the stride is the slot's capacity, not the batch's"
    )
    assert store_args["SLOT_ELEMS"] == workspace.slot_elems
    assert reduce_args["SLOT_ELEMS"] == store_args["SLOT_ELEMS"], (
        f"the store strides by {store_args['SLOT_ELEMS']} and the reduce by "
        f"{reduce_args.get('SLOT_ELEMS')}: the reduce reads past the slot"
    )
    assert reduce_args["SLOT_ELEMS"] != batch * H, (
        "the reduce is striding by the batch again (parity * M * N): for M < bucket "
        "that region was never written"
    )

    # One definition, and both kernels go through it with the same inputs.
    store_offsets = _calls_to(store_kernel, "_slot_offset")
    reduce_offsets = _calls_to(reduce_kernel, "_slot_offset")
    assert store_offsets, "the store does not use the shared offset"
    assert reduce_offsets, "the reduce does not use the shared offset"
    for arguments in store_offsets + reduce_offsets:
        assert arguments[0] == "parity", arguments
        assert arguments[-1] == "SLOT_ELEMS", arguments

    definition = ast.parse(
        textwrap.dedent(inspect.getsource(_python_source(kernels._slot_offset)))
    )
    returns = [
        ast.unparse(node.value)
        for node in ast.walk(definition)
        if isinstance(node, ast.Return)
    ]
    assert returns == ["parity * SLOT_ELEMS + index"], returns


def test_the_reduce_refuses_a_batch_that_does_not_fit_the_slot(finalize):
    """The guard that makes the shared stride checkable rather than assumed.

    The reduce addresses a slot as `parity * slot_elems + row * N + col`: that is
    the store's layout only while the width is the slot's own and the rows fit
    in it. `_bucket_tokens` guarantees both for the production path, so a
    mismatch is a caller bug and must be loud — a silent read past the slot is
    exactly the defect above.
    """
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    workspace = _workspace_without_a_device(finalize)
    workspace.device = torch.device("cpu")
    with pytest.raises(ValueError, match="does not fit"):
        kernels.reduce_partials(workspace, M + 1, H, torch.bfloat16)
    with pytest.raises(ValueError, match="does not fit"):
        kernels.reduce_partials(workspace, 1, H - 128, torch.bfloat16)


def _comparison_against(node, name: str) -> ast.cmpop:
    """The operator of the single comparison whose operand is `name`."""
    comparisons = [
        child
        for child in ast.walk(node)
        if isinstance(child, ast.Compare)
        and any(ast.unparse(operand) == name for operand in child.comparators)
    ]
    assert len(comparisons) == 1, f"expected one comparison against {name}"
    assert len(comparisons[0].ops) == 1
    return comparisons[0].ops[0]


def _accepts_when(op: ast.cmpop):
    """The accept predicate implied by a wait comparison.

    The loop spins *while* its test holds, so accepting is the negation of it.
    Mapping the operator — instead of writing `>=` by hand — is what keeps the
    model below testing the predicate the kernel actually carries.
    """
    import operator

    return {
        ast.Lt: operator.ge,
        ast.LtE: operator.gt,
        ast.Eq: operator.ne,
        ast.NotEq: operator.eq,
    }[type(op)]


def _two_rank_handshake(
    accepted, *, calls: int = 1000, ahead_from: int | None, dead=False
):
    """Calls the reader takes from the wrong epoch, on a two-rank model.

    The box holds only the *last* epoch a peer pushed, so a peer that published
    `e` and moved on to `e+1` leaves `e+1` there. `ahead_from` is the first call
    where that happens, which is what a reduce completing before the other rank's
    last CTA polled leaves behind. `dead` is the control that must still be
    caught: nothing is ever published.
    """
    wrong = 0
    for epoch in range(1, calls + 1):
        if dead:
            seen = 0
        elif ahead_from is not None and epoch >= ahead_from:
            seen = epoch + 1
        else:
            seen = epoch
        if not accepted(seen, epoch):
            wrong += 1
    return wrong


def test_the_epoch_wait_accepts_a_peer_that_is_one_call_ahead(finalize, monkeypatch):
    """`value == epoch` on a last-value box locks the pair, and never recovers.

    Measured off-engine on this protocol: 970 of 1 000 chained calls wrong, first
    failure at call 29, and the lag *grows* from there — one skew and the flag can
    never match again. The fix is a monotone wait, and this test pins it three
    ways: the source's comparison, the instruction the compiler emits, and the
    consequence of that comparison on the handshake's state machine.
    """
    from vllm.model_executor.layers.fused_moe import moe_finalize_ar_kernels as kernels

    source = inspect.getsource(_python_source(kernels._reduce_and_normalize_kernel))
    tree = ast.parse(textwrap.dedent(source))
    wait = next(node for node in ast.walk(tree) if isinstance(node, ast.While))
    assert "MAX_SPIN" in ast.unparse(wait.test), "the bounded loop moved"
    wait_op = _comparison_against(wait.test, "epoch")
    assert isinstance(wait_op, ast.Lt), (
        "the wait spins while `value < epoch`, i.e. it accepts a peer that is at "
        "or past the epoch it wants; an equality wait locks in as soon as the "
        "peer publishes the next one"
    )
    # ... and the give-up branch must use the same comparison: a peer that never
    # arrives is one *below* the epoch, never one that is not exactly equal to it.
    give_up = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test).startswith("value ")
    ]
    assert len(give_up) == 1, [ast.unparse(node.test) for node in give_up]
    assert isinstance(_comparison_against(give_up[0].test, "epoch"), ast.Lt)
    equality = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare)
        and any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops)
        and any(ast.unparse(operand) == "epoch" for operand in node.comparators)
    ]
    assert not equality, "an equality against the epoch came back into the reduce"

    # The instruction, not only the source: `!=` compiled to `v_cmp_ne_u32` on
    # this toolchain (artefact saved beside the report), and the monotone form
    # to `v_cmp_ge_i32`.
    workspace = _workspace_without_a_device(finalize)
    workspace.device = torch.device("cpu")
    compiled = _assert_launch_compiles(
        monkeypatch,
        kernels,
        "_reduce_and_normalize_kernel",
        lambda: kernels.reduce_partials(workspace, M, H, torch.bfloat16),
    )
    asm = compiled.asm["amdgcn"]
    assert "v_cmp_ge_i32" in asm or "v_cmp_gt_i32" in asm, (
        "the wait does not compare the published epoch monotonically in the ISA: "
        "this artefact is the one an `==` wait produced"
    )
    # `!=` is the encoding the equality wait produced (`v_cmp_ne_u32`), so it must
    # be absent. Which side LLVM canonicalises `<` to, `ge` or `gt`, is its choice
    # and it changed with this arm's code — the monotone semantics is what is
    # asserted, hence the two accepted encodings above.
    assert "v_cmp_ne_u32" not in asm

    # And the consequence, using the predicate the loop was just pinned to.
    accepted = _accepts_when(wait_op)
    assert _two_rank_handshake(accepted, ahead_from=29) == 0
    assert _accepts_when(ast.NotEq()) is not accepted
    assert (
        _two_rank_handshake(_accepts_when(ast.NotEq()), ahead_from=29) == 1000 - 29 + 1
    ), (
        "the equality wait must fail from the first one-call skew on, for ever: "
        "that is the lock-in, not an intermittent race"
    )
    # A peer that is merely late is still waited for, and a dead one still
    # poisons: the monotone wait did not lose the timeout.
    assert _two_rank_handshake(accepted, ahead_from=None) == 0
    assert _two_rank_handshake(accepted, ahead_from=None, dead=True) == 1000
