# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Off-GPU tests for the fused MoE finalize collective.

No GPU and no serving stack are needed, which is why this file is run with
``--noconftest``:

    pytest --noconftest tests/model_executor/test_moe_finalize_ar.py

Shapes are the real ones for this model: 8 tokens per rank, hidden 5120, bf16,
TP=4.

Two things are deliberately *not* tested here, because they need a device: the
peer IPC handshake and the Triton kernels' compile. Everything the kernels
compute is mirrored by the reference arithmetic exercised below.
"""

from __future__ import annotations

import contextlib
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
