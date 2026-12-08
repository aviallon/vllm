# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Triton AR+norm+quant / norm+quant kernel (v2).

Layers, in order of how much machinery they need:

1. **numeric contract** (CPU, no GPU): the reference implementation of the
   executed-baseline contract (research/ar-rms-quant-v2-spec-2026-10-22.md
   section 3.2) against hand-computed values -- scale = absmax/127 without
   clamp, the absmax==0 special case, half-to-even ``rint`` (never
   half-away).
2. **gfx90a codegen** (needs triton only): a real ``triton_compile`` of the
   kernel for ``GPUTarget("hip", "gfx90a", 32)`` -- the check v1's
   ``-fsyntax-only`` faked. Catches "needs target feature" and similar
   codegen-time failures without a GPU.
3. **kernel execution** (needs 1 GPU): kernel vs reference. The quant path
   must be bit-exact on inputs where the fp32 variance sum is exact (integer
   rows); on random data only the reduction order of ``var`` may differ
   (class-3, ~1e-7) and at most a few ``q`` values may flip by +/-1 LSB --
   the flip COUNT is asserted, not just "close".
4. **fallback parity** (needs 1 GPU): the op's in-node fallback chain must
   equal the unfused native chain bit-for-bit.
5. **two-rank one-shot AR** (needs 2 GPUs + gloo): the barrier + peer-load
   data path of the 3-way, end to end, vs the peer-sum reference.
6. **pattern wiring** (CPU): the Inductor patterns trace, register and fuse a
   small chain graph -- structural only. This is NOT the spec S1 (iii)
   class-4 sub-test (kernel through the motif + functionalization vs kernel
   nu, numeric): that one needs a running engine and is a run-gate item
   (REPORT section 4).

Run: pytest tests/kernels/triton/test_ar_norm_quant.py -v
"""

import os

import pytest
import torch

# ---------------------------------------------------------------------------
# test-only stubs: without the compiled vllm._C extension (CPU-only dev
# boxes, CI without a ROCm build) the fusion modules cannot import. The
# stubs mirror the C++ schemas and are ONLY registered when the real ops are
# absent -- on a real image the compiled ops are used.
# ---------------------------------------------------------------------------
_C_STUBS = [
    "rotary_embedding(Tensor query, Tensor key, Tensor cos_sin_cache, "
    "Tensor positions, Tensor! q_out, Tensor! k_out, bool is_neox) -> ()",
    "static_scaled_fp8_quant(Tensor! result, Tensor input, Tensor scale) -> ()",
    "dynamic_scaled_fp8_quant(Tensor! result, Tensor input, Tensor scale) -> ()",
    "dynamic_per_token_scaled_fp8_quant(Tensor! result, Tensor input, "
    "Tensor! scale, Tensor? scale_ub) -> ()",
    "dynamic_scaled_int8_quant(Tensor! result, Tensor input, Tensor! scale, "
    "Tensor? azp) -> ()",
    "silu_and_mul(Tensor! result, Tensor input) -> ()",
    "rms_norm(Tensor! result, Tensor input, Tensor weight, float epsilon) -> ()",
    "fused_add_rms_norm(Tensor! result, Tensor! residual, Tensor weight, "
    "float epsilon) -> ()",
    "rms_norm_static_fp8_quant(Tensor! result, Tensor input, Tensor weight, "
    "Tensor scale, float epsilon, Tensor? scale_ub, Tensor? residual) -> ()",
    "fused_add_rms_norm_static_fp8_quant(Tensor! result, Tensor input, "
    "Tensor weight, Tensor scale, float epsilon, Tensor? scale_ub, "
    "Tensor? residual) -> ()",
    "rms_norm_dynamic_per_token_quant(Tensor! result, Tensor input, "
    "Tensor weight, Tensor! scale, float epsilon, Tensor? scale_ub, "
    "Tensor? residual) -> ()",
    "rms_norm_per_block_quant(Tensor! result, Tensor input, Tensor weight, "
    "Tensor! scale, float epsilon, Tensor? scale_ub, Tensor? residual) -> ()",
]


_STUB_LIB = None
_USING_STUBS = False


def _ensure_c_stubs() -> bool:
    """Returns True if stubs were installed (no real vllm._C in this env)."""
    global _STUB_LIB, _USING_STUBS
    if hasattr(torch.ops._C, "dynamic_scaled_int8_quant"):
        return False  # real extension: nothing to stub
    if _STUB_LIB is not None:
        return True
    _USING_STUBS = True
    lib = torch.library.Library("_C", "FRAGMENT")
    for spec in _C_STUBS:
        name = spec.split("(")[0]
        try:
            lib.define(spec)
            lib.impl(name, lambda *a, **k: None, "CompositeExplicitAutograd")
        except Exception:  # noqa: BLE001 - already defined is fine
            pass
    # keep the Library object alive for the process lifetime
    _STUB_LIB = lib
    return True

from vllm.kernels.triton import ar_norm_quant as k  # noqa: E402

HAS_GPU = torch.cuda.is_available() and torch.cuda.device_count() >= 1
HAS_2GPU = torch.cuda.is_available() and torch.cuda.device_count() >= 2
HAS_4GPU = torch.cuda.is_available() and torch.cuda.device_count() >= 4
needs_gpu = pytest.mark.skipif(not HAS_GPU, reason="needs a GPU")
needs_2gpu = pytest.mark.skipif(not HAS_2GPU, reason="needs 2 GPUs")
needs_4gpu = pytest.mark.skipif(not HAS_4GPU, reason="needs 4 GPUs")


# ---------------------------------------------------------------------------
# 0. ring sizing (CPU): the buffer must be dimensioned for the PEERS
# ---------------------------------------------------------------------------
class TestRingGeometry:
    """TP=4 has three peers reading the same slot, so the staging buffer is
    ``peers`` slots deep and the flags are one publish cell per ``(slot, row)``
    plus one counter cell per row. A mono-slot sizing (``rows * hidden * 2``)
    passes TP=2 and silently overwrites at TP=4 -- so the assertion is on the
    PEER-DEPENDENT growth, not on a constant."""

    def test_tp2_is_the_mono_slot_observed_on_2026_10_22(self):
        data_bytes, flag_bytes = k.ring_geometry(256, 2048, 1)
        assert data_bytes == 256 * 2048 * 2  # 1 MiB/rank, unchanged
        assert flag_bytes == 2 * 256 * k.FLAG_STRIDE_BYTES

    def test_tp4_sizes_for_three_peers(self):
        rows, hidden = k.MAX_ROWS, 5120  # the DSV4.1 decode row bound
        data_bytes, flag_bytes = k.ring_geometry(rows, hidden, 3)
        # three calls of my own rows, not one: the ring is the slack
        assert data_bytes == 3 * rows * hidden * 2
        assert flag_bytes == 4 * rows * k.FLAG_STRIDE_BYTES
        # and it is exactly 3x the mono-slot data buffer: the discriminator
        mono, mono_flags = k.ring_geometry(rows, hidden, 1)
        assert data_bytes == 3 * mono
        assert flag_bytes == mono_flags + 2 * rows * k.FLAG_STRIDE_BYTES

    @pytest.mark.parametrize("peers", [0, -1, 4, 7])
    def test_depth_outside_the_ring_ceiling_is_refused(self, peers):
        # TP=8 -> 7 peers spans two hives: the kernel must decline, never
        # allocate a buffer it cannot index
        with pytest.raises(ValueError, match="outside 1\\.\\.3"):
            k.ring_geometry(32, 2048, peers)

    def test_ceiling_matches_the_covered_world_sizes(self):
        assert k.PEERS_MAX == 3  # TP=2 (1 peer) and TP=4 (3 peers)


# ---------------------------------------------------------------------------
# 0b. the activation gate: sized by the TP group, not the GLOBAL world
# ---------------------------------------------------------------------------
class TestReadinessShape:
    """TP=4 x DP=2 is a world of 8 whose comm is a TP group of 4. The old
    ``world_size != 2`` test refused exactly the layout the ring was widened
    for (measured 2026-12-03: it is why the kernel never ran there)."""

    @staticmethod
    def _fake_tp(world_size: int):
        class FakeGroup:
            pass

        return type(
            "Tp", (), {"world_size": world_size, "cpu_group": FakeGroup()}
        )()

    @staticmethod
    def _install(monkeypatch, world: int, tp_world: int, c_ops_ok: bool = True):
        import vllm.kernels.triton.ar_norm_quant as kk

        monkeypatch.setattr(
            kk.torch.distributed, "get_world_size", lambda group=None: world
        )
        monkeypatch.setattr(
            kk, "get_tp_group", lambda: TestReadinessShape._fake_tp(tp_world)
        )
        monkeypatch.setattr(
            kk,
            "_c_ops_available",
            lambda: (True, "") if c_ops_ok else (False, "no _C"),
        )
        return kk

    def test_tp4_dp2_world8_is_ready(self, monkeypatch):
        kk = self._install(monkeypatch, world=8, tp_world=4)
        ready, why, group = kk._local_readiness()
        assert ready is True and why == "ready" and group is not None

    def test_tp2_dp1_is_still_ready(self, monkeypatch):
        kk = self._install(monkeypatch, world=2, tp_world=2)
        ready, _, group = kk._local_readiness()
        assert ready is True and group is not None

    @pytest.mark.parametrize("tp_world", [1, 8])
    def test_tp_outside_the_ring_is_refused_locally(self, monkeypatch, tp_world):
        kk = self._install(monkeypatch, world=tp_world, tp_world=tp_world)
        ready, why, group = kk._local_readiness()
        assert ready is False and group is None
        assert "tp world_size" in why

    def test_world_not_a_multiple_of_tp_is_refused(self, monkeypatch):
        kk = self._install(monkeypatch, world=6, tp_world=4)
        ready, why, group = kk._local_readiness()
        assert ready is False and group is None and "multiple" in why

    def test_missing_c_ops_falls_back(self, monkeypatch):
        kk = self._install(monkeypatch, world=8, tp_world=4, c_ops_ok=False)
        ready, why, _ = kk._local_readiness()
        assert ready is False and "no _C" in why


# ---------------------------------------------------------------------------
# 1. numeric contract (CPU)
# ---------------------------------------------------------------------------
class TestNumericContract:
    def test_scale_is_absmax_over_127_without_clamp(self):
        # a row with a tiny absmax: the OTHER kernel's contract would clamp
        # scale to min_scaling_factor; ours must NOT.
        x = torch.full((1, 4), 1e-6, dtype=torch.bfloat16)
        res = torch.zeros_like(x)
        w = torch.ones(4, dtype=torch.float32)
        q, scale, _ = k.reference_norm_quant_int8(x, res, w, 0.0)
        # constant row -> y = w = 1 exactly -> amax = 1 -> scale = 1/127
        assert scale.item() == pytest.approx(1.0 / 127.0, rel=1e-6)
        assert q.abs().max().item() == 127

    def test_zero_row_special_case(self):
        x = torch.zeros(1, 8, dtype=torch.bfloat16)
        res = torch.zeros_like(x)
        w = torch.ones(8, dtype=torch.float32)
        q, scale, res_out = k.reference_norm_quant_int8(x, res, w, 1e-6)
        assert scale.item() == 0.0  # absmax / 127, no clamp, no epsilon floor
        assert torch.all(q == 0)  # inv_s = 0 -> rint(0 * 0) = 0
        assert torch.all(res_out == 0)

    def test_rint_is_half_to_even(self):
        # Build rows whose y_bf16 * inv_s lands exactly on x.5: x=0,
        # residual=[[1,1]] -> s=[1,1], var=1, rstd=1 -> y = w exactly.
        # With w=[v, 127] the amax is 127 and inv_s = 1 exactly, so
        # q[0] = rint(v) -- and rint is half-to-EVEN: 2.5->2, 3.5->4,
        # -2.5->-2. A half-away or half-up implementation fails these.
        for value, want in ((2.5, 2), (3.5, 4), (-2.5, -2), (0.5, 0), (1.5, 2)):
            x = torch.zeros(1, 2, dtype=torch.bfloat16)
            res = torch.ones(1, 2, dtype=torch.bfloat16)
            w = torch.tensor([value, 127.0], dtype=torch.float32)
            q, scale, _ = k.reference_norm_quant_int8(x, res, w, 0.0)
            assert q[0, 1].item() == 127
            got = q[0, 0].item()
            assert got == want, f"rint({value}) = {got}, expected {want}"

    def test_quant_saturates(self):
        # y_bf16 * inv_s is bounded by 127 by construction of inv_s, so the
        # saturating cast only guards fp32 rounding of the product.
        w = torch.tensor([127.0, 127.0], dtype=torch.float32)
        x = torch.zeros(1, 2, dtype=torch.bfloat16)
        res = torch.ones(1, 2, dtype=torch.bfloat16)
        q, scale, _ = k.reference_norm_quant_int8(x, res, w, 0.0)
        assert q.abs().max().item() <= 127
        assert q[0, 0].item() == 127


# ---------------------------------------------------------------------------
# 2. gfx90a codegen (the v1 "-fsyntax-only" lesson: real compilation)
# ---------------------------------------------------------------------------
class TestGfx90aCodegen:
    def test_kernel_compiles_for_gfx90a(self):
        triton = pytest.importorskip("triton")
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource, compile as triton_compile

        for ptr_ty in ("i64", "i32"):
            # "i32" is what the JIT really infers for Python int args that
            # fit (the NP=0 dummies are 0): tt.int_to_ptr rejects i32 unless
            # the kernel promotes to i64 itself (regression for the 2026-10-22
            # aragorn failure: "operand #0 must be 64-bit signless integer").
            sig = {
                "x_ptr": "*bf16",
                "res_ptr": "*bf16",
                "weight_ptr": "*fp32",
                "out_ptr": "*i8",
                "scale_ptr": "*fp32",
                "normed_ptr": "*bf16",
                "slot_ptr": ptr_ty,
                "peer0_ptr": ptr_ty,
                "peer1_ptr": ptr_ty,
                "peer2_ptr": ptr_ty,
                "flag_ptr": ptr_ty,
                "pflag0_ptr": ptr_ty,
                "pflag1_ptr": ptr_ty,
                "pflag2_ptr": ptr_ty,
                "eps": "fp32",
                "stride_x": "i32",
                "stride_res": "i32",
                "stride_out": "i32",
                "stride_normed": "i32",
                "stride_ring": "i32",
                "stride_flags": "i32",
            }
            # NP is the number of TP peers: 0 = norm+quant only, 1 = TP=2,
            # 3 = TP=4 (the arm this ring was widened for)
            for np in (0, 1, 3):
                src = ASTSource(
                    fn=k._norm_quant_int8_kernel,
                    signature=sig,
                    constexprs={
                        "H": 2048,
                        "BLOCK_H": 2048,
                        "NP": np,
                        "FLAG_STRIDE": 32,
                    },
                )
                compiled = triton_compile(
                    src, target=GPUTarget("hip", "gfx90a", 32),
                    options={"num_warps": 8},
                )
                asm = compiled.asm.get("amdgcn", "")
                assert len(asm) > 1000
                # the contract's rounding primitive: rint -> v_rndne_f32
                assert "v_rndne_f32" in asm
                if np:
                    # the barrier primitives must survive lowering: the
                    # publish/claim xchg + the acquire spins. NP=3 issues
                    # three spins, so the count must grow with the peer set.
                    assert "global_atomic" in asm
                    assert asm.count("global_atomic") >= np


# ---------------------------------------------------------------------------
# 3/4/5. GPU execution
# ---------------------------------------------------------------------------
def _run_op(op, x, res, w, eps):
    rows, hidden = x.shape
    result = torch.empty((rows, hidden), dtype=torch.int8, device=x.device)
    scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    op(result, x, w, scale, eps, res)
    return result, scale, res


@needs_gpu
class TestKernelExecution:
    def test_unit_variance_rows_are_bit_exact(self):
        # rows with |s| = 1 everywhere -> sum(s*s) = 2048 -> var = 1 exactly
        # in ANY reduction order, rstd = 1 exactly even on approximate
        # hardware rsqrt. So y, y_bf16, amax, scale, inv_s and q are exact:
        # the whole quant path must be BIT-EXACT vs the reference. This is
        # the S1 gate (i): "quant bit-exact given y identical".
        torch.manual_seed(0)
        rows, hidden = 80, 2048
        s = torch.randint(0, 2, (rows, hidden), device="cuda") * 2 - 1  # +-1
        res = s.to(torch.bfloat16)
        x = torch.zeros(rows, hidden, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(hidden, device="cuda").to(torch.float32)
        # reference FIRST: the op mutates res in place
        q_ref, scale_ref, res_ref = k.reference_norm_quant_int8(x, res, w, 0.0)
        out, scale, res_out = _run_op(k._norm_quant_int8_impl, x, res, w, 0.0)
        assert torch.equal(res_out.cpu(), res_ref.cpu()), "res_out not bit-exact"
        assert torch.equal(scale.cpu(), scale_ref.cpu()), "scale not bit-exact"
        assert torch.equal(out.cpu(), q_ref.cpu()), "quant not bit-exact"

    def test_normed_output_is_the_quant_input(self):
        # The op RETURNS the normed value (the chain it replaces produces it
        # for other consumers): it must be exactly the tensor the quant
        # consumed -- scale == amax(normed)/127 is the observable contract.
        torch.manual_seed(1)
        rows, hidden = 8, 2048
        x = torch.randn(rows, hidden, device="cuda").to(torch.bfloat16)
        res = torch.randn(rows, hidden, device="cuda").to(torch.bfloat16)
        w = torch.randn(hidden, device="cuda").to(torch.float32)
        result = torch.empty((rows, hidden), dtype=torch.int8, device=x.device)
        scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
        normed = k._norm_quant_int8_impl(result, x, w, scale, 1e-6, res)
        assert normed.dtype == torch.bfloat16
        assert normed.shape == x.shape
        amax = normed.to(torch.float32).abs().amax(dim=-1, keepdim=True)
        assert torch.equal(
            scale.cpu(), (amax / 127.0).cpu()
        ), "scale is not amax(normed)/127 -- normed is not the quant input"

    def test_random_rows_class3_and_flip_count(self):
        torch.manual_seed(1)
        rows, hidden = 16, 2048
        x = torch.randn(rows, hidden, device="cuda").to(torch.bfloat16)
        res = torch.randn(rows, hidden, device="cuda").to(torch.bfloat16)
        w = torch.randn(hidden, device="cuda").to(torch.float32)
        # the op mutates res IN PLACE: the reference must see the ORIGINAL
        # residual (compute it first / from a clone -- measured 2026-10-22:
        # referencing the mutated res made res_out look wildly wrong)
        q_ref, scale_ref, res_ref = k.reference_norm_quant_int8(x, res, w, 1e-6)
        out, scale, res_out = _run_op(k._norm_quant_int8_impl, x, res, w, 1e-6)
        assert torch.equal(res_out.cpu(), res_ref.cpu())
        # scale: class-3 only (var reduction order may move y by ~1e-7 rel)
        assert torch.allclose(scale.cpu(), scale_ref.cpu(), rtol=1e-4, atol=1e-8)
        diff = (out.cpu().int() - q_ref.cpu().int()).abs()
        flips = int((diff > 0).sum())
        assert (diff <= 1).all(), f"q diverged by more than 1 LSB: {diff.max()}"
        # measured 2026-10-22 in the S1 gate spec: flips are rare; assert a
        # generous ceiling and archive the real count in the test output
        print(f"q +/-1 LSB flips: {flips}/{diff.numel()}")
        assert flips <= diff.numel() // 100

    def test_zero_row(self):
        x = torch.zeros(4, 256, dtype=torch.bfloat16, device="cuda")
        res = torch.zeros_like(x)
        w = torch.ones(256, dtype=torch.float32, device="cuda")
        out, scale, res_out = _run_op(k._norm_quant_int8_impl, x, res, w, 1e-6)
        assert torch.all(scale == 0)
        assert torch.all(out == 0)

    def test_residual_in_place_is_aliasing_safe(self):
        torch.manual_seed(2)
        rows, hidden = 4, 256
        x = torch.randn(rows, hidden, device="cuda").to(torch.bfloat16)
        res = torch.randn(rows, hidden, device="cuda").to(torch.bfloat16)
        w = torch.randn(hidden, device="cuda").to(torch.float32)
        res_clone = res.clone()
        _, _, res_out = _run_op(k._norm_quant_int8_impl, x, res, w, 1e-6)
        _, _, res_ref = k.reference_norm_quant_int8(x, res_clone, w, 1e-6)
        assert res_out.data_ptr() == res.data_ptr()  # mutated in place
        assert torch.equal(res_out.cpu(), res_ref.cpu())

    def test_fallback_chain_equals_reference_contract(self):
        # the in-node fallback must reproduce the unfused chain EXACTLY
        # (same expressions as vllm/ir/ops/layernorm.py + the _C quant kernel).
        # Needs the real _C quant kernel (a stub would no-op the write).
        _ensure_c_stubs()
        if _USING_STUBS:
            pytest.skip("needs the compiled vllm._C extension")
        torch.manual_seed(3)
        rows, hidden = 4, 512
        x = torch.randn(rows, hidden, device="cuda").to(torch.bfloat16)
        res = torch.randn(rows, hidden, device="cuda").to(torch.bfloat16)
        w = torch.randn(hidden, device="cuda").to(torch.float32)
        out2 = torch.empty((rows, hidden), dtype=torch.int8, device="cuda")
        scale2 = torch.empty((rows, 1), dtype=torch.float32, device="cuda")
        res2 = res.clone()
        k._fallback_norm_quant(out2, x, w, scale2, res2, 1e-6)
        q_ref, scale_ref, res_ref = k.reference_norm_quant_int8(x, res, w, 1e-6)
        assert torch.equal(res2.cpu(), res_ref.cpu())
        assert torch.equal(scale2.cpu(), scale_ref.cpu())
        assert torch.equal(out2.cpu(), q_ref.cpu())


def _multi_rank_worker(rank, world, port, outdir, calls=3):
    """Module-level so spawn can pickle it (a nested closure cannot be
    pickled -- measured 2026-10-22 in the gpu-test session).

    ``world`` ranks, ``calls`` CONSECUTIVE calls: more than one call is what
    exercises the publish ring (``slot = seq % peers``), so a mono-slot buffer
    answering at TP=4 has nowhere to hide -- call 2 would read call 1's data
    or hang on a sequence that no longer matches.

    Results are written as FILES, not sent through a multiprocessing Queue:
    torch's queue reductions share storages via file descriptors and the
    parent's rebuild races the worker's exit (EOFError on the resource
    sharer -- measured in the same session).
    """
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.cuda.set_device(rank)
    dev = f"cuda:{rank}"
    rows, hidden = 32, 2048
    torch.manual_seed(7)
    # SAME weight and starting residual on every rank, different x shards
    w = torch.randn(hidden, device=dev).to(torch.float32)
    res = torch.randn(rows, hidden, device=dev).to(torch.bfloat16)
    xs = []
    for call in range(calls):
        torch.manual_seed(100 + 10 * call + rank)
        xs.append(torch.randn(rows, hidden, device=dev).to(torch.bfloat16))
    comm = k.ArNormQuantComm(dist.group.WORLD, k.MAX_ROWS, hidden)
    payload = {
        "rank": rank,
        "world": world,
        "calls": calls,
        "w": w.cpu(),
        "x": [x.cpu() for x in xs],
        "res_pre": [],
        "result": [],
        "scale": [],
        "res": [],
        "peers": comm.peers,
        "data_bytes": comm.data_bytes,
        "flag_bytes": comm.flag_bytes,
    }
    k._decision = {"enabled": True, "reason": "test", "comm": comm}
    try:
        for call in range(calls):
            # the op mutates res in place: keep the pre-call state, that is
            # what the reference must consume
            payload["res_pre"].append(res.cpu())
            result = torch.empty((rows, hidden), dtype=torch.int8, device=dev)
            scale = torch.empty((rows, 1), dtype=torch.float32, device=dev)
            k._ar_norm_quant_int8_impl(result, xs[call], w, scale, 1e-6, res)
            torch.cuda.synchronize()
            payload["result"].append(result.cpu())
            payload["scale"].append(scale.cpu())
            payload["res"].append(res.cpu())
    finally:
        k._decision = None
    torch.save(payload, f"{outdir}/rank{rank}.pt")
    dist.destroy_process_group()


def _check_one_shot(got: dict[int, dict], world: int, calls: int) -> None:
    """The peer-sum contract, rank by rank and call by call."""
    w0 = got[0]["w"]
    assert got[0]["peers"] == world - 1
    for call in range(calls):
        xs = {r: got[r]["x"][call] for r in range(world)}
        res_pre = got[0]["res_pre"][call]
        # every rank must agree on the residual: a disagreement there means
        # the all-reduce itself differed (class-3 would show the same way)
        for r in range(1, world):
            assert torch.equal(got[r]["res_pre"][call], res_pre), (
                f"call {call}: ranks disagree on the pre-call residual"
            )
        for rank in range(world):
            peers = [xs[q] for q in range(world) if q != rank]
            q_ref, scale_ref, res_ref = k.reference_norm_quant_int8(
                xs[rank], res_pre, w0, 1e-6, peers=peers
            )
            result = got[rank]["result"][call]
            scale = got[rank]["scale"][call]
            res_out = got[rank]["res"][call]
            assert torch.equal(scale, scale_ref), (
                f"call {call} rank {rank}: scale mismatch"
            )
            assert torch.equal(res_out, res_ref), (
                f"call {call} rank {rank}: res mismatch"
            )
            flips = (result.int() - q_ref.int()).abs()
            assert (flips <= 1).all(), (
                f"call {call} rank {rank}: q off by >1 LSB"
            )
            print(
                f"call {call} rank {rank}: q +/-1 LSB flips: "
                f"{int((flips > 0).sum())}/{flips.numel()}"
            )
        # every rank must have the SAME outputs (the AR sums all shards)
        for r in range(1, world):
            assert torch.equal(
                got[0]["result"][call], got[r]["result"][call]
            ), f"call {call}: ranks disagree on quant"
            assert torch.equal(
                got[0]["scale"][call], got[r]["scale"][call]
            ), f"call {call}: ranks disagree on scale"


class _OneShotBase:
    """The 3-way barrier + peer-load data path, end to end, on ``world`` ranks.

    Opt-in (env ``AR_NORM_QUANT_2GPU_TEST=1``) because it needs an XGMI (or
    otherwise peer-atomic-capable) group: on a PCIe set the MI200/XGMI
    integer-atomic guarantee does not hold and the test would spin forever.

    TP=4 (world 4) is exactly one hive on this machine -- every pair one XGMI
    hop -- which is the arm the ring was widened for.
    """

    WORLD = 2
    PORT = 29517

    def _run(self) -> None:
        import torch.multiprocessing as mp

        try:
            import vllm._custom_ops as _ops

            if not hasattr(_ops, "allocate_shared_buffer_and_handle"):
                pytest.skip("vllm._C lacks the shared-buffer IPC ops")
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"vllm._custom_ops unavailable: {exc}")
        world, calls = self.WORLD, 3
        ctx = mp.get_context("spawn")
        outdir = os.environ.get(
            "AR_NORM_QUANT_TEST_OUT", f"/tmp/ar-v2-{world}rank"
        )
        os.makedirs(outdir, exist_ok=True)
        procs = [
            ctx.Process(
                target=_multi_rank_worker,
                args=(r, world, self.PORT, outdir, calls),
            )
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=600)
        assert all(not p.is_alive() for p in procs), "worker did not terminate"
        assert all(p.exitcode == 0 for p in procs), (
            f"worker exit codes: {[p.exitcode for p in procs]}"
        )
        got = {r: torch.load(f"{outdir}/rank{r}.pt", weights_only=False)
               for r in range(world)}
        _check_one_shot(got, world, calls)


@needs_2gpu
class TestTwoRankOneShot(_OneShotBase):
    WORLD = 2

    @pytest.mark.skipif(
        os.environ.get("AR_NORM_QUANT_2GPU_TEST") != "1",
        reason="set AR_NORM_QUANT_2GPU_TEST=1 on an XGMI pair",
    )
    def test_ar_norm_quant_two_ranks(self):
        self._run()


@needs_4gpu
class TestFourRankOneShot(_OneShotBase):
    """TP=4: three peers read the same slot, so this is the arm where the
    ring matters. Distinct port from the 2-rank class so the two cannot
    collide in one CI run."""

    WORLD = 4
    PORT = 29519

    @pytest.mark.skipif(
        os.environ.get("AR_NORM_QUANT_4GPU_TEST") != "1",
        reason="set AR_NORM_QUANT_4GPU_TEST=1 on one XGMI hive (4 ranks)",
    )
    def test_ar_norm_quant_four_ranks(self):
        self._run()


# ---------------------------------------------------------------------------
# 6. pattern wiring (CPU): the motif must trace and fuse
# ---------------------------------------------------------------------------
class TestPatternWiring:
    @staticmethod
    def _cfg_ctx():
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.config.device import DeviceConfig

        import vllm.compilation.passes.vllm_inductor_pass as _vip

        if not _vip.DEVICE_TYPE:  # GPU-less dev box: trace on CPU
            _vip.DEVICE_TYPE = "cpu"
        return set_current_vllm_config(
            VllmConfig(device_config=DeviceConfig(device="cpu")),
            check_compile=False,
        )

    def test_norm_quant_pattern_registers_and_fuses(self):
        _ensure_c_stubs()
        import torch._inductor.pattern_matcher as pm
        from torch._inductor.pattern_matcher import PatternMatcherPass

        import vllm.compilation.passes.fusion.ar_norm_quant_fusion as f
        from vllm.compilation.passes.inductor_pass import enable_fake_mode

        with self._cfg_ctx():

            @enable_fake_mode
            def _build():
                pr = f.NormQuantInt8Pattern(1e-6)
                pm_pass = PatternMatcherPass(pass_name="test_ar_norm_quant")
                pm.register_replacement(
                    pr.pattern,
                    pr.replacement,
                    pr.get_inputs(),
                    pm.fwd_only,
                    pm_pass,
                )
                # the same chain, traced as the engine's graph carries it
                gm = pm.fwd_only(pr.pattern, pr.get_inputs())
                return gm, pm_pass

            gm, pm_pass = _build()
        ops = {
            f.called_op(n)
            for n in gm.graph.nodes
            if n.op == "call_function"
        }
        assert f._FUSED_ADD_RMS_NORM_OP in ops
        assert any(
            o is not None and "dynamic_scaled_int8_quant" in str(o)
            for o in ops
        ), f"quant node missing: {ops}"
        matched = pm_pass.apply(gm.graph)
        assert matched >= 1, "pattern did not re-match its own traced chain"
        fused_ops = {
            f.called_op(n) for n in gm.graph.nodes if n.op == "call_function"
        }
        assert any(
            o is not None and "triton_norm_quant_int8" in str(o)
            for o in fused_ops
        ), f"fused op absent after rewrite: {fused_ops}"

    def test_ar_pattern_traces_the_ar_node(self):
        _ensure_c_stubs()
        import torch._inductor.pattern_matcher as pm
        from torch._inductor.pattern_matcher import PatternMatcherPass

        import vllm.compilation.passes.fusion.ar_norm_quant_fusion as f
        from vllm.compilation.passes.inductor_pass import enable_fake_mode

        with self._cfg_ctx():
            # tp==1 (no distributed here) traces the collective to a no-op;
            # emit the exact node form a TP=2 engine graph carries instead.
            def fake_ar(inp):
                return torch.ops.vllm.all_reduce(inp, group_name="test-tp2")

            orig = f.tensor_model_parallel_all_reduce
            f.tensor_model_parallel_all_reduce = fake_ar

            @enable_fake_mode
            def _build():
                pr = f.ArNormQuantInt8Pattern(1e-6)
                # register WITH the composite extra_check: this is what the
                # pass does, and a wrong kwarg name in _decode_regime would
                # silently decline every site (measured 2026-10-22: the
                # all_reduce schema arg is 'tensor', not 'input').
                pr.extra_check = f._composite_check(pr.quant_op)
                pm_pass = PatternMatcherPass(pass_name="test_ar_norm_quant3")
                pm.register_replacement(
                    pr.pattern,
                    pr.replacement,
                    pr.get_inputs(),
                    pm.fwd_only,
                    pm_pass,
                    extra_check=pr.extra_check,
                )
                gm = pm.fwd_only(pr.pattern, pr.get_inputs())
                # inspect the PRE-rewrite graph here
                pre_ops = {
                    f.called_op(n)
                    for n in gm.graph.nodes
                    if n.op == "call_function"
                }
                # apply INSIDE the patch window: register_replacement's
                # exact re-match re-traces the pattern at apply time
                matched = pm_pass.apply(gm.graph)
                return gm, matched, pre_ops

            try:
                gm, matched, ops = _build()
            finally:
                f.tensor_model_parallel_all_reduce = orig
        assert f._AR_OP in ops, f"AR node missing from 3-way pattern: {ops}"
        assert f._FUSED_ADD_RMS_NORM_OP in ops
        assert any(
            o is not None and "dynamic_scaled_int8_quant" in str(o)
            for o in ops
        ), f"quant node missing: {ops}"
        assert matched >= 1, (
            "3-way pattern did not match its own traced chain "
            "(extra_check declining?)"
        )
        fused_ops = {
            f.called_op(n) for n in gm.graph.nodes if n.op == "call_function"
        }
        assert any(
            o is not None and "triton_ar_norm_quant_int8" in str(o)
            for o in fused_ops
        ), f"fused 3-way op absent after rewrite: {fused_ops}"

    def test_ar_fused_gemm_pattern_registers_and_fuses(self):
        """Increment 1 (research/ar-vol-count-2026-10-25): the motif
        ``AR -> norm -> fused quant+GEMM`` must rewrite to
        ``[3-way int8] -> [scaled_mm]`` -- the fused-GEMM node is what today's
        graphs carry (the megakernel hides the quant node, ETAPE-B1)."""
        _ensure_c_stubs()
        import torch._inductor.pattern_matcher as pm
        from torch._inductor.pattern_matcher import PatternMatcherPass

        import vllm.compilation.passes.fusion.ar_norm_quant_fusion as f
        from vllm.compilation.passes.inductor_pass import enable_fake_mode

        # force the quantization layer's op registration (fused quant+GEMM)
        import vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm  # noqa: F401

        with self._cfg_ctx():

            def fake_ar(inp):
                return torch.ops.vllm.all_reduce(inp, group_name="test-tp2")

            orig = f.tensor_model_parallel_all_reduce
            f.tensor_model_parallel_all_reduce = fake_ar
            try:

                @enable_fake_mode
                def _build():
                    pr = f.ArNormQuantFusedGemmPattern(1e-6)
                    pr.extra_check = f._composite_check(pr.quant_op)
                    pm_pass = PatternMatcherPass(pass_name="test_ar_fused_gemm")
                    pm.register_replacement(
                        pr.pattern,
                        pr.replacement,
                        pr.get_inputs(),
                        pm.fwd_only,
                        pm_pass,
                        extra_check=pr.extra_check,
                    )
                    gm = pm.fwd_only(pr.pattern, pr.get_inputs())
                    pre_ops = {
                        f.called_op(n)
                        for n in gm.graph.nodes
                        if n.op == "call_function"
                    }
                    matched = pm_pass.apply(gm.graph)
                    return gm, matched, pre_ops

                gm, matched, pre_ops = _build()
            finally:
                f.tensor_model_parallel_all_reduce = orig
        assert f._AR_OP in pre_ops, f"AR node missing: {pre_ops}"
        assert f._FUSED_ADD_RMS_NORM_OP in pre_ops
        assert any(
            o is not None and "triton_scaled_mm_fused_quant" in str(o)
            for o in pre_ops
        ), f"fused quant+GEMM node missing from the motif: {pre_ops}"
        assert matched >= 1, (
            "fused-GEMM motif did not match its own traced chain "
            "(extra_check declining, or the quantized-GEMM node form changed?)"
        )
        post_ops = {
            f.called_op(n) for n in gm.graph.nodes if n.op == "call_function"
        }
        assert any(
            o is not None and "triton_ar_norm_quant_int8" in str(o)
            for o in post_ops
        ), f"3-way op absent after rewrite: {post_ops}"
        assert any(
            o is torch.ops.vllm.triton_scaled_mm.default for o in post_ops
        ), f"plain scaled_mm absent after rewrite: {post_ops}"
        assert not any(
            o is torch.ops.vllm.triton_scaled_mm_fused_quant.default
            for o in post_ops
        ), f"fused quant+GEMM survived the rewrite: {post_ops}"

    def test_ar_fused_gemm_output_only_variant(self):
        """The residual-dead variant of the fused-GEMM motif must match too."""
        _ensure_c_stubs()
        import torch._inductor.pattern_matcher as pm
        from torch._inductor.pattern_matcher import PatternMatcherPass

        import vllm.compilation.passes.fusion.ar_norm_quant_fusion as f
        from vllm.compilation.passes.inductor_pass import enable_fake_mode

        import vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm  # noqa: F401

        with self._cfg_ctx():

            def fake_ar(inp):
                return torch.ops.vllm.all_reduce(inp, group_name="test-tp2")

            orig = f.tensor_model_parallel_all_reduce
            f.tensor_model_parallel_all_reduce = fake_ar
            try:

                @enable_fake_mode
                def _build():
                    pr = f.ArNormQuantFusedGemmOutputOnlyPattern(1e-6)
                    pr.extra_check = f._composite_check(pr.quant_op)
                    pm_pass = PatternMatcherPass(
                        pass_name="test_ar_fused_gemm_outonly"
                    )
                    pm.register_replacement(
                        pr.pattern,
                        pr.replacement,
                        pr.get_inputs(),
                        pm.fwd_only,
                        pm_pass,
                        extra_check=pr.extra_check,
                    )
                    gm = pm.fwd_only(pr.pattern, pr.get_inputs())
                    matched = pm_pass.apply(gm.graph)
                    return gm, matched

                gm, matched = _build()
            finally:
                f.tensor_model_parallel_all_reduce = orig
        assert matched >= 1, "output-only fused-GEMM variant did not match"
        post_ops = {
            f.called_op(n) for n in gm.graph.nodes if n.op == "call_function"
        }
        assert any(
            o is not None and "triton_ar_norm_quant_int8" in str(o)
            for o in post_ops
        ), f"3-way op absent after rewrite: {post_ops}"

    def test_ar_fused_gemm_matches_the_real_consumption(self):
        """REGRESSION TEST (research/ar-vol-count-2026-10-25, 2026-10-26): the
        motif must match the form the engine REALLY has -- the fused op's
        ``x_s`` output DEAD (the azp correction never runs on symmetric sites,
        so ``getitem(op, 1)`` is eliminated). The wiring tests above matched
        the motif against its OWN trace (which returns ``x_s``) and passed
        while the real engine matched ZERO sites: a test that mirrors the
        implementation proves nothing about the consumer's contract."""
        _ensure_c_stubs()
        import torch._inductor.pattern_matcher as pm

        import vllm.compilation.passes.fusion.ar_norm_quant_fusion as f
        from vllm.compilation.passes.inductor_pass import enable_fake_mode

        import vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm  # noqa: F401

        with self._cfg_ctx():

            def fake_ar(inp):
                return torch.ops.vllm.all_reduce(inp, group_name="test-tp2")

            def real_consumption(residual, input, weight, w_q, w_s):
                # scaled_mm/triton.py:apply_weights, verbatim: contiguous +
                # kwargs + the scale output unused (x_s dead)
                ar = fake_ar(input)
                rms, res_out = f.vllm.ir.ops.fused_add_rms_norm(
                    ar, residual, weight, 1e-6)
                out, x_s = torch.ops.vllm.triton_scaled_mm_fused_quant(
                    rms.contiguous(), w_q, scale_b=w_s,
                    out_dtype=torch.bfloat16, bias=None)
                return out, res_out, rms

            orig = f.tensor_model_parallel_all_reduce
            f.tensor_model_parallel_all_reduce = fake_ar
            try:

                @enable_fake_mode
                def _build():
                    pr = f.ArNormQuantFusedGemmScaleDeadPattern(1e-6)
                    inputs = [
                        pr.empty_bf16(5, 16),
                        pr.empty_bf16(5, 16),
                        pr.empty_fp32(16),
                        pr.empty(16, 8, dtype=torch.int8),
                        pr.empty_fp32(8, 1),
                    ]
                    gm = pm.fwd_only(real_consumption, inputs)
                    pr.extra_check = f._composite_check(pr.quant_op)
                    pm_pass = pm.PatternMatcherPass(pass_name="test_scale_dead")
                    pm.register_replacement(
                        pr.pattern, pr.replacement, pr.get_inputs(),
                        pm.fwd_only, pm_pass, extra_check=pr.extra_check,
                    )
                    torch._inductor.pattern_matcher._seen_patterns.clear()
                    return pm_pass.apply(gm.graph)

                matched = _build()
            finally:
                f.tensor_model_parallel_all_reduce = orig
        assert matched >= 1, (
            "the x_s-dead real consumption form did not match -- the motif is "
            "again out of sync with the engine's graph (2026-10-26 class)"
        )

    def test_pass_config_flags_exist(self):
        from vllm.config.compilation import PassConfig

        cfg = PassConfig()
        assert hasattr(cfg, "fuse_ar_norm_quant")
        assert hasattr(cfg, "fuse_norm_quant_triton")


class TestPatternPriority:
    """Regression for the v1 priority bug (69/80 sites stolen by 2-way AR+RMS
    patterns): with the ownership guard the 2-way must DECLINE the int8-quant
    sites, without it it consumes AR+norm and the 3-way never sees the chain."""

    def _chain_gm(self, f):
        import torch._inductor.pattern_matcher as pm

        from vllm.compilation.passes.inductor_pass import enable_fake_mode

        def fake_ar(inp):
            return torch.ops.vllm.all_reduce(inp, group_name="test-tp2")

        orig = f.tensor_model_parallel_all_reduce
        f.tensor_model_parallel_all_reduce = fake_ar

        @enable_fake_mode
        def _build():
            pr3 = f.ArNormQuantInt8Pattern(1e-6)
            return pm.fwd_only(pr3.pattern, pr3.get_inputs())

        try:
            return _build()
        finally:
            f.tensor_model_parallel_all_reduce = orig

    def test_2way_steals_without_guard_and_declines_with_it(self):
        _ensure_c_stubs()
        import torch._inductor.pattern_matcher as pm
        from torch._inductor.pattern_matcher import PatternMatcherPass

        import vllm.compilation.passes.fusion.ar_norm_quant_fusion as f
        from vllm.compilation.passes.inductor_pass import enable_fake_mode

        guard = pytest.importorskip(
            "vllm.compilation.passes.fusion.allreduce_rms_fusion"
        )._norm_output_not_int8_quant
        cfg_ctx = TestPatternWiring._cfg_ctx()
        import vllm  # noqa: F401 - vllm.ir.ops must be a resolvable name
        import vllm.ir.ops  # noqa: F401

        def make_2way(extra_check):
            # minimal stand-in for the AR+RMS 2-way patterns: same keying
            # (outputs at the norm nodes), same risk profile
            def pattern(residual, input, weight):
                rms, residual_out = vllm.ir.ops.fused_add_rms_norm(
                    input, residual, weight, 1e-6
                )
                return rms, residual_out

            def replacement(residual, input, weight):
                return input, residual

            pm_pass = PatternMatcherPass(pass_name="test_2way")

            @enable_fake_mode
            def _register():
                # example inputs must be created INSIDE fake mode
                inputs = [
                    torch.empty((5, 16), dtype=torch.bfloat16, device="cpu"),
                    torch.empty((5, 16), dtype=torch.bfloat16, device="cpu"),
                    torch.empty((16,), dtype=torch.float32, device="cpu"),
                ]
                pm.register_replacement(
                    pattern,
                    replacement,
                    inputs,
                    pm.fwd_only,
                    pm_pass,
                    extra_check=extra_check or (lambda m: True),
                )

            _register()
            return pm_pass

        with cfg_ctx:
            # without the guard: the 2-way consumes AR+norm (the v1 bug)
            gm = self._chain_gm(f)
            stolen = make_2way(None).apply(gm.graph)
            assert stolen >= 1, "2-way should steal without the guard (sanity)"

            # with the guard: it declines, and the 3-way then takes the chain
            gm = self._chain_gm(f)
            stolen = make_2way(guard).apply(gm.graph)
            assert stolen == 0, "guard failed: 2-way consumed a 3-way site"

            def fake_ar(inp):
                return torch.ops.vllm.all_reduce(inp, group_name="test-tp2")

            orig = f.tensor_model_parallel_all_reduce
            f.tensor_model_parallel_all_reduce = fake_ar

            @enable_fake_mode
            def _register3():
                pr3 = f.ArNormQuantInt8Pattern(1e-6)
                pr3.extra_check = f._composite_check(pr3.quant_op)
                pm_pass3 = PatternMatcherPass(pass_name="test_3way")
                pm.register_replacement(
                    pr3.pattern,
                    pr3.replacement,
                    pr3.get_inputs(),
                    pm.fwd_only,
                    pm_pass3,
                    extra_check=pr3.extra_check,
                )
                return pm_pass3

            try:
                pm_pass3 = _register3()
                matched3 = pm_pass3.apply(gm.graph)
            finally:
                f.tensor_model_parallel_all_reduce = orig
        assert matched3 >= 1, "3-way did not take the site the guard reserved"


class TestCollectiveDecision:
    """The frozen fused-vs-fallback decision must be voted on collectively
    (spec 3.7): a rank that decides alone can leave the peer spinning forever
    in a captured graph."""

    def _reset(self):
        import vllm.kernels.triton.ar_norm_quant as kk

        kk._decision = None
        kk._logged.clear()

    def test_asymmetric_comm_init_falls_back_everywhere(self, monkeypatch):
        import vllm.kernels.triton.ar_norm_quant as kk

        self._reset()
        votes = []

        class FakeGroup:
            pass

        def fake_all_reduce(tensor, op=None, group=None):
            votes.append(int(tensor.item()))
            # vote 1 (readiness): everyone ready; vote 2 (comm init): the
            # PEER failed -> MIN says no
            tensor.fill_(1 if len(votes) == 1 else 0)

        monkeypatch.setattr(kk, "_local_readiness", lambda: (True, "ready", FakeGroup()))
        monkeypatch.setattr(kk.torch.distributed, "all_reduce", fake_all_reduce)
        monkeypatch.setattr(
            kk, "ArNormQuantComm", lambda *a, **k: type("C", (), {"hidden": a[2], "rows": a[1]})()
        )
        try:
            enabled, reason, comm = kk.get_decision(8, 2048)
            assert len(votes) == 2, f"expected 2 collective votes, got {votes}"
            assert enabled is False, "asymmetric comm init must freeze fallback"
            assert comm is None
            assert "peer comm init failed" in reason
        finally:
            self._reset()

    def test_collective_failure_freezes_fallback(self, monkeypatch):
        import vllm.kernels.triton.ar_norm_quant as kk

        self._reset()

        class FakeGroup:
            pass

        def boom(tensor, op=None, group=None):
            raise RuntimeError("gloo timeout")

        monkeypatch.setattr(kk, "_local_readiness", lambda: (True, "ready", FakeGroup()))
        monkeypatch.setattr(kk.torch.distributed, "all_reduce", boom)
        try:
            enabled, reason, comm = kk.get_decision(8, 2048)
            assert enabled is False, "collective failure must freeze fallback"
            assert comm is None
        finally:
            self._reset()

    def test_rows_over_comm_buffer_falls_back_per_call(self, monkeypatch):
        import vllm.kernels.triton.ar_norm_quant as kk

        self._reset()

        class FakeComm:
            hidden = 2048
            rows = kk.MAX_ROWS

        try:
            kk._decision = {"enabled": True, "reason": "ready", "comm": FakeComm()}
            enabled, reason, comm = kk.get_decision(kk.MAX_ROWS + 1, 2048)
            assert enabled is False and comm is None
            assert "rows" in reason
            # in-regime calls still take the fused path
            enabled, _, comm = kk.get_decision(8, 2048)
            assert enabled is True and comm is not None
            # a different hidden falls back instead of mis-indexing the slots
            enabled, reason, comm = kk.get_decision(8, 4096)
            assert enabled is False and comm is None and "hidden" in reason
        finally:
            self._reset()

    def test_readiness_no_skips_nothing(self, monkeypatch):
        """Even a local 'no' must run the collective vote (BLOCKER-2 class)."""
        import vllm.kernels.triton.ar_norm_quant as kk

        self._reset()
        votes = []

        class FakeGroup:
            pass

        def fake_all_reduce(tensor, op=None, group=None):
            votes.append(int(tensor.item()))
            tensor.fill_(0)

        monkeypatch.setattr(kk, "_local_readiness", lambda: (False, "not ready", FakeGroup()))
        monkeypatch.setattr(kk.torch.distributed, "all_reduce", fake_all_reduce)
        try:
            enabled, reason, comm = kk.get_decision(8, 2048)
            # exactly 2 votes even for a local 'no': vote COUNTS must match
            # across ranks too, or the peer blocks in an unmatched collective
            assert votes == [0, 0], f"a local 'no' must still vote twice, got {votes}"
            assert enabled is False and comm is None
        finally:
            self._reset()


class TestFusedRegimeRowGate:
    """ETAPE-B3 row gate (research/ar-vol-count-2026-10-25, serie M): above
    FUSE_MAX_ROWS the one-stage kernel inherits a MEASURED regression (+2.3% at
    c128, 31.29 vs 27.74 us/call at 128 rows) -- and the eager chain must not
    answer decode sizes either (its ~7 extra launches per site are themselves a
    regression, cost model 2026-10-22). The two-stage chain (all-reduce + the
    rank-local norm+quant kernel) is what serves the out-of-regime rows."""

    def _reset(self):
        import vllm.kernels.triton.ar_norm_quant as kk

        kk._decision = None
        kk._logged.clear()

    @staticmethod
    def _tensors(rows: int, hidden: int = 2048):
        return (
            torch.zeros((rows, hidden), dtype=torch.int8),  # result
            torch.zeros((rows, hidden), dtype=torch.bfloat16),  # input
            torch.ones((hidden,), dtype=torch.float32),  # weight
            torch.zeros((rows, 1), dtype=torch.float32),  # scale
            torch.zeros((rows, hidden), dtype=torch.bfloat16),  # residual
        )

    def test_row_gate_splits_the_decode_regimes(self):
        import vllm.kernels.triton.ar_norm_quant as kk

        self._reset()

        class FakeComm:
            hidden = 2048
            rows = kk.MAX_ROWS

        try:
            kk._decision = {
                "enabled": True, "reason": "ready", "comm": FakeComm()}
            # c32 bucket: inside the measured regime -> fused
            enabled, _, comm = kk.get_decision(kk.FUSE_MAX_ROWS, 2048)
            assert enabled is True and comm is not None
            # c128 bucket: outside -> two-stage (the gate must split the two)
            enabled, reason, comm = kk.get_decision(128, 2048)
            assert enabled is False and comm is None
            assert str(kk.FUSE_MAX_ROWS) in reason, reason
        finally:
            self._reset()

    def test_two_stage_chain_serves_out_of_regime_decode_rows(
        self, monkeypatch
    ):
        """The branch choice per regime: one-stage fused kernel in-regime,
        AR + rank-local kernel above the gate, eager chain only at
        prefill-scale rows."""
        import vllm.kernels.triton.ar_norm_quant as kk

        self._reset()
        launches: list = []
        eager: list = []
        ar_calls: list = []

        class FakeComm:
            hidden = 2048
            rows = kk.MAX_ROWS

        def fake_launch(result, input, weight, scale, residual, normed,
                        epsilon, comm):
            launches.append(comm)

        def fake_eager(*args, **kwargs):
            eager.append(1)
            return args[1]

        def fake_ar(tensor):
            ar_calls.append(1)
            return tensor

        monkeypatch.setattr(kk, "_launch", fake_launch)
        monkeypatch.setattr(kk, "_fallback_norm_quant", fake_eager)
        monkeypatch.setattr(
            "vllm.distributed.tensor_model_parallel_all_reduce", fake_ar
        )
        kk._decision = {
            "enabled": True, "reason": "ready", "comm": FakeComm()}
        try:
            # c128 bucket: two-stage = the AR then the rank-local kernel
            result, inp, weight, scale, res = self._tensors(128)
            kk._ar_norm_quant_int8_impl(result, inp, weight, scale, 1e-6, res)
            assert ar_calls == [1], "the two-stage chain must reduce first"
            assert launches == [None], (
                f"two-stage must launch with comm=None, got {launches}")
            assert eager == [], "decode rows must never take the eager chain"

            # prefill-scale rows: the eager chain (outside the kernel regime)
            result, inp, weight, scale, res = self._tensors(kk.MAX_ROWS + 1)
            kk._ar_norm_quant_int8_impl(result, inp, weight, scale, 1e-6, res)
            assert len(eager) == 1, (
                "prefill-scale rows must take the eager chain")
            assert launches == [None], (
                "prefill-scale rows must not launch the kernel")
            assert ar_calls == [1, 1], (
                "every out-of-fused-regime call reduces first")

            # in-regime: the one-stage fused kernel, no AR call
            result, inp, weight, scale, res = self._tensors(8)
            kk._ar_norm_quant_int8_impl(result, inp, weight, scale, 1e-6, res)
            assert len(launches) == 2 and isinstance(launches[1], FakeComm), (
                f"in-regime rows must take the fused kernel, got {launches}")
            assert ar_calls == [1, 1], (
                "the fused kernel must absorb the all-reduce")
        finally:
            self._reset()
