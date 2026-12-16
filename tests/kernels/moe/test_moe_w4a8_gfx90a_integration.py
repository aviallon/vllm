# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU integration tests for the gfx90a W4A8-Int8 MoE seam (Phase B).

Runs the FULL seam stack — oracle selection -> CT method create/pack ->
modular kernel -> experts -> vendored HIP op — at a reduced scale
(E=16, hidden=256, intermediate=128, topk=4; the real Qwen4-35B shape is
E=256/H=2048/I=512/topk=8 and a full-model e2e is a separate project).
Synthetic int4 weights stand in for a checkpoint: they are produced by the
same quantizer the campaign used (symmetric int4, group-128, scale=max|w|/7,
code=clamp(round(w/s),-7,7)) and packed in the KERNEL nibble convention
(code>=0?code:code+16, decoded by moe_dq4 (nib^8)-8), so the bytes under test
are the checkpoint-format bytes the kernel consumes.

The numeric reference reads the CHECKPOINT (int4 codes as int8 [-8,7] + fp32
group-128 scales), never the packed bytes. The packed buffer's arrangement is
a load-time choice (v1 row-major, v2 tile-transposed, v5 = v2 + a pad hole,
w4a8_weight_layout() — v5 shipped), so a reference that decoded bytes would
re-implement the loader instead of checking it, and would keep agreeing with
a loader that packed the wrong layout. The bytes are pinned to the checkpoint
codes separately, by walking the DOCUMENTED address map backwards
(assert_packed_bytes_are_the_checkpoint_codes), so a wrong layout, nibble
convention or row order is named there rather than only felt as a delta.

Operator decision B (2026-12-08): the vendored HIP kernel serves ALL M — the
M<=8 batch gate and the Triton W4A16 fallback are REMOVED, and with them the
cross-path int8-vs-bf16 consistency test (there is no second path, hence no
boundary to compare). The three-way validation (campaign harness golden /
op / fork reference) in the gpu-test session replaces it. The kernel's OWN
M-aware rule (fused/separate, MODE, BM) is the scaling mechanism.

Validation discipline mirrors tools/test_indexing.cpp of the kernel repo:
pre-flight (the op's own TORCH_CHECK contract) + mutation (a flipped nibble
or scale of a FORCED-selected expert MUST change the output beyond the
atomic-noise floor — a gate that cannot fail proves nothing).
"""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
    _W4A8_V2_KBB,
    _W4A8_V2_RB,
    _w13_interleave_index,
    w4a8_weight_layout,
)


def _hip_op_available() -> bool:
    """torch.cuda.is_available() is True even without a GPU on ROCm builds
    (the campaign's CPU gotcha), so probe a real device + the op."""
    try:
        if not torch.cuda.is_available():
            return False
        torch.cuda.get_device_properties(0)
        _ = torch.ops._rocm_C.moe_w4a8_moe_gfx90a
        return True
    except Exception:
        return False


pytestmark = (
    []
    if _hip_op_available()
    else [pytest.skip("gfx90a W4A8 HIP op unavailable", allow_module_level=True)]
)

E, H, IM, TOPK, GROUP = 16, 256, 128, 4, 128


# ---------------------------------------------------------------------------
# Synthetic checkpoint weights: the campaign quantizer, in Python.
# ---------------------------------------------------------------------------


def quantize_rows(rows: torch.Tensor):
    """Symmetric int4 group-128: returns (int4 values [-8,7] int8, fp32
    scales [R, K/128]) — scale = max|w|/7, code = clamp(round(w/s), -7, 7)."""
    r, k = rows.shape
    g = rows.reshape(r, k // GROUP, GROUP).to(torch.float32)
    amax = g.abs().amax(dim=-1, keepdim=True)
    s = torch.where(amax > 0, amax / 7.0, torch.ones_like(amax))
    code = torch.clamp(torch.round(g / s), -7, 7)
    return code.reshape(r, k).to(torch.int8), s.reshape(r, k // GROUP)


def make_synthetic_weights(seed: int, device: str = "cuda"):
    """Synthetic checkpoint tensors in the CT W4A8-Int8 loader format:
    unpacked int8 [-8,7] weights + fp32 group-128 scales (vLLM-convention
    logical w13 rows: n < I = gate n, n >= I = up n-I). The quantizer works
    per 2-D [R, K] matrix; the expert tensors are flattened for it and
    reshaped back."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w13 = torch.randn(E, 2 * IM, H, generator=gen) * 0.5
    w2 = torch.randn(E, H, IM, generator=gen) * 0.5
    w13_q, w13_s = quantize_rows(w13.reshape(E * 2 * IM, H))
    w2_q, w2_s = quantize_rows(w2.reshape(E * H, IM))
    return (
        w13_q.reshape(E, 2 * IM, H).to(device),
        w2_q.reshape(E, H, IM).to(device),
        w13_s.reshape(E, 2 * IM, H // GROUP).to(device, torch.float32),
        w2_s.reshape(E, H, IM // GROUP).to(device, torch.float32),
    )


def dequant_codes(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """[E, N, K] int4 values as int8 [-8,7] + [E, N, K/G] fp32 -> fp32 [E, N, K].

    The checkpoint's own representation, so this dequantization owes nothing
    to the packed buffer's layout."""
    return codes.to(torch.float32) * scales.repeat_interleave(GROUP, dim=-1)


def decode_packed(packed: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """[E, ...] packed bytes -> [E, n, k] int4 codes [-8,7], by ADDRESS MAP.

    Walks the layout the active one documents (FORMAT-V2.md §3, FORMAT-V5.md
    §1) from first principles — the byte holding codes (n, 2*kb) and
    (n, 2*kb+1) sits at

      v1     [e][n][kb]
      v2/v5  region (e, n//RB) at kt*RB*KBB + (n%RB)*KBB + (kb%KBB),
             kt = kb//KBB, RB = 64, KBB = 32, plus `pad` never-read bytes
             appended to every region

    — rather than reusing the packer's reshapes, so this is an independent
    decode and not a mirror of `_to_w4a8_tiled`. Nibbles are read with the
    KERNEL convention: low nibble = even k, code = (nib ^ 8) - 8.
    """
    layout, _, pad = w4a8_weight_layout()
    e, kb = packed.shape[0], k // 2
    rb, kbb = _W4A8_V2_RB, _W4A8_V2_KBB
    region = (kb // kbb) * rb * kbb
    want = e * (n * kb if layout == "v1" else (n // rb) * (region + pad))
    assert packed.numel() == want, (
        f"decode_packed: {packed.numel()} bytes is not layout {layout!r}'s "
        f"{want} for E={e} N={n} K={k}"
    )
    if layout == "v1":
        by = packed.reshape(e, n, kb)
    else:
        ns, kbs = (
            torch.arange(n, device=packed.device),
            torch.arange(kb, device=packed.device),
        )
        off = (kbs // kbb) * rb * kbb + (ns % rb)[:, None] * kbb + (kbs % kbb)[None, :]
        base = ((ns // rb) * (region + pad))[:, None]
        by = packed.reshape(e, -1)[:, (base + off).reshape(-1)].reshape(e, n, kb)
    b = by.to(torch.int16)
    lo = ((b & 0xF) ^ 8) - 8
    hi = (((b >> 4) & 0xF) ^ 8) - 8
    return torch.stack([lo, hi], dim=-1).reshape(e, n, k)


def assert_packed_bytes_are_the_checkpoint_codes(
    packed: torch.Tensor, n: int, k: int, codes_permuted: torch.Tensor, what: str
):
    """Control independent of the numeric reference: the packed buffer IS the
    checkpoint's codes, under whichever layout the loader selected.

    `codes_permuted` is the checkpoint tensor in the row order the kernel
    reads (w13: the interleave; w2: as given). A packer that emitted another
    layout, another nibble convention or the wrong row order fails HERE, with
    the layout named, instead of surfacing only as a numeric delta — which a
    matching-but-wrong pair of packer/kernel would not even produce.
    """
    got = decode_packed(packed, n, k)
    want = codes_permuted.to(torch.int16)
    assert torch.equal(got, want), (
        f"{what}: the packed buffer does not decode to the checkpoint's codes "
        f"under layout {w4a8_weight_layout()[0]} "
        f"({int((got != want).sum())} of {want.numel()} codes differ)"
    )


def per_token_int8(x: torch.Tensor):
    """The kernel's act_quant math: s = max|x|/127 per token (0 -> 1),
    q = clamp(round(x/s), -127, 127)."""
    m = x.to(torch.float32).abs().amax(dim=-1, keepdim=True)
    s = torch.where(m > 0, m / 127.0, torch.ones_like(m))
    q = torch.clamp(torch.round(x.to(torch.float32) / s), -127, 127)
    return q.to(torch.int8), s


def reference_w4a8(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_codes: torch.Tensor,
    w13_s: torch.Tensor,
    w2_codes: torch.Tensor,
    w2_s: torch.Tensor,
):
    """fp32 emulation of the vendored kernel's fused pipeline, including
    its int8 intermediate format (per-32-column-group symmetric + fp32
    scales) — the same format the CPU reference in moe_w4a8.hip mirrors.

    The weights are the CHECKPOINT's int4 codes in vLLM's logical row order
    (gate j at row j, up j at row I+j) with the checkpoint's scales, so the
    kernel's own row interleave is on trial here rather than restated."""
    m, k = x.shape
    total = m * TOPK
    xq, xs = per_token_int8(x)
    w13 = dequant_codes(w13_codes, w13_s)  # [E, 2I, K], checkpoint row order
    w2d = dequant_codes(w2_codes, w2_s)  # [E, K, I]
    out = torch.zeros(m, k, dtype=torch.float32, device=x.device)
    for t in range(total):
        token, j = divmod(t, TOPK)
        e = int(topk_ids[token, j])
        xrow = xq[token].to(torch.float32) * xs[token, 0]
        # gemm1: ALL 2I columns of expert e for this token's quantized row.
        # (An earlier version dotted xrow with a single physical row — a
        # scalar, one gate/up pair instead of the I pairs — and shape-errored
        # at the reshape below; found by the session-8 bisect.)
        c1 = w13[e].to(torch.float32) @ xrow  # [2I]
        # checkpoint rows: gate j at row j, up j at row I + j
        gate = c1[:IM]
        up = c1[IM:]
        y = torch.nn.functional.silu(gate) * up  # [I]
        # int8 intermediate, per-32-column-group symmetric + fp32 scales
        y32 = y.reshape(IM // 32, 32)
        yamax = y32.abs().amax(dim=-1, keepdim=True)
        ys = torch.where(yamax > 0, yamax / 127.0, torch.ones_like(yamax))
        yq = torch.clamp(torch.round(y32 / ys), -127, 127)
        y_deq = (yq * ys).reshape(IM).to(torch.float32)
        # w2d[e] is [K, I] (dequant of the packed [E, K, I/2]); the
        # contraction is over I, so the transpose is required — the campaign
        # CPU reference computes acc[n] = sum_i y[i] * w2[e][n][i].
        acc = y_deq @ w2d[e].to(torch.float32).T
        out[token] += topk_weights[token, j] * acc
    return out.to(x.dtype)


def route(m: int, seed: int, device: str = "cuda"):
    gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
    x = torch.randn(m, H, generator=gen, dtype=torch.float32)
    topk_ids = torch.randint(0, E, (m, TOPK), generator=gen, dtype=torch.int32)
    topk_weights = torch.rand(m, TOPK, generator=gen, dtype=torch.float32)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return x.to(device), topk_ids.to(device), topk_weights.to(device)


def pack_for_op(w13_q, w2_q, w13_s, w2_s):
    """Run the seam's packing branch (the same function the CT method calls
    at load time) and return the op-facing tensors."""
    from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
        convert_to_w4a8_int8_moe_format_gfx90a,
    )

    return convert_to_w4a8_int8_moe_format_gfx90a(w13_q, w2_q, w13_s, w2_s, GROUP)


def run_kernel(out, x, topk_ids, topk_weights, p13, s13, p2, s2):
    """The op, told the layout id/pad the LOADER materialised.

    The packer materialises whatever w4a8_weight_layout() selects (v5 by
    default since wave 12) and the op validates the buffer's numel against the
    id it is handed, so both sides read that one function — as
    Gfx90aW4A8Int8Experts.apply does. Omitting them meant the op was asked to
    read v5 bytes as v1 and refused every call.
    """
    from vllm import _custom_ops

    _, layout, pad = w4a8_weight_layout()
    _custom_ops.moe_w4a8_moe_gfx90a(
        out, x, topk_ids, topk_weights, p13, s13, p2, s2, TOPK, layout, pad
    )
    return out


def run_op(x, topk_ids, topk_weights, w13_q, w2_q, w13_s, w2_s):
    p13, p2, s13, s2 = pack_for_op(w13_q, w2_q, w13_s, w2_s)
    return run_kernel(torch.empty_like(x), x, topk_ids, topk_weights, p13, s13, p2, s2)


def rel_dev(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.to(torch.float32)
    b = b.to(torch.float32)
    denom = b.abs().amax().clamp(min=1e-6)
    return ((a - b).abs().amax() / denom).item()


# ---------------------------------------------------------------------------
# 1. The op matches the kernel's own pipeline emulation.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [1, 4, 8])
def test_op_matches_reference(m):
    w13_q, w2_q, w13_s, w2_s = make_synthetic_weights(seed=m)
    x, topk_ids, topk_weights = route(m, seed=m)
    got = run_op(x, topk_ids, topk_weights, w13_q, w2_q, w13_s, w2_s)
    ref = reference_w4a8(x, topk_ids, topk_weights, w13_q, w13_s, w2_q, w2_s)
    dev = rel_dev(got, ref)
    print(f"M={m}: op-vs-reference max relative deviation = {dev:.3e}")
    # fp32 accumulation-order + int8 rounding-boundary differences only.
    assert dev < 1e-3, f"M={m}: deviation {dev} exceeds 1e-3"
    if m == 1:
        # The bytes the loader emitted are the checkpoint's codes (checked
        # once — packing does not depend on M).
        p13, p2, _, _ = pack_for_op(w13_q, w2_q, w13_s, w2_s)
        idx = _w13_interleave_index(IM, p13.device)
        assert_packed_bytes_are_the_checkpoint_codes(
            p13, 2 * IM, H, w13_q[:, idx, :], "w13"
        )
        assert_packed_bytes_are_the_checkpoint_codes(p2, H, IM, w2_q, "w2")


# ---------------------------------------------------------------------------
# 2. Mutation: the op must consume what it is given (gate discrimination).
# ---------------------------------------------------------------------------


def test_mutation_flipped_code_changes_output():
    """The op consumes the weights it is given (gate discrimination).

    Restructured 2026-12-08 (operator D2) after session #13 proved the old
    form a false-negative machine: it required the clean-vs-mutated OUTPUT
    delta to exceed 1e-3, but the kernel's int8 intermediate quantization
    absorbs a weight change EXACTLY — a CPU probe on this data predicted
    rel = 0.000e+00 for a nibble flip at [e,0,0] (y[0] moves 0.054 while its
    group scale is 2.631, so yq[0] = -0.0 before and after). The old
    assertion blamed the op for a mutation the pipeline cannot see.

    The mutation is expressed on the CHECKPOINT codes (one code moved by one),
    the representation the reference reads: repacking it puts the loader's
    nibble encode and the kernel's nibble decode on trial together, which a
    reference reading codes cannot see by construction.

    Form: (1) the kernel's own emulation must PREDICT the mutation moves the
    output — a leverage-less site is a TEST bug, refused loudly; (2) the op on
    the repacked mutated codes must track the emulation on the SAME mutated
    weights. If the op ignored the buffer (zeros/stale memory) it would return
    the clean output and deviate from the mutated reference by ~rel_pred,
    which the 1e-3 gate catches.
    """
    w13_q, w2_q, w13_s, w2_s = make_synthetic_weights(seed=7)
    x, topk_ids, topk_weights = route(4, seed=7)
    # FORCE the routing onto the mutated expert (operator amendment): a
    # mutation only bites if the routing deterministically selects it.
    e = 1
    topk_ids[0, 0] = e

    # Site from the CPU site probe on this exact data: 70 of the 1024 sampled
    # sites bite; [1,184,224] is the strongest, predicted at rel=6.6e-03 —
    # above the 1e-3 gate, far above the ~1e-7 atomic-noise floor. Its code is
    # -1, so moving it to 0 stays inside the format's [-7,7].
    site = (e, 184, 224)
    mutated = w13_q.clone()
    assert mutated[site] < 7, f"mutation site {site} would leave [-7,7]"
    mutated[site] += 1
    p13, p2, s13, s2 = pack_for_op(mutated, w2_q, w13_s, w2_s)

    ref_clean = reference_w4a8(x, topk_ids, topk_weights, w13_q, w13_s, w2_q, w2_s)
    ref_mut = reference_w4a8(x, topk_ids, topk_weights, mutated, w13_s, w2_q, w2_s)
    rel_pred = rel_dev(ref_mut, ref_clean)
    assert rel_pred > 1e-3, (
        f"the mutation at {site} has NO leverage through the kernel's "
        f"own pipeline (emulation predicts rel={rel_pred:.3e}) — TEST bug: "
        "the int8 intermediate quantization absorbs small weight changes "
        "exactly; pick a site the emulation predicts moves the output"
    )

    out = run_kernel(torch.empty_like(x), x, topk_ids, topk_weights, p13, s13, p2, s2)
    # Consumption proof: the op must track the emulation on the SAME mutated
    # weights — same 1e-3 gate as test_op_matches_reference (fp32
    # accumulation-order + int8 rounding-boundary differences only).
    dev = rel_dev(out, ref_mut)
    assert dev < 1e-3, (
        "op deviates from the emulation on the mutated weights "
        f"(rel={dev:.3e}) — the op is not consuming the weights it "
        "was given"
    )


def test_mutation_corrupted_scale_changes_output():
    w13_q, w2_q, w13_s, w2_s = make_synthetic_weights(seed=8)
    x, topk_ids, topk_weights = route(4, seed=8)
    # Same forced-routing discipline as the code mutation.
    e = 1
    topk_ids[0, 0] = e
    clean = run_op(x, topk_ids, topk_weights, w13_q, w2_q, w13_s, w2_s)

    p13, p2, s13, s2 = pack_for_op(w13_q, w2_q, w13_s, w2_s)
    s13m = s13.clone()
    s13m[e, 0, 0] *= 2.0  # double the forced expert's first-row scale
    out = run_kernel(torch.empty_like(x), x, topk_ids, topk_weights, p13, s13m, p2, s2)
    # Relative-difference threshold — see the code-mutation test for why.
    rel = (clean.float() - out.float()).abs().amax().item() / (
        clean.float().abs().amax().item() or 1.0
    )
    assert rel > 1e-3, (
        "a corrupted weight scale of a FORCED-selected expert did not change "
        f"the output beyond atomic noise (rel={rel:.3e})"
    )


# ---------------------------------------------------------------------------
# 3. The full integrated stack (decision B): every M through the kernel.
#    The earlier cross-path int8-vs-bf16 consistency test is GONE — decision
#    B removed the second (W4A16) path, so there is no boundary to compare;
#    the three-way validation (campaign harness / op / fork reference) in the
#    session replaces it.
# ---------------------------------------------------------------------------


def assert_installed_scales_match_checkpoint(layer, w13_s, w2_s, intermediate):
    """F-A gate: the scales the CT registration installed must equal the
    CHECKPOINT scales permuted by the w13 interleave index, and be live.

    The expectation is computed from the checkpoint tensors, independent of
    the layer's own readback. Feeding the installed scales to BOTH the op and
    the reference (the pre-fix form of the method-stack test) hides a failed
    scale-install: both sides would share the same wrong scales and still
    match. The numeric reference below reads the CHECKPOINT's codes and
    scales, so a wrong install also shows up as a delta; this gate is what
    names it. CPU twin (mutation-proven):
    tests/quantization/test_w4a8_int8_gfx90a_seam.py::
    test_ct_gfx90a_registration_installs_permuted_live_scales.
    """
    from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
        _w13_interleave_index,
    )
    from vllm.model_executor.utils import get_live_param

    idx = _w13_interleave_index(intermediate, w13_s.device)
    expect_s13 = w13_s[:, idx, :].contiguous()
    assert torch.equal(layer.w13_weight_scale, expect_s13), (
        "CT registration did not install the row-permuted w13 scales "
        "(the scale-install landmine)"
    )
    assert torch.equal(layer.w2_weight_scale, w2_s), (
        "CT registration altered the w2 scales (must stay unpermuted)"
    )
    assert get_live_param(layer, "w13_weight_scale") is not None, (
        "w13_weight_scale is retired/absent — the experts read it live"
    )
    assert get_live_param(layer, "w2_weight_scale") is not None, (
        "w2_weight_scale is retired/absent — the experts read it live"
    )


def test_method_stack_all_M_through_kernel():
    """The FULL seam stack at reduced scale: CT method create/pack/modular
    kernel, then apply() at M=4 and M=12. Decision B routes BOTH through the
    vendored kernel (no W4A16 fallback), so each is checked against the W4A8
    reference — the proof is the numeric match, not a call counter.

    The scale-install landmine is gated independently of the numeric match:
    assert_installed_scales_match_checkpoint compares the installed scales to
    the checkpoint scales permuted by the interleave index (and requires them
    live), while the numeric reference reads the checkpoint's own codes and
    scales — so a failed install cannot pass vacuously with both sides sharing
    the same wrong scales."""
    from compressed_tensors.quantization import (
        QuantizationArgs,
        QuantizationStrategy,
        QuantizationType,
    )

    # Two process-wide resolutions the engine performs and a standalone stack
    # test must perform itself: the modular kernel's workspaces (WorkspaceManager,
    # measured in session w4a8-int-gpu2) and the checkpoint's activation rotation,
    # which CompressedTensorsConfig.get_quant_method resolves for every process
    # that builds a layer -- `signs_tensor` raises on an unconfigured process,
    # because None is the right answer for an unrotated checkpoint and the
    # silent-garbage answer for a rotated one. These weights carry no rotation.
    from vllm.model_executor.layers.fused_moe.experts import w4a8_act_rot
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.device("cuda"))
    w4a8_act_rot.configure(None)

    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig as _FMC,
    )
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEParallelConfig as _FMPC,
    )
    from vllm.model_executor.layers.fused_moe.config import (
        RoutingMethodType as _RMT,
    )
    from vllm.model_executor.layers.fused_moe.experts.w4a8_hip_gfx90a_moe import (
        Gfx90aW4A8Int8Experts as _GE,
    )
    from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
        W4A8Int8MoeBackend as _WB,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a8_int8 import (  # noqa E501
        CompressedTensorsW4A8Int8MoEMethod as _Method,
    )

    par = _FMPC(
        tp_size=1,
        pcp_size=1,
        dp_size=1,
        ep_size=1,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=False,
        all2all_backend="none",
        enable_eplb=False,
    )
    moe_cfg = _FMC(
        num_experts=E,
        experts_per_token=TOPK,
        hidden_dim=H,
        intermediate_size=IM,
        num_local_experts=E,
        num_logical_experts=E,
        activation=MoEActivation.SILU,
        device=torch.device("cuda"),
        routing_method=_RMT.Renormalize,
        moe_parallel_config=par,
        in_dtype=torch.bfloat16,
    )
    weight_quant = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.GROUP,
        group_size=GROUP,
        symmetric=True,
        dynamic=False,
    )
    input_quant = QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.TOKEN,
        dynamic=True,
        symmetric=True,
    )
    method = _Method(weight_quant, input_quant, moe_cfg)
    assert method.backend is _WB.GFX90A_HIP
    assert method.experts_cls is _GE

    # A stub layer carrying what the method touches (the real host is
    # RoutedExperts; its quant_method plumbing is exercised in production).
    # Default device cuda so create_weights puts the parameters where the
    # kernels read them (and the quant config's scale tensors stay on device).
    layer = torch.nn.Module()
    layer._expert_routing_tables = lambda: None
    layer.activation = MoEActivation.SILU
    layer.global_num_experts = E
    layer.expert_map = None
    layer.apply_router_weight_on_input = False
    # Set/restore the default device manually: this torch build's
    # set_default_device did not return the context manager (measured in
    # session w4a8-int-gpu1), and leaving it set poisons every later test
    # (a cpu generator under a cuda default device raises).
    prev_device = torch.get_default_device()
    torch.set_default_device("cuda")
    try:
        method.create_weights(
            layer,
            num_experts=E,
            hidden_size=H,
            intermediate_size_per_partition=IM,
            params_dtype=torch.bfloat16,
        )
    finally:
        torch.set_default_device(prev_device)

    # Synthetic checkpoint weights in the loader format (unpacked int8 +
    # fp32 group-128 scales, logical vLLM row order).
    w13_q, w2_q, w13_s, w2_s = make_synthetic_weights(seed=31)
    with torch.no_grad():
        layer.w13_weight.copy_(w13_q.cpu())
        layer.w2_weight.copy_(w2_q.cpu())
        layer.w13_weight_scale.copy_(w13_s.cpu())
        layer.w2_weight_scale.copy_(w2_s.cpu())
    assert layer.w13_weight_scale.dtype == torch.float32
    method.process_weights_after_loading(layer)
    assert layer.w13_weight_packed.dtype == torch.uint8
    layout, _, pad = w4a8_weight_layout()
    if layout == "v1":
        expect_shape = (E, 2 * IM, H // 2)
    else:
        # The tiled buffer: [E, N/RB, region], plus the v5 hole per region.
        region = ((H // 2) // _W4A8_V2_KBB) * _W4A8_V2_RB * _W4A8_V2_KBB
        expect_shape = (E, (2 * IM) // _W4A8_V2_RB, region + pad)
    assert layer.w13_weight_packed.shape == expect_shape, (
        f"{layout}: packed w13 is {tuple(layer.w13_weight_packed.shape)}, "
        f"expected {expect_shape}"
    )
    # F-A: independent scale-install gate.
    assert_installed_scales_match_checkpoint(layer, w13_s, w2_s, IM)

    w13_p = layer.w13_weight_packed.data
    w2_p = layer.w2_weight_packed.data
    idx = _w13_interleave_index(IM, w13_p.device)
    assert_packed_bytes_are_the_checkpoint_codes(
        w13_p, 2 * IM, H, w13_q[:, idx, :], "stack w13"
    )
    assert_packed_bytes_are_the_checkpoint_codes(w2_p, H, IM, w2_q, "stack w2")

    # M = 4: the HIP path. Compare against the W4A8 reference (int8 acts),
    # fed the checkpoint's codes and scales.
    x4, ids4, tw4 = route(4, seed=31)
    x4 = x4.to(torch.bfloat16)  # the production activation dtype
    out4 = method.apply(layer, x4, tw4, ids4, None, None)
    ref4 = reference_w4a8(x4, ids4, tw4, w13_q, w13_s, w2_q, w2_s)
    dev4 = rel_dev(out4, ref4)
    print(f"stack M=4 (HIP): deviation vs W4A8 reference = {dev4:.3e}")
    assert dev4 < 1e-3

    # M = 12: decision B routes EVERY M through the kernel (the W4A16
    # fallback is gone), so this is the SAME HIP path as M=4 — a
    # prefill-scale batch. Same reference, same tolerance.
    x12, ids12, tw12 = route(12, seed=32)
    x12 = x12.to(torch.bfloat16)
    out12 = method.apply(layer, x12, tw12, ids12, None, None)
    ref12 = reference_w4a8(x12, ids12, tw12, w13_q, w13_s, w2_q, w2_s)
    dev12 = rel_dev(out12, ref12)
    print(
        f"stack M=12 (kernel, prefill-scale): deviation vs W4A8 reference = {dev12:.3e}"
    )
    assert dev12 < 1e-3
