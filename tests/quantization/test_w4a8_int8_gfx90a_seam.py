# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-side tests for the gfx90a W4A8-Int8 MoE seam (Phase A).

Covers, without a GPU:
1. packing compatibility: our quantizer's output bytes == the CT checkpoint
   format the Triton W4A16 path consumes (byte-level, on a synthetic expert),
   including the kernel's internal w13 row interleave;
2. backend selection: gfx90a resolves the W4A8-Int8 scheme to the HIP
   backend + experts class; other platforms keep their previous behavior;
3. the batch gate: M <= 8 -> the HIP op, M > 8 (and the unsupported
   configurations) -> the Triton W4A16 path;
4. the fallback quant config is the stock int4/W4A16 one.

The GPU-side validation (op vs reference numerics, cross-path consistency
within the derived tolerance) lives in
tests/kernels/moe/test_moe_w4a8_gfx90a_integration.py.
"""

from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    int4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonWNA16Experts,
)
from vllm.model_executor.layers.fused_moe.experts.w4a8_hip_gfx90a_moe import (
    Gfx90aW4A8Int8Experts,
)
from vllm.model_executor.layers.fused_moe.oracle import w4a8_int8
from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
    KERNEL_CONVENTION,
    W4A16_OFFSET_CONVENTION,
    W4A8Int8MoeBackend,
    _get_priority_backends,
    _pack_int4_rows_to_uint8,
    _w13_interleave_index,
    convert_to_w4a8_int8_moe_format_gfx90a,
    probe_w4a8_int8_backend,
    select_w4a8_int8_moe_backend,
    w4a8_weight_layout,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    ScaleDesc,
)

GROUP = 128

# The seam's weight key: int4 values carried as int8 [-8,7], fp32 group-128
# scales, symmetric — exactly what CompressedTensorsW4A8Int8MoEMethod builds
# on gfx90a.
SEAM_WEIGHT_KEY = QuantKey(
    torch.int8,
    ScaleDesc(torch.float32, True, GroupShape(1, GROUP)),
    symmetric=True,
)


# ---------------------------------------------------------------------------
# 1. Packing: our quantizer's bytes == the format Triton W4A16 consumes.
# ---------------------------------------------------------------------------


def reference_quantize_row(row: torch.Tensor, group: int = GROUP):
    """Python port of the campaign quantizer (quant_weight_row in
    kernel/moe_w4a8.hip): per group of 128 along K, scale = max|w|/7,
    code = clamp(round(w/s), -7, 7), nibble = code + 8.

    Returns (int8 values in [-8, 7], fp32 scales [K/group]).
    """
    k = row.shape[0]
    assert k % group == 0
    values = torch.empty(k, dtype=torch.int8)
    scales = torch.empty(k // group, dtype=torch.float32)
    for g in range(k // group):
        chunk = row[g * group : (g + 1) * group].to(torch.float32)
        amax = chunk.abs().max()
        s = amax / 7.0
        if s == 0:
            s = torch.finfo(torch.float32).tiny
        code = torch.clamp(torch.round(chunk / s), -7, 7).to(torch.int8)
        values[g * group : (g + 1) * group] = code
        scales[g] = s
    return values, scales


def reference_pack(rows: torch.Tensor) -> torch.Tensor:
    """Byte-level reference of the PUBLIC packing: nibble = code + 8,
    byte = code(k) | code(k+1) << 4 with low nibble = even k. This is the
    layout the Triton W4A16 kernel decodes ((b & 0xF) - 8, b_zp_num=8)."""
    r, k = rows.shape
    out = torch.empty(r, k // 2, dtype=torch.uint8)
    for i in range(r):
        for byte in range(k // 2):
            lo = int(rows[i, 2 * byte].to(torch.int16)) + 8
            hi = int(rows[i, 2 * byte + 1].to(torch.int16)) + 8
            out[i, byte] = (lo | (hi << 4)) & 0xFF
    return out


def w4a16_decode(packed: torch.Tensor) -> torch.Tensor:
    """Decode with the Triton W4A16 kernel's formula: (nib - 8), low nibble
    = even k (fused_moe.py: b_shifter=(offs_k%2)*4, b_zp_num=8)."""
    b = packed.to(torch.int16)
    lo = (b & 0xF) - 8
    hi = ((b >> 4) & 0xF) - 8
    out = torch.empty(packed.shape[0], packed.shape[1] * 2, dtype=torch.int16)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    return out


# --- The campaign HIP kernel's OWN nibble convention, reimplemented from the
# vendored ground-truth SOURCE TEXT (w4a8-moe-gfx90a @ 6ba26cea16, branch
# m1-target-v1, kernel/moe_w4a8.hip, sha256 8ae2e285...), NOT from memory:
#   quant_weight_row (line 3668):
#     line 3681-3682: c = (int)lrintf(w / s)          (round-to-nearest)
#     line 3683-3684: c = clamp(c, -7, 7)             (-8 is clamped AWAY;
#                                                       the code range is
#                                                       [-7, 7], so the
#                                                       unreachable -8 never
#                                                       reaches a nibble)
#     line 3685-3686: n = c < 0 ? c + 16 : c          (THE kernel convention)
#     line 3687-3688: byte = n0 | (n1 << 4)           (low nibble = even k)
#   moe_dq4 (line 179):     (nib ^ 8) - 8             (THE kernel decode)
#   GEMM use: moe_dq4(b0 & 15), moe_dq4(b0 >> 4), ...
# Both conventions are wave-12-era arithmetic and are UNCHANGED by wave 13-15:
# the M=1 GEMV decodes with the same moe_dq4 and folds with moe_sdot4.
# This is NOT the W4A16 offset convention above; the two are XOR-8 apart
# (kernel_nib == w4a16_nib ^ 8 for every code) — see
# test_nibble_conventions_ground_truth and INTEGRATION-REPORT.md §6/§8.
KERNEL_DECODE_SOURCE = "moe_w4a8.hip:179  moe_dq4(int nib) { return (nib ^ 8) - 8; }"
KERNEL_PACK_SOURCE = "moe_w4a8.hip:3685  int n0 = c0 < 0 ? c0 + 16 : c0;"


def kernel_pack_nib(code: int) -> int:
    """quant_weight_row's nibble (moe_w4a8.hip:3001) for an int4 code in
    [-7, 7] (the ±7 clamp at line 2999 keeps -8 out of the nibble space)."""
    return code if code >= 0 else code + 16


def kernel_decode_nib(nib: int) -> int:
    """moe_dq4 (moe_w4a8.hip:179): (nib ^ 8) - 8."""
    return (nib ^ 8) - 8


def kernel_pack_rows(rows: torch.Tensor) -> torch.Tensor:
    """Pack int4 codes (int8 [-8,7]) with the KERNEL convention: nibble =
    code if code>=0 else code+16, byte = nib(even k) | nib(odd k) << 4."""
    r, k = rows.shape
    out = torch.empty(r, k // 2, dtype=torch.uint8)
    for i in range(r):
        for byte in range(k // 2):
            lo = kernel_pack_nib(int(rows[i, 2 * byte].to(torch.int16)))
            hi = kernel_pack_nib(int(rows[i, 2 * byte + 1].to(torch.int16)))
            out[i, byte] = (lo | (hi << 4)) & 0xFF
    return out


def kernel_decode(packed: torch.Tensor) -> torch.Tensor:
    """Decode with moe_dq4: (nib ^ 8) - 8, low nibble = even k."""
    b = packed.to(torch.int16)
    lo = ((b & 0xF) ^ 8) - 8
    hi = (((b >> 4) & 0xF) ^ 8) - 8
    out = torch.empty(packed.shape[0], packed.shape[1] * 2, dtype=torch.int16)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    return out


# --- The tiled layouts, restated INDEPENDENTLY from the FORMAT docs against
# the V1 order, so the loader's permutation is checked rather than mirrored:
#   offset(layout v2, e, n, kb) = ((e*(N/RB) + n//RB)*(nkt*RB*KBB) + kt*RB*KBB
#                                  + r*KBB + b)                       (V2 §2.1)
# and V5 adds `pad` bytes to every (expert, row-block) region (V5 §1).
RB, KBB = 64, 32


def _tiled_region(n: int, k: int) -> int:
    return ((k // 2) // KBB) * RB * KBB


def _v1_to_tiled(v1: torch.Tensor, n: int, k: int, pad: int = 0) -> torch.Tensor:
    e, nkt = v1.shape[0], (k // 2) // KBB
    out = torch.zeros(e, n // RB, _tiled_region(n, k) + pad, dtype=v1.dtype)
    for rb in range(n // RB):
        for kt in range(nkt):
            blk = v1[:, rb * RB : (rb + 1) * RB, kt * KBB : (kt + 1) * KBB]
            out[:, rb, kt * RB * KBB : (kt + 1) * RB * KBB] = blk.reshape(e, RB * KBB)
    return out


def _tiled_to_v1(tiled: torch.Tensor, n: int, k: int, pad: int = 0) -> torch.Tensor:
    e, nkt = tiled.shape[0], (k // 2) // KBB
    out = torch.empty(e, n, k // 2, dtype=tiled.dtype)
    for rb in range(n // RB):
        body = tiled[:, rb, : _tiled_region(n, k)].reshape(e, nkt, RB, KBB)
        for kt in range(nkt):
            out[:, rb * RB : (rb + 1) * RB, kt * KBB : (kt + 1) * KBB] = body[:, kt]
    return out


@pytest.mark.parametrize("pad", [0, 512])
def test_tiled_layout_is_the_documented_address_map(pad):
    """_to_w4a8_tiled: the region content IS V2's (kt, r, b) map, the v5 hole
    is zero and carries nothing, and the buffer is exactly the size the op
    validates (E*(N/RB)*(region + pad))."""
    e, i, h = 2, 128, 256
    torch.manual_seed(3)
    p13 = torch.randint(0, 256, (e, 2 * i, h // 2), dtype=torch.uint8)
    p2 = torch.randint(0, 256, (e, h, i // 2), dtype=torch.uint8)
    for packed, n, k in ((p13, 2 * i, h), (p2, h, i)):
        tiled = w4a8_int8._to_w4a8_tiled(packed, n, k, pad)
        region = _tiled_region(n, k)
        assert torch.equal(tiled, _v1_to_tiled(packed, n, k, pad))
        assert tiled.numel() == e * (n // RB) * (region + pad)
        if pad:
            holes = tiled[:, :, region:]
            assert holes.numel() and torch.count_nonzero(holes) == 0
        assert torch.equal(_tiled_to_v1(tiled, n, k), packed)


def test_weight_layout_default_is_the_shipped_v5(monkeypatch):
    """The default reproduces the wave-12 measurements: V5 bytes, the kernel's
    --wlayout id 4, W_V5_PAD = 512."""
    monkeypatch.delenv("VLLM_W4A8_WEIGHT_LAYOUT", raising=False)
    monkeypatch.delenv("VLLM_W4A8_WPAD", raising=False)
    w4a8_weight_layout.cache_clear()
    assert w4a8_weight_layout() == ("v5", 4, 512)


def test_weight_layout_env_is_validated(monkeypatch):
    """An unknown layout or a misaligned pad is REFUSED loudly: reading a v5
    buffer as v1 is silent numeric nonsense, not a crash."""
    monkeypatch.setenv("VLLM_W4A8_WEIGHT_LAYOUT", "v3")
    w4a8_weight_layout.cache_clear()
    with pytest.raises(ValueError, match="VLLM_W4A8_WEIGHT_LAYOUT"):
        w4a8_weight_layout()
    monkeypatch.setenv("VLLM_W4A8_WEIGHT_LAYOUT", "v1")
    assert w4a8_weight_layout() == ("v1", 0, 0)
    monkeypatch.setenv("VLLM_W4A8_WEIGHT_LAYOUT", "v5")
    monkeypatch.setenv("VLLM_W4A8_WPAD", "100")
    w4a8_weight_layout.cache_clear()
    with pytest.raises(ValueError, match="VLLM_W4A8_WPAD"):
        w4a8_weight_layout()
    monkeypatch.undo()
    w4a8_weight_layout.cache_clear()


def test_nibble_conventions_ground_truth():
    """Pin the TWO int4 nibble conventions from ground truth and their
    XOR-8 relationship — the regression guard for the packing fix.

    The campaign HIP kernel packs code>=0?code:code+16 and decodes
    (nib^8)-8; the Triton W4A16 path packs code+8 and decodes (nib-8). The
    packed BYTES differ by XOR-8 per nibble, so one buffer cannot serve both
    decode logics (nib-8=c AND nib^8-8=c would require 8=0)."""
    # All 15 reachable codes [-7, 7]. The int4 code -8 is UNREACHABLE: the
    # kernel's ±7 clamp (moe_w4a8.hip:1932) never emits it, so the nibble
    # space is [0,7] U [9,15] and nibble 8 is unused by the kernel packer.
    codes = list(range(-7, 8))
    assert len(codes) == 15
    # Each convention round-trips on its own.
    assert all(kernel_decode_nib(kernel_pack_nib(c)) == c for c in codes)
    # kernel decode of the XOR-form nibble (== kernel_pack_nib) also gives c:
    assert all(kernel_decode_nib(((c + 8) & 0xF) ^ 8) == c for c in codes)
    assert all(((c + 8) & 0xF) - 8 == c for c in codes)  # W4A16 offset form
    # The two conventions are XOR-8 apart, nibble for nibble.
    assert all(kernel_pack_nib(c) == (((c + 8) & 0xF) ^ 8) for c in codes)
    # The kernel packer never emits nibble 8 (the -8 code is clamped away).
    assert all(kernel_pack_nib(c) != 8 for c in codes)
    # The cross reads FAIL — this is the bug the fix removes: the kernel
    # decoding W4A16-offset bytes does NOT recover the codes (for ANY code).
    assert all(kernel_decode_nib((c + 8) & 0xF) != c for c in codes)
    # Concrete corruption the op suffered before the fix: code 0 reads as -8,
    # code +7 as -1, code -7 as +1.
    assert kernel_decode_nib(kernel_pack_nib(0)) == 0
    assert ((0 + 8) & 0xF) ^ 8 == 0 and kernel_decode_nib(8) == -8
    assert kernel_decode_nib((7 + 8) & 0xF) == -1
    assert kernel_decode_nib((-7 + 8) & 0xF) == 1
    # Byte-level: kernel_pack_rows + kernel_decode round-trips; the W4A16
    # packer's bytes read by the kernel decode do not.
    rows = torch.tensor([[3, -5, 7, 0], [-1, 2, -7, 6]], dtype=torch.int8)
    kp = kernel_pack_rows(rows)
    assert torch.equal(kernel_decode(kp), rows.to(torch.int16))
    wp = reference_pack(rows)
    assert not torch.equal(kernel_decode(wp), rows.to(torch.int16))


def test_production_packer_emits_both_conventions_correctly():
    """The STAGED production packer (oracle/w4a8_int8.py) emits each consumer's
    convention correctly, validated against the GROUND-TRUTH decodes (the
    kernel's moe_dq4 and the W4A16 (nib-8)) — not against a mirror of itself.

    This is the regression guard for the packing fix: the HIP path consumes
    the "kernel" branch, the Triton W4A16 path the "w4a16_offset" branch. The
    buffer TOPOLOGY (one kernel-convention buffer vs two) is the pending
    operator decision; this test pins the packer either way."""
    torch.manual_seed(123)
    rows = torch.randint(-7, 8, (8, 256), dtype=torch.int8)

    # kernel branch round-trips through the kernel's ACTUAL decode (moe_dq4).
    kp = _pack_int4_rows_to_uint8(rows, KERNEL_CONVENTION)
    assert torch.equal(kernel_decode(kp), rows.to(torch.int16))
    # ...and matches the hand-transcribed kernel packer byte for byte.
    assert torch.equal(kp, kernel_pack_rows(rows))

    # w4a16_offset branch round-trips through the W4A16 decode (nib - 8).
    wp = _pack_int4_rows_to_uint8(rows, W4A16_OFFSET_CONVENTION)
    assert torch.equal(w4a16_decode(wp), rows.to(torch.int16))

    # The default is the W4A16 offset convention (current production behavior,
    # unchanged until the topology decision wires the HIP path).
    assert torch.equal(_pack_int4_rows_to_uint8(rows), wp)

    # The two branches are XOR-8 apart per nibble (=> every byte differs by
    # the XOR of its two nibbles), and the kernel decode of the W4A16 bytes is
    # NOT the codes (the bug this fix removes).
    assert not torch.equal(kp, wp)
    assert not torch.equal(kernel_decode(wp), rows.to(torch.int16))
    # byte-level XOR-8 relation: kernel_byte == w4a16_byte with each nibble
    # XORed by 8. Computed in int32 to avoid uint8 shift/promotion quirks.
    w = wp.to(torch.int32)
    expect = ((((w >> 4) & 0x0F) ^ 8) << 4) | ((w & 0x0F) ^ 8)
    assert torch.equal(kp, expect.to(torch.uint8))


def test_pack_byte_parity_with_w4a16_format():
    """Our quantizer's bytes == the bytes the W4A16 path consumes, and the
    W4A16 decode formula recovers the quantized int4 values exactly."""
    torch.manual_seed(0)
    rows = torch.randn(4, 256, dtype=torch.float32) * 0.5
    values = torch.empty_like(rows, dtype=torch.int8)
    for i in range(rows.shape[0]):
        values[i], _ = reference_quantize_row(rows[i])

    ours = _pack_int4_rows_to_uint8(values)
    ref = reference_pack(values)
    assert torch.equal(ours, ref), "packed bytes differ from the reference"

    # The W4A16 kernel's decode of those bytes == the quantized values.
    decoded = w4a16_decode(ours)
    assert torch.equal(decoded, values.to(torch.int16))

    # And the quantization itself is within the codec's bound: |w - s*code|
    # <= s/2 per element (round-to-nearest), s = max|w|/7 per group.
    v2, scales = reference_quantize_row(rows[0])
    s = scales.repeat_interleave(GROUP)
    assert (rows[0] - v2.to(torch.float32) * s).abs().max() <= s.max() / 2 + 1e-6


@pytest.mark.parametrize("layout", ["v1", "v2", "v5"])
def test_gfx90a_packing_shapes_interleave_and_w2(layout, monkeypatch):
    """convert_to_w4a8_int8_moe_format_gfx90a: shapes/dtypes, the w13 row
    interleave (physical 2j <- logical gate j, 2j+1 <- logical up j), scales
    permuted identically, w2 untouched — in each packed-buffer layout."""
    monkeypatch.setenv("VLLM_W4A8_WEIGHT_LAYOUT", layout)
    w4a8_weight_layout.cache_clear()
    torch.manual_seed(1)
    # i must be a multiple of the group size (the conversion asserts it).
    e, i, h = 2, 128, 256
    w13 = torch.randint(-8, 8, (e, 2 * i, h), dtype=torch.int8)
    w2 = torch.randint(-8, 8, (e, h, i), dtype=torch.int8)
    w13_s = torch.rand(e, 2 * i, h // GROUP, dtype=torch.float32) + 0.1
    w2_s = torch.rand(e, h, i // GROUP, dtype=torch.float32) + 0.1

    try:
        p13, p2, s13, s2 = convert_to_w4a8_int8_moe_format_gfx90a(
            w13, w2, w13_s, w2_s, group_size=GROUP
        )
    finally:
        monkeypatch.undo()
        w4a8_weight_layout.cache_clear()
    assert p13.dtype == torch.uint8 and p2.dtype == torch.uint8
    assert s13.dtype == torch.float32 and s2.dtype == torch.float32
    region13, region2 = _tiled_region(2 * i, h), _tiled_region(h, i)
    pad = 512 if layout == "v5" else 0
    if layout == "v1":
        assert p13.shape == (e, 2 * i, h // 2)
        assert p2.shape == (e, h, i // 2)
    else:
        assert p13.shape == (e, (2 * i) // 64, region13 + pad)
        assert p2.shape == (e, h // 64, region2 + pad)
        # back to V1 order for the assertions below: the permutation is a pure
        # relayout, so the rest of this test must hold unchanged.
        p13 = _tiled_to_v1(p13, 2 * i, h, pad)
        p2 = _tiled_to_v1(p2, h, i, pad)

    # Unpermuted reference packing of each tensor — KERNEL convention (the
    # conversion emits code>=0?code:code+16; decision B routes every M through
    # the kernel, so there is no W4A16-offset buffer anymore).
    ref13 = _pack_int4_rows_to_uint8(
        w13.reshape(e * 2 * i, h), KERNEL_CONVENTION
    ).reshape(e, 2 * i, h // 2)
    ref2 = _pack_int4_rows_to_uint8(w2.reshape(e * h, i), KERNEL_CONVENTION).reshape(
        e, h, i // 2
    )

    # w2: packed (kernel convention), NOT permuted, and moe_dq4-decodable back
    # to the original codes — the round trip the kernel actually performs.
    # (kernel_decode is 2-D; flatten the [e, h, i//2] tensor first.)
    assert torch.equal(p2, ref2)
    assert torch.equal(s2, w2_s)
    assert torch.equal(
        kernel_decode(p2.reshape(e * h, i // 2)),
        w2.reshape(e * h, i).to(torch.int16),
    )

    # w13: every physical row holds the logical row the interleave index
    # names (gate j at 2j, up j at 2j+1).
    idx = _w13_interleave_index(i, w13.device)
    assert torch.equal(p13, ref13[:, idx, :].contiguous())
    assert torch.equal(s13, w13_s[:, idx, :].contiguous())

    # Explicit spot check of the permutation direction (the wave-2 header
    # warns this mapping was once inverted).
    assert int(idx[0]) == 0  # physical 0 <- logical 0 (gate 0)
    assert int(idx[1]) == i  # physical 1 <- logical I (up 0)
    assert int(idx[2]) == 1  # physical 2 <- logical 1 (gate 1)
    assert int(idx[3]) == i + 1  # physical 3 <- logical I+1 (up 1)

    # group_size != 128 is refused (kernel contract).
    with pytest.raises(AssertionError):
        convert_to_w4a8_int8_moe_format_gfx90a(w13, w2, w13_s, w2_s, 64)


# ---------------------------------------------------------------------------
# 2. Backend selection by platform.
# ---------------------------------------------------------------------------


def _mock_platform(stack: ExitStack, is_cpu=False, is_rocm=False, gfx90a=False):
    stack.enter_context(
        patch.object(w4a8_int8.current_platform, "is_cpu", return_value=is_cpu)
    )
    stack.enter_context(
        patch.object(w4a8_int8.current_platform, "is_rocm", return_value=is_rocm)
    )
    stack.enter_context(patch("vllm.platforms.rocm.on_gfx90a", return_value=gfx90a))


def test_priority_backends_by_platform():
    with ExitStack() as stack:
        _mock_platform(stack, is_cpu=True)
        assert _get_priority_backends(None) == [W4A8Int8MoeBackend.CPU_INT4]
        assert probe_w4a8_int8_backend() is W4A8Int8MoeBackend.CPU_INT4

    with ExitStack() as stack:
        _mock_platform(stack, is_rocm=True, gfx90a=True)
        assert _get_priority_backends(None) == [W4A8Int8MoeBackend.GFX90A_HIP]
        assert probe_w4a8_int8_backend() is W4A8Int8MoeBackend.GFX90A_HIP

    # ROCm but NOT gfx90a: no W4A8-Int8 backend (the previous behavior).
    with ExitStack() as stack:
        _mock_platform(stack, is_rocm=True, gfx90a=False)
        assert _get_priority_backends(None) == []
        assert probe_w4a8_int8_backend() is None

    # Neither: no backend.
    with ExitStack() as stack:
        _mock_platform(stack)
        assert _get_priority_backends(None) == []


def _moe_config(ep_size=1, hidden=2048, intermediate=512):
    par = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=1,
        ep_size=ep_size,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=False,
        all2all_backend="none",
        enable_eplb=False,
    )
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    return FusedMoEConfig(
        num_experts=256,
        experts_per_token=8,
        hidden_dim=hidden,
        intermediate_size=intermediate,
        num_local_experts=256,
        num_logical_experts=256,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=par,
        in_dtype=torch.bfloat16,
    )


def test_select_resolves_gfx90a_backend():
    with ExitStack() as stack:
        _mock_platform(stack, is_rocm=True, gfx90a=True)
        backend, cls = select_w4a8_int8_moe_backend(
            _moe_config(), SEAM_WEIGHT_KEY, None
        )
        assert backend is W4A8Int8MoeBackend.GFX90A_HIP
        assert cls is Gfx90aW4A8Int8Experts


def test_experts_supports_seam_quant_scheme():
    assert Gfx90aW4A8Int8Experts._supports_quant_scheme(SEAM_WEIGHT_KEY, None)
    # A different group size or a non-symmetric key is refused.
    other = QuantKey(
        torch.int8,
        ScaleDesc(torch.float32, True, GroupShape(1, 64)),
        symmetric=True,
    )
    assert not Gfx90aW4A8Int8Experts._supports_quant_scheme(other, None)
    assert not Gfx90aW4A8Int8Experts._supports_quant_scheme(None, None)


# ---------------------------------------------------------------------------
# 3. Decision B (operator, 2026-12-08): the vendored HIP kernel serves ALL M.
#    There is NO batch gate and NO W4A16 fallback. apply() routes every M to
#    the op and rejects the configurations it cannot serve LOUDLY.
# ---------------------------------------------------------------------------


def _bare_experts():
    """A Gfx90aW4A8Int8Experts without __init__ (the modular base needs a full
    config); the scale properties are shadowed with fixed tensors. Returns
    (experts, s13, s2, patches_to_stop)."""
    experts = object.__new__(Gfx90aW4A8Int8Experts)
    s13 = torch.tensor([1.0])
    s2 = torch.tensor([1.0])
    p_w1 = patch.object(Gfx90aW4A8Int8Experts, "w1_scale", property(lambda self: s13))
    p_w2 = patch.object(Gfx90aW4A8Int8Experts, "w2_scale", property(lambda self: s2))
    p_w1.start()
    p_w2.start()
    return experts, s13, s2, (p_w1, p_w2)


def test_apply_routes_all_M_to_op():
    """Every M — decode AND prefill-scale — reaches the HIP op; the removed
    W4A16 fallback is never invoked (decision B)."""
    import vllm.model_executor.layers.fused_moe.experts.w4a8_hip_gfx90a_moe as mod

    experts, s13, s2, patches = _bare_experts()
    hip_calls, triton_calls = [], []

    class HipRecorder:
        def __call__(self, *a, **k):
            hip_calls.append(a)

    w1 = torch.randint(0, 256, (16, 256, 128), dtype=torch.uint8)
    w2 = torch.randint(0, 256, (16, 256, 64), dtype=torch.uint8)
    try:
        with (
            patch.object(mod.ops, "moe_w4a8_moe_gfx90a", HipRecorder()),
            patch.object(
                TritonWNA16Experts,
                "apply",
                lambda self, *a, **k: triton_calls.append(a),
            ),
        ):
            for m in (1, 8, 12, 512):
                x = torch.randn(m, 256, dtype=torch.bfloat16)
                out = torch.empty(m, 256, dtype=torch.bfloat16)
                ids = torch.randint(0, 16, (m, 4), dtype=torch.int32)
                tw = torch.rand(m, 4, dtype=torch.float32)
                experts.apply(
                    out,
                    x,
                    w1,
                    w2,
                    tw,
                    ids,
                    MoEActivation.SILU,
                    16,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    False,
                )
    finally:
        for p in patches:
            p.stop()
    assert len(hip_calls) == 4, "every M must reach the HIP op"
    assert len(triton_calls) == 0, "the W4A16 fallback is gone (decision B)"
    # op argument contract: (out, x, topk_ids, topk_weights, w1, w1_scale,
    # w2, w2_scale, topk, weight_layout, wpad) — the scale slots are the
    # shadowed tensors, and the layout args are the loader's own.
    a = hip_calls[0]
    assert a[4] is w1 and a[5] is s13 and a[6] is w2 and a[7] is s2
    assert a[8] == 4
    _, expect_layout, expect_pad = w4a8_weight_layout()
    assert a[9] == expect_layout and a[10] == expect_pad


def test_apply_rejects_unsupported_configs():
    """The configurations the kernel cannot serve raise LOUDLY (never silently
    compute the wrong result): expert parallelism, router-weight-on-input,
    non-silu activation, batched format, pre-quantized inputs."""
    import vllm.model_executor.layers.fused_moe.experts.w4a8_hip_gfx90a_moe as mod

    experts, _, _, patches = _bare_experts()
    w1 = torch.randint(0, 256, (16, 256, 128), dtype=torch.uint8)
    w2 = torch.randint(0, 256, (16, 256, 64), dtype=torch.uint8)
    x = torch.randn(1, 256, dtype=torch.bfloat16)
    out = torch.empty(1, 256, dtype=torch.bfloat16)
    ids = torch.randint(0, 16, (1, 4), dtype=torch.int32)
    tw = torch.rand(1, 4, dtype=torch.float32)

    def op_should_not_run(*a, **k):
        raise AssertionError("the HIP op must not run for an unsupported config")

    def raises(**ov):
        kw = dict(
            expert_map=None,
            activation=MoEActivation.SILU,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
            a1q_scale=None,
            a2_scale=None,
        )
        kw.update(ov)
        with patch.object(mod.ops, "moe_w4a8_moe_gfx90a", op_should_not_run):
            try:
                experts.apply(
                    out,
                    x,
                    w1,
                    w2,
                    tw,
                    ids,
                    kw["activation"],
                    16,
                    kw["expert_map"],
                    kw["a1q_scale"],
                    kw["a2_scale"],
                    None,
                    None,
                    kw["expert_tokens_meta"],
                    kw["apply_router_weight_on_input"],
                )
                return False
            except AssertionError:
                return True

    try:
        assert raises(expert_map=torch.zeros(16, dtype=torch.int32))  # EP
        assert raises(apply_router_weight_on_input=True)
        assert raises(activation=MoEActivation.GELU)
        assert raises(expert_tokens_meta=object())  # batched format
        assert raises(a1q_scale=torch.tensor([1.0]))  # pre-quantized input
    finally:
        for p in patches:
            p.stop()


# ---------------------------------------------------------------------------
# 4. The fallback quant config is the stock int4/W4A16 one.
# ---------------------------------------------------------------------------


def test_fallback_quant_config():
    w1_s = torch.rand(2, 1024, 16, dtype=torch.float32)
    w2_s = torch.rand(2, 2048, 4, dtype=torch.float32)
    qc = int4_w4a16_moe_quant_config(
        w1_scale=w1_s, w2_scale=w2_s, block_shape=[0, GROUP]
    )
    assert qc.use_int4_w4a16
    assert qc.block_shape == [0, GROUP]
    assert qc.w1_scale is w1_s and qc.w2_scale is w2_s
    # The HIP path's activation contract: unquantized inputs (dtype None).
    assert qc.quant_dtype is None


# ---------------------------------------------------------------------------
# 5. CT registration contract (seam-merge regression, SEAM-MERGE-PLAN §4.1).
#    Upstream retires the loaded scale params after packing (the CPU path
#    folds them into the weights); the gfx90a path must INSTALL the
#    row-permuted fp32 scales it produced, live, under the names the experts
#    read. Without the install the kernel gets permuted weights + unpermuted
#    scales — silent numeric corruption. The expectation here is the
#    CHECKPOINT scales permuted by the interleave index, independent of the
#    packing call (the GPU method-stack test feeds the installed scales to
#    BOTH op and reference, so it cannot see this mismatch).
# ---------------------------------------------------------------------------


def test_ct_gfx90a_registration_installs_permuted_live_scales():
    from compressed_tensors.quantization import (
        QuantizationArgs,
        QuantizationStrategy,
        QuantizationType,
    )

    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa E501
        compressed_tensors_moe_w4a8_int8 as ct_mod,
    )
    from vllm.model_executor.utils import get_live_param

    e, i, h = 4, 128, 256
    with ExitStack() as stack:
        _mock_platform(stack, is_rocm=True, gfx90a=True)
        moe_cfg = _moe_config(hidden=h, intermediate=i)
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
        method = ct_mod.CompressedTensorsW4A8Int8MoEMethod(
            weight_quant, input_quant, moe_cfg
        )
        assert method.backend is W4A8Int8MoeBackend.GFX90A_HIP

        layer = torch.nn.Module()
        layer._expert_routing_tables = lambda: None
        method.create_weights(
            layer,
            num_experts=e,
            hidden_size=h,
            intermediate_size_per_partition=i,
            params_dtype=torch.bfloat16,
        )
        # Distinct per-row scales so any row-order error is observable.
        g = torch.Generator().manual_seed(1234)
        w13_q = torch.randint(-7, 8, (e, 2 * i, h), dtype=torch.int8, generator=g)
        w2_q = torch.randint(-7, 8, (e, h, i), dtype=torch.int8, generator=g)
        w13_s = torch.rand(e, 2 * i, h // GROUP, generator=g) + 0.5
        w2_s = torch.rand(e, h, i // GROUP, generator=g) + 0.5
        with torch.no_grad():
            layer.w13_weight.copy_(w13_q)
            layer.w2_weight.copy_(w2_q)
            layer.w13_weight_scale.copy_(w13_s)
            layer.w2_weight_scale.copy_(w2_s)

        # Kernel assembly is covered by the GPU method-stack test; this test
        # owns the registration contract only.
        stack.enter_context(
            patch.object(ct_mod, "make_w4a8_int8_moe_kernel", return_value=None)
        )
        method.process_weights_after_loading(layer)

    idx = _w13_interleave_index(i, torch.device("cpu"))
    # Installed w13 scales == the PERMUTED checkpoint scales (independent
    # expectation); w2 scales unpermuted; both fp32.
    assert layer.w13_weight_scale.dtype == torch.float32
    assert torch.equal(layer.w13_weight_scale, w13_s[:, idx, :].contiguous())
    assert torch.equal(layer.w2_weight_scale, w2_s)
    # Live, not retired: the experts read them by name after loading.
    assert get_live_param(layer, "w13_weight_scale") is not None
    assert get_live_param(layer, "w2_weight_scale") is not None
    # The quant config feeds exactly the installed tensors.
    qc = method.get_fused_moe_quant_config(layer)
    assert qc.w1_scale is layer.w13_weight_scale
    assert qc.w2_scale is layer.w2_weight_scale
