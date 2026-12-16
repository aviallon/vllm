# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""The fused act rotation, against the kernel's own pipeline emulation.

A ConvRot-like checkpoint stores the routed experts' gate_up weights multiplied
by a block-diagonal signed Hadamard R on the 128-group the weight scales use, so
serving it requires the SAME R on the activation. The op gains that rotation as a
launch argument (`rot_signs`), applied inside the per-token quantizer BEFORE the
row maximum (the scale must be derived from the rotated row -- that is where the
win is).

What this proves, and what it does not
--------------------------------------
The reference is the integration suite's fp32 emulation of the kernel's pipeline,
fed the ROTATED activation and the rotated (re-quantised) weights: that is the
composition the op must compute. It is an equality test of the wiring, not of the
quantiser -- it cannot be an exact-equality test, because the weights must be
re-quantised after rotating, so the two arms differ by that re-quantisation by
construction.

The second test is what gives the first its teeth: the same call with
`rot_signs=None` must DISAGREE. A rotation argument that is accepted and ignored
would otherwise pass a one-sided check.

Run on gfx90a: `pytest tests/kernels/moe/test_moe_w4a8_gfx90a_act_rot.py`.
"""

import pytest
import torch

from tests.kernels.moe.test_moe_w4a8_gfx90a_integration import (
    E,
    GROUP,
    H,
    IM,
    TOPK,
    make_synthetic_weights,
    pack_for_op,
    quantize_rows,
    reference_w4a8,
    rel_dev,
    route,
)

pytestmark = (
    []
    if torch.cuda.is_available() and hasattr(torch.ops._rocm_C, "moe_w4a8_moe_gfx90a")
    else [pytest.skip("gfx90a W4A8 HIP op unavailable", allow_module_level=True)]
)

BLOCK = 128


def _signs_bits(seed: int) -> int:
    """A 128-bit sign pattern (bit k = sign of column k). The kernel decodes
    this pattern; which pattern it is does not matter, only that both sides use
    the same one."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    flips = torch.randint(0, 2, (BLOCK,), generator=gen).tolist()
    return int(sum(1 << k for k, f in enumerate(flips) if f))


def _signs_tensor(bits: int) -> torch.Tensor:
    words = [(bits >> (32 * i)) & 0xFFFFFFFF for i in range(4)]
    return torch.tensor(
        [w - (1 << 32) if w >= (1 << 31) else w for w in words],
        dtype=torch.int32, device="cuda",
    )


def _rotation(bits: int) -> torch.Tensor:
    """R = blockdiag(H * signs) / sqrt(128), the converter's matrix."""
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < BLOCK:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    signs = torch.tensor([-1.0 if (bits >> k) & 1 else 1.0 for k in range(BLOCK)],
                         dtype=torch.float64)
    return (h * signs) / BLOCK**0.5


def _rotate_rows(w: torch.Tensor, bits: int) -> torch.Tensor:
    """[R, K] -> [R, K] @ R, blockwise along K (works on any row order)."""
    r, k = w.shape
    return torch.einsum("rgb,db->rgd", w.reshape(r, k // BLOCK, BLOCK).double(),
                        _rotation(bits)).reshape(r, k).float()


def _dequant_logical(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """[E, N, K] int4-valued int8 + [E, N, K/G] fp32 -> fp32 [E, N, K]."""
    return codes.to(torch.float32) * scales.repeat_interleave(GROUP, dim=-1)


def _rotated_gate_up(bits: int, seed: int):
    """The checkpoint a rotated arm serves: quant(dequant(w13) @ R), logical rows."""
    w13_q, w2_q, w13_s, w2_s = make_synthetic_weights(seed=seed, device="cpu")
    eff = _dequant_logical(w13_q, w13_s).reshape(E * 2 * IM, H)
    rot_q, rot_s = quantize_rows(_rotate_rows(eff, bits))
    return (rot_q.reshape(E, 2 * IM, H), w2_q, rot_s.reshape(E, 2 * IM, H // GROUP),
            w2_s)


def _run(x, topk_ids, topk_weights, w13_q, w2_q, w13_s, w2_s, rot_signs):
    from vllm import _custom_ops
    from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
        w4a8_weight_layout,
    )

    p13, p2, s13, s2 = pack_for_op(w13_q, w2_q, w13_s, w2_s)
    _, layout, pad = w4a8_weight_layout()
    out = torch.empty_like(x)
    _custom_ops.moe_w4a8_moe_gfx90a(
        out, x, topk_ids, topk_weights, p13, s13, p2, s2, TOPK, layout, pad,
        rot_signs,
    )
    return out, (p13, s13, p2, s2)


@pytest.mark.parametrize("m", [1, 4, 8])
def test_rotated_arm_matches_the_rotated_reference(m):
    bits = _signs_bits(seed=11 + m)
    w13_q, w2_q, w13_s, w2_s = _rotated_gate_up(bits, seed=m)
    x, topk_ids, topk_weights = route(m, seed=m)
    x_rot = _rotate_rows(x.reshape(-1, H), bits).reshape(m, H).to(x.dtype)

    got, packed = _run(x_rot, topk_ids, topk_weights, w13_q.cuda(),
                       w2_q.cuda(), w13_s.cuda(), w2_s.cuda(),
                       _signs_tensor(bits))
    ref = reference_w4a8(x_rot, topk_ids, topk_weights, *packed)
    dev = rel_dev(got, ref)
    print(f"M={m}: rotated op-vs-reference max relative deviation = {dev:.3e}")
    assert dev < 1e-3, f"M={m}: deviation {dev} exceeds 1e-3"


def test_rotation_argument_is_live_and_not_ignored():
    """Without the flag the op computes an UNROTATED activation against weights
    that expect a rotated one: plausible-looking garbage, which is exactly why
    the engine refuses that combination -- and why the flag must be seen to
    matter here."""
    bits = _signs_bits(seed=99)
    w13_q, w2_q, w13_s, w2_s = _rotated_gate_up(bits, seed=3)
    x, topk_ids, topk_weights = route(4, seed=3)
    plain, _ = _run(x, topk_ids, topk_weights, w13_q.cuda(), w2_q.cuda(),
                    w13_s.cuda(), w2_s.cuda(), None)
    rotated, _ = _run(x, topk_ids, topk_weights, w13_q.cuda(), w2_q.cuda(),
                      w13_s.cuda(), w2_s.cuda(), _signs_tensor(bits))
    dev = rel_dev(rotated, plain)
    print(f"rotation on/off relative deviation = {dev:.3e}")
    assert dev > 1e-2, "the rotation argument did nothing (same output)"
