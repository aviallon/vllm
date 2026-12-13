#!/usr/bin/env python3
"""Numerics gate for the FUSED all-reduce + HC combine + grouped Gemma norm.

Oracle: the existing ``qwen4_exp_hc_combine_norm`` custom op -- the very kernel
the fused path replaces -- run on the same inputs and an already-reduced block.
The fused kernel is driven here with NP=0 (no peer), i.e. its EPILOGUE half, so
what this gate decides is that the combine + normalization arithmetic is the
chain's, not something near it.

Contract asserted (see vllm/models/qwen4_exp/amd/ops/hc_ar.py):
  * ``out`` (the combine result) BIT-IDENTICAL -- no reduction enters it;
  * ``y`` (the normed value) within ONE bf16 ULP, with the count reported.
    The only admissible divergence is the fp32 summation order of the RMSNorm's
    sum of squares (class-3, ~1e-7).

The mutation at the end is not decoration: a comparator that reports "0
differing" for a 1e-4 relative perturbation is not comparing anything.
"""

from __future__ import annotations

import sys

import torch

# hidden_size 512 with hc_count 4: the multi-stream state `residual` is
# 4 x 512, and the block's own output is ONE 512-wide stream.
HC_DIM = 512
HC = 4
DIM = HC_DIM * HC


def ulp_key(t: torch.Tensor) -> torch.Tensor:
    """Monotone integer key of a bf16 bit pattern, so |key_a - key_b| is the
    number of representable bf16 values between a and b."""
    i = t.view(torch.int16).to(torch.int32)
    return torch.where(i >= 0, i + 32768, 32768 - i)


def ulp_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """|key_a - key_b|, with numerically-equal values mapped to 0 first: the
    bit patterns of +0.0 and -0.0 are 32768 apart in the key space."""
    return torch.where(a == b, 0, (ulp_key(a) - ulp_key(b)).abs())


def make(seed: int, rows: int, device: str, shared_weight: bool):
    g = torch.Generator(device="cpu").manual_seed(seed)
    block = (torch.randn(rows, HC_DIM, generator=g) * 1.0).to(torch.bfloat16)
    residual = (torch.randn(rows, DIM, generator=g) * 1.0).to(torch.bfloat16)
    injection = (torch.randn(rows, HC, generator=g) * 2.0).to(torch.bfloat16)
    w_rows = HC_DIM if shared_weight else DIM
    weight = (1.0 + 0.1 * torch.randn(w_rows, generator=g)).to(torch.bfloat16)
    return (
        block.to(device),
        residual.to(device),
        injection.to(device),
        weight.to(device),
    )


def main() -> int:
    from vllm.models.qwen4_exp.amd.ops import hc_ar
    from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm

    device = "cuda"
    print(f"device {torch.cuda.get_device_name(0)} dim={DIM} hc={HC}")

    fail = 0
    total_diff = 0
    cases = 0
    for eps in (1e-6, 1e-5):
        for shared in (False, True):
            for rows in (1, 2, 4, 8, 16, 32):
                for seed in (0, 7):
                    block, residual, injection, weight = make(
                        seed, rows, device, shared
                    )
                    ref_out, ref_y = hc_combine_norm(
                        residual, block, injection, weight, eps, HC
                    )
                    out = torch.empty_like(ref_out)
                    y = torch.empty_like(ref_y)
                    hc_ar._launch(
                        out, y, block, residual, injection, weight, eps, HC, None
                    )
                    torch.cuda.synchronize()

                    out_exact = torch.equal(out, ref_out)
                    d = ulp_dist(y, ref_y)
                    n_diff = int((d != 0).sum())
                    worst = int(d.max())
                    total_diff += n_diff
                    cases += 1
                    ok = out_exact and worst <= 1
                    fail += 0 if ok else 1
                    print(
                        f"eps={eps:g} w={'shared' if shared else 'per-stream'} "
                        f"rows={rows:2d} seed={seed}: out bit-identical="
                        f"{out_exact} y_ulp_max={worst} y_differing={n_diff}"
                        f"/{y.numel()} -> {'PASS' if ok else 'FAIL'}"
                    )

    print(
        f"\nSUMMARY cases={cases} failed={fail} "
        f"y elements differing by 1 ULP (all cases)={total_diff}"
    )

    # --- discrimination: a 1e-4 relative perturbation MUST be visible -------
    block, residual, injection, weight = make(0, 8, device, False)
    ref_out, ref_y = hc_combine_norm(residual, block, injection, weight, 1e-6, HC)
    mutated = injection.clone()
    # 1.05, not 1.0001: a 1e-4 relative change rounds AWAY in bf16, so the
    # "mutation" would not change the input at all -- measured on the first run
    # of this gate (2026-12-13), where it reported BLIND while every case was
    # bit-identical. A mutation that cannot bite is a TEST bug, so assert it
    # changed the bytes.
    mutated[..., 0] = (mutated[..., 0].to(torch.float32) * 1.05).to(
        torch.bfloat16
    )
    assert not torch.equal(mutated, injection), (
        "the mutation did not change the input AT ALL -- TEST bug"
    )
    out2, y2 = hc_combine_norm(residual, block, mutated, weight, 1e-6, HC)
    out_moves = not torch.equal(out2, ref_out)
    y_moves = int(ulp_dist(y2, ref_y).max())
    print(
        f"MUTATION injection*1.05: out moves={out_moves} "
        f"y_ulp_max={y_moves} -> {'discriminates' if out_moves else 'BLIND'}"
    )
    if not out_moves or y_moves < 8:
        fail += 1

    print("NUMERICS_VERDICT", "PASS" if fail == 0 else "FAIL")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
