#!/usr/bin/env python3
"""Numeric gate for the HC fused-projection epilogue (one GPU, no server).

Three facts, one script:

  1. the projection half is bit-identical to the unfused call -- same kernel,
     same plan, same accumulators: `out` must equal `out_ref` exactly on every
     column the epilogue does not touch;
  2. the activated half is within ONE bf16 ULP of `_hc_silu(out_ref[:, :L])`,
     the kernel the fused path replaces (the gate the campaign uses);
  3. a shape path N does not serve RAISES instead of returning an unactivated
     row, which is the failure mode that would look like a silent accuracy bug.

Run with the production env (VLLM_ROCM_DENSE_GEMM_PATH_N=1) on gfx90a.
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

from vllm import _custom_ops as ops
from vllm.models.qwen4_exp.amd.ops.hc import _hc_silu

HC = 4
L = 256  # hc_lowrank
M = L + HC + 12  # 272, the merged down+inject weight's row count
K = 8192  # hyper_hidden_size


def bf16_ulp(a: torch.Tensor, b: torch.Tensor) -> tuple[int, float]:
    """Max |ULP| between two bf16 tensors, plus the max absolute difference."""
    ai = a.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    bi = b.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    # order-preserving key: bf16 compares like the float it encodes
    sign = 0x8000
    akey = torch.where(ai >= sign, sign - ai, ai)
    bkey = torch.where(bi >= sign, sign - bi, bi)
    ulp = (akey - bkey).abs().max().item()
    absdiff = (a.float() - b.float()).abs().max().item()
    return int(ulp), float(absdiff)


def one(n: int, rng: torch.Generator) -> dict:
    x = (torch.randn(n, K, generator=rng, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    w = (torch.randn(M, K, generator=rng, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    x = x.cuda()
    w = w.cuda()

    out_ref = ops.dense_gemm_bf16_gfx90a(x, w)
    lowrank_ref = _hc_silu(out_ref[:, :L], HC)

    out, lowrank = ops.dense_gemm_bf16_gfx90a_hc_silu(x, w, L, HC)
    torch.cuda.synchronize()

    tail_ulp, tail_abs = bf16_ulp(out[:, L:], out_ref[:, L:])
    lr_ulp, lr_abs = bf16_ulp(lowrank, lowrank_ref)
    return {
        "n": n,
        "shape": [n, M, K],
        "tail_bit_identical": bool(torch.equal(out[:, L:], out_ref[:, L:])),
        "tail_max_ulp": tail_ulp,
        "tail_max_abs": tail_abs,
        "lowrank_max_ulp": lr_ulp,
        "lowrank_max_abs": lr_abs,
        "lowrank_differing": int((lowrank != lowrank_ref).sum().item()),
        "lowrank_numel": int(lowrank.numel()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/results/opgate.json")
    a = ap.parse_args()

    print("gfx:", torch.cuda.get_device_properties(0).gcnArchName)
    if "gfx90a" not in torch.cuda.get_device_properties(0).gcnArchName:
        print("FATAL: not gfx90a")
        return 2

    rng = torch.Generator(device="cpu").manual_seed(20261212)
    rows = [one(n, rng) for n in (6, 7, 8)]
    verdict = all(
        r["tail_bit_identical"] and r["lowrank_max_ulp"] <= 1 for r in rows
    )

    # A K path N cannot cover must raise, not write an unactivated row.
    refusal = None
    kbad = 8184
    try:
        ops.dense_gemm_bf16_gfx90a_hc_silu(
            torch.zeros(6, kbad, dtype=torch.bfloat16, device="cuda"),
            torch.zeros(M, kbad, dtype=torch.bfloat16, device="cuda"),
            L,
            HC,
        )
        refusal = "NO RAISE (bug: a K % 16 != 0 shape returned instead of refusing)"
    except RuntimeError as e:
        refusal = "raised: " + str(e).split("\n")[0][:160]

    report = {
        "rows": rows,
        "verdict": "PASS" if verdict else "FAIL",
        "gate": "lowrank_max_ulp <= 1 and tail bit-identical at n = 6, 7, 8",
        "refusal_on_k16": refusal,
    }
    print(json.dumps(report, indent=1))
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
