#!/usr/bin/env python3
"""Decompose the router kernel's cost, and A/B its two selections bitwise.

Why this exists
---------------
The census says `topkGating` costs 16.6 us per decode call (grid=64, 512 rows,
40 calls a step) while a trivial kernel on the same stream costs ~2.6 us. That
number attributes nothing: the launch floor, the softmax, and the k-round
butterfly selection are all inside it, and only the selection is what W3 can
replace. So this tool moves one axis at a time, in the shipped image:

  k            1 vs 8          -> the per-k-round cost (softmax and floor unchanged)
  scoring      softmax/sigmoid -> the softmax reduction's share
  renormalize  on/off          -> the selected-sum pass
  tokens       1 .. 8192       -> the fixed part vs the per-row part
  bias         None/zeros      -> the two SELECTIONS inside one binary. A zero bias
                                  is arithmetically inert (the output weight is the
                                  unbiased score either way) but it is exactly what
                                  makes the launcher take the generic loop instead of
                                  the one-row-per-warp path. Same inputs, same kernel,
                                  two algorithms: a bitwise A/B.

The numerics section is the gate that matters: every configuration runs with and
without the zero bias and is compared bit-for-bit, on random logits AND on a
coarse grid that manufactures ties, and both are checked against an independent
reference (iterated argmax, ties -> lowest expert) computed here.

Usage: topk_bench.py [--out /results/topk-bench.json]
"""

from __future__ import annotations

import argparse
import json
import sys

import torch

from vllm import _custom_ops as ops

DEV = torch.device("cuda")


def ref_topk(
    logits: torch.Tensor, k: int, renormalize: bool, sigmoid: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """The scoring and the top-k as the kernel defines them: ties -> lowest expert."""
    x = logits.float()
    scores = torch.sigmoid(x) if sigmoid else x.softmax(dim=-1)
    rows = scores.shape[0]
    work = scores.clone()
    idx = torch.empty((rows, k), dtype=torch.int32, device=logits.device)
    val = torch.empty((rows, k), dtype=torch.float32, device=logits.device)
    for j in range(k):
        best = work.argmax(dim=-1)
        idx[:, j] = best.to(torch.int32)
        val[:, j] = scores.gather(1, best[:, None]).squeeze(1)
        work.scatter_(1, best[:, None], -torch.inf)
    if renormalize:
        val = val / val.sum(dim=-1, keepdim=True)
    return val, idx


def allocate(rows: int, k: int) -> dict:
    return {
        "weights": torch.empty((rows, k), dtype=torch.float32, device=DEV),
        "ids": torch.empty((rows, k), dtype=torch.int32, device=DEV),
        "tei": torch.empty((rows, k), dtype=torch.int32, device=DEV),
    }


def run_topk(
    logits: torch.Tensor,
    k: int,
    renormalize: bool,
    bias: torch.Tensor | None,
    padding: torch.Tensor | None,
    sigmoid: bool,
    scratch: dict | None = None,
) -> dict:
    rows = logits.shape[0]
    s = scratch if scratch is not None else allocate(rows, k)
    if sigmoid:
        ops.topk_sigmoid(
            s["weights"], s["ids"], s["tei"], logits, renormalize, bias, 1.0, padding
        )
    else:
        ops.topk_softmax(
            s["weights"], s["ids"], s["tei"], logits, renormalize, bias, padding
        )
    return s


def bench(fn, iters: int = 200, warmup: int = 20, repeats: int = 5) -> float:
    """Best of `repeats` runs: the launch path's own jitter only ever adds."""
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    best = float("inf")
    for _ in range(repeats):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.accelerator.synchronize()
        best = min(best, start.elapsed_time(end) * 1000.0 / iters)
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    experts = args.experts
    dtype = torch.bfloat16
    zero_bias = torch.zeros(experts, dtype=torch.float32, device=DEV)
    prop = torch.cuda.get_device_properties(0)
    print("device", prop.name, getattr(prop, "gcnArchName", "?"), flush=True)

    # ---- 1. numerics: the two selections, same kernel, same inputs ----------
    print("\n=== numerics: bias=None (selected path) vs bias=zeros (generic loop) ===")
    cases = []

    def numeric_case(
        tag: str,
        logits: torch.Tensor,
        k: int,
        renormalize: bool,
        sigmoid: bool,
        padding: torch.Tensor | None = None,
    ) -> None:
        rows = logits.shape[0]
        new = run_topk(logits, k, renormalize, None, padding, sigmoid)
        gen = run_topk(logits, k, renormalize, zero_bias, padding, sigmoid)
        same_idx = bool(torch.equal(new["ids"], gen["ids"]))
        same_w = bool(
            torch.equal(
                new["weights"].view(torch.int32), gen["weights"].view(torch.int32)
            )
        )
        w_ref, i_ref = ref_topk(logits, k, renormalize, sigmoid)
        # A padded row keeps its scores but is handed index -1 by both
        # selections; the reference does not model the mask, so those slots are
        # compared against -1 instead of the expert it would have picked.
        if padding is not None:
            i_ref[padding] = -1
        ref_idx = int((new["ids"] != i_ref).sum())
        ref_w = float((new["weights"] - w_ref).abs().max())
        cases.append(
            {
                "case": tag,
                "rows": rows,
                "k": k,
                "renorm": renormalize,
                "sigmoid": sigmoid,
                "padding": padding is not None,
                "bitwise_ids": same_idx,
                "bitwise_weights": same_w,
                "ref_idx_mismatch": ref_idx,
                "ref_weight_maxdiff": ref_w,
            }
        )

    for dist in ("random", "tie_grid"):
        for rows in (1, 8, 512, 4096):
            for k in (1, 8):
                for renormalize in (False, True):
                    for sigmoid in (False, True):
                        if dist == "random":
                            logits = torch.randn(
                                (rows, experts), device=DEV, dtype=dtype
                            )
                        else:
                            # A coarse grid makes equal scores common, which is the
                            # only way the tie rule is exercised at all.
                            logits = (
                                (torch.randn((rows, experts), device=DEV) * 4)
                                .round()
                                .to(dtype)
                            )
                        numeric_case(f"{dist}", logits, k, renormalize, sigmoid)
    # The engine passes a padding mask on every launch: a padded row must come
    # out as index -1 from both selections.
    pad_logits = torch.randn((512, experts), device=DEV, dtype=dtype)
    padding = torch.zeros(512, dtype=torch.bool, device=DEV)
    padding[[3, 17, 400]] = True
    numeric_case("padding", pad_logits, 8, False, False, padding)
    numeric_case("padding_renorm", pad_logits, 8, True, False, padding)

    bad = [c for c in cases if not (c["bitwise_ids"] and c["bitwise_weights"])]
    refbad = [c for c in cases if c["ref_idx_mismatch"]]
    padded = [
        c
        for c in cases
        if c["padding"] and not (c["bitwise_ids"] and c["bitwise_weights"])
    ]
    print(
        f"configurations {len(cases)} | selected-vs-generic bitwise mismatches "
        f"{len(bad)} | reference index mismatches {len(refbad)}"
    )
    for c in bad[:8]:
        print("  MISMATCH", c)
    for c in refbad[:8]:
        print("  REF", c)

    # ---- 2. timing decomposition ------------------------------------------
    print("\n=== timing (us per launch, best of 5 x 200 launches) ===")
    timing = {}
    tiny_a = torch.empty(1, device=DEV)
    tiny_b = torch.empty(1, device=DEV)
    floor = bench(lambda: tiny_b.copy_(tiny_a))
    print(f"{'launch floor (1-element copy_)':<44} {floor:7.3f} us")
    timing["floor"] = floor

    def one(
        tag: str, rows: int, k: int, renormalize: bool, sigmoid: bool, bias
    ) -> float:
        logits = torch.randn((rows, experts), device=DEV, dtype=dtype)
        local = allocate(rows, k)
        us = bench(lambda: run_topk(logits, k, renormalize, bias, None, sigmoid, local))
        print(f"{tag:<44} {us:7.3f} us")
        timing[tag] = us
        return us

    for rows in (1, 8, 512, 1024, 4096, 8192):
        one(f"softmax k=8 rows={rows}", rows, 8, False, False, None)
    for rows in (1, 8, 512):
        one(f"softmax k=1 rows={rows}", rows, 1, False, False, None)
        one(f"softmax k=8 renorm rows={rows}", rows, 8, True, False, None)
        one(f"sigmoid k=8 rows={rows}", rows, 8, False, True, None)
        one(f"softmax k=8 ZERO-BIAS rows={rows}", rows, 8, False, False, zero_bias)
        one(f"softmax k=1 ZERO-BIAS rows={rows}", rows, 1, False, False, zero_bias)

    dec = timing["softmax k=8 rows=512"]
    dec_gen = timing["softmax k=8 ZERO-BIAS rows=512"]
    dec_k1 = timing["softmax k=1 rows=512"]
    print(
        f"\ndecode shape (512 rows): full {dec:.3f} us, k=1 {dec_k1:.3f} us -> "
        f"7 extra k-rounds cost {dec - dec_k1:.3f} us; launch floor {floor:.3f} us"
    )
    print(f"generic loop at the same shape: {dec_gen:.3f} us")
    print(f"TOPK_NUMERIC_OK={int(not bad)}")

    out = {
        "numerics": {
            "cases": cases,
            "all_bitwise": not bad,
            "all_ref_ok": not refbad,
            "padding_bitwise": not padded,
        },
        "timing": timing,
        "decode_rows_512": {"selected": dec, "generic": dec_gen, "k1": dec_k1},
    }
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(out, handle, indent=1)
        print("wrote", args.out)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
