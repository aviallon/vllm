#!/usr/bin/env python3
"""Two-way kernel census of one rocprofv3 trace: every expected kernel is either
ON THE WIRE or explicitly counted as absent.

A census that only lists what it saw cannot prove absence -- the campaign learned
that the hard way ("a kernel we did not list did not run"). So the expectation is
written down here, per shape, and the trace is checked against it:

  PRESENT      at least one dispatch expected, and reported with its count
  ABSENT       zero dispatches expected; the zero is printed, not omitted
  SHAPE-GATED  present in the band the dispatcher routes (n = 6..8) and absent
               outside it; this is the dense path-N predicate, so n=8 and n=16
               together are the A/B of the predicate itself

Reference counts are production's own (`justai143/150` census, two passes of the
same n=16 decode load), used only to say whether the fused seam MOVED a site off
the two-launch chain (`_hc_combine_norm_kernel` 44 635 -> ?), never to pass or
fail by equality.

Usage: census_expected.py <trace-dir> <n8|n16|probe>
"""

from __future__ import annotations

import csv
import pathlib
import re
import sys

# substring -> (verdict, reference count or None)
EXPECT_N8 = (
    ("_hc_combine_norm_ar_kernel", "PRESENT", None,
     "the hc-ar fused seam (rows <= FUSE_MAX_ROWS = 32, so decode is in regime)"),
    ("_fused_rowgate_sigmoid_mul_kernel", "PRESENT", None,
     "the fused row gate (VLLM_ROWGATE_FUSION defaults to 1)"),
    ("dense_gemm_n_kernel", "PRESENT", None,
     "dense path N, routed at n = 6..8 -- n=8 is INSIDE the band"),
    ("moe_gemm_w4a8_kernel", "PRESENT", None, "the W4A8 MoE gfx90a kernel"),
    # The W4A8 decode chain in THIS tree is topk -> hist/schedule/scatter ->
    # moe_gemm_w4a8 -> silu_mul_quant -> reduce. `moe_prep_decode_kernel` is the
    # PREVIOUS lineage's prep kernel and is correctly absent here -- the first
    # version of this list was taken from the justai143 census and named it, so
    # its absence is a fact about the list, not about the release.
    ("topkGating", "PRESENT", None, "the MoE top-k gate (router)"),
    ("moe_silu_mul_quant_kernel", "PRESENT", None, "the W4A8 MoE activation"),
    ("moe_reduce_kernel", "PRESENT", None, "the W4A8 MoE row reduction"),
    ("cross_device_reduce", "PRESENT", None, "the custom all-reduce (TP=2)"),
    ("_hc_combine_norm_kernel", "PRESENT-LE", 44635,
     "the two-launch chain: still used off the AR sites, so it must REMAIN but "
     "drop once the AR sites move to the fused kernel"),
    ("sigmoid_kernel_cuda", "ABSENT", None,
     "the eager row gate's sigmoid, replaced by the fused op"),
    ("nocast<MulFunctor", "ABSENT", None,
     "the eager row gate's mul, replaced by the fused op"),
)

EXPECT_N16 = tuple(
    (name, "ABSENT" if name == "dense_gemm_n_kernel" else verdict, ref, why)
    for name, verdict, ref, why in EXPECT_N8
)

# The shape-targeted probe: one EAGER call whose token count is 8, so both
# predicates the decode trace could not answer are asked where the tracer can see
# them -- path N inside its n = 6..8 band, the seam inside its rows <= 32 regime.
# Only the three kernels the question is about: a full census of a single 8-row
# prefill would say nothing about decode.
EXPECT_PROBE = (
    ("dense_gemm_n_kernel", "PRESENT", None,
     "dense path N on an eager 8-row call -- the predicate's own band"),
    ("_hc_combine_norm_ar_kernel", "PRESENT", None,
     "the hc-ar fused seam on an eager 8-row call (rows <= 32)"),
    ("_hc_combine_norm_kernel", "PRESENT", None,
     "the two-launch chain, which must remain for the sites the seam does not take"),
)

EXPECT = {"n8": EXPECT_N8, "n16": EXPECT_N16, "probe": EXPECT_PROBE}


def main() -> int:
    trace = pathlib.Path(sys.argv[1])
    shape = sys.argv[2]
    expect = EXPECT[shape]
    files = sorted(trace.rglob("*_kernel_trace.csv"))
    if not files:
        print(f"FATAL: no *_kernel_trace.csv under {trace} -- the census cannot be taken")
        return 2

    per_rank: list[dict[str, int]] = []
    total: dict[str, int] = {}
    for f in files:
        counts: dict[str, int] = {}
        with f.open(newline="") as fh:
            rd = csv.DictReader(fh)
            for row in rd:
                name = row.get("Kernel_Name") or ""
                for sub, *_ in expect:
                    if sub in name:
                        counts[sub] = counts.get(sub, 0) + 1
        per_rank.append(counts)
        for k, v in counts.items():
            total[k] = total.get(k, 0) + v
        print(f"-- {f.name}: {sum(counts.values())} matched dispatches of the census set")

    print()
    print(f"=== census {shape}: {len(files)} rank(s), {len(expect)} expected kernels ===")
    print(f"{'verdict':<12} {'wanted':<12} {'count':>9}  kernel (reason)")
    failures = 0
    for sub, verdict, ref, why in expect:
        n = total.get(sub, 0)
        if verdict == "PRESENT":
            ok, want = n > 0, ">=1"
        elif verdict == "ABSENT":
            ok, want = n == 0, "==0"
        else:  # PRESENT-LE
            ok, want = 0 < n <= ref, f"1..{ref}"
        if not ok:
            failures += 1
        print(f"{'OK' if ok else 'FINDING':<12} {want:<12} {n:9d}  {sub}  -- {why}")
        if ref and verdict == "PRESENT-LE":
            print(f"{'':<12} {'':<12} {ref - n:9d}  (moved off the chain vs {ref} in prod)")

    # Two-way: the census is only a census if both ranks agree.
    print()
    print("per-rank counts (a census is two-way: both ranks must agree):")
    for sub, *_ in expect:
        row = [r.get(sub, 0) for r in per_rank]
        agree = len(set(row)) == 1
        print(f"   {row}  {'agree' if agree else 'DISAGREE'}  {sub}")
        if not agree:
            failures += 1

    print()
    print(f"CENSUS {shape}: {'PASS' if failures == 0 else f'{failures} FINDING(s)'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
