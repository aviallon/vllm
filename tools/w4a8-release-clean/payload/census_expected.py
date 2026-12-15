#!/usr/bin/env python3
"""Two-way kernel census of one rocprofv3 trace, for the CLEAN release image
(c35e338b18, no plugin).

This is `w4a8-release-plugin/payload/census_expected.py` with its one premise
inverted. There the plugin was installed, so `_gfx90a_router_gemv_kernel` had
to be ON THE WIRE and a zero was a failure; here no plugin is installed, so
that kernel must be counted ZERO and a non-zero count is the failure -- it
would mean a plugin reached the image through some other door. A census that
only lists what it saw cannot prove absence, which is the whole reason this
file exists.

Two more differences from the plugin arm, both forced by the release itself:

  * the reference arm is `justai3` (c83edda7dc), not `justai4`. `justai3` is
    the same release built without a plugin, so the plugin-free families
    (`wvSplitK_hf_sml_`, `dense_gemm_n_kernel`) are paired against it;
  * `justai3` is NOT the same router as this image, and that is a fact of the
    release, not of this tool: c83edda7dc carries `aiter_topk_usable()` (the
    in-tree gfx90a veto of AITER's routing top-k) and c35e338b18 does not --
    `7b78f7aa88` moved that veto into the order-80 `register_oot_aiter_gate`
    hook, which only the plugin closes. With no plugin in this image the gate
    is OPEN, so the routing top-k on gfx90a is AITER's, not vLLM's. The
    family deltas below are therefore REPORTED, not gated: the router split is
    whatever `served_router_topk` in the identity block says it is, and the
    census is the instrument that shows where it landed.

The reference counts are `justai3`'s own, measured on this node:

  shape   trace                                        rank coverage   values
  n=16    gpu-test-release0335-census/trace-census-n16  one-sided       wvSplitK 1 329, topkGating 249 (rank 0)
  probe   gpu-test-release0335-probe2/trace-probe       both ranks      wvSplitK 6 645, topkGating 960, path N 3 959 (per rank)
  n=8     gpu-test-release0335-census/trace-census-n8   empty           nothing captured -- no reference

Per rank: a rank whose CSV holds ZERO matched dispatches captured nothing (a
known rocprofv3-on-TP=2 defect of this campaign). Such a rank is reported as an
INSTRUMENT caveat and the census is marked one-sided; it is NOT counted as engine
disagreement.

Usage: census_expected.py <trace-dir> <n8|n16|probe>
"""

from __future__ import annotations

import csv
import pathlib
import sys

#: The model's MoE layer count: one routing top-k per layer per forward, so
#: every decode-window count divides by it.
MOE_LAYERS = 40

#: `justai3`'s own counts per shape: the plugin-free reference arm.
JUSTAI3 = {
    "n16": {"wvSplitK_hf_sml_": 1329, "topkGating": 249, "dense_gemm_n_kernel": 0},
    "probe": {"wvSplitK_hf_sml_": 6645, "topkGating": 960, "dense_gemm_n_kernel": 3959},
}

SHAPE_NOTE = {
    "n8": "no justai3 reference exists at n=8 (that trace captured nothing)",
    "n16": "justai3 n=16, rank 0, same client.py load",
    "probe": "justai3 probe (bnb=8 eager), per rank, both ranks agree",
}

#: (substring, verdict, reference or None, why).
#:
#: PRESENT  -- must be on the wire (count > 0).
#: ABSENT   -- must be counted zero; a non-zero count is a finding.
#: PRESENT-LE <ref> -- must remain and must not exceed the reference: the shape
#:            of a kernel that has to MOVE, not vanish.
BASE = (
    ("_gfx90a_router_gemv_kernel", "ABSENT", None,
     "the plugin's bf16 router GEMV: no plugin is installed in this image, so a "
     "non-zero count is the only way this kernel can exist here"),
    ("topkGating", "PRESENT", None,
     "the MoE top-k gate: one per layer per forward, prefill included"),
    ("wvSplitK_hf_sml_", "PRESENT-LE", None,
     "the rocBLAS bf16 small-M GEMM the router uses when vLLM's own top-k runs: "
     "remains, must not grow"),
    ("_hc_combine_norm_ar_kernel", "PRESENT", None,
     "the hc-ar fused seam (rows <= FUSE_MAX_ROWS = 32, so decode is in regime)"),
    ("_fused_rowgate_sigmoid_mul_kernel", "PRESENT", None,
     "the fused row gate (VLLM_ROWGATE_FUSION defaults to 1)"),
    ("moe_gemm_w4a8_kernel", "PRESENT", None, "the W4A8 MoE gfx90a kernel"),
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

#: Path N routes at n = 6..8 only: inside the band at n=8 and on the probe's
#: 8-row chunks, outside at n=16. n=8/n=16 together are the A/B of the predicate.
PATH_N = ("dense_gemm_n_kernel", "dense path N, routed at n = 6..8 only")

#: The two W4A8 kernels the decode chain uses. Measured ZERO on `justai3`'s own
#: probe trace as well (a single request of 8-row chunks fuses the activation and
#: the row reduction into `moe_gemm_w4a8_kernel`), so naming them on the probe
#: would be an absence that is a fact about the list.
MOE_TAIL = ("moe_silu_mul_quant_kernel", "moe_reduce_kernel")


def expectations(shape: str) -> tuple:
    """The expectation list for one shape, with the references that shape has."""
    refs = JUSTAI3.get(shape, {})
    out = []
    for name, verdict, ref, why in BASE:
        if name == "wvSplitK_hf_sml_":
            ref = refs.get(name)
            if ref is None:
                verdict, why = "PRESENT", why + " (no reference at this shape)"
        if name in MOE_TAIL and shape == "probe":
            continue
        out.append((name, verdict, ref, why))
        if name == "_fused_rowgate_sigmoid_mul_kernel":
            out.append((PATH_N[0], "ABSENT" if shape == "n16" else "PRESENT",
                        None, PATH_N[1]))
    return tuple(out)


def main() -> int:
    """Check one trace directory against the expectation list for its shape."""
    trace = pathlib.Path(sys.argv[1])
    shape = sys.argv[2]
    expect = expectations(shape)
    refs = JUSTAI3.get(shape, {})
    files = sorted(trace.rglob("*_kernel_trace.csv"))
    if not files:
        print(f"FATAL: no *_kernel_trace.csv under {trace} -- the census cannot be taken")
        return 2

    per_rank: list[dict[str, int]] = []
    total: dict[str, int] = {}
    for f in files:
        counts: dict[str, int] = {}
        with f.open(newline="") as fh:
            for row in csv.DictReader(fh):
                name = row.get("Kernel_Name") or ""
                for sub, *_ in expect:
                    if sub in name:
                        counts[sub] = counts.get(sub, 0) + 1
        per_rank.append(counts)
        for k, v in counts.items():
            total[k] = total.get(k, 0) + v
        print(f"-- {f.name}: {sum(counts.values())} matched dispatches of the census set")

    blind = [i for i, r in enumerate(per_rank) if sum(r.values()) == 0]

    # The references were measured on ONE rank, so the comparison is against the
    # trace's BUSIEST rank -- not against a total, which would double on a
    # two-way trace.
    busiest = {k: max((r.get(k, 0) for r in per_rank), default=0) for k in total}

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
            ok, want = 0 < busiest.get(sub, 0) <= ref, f"1..{ref}"
        failures += 0 if ok else 1
        print(f"{'OK' if ok else 'FINDING':<12} {want:<12} {n:9d}  {sub}  -- {why}")

    # Where the routing top-k landed, read against the paired arm. The reference
    # is the SAME window only if `topkGating` agrees: it is one call per MoE
    # layer per forward in both arms, so a disagreement measures the window, not
    # the image.
    print()
    if refs and busiest.get("topkGating", 0) == refs.get("topkGating"):
        for fam in ("wvSplitK_hf_sml_", "dense_gemm_n_kernel"):
            if fam in refs:
                got = busiest.get(fam, 0)
                print(f"   {fam} {refs[fam]} (justai3) -> {got} ({got - refs[fam]:+d}) per rank")
    elif refs:
        print("   note: this window is NOT the reference's (topkGating "
              f"{busiest.get('topkGating', 0)} vs {refs.get('topkGating')}), so no "
              "per-family delta is claimed here")
    if shape == "probe" and refs:
        got = busiest.get("dense_gemm_n_kernel")
        if got == refs.get("dense_gemm_n_kernel") and busiest.get(
            "topkGating"
        ) == refs.get("topkGating"):
            print("   -> path N is at the plugin-free baseline: the served router "
                  "geometry is justai3's")
        elif busiest.get("topkGating") == refs.get("topkGating"):
            print(f"   -> path N MOVED off the plugin-free baseline "
                  f"({refs.get('dense_gemm_n_kernel')} -> {got}): the served router is "
                  "not justai3's -- see served_router_topk in the identity block")

    print()
    print(f"implied forwards per rank, from topkGating/{MOE_LAYERS}: "
          f"{[round(r.get('topkGating', 0) / MOE_LAYERS, 2) for r in per_rank]}")
    print("per-rank counts (each rank must have SEEN a required kernel, or seen "
          "NONE of a forbidden one; equality is not required):")
    for sub, verdict, *_ in expect:
        row = [r.get(sub, 0) for r in per_rank]
        seen = all(v > 0 for v in row) if verdict != "ABSENT" else all(v == 0 for v in row)
        print(f"   {row}  {'OK' if seen else 'MISSING ON A RANK'}  {sub}")
        if not seen and not blind:
            failures += 1

    print()
    if blind:
        print(f"INSTRUMENT: rank(s) {blind} captured zero census dispatches -- the census is "
              "ONE-SIDED (per-rank coverage NOT established)")
    print(f"CENSUS {shape}: {'PASS' if failures == 0 else f'{failures} FINDING(s)'}"
          + (" -- one-sided (instrument)" if blind else " -- every rank captured"))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
