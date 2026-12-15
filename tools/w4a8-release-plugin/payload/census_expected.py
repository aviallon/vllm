#!/usr/bin/env python3
"""Two-way kernel census of one rocprofv3 trace, for the image that carries the
`vllm-gfx90a-plugin`.

A census that only lists what it saw cannot prove absence, so the expectation is
written down here, per shape, and the trace is checked against it. "Two-way" is
exactly that: every expected kernel is either ON THE WIRE or explicitly counted
as absent, and a kernel that must have disappeared is an expectation too.

What this image adds to the `justai3` list, and why each line is a gate:

  _gfx90a_router_gemv_kernel   the plugin's bf16 router GEMV. Zero on `justai3`
                               (no plugin) and zero on this image if the
                               predicate refuses the served shape, so a non-zero
                               count is the *only* proof that the plugin is on
                               the wire. One call per MoE layer per DECODE
                               forward (the op refuses more than MAX_TOKENS = 8
                               rows and falls back to `torch.mm`), so the count
                               must divide by 40 -- the model's MoE layer count.
  topkGating                   the router's own gate: one call per MoE layer per
                               forward, prefill included. So
                               `topkGating/40 - router/40` is the number of
                               PREFILL forwards in the window, which route
                               through the fallback by design.
  wvSplitK_hf_sml_             the rocBLAS bf16 small-M GEMM the router used to
                               be (the plugin report's §5). It must REMAIN (other
                               GEMMs and the >8-row fallback use it) and it must
                               not grow.

The reference counts are measured, not guessed, and `justai3` is the right
reference: it is this very tree built WITHOUT the plugin, so the two images are a
pair and not a cross-image comparison. Its counts come from the campaign's own
traces still on the node:

  shape   trace                                        rank coverage   values
  n=16    gpu-test-release0335-census/trace-census-n16  one-sided       wvSplitK 1 329, topkGating 249 (rank 0)
  probe   gpu-test-release0335-probe2/trace-probe       both ranks      wvSplitK 6 645, topkGating 960 (per rank)
  n=8     gpu-test-release0335-census/trace-census-n8   empty           nothing captured -- no reference

The probe is the decisive shape: `--max-num-batched-tokens 8` makes every prefill
chunk exactly 8 rows, which is the router kernel's own cap, so on the probe EVERY
forward routes through the plugin and `router == topkGating` is the strict
expectation (the plugin report's own 1 040 = 40 x 26). On a decode trace the same
rule is only an upper bound, because prefill chunks above 8 rows take the
fallback.

Per rank: a rank whose CSV holds ZERO matched dispatches captured nothing -- a
known rocprofv3-on-TP=2 defect of this campaign (rank 1's file is empty in both
`justai3` decode traces). Such a rank is reported as an INSTRUMENT caveat and the
census is marked one-sided; it is NOT counted as engine disagreement. Ranks are
NOT required to be EQUAL: rank 0 is also the engine's own process and pays the
warm-up/compile forwards, so measured counts differ (662 vs 120 router calls on
this image's n=8 trace). What is required is that every rank saw the kernel.

Usage: census_expected.py <trace-dir> <n8|n16|probe>
"""

from __future__ import annotations

import csv
import pathlib
import sys

#: The model's MoE layer count: one router GEMV and one top-k gate per layer per
#: forward, so every decode-window count must divide by it.
MOE_LAYERS = 40

#: `justai3`'s own counts per shape: the before arm of the pair.
JUSTAI3 = {
    "n16": {"wvSplitK_hf_sml_": 1329, "topkGating": 249, "dense_gemm_n_kernel": 0},
    "probe": {"wvSplitK_hf_sml_": 6645, "topkGating": 960, "dense_gemm_n_kernel": 3959},
}

SHAPE_NOTE = {
    "n8": "no justai3 reference exists at n=8 (that trace captured nothing)",
    "n16": "justai3 n=16, rank 0, same client.py load",
    "probe": "justai3 probe (bnb=8 eager), per rank, both ranks agree",
}

#: (substring, verdict, reference or None, why). PRESENT-LE means "must remain,
#: must not exceed the reference": the shape of a kernel that has to MOVE, not
#: vanish.
BASE = (
    ("_gfx90a_router_gemv_kernel", "PRESENT", None,
     "the plugin's bf16 router GEMV -- the only proof the plugin is on the wire"),
    ("topkGating", "PRESENT", None,
     "the MoE top-k gate: one per layer per forward, prefill included"),
    ("wvSplitK_hf_sml_", "PRESENT-LE", None,
     "the rocBLAS bf16 small-M GEMM the router left: remains, must not grow"),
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
#: would have been the same defect as the `moe_prep_decode_kernel` line the
#: campaign's first list carried: an absence that is a fact about the list.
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

    # The references were measured on ONE rank (justai3's rank 0, or a rank that
    # agreed with its peer), so the comparison is against the trace's BUSIEST
    # rank -- not against a total, which would double on a two-way trace and
    # would have read the probe's 6 045-per-rank as a growth against 6 645.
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
        if ref is not None and verdict == "PRESENT-LE":
            got = busiest.get(sub, 0)
            print(f"{'':<12} {'':<12} {ref - got:9d}  "
                  f"(moved off the family vs {ref} per rank: {SHAPE_NOTE[shape]})")

    # The plugin's own arithmetic: one router GEMV and one top-k gate per MoE
    # layer per forward, so both counts divide by the layer count, and prefill
    # (which the op refuses above 8 rows) is the gap between them -- unless the
    # serve made every chunk 8 rows, in which case there is no gap at all.
    router = busiest.get("_gfx90a_router_gemv_kernel", 0)
    topk = busiest.get("topkGating", 0)
    print()
    print("plugin pairing, PER RANK (one router GEMV per MoE layer per decode forward, "
          f"{MOE_LAYERS} layers):")
    print(f"   _gfx90a_router_gemv_kernel {router:9d}  = {router / MOE_LAYERS:.2f} x {MOE_LAYERS}")
    print(f"   topkGating                 {topk:9d}  = {topk / MOE_LAYERS:.2f} x {MOE_LAYERS}")
    if router == 0:
        print("   -> FINDING: the plugin dispatched nothing on this trace")
        failures += 1
    elif router > topk:
        print("   -> FINDING: more router calls than top-k gate calls")
        failures += 1
    else:
        print(f"   -> router/40 = {router / MOE_LAYERS:.2f}, topkGating/40 = {topk / MOE_LAYERS:.2f} "
              "implied forward(s)")
        if router % MOE_LAYERS or topk % MOE_LAYERS:
            # Not an engine defect: rocprofv3 drops dispatches on this stack
            # (the campaign's own traces are partial), so a fractional multiple
            # says the WINDOW is incomplete, and only the seeded count claims
            # "every layer, this many times" -- the ratio below is what is read.
            print("   note: not a whole number of layer passes -- the trace window is "
                  "partial (instrument), so read the counts, not the multiples")
        if shape == "probe" and router != topk:
            print(f"   -> FINDING: the probe's chunks are all 8 rows, so the plugin must "
                  f"serve EVERY forward here; {topk - router} call(s) missed it")
            failures += 1
        # Where the router's GEMM actually went, from the paired arm's own counts:
        # each family it used to occupy must drop by what the router took. Only
        # against a reference of the SAME window: `topkGating` is one call per MoE
        # layer per forward in both arms, so if the two disagree by more than the
        # router's own share, the windows differ and a difference of counts
        # measures the window, not the image (measured: a second probe captured
        # 5.58 forwards against the reference's 24 and would have "lost" 8 368).
        moved = {}
        if refs and busiest.get("topkGating", 0) == refs.get("topkGating"):
            for fam in ("wvSplitK_hf_sml_", "dense_gemm_n_kernel"):
                if fam in refs:
                    moved[fam] = refs[fam] - busiest.get(fam, 0)
        elif refs:
            print("   note: this window is NOT the reference's (topkGating "
                  f"{busiest.get('topkGating', 0)} vs {refs.get('topkGating')}), "
                  "so no per-family drop is claimed here")
        if moved:
            for fam, drop in moved.items():
                got = busiest.get(fam, 0)
                print(f"   {fam} {refs[fam]} (justai3) -> {got} ({got - refs[fam]:+d})")
            print(f"   -> the router took {router} per rank; those two families lost "
                  f"{sum(moved.values())} ({'+'.join(str(d) for d in moved.values())})")

    # Per rank: every rank must have SEEN the kernels (equality is not the rule:
    # rank 0 is also the engine process and pays the warm-up forwards).
    print()
    print("per-rank counts (each rank must have seen them; equality is not required):")
    print(f"   implied forwards per rank, from topkGating/40: "
          f"{[round(r.get('topkGating', 0) / MOE_LAYERS, 2) for r in per_rank]}")
    for sub, verdict, *_ in expect:
        row = [r.get(sub, 0) for r in per_rank]
        seen = all(v > 0 for v in row) if verdict != "ABSENT" else all(v == 0 for v in row)
        print(f"   {row}  {'seen' if seen else 'MISSING ON A RANK'}  {sub}")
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
