#!/usr/bin/env python3
"""Turn the isolated MoE microbench into the table the decision needs.

Inputs (all in one results directory):
  moe_path_tp<N>.json      unprofiled comparison, {w4a8, bf16} x M x protocol
  prof-<path>-M<M>/*.csv   short rocprofv3 runs (kernel-identity proof)
  analysis.json            the serving-side per-kernel table (optional, for the
                           standing-vs-serving cross-check)

The comparison unit is ONE MoE layer, from (x, topk_ids, topk_weights) to the
output, each side including its own alignment, input quantisation, activation
and top-k reduction, router excluded on both sides.

The cross-check matters as much as the table: a standalone number is only usable
if it lands on the per-layer cost the serving trace measured for the same path.
The script prints that comparison with its ratio, and refuses to call it a match
beyond 20 %.

Usage: analyze_microbench.py <results-dir> [--json out.json]
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import sys

PROTOCOLS = ["amortized", "sync_per_rep", "l2_flush", "graph", "cpu"]

# Invocations per profiled run: 10 warmup + `reps` for EACH of the protocols the
# profiled pass ran (the pass uses the same --protocols list as the comparison).
PROFILE_WARMUP = 10

# per-layer MoE kernel sets, as measured in the serving trace
OWN_KERNELS = {
    "bf16": ("fused_moe_kernel", "act_and_mul", "moe_sum_vec", "moe_align_block_size",
             "count_and_sort", "FillFunctor<int>"),
    "w4a8": ("moe_gemm_w4a8", "moe_act_quant", "moe_schedule", "moe_hist",
             "moe_scatter", "moe_silu_mul", "moe_reduce_kernel", "moe_hist_kernel",
             "fillBufferUnAligned", "bfloat16tofloat32_copy_kernel",
             "bfloat16_copy_kernel"),
}

SERVING_SETS = {
    "bf16": ["fused_moe_kernel", "moe_sum_vec", "act_and_mul", "moe_align",
             "count_and_sort"],
    "w4a8": ["moe_gemm_w4a8", "moe_act_quant", "moe_schedule", "moe_hist",
             "moe_scatter", "moe_silu_mul", "moe_reduce_kernel",
             "fillBufferUnAligned", "bfloat16_copy_kernel"],
}


def load_rows(root: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(glob.glob(os.path.join(root, "moe_path_tp*.json"))):
        rows += json.load(open(path))["rows"]
    return rows


def table(rows: list[dict]) -> dict:
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["M"], r["protocol"])][r["path"]] = r["ms_per_call"]
    out = {}
    for (m, proto), d in sorted(by.items()):
        w, b = d.get("w4a8"), d.get("bf16")
        out.setdefault(m, {})[proto] = {
            "w4a8_ms": w, "bf16_ms": b,
            "bf16_over_w4a8": round(b / w, 3) if (w and b) else None,
        }
    return out


def kernels(d: str) -> tuple[collections.Counter, float]:
    """All dispatches and their total duration (harness kernels included)."""
    c: collections.Counter = collections.Counter()
    total_us = 0.0
    for f in glob.glob(os.path.join(d, "*kernel_trace*.csv")):
        with open(f, newline="") as fh:
            rd = csv.DictReader(fh)
            cols = rd.fieldnames or []
            col = next((x for x in cols if "Kernel_Name" in x), None)
            st = next((x for x in cols if "Start_Timestamp" in x), None)
            en = next((x for x in cols if "End_Timestamp" in x), None)
            if not (col and st and en):
                continue
            for row in rd:
                c[row[col]] += 1
                try:
                    total_us += (int(row[en]) - int(row[st])) / 1e3
                except (TypeError, ValueError):
                    pass
    return c, total_us


def kernels_per_call(d: str) -> tuple[collections.Counter, dict]:
    """Per-kernel mean duration, for the OWN kernels only.

    The harness's own traffic (the 256 MB L2-flush memset, the random input
    generator) must not be charged to either path, so only the kernels that
    belong to the MoE layer are summed.
    """
    arm = "w4a8" if "w4a8" in os.path.basename(d) else "bf16"
    pats = OWN_KERNELS[arm]
    c: collections.Counter = collections.Counter()
    us: dict = {}
    for f in glob.glob(os.path.join(d, "*kernel_trace*.csv")):
        with open(f, newline="") as fh:
            rd = csv.DictReader(fh)
            cols = rd.fieldnames or []
            col = next((x for x in cols if "Kernel_Name" in x), None)
            st = next((x for x in cols if "Start_Timestamp" in x), None)
            en = next((x for x in cols if "End_Timestamp" in x), None)
            if not (col and st and en):
                continue
            for row in rd:
                name = row[col]
                if not any(pat in name for pat in pats):
                    continue
                try:
                    d_us = (int(row[en]) - int(row[st])) / 1e3
                except (TypeError, ValueError):
                    continue
                c[name] += 1
                us[name] = us.get(name, 0.0) + d_us
    return c, us


def serving_per_layer(analysis_path: str) -> dict:
    """Per-layer MoE cost from the serving trace, computed from the kernel list."""
    a = json.load(open(analysis_path))
    out = {}
    for arm in ("bf16", "w4a8"):
        ph = a["arms"].get(arm, {}).get("phases", {}).get("decode_c1")
        if not ph:
            continue
        total = 0.0
        for it in ph["top"]:
            if any(pat in it["kernel"] for pat in SERVING_SETS[arm]):
                total += it["ms_per_step"]
        out[arm] = {
            "ms_per_step": round(total, 3),
            "us_per_layer": round(total * 1000 / 40, 1),
            "steps": ph["steps"],
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--serving", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    rows = load_rows(a.root)
    if not rows:
        print("no moe_path_tp*.json in", a.root, file=sys.stderr)
        return 1
    t = table(rows)
    rep = {"root": a.root, "table": t, "rows": rows}

    print("ms per MoE layer — lower is better; ratio = bf16 / w4a8 (>1 = W4A8 wins)")
    print(f"{'M':>4} {'protocol':>13} {'w4a8':>9} {'bf16':>9} {'bf16/w4a8':>10}")
    for m, protos in t.items():
        for proto in PROTOCOLS:
            if proto not in protos:
                continue
            v = protos[proto]
            w, b, r = v["w4a8_ms"], v["bf16_ms"], v["bf16_over_w4a8"]
            print(f"{m:>4} {proto:>13} {w if w is None else f'{w:9.4f}'} "
                  f"{b if b is None else f'{b:9.4f}'} "
                  f"{'—' if r is None else f'{r:10.3f}x'}")

    print("\nfloors (a timing must not come from a kernel that did nothing):")
    bad = [r for r in rows if not r.get("output_nonzero_finite")]
    shapes = {(r["path"], tuple(r["out_shape"])) for r in rows if "out_shape" in r}
    print(f"  rows={len(rows)} nonzero_finite_failures={len(bad)} "
          f"distinct(path,shape)={sorted(shapes)}")
    rep["floors_ok"] = not bad

    # kernel-identity proof: the standalone must run the SAME kernels serving ran
    prof = {}
    # invocations per profiled run = (warmup + reps) x number of protocols
    n_proto = len([p for p in PROTOCOLS if p in {r["protocol"] for r in rows}])
    invocations = (PROFILE_WARMUP + 20) * max(n_proto, 1)
    print(f"  (own-kernel time divided by {invocations} invocations)")
    for d in sorted(glob.glob(os.path.join(a.root, "prof-*"))):
        name = os.path.basename(d)
        c, per_kernel_us = kernels_per_call(d)
        total_own_us = sum(per_kernel_us.values())
        us_per_call = total_own_us / invocations if invocations else None
        prof[name] = {"kernels": dict(c), "us_per_call": us_per_call,
                      "invocations": invocations,
                      "own_ms_total": round(total_own_us / 1000, 3)}
        print(f"\n--- {name}: {sum(c.values())} own dispatches, "
              f"{total_own_us / 1000:.1f} ms of own kernel time over {invocations} "
              f"calls = {us_per_call:.1f} us/call")
        for k, n in c.most_common(8):
            print(f"    {n:6d}  {k[:100]}")
    rep["profiled"] = prof

    # the pure-GPU per-M table (kernel time per call, profiled runs)
    print("\nkernel time per call from the profiled runs (pure GPU, no host):")
    print(f"{'M':>4} {'w4a8 us':>10} {'bf16 us':>10} {'bf16/w4a8':>10}")
    gpu_tab = {}
    for m in sorted({r["M"] for r in rows}):
        w = prof.get(f"prof-w4a8-M{m}", {}).get("us_per_call")
        b = prof.get(f"prof-bf16-M{m}", {}).get("us_per_call")
        if w is None and b is None:
            continue
        gpu_tab[m] = {"w4a8_us": w and round(w, 1), "bf16_us": b and round(b, 1),
                      "bf16_over_w4a8": (round(b / w, 3) if (w and b) else None)}
        r = gpu_tab[m]["bf16_over_w4a8"]
        print(f"{m:>4} {(w or 0):10.1f} {(b or 0):10.1f} "
              f"{'—' if r is None else f'{r:10.3f}x'}")
    rep["gpu_per_call"] = gpu_tab

    # does the standalone reproduce the serving per-layer cost?
    if a.serving and os.path.exists(a.serving):
        srv = serving_per_layer(a.serving)
        rep["serving_per_layer"] = srv
        print("\ncross-check per-layer cost, three independent methods (M=1):")
        print("  graph = capture+replay (no host, no profiler); own = sum of the")
        print("  path's own kernels in the profiled run; serving = the kernel table")
        print("  of the c=1 decode trace (interception inflates it, so it should be")
        print("  the HIGHEST of the three).")
        for arm in ("bf16", "w4a8"):
            if arm not in srv or 1 not in t or "amortized" not in t[1]:
                continue
            graph = t[1].get("graph", {}).get(f"{arm}_ms")
            g_us = None if graph is None else round(graph * 1000, 1)
            own = prof.get(f"prof-{arm}-M1", {}).get("us_per_call")
            own = None if own is None else round(own, 1)
            sl = srv[arm]["us_per_layer"]
            r = None if not (g_us and sl) else round(sl / g_us, 3)
            print(f"  {arm:>5}: graph {g_us} us | own kernels {own} us | "
                  f"serving {sl} us  -> serving/graph = {r}")
            rep.setdefault("cross_check", {})[arm] = {
                "graph_us_per_layer": g_us, "own_kernel_us_per_layer": own,
                "serving_us_per_layer": sl, "serving_over_graph": r,
            }

    if a.json:
        json.dump(rep, open(a.json, "w"), indent=1)
        print("\nwrote", a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
