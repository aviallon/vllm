#!/usr/bin/env python3
"""Per-STEP accounting of the c=1 decode path, from a rocprofv3 kernel trace.

The question this answers: at c=1, how many microseconds of the step does each
kernel family cost, and which of those kernels belong to the W4A8 wrapper rather
than to the arithmetic?

Two rules keep it honest:

* the step count comes from the CLIENT's own token counts (streamed chunks and
  the server's `usage.completion_tokens`), not from a guess;
* a per-layer kernel is identified by its MULTIPLICITY — it fires exactly
  `num_moe_layers` times per step — not by its name. A torch dtype-converting
  copy has a name nobody can predict across versions, but it cannot hide from
  arithmetic: 40 layers in, 40 calls per step out.

The segment is the A2 phase of profile_client.py: same c=1 decode, isl 64 (one
prefill step) and osl 256, so the segment's kernel time IS decode time.

Usage:
  account_c1.py <results-dir> [--layers 40] [--gap 10] [--rank 0]
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys

# Kernel families, matched on the rocprofv3 Kernel_Name. The wrapper families
# are the W4A8 seam's own dispatches; the rest are how the step spends the time
# around it.
FAMILIES = {
    "MoE: act_quant (x -> int8)": r"moe_act_quant_kernel",
    "MoE: schedule hist": r"moe_hist_kernel",
    "MoE: schedule scan": r"moe_schedule_kernel",
    "MoE: schedule scatter": r"moe_scatter_kernel",
    "MoE: gemv_up (GEMM1)": r"moe_gemv_up_kernel",
    "MoE: gemv_down (GEMM2)": r"moe_gemv_down_kernel",
    "MoE: gemm (M>4 band)": r"moe_gemm_w4a8_kernel",
    "MoE: silu/quant (separate)": r"moe_silu_mul_quant_kernel|moe_silu_quant32_kernel",
    "MoE: reduce (separate)": r"moe_reduce_kernel",
    "MoE: topk": r"moe_topk_kernel",
    # torch-level dtype-converting copies: the two candidates for the fp32 casts
    "TORCH copy/convert": (
        r"direct_copy_kernel|copy_kernel|elementwise_kernel|"
        r"CatArrayBatchedCopy|convert"
    ),
    "TORCH memset/fill": r"[Mm]emset|fillBuffer|fill_",
    "dense bf16 GEMM (LLMM1)": r"LLMM1",
    "dense path N": r"dense_gemm_n_kernel",
    "dense path M/V": r"dense_gemm_[mv]_kernel",
    "Tensile (Cijk)": r"^Cijk_",
    "triton (attention/indexer/hc)": r"triton_|_kernel$",
    "custom all-reduce": r"_store_partial_kernel|_reduce_and_normalize_kernel|"
    r"cross_device_reduce|all_reduce",
}

# Checked in order; the first match wins, so the specific families must come
# before the generic "triton (...) and friends" catch-all.
ORDER = [k for k in FAMILIES if not k.startswith("triton (")] + ["triton (attention/indexer/hc)"]

NAME_COLS = ("Kernel_Name", "KernelName", "kernel_name", "Name")
START_COLS = ("Start_Timestamp", "start_timestamp", "Start_Timestamp(ns)")
END_COLS = ("End_Timestamp", "end_timestamp", "End_Timestamp(ns)")
DUR_COLS = ("Duration", "duration", "Duration(ns)")


def pick(fields, cands):
    for c in cands:
        if c in fields:
            return c
    return None


def read_trace(path):
    rows = []
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        rd = csv.DictReader(fh)
        ncol, scol, ecol, dcol = (pick(rd.fieldnames or [], c)
                                  for c in (NAME_COLS, START_COLS, END_COLS, DUR_COLS))
        if not ncol or not (dcol or (scol and ecol)):
            raise SystemExit(f"FATAL: {path}: unusable columns {rd.fieldnames}")
        for r in rd:
            try:
                dur = int(r[dcol]) if dcol else int(r[ecol]) - int(r[scol])
                start = int(r[scol]) if scol else 0
            except (TypeError, ValueError):
                continue
            rows.append((start, dur, r.get(ncol) or ""))
    return rows


def segments(rows, gap_ns):
    rows.sort(key=lambda r: r[0])
    segs, cur, last_end = [], [], None
    for start, dur, name in rows:
        if last_end is not None and start - last_end >= gap_ns:
            segs.append(cur)
            cur = []
        cur.append((start, dur, name))
        last_end = max(last_end or 0, start + dur)
    if cur:
        segs.append(cur)
    return segs


def family_of(name):
    for key in ORDER:
        if re.search(FAMILIES[key], name):
            return key
    return "OTHER"


def client_steps(results):
    """Decode steps of the A2 phase, from the client's own streamed token counts."""
    log = os.path.join(results, "client-w4a8.log")
    if not os.path.exists(log):
        return None, []
    reqs, chunk_times = [], {}
    with open(log, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("REQ "):
                try:
                    reqs.append(json.loads(line[4:]))
                except json.JSONDecodeError:
                    pass
            elif line.startswith("MARK REQ_"):
                m = re.match(r"MARK REQ_(\S+?)_DECODE_(START|END) monotonic=([\d.]+)",
                             line)
                if m:
                    chunk_times.setdefault(m.group(1), {})[m.group(2)] = float(m.group(3))
    a2 = [r for r in reqs if re.search(r"-x\d+$", r.get("tag") or "")]
    # one decode step per generated token, minus the prefill step that emits the first
    steps = sum(max(0, (r.get("completion_tokens") or 0) - 1) for r in a2)
    itl = []
    for tag, t in chunk_times.items():
        if not re.search(r"-x\d+$", tag) or len(t) != 2:
            continue
        r = next((r for r in a2 if r.get("tag") == tag), None)
        n = (r or {}).get("chunks") or 0
        if n > 1:
            itl.append((t["END"] - t["START"]) / (n - 1) * 1000.0)
    return steps, itl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", help="the session's fetched results directory")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--gap", type=float, default=10.0)
    ap.add_argument("--rank", default="0")
    ap.add_argument("--top", type=int, default=45)
    a = ap.parse_args()

    prof_dir = os.path.join(a.results, "prof-w4a8")
    paths = sorted(glob.glob(os.path.join(prof_dir, "*.csv")))
    if not paths:
        print(f"FATAL: no trace CSV under {prof_dir}")
        return 1
    rank_paths = [p for p in paths if re.search(rf"_[0-9]*{re.escape(a.rank)}\.csv$", p)]
    if not rank_paths:
        rank_paths = paths
    print(f"TRACE_FILES={len(rank_paths)}")
    for p in rank_paths:
        print(f"  {os.path.basename(p)} ({os.path.getsize(p)} B)")

    rows = []
    for p in rank_paths:
        rows.extend(read_trace(p))
    print(f"DISPATCHES={len(rows)}")

    segs = segments(rows, int(a.gap * 1e9))
    span = (max(r[0] + r[1] for r in rows) - min(r[0] for r in rows)) / 1e9
    print(f"TRACE_SPAN_S={span:.1f} SEGMENTS={len(segs)}")

    steps, itl = client_steps(a.results)
    print(f"A2_DECODE_STEPS={steps} A2_ITL_MS={[round(x, 3) for x in itl]}")
    if not steps:
        print("FATAL: could not read the A2 step count from client-w4a8.log")
        return 1

    # A2 is the second-to-last segment (B_c8 is last, then A2, then A, warmup...)
    seg = segs[-2]
    per = {}
    for _, dur, name in seg:
        d = per.setdefault(name, [0, 0])
        d[0] += 1
        d[1] += dur
    total_us = sum(v[1] for v in per.values()) / 1000.0
    per_step_us = total_us / steps
    print(f"\n=== A2 segment: dispatches={len(seg)} kernel_us={total_us:.1f} "
          f"per_step_us={per_step_us:.1f} steps={steps}")
    if itl:
        print(f"    ITL from the client = {sum(itl) / len(itl):.3f} ms ; "
              f"kernel-sum/ITL = {per_step_us / 1000.0 / (sum(itl) / len(itl)):.1%}")

    fam = {}
    for name, (calls, dur) in per.items():
        k = family_of(name)
        d = fam.setdefault(k, [0, 0])
        d[0] += calls
        d[1] += dur
    print("\n=== by FAMILY (per decode step)")
    print(f"{'family':<32} {'calls/step':>10} {'us/step':>10} {'%step':>7}")
    for k, (calls, dur) in sorted(fam.items(), key=lambda kv: -kv[1][1]):
        print(f"{k:<32} {calls / steps:>10.1f} {dur / 1000 / steps:>10.2f} "
              f"{dur / 1000 / steps / per_step_us * 100:>6.1f}%")
    print(f"{'SUM':<32} {'':>10} {per_step_us:>10.2f}")

    print(f"\n=== kernels firing exactly {a.layers}x/step (one per layer)")
    for name, (calls, dur) in sorted(per.items(), key=lambda kv: -kv[1][1]):
        c = calls / steps
        if abs(c - a.layers) < 0.51:
            print(f"{c:>8.2f}/step {dur / 1000 / steps:>8.3f}us/step "
                  f"{dur / calls / 1000:>7.2f}us/call  {name[:110]}")

    print(f"\n=== top {a.top} kernels by per-step time")
    print(f"{'calls/step':>10} {'us/step':>9} {'us/call':>8}  kernel")
    for name, (calls, dur) in sorted(per.items(), key=lambda kv: -kv[1][1])[:a.top]:
        print(f"{calls / steps:>10.2f} {dur / 1000 / steps:>9.2f} "
              f"{dur / calls / 1000:>8.2f}  {name[:130]}")

    out = {
        "steps": steps,
        "itl_ms": itl,
        "kernel_us_per_step": round(per_step_us, 3),
        "families": {k: {"calls_per_step": round(v[0] / steps, 3),
                         "us_per_step": round(v[1] / 1000 / steps, 3)}
                     for k, v in fam.items()},
        "per_layer_kernels": [
            {"kernel": n, "calls_per_step": round(v[0] / steps, 3),
             "us_per_step": round(v[1] / 1000 / steps, 3),
             "us_per_call": round(v[1] / v[0] / 1000, 4)}
            for n, v in per.items() if abs(v[0] / steps - a.layers) < 0.51
        ],
        "kernels": [{"kernel": n, "calls_per_step": round(v[0] / steps, 3),
                     "us_per_step": round(v[1] / 1000 / steps, 3)}
                    for n, v in sorted(per.items(), key=lambda kv: -kv[1][1])],
    }
    path = os.path.join(a.results, "account-c1.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"\nWROTE {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
