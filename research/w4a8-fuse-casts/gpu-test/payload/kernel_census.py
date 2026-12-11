#!/usr/bin/env python3
"""Census of a rocprofv3 kernel trace, sliced into phases at its own gaps.

Runs INSIDE the gpu-test session pod, on the CSV kernel trace the profiled serve
wrote. The question is the doctrine's: are the NEW kernels on the wire (path N
dense, the W4A8 MoE GEMM, the M<=4 GEMV band), counted by name and per phase —
not "the server answered".

Slicing: the client (`profile_client.py`) inserts a GAP_S idle gap between
phases (and at the start of the run, after the load/capture). The trace is cut
from its tail at every gap >= --gap, so no wall-clock/GPU-clock calibration is
involved: the last segment is the c=8 phase, the one before it the c=1 phase, the
one before that the warmup, and everything before that is load + cudagraph
capture.

Usage:
  kernel_census.py <trace.csv|trace-dir> --gap 10 --out /results
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys

# The kernels this release is ABOUT (the directive's list), plus the families
# that are supposed to disappear or accompany them, plus the seam's other nodes.
PATTERNS = {
    "pathn_n": r"dense_gemm_n_kernel",
    "pathn_m": r"dense_gemm_m_kernel",
    "pathn_v": r"dense_gemm_v_kernel",
    "gemv_up": r"moe_gemv_up_kernel",
    "gemv_down": r"moe_gemv_down_kernel",
    "moe_gemm_w4a8": r"moe_gemm_w4a8_kernel",
    "moe_topk": r"moe_topk_kernel",
    "moe_hist": r"moe_hist_kernel",
    "moe_schedule": r"moe_schedule_kernel",
    "moe_scatter": r"moe_scatter_kernel",
    "moe_align_fused": r"moe_align_fused_kernel",
    "moe_act_quant": r"moe_act_quant_kernel",
    "moe_prep": r"moe_prep_kernel",
    "moe_silu_quant": r"moe_silu_quant32_kernel",
    "moe_reduce": r"moe_reduce_kernel",
    "tensile_cijk": r"^Cijk_",
    "triton_fused_moe": r"fused_moe_kernel",
    "custom_ar_store_partial": r"_store_partial_kernel",
    "custom_ar_reduce_norm": r"_reduce_and_normalize_kernel",
    "cross_device_reduce": r"cross_device_reduce",
    "rocm_unquantized_gemm_llmm1": r"LLMM1",
    "aiter_triton_gemm": r"triton_",
}
COMPILED = {k: re.compile(v) for k, v in PATTERNS.items()}

NAME_COLS = ("Kernel_Name", "KernelName", "kernel_name", "Name")
START_COLS = ("Start_Timestamp", "start_timestamp", "Start_Timestamp(ns)")
END_COLS = ("End_Timestamp", "end_timestamp", "End_Timestamp(ns)")
DUR_COLS = ("Duration", "duration", "Duration(ns)")


def pick(fieldnames, candidates):
    for c in candidates:
        if c in fieldnames:
            return c
    return None


def read_rows(path):
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        rd = csv.DictReader(fh)
        fn = rd.fieldnames or []
        ncol = pick(fn, NAME_COLS)
        scol = pick(fn, START_COLS)
        ecol = pick(fn, END_COLS)
        dcol = pick(fn, DUR_COLS)
        if ncol is None:
            raise SystemExit(f"FATAL: no kernel-name column in {path}: {fn}")
        rows = []
        for r in rd:
            name = r.get(ncol) or ""
            try:
                start = int(r[scol]) if scol else None
                end = int(r[ecol]) if ecol else None
                dur = int(r[dcol]) if dcol else (
                    (end - start) if (start is not None and end is not None) else 0
                )
            except (TypeError, ValueError):
                continue
            rows.append((start or 0, dur, name))
    return rows


def segments(rows, gap_ns):
    """Cut the dispatch list (sorted by start) at every gap >= gap_ns."""
    rows = sorted(rows, key=lambda r: r[0])
    segs, cur = [], []
    last_end = None
    for start, dur, name in rows:
        end = start + dur
        if last_end is not None and start - last_end >= gap_ns:
            segs.append(cur)
            cur = []
        cur.append((start, dur, name))
        last_end = max(last_end or 0, end)
    if cur:
        segs.append(cur)
    return segs


def census(rows):
    tot = {}
    for _, dur, name in rows:
        d = tot.setdefault(name, [0, 0])
        d[0] += 1
        d[1] += dur
    return tot


def pattern_counts(tot):
    out = {}
    for key, rx in COMPILED.items():
        calls = 0
        dur = 0
        insts = {}
        for name, (c, d) in tot.items():
            if rx.search(name):
                calls += c
                dur += d
                insts[name] = insts.get(name, 0) + c
        out[key] = {
            "calls": calls,
            "total_us": round(dur / 1000.0, 1),
            "instantiations": dict(
                sorted(insts.items(), key=lambda kv: -kv[1])[:12]
            ),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="kernel trace CSV, or a directory holding them")
    ap.add_argument("--gap", type=float, default=10.0, help="gap seconds")
    ap.add_argument("--out", default="/results")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--segment-csv", type=int, default=1,
                    help="also write a bounded CSV of the key patterns per phase")
    a = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(a.path, "**", "*kernel_trace*.csv"),
                             recursive=True)) if os.path.isdir(a.path) else [a.path]
    if not paths:
        paths = sorted(glob.glob(os.path.join(a.path, "**", "*.csv"), recursive=True))
    if not paths:
        print(f"FATAL: no trace CSV under {a.path}")
        return 1
    print(f"TRACE_FILES={len(paths)}")
    for p in paths:
        print(f"  {p} ({os.path.getsize(p)} B)")

    all_rows = []
    for p in paths:
        try:
            all_rows.extend(read_rows(p))
        except SystemExit as e:
            print(str(e))

    if not all_rows:
        print("FATAL: no dispatch rows parsed")
        return 1
    print(f"DISPATCHES={len(all_rows)}")

    segs = segments(all_rows, int(a.gap * 1e9))
    span = (max(r[0] + r[1] for r in all_rows) - min(r[0] for r in all_rows)) / 1e9
    print(f"TRACE_SPAN_S={span:.1f} SEGMENTS={len(segs)}")

    TAIL = ["warmup", "A_c1", "A2_c1heavy", "B_c8"]
    labels = ["load/capture"] * max(0, len(segs) - len(TAIL)) + TAIL
    labels = labels[-len(segs):] if segs else []
    report = {"gap_s": a.gap, "dispatches": len(all_rows), "segments": []}
    # tail-anchored labels: B is last, A the one before, warmup before that
    for i, (seg, label) in enumerate(zip(segs, labels)):
        tot = census(seg)
        pc = pattern_counts(tot)
        start = min(s[0] for s in seg) / 1e9
        end = max(s[0] + s[1] for s in seg) / 1e9
        entry = {
            "index": i,
            "label": label,
            "dispatches": len(seg),
            "start_s": round(start, 3),
            "end_s": round(end, 3),
            "span_s": round(end - start, 3),
            "patterns": pc,
            "top": [
                {"kernel": n, "calls": c, "total_us": round(d / 1000.0, 1)}
                for n, (c, d) in sorted(tot.items(), key=lambda kv: -kv[1][0])[:a.top]
            ],
        }
        report["segments"].append(entry)
        print(f"--- SEGMENT {i} label={label} dispatches={len(seg)} "
              f"span={entry['span_s']}s")
        for key in ("pathn_n", "gemv_up", "gemv_down", "moe_gemm_w4a8",
                    "tensile_cijk", "triton_fused_moe", "cross_device_reduce"):
            v = pc[key]
            print(f"    {key:>22}: calls={v['calls']:>7} total_us={v['total_us']:>10}"
                  f" insts={list(v['instantiations'])[:4]}")

        if a.segment_csv:
            out = os.path.join(a.out, f"pattern-kernels-seg{i}-{label}.csv"
                               .replace("/", "_"))
            rx_any = re.compile("|".join(COMPILED[k].pattern for k in
                                         ("pathn_n", "gemv_up", "gemv_down",
                                          "moe_gemm_w4a8", "tensile_cijk")))
            keep = [r for r in seg if rx_any.search(r[2])]
            with open(out, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["start_ns", "duration_ns", "kernel"])
                for start, dur, name in sorted(keep, key=lambda r: r[0]):
                    w.writerow([start, dur, name])
            print(f"    wrote {out} ({len(keep)} rows)")

    json.dump(report, open(os.path.join(a.out, "kernel-census.json"), "w"), indent=1)
    print("WROTE kernel-census.json")

    with open(os.path.join(a.out, "kernel-census.txt"), "w", encoding="utf-8") as fh:
        for e in report["segments"]:
            fh.write(f"=== segment {e['index']} {e['label']} "
                     f"dispatches={e['dispatches']} span={e['span_s']}s\n")
            for row in e["top"]:
                fh.write(f"{row['calls']:>8} {row['total_us']:>12.1f}us  "
                         f"{row['kernel'][:150]}\n")
    print("WROTE kernel-census.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
