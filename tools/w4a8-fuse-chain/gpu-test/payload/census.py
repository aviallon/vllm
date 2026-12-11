#!/usr/bin/env python3
"""Whole-trace kernel census: calls and microseconds per kernel FAMILY.

Unlike the campaign's phased census this session runs ONE decode phase per
profiled serve (one arm = one env setting), so no gap slicing is involved: every
dispatch in the trace belongs to the arm. The question is the doctrine's — is the
new kernel on the wire, by name and count, and are the old paths gone.

Usage: census.py <trace.csv|dir> --tag <arm> --out <json>
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys

# Family -> substring/regex. The negatives are as important as the positives:
# a cast node or a triad kernel still firing means the arm did not take.
PATTERNS = {
    # W1/W2 (this wave)
    "prep_decode": r"moe_prep_decode_kernel",
    "prep": r"moe_prep_kernel",
    "gemv_down_out": r"moe_gemv_down_out_kernel",
    # the old paths that must disappear with the switch ON
    "moe_hist": r"moe_hist_kernel",
    "moe_schedule": r"moe_schedule_kernel",
    "moe_scatter": r"moe_scatter_kernel",
    "align_fused": r"moe_align_fused_kernel",
    # Anchored on the template argument, not on a loose `.*float`: the
    # demangled names carry their PARAMETER list, so `float*` in the signature
    # made one kernel match two families (measured: 1840 calls reported twice).
    "act_quant_prewave": r"moe_act_quant_kernel\(",
    "act_quant_bf16": r"moe_act_quant_kernel<__hip_bfloat16>",
    "act_quant_f32": r"moe_act_quant_kernel<float>",
    "cast_bf16_to_f32": r"bfloat16tofloat32_copy_kernel",
    "cast_f32_to_bf16": r"bfloat16_copy_kernel",
    # the seam's other nodes (context: they must not move)
    "gemv_up": r"moe_gemv_up_kernel",
    "gemv_down": r"moe_gemv_down_kernel",
    "moe_gemm_w4a8": r"moe_gemm_w4a8_kernel",
    "topk_gating": r"topkGating",
    "wvsplitk": r"wvSplitK",
    "LLMM1": r"LLMM1",
    "cross_device_reduce": r"cross_device_reduce",
}
COMPILED = {k: re.compile(v) for k, v in PATTERNS.items()}
NAME_COLS = ("Kernel_Name", "KernelName", "kernel_name", "Name")
DUR_COLS = ("Duration", "duration", "Duration(ns)", "Duration_Ns", "dur")
START_COLS = ("Start_Timestamp", "start", "Start_Timestamp(ns)")
END_COLS = ("End_Timestamp", "end", "End_Timestamp(ns)")


def trace_files(p: str) -> list[str]:
    if os.path.isdir(p):
        return sorted(glob.glob(os.path.join(p, "**", "*.csv"), recursive=True))
    return [p]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--tag", default="arm")
    ap.add_argument("--out", default="/results")
    a = ap.parse_args()

    files = trace_files(a.trace)
    rows = 0
    acc: dict[str, list[float]] = {}
    for f in files:
        with open(f, newline="", errors="replace") as fh:
            rd = csv.DictReader(fh)
            name_col = next((c for c in rd.fieldnames or [] if c in NAME_COLS), None)
            dur_col = next((c for c in rd.fieldnames or [] if c in DUR_COLS), None)
            st_col = next((c for c in rd.fieldnames or [] if c in START_COLS), None)
            en_col = next((c for c in rd.fieldnames or [] if c in END_COLS), None)
            if name_col is None:
                print(f"FATAL: no kernel-name column in {f}: {rd.fieldnames}",
                      file=sys.stderr)
                return 2
            if dur_col is None and not (st_col and en_col):
                print(f"NOTE: no duration and no start/end columns in {f}: "
                      "calls only", file=sys.stderr)
            for r in rd:
                rows += 1
                nm = r[name_col] or ""
                try:
                    if dur_col:
                        d = float(r[dur_col])
                    elif st_col and en_col:
                        # rocprofv3 -f csv carries ns timestamps, not a duration.
                        d = float(r[en_col]) - float(r[st_col])
                    else:
                        d = 0.0
                except (TypeError, ValueError):
                    d = 0.0
                for fam, rx in COMPILED.items():
                    if rx.search(nm):
                        e = acc.setdefault(fam, [0.0, 0.0])
                        e[0] += 1
                        e[1] += d
    if rows == 0:
        print("FATAL: the trace has no dispatches", file=sys.stderr)
        return 2

    out = {
        "tag": a.tag,
        "dispatches": rows,
        "families": {
            k: {"calls": int(v[0]), "us": round(v[1] / 1000.0, 1)}
            for k, v in sorted(acc.items())
        },
    }
    with open(os.path.join(a.out, f"census-{a.tag}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"=== census {a.tag}: {rows} dispatches ===")
    for k, v in out["families"].items():
        print(f"  {k:22s} {v['calls']:8d} calls  {v['us']:10.1f} us")
    return 0


if __name__ == "__main__":
    sys.exit(main())
