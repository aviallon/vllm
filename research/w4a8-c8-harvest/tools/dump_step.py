#!/usr/bin/env python3
"""Print one decode step's dispatch sequence (full names) around a chosen kernel."""

import argparse
import csv
import json

STEPMARK = "_gumbel_sample_kernel"


def load(path, lo, hi):
    out = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("Kind") != "KERNEL_DISPATCH":
                continue
            try:
                start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
            except (KeyError, TypeError, ValueError):
                continue
            if lo <= start <= hi:
                out.append(
                    (
                        row["Kernel_Name"],
                        start,
                        end,
                        row["Stream_Id"],
                        row["Grid_Size_X"],
                        row["Grid_Size_Y"],
                        row["Workgroup_Size_X"],
                        row["Correlation_Id"],
                    )
                )
    out.sort(key=lambda r: r[1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("client")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--step", type=int, default=15, help="which step to print")
    ap.add_argument("--from-match", default=None)
    ap.add_argument("--around", type=int, default=40)
    args = ap.parse_args()
    with open(args.client) as fh:
        meta = json.load(fh)
    itl = meta["itl_ms"]["mean"]
    lo = min(r["t_last"] for r in meta["req_mono_ns"]) - int(args.steps * itl * 1e6)
    hi = max(r["t_last"] for r in meta["req_mono_ns"])
    rows = load(args.trace, lo, hi)
    marks = [i for i, r in enumerate(rows) if STEPMARK in r[0]]
    a, b = marks[args.step], marks[args.step + 1]
    seq = rows[a:b]
    print(
        f"step {args.step}: {len(seq)} dispatches,"
        f" {(seq[-1][1] - seq[0][1]) / 1e6:.2f} ms"
    )
    t0 = seq[0][1]
    start, end = 0, len(seq)
    if args.from_match:
        hit = next(i for i, r in enumerate(seq) if args.from_match in r[0])
        start = max(0, hit - args.around)
        end = min(len(seq), hit + args.around)
    for i in range(start, end):
        n, s, e, st, gx, gy, wg, cid = seq[i]
        short = n.replace("void ", "").replace("at::native::", "")[:96]
        print(
            f"{i:5d} {(s - t0) / 1e3:9.1f} {(e - s) / 1e3:7.2f}us st={st}"
            f" grid={gx}x{gy}/wg{wg} corr={cid}  {short}"
        )


if __name__ == "__main__":
    main()
