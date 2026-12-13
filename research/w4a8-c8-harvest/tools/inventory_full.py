#!/usr/bin/env python3
"""Full-name inventory of a decode window: every kernel, n/step, ms/step, us/call."""

import argparse
import collections
import csv
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("client")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--min-count", type=float, default=0.5, help="min n/step")
    args = ap.parse_args()
    with open(args.client) as fh:
        meta = json.load(fh)
    itl = meta["itl_ms"]["mean"]
    lo = min(r["t_last"] for r in meta["req_mono_ns"]) - int(args.steps * itl * 1e6)
    hi = max(r["t_last"] for r in meta["req_mono_ns"])
    n, t = collections.Counter(), collections.Counter()
    marks = 0
    with open(args.trace, newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("Kind") != "KERNEL_DISPATCH":
                continue
            try:
                start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (lo <= start <= hi):
                continue
            nm = row["Kernel_Name"]
            n[nm] += 1
            t[nm] += end - start
            if "_gumbel_sample_kernel" in nm:
                marks += 1
    steps = marks
    print(f"counted steps: {steps}")
    print(f"{'n/step':>8} {'ms/step':>9} {'us/call':>8}  kernel")
    for nm, c in n.most_common():
        if c / steps < args.min_count:
            break
        print(
            f"{c / steps:8.2f} {t[nm] / 1e6 / steps:9.4f} {t[nm] / c / 1e3:8.2f}  {nm}"
        )


if __name__ == "__main__":
    main()
