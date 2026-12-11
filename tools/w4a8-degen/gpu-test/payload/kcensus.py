#!/usr/bin/env python3
"""Kernel census from a rocprofv3 --kernel-trace CSV: what ran, how often, and
with which grid — the only way to see WHICH launch changes between two batch
sizes without guessing at the dispatcher's conditions.

  kcensus.py --trace DIR_OR_CSV --tag n4 --out /results
  kcensus.py --diff /results/census-n4.json /results/census-n5.json

A count is not a proof of use on its own; the diff is what answers the question
(which kernels appear, disappear, or change shape between 4 and 5 sequences).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict


def traces(path: str) -> list[str]:
    if os.path.isdir(path):
        found = sorted(glob.glob(os.path.join(path, "**", "*kernel*trace*.csv"), recursive=True))
        found += sorted(glob.glob(os.path.join(path, "**", "*trace*.csv"), recursive=True))
        return sorted(set(found))
    return [path]


def census(path: str) -> dict:
    counts: Counter = Counter()
    grids: dict[str, Counter] = defaultdict(Counter)
    for f in traces(path):
        with open(f, newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("Kind") != "KERNEL_DISPATCH":
                    continue
                name = row["Kernel_Name"]
                # the template arguments ARE the configuration: keep them
                counts[name] += 1
                grids[name][
                    f"{row['Grid_Size_X']}x{row['Grid_Size_Y']}x{row['Grid_Size_Z']}"
                ] += 1
    return {
        "counts": dict(counts),
        "grids": {k: dict(v.most_common(6)) for k, v in grids.items()},
        "total": sum(counts.values()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace")
    ap.add_argument("--tag", default="census")
    ap.add_argument("--out", default="/results")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--diff", nargs=2)
    a = ap.parse_args()

    if a.diff:
        left = json.load(open(a.diff[0]))
        right = json.load(open(a.diff[1]))
        names = sorted(set(left["counts"]) | set(right["counts"]))
        print(f"{'kernel':<70} {'left':>8} {'right':>8}  grids(left -> right)")
        for n in names:
            lc, rc = left["counts"].get(n, 0), right["counts"].get(n, 0)
            mark = "  " if lc == rc else ("+ " if lc == 0 else ("- " if rc == 0 else "* "))
            if lc == rc and lc > 0:
                continue
            lg = ",".join(left["grids"].get(n, {}).keys())
            rg = ",".join(right["grids"].get(n, {}).keys())
            print(f"{mark}{n[:68]:<68} {lc:>8} {rc:>8}  {lg} -> {rg}")
        return 0

    if not a.trace:
        ap.error("--trace or --diff is required")
    c = census(a.trace)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"census-{a.tag}.json")
    json.dump({"tag": a.tag, **c}, open(path, "w"), indent=1)
    print(f"{a.tag}: {c['total']} dispatches, {len(c['counts'])} distinct kernels")
    for name, n in Counter(c["counts"]).most_common(a.top):
        g = ",".join(c["grids"][name].keys())
        print(f"{n:>8}  {name[:66]:<66} grid {g}")
    print(f"WROTE {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
