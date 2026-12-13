#!/usr/bin/env python3
"""Kernel census of a rocprofv3 --kernel-trace run: per-kernel count and
duration STATISTICS.

Why medians and not means: a cross-rank all-reduce's duration includes the time
it spent waiting for its peer, and the tail is enormous -- measured on this
stack, `cross_device_reduce_1stage` has a median of 7.68 us and a MEAN of 116.9
us with a 767 ms maximum, because one call in a load waited for the other rank
to finish a prefill. A mean over that is not a per-call cost; the median is, and
the p99 says how heavy the tail is.

Usage: census.py TRACE_DIR [SUBSTR ...]
"""

from __future__ import annotations

import collections
import csv
import pathlib
import statistics
import sys

GATE = (
    "hc_combine_norm",
    "cross_device_reduce",
    "rowgate",
    "sigmoid_kernel_cuda",
    "nocast<MulFunctor",
    "copyBuffer",
)


def stats(vals: list[int]) -> str:
    vals.sort()
    return (
        f"{len(vals):8d} med={statistics.median(vals) / 1e3:8.2f}us "
        f"mean={sum(vals) / len(vals) / 1e3:9.2f}us "
        f"p99={vals[int(len(vals) * 0.99)] / 1e3:9.2f}us"
    )


def main() -> int:
    root = pathlib.Path(sys.argv[1])
    subs = tuple(sys.argv[2:]) or GATE
    files = sorted(root.rglob("*_kernel_trace.csv"))
    if not files:
        print(f"no *_kernel_trace.csv under {root}", file=sys.stderr)
        return 2
    per_rank: dict[str, collections.Counter] = {}
    for f in files:
        durs: dict[str, list[int]] = collections.defaultdict(list)
        cnt: collections.Counter = collections.Counter()
        with f.open(newline="") as fh:
            rd = csv.reader(fh)
            next(rd)  # header
            for row in rd:
                if len(row) < 11:
                    continue
                name = row[7]
                cnt[name] += 1
                try:
                    durs[name].append(int(row[10]) - int(row[9]))
                except ValueError:
                    pass
        print(f"-- {f.name}: {sum(cnt.values())} dispatches, {len(cnt)} kernels")
        print("   --- gate kernels (median is the per-call cost):")
        for k in sorted(durs):
            if any(s in k for s in subs):
                print(f"   {stats(durs[k])}  {k[:70]}")
        print("   --- busiest by count:")
        for k, n in cnt.most_common(12):
            if k in durs:
                print(f"   {stats(durs[k])}  {k[:70]}")
        per_rank[f.name] = cnt
    if len(per_rank) > 1:
        ranks = list(per_rank)
        print("\n== per-rank counts of the gate kernels (a census is two-way: both ranks must agree) ==")
        for k in sorted({k for c in per_rank.values() for k in c}):
            if any(s in k for s in subs):
                got = [per_rank[r].get(k, 0) for r in ranks]
                print(f"   {str(got):60s} {k[:58]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
