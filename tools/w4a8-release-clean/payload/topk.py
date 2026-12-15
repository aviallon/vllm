#!/usr/bin/env python3
"""Kernel-name histogram of one rocprofv3 trace, over the WHOLE trace.

`census.py` answers "how many of these families", which is the wrong instrument
for the question this image raises: the release changed the routing top-k's
dispatcher (no plugin, and c35e338b18 dropped `aiter_topk_usable()`), so the
kernels that appear and disappear may be ones no list of mine names. This dumps
every kernel name with its count and its median duration, per rank, so the
appearance and the disappearance are read off the trace instead of being
guessed.

Usage: topk.py <trace-dir> [N]
"""

from __future__ import annotations

import collections
import csv
import pathlib
import statistics
import sys


def main() -> int:
    root = pathlib.Path(sys.argv[1])
    top = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    files = sorted(root.rglob("*_kernel_trace.csv"))
    if not files:
        print(f"FATAL: no *_kernel_trace.csv under {root}", file=sys.stderr)
        return 2
    for f in files:
        cnt: collections.Counter = collections.Counter()
        durs: dict[str, list[int]] = collections.defaultdict(list)
        with f.open(newline="") as fh:
            rd = csv.reader(fh)
            next(rd)
            for row in rd:
                if len(row) < 11:
                    continue
                name = row[7]
                cnt[name] += 1
                try:
                    # row[9]/row[10] are the START/END timestamps in ns, not the
                    # duration: the CSV has 22 columns, and the duration is the
                    # difference (the read `census.py` makes).
                    durs[name].append(int(row[10]) - int(row[9]))
                except ValueError:
                    pass
        print(f"=== {f.name}: {sum(cnt.values())} dispatches, {len(cnt)} distinct kernels ===")
        if not cnt:
            print("   (empty: this rank captured nothing)")
            continue
        print(f"{'count':>9} {'median_us':>10}  kernel")
        for name, n in cnt.most_common(top):
            med = statistics.median(durs[name]) / 1e3 if durs.get(name) else float("nan")
            print(f"{n:9d} {med:10.2f}  {name}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
