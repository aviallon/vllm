"""Bucket the topkGating dispatches of a rocprofv3 kernel trace by grid shape.

The average per-call time quoted for the router mixes the one-row decode launches
with the thousands-of-rows prefill ones, so the decode cost is only visible once
the two are separated. Writes a small JSON, prints the table.

    python topk_census.py <trace.csv> [<out.json>]   (or TRACE=/OUT= env vars)
"""

import csv
import json
import os
import sys
from collections import defaultdict

NAME = "topkGating"


def main() -> None:
    args = sys.argv[1:]
    trace = os.environ.get("TRACE") or args[0]
    out = os.environ.get("OUT") or (args[1] if len(args) > 1 else None)
    buckets: dict[tuple[int, int, int], list[float]] = defaultdict(list)
    starts: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with open(trace, newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["Kernel_Name"]
            if NAME not in name:
                continue
            key = (
                int(row["Grid_Size_X"]),
                int(row["Workgroup_Size_X"]),
                int(row["Workgroup_Size_Y"]),
            )
            start = int(row["Start_Timestamp"])
            end = int(row["End_Timestamp"])
            buckets[key].append((end - start) / 1000.0)  # ns -> us
            starts[key[0], key[1], key[2]].append((start, end - start))

    summary = []
    for key, durations in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        durations.sort()
        n = len(durations)
        summary.append(
            {
                "grid": key[0],
                "wg": [key[1], key[2]],
                "calls": n,
                "mean_us": round(sum(durations) / n, 3),
                "p50_us": round(durations[n // 2], 3),
                "p99_us": round(durations[min(n - 1, int(n * 0.99))], 3),
                "total_us": round(sum(durations), 1),
            }
        )
        print(
            f"grid={key[0]:<6} wg={key[1]}x{key[2]:<3} calls={n:<7} "
            f"mean={summary[-1]['mean_us']:8.3f}us "
            f"p50={summary[-1]['p50_us']:8.3f}us p99={summary[-1]['p99_us']:9.3f}us "
            f"total={summary[-1]['total_us']:10.1f}us"
        )

    if out:
        with open(out, "w") as handle:
            json.dump(summary, handle, indent=1)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
