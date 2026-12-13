#!/usr/bin/env python3
"""Per-cell view of the counters that decide whether the tier did anything.

Reads the `kvmetrics-<arm>-<cell>.txt` scrapes the session wrote (each one is
the whole /metrics body filtered to the interesting series) and prints, for
every cell, the cumulative transfer counters and the prefix-cache counters.
Because the counters are cumulative from engine start, the *delta* between two
consecutive scrapes of the same arm is what a cell contributed: that is what is
printed, alongside the raw value so a missed scrape is visible.

Usage: metrics_table.py <evidence-dir>
"""

from __future__ import annotations

import glob
import os
import re
import sys

ORDER = ("loaded", "c8-p1", "c8-p2", "c64-p1", "c64-p2",
         "churn-p1", "churn-p2", "long-p1", "long-p2", "final")

WANT = (
    "kv_offload_total_bytes_total",
    "prefix_cache_hits_total",
    "prefix_cache_queries_total",
    "kv_offload_cpu_cache_resident_perc",
    "kv_offload_cpu_chunk_evictions_total",
    "kv_offload_transfer_total",  # alt spelling in some builds
)


def parse(path: str) -> dict[str, float]:
    """name -> value, summed over series that differ only by engine label."""
    out: dict[str, float] = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^[^ ]+/(\w+)", line)
        # The scrape lines are `<tag>: <series>`; drop the tag prefix.
        line = line.split(": ", 1)[-1]
        if not any(w in line for w in WANT):
            continue
        name = line.split("{", 1)[0]
        try:
            val = float(line.rsplit(" ", 1)[1])
        except (IndexError, ValueError):
            continue
        out[name] = out.get(name, 0.0) + val
    return out


def main() -> int:
    root = sys.argv[1]
    arms = sorted({os.path.basename(p).split("-")[1]
                   for p in glob.glob(os.path.join(root, "kvmetrics-*.txt"))})
    for arm in arms:
        print(f"=== arm {arm} ===")
        prev: dict[str, float] = {}
        for cell in ORDER:
            p = os.path.join(root, f"kvmetrics-{arm}-{cell}.txt")
            if not os.path.exists(p):
                continue
            cur = parse(p)
            row = [f"  {cell:<9}"]
            for key, label in (
                ("vllm:kv_offload_total_bytes_total", "bytes"),
                ("vllm:prefix_cache_hits_total", "hits"),
                ("vllm:prefix_cache_queries_total", "queries"),
                ("vllm:kv_offload_cpu_cache_resident_perc", "resident"),
            ):
                v = cur.get(key)
                d = "" if key.endswith("resident_perc") else (
                    f" (+{(v - prev.get(key, 0.0)):.3g})" if v is not None else ""
                )
                row.append(f"{label}={('—' if v is None else f'{v:.4g}')}{d}")
            prev = cur
            print(" ".join(row))
            # The per-direction split, when the build labels it.
        for line in open(os.path.join(root, f"kvmetrics-{arm}-final.txt")
                         ) if os.path.exists(os.path.join(root, f"kvmetrics-{arm}-final.txt")) else []:
            if "kv_offload_total_bytes_total" in line:
                print(f"  final {line.strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
