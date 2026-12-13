#!/usr/bin/env python3
"""Build the A/B table from the fetched aiperf exports.

Reads every `<arm>-<cell>/f1-<arm>-<cell>.json` under an evidence directory and
prints, per cell, the two arms side by side with the pass-to-pass spread of each
arm. The spread is printed because a delta smaller than it is not a delta: at
c=8 this engine's own two passes differ by 2.7 % in output throughput, so a
"−1 %" claim would be reading noise.

Usage: summarize.py <evidence-dir>
"""

from __future__ import annotations

import glob
import json
import os
import sys

PAIRS = ("c8", "c64", "churn", "long")
CELLS = tuple(f"{p}-{i}" for p in PAIRS for i in ("p1", "p2"))
ARMS = ("ctl", "off")
FIELDS = (
    ("output_token_throughput", "out_tok/s", 1),
    ("output_token_throughput_per_user", "tok/s/user", 2),
    ("inter_token_latency", "ITL_ms", 2),
    ("time_to_first_token", "TTFT_ms", 1),
    ("request_latency", "lat_ms", 1),
)


def val(m: dict | None, key: str) -> float | None:
    if m is None:
        return None
    v = m.get(key)
    if isinstance(v, dict):
        v = v.get("avg")
    return None if v is None else float(v)


def load(root: str, arm: str, cell: str) -> dict | None:
    p = os.path.join(root, f"{arm}-{cell}", f"f1-{arm}-{cell}.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def main() -> int:
    root = sys.argv[1]
    table: dict[tuple[str, str], dict] = {}
    for arm in ARMS:
        for cell in CELLS:
            m = load(root, arm, cell)
            if m is not None:
                table[(arm, cell)] = m
    missing = [f"{a}-{c}" for a in ARMS for c in CELLS if (a, c) not in table]
    if missing:
        print(f"MISSING: {missing}\n")

    print(f"{'cell':<10} {'metric':<12} {'ctl p1':>10} {'ctl p2':>10} "
          f"{'off p1':>10} {'off p2':>10} {'delta%':>8}")
    for p in PAIRS:
        p1, p2 = f"{p}-p1", f"{p}-p2"
        for key, label, nd in FIELDS:
            row = []
            for arm in ARMS:
                for c in (p1, p2):
                    m = table.get((arm, c))
                    v = val(m, key) if m else None
                    row.append("—" if v is None else f"{v:.{nd}f}")
            # Mean-to-mean delta, and the worst-case one, against the spread.
            def mean(arm):
                vs = [val(table.get((arm, c)), key) for c in (p1, p2)]
                vs = [v for v in vs if v is not None]
                return sum(vs) / len(vs) if vs else None

            ctl, off = mean("ctl"), mean("off")
            if ctl and off:
                d = (off / ctl - 1) * 100
                delta = f"{d:+.2f}"
            else:
                delta = "—"
            print(f"{p:<10} {label:<12} {row[0]:>10} {row[1]:>10} "
                  f"{row[2]:>10} {row[3]:>10} {delta:>8}")

    # The spreads, printed separately so nothing is read as a signal.
    print("\npass-to-pass spread, per arm (|p2/p1 - 1|):")
    for p in PAIRS:
        for key, label, _nd in FIELDS[:2]:
            bits = []
            for arm in ARMS:
                a = val(table.get((arm, f"{p}-p1")), key)
                b = val(table.get((arm, f"{p}-p2")), key)
                bits.append("—" if not (a and b) else f"{(b / a - 1) * 100:+.2f}%")
            print(f"  {p:<9} {label:<11} ctl {bits[0]:>8}  off {bits[1]:>8}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
