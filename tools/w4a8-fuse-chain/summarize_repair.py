#!/usr/bin/env python3
"""The arms table, from the fetched aiperf exports (one line per arm and pass).

Usage: summarize_repair.py <dir> [<dir> ...]

Each dir holds `f1-<tag>-p<pass>.json` (extract.py's copy of
profile_export_aiperf.json) plus, optionally, `probe/probe-<tag>.json` and
`census-<tag>.json`. Two passes per arm are printed side by side with their
spread, because a single pass on this box has a 1-2 % run-to-run spread and the
question is whether the arms differ by more than that.
"""

from __future__ import annotations

import glob
import json
import os
import sys

FIELDS = [("output_token_throughput", "out tok/s"),
          ("output_token_throughput_per_user", "tok/s/user"),
          ("inter_token_latency", "ITL ms"),
          ("time_to_first_token", "TTFT ms")]


def passes(d: str) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    for p in sorted(glob.glob(os.path.join(d, "f1-*.json"))):
        base = os.path.basename(p)[3:-5]
        tag, _, pss = base.rpartition("-p")
        if not pss.isdigit():
            tag, pss = base, "1"
        m = json.load(open(p))
        row = {}
        for key, _ in FIELDS:
            v = m.get(key)
            row[key] = (v or {}).get("avg") if isinstance(v, dict) else v
        out.setdefault(tag, {})[int(pss)] = row
    return out


def main() -> int:
    dirs = sys.argv[1:] or ["."]
    arms: dict[str, dict[int, dict]] = {}
    for d in dirs:
        for tag, ps in passes(d).items():
            arms.setdefault(tag, {}).update(ps)
    if not arms:
        print("no f1-*.json found")
        return 1
    print(f"{'arm':10s} {'pass':5s} " + " ".join(f"{lbl:>11s}" for _, lbl in FIELDS))
    for tag in sorted(arms, key=lambda t: (len(t), t)):
        for ps in sorted(arms[tag]):
            r = arms[tag][ps]
            cells = " ".join(f"{r.get(k) if r.get(k) is None else round(r[k], 2):>11}"
                             for k, _ in FIELDS)
            print(f"{tag:10s} {ps:<5d} {cells}")
        vals = [arms[tag][ps].get("output_token_throughput")
                for ps in sorted(arms[tag])]
        vals = [v for v in vals if v]
        if len(vals) > 1:
            spread = (max(vals) - min(vals)) / (sum(vals) / len(vals)) * 100
            print(f"{'':10s} {'spread':5s} out tok/s {min(vals):.2f}..{max(vals):.2f}"
                  f"  = {spread:.2f} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
