#!/usr/bin/env python3
"""aiperf export -> one line per field, for the arm table.

Usage: extract.py <aiperf-artifact-dir> <tag>
Writes /results/f1-<tag>.json (the whole export) and prints the four fields the
campaign compares.
"""

from __future__ import annotations

import glob
import json
import os
import sys

FIELDS = [
    ("output_token_throughput", "out_tok/s"),
    ("output_token_throughput_per_user", "tok/s/user"),
    ("inter_token_latency", "ITL_ms"),
    ("time_to_first_token", "TTFT_ms"),
    ("input_sequence_length", "ISL"),
    ("output_sequence_length", "OSL"),
]


def main() -> int:
    d, tag = sys.argv[1], sys.argv[2]
    js = glob.glob(os.path.join(d, "**", "profile_export_aiperf.json"),
                   recursive=True)
    if not js:
        print(f"{tag}: NO JSON EXPORT in {d}")
        return 1
    m = json.load(open(js[0]))
    with open(f"/results/f1-{tag}.json", "w") as fh:
        json.dump(m, fh, indent=1)
    for key, label in FIELDS:
        v = m.get(key)
        if isinstance(v, dict):
            print(f"  {tag}: {label:>11} avg={v.get('avg')} "
                  f"p50={v.get('p50')} p99={v.get('p99')}")
        elif v is not None:
            print(f"  {tag}: {label:>11} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
