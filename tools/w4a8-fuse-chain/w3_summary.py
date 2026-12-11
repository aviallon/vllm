#!/usr/bin/env python3
"""One table out of a W3 session's results: the serving numbers, the census, and
the router's per-call time at the decode grid.

    w3_summary.py <results-dir> [--prefill-ref <probe JSON>]

The census is the part that decides whether the port reached the wire: the whole
point is `topkGating`'s microseconds per call at grid 64, against the same bucket
in another session's trace (`topk_census.py` prints that bucket).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys


def load(path: str):
    with open(path) as handle:
        return json.load(handle)


FIELDS = (
    ("output_token_throughput", "out tok/s"),
    ("output_token_throughput_per_user", "tok/s/user"),
    ("inter_token_latency", "ITL ms"),
    ("time_to_first_token", "TTFT ms"),
)


def aiperf_table(results: str) -> None:
    print("=== aiperf (c=1, isl 1024, osl 256) ===")
    for path in sorted(glob.glob(os.path.join(results, "f1-*.json"))):
        tag = os.path.basename(path)[3:-5]
        m = load(path)
        cells = []
        for key, label in FIELDS:
            v = m.get(key)
            if isinstance(v, dict):
                cells.append(
                    f"{label} avg={v.get('avg', 0):.3f} p50={v.get('p50', 0):.3f}"
                )
        print(f"  {tag:<10} " + "  ".join(cells))


def census_table(results: str) -> None:
    print("\n=== census (profiled serve, whole trace) ===")
    for path in sorted(glob.glob(os.path.join(results, "census-*.json"))):
        d = load(path)
        print(f"  {d['tag']}: {d['dispatches']} dispatches")
        for fam, cell in d["families"].items():
            if fam in (
                "topk_gating",
                "gemv_up",
                "cross_device_reduce",
                "moe_gemm_w4a8",
            ):
                per = cell["us"] / cell["calls"] if cell["calls"] else 0.0
                print(
                    f"    {fam:<20} {cell['calls']:7d} calls  {cell['us']:9.1f} us"
                    f"  {per:7.3f} us/call"
                )


def prefill_identity(results: str, ref: str) -> None:
    """Compare this session's prefill top-k logprobs against a reference run's."""
    mine = os.path.join(results, "probe", "probe-cdef.json")
    if not os.path.exists(mine):
        mine = sorted(glob.glob(os.path.join(results, "probe", "probe-*.json")))[0]
    a = load(ref)["prefill"]["positions"]
    b = load(mine)["prefill"]["positions"]
    ra, rb = os.path.basename(ref), os.path.basename(mine)
    print(f"\n=== prefill logprobs: {ra} vs {rb} ===")
    if len(a) != len(b):
        print(f"  positions differ: {len(a)} vs {len(b)}")
        return
    same_ids = 0
    worst = 0.0
    entries = 0
    for pa, pb in zip(a, b):
        ids_a = [t[0] for t in pa] if isinstance(pa, list) else None
        ids_b = [t[0] for t in pb] if isinstance(pb, list) else None
        if ids_a is None or ids_b is None:
            continue
        if ids_a == ids_b:
            same_ids += 1
        for ta, tb in zip(pa, pb):
            entries += 1
            worst = max(worst, abs(float(ta[1]) - float(tb[1])))
    print(
        f"  identical top-k ids {same_ids}/{len(a)} positions, "
        f"max |dlogprob| {worst:.3e} over {entries} entries"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--prefill-ref", default="")
    a = ap.parse_args()
    aiperf_table(a.results)
    census_table(a.results)
    if a.prefill_ref:
        prefill_identity(a.results, a.prefill_ref)
    return 0


if __name__ == "__main__":
    sys.exit(main())
