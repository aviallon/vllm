#!/usr/bin/env python3
"""Emit the report's markdown tables from the gate CSV (no hand transcription).

Usage: report_tables.py CSV
"""

# This harness is GPU-only by construction: it times HIP events and captures
# CUDA graphs, so the device-generic wrappers the repo prefers would only
# obscure which device is being timed.
# ruff: noqa: TID251, B023, SIM115, B007, F841, E501, D403, SIM905, F541
# - the closures over loop variables are the point: every measured cell
#   builds its own captured graph, and the CSV writers live for the run.
# - the long lines are the printed tables, kept one row one line.

import csv
import sys
from collections import defaultdict

COUNTS = {
    "hc.inject": 80,
    "hc.up/mixer.up": 81,
    "mixer.down": 1,
    "mlp.gate": 40,
    "mlp.shared_expert_gate": 40,
    "mlp.shared_expert.gate_up": 40,
    "mlp.shared_expert.down": 40,
    "gdn.in_proj_qkvz": 30,
    "gdn.in_proj_ba": 30,
    "gdn.out_proj/qsa.o_proj": 40,
    "qsa.qkv_proj": 10,
    "qsa.indexer.index_qk_proj": 10,
    "ple.kv_proj": 1,
    "lm_head": 1,
}
ORDER = list(COUNTS)


def main() -> int:
    rows = list(csv.DictReader(open(sys.argv[1])))
    cell = defaultdict(dict)
    meta = {}
    for r in rows:
        t = r["graph_cold"] or r["graph_hot"]
        if t:
            cell[(r["module"], int(r["n"]))][r["impl"]] = float(t)
        meta[r["module"]] = (int(r["M"]), int(r["K"]), float(r["weight_MB"]))

    def ship(mod, n):
        m, k, mb = meta[mod]
        if 0 < n <= 5 and n != 5 and (m == 1 or m > 8) and (n <= 1 or mb < 256):
            return "wvSplitK"
        return "F.linear"

    print("### n = 1 (the c=1 regime)\n")
    print(
        "| family | /step | shipped | us | GB/s | LLMM1 | F.linear | aiter_tgemm | best |"
    )
    print("|---|---:|---|---:|---:|---:|---:|---:|---|")
    for mod in ORDER:
        c = cell.get((mod, 1), {})
        if not c:
            continue
        mb = meta[mod][2]
        s = ship(mod, 1)
        cand = {i: v for i, v in c.items() if i != "dispatcher"}
        b = min(cand, key=cand.get)
        print(
            f"| `{mod}` | {COUNTS[mod]} | {s} | {c[s]:.2f} | {mb * 1e3 / c[s]:.0f} "
            f"| {c.get('LLMM1', float('nan')):.2f} | {c.get('F.linear', float('nan')):.2f} "
            f"| {c.get('aiter_tgemm', float('nan')):.2f} | {b} ({b and cand[b]:.2f}) |"
        )

    print("\n### n = 8 (the c=8 regime)\n")
    print(
        "| family | /step | shipped | us | GB/s | best available | us | GB/s | n=1 GB/s |"
    )
    print("|---|---:|---|---:|---:|---|---:|---:|---:|")
    for mod in ORDER:
        c = cell.get((mod, 8), {})
        c1 = cell.get((mod, 1), {})
        if not c:
            continue
        mb = meta[mod][2]
        s = ship(mod, 8)
        cand = {i: v for i, v in c.items() if i != "dispatcher"}
        b = min(cand, key=cand.get)
        g1 = mb * 1e3 / min(v for i, v in c1.items() if i != "dispatcher")
        print(
            f"| `{mod}` | {COUNTS[mod]} | {s} | {c[s]:.2f} | {mb * 1e3 / c[s]:.0f} "
            f"| {b} | {cand[b]:.2f} | {mb * 1e3 / cand[b]:.0f} | {g1:.0f} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
