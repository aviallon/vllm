#!/usr/bin/env python3
"""Read the session's per-pass summaries and print the Python-vs-Rust table.

Input: a fetched results tree (the pod's /results). For every kind and cell, the
two arms' passes are printed side by side, with the spread between the two seeds
of the same arm — the resolution the comparison is entitled to — and the delta
between arms. Anything missing is printed as missing: a cell that did not run is
not a cell that ran fast.

Usage: analyze.py <results-dir> [--json out.json]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics

METRICS = [
    ("output_token_throughput_per_user", "tok/s/user", "avg"),
    ("output_token_throughput", "agg tok/s", "avg"),
    ("inter_token_latency", "ITL p50 ms", "p50"),
    ("inter_token_latency", "ITL p99 ms", "p99"),
    ("time_to_first_token", "TTFT p50 ms", "p50"),
    ("request_latency", "req p50 ms", "p50"),
]


def load(results_dir: str) -> dict:
    """Tag -> summary dict, from the per-pass files the pod wrote."""
    out: dict[str, dict] = {}
    pattern = os.path.join(results_dir, "**", "summary-*.json")
    for path in glob.glob(pattern, recursive=True):
        with open(path) as fh:
            data = json.load(fh)
        tag = data.get("tag") or os.path.basename(path)[len("summary-") : -len(".json")]
        # tag form: kind-frontend-cell-pN
        parts = tag.rsplit("-", 2)
        if len(parts) != 3:
            continue
        kind_frontend, cell, drop_pass = parts
        kind, _, frontend = kind_frontend.partition("-")
        out.setdefault(f"{kind}|{cell}", {}).setdefault(frontend, []).append(data)
    return out


def stat(summary: dict, key: str, field: str):
    value = summary.get(key)
    if isinstance(value, dict):
        return value.get(field)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    data = load(a.results_dir)
    table: dict[str, object] = {}
    header = "".join(f"{lbl:<16}" for _, lbl, _ in METRICS)
    print(f"{'kind/cell':<14}{'frontend':<10}{'pass':<6}" + header)

    def order(key: str) -> tuple:
        kind, cell = key.split("|")
        return (kind, int(cell[1:]) if cell[1:].isdigit() else 0, cell)

    for key in sorted(data, key=order):
        kind, cell = key.split("|")
        table[key] = {}
        for frontend in ("python", "rust"):
            passes = data[key].get(frontend, [])
            if not passes:
                print(f"{key:<14}{frontend:<10}{'--':<6}" + "MISSING")
                table[key][frontend] = None
                continue
            for i, summary in enumerate(passes, start=1):
                cells = []
                for metric, _, field in METRICS:
                    value = stat(summary, metric, field)
                    if isinstance(value, (int, float)):
                        cells.append(f"{value:<16.4g}")
                    else:
                        cells.append(f"{'-':<16}")
                print(f"{key:<14}{frontend:<10}{i:<6}" + "".join(cells))
            table[key][frontend] = {}
            for metric, label, field in METRICS:
                values = [stat(s, metric, field) for s in passes]
                values = [v for v in values if isinstance(v, (int, float))]
                if values:
                    table[key][frontend][label] = {
                        "mean": statistics.fmean(values),
                        "spread": max(values) - min(values) if len(values) > 1 else 0.0,
                        "values": values,
                    }
    print()
    head = f"{'kind/cell':<14}{'metric':<16}"
    head += f"{'python':<22}{'rust':<22}{'rust vs python':<14}"
    print(head)
    for key in sorted(table):
        py, rs = table[key].get("python"), table[key].get("rust")
        if not py or not rs:
            print(f"{key:<14}{'--':<16}{'arm missing':<22}")
            continue
        for _, label, _ in METRICS:
            p, r = py.get(label), rs.get(label)
            if not p or not r:
                continue
            delta = (r["mean"] / p["mean"] - 1.0) * 100.0 if p["mean"] else float("nan")
            table[key].setdefault("delta_pct", {})[label] = delta
            print(
                f"{key:<14}{label:<16}"
                f"{p['mean']:<10.4g}+/-{p['spread']:<9.3g}"
                f"{r['mean']:<10.4g}+/-{r['spread']:<9.3g}"
                f"{delta:+.2f} %"
            )
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(table, fh, indent=1)
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
