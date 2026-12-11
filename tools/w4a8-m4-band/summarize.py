#!/usr/bin/env python3
"""HARNESS: turn the four aiperf evidence trees into the W4A8/BF16 ratio tables.

Reads <evidence>/<run>/<tag>-f{1-c1,2-c8,2-c32,3-prefill}/profile_export_aiperf.json
(the wave-12 session layout) and prints one row per form and pass, with the
W4A8/BF16 ratio on the metric each form is read on:

  F1/F2  tok/s/user (p50) and ITL ms (p50)
  F3     prefill tok/s = isl / TTFT s, never aiperf's run-amortised throughput

Usage: summarize.py <evidence-root>   (default ~/.local/share/w4a8-m4-band-evidence)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

FORMS = {
    "f1-c1": "F1 c=1",
    "f2-c8": "F2a c=8",
    "f2-c32": "F2b c=32",
    "f3-prefill": "F3 prefill",
}
RUNS = {  # evidence dir -> (arm, pass)
    "e2e-w4a8-p1": ("w4a8", 1),
    "e2e-bf16-p1": ("bf16", 1),
    "e2e-w4a8-p2": ("w4a8", 2),
    "e2e-bf16-p2": ("bf16", 2),
}


def read(path: Path) -> dict | None:
    js = path / "profile_export_aiperf.json"
    if not js.is_file():
        return None
    return json.loads(js.read_text())


def stat(m: dict, key: str, field: str) -> float | None:
    v = m.get(key)
    if not isinstance(v, dict):
        return None
    x = v.get(field)
    return float(x) if isinstance(x, (int, float)) else None


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else
                Path.home() / ".local/share/w4a8-m4-band-evidence")
    data: dict[tuple[str, int], dict[str, dict]] = {}
    for run, (arm, pas) in RUNS.items():
        base = root / run
        if not base.is_dir():
            continue
        tag = "m4-" + ("bf16-p2" if run == "e2e-bf16-p2" else
                       "w4a8-p2" if run == "e2e-w4a8-p2" else arm)
        cells = {}
        for form in FORMS:
            m = read(base / f"{tag}-{form}")
            if m:
                cells[form] = m
        data[(arm, pas)] = cells

    head = f"{'form':12s} {'metric':14s}"
    for (arm, pas) in sorted(data):
        head += f" {arm:4s}p{pas}"
    print(head + "   ratio p1   ratio p2")
    print("-" * len(head))

    for form, label in FORMS.items():
        for metric, key, field in (
            ("tok/s/user", "output_token_throughput_per_user", "p50"),
            ("ITL ms", "inter_token_latency", "p50"),
            ("TTFT ms", "time_to_first_token", "p50"),
            ("out tok/s", "output_token_throughput", "avg"),
            ("err %", "request_error_rate", "avg"),
        ):
            row = f"{label:12s} {metric:14s}"
            vals: dict[tuple[str, int], float | None] = {}
            for k, cells in sorted(data.items()):
                m = cells.get(form)
                v = stat(m, key, field) if m else None
                vals[k] = v
                row += f" {v:7.2f}" if isinstance(v, float) else "       -"
            ratios = []
            for pas in (1, 2):
                w, b = vals.get(("w4a8", pas)), vals.get(("bf16", pas))
                ratios.append(w / b if (w and b) else None)
            r1, r2 = ratios
            row += (f"   {r1:8.3f}" if r1 else "          -")
            row += (f"   {r2:8.3f}" if r2 else "          -")
            if metric in ("tok/s/user", "TTFT ms") or form == "f3-prefill":
                print(row)
        if form == "f3-prefill":
            row = f"{label:12s} {'prefill tok/s':14s}"
            vals = {}
            for k, cells in sorted(data.items()):
                m = cells.get(form)
                ttft = stat(m, "time_to_first_token", "p50") if m else None
                isl = stat(m, "input_sequence_length", "avg") if m else None
                v = (isl / (ttft / 1000.0)) if (ttft and isl) else None
                vals[k] = v
                row += f" {v:7.1f}" if isinstance(v, float) else "       -"
            for pas in (1, 2):
                w, b = vals.get(("w4a8", pas)), vals.get(("bf16", pas))
                row += f"   {w / b:8.3f}" if (w and b) else "          -"
            print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
