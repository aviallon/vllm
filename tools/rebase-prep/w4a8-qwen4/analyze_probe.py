#!/usr/bin/env python3
"""Re-analyse a captured W4A8 session probe offline (no GPU, no torch).

The session writes the probe payload (what the workers saw) and the run report;
this script recomputes the landmine/packed-byte comparisons against the SOURCE
bf16 checkpoint with the same code the session used, so a harness-side bug
(a mis-attributed TP rank, a lost report file) can be re-examined from the
evidence instead of costing another GPU session.

Usage: analyze_probe.py --probe PROBE.json --src SRC_CHECKPOINT
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from session_harness import rank_of, verify_landmine


def _read_json(path: str):
    return json.loads(pathlib.Path(path).read_text())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default=None, help="JSON list of per-rank probes")
    ap.add_argument(
        "--report", default=None, help="a run report; its `probe` field is used"
    )
    ap.add_argument("--src", required=True, help="bf16 checkpoint directory")
    ap.add_argument("--layer", type=int, default=0)
    a = ap.parse_args(argv)

    if a.report:
        probe = _read_json(a.report)["probe"]
    elif a.probe:
        probe = _read_json(a.probe)
    else:
        raise SystemExit("pass --probe or --report")
    text = _read_json(f"{a.src}/config.json").get("text_config")
    cfg = {
        "hidden": text["hidden_size"],
        "intermediate": text["moe_intermediate_size"],
        "layers": text["num_hidden_layers"],
    }
    report: dict = {}
    ok = verify_landmine(probe, a.src, cfg, report)
    for i, res in enumerate(probe):
        entry = res.get("entry") or {}
        print(
            f"rank{rank_of(res, i)}: layers={res.get('n_moe_layers')} "
            f"experts={entry.get('experts_cls')} "
            f"backend={entry.get('backend')} "
            f"w1_scale={entry.get('w1_scale_dtype')}/{entry.get('w1_scale_shape')} "
            f"w2_scale={entry.get('w2_scale_dtype')}/{entry.get('w2_scale_shape')}"
        )
    for key in sorted(report):
        val = report[key]
        if isinstance(val, dict) and "matches" in val:
            print(
                f"{'PASS' if val['matches'] else 'FAIL'} {key} "
                f"max_rel_diff={val.get('max_rel_diff')}"
            )
        else:
            print(f"{'PASS' if val else 'FAIL'} {key} (value={val})")
    print("ANALYSIS_OK" if ok else "ANALYSIS_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
