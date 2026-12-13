#!/usr/bin/env python3
"""aiperf artifact dir -> the six numbers this campaign compares, and a JSON.

Prints, per pass:
  tok/s/user (output_token_throughput_per_user), out_tok/s (aggregate),
  ITL avg/p50/p99, TTFT avg/p50/p99, request latency, error rate, ISL/OSL,
  and (for a prefill pass) prompt_tokens / TTFT_p50 = the prefill rate.

Writes /results/summary-<tag>.json so the local table is built from the pod's
own export, not from a logged string.

Usage: summarize.py <artifact-dir> <tag>
"""

from __future__ import annotations

import glob
import json
import os
import sys

KEYS = [
    ("output_token_throughput_per_user", "tok/s/user"),
    ("output_token_throughput", "out_tok/s"),
    ("inter_token_latency", "ITL_ms"),
    ("time_to_first_token", "TTFT_ms"),
    ("request_latency", "req_ms"),
    ("input_sequence_length", "ISL"),
    ("output_sequence_length", "OSL"),
    ("request_error_rate", "err_frac"),
    ("benchmark_duration", "dur_s"),
]


def find(d: str, name: str) -> list[str]:
    return glob.glob(os.path.join(d, "**", name), recursive=True)


def main() -> int:
    d, tag = sys.argv[1], sys.argv[2]
    js = find(d, "profile_export_aiperf.json")
    if not js:
        print(f"{tag}: NO SUMMARY EXPORT in {d}")
        return 1
    m = json.load(open(js[0]))
    out: dict[str, object] = {"tag": tag, "dir": d}
    for key, label in KEYS:
        v = m.get(key)
        if isinstance(v, dict):
            out[key] = {k: v.get(k) for k in ("avg", "p50", "p99", "min", "max", "std")}
            print(
                f"  {tag}: {label:>11} avg={v.get('avg')} p50={v.get('p50')} p99={v.get('p99')}"
            )
        elif v is not None:
            out[key] = v
            print(f"  {tag}: {label:>11} {v}")
    # Prefill rate: the metric that matters for ONE long cold prompt. aiperf's
    # own input-throughput amortises over the whole run; this does not.
    isl = out.get("input_sequence_length")
    ttft = out.get("time_to_first_token")
    if isinstance(isl, dict) and isinstance(ttft, dict):
        tok = isl.get("avg") or isl.get("p50")
        for field in ("p50", "avg"):
            t = ttft.get(field)
            if tok and t:
                rate = float(tok) / (float(t) / 1000.0)
                out[f"prefill_tok_s_{field}"] = rate
                print(f"  {tag}: prompt_tokens/TTFT({field}) = {rate:.0f} tok/s "
                      f"({tok} tok / {t} ms)")
    # Per-request TTFT, when records were exported: the cache-hit detector.
    rows = []
    for p in find(d, "profile_export.jsonl"):
        for line in open(p):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    if rows:
        out["n_records"] = len(rows)
        out["record_keys"] = sorted(rows[0].keys())[:12]
        print(f"  {tag}: records={len(rows)} first_keys={out['record_keys']}")
    os.makedirs("/results", exist_ok=True)
    with open(f"/results/summary-{tag}.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
