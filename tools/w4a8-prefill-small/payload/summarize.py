#!/usr/bin/env python3
"""aiperf artifact dir -> the numbers these two measurements compare, and a JSON.

Same keys and JSON shape as the three-image benchmark's summarizer so the two
campaigns are read by the same code, plus three things this campaign needs:

  * the **per-request** TTFT list (one cold request of a first pass pays the
    code path, and that has to be visible, not averaged away);
  * `prompt_tokens / TTFT` for both p50 and avg (the prefill rate that matters
    is one long COLD prompt, not aiperf's run-amortised input throughput);
  * `wall_s`, the pass's own wall clock as aiperf measured it.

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

STATS = ("avg", "p50", "p99", "min", "max", "std")


def find(d: str, name: str) -> list[str]:
    return glob.glob(os.path.join(d, "**", name), recursive=True)


def stat_of(metric: dict | None, field: str) -> float | None:
    if not isinstance(metric, dict):
        return None
    v = metric.get(field)
    return float(v) if isinstance(v, (int, float)) else None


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
            out[key] = {k: v.get(k) for k in STATS}
            print(
                f"  {tag}: {label:>11} avg={v.get('avg')} p50={v.get('p50')} "
                f"p99={v.get('p99')}"
            )
        elif v is not None:
            out[key] = v
            print(f"  {tag}: {label:>11} {v}")

    # The prefill rate of ONE cold prompt. aiperf's own input throughput
    # amortises over the run; this does not.
    isl, ttft = out.get("input_sequence_length"), out.get("time_to_first_token")
    if isinstance(isl, dict) and isinstance(ttft, dict):
        tok = isl.get("avg") or isl.get("p50")
        for field in ("p50", "avg"):
            t = ttft.get(field)
            if tok and t:
                rate = float(tok) / (float(t) / 1000.0)
                out[f"prefill_tok_s_{field}"] = rate
                print(
                    f"  {tag}: prompt_tokens/TTFT({field}) = {rate:.0f} tok/s "
                    f"({tok} tok / {t} ms)"
                )

    # Per-request records: the cold-request detector, and the proof that every
    # request really decoded its forced length.
    rows: list[dict] = []
    for p in find(d, "profile_export.jsonl"):
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    if rows:
        phases = sorted({str(r.get("metadata", {}).get("benchmark_phase")) for r in rows})
        prof = [
            r
            for r in rows
            if str(r.get("metadata", {}).get("benchmark_phase")) == "profiling"
        ]
        ttfts = [
            round(float(r["metrics"]["time_to_first_token"]["value"]), 1)
            for r in prof
            if isinstance(r.get("metrics", {}).get("time_to_first_token"), dict)
        ]
        isls = sorted(
            {
                int(r["metrics"]["input_sequence_length"]["value"])
                for r in prof
                if isinstance(r.get("metrics", {}).get("input_sequence_length"), dict)
            }
        )
        osls = sorted(
            {
                int(r["metrics"]["output_sequence_length"]["value"])
                for r in prof
                if isinstance(r.get("metrics", {}).get("output_sequence_length"), dict)
            }
        )
        out["n_records"] = len(rows)
        out["phases"] = phases
        out["ttft_per_request_ms"] = ttfts
        out["isl_per_request"] = isls
        out["osl_per_request"] = osls
        out["record_keys"] = sorted(rows[0].keys())[:12]
        print(f"  {tag}: records={len(rows)} phases={phases}")
        print(f"  {tag}: TTFT per request (ms) = {ttfts}")
        print(f"  {tag}: ISL per request = {isls}  OSL per request = {osls}")
        units = sorted(
            {
                float(r["metrics"]["output_sequence_length"]["value"])
                for r in prof
                if isinstance(r.get("metrics", {}).get("output_sequence_length"), dict)
            }
        )
        if units:
            out["osl_forced"] = units[0] == units[-1]
    os.makedirs("/results", exist_ok=True)
    with open(f"/results/summary-{tag}.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
