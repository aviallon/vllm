#!/usr/bin/env python3
"""Build the gate table of the release image from the pod's own aiperf exports.

Reads every `summary-release-<form>-p<pass>.json` the sessions wrote
(`summarize.py`, straight off `profile_export_aiperf.json`) and prints, per form,
the two passes, their median and spread, and the production figure it must not
regress -- with the delta.

The production figures are the ones `justai150` reports (`BENCH-THREE-IMAGES.md`
§1 and the release brief); they are typed here as the reference, not measured in
this run, and the report says so.

Usage: compare_vs_justai150.py <evidence-dir>
"""

from __future__ import annotations

import json
import pathlib
import statistics
import sys

#: What justai150 reports, from BENCH-THREE-IMAGES.md §1: the c=1 decode rate of
#: the 16 K prefill form, the c=16/c=64 decode rates, and the prefill's own
#: prompt-token rate.
PROD_REF = {
    "c1": {"tok_s_user": 102.0},
    "c16": {"tok_s_user": 36.84},
    "c64": {"tok_s_user": 25.78},
    "prefill": {"prompt_tok_s": 9937.0, "ttft_p50_ms": 1651.0},
}
#: The forms whose number is a decode rate; the prefill form's is a prompt rate.
DECODE_FORMS = ("c1", "c8", "c16", "c64")
FORMS = (*DECODE_FORMS, "prefill")


def load(d: pathlib.Path, form: str) -> list[dict]:
    """Return the summaries of the passes that ran, in pass order."""
    passes = []
    for p in (1, 2):
        f = d / f"summary-release-{form}-p{p}.json"
        if not f.is_file():
            print(f"MISSING {f.name}")
            continue
        passes.append(json.loads(f.read_text()))
    return passes


def value(s: dict, key: str, field: str = "p50") -> float | None:
    """Read one metric out of a summary, whether it is a dict or a scalar."""
    v = s.get(key)
    if isinstance(v, dict):
        return v.get(field)
    return v if isinstance(v, float) else None


def delta(measured: float | None, ref: float | None) -> str:
    """Percentage change against the production figure, or a dash."""
    if not measured or not ref:
        return "—"
    return f"{(measured / ref - 1) * 100:+.1f} %"


def cells(values: list[float | None], digits: int) -> str:
    """Render one markdown row's pass columns, one column per pass."""
    width = 2
    return " | ".join(
        f"{v:.{digits}f}" if v is not None else "—"
        for v in (values + [None] * width)[:width]
    )


def main() -> int:
    """Entry point."""
    d = pathlib.Path(sys.argv[1])
    rows = {}
    for form in FORMS:
        passes = load(d, form)
        if not passes:
            continue
        decode = [value(s, "output_token_throughput_per_user") for s in passes]
        prompt = [s.get("prefill_tok_s_p50") for s in passes]
        ttft = [value(s, "time_to_first_token") for s in passes]
        rows[form] = {
            "passes": passes,
            "decode": decode,
            "prompt": prompt,
            "ttft": ttft,
            "agg": [value(s, "output_token_throughput", "avg") for s in passes],
        }

    print("Decode forms -- `tok/s/user`, one column per pass.\n")
    print("| form | pass 1 | pass 2 | median | spread | prod (justai150) | delta |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for form in DECODE_FORMS:
        r = rows.get(form)
        if not r:
            continue
        rate = [v for v in r["decode"] if v]
        median = statistics.median(rate) if rate else None
        ref = PROD_REF.get(form, {}).get("tok_s_user")
        print(
            f"| {form} | {cells(r['decode'], 2)} | "
            f"{median:.2f} | {max(rate) - min(rate):.2f} | "
            f"{ref if ref else '—'} | {delta(median, ref)} |"
        )

    print("\nPrefill form -- the 16 384-token cold prompt, two passes, distinct seeds.\n")
    print("| | pass 1 | pass 2 | median | prod (justai150) | delta |")
    print("|---|---:|---:|---:|---:|---:|")
    r = rows.get("prefill")
    if r:
        prompt = [v for v in r["prompt"] if v]
        ttft = [v for v in r["ttft"] if v]
        median = statistics.median(prompt) if prompt else None
        ref = PROD_REF["prefill"]["prompt_tok_s"]
        print(
            f"| prompt tok/s | {cells(r['prompt'], 0)} | "
            f"{median:.0f} | {ref:.0f} | {delta(median, ref)} |"
        )
        print(
            f"| TTFT p50 (ms) | {cells(r['ttft'], 0)} | "
            f"{statistics.median(ttft):.0f} | {PROD_REF['prefill']['ttft_p50_ms']:.0f} | "
            f"{delta(statistics.median(ttft), PROD_REF['prefill']['ttft_p50_ms'])} |"
        )
        print(
            f"| decode after it (tok/s/user) | {cells(r['decode'], 2)} | "
            f"{statistics.median([v for v in r['decode'] if v]):.2f} | — | — |"
        )

    print("\nLatency and volume, pass 1 (the other pass is in the summaries).\n")
    print("| form | ITL p50 / p99 (ms) | TTFT p50 (ms) | out tok/s | prompt tok/s |")
    print("|---|---|---:|---:|---:|")
    for form in FORMS:
        r = rows.get(form)
        if not r:
            continue
        s = r["passes"][0]
        i50, i99 = value(s, "inter_token_latency"), value(s, "inter_token_latency", "p99")
        t50 = r["ttft"][0]
        agg = r["agg"][0]
        pre = r["prompt"][0]
        fmt = lambda v, digits: f"{v:.{digits}f}" if isinstance(v, float) else "—"  # noqa: E731
        print(
            f"| {form} | {fmt(i50, 2)} / {fmt(i99, 2)} | {fmt(t50, 0)} | "
            f"{fmt(agg, 0)} | {fmt(pre, 0)} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
