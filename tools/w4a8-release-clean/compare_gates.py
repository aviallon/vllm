#!/usr/bin/env python3
"""Gate table for an image measured against the two references it must not regress.

Reads the `summary-<tag>-p<pass>.json` files the sessions wrote (`summarize.py`,
straight off aiperf's `profile_export_aiperf.json`) and prints, per form, each
arm's two passes, its median and spread, and the deltas: the paired one against
the release image built from the same tree without the plugin (`justai3`) and the
one against the production image (`justai150`).

`justai3` is the reference that matters for this pair: it is the SAME release
tree, built without `vllm-gfx90a-plugin`, so `justai4 - justai3` is the plugin and
nothing else. `justai150` is the production image (v0.31.1rc0, torch 2.12, ROCm
10.0, Python 3.12) and its figures are typed in below as the reference the
release brief quotes, not re-measured here -- the release report already records
that this comparison mixes the base change with the thirteen features.

Usage: compare_gates.py NEW_DIR REF_LABEL=REF_DIR [REF_LABEL=REF_DIR ...]
       compare_gates.py <new-dir> justai3=<evidence/bench3>
"""

from __future__ import annotations

import json
import pathlib
import statistics
import sys

#: What `justai150` reports (BENCH-THREE-IMAGES.md §1 and the release brief):
#: the c=1/c=16/c=64 decode rates and the 16 K prefill's own prompt rate.
PROD_REF = {
    "c1": {"tok_s_user": 102.0},
    "c16": {"tok_s_user": 36.84},
    "c64": {"tok_s_user": 25.78},
    "prefill": {"prompt_tok_s": 9937.0, "ttft_p50_ms": 1651.0},
}
DECODE_FORMS = ("c1", "c8", "c16", "c64")
FORMS = (*DECODE_FORMS, "prefill")


def load(d: pathlib.Path, form: str) -> list[dict]:
    """Return the summaries of the passes that ran, in pass order."""
    out = []
    for p in (1, 2):
        f = d / f"summary-release-{form}-p{p}.json"
        if f.is_file():
            out.append(json.loads(f.read_text()))
        else:
            print(f"MISSING {f}")
    return out


def pick(s: dict, key: str, field: str = "p50") -> float | None:
    """Read one metric out of a summary, whether it is a dict or a scalar."""
    v = s.get(key)
    if isinstance(v, dict):
        return v.get(field)
    return v if isinstance(v, float) else None


def pct(measured: float | None, ref: float | None) -> str:
    """Percentage change against a reference, or a dash."""
    if not measured or not ref:
        return "—"
    return f"{(measured / ref - 1) * 100:+.1f} %"


def arm(d: pathlib.Path) -> dict[str, dict]:
    """Median, passes and spread per form for one evidence directory."""
    out: dict[str, dict] = {}
    for form in FORMS:
        passes = load(d, form)
        if not passes:
            continue
        decode = [pick(s, "output_token_throughput_per_user") for s in passes]
        rate = [v for v in decode if v]
        out[form] = {
            "passes": passes,
            "decode": decode,
            "median": statistics.median(rate) if rate else None,
            "spread": (max(rate) - min(rate)) if rate else None,
            "prompt": [pick(s, "prefill_tok_s_p50") for s in passes],
            "ttft": [pick(s, "time_to_first_token") for s in passes],
            "itl": [pick(s, "inter_token_latency") for s in passes],
            "itl99": [pick(s, "inter_token_latency", "p99") for s in passes],
        }
    return out


def cols(vals: list[float | None], digits: int) -> str:
    """One markdown column per pass, padded to two passes."""
    return " | ".join(
        f"{v:.{digits}f}" if v is not None else "—" for v in (vals + [None, None])[:2]
    )


def main() -> int:
    """Print the three gate tables."""
    new = pathlib.Path(sys.argv[1])
    refs = {}
    for arg in sys.argv[2:]:
        label, _, path = arg.partition("=")
        refs[label] = pathlib.Path(path)
    arms = {label: arm(d) for label, d in refs.items()}
    mine = arm(new)
    ref_label = next(iter(refs), None)
    ref = arms.get(ref_label, {})

    print("Decode forms -- `tok/s/user` (p50), one column per pass.\n")
    head = ["form", "pass 1", "pass 2"]
    sep = ["---", "---:", "---:"]
    if ref_label:
        head += [f"{ref_label} median", "delta vs " + ref_label]
        sep += ["---:", "---:"]
    head += ["median", "spread", "prod (justai150)", "delta vs prod"]
    sep += ["---:", "---:", "---:", "---:"]
    print("| " + " | ".join(head) + " |")
    print("|" + "|".join(sep) + "|")
    for form in DECODE_FORMS:
        r = mine.get(form)
        if not r:
            continue
        row = [form, cols(r["decode"], 2)]
        if ref_label:
            rr = ref.get(form, {})
            row += [f"{rr.get('median'):.2f}" if rr.get("median") else "—",
                    pct(r["median"], rr.get("median"))]
        prod = PROD_REF.get(form, {}).get("tok_s_user")
        row += [
            f"{r['median']:.2f}" if r["median"] else "—",
            f"{r['spread']:.2f}" if r["spread"] is not None else "—",
            f"{prod}" if prod else "—",
            pct(r["median"], prod),
        ]
        print("| " + " | ".join(row) + " |")

    print("\nPrefill form -- the 16 384-token cold prompt, two passes, distinct seeds.\n")
    print("| | pass 1 | pass 2 | median | prod (justai150) | delta vs prod |")
    print("|---|---:|---:|---:|---:|---:|")
    r = mine.get("prefill")
    if r:
        prompt = [v for v in r["prompt"] if v]
        ttft = [v for v in r["ttft"] if v]
        pm = statistics.median(prompt) if prompt else None
        tm = statistics.median(ttft) if ttft else None
        print(f"| prompt tok/s | {cols(r['prompt'], 0)} | {pm:.0f} | "
              f"{PROD_REF['prefill']['prompt_tok_s']:.0f} | "
              f"{pct(pm, PROD_REF['prefill']['prompt_tok_s'])} |")
        print(f"| TTFT p50 (ms) | {cols(r['ttft'], 0)} | {tm:.0f} | "
              f"{PROD_REF['prefill']['ttft_p50_ms']:.0f} | "
              f"{pct(tm, PROD_REF['prefill']['ttft_p50_ms'])} |")
        dec = [v for v in r["decode"] if v]
        print(f"| decode after it (tok/s/user) | {cols(r['decode'], 2)} | "
              f"{statistics.median(dec):.2f} | — | — |")

    print("\nLatency and volume, pass 1 (the other pass is in the summaries).\n")
    print("| form | ITL p50 / p99 (ms) | TTFT p50 (ms) | out tok/s | prompt tok/s |")
    print("|---|---|---:|---:|---:|")
    for form in FORMS:
        r = mine.get(form)
        if not r:
            continue
        s = r["passes"][0]
        agg = pick(s, "output_token_throughput", "avg")
        pre = pick(s, "prefill_tok_s_p50")
        fmt = lambda v, d: f"{v:.{d}f}" if isinstance(v, float) else "—"  # noqa: E731
        print(f"| {form} | {fmt(r['itl'][0], 2)} / {fmt(r['itl99'][0], 2)} | "
              f"{fmt(r['ttft'][0], 0)} | {fmt(agg, 0)} | {fmt(pre, 0)} |")

    # The paired arm is the claim; say what it rests on.
    print()
    for label in refs:
        if label in arms and arms[label]:
            forms = [f for f in FORMS if f in arms[label]]
            print(f"{label}: {len(forms)} forms read from {refs[label]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
