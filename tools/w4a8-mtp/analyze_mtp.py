#!/usr/bin/env python3
"""Turn one fetched gpu-test session directory into the MTP tables.

Everything here is read from the pod's own artifacts: the aiperf summary export
of each form, and the two Prometheus snapshots taken around that form (the
counters are cumulative, so a delta attributes acceptance to ONE form).

Usage: analyze_mtp.py <session-dir> [--json out.json]
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys

FIELDS = {
    "output_token_throughput_per_user": "tok/s/user",
    "output_token_throughput": "agg tok/s",
    "inter_token_latency": "ITL ms",
    "time_to_first_token": "TTFT ms",
}


def load_summary(d: str) -> dict | None:
    js = glob.glob(os.path.join(d, "**", "profile_export_aiperf.json"), recursive=True)
    if not js:
        return None
    return json.load(open(js[0]))


def stat(m: dict | None, key: str) -> float | None:
    if not m:
        return None
    v = m.get(key)
    if isinstance(v, dict):
        return v.get("p50") if v.get("p50") is not None else v.get("avg")
    return v


def counters(p: str) -> dict[str, float]:
    if not os.path.exists(p):
        return {}
    return json.load(open(p)).get("counters", {})


def sum_of(c: dict[str, float], names: tuple[str, ...]) -> float:
    """Counters are keyed by name-without-the-`vllm:`-prefix plus their labels."""
    return sum(v for k, v in c.items() if any(k.startswith(n) for n in names))


def acceptance(before: dict[str, float], after: dict[str, float]) -> dict:
    d_drafts = sum_of(after, ("spec_decode_num_drafts_total",)) - sum_of(
        before, ("spec_decode_num_drafts_total",)
    )
    d_draft_tok = sum_of(after, ("spec_decode_num_draft_tokens_total",)) - sum_of(
        before, ("spec_decode_num_draft_tokens_total",)
    )
    d_acc = sum_of(after, ("spec_decode_num_accepted_tokens_total",)) - sum_of(
        before, ("spec_decode_num_accepted_tokens_total",)
    )
    out = {
        "drafts": d_drafts,
        "draft_tokens": d_draft_tok,
        "accepted_tokens": d_acc,
        "acceptance_rate": (d_acc / d_draft_tok) if d_draft_tok > 0 else None,
        "mean_acceptance_length": (1 + d_acc / d_drafts) if d_drafts > 0 else None,
    }
    # per-position: the metric carries a `position` label
    pos = {}
    for k, v in after.items():
        m = re.search(r"accepted_tokens_per_pos_total\{[^}]*position=\"(\d+)\"", k)
        if m:
            pos[int(m.group(1))] = v - before.get(k, 0.0)
    out["accepted_per_pos"] = pos
    return out


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    root = sys.argv[1]
    out_json = None
    if "--json" in sys.argv:
        out_json = sys.argv[sys.argv.index("--json") + 1]

    arms = sorted(
        {
            os.path.basename(p).split("-c")[0]
            for p in glob.glob(os.path.join(root, "*-c*-p*"))
            if not os.path.basename(p).startswith(("m-", "m_"))
        }
    )
    rows = []
    for arm in arms:
        for d in sorted(glob.glob(os.path.join(root, f"{arm}-c*-p*"))):
            m = re.match(
                rf"{re.escape(arm)}-c(\d+)-p(\d+)(?:-t(default|0))?$",
                os.path.basename(d),
            )
            if not m:
                continue
            c, pass_ = int(m.group(1)), int(m.group(2))
            temp = m.group(3) or "t0"  # sessions that pin temperature 0 to the CLI
            summ = load_summary(d)
            acc = acceptance(
                counters(
                    os.path.join(root, f"m-before-{arm}-c{c}-p{pass_}-t{temp}.json")
                )
                or counters(os.path.join(root, f"m-before-{arm}-c{c}-p{pass_}.json")),
                counters(
                    os.path.join(root, f"m-after-{arm}-c{c}-p{pass_}-t{temp}.json")
                )
                or counters(os.path.join(root, f"m-after-{arm}-c{c}-p{pass_}.json")),
            )
            rows.append(
                {
                    "arm": arm,
                    "c": c,
                    "pass": pass_,
                    "temp": temp,
                    "itl_p50": stat(summ, "inter_token_latency"),
                    "itl_p99": (summ or {}).get("inter_token_latency", {}).get("p99")
                    if isinstance((summ or {}).get("inter_token_latency"), dict)
                    else None,
                    "ttft_p50": stat(summ, "time_to_first_token"),
                    "tps_user": stat(summ, "output_token_throughput_per_user"),
                    "agg_tps": stat(summ, "output_token_throughput"),
                    "has_summary": summ is not None,
                    **acc,
                }
            )

    hdr = (
        f"{'arm':>4} {'c':>3} {'t':>7} {'p':>1} {'ITL p50':>8} {'tok/s/u':>8} "
        f"{'agg':>7} {'TTFT':>7} {'acc%':>6} {'len':>5} {'draft':>6} {'accept':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(rows, key=lambda r: (r["arm"], r["c"], r["temp"], r["pass"])):
        f = lambda v, n=2: f"{v:.{n}f}" if isinstance(v, (int, float)) else "—"
        rate = (
            f(r["acceptance_rate"] * 100, 1)
            if r["acceptance_rate"] is not None
            else "—"
        )
        print(
            f"{r['arm']:>4} {r['c']:>3} {r['temp']:>7} {r['pass']:>1} "
            f"{f(r['itl_p50']):>8} {f(r['tps_user'], 2):>8} {f(r['agg_tps'], 0):>7} "
            f"{f(r['ttft_p50'], 0):>7} {rate:>6} "
            f"{f(r['mean_acceptance_length'], 2):>5} "
            f"{r['draft_tokens']:>6.0f} {r['accepted_tokens']:>6.0f}"
        )
    if out_json:
        with open(out_json, "w") as fh:
            json.dump(rows, fh, indent=1)
        print(f"\nwrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
