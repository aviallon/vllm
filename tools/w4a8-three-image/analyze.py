#!/usr/bin/env python3
"""Fetched session dirs -> the arm x form table, and the three genealogy deltas.

Reads what each pod exported (never a logged string): the per-pass aiperf
summary JSONs, the per-request jsonl when present, and the session log for the
arm/form/flagset/coherence lines.

  analyze.py <evidence-root> [--json out.json]

The table's cells are the MEDIAN of the two passes plus their spread. A cell
whose two passes disagree by more than the run-to-run scatter is reported with
that spread, not smoothed away.
"""

from __future__ import annotations

import glob
import json
import os
import re
import statistics
import sys

ARMS = ["bf16-upstream", "first-prod", "latest"]
FORMS = ["c16", "c64", "prefill"]


def parse_log(path: str) -> dict:
    """The session's own claims: which arm/form it ran, and its coherence."""
    out: dict[str, object] = {}
    if not os.path.exists(path):
        return out
    txt = open(path, errors="replace").read()
    for key, pat in (
        ("arm", r"ARM=\"([^\"]+)\"; FORM=\"([^\"]+)\""),
        ("flagset", r"SERVE_FLAGSET=(\S+)"),
        ("health", r"SERVE_HEALTH_OK=(\d+)"),
        ("kv", r"(GPU KV cache size: [^\n]+)"),
        ("maxconc", r"(Maximum concurrency for [^\n]+)"),
    ):
        m = re.search(pat, txt)
        if m:
            out[key] = m.group(2) if key == "arm" else m.group(1)
    out["identity"] = sorted(set(re.findall(r"(?:sha256|absent) (?:[\w/]+\.py)", txt)))[:8]
    out["pkg"] = (re.search(r"pkg (\S+)", txt) or [None, None])[1] if "pkg " in txt else None
    out["pass_rc"] = dict(re.findall(r"PASS_(\d+)_RC=(\d+)", txt))
    out["degeneracy"] = [
        l.strip() for l in txt.splitlines() if re.search(r"(correct|/)(\d+)?\s*$", l) and "correct" in l
    ][:8]
    out["degen_rc"] = (re.search(r"DEGEN_RC=(\d+)", txt) or [None, None])[1]
    out["errors"] = [l.strip() for l in txt.splitlines() if re.search(r"FATAL|Error|error:|Traceback", l)][:6]
    return out


def records_ttft(d: str) -> dict:
    """Per-request TTFT from the pod's own records: the cache-hit detector.

    A prefix-cache hit collapses one request's TTFT by an order of magnitude, so
    the spread between the requests of a pass is a discriminator, not noise.
    """
    vals = []
    for p in glob.glob(os.path.join(d, "**", "profile_export.jsonl"), recursive=True):
        for line in open(p, errors="replace"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            metrics = r.get("metrics") or {}
            flat = {}
            if isinstance(metrics, dict):
                for k, v in metrics.items():
                    flat[k] = v.get("value") if isinstance(v, dict) else v
            else:
                for m in metrics:
                    if isinstance(m, dict) and "tag" in m:
                        flat[m["tag"]] = m.get("value")
            t = flat.get("time_to_first_token")
            isl = flat.get("input_sequence_length")
            if isinstance(t, (int, float)) and t > 0:
                vals.append((t, isl))
    if not vals:
        return {}
    ts = sorted(v[0] for v in vals)
    isls = [v[1] for v in vals if isinstance(v[1], (int, float))]
    out = {
        "n": len(ts),
        "ttft_min": ts[0],
        "ttft_med": statistics.median(ts),
        "ttft_max": ts[-1],
        "ratio_max_min": ts[-1] / ts[0] if ts[0] else None,
    }
    if isls:
        out["isl_med"] = statistics.median(isls)
        if statistics.median(ts):
            out["prefill_rate_med"] = statistics.median(isls) / (statistics.median(ts) / 1000.0)
    return out


def field(m: dict, key: str) -> dict:
    v = m.get(key)
    if isinstance(v, dict):
        return v
    if isinstance(v, (int, float)):
        return {"avg": float(v), "p50": float(v), "p99": float(v)}
    return {}


def analyse_session(d: str) -> dict:
    name = os.path.basename(d.rstrip("/"))
    arm, form = (name.split("-")[1:3] + [""])[:2] if name.startswith("tis-") else ("?", "?")
    arm_map = {"j127": "first-prod", "j149": "latest", "up": "bf16-upstream"}
    arm, form = arm_map.get(arm, arm), {"pf": "prefill", "c16": "c16", "c64": "c64"}.get(form, form)
    out: dict = {"session": name, "arm": arm, "form": form, "passes": []}
    out.update(parse_log(os.path.join(d, "session.log")))
    for p in sorted(glob.glob(os.path.join(d, "summary-*.json"))):
        m = json.load(open(p))
        rec = {
            "pass": os.path.basename(p),
            "user_tps": field(m, "output_token_throughput_per_user").get("avg"),
            "agg_tps": field(m, "output_token_throughput").get("avg"),
            "itl_avg": field(m, "inter_token_latency").get("avg"),
            "itl_p50": field(m, "inter_token_latency").get("p50"),
            "itl_p99": field(m, "inter_token_latency").get("p99"),
            "ttft_avg": field(m, "time_to_first_token").get("avg"),
            "ttft_p50": field(m, "time_to_first_token").get("p50"),
            "ttft_p99": field(m, "time_to_first_token").get("p99"),
            "isl": field(m, "input_sequence_length").get("avg"),
            "osl": field(m, "output_sequence_length").get("avg"),
            "err": field(m, "request_error_rate").get("avg"),
            "dur": field(m, "benchmark_duration").get("avg"),
            "prefill_rate": m.get("prefill_tok_s_p50"),
            "records": records_ttft(m.get("dir") or d),
            "raw": m,
        }
        out["passes"].append(rec)
    # Coherence: the lines the pod printed for the battery and longgen.
    log = os.path.join(d, "session.log")
    if os.path.exists(log):
        txt = open(log, errors="replace").read()
        out["degen_lines"] = [
            l.strip() for l in txt.splitlines() if re.search(r"correct|DEGEN|distinct|repeated|finish_reason", l)
        ][:14]
    return out


def med(vals: list[float | None]) -> tuple[float | None, float | None]:
    v = [x for x in vals if isinstance(x, (int, float))]
    if not v:
        return None, None
    return statistics.median(v), (max(v) - min(v) if len(v) > 1 else 0.0)


def main() -> int:
    root = sys.argv[1]
    sessions = [analyse_session(d) for d in sorted(glob.glob(os.path.join(root, "*"))) if os.path.isdir(d)]
    table: dict[str, dict] = {}
    for s in sessions:
        if s["arm"] not in ARMS:
            continue
        cell = table.setdefault((s["arm"], s["form"]), {})
        cell.setdefault("sessions", []).append(s["session"])
        picks = {
            "user_tps": "user_tps",
            "agg_tps": "agg_tps",
            "itl_p50": "itl_p50",
            "itl_p99": "itl_p99",
            "itl_avg": "itl_avg",
            "ttft_p50": "ttft_p50",
            "ttft_avg": "ttft_avg",
            "prefill_rate": "prefill_rate",
        }
        for key, field_name in picks.items():
            m, spread = med([p.get(field_name) for p in s["passes"]])
            cell[key] = m
            cell[key + "_spread"] = spread
        cell["passes"] = [p for p in s["passes"]]
        cell["flagset"] = s.get("flagset")
        cell["degen_lines"] = s.get("degen_lines")
        cell["errors"] = s.get("errors")

    rows = []
    for form in FORMS:
        for arm in ARMS:
            c = table.get((arm, form))
            if not c:
                continue
            rows.append(
                {
                    "arm": arm,
                    "form": form,
                    "user_tps": c["user_tps"],
                    "agg_tps": c["agg_tps"],
                    "itl_p50": c["itl_p50"],
                    "itl_p99": c["itl_p99"],
                    "ttft_p50": c["ttft_p50"],
                    "prefill_rate": c["prefill_rate"],
                    "spread_user": c["user_tps_spread"],
                    "spread_itl": c["itl_p50_spread"],
                    "flagset": c["flagset"],
                    "sessions": c["sessions"],
                }
            )
    print(f"{'form':8} {'arm':16} {'tok/s/user':>11} {'agg tok/s':>10} {'ITL p50':>9} "
          f"{'ITL p99':>9} {'TTFT p50':>9} {'prefill tok/s':>13} {'d(user)':>8}")
    for r in rows:
        f = lambda v, d=2: ("-" if v is None else f"{v:.{d}f}")
        print(f"{r['form']:8} {r['arm']:16} {f(r['user_tps']):>11} {f(r['agg_tps'],1):>10} "
              f"{f(r['itl_p50']):>9} {f(r['itl_p99']):>9} {f(r['ttft_p50'],1):>9} "
              f"{f(r['prefill_rate'],0):>13} {f(r['spread_user']):>8}")

    def delta(form: str, a: str, b: str, key: str) -> str:
        ca, cb = table.get((a, form)), table.get((b, form))
        if not ca or not cb or not ca.get(key) or not cb.get(key):
            return "n/a"
        va, vb = ca[key], cb[key]
        # b relative to a
        return f"{vb:.2f} vs {va:.2f}  ({(vb - va) / va * 100:+.1f} %)"

    print("\n=== genealogy ===")
    for form in FORMS:
        key = "prefill_rate" if form == "prefill" else "user_tps"
        label = "prompt_tokens/TTFT" if form == "prefill" else "tok/s/user"
        print(f"[{form}] {label}")
        print(f"  W4A8 cost, first-prod vs bf16-upstream : {delta(form, 'bf16-upstream', 'first-prod', key)}")
        print(f"  our work,   latest vs first-prod       : {delta(form, 'first-prod', 'latest', key)}")
        print(f"  net,        latest vs bf16-upstream    : {delta(form, 'bf16-upstream', 'latest', key)}")
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        with open(out, "w") as fh:
            json.dump({"rows": rows, "sessions": sessions},
                      fh, indent=1, default=str)
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
