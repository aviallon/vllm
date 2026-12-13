#!/usr/bin/env python3
"""Session evidence -> the tables of PREFILL-TP1-AND-SMALL-REQ.md.

Reads what each pod exported, never a logged string: every pass's
`profile_export_aiperf.json`, plus the session log for the serve flag set, the
KV numbers, the frontend proof and the UTF-8/coherence verdicts.

  analyze.py <evidence-root> [--json out.json]

A cell is one (session, aiperf cell) pair: the MEDIAN of its two passes and the
spread between them. A pass directory whose two passes disagree is printed with
that spread rather than smoothed away.
"""

from __future__ import annotations

import glob
import json
import os
import re
import statistics
import sys

# (label, metric key, stat)
STATS = (
    ("user_tps", "output_token_throughput_per_user", "avg"),
    ("user_tps_p50", "output_token_throughput_per_user", "p50"),
    ("agg_tps", "output_token_throughput", "avg"),
    ("itl_p50", "inter_token_latency", "p50"),
    ("itl_p99", "inter_token_latency", "p99"),
    ("ttft_p50", "time_to_first_token", "p50"),
    ("ttft_p99", "time_to_first_token", "p99"),
    ("icl_p50", "inter_chunk_latency", "p50"),
    ("icl_p99", "inter_chunk_latency", "p99"),
    ("icl_avg", "inter_chunk_latency", "avg"),
    ("chunks", "http_req_chunks_received", "avg"),
    ("kbytes", "http_req_data_received", "avg"),
    ("e2e_tps", "e2e_output_token_throughput", "avg"),
    ("isl", "input_sequence_length", "avg"),
    ("osl", "output_sequence_length", "avg"),
    ("err", "request_error_rate", "avg"),
    ("dur_s", "benchmark_duration", "avg"),
    ("req_ms", "request_latency", "avg"),
)


def val(m: dict, key: str, stat: str) -> float | None:
    v = m.get(key)
    if isinstance(v, dict):
        x = v.get(stat)
        return float(x) if isinstance(x, (int, float)) else None
    if isinstance(v, (int, float)) and stat == "avg":
        return float(v)
    return None


def parse_tag(tag: str) -> tuple[str, str, str, str, int]:
    """<arm>-<kind>-<frontend>-<cell>-p<pass>"""
    m = re.match(
        r"^(?P<arm>[a-z0-9-]+?)-(?P<kind>prefill|small)-(?P<fe>python|rust)"
        r"-(?P<cell>pf|c\d+i\d)-p(?P<pass>\d+)$",
        tag,
    )
    if not m:
        raise SystemExit(f"unparsable pass directory: {tag}")
    return m["arm"], m["kind"], m["fe"], m["cell"], int(m["pass"])


def parse_log(path: str) -> dict:
    out: dict = {}
    if not os.path.exists(path):
        return out
    txt = open(path, errors="replace").read()
    for key, pat in (
        ("flagset", r"SERVE_FLAGSET=(\S+)"),
        ("health", r"SERVE_HEALTH_OK=(\d+)"),
        ("tp", r"--tensor-parallel-size (\d+)"),
        ("bnb", r"--max-num-batched-tokens (\d+)"),
        ("maxlen", r"--max-model-len (\d+)"),
        ("load_gib", r"Model loading took ([\d.]+) GiB"),
        ("kv_avail", r"Available KV cache memory: ([\d.]+) GiB"),
        ("kv_size", r"GPU KV cache size: ([\d,]+) tokens"),
        ("rust_binary", r"rust_binary (\S+) "),
        ("dryrun", r"RUST_DRYRUN_RC=(\d+)"),
        ("dryrun_reject", r"PROD_FLAGSET_REJECTED_BY_RUST_FRONTEND"),
        ("co_tenant_note", r"(vllm-rs frontend[^\n]*)"),
        ("degen", r"DEGEN_RC=(\d+)"),
        ("kv_failure", r"(KV cache is needed[^\n]*)"),
    ):
        m = re.search(pat, txt)
        if m:
            out[key] = m.groups() if len(m.groups()) > 1 else m.group(1)
    out["utf8"] = re.findall(r"UTF8_VERDICT\[(\w+)\]=(\w+)", txt)
    out["utf8_lines"] = [
        l.strip() for l in txt.splitlines() if "utf8 prompt=" in l and "frames=" in l
    ]
    out["passes"] = re.findall(r"PASS_(\S+?)_(\d+)_RC=(\d+) WALL_S=(\d+)", txt)
    out["rust_frontend_processes"] = len(re.findall(r"vllm-rs frontend", txt))
    out["coherence"] = re.findall(r"STATS (n=\d+): (\d+/\d+)", txt)
    out["errors"] = [
        l.strip() for l in txt.splitlines() if re.search(r"FATAL|ValueError|Traceback", l)
    ][:4]
    return out


def load_session(d: str) -> dict:
    name = os.path.basename(d.rstrip("/"))
    session = {"session": name, **parse_log(os.path.join(d, "session.log")), "cells": {}}
    for pass_dir in sorted(glob.glob(os.path.join(d, "*", "profile_export_aiperf.json"))):
        tag = os.path.basename(os.path.dirname(pass_dir))
        arm, kind, fe, cell, pas = parse_tag(tag)
        m = json.load(open(pass_dir))
        rec = {"pass": pas, "tag": tag}
        for label, key, stat in STATS:
            rec[label] = val(m, key, stat)
        rec["ttft_per_request_ms"] = None
        rec["phases"] = None
        jl = os.path.join(os.path.dirname(pass_dir), "profile_export.jsonl")
        if os.path.exists(jl):
            ttfts, phases = [], set()
            for line in open(jl, errors="replace"):
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                md = r.get("metadata") or {}
                phases.add(str(md.get("benchmark_phase")))
                met = r.get("metrics") or {}
                t = met.get("time_to_first_token")
                if str(md.get("benchmark_phase")) == "profiling" and isinstance(t, dict):
                    ttfts.append(round(float(t["value"]), 1))
            rec["ttft_per_request_ms"] = ttfts
            rec["phases"] = sorted(phases)
        c = session["cells"].setdefault(tag.rsplit("-p", 1)[0], {"passes": []})
        c["passes"].append(rec)
    for cell, c in session["cells"].items():
        c["passes"].sort(key=lambda r: r["pass"])
        for label, _, _ in STATS:
            vals = [p[label] for p in c["passes"] if p[label] is not None]
            c[label] = statistics.median(vals) if vals else None
            c[label + "_spread"] = (max(vals) - min(vals)) if len(vals) > 1 else 0.0
        # prefill rate of one cold prompt
        per_pass = [
            p["isl"] / (p["ttft_p50"] / 1000.0)
            for p in c["passes"]
            if p["isl"] and p["ttft_p50"]
        ]
        c["prefill_rate"] = statistics.median(per_pass) if per_pass else None
        c["prefill_rate_spread"] = (
            (max(per_pass) - min(per_pass)) if len(per_pass) > 1 else 0.0
        )
    return session


def f(v, d=2, scale=1.0) -> str:
    return "-" if v is None else f"{v * scale:.{d}f}"


def pct(a, b) -> str:
    if not a or not b:
        return "n/a"
    return f"{(a - b) / b * 100:+.1f} %"


def main() -> int:
    root = sys.argv[1]
    sessions = [
        load_session(d)
        for d in sorted(glob.glob(os.path.join(root, "*")))
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "session.log"))
    ]

    print("== 1. PREFILL: one cold 16 384-token prompt, <=64 out, prod flags ==")
    print(f"{'session':16} {'tp':>2} {'maxlen':>7} {'prompt tok/s':>12} {'spread':>6} "
          f"{'TTFT p50':>9} {'ITL p50':>8} {'ITL p99':>8} {'wall s':>7} {'coher':>6}")
    prefill = {}
    for s in sessions:
        if "prefill" not in s["session"] and not any(k.endswith("-pf") for k in s["cells"]):
            continue
        c = s["cells"].get([k for k in s["cells"] if k.endswith("-pf")][0]) if s["cells"] else None
        if not c:
            print(f"{s['session']:16} {s.get('tp', '?'):>2} {s.get('maxlen', 'n/a'):>7} "
                  f"{'DID NOT SERVE':>12}")
            continue
        print(f"{s['session']:16} {s.get('tp', '?'):>2} {s.get('maxlen', 'n/a'):>7} "
              f"{f(c['prefill_rate'], 0):>12} {f(c['prefill_rate_spread'], 0):>6} "
              f"{f(c['ttft_p50'], 1):>9} {f(c['itl_p50'], 2):>8} {f(c['itl_p99'], 2):>8} "
              f"{f(c['dur_s'], 1):>7} {f(c['req_ms'], 0):>6}")
        prefill[s["session"]] = (s, c)
        for p in c["passes"]:
            print(f"    pass {p['pass']}: prefill {f(p['isl'] / (p['ttft_p50'] / 1000.0), 0)} tok/s, "
                  f"TTFT per request {p['ttft_per_request_ms']}")
    if "ps-pf-tp1b" in prefill and "ps-pf-tp2" in prefill:
        t1, t2 = prefill["ps-pf-tp1b"][1], prefill["ps-pf-tp2"][1]
        print(f"  TP=1 is {t1['prefill_rate'] / t2['prefill_rate'] * 100:.1f} % of TP=2 "
              f"({pct(t1['prefill_rate'], t2['prefill_rate'])}); TP=2 buys "
              f"{t2['prefill_rate'] / t1['prefill_rate']:.2f}x on two cards")
        print(f"  decode after a 16 K prompt: TP=1 ITL {f(t1['itl_p50'])} ms vs TP=2 "
              f"{f(t2['itl_p50'])} ms ({pct(t1['itl_p50'], t2['itl_p50'])})")

    print("\n== 2. SMALL REQUESTS: 2 048 in, 256 forced out, interval 1 ==")
    print(f"{'session':16} {'fe':8} {'conc':>4} {'tok/s/user':>11} {'agg tok/s':>10} "
          f"{'ITLp50':>8} {'ITLp99':>8} {'TTFTp50':>9} {'chunks':>7} {'KB/req':>7}")
    small = {}
    for s in sessions:
        for cell, c in sorted(s["cells"].items()):
            m = re.search(r"-(c\d+i\d)$", cell)
            if not m or not m.group(1).endswith("i1"):
                continue
            fe = "rust" if "rust" in s["session"] else "python"
            conc = m.group(1)[1 : m.group(1).index("i")]
            print(f"{s['session']:16} {fe:8} {conc:>4} {f(c['user_tps'], 2):>11} "
                  f"{f(c['agg_tps'], 1):>10} {f(c['itl_p50'], 2):>8} {f(c['itl_p99'], 2):>8} "
                  f"{f(c['ttft_p50'], 1):>9} {f(c['chunks'], 1):>7} {f(c['kbytes'], 2):>7}")
            small[(fe, conc)] = (s, c)
    for conc in ("1", "8", "16"):
        a, b = small.get(("python", conc)), small.get(("rust", conc))
        if a and b:
            print(f"  c={conc}: rust vs python  tok/s/user {pct(b[1]['user_tps'], a[1]['user_tps'])}"
                  f"  agg {pct(b[1]['agg_tps'], a[1]['agg_tps'])}"
                  f"  TTFT p50 {pct(b[1]['ttft_p50'], a[1]['ttft_p50'])}"
                  f"  ITL p50 {pct(b[1]['itl_p50'], a[1]['itl_p50'])}")

    print("\n== 3. STREAMING INTERVAL: tokens per SSE chunk ==")
    print(f"{'session':16} {'fe':8} {'conc':>4} {'t/chunk':>7} {'chunks/req':>10} "
          f"{'KB/req':>7} {'tok/s/user':>11} {'ICLp50':>8} {'ICLp99':>8} "
          f"{'agg tok/s':>9} {'e2e u/s':>8}")
    chunk = {}
    for s in sessions:
        for cell, c in sorted(s["cells"].items()):
            m = re.search(r"-(c\d+i\d)$", cell)
            if not m:
                continue
            fe = "rust" if "rust" in s["session"] else "python"
            conc = m.group(1)[1 : m.group(1).index("i")]
            interval = m.group(1)[m.group(1).index("i") + 1 :]
            print(f"{s['session']:16} {fe:8} {conc:>4} {interval:>7} {f(c['chunks'], 1):>10} "
                  f"{f(c['kbytes'], 2):>7} {f(c['user_tps'], 2):>11} {f(c['icl_p50'], 2):>8} "
                  f"{f(c['icl_p99'], 2):>8} {f(c['agg_tps'], 1):>9} {f(c['e2e_tps'], 2):>8}")
            chunk[(fe, conc, interval)] = (s, c)
    for conc in ("1", "8", "16"):
        for fe in ("python", "rust"):
            base = chunk.get((fe, conc, "1"))
            for i in ("2", "3"):
                cur = chunk.get((fe, conc, i))
                if not (base and cur):
                    continue
                b, c = base[1], cur[1]
                print(f"  {fe} c={conc} interval {i}: chunks {f(c['chunks'], 1)} vs "
                      f"{f(b['chunks'], 1)} ({pct(c['chunks'], b['chunks'])}), "
                      f"ICL p50 {pct(c['icl_p50'], b['icl_p50'])}, "
                      f"ICL p99 {pct(c['icl_p99'], b['icl_p99'])}, "
                      f"tok/s/user {pct(c['user_tps'], b['user_tps'])}, "
                      f"agg {pct(c['agg_tps'], b['agg_tps'])}, "
                      f"KB/req {pct(c['kbytes'], b['kbytes'])}, "
                      f"TTFT p50 {pct(c['ttft_p50'], b['ttft_p50'])}")

    print("\n== sessions ==")
    for s in sessions:
        print(f"  {s['session']}: flagset={s.get('flagset')} tp={s.get('tp')} "
              f"bnb={s.get('bnb')} maxlen={s.get('maxlen')} load={s.get('load_gib')}GiB "
              f"kv_avail={s.get('kv_avail')} rust={s.get('rust_binary')} "
              f"dryrun_rc={s.get('dryrun')} rejected={bool(s.get('dryrun_reject'))} "
              f"utf8={s.get('utf8')} coh={s.get('coherence')} degen_rc={s.get('degen')}")
        for line in s.get("utf8_lines", []):
            print(f"    {line[:160]}")
        if s.get("kv_failure"):
            print(f"    KV failure: {s['kv_failure'][0][:180]}")
        bad = [x for x in s.get("passes", []) if x[2] != "0"]
        if bad:
            print(f"    FAILED PASSES: {bad}")

    if "--json" in sys.argv:
        out_path = sys.argv[sys.argv.index("--json") + 1]
        with open(out_path, "w") as fh:
            json.dump(sessions, fh, indent=1, default=str)
        print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
