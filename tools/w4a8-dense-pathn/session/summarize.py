"""Summarise the aiperf JSON exports of one serve session: form x arm x pass.

The directory names carry the arm, so the table is the A/B: same pod, same
clocks, same aiperf seed, one env var apart.
"""

import glob
import json
import os
import re
import sys

FIELDS = [
    ("output_token_throughput", "out_tok/s"),
    ("output_token_throughput_per_user", "tok/s/user"),
    ("inter_token_latency", "ITL_ms"),
    ("time_to_first_token", "TTFT_ms"),
    ("request_latency", "req_ms"),
    ("input_sequence_length", "ISL"),
    ("output_sequence_length", "OSL"),
    ("request_error_rate", "err_pct"),
    ("benchmark_duration", "dur_s"),
    ("prefill_throughput_per_user", "prefill_tok/s/user"),
]

NAME = re.compile(r"-flag(?P<flag>[01])-(?P<form>f\d+-[a-z0-9]+)-p(?P<pas>\d+)$")


ROOT = sys.argv[1] if len(sys.argv) > 1 else "/results"


def collect():
    runs = []
    for d in sorted(glob.glob(os.path.join(ROOT, "*-flag[01]-*"))):
        js = glob.glob(os.path.join(d, "profile_export_aiperf.json"))
        m = NAME.search(os.path.basename(d))
        if not js or not m:
            print("skipped (no export / unparsable name):", d)
            continue
        runs.append((m.group("form"), m.group("pas"), m.group("flag"), json.load(open(js[0]))))
    return runs


runs = collect()
print("=== per-run table ===")
for form, pas, flag, m in runs:
    print(f"--- {form}  arm=flag{flag}  pass={pas}")
    for key, label in FIELDS:
        v = m.get(key)
        if not isinstance(v, dict):
            continue
        print(
            "    %22s avg=%s p50=%s p99=%s"
            % (label, v.get("avg"), v.get("p50"), v.get("p99"))
        )

print()
print("=== A/B by form (ratio = anchor/pathN on the same metric, >1 = path N faster) ===")
forms = sorted({r[0] for r in runs})
for form in forms:
    print(f"--- {form}")
    for key, label in FIELDS:
        by_arm: dict[str, list[float]] = {}
        for f, _pas, flag, m in runs:
            if f != form:
                continue
            v = m.get(key)
            if isinstance(v, dict) and v.get("avg") is not None:
                by_arm.setdefault(flag, []).append(float(v["avg"]))
        if not by_arm:
            continue
        line = f"    {label:>22}"
        for flag in ("0", "1"):
            if flag in by_arm:
                line += "  flag%s=[%s]" % (
                    flag,
                    ", ".join("%.6g" % x for x in by_arm[flag]),
                )
        if by_arm.get("0") and by_arm.get("1"):
            a = sum(by_arm["0"]) / len(by_arm["0"])
            b = sum(by_arm["1"]) / len(by_arm["1"])
            if b:
                line += "  ratio=%.4f" % (a / b)
        print(line)
