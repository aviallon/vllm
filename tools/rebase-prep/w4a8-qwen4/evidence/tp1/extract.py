"""Extract the quoted metrics from each aiperf export, plus the reference set.

Every number in TP1-VS-TP2-REPORT.md comes from this script's output; it prints
the field it read so a figure can be traced to a linchpin value.
"""

from __future__ import annotations

import glob
import json
import os

FIELDS = [
    ("output_token_throughput", "out_tok/s"),
    ("output_token_throughput_per_user", "tok/s/user"),
    ("inter_token_latency", "ITL_ms"),
    ("time_to_first_token", "TTFT_ms"),
    ("request_latency", "req_ms"),
    ("input_sequence_length", "ISL"),
    ("output_sequence_length", "OSL"),
    ("request_error_rate", "err_%"),
    ("benchmark_duration", "dur_s"),
    ("prefill_throughput_per_user", "prefill_tok/s/user"),
]

HERE = os.path.dirname(os.path.abspath(__file__))


def dump(root: str) -> None:
    for d in sorted(glob.glob(os.path.join(root, "aiperf-*"))):
        if not os.path.isdir(d):
            continue
        js = os.path.join(d, "profile_export_aiperf.json")
        if not os.path.exists(js):
            print(f"{os.path.basename(d)}: NO JSON EXPORT")
            continue
        m = json.load(open(js))
        print(f"--- {root.rsplit('/', 1)[-1]}/{os.path.basename(d)}")
        for key, label in FIELDS:
            v = m.get(key)
            if not isinstance(v, dict):
                continue
            print(
                f"    {label:>22} avg={v.get('avg')} p50={v.get('p50')} "
                f"mean={v.get('mean')} p99={v.get('p99')}"
            )


if __name__ == "__main__":
    dump(HERE)
