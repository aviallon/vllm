#!/usr/bin/env python3
"""Scrape the offload gauges the engine publishes, plus the KV pool gauges.

The engine's own arithmetic is the primary evidence for the cap: it reports
`cpu_num_chunks` and `cpu_kv_cache_size_bytes` on `vllm:kv_offload_config_info`,
and the resident/usage gauges say whether the tier actually filled under load.
Measured RSS is the second, independent evidence.

Usage: kvmetrics.py <tag> [<port>]
Prints one `key=value` line per series and appends to /results/kvmetrics.tsv.
"""

from __future__ import annotations

import re
import sys
import time
import urllib.request

WANT = (
    "kv_offload",
    "kv_cache_usage",
    "prefix_cache",
    "gpu_cache_usage",
    "num_requests_running",
    "num_requests_waiting",
    "kv_transfer",
)


def main() -> int:
    tag = sys.argv[1]
    port = sys.argv[2] if len(sys.argv) > 2 else "8123"
    txt = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=60).read().decode()
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    lines = []
    for line in txt.splitlines():
        if line.startswith("#"):
            continue
        if not any(w in line for w in WANT):
            continue
        print(f"  {tag}: {line}")
        lines.append(line)
    with open("/results/kvmetrics.tsv", "a") as fh:
        for line in lines:
            fh.write(f"{tag}\t{ts}\t{line}\n")
    if not any("kv_offload" in line for line in lines):
        print(f"  {tag}: NO kv_offload SERIES (offloading not configured)")
        return 1
    # The cap, in bytes, from the engine. Compare against 8 << 30.
    for line in lines:
        m = re.search(r'cpu_kv_cache_size_bytes="?(\d+)"?', line)
        if m:
            n = int(m.group(1))
            print(
                f"  {tag}: CAP cpu_kv_cache_size_bytes={n} " f"({n / 2**30:.3f} GiB of 8 GiB)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
