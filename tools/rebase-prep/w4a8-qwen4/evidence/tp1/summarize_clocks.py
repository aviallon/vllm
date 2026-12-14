"""Summarize a rocm-smi 5 s sampler run (conditions section of the report).

lock_clocks=false, so the clocks were observed, not pinned; this prints the
distribution that shows whether any busy sample was throttled.

Parsing is line-oriented on purpose: `GPU[N]: sclk clock level: ...` is one
field per line, and a regex spanning lines silently attributes GPU1's clock to
GPU0 (measured: 1136 samples for a 568-field run).

Usage: summarize_clocks.py gpu-sample.txt > gpu-sample-summary.txt
"""

from __future__ import annotations

import collections
import re
import sys

LINE = re.compile(r"^GPU\[(\d)\]\s*:\s*(.+?)\s*$")

blocks = open(sys.argv[1], encoding="utf-8", errors="replace").read().split("--- ")[1:]
sclk = collections.Counter()
vram_max = {0: 0, 1: 0}
use = {0: [], 1: []}
temp = {0: [], 1: []}

for b in blocks:
    for line in b.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        g, field = int(m.group(1)), m.group(2)
        if field.startswith("sclk clock level"):
            sclk[int(re.search(r"\((\d+)Mhz\)", field).group(1))] += 1
        elif field.startswith("GPU use (%):") and len(use[g]) < len(blocks):
            use[g].append(int(re.search(r": (\d+)", field).group(1)))
        elif field.startswith("VRAM Total Used Memory (B):"):
            vram_max[g] = max(vram_max[g], int(re.search(r": (\d+)", field).group(1)))
        elif field.startswith("Temperature (Sensor HBM 3) (C):"):
            temp[g].append(float(re.search(r": ([\d.]+)", field).group(1)))

n = len(blocks)
print(f"derived from {sys.argv[1]} ({n} samples at 5 s, whole session, both arms)")
print("sclk (MHz) -> sample count per GPU: " + ", ".join(f"{k}:{v}" for k, v in sorted(sclk.items())))
print(f"idle samples (800 MHz): {sclk[800]}/{sum(sclk.values())}, per GPU")
for g in (0, 1):
    print(f"max VRAM used GPU{g}: {vram_max[g] / 2**30:.2f} GiB")
for g in (0, 1):
    u = use[g]
    busy = [x for x in u if x > 0]
    print(f"GPU{g} use %: n={len(u)} 0%={u.count(0)} mean(busy)={(sum(busy) / len(busy) if busy else 0):.1f}")
for g in (0, 1):
    print(f"GPU{g} HBM temp: min {min(temp[g]):.0f} C max {max(temp[g]):.0f} C")
