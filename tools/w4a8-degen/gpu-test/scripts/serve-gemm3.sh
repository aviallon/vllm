#!/usr/bin/env bash
# The exact TP=2 shard shapes path N catches, BITWISE against the fall-through.
# At TP=2 the shared expert's own two GEMMs enter the 6..8-row band, and at TP=1
# they do not; the served TP=1 engine is clean at n = 8 and TP=2 is 0/16 there,
# while both are clean at n = 16 (outside the band). This asks whether path N
# returns the same bytes, how many bf16 ulps it differs by, and whether it is
# stable under graph capture (the served case).
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
mkdir -p /results/probe
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
timeout -k 30 900 python3 /work/gemmcheck3.py --ns 6,7,8,9 --graphs 2>&1 | tail -40
echo "=== SESSION END ==="
