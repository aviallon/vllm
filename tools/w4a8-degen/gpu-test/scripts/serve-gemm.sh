#!/usr/bin/env bash
# The path-N dense GEMM in isolation: right, or only fast?
#
# No model, no engine, no server — one GPU, seconds per shape. This is the
# kernel the served arm matrix accidentally cleared: `VLLM_ROCM_DENSE_GEMM_PATH_N=0`
# is the one arm whose eight answers at n = 8 were all coherent (its report
# scored it 1/8 because the battery only counted the arithmetic one), and path N
# is the only dispatch in this stack that runs at 6..8 rows — which a decode
# step of 5..7 sequences reaches through the CUDA-graph request bucket.
#
# Three oracles, per routed shape and n = 5..9: error against an fp32 reference
# (path N and the fall-through side by side, so "wrong" is attributable), row
# invariance with identical activation rows, and launch-to-launch stability,
# bare, interleaved with another shape, and under graph capture + replay.
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
mkdir -p /results/probe

echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
rocminfo 2>/dev/null | grep -m2 -E "Name:|gfx" || true

echo "=== stalled / null counter sanity: gemmcheck with graphs ==="
timeout -k 30 1800 python3 /work/gemmcheck.py --ns 5,6,7,8,9 --reps 40 --graphs \
  --out /results/probe 2>&1 | tail -80
echo "GEMMCHECK_RC=$?"

echo "=== the same, larger n (the band edge is 8; 9 must fall through) ==="
timeout -k 30 900 python3 /work/gemmcheck.py --ns 6,8,9,16 --reps 8 \
  --out /results/probe2 2>&1 | tail -30

echo "=== SESSION END ==="
