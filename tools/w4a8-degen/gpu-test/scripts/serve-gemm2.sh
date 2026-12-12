#!/usr/bin/env bash
# The ROUTED dense GEMM, path N on vs off: is the switch a rounding difference
# or a different answer? Two processes, same tensors, bitwise diff, fp32 oracle.
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
mkdir -p /results/probe
echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
for pn in 1 0; do
  tag=$([ "$pn" = 1 ] && echo on || echo off)
  echo "=== routed gemm, VLLM_ROCM_DENSE_GEMM_PATH_N=$pn ($tag) ==="
  VLLM_ROCM_DENSE_GEMM_PATH_N=$pn VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1 \
    timeout -k 30 1800 python3 /work/gemmcheck2.py --tag "$tag" \
    --ns 5,6,7,8,9,16 --out /results/probe 2>&1 | tail -75
done
echo "=== COMPARE ==="
timeout -k 30 300 python3 /work/gemmcheck2.py --compare on off --out /results/probe 2>&1 | tail -75
echo "=== SESSION END ==="
