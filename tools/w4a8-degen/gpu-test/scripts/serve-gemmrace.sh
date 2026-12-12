#!/usr/bin/env bash
set -euo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
mkdir -p /results/probe
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
timeout -k 30 900 python3 /work/gemmrace.py
echo "=== SESSION END ==="
