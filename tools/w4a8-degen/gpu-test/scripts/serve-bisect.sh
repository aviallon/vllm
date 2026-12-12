#!/usr/bin/env bash
# Which module first makes a batch of identical sequences disagree with itself?
#
# One GPU is enough for this question, and one GPU is what the queue has to
# spare: the model is served offline through the LLM API (no HTTP server), eager
# and under FULL_DECODE_ONLY graphs, with a forward hook on every leaf module.
# Every row of the batch carries the same prompt, so any row-vs-row difference in
# a module's output is the corruption, and the FIRST module that shows one is the
# answer — a bisect by module, not by arm.
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
mkdir -p /results
cd /work

echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
python3 -c 'import torch;print("torch",torch.__version__,"devices",torch.cuda.device_count())'
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-start.txt 2>&1
head -4 /results/clocks-start.txt

run() {  # run <tag> <n> <extra flags...>
  local tag="$1" n="$2"
  shift 2
  echo "=== layerbisect $tag (n=$n) ==="
  timeout -k 30 3600 python3 /work/layerbisect.py --n "$n" --tp 1 --max-tokens 4 \
    --tolerance 2e-2 "$@" > "/results/bisect-$tag.log" 2>&1
  echo "BISECT_${tag}_RC=$?"
  tail -40 "/results/bisect-$tag.log"
}

run n2-eager   2
run n5-eager   5
run n5-graph   5 --cudagraph

echo "=== SESSION END ==="
rocm-smi --showclocks --showtemp --showuse 2>&1 | head -4
