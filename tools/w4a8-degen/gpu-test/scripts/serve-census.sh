#!/usr/bin/env bash
# What CHANGES between a 4-sequence and a 5-sequence decode step.
#
# The junction of every "4 vs 5" question in this stack (the W4A8 seam's GEMV
# band, wvSplitK's n <= 5 domain, the vendored path-N dense band at n = 6..8,
# per-batch attention tuning) is a *dispatch*, so the honest question is not
# "which switch is it" but "which kernels are not the same kernels". This runs
# the SAME pod, image and flags twice under rocprofv3 with only the number of
# requests in flight differing, then diffs the kernel names and counts.
#
# The load is deliberately short and the prompt identical in every request, so
# the two traces differ in the decode band and nowhere else.
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
MODEL="${MODEL:-/srv/models/Qwen4-35B-A3B-W4A8}"
LOAD_NS="${LOAD_NS-4 5}"
LOAD_TOKENS="${LOAD_TOKENS-16}"
PORT=8123
PROF="$(command -v rocprofv3 || true)"
echo "rocprofv3: ${PROF:-ABSENT}"
mkdir -p /results

vram_released() {
  rocm-smi --showmeminfo vram 2>/dev/null | python3 -c '
import re, sys
v = [int(m) for m in re.findall(r"VRAM Total Used Memory \(B\): (\d+)", sys.stdin.read())]
sys.exit(0 if v and max(v) < 2 * 2**30 else 1)'
}

set -m
stop_serve() {
  kill -TERM -"$SERVE_PID" 2>/dev/null
  for i in $(seq 1 150); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 1; done
  kill -KILL -"$SERVE_PID" 2>/dev/null
  wait "$SERVE_PID" 2>/dev/null
  for i in $(seq 1 120); do
    if vram_released; then echo "VRAM_RELEASED_AFTER=${i}0s"; return 0; fi
    sleep 10
  done
  echo "FATAL: VRAM not released"
  return 1
}

wait_health() {
  local ok=0
  for i in $(seq 1 900); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "SERVE_DIED_EARLY"; break; fi
    sleep 2
  done
  echo "SERVE_HEALTH_OK=$ok"
  [ "$ok" = 1 ] || { echo "FATAL: serve never healthy"; tail -60 "$LOG"; return 1; }
}

one_arm() {  # one_arm <n>
  local n="$1" tag="n$1"
  LOG="/results/serve-$tag.log"
  mkdir -p "/results/prof-$tag"
  echo "=== profiled serve ($tag), load = $n requests in flight x $LOAD_TOKENS tokens ==="
  "$PROF" --kernel-trace -f csv -d "/results/prof-$tag" -o "serve-$tag" -- \
    vllm serve "$MODEL" --tensor-parallel-size 2 --trust-remote-code \
    --served-model-name qwen4-speed --port $PORT \
    --max-num-seqs 128 --async-scheduling --enable-prefix-caching \
    --seed 42 --generation-config=auto \
    --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 \
    --optimization-level 3 -cc.cudagraph_mode=FULL_DECODE_ONLY \
    --max-cudagraph-capture-size 256 -cc.pass_config.fuse_norm_quant=True \
    > "$LOG" 2>&1 &
  SERVE_PID=$!
  wait_health || { stop_serve; return 1; }
  # one untraced warmup batch so the first-touch compiles are not the story
  python3 /work/decprobe.py --mode load --n "$n" --max-tokens 4 --out /results \
    > "/results/warm-$tag.log" 2>&1
  echo "WARM_${tag}_RC=$?"
  timeout -k 60 2400 python3 /work/decprobe.py --mode load --n "$n" \
    --max-tokens "$LOAD_TOKENS" --out /results > "/results/load-$tag.log" 2>&1
  echo "LOAD_${tag}_RC=$?"
  tail -3 "/results/load-$tag.log"
  stop_serve
  echo "=== census ($tag) ==="
  python3 /work/kcensus.py --trace "/results/prof-$tag" --tag "$tag" --out /results 2>&1 | head -20
  find "/results/prof-$tag" -type f -printf '%s %p\n' 2>/dev/null | sort -rn | head -3
}

for n in $LOAD_NS; do one_arm "$n" || echo "ARM_FAILED=n$n"; done

echo "=== DIFF n4 -> n5 (only what differs) ==="
python3 /work/kcensus.py --diff /results/census-n4.json /results/census-n5.json \
  2>&1 | tee /results/census-diff.log
echo "=== SESSION END ==="
