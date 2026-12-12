#!/usr/bin/env bash
# Is the boundary "5 rows" or "6 rows"? The graph hides the difference.
#
# With FULL_DECODE_ONLY graphs and capture sizes 1,2,4,8,16,…, a decode step of
# 5, 6 or 7 sequences runs an 8-ROW batch, so "n = 5 requests" and "6..8 rows on
# the wire" are the same experiment. Path N serves 6..8 rows and nothing else in
# this stack switches between 4 and 8, so the two candidates are
#   (a) the batch has >= 5 rows            -> n = 5 must already be broken
#   (b) the batch has 6..8 rows (path N)   -> n = 5 clean, n = 6 broken
# Eager removes the padding and answers it: a 5-sequence step then really runs 5
# rows. Established first: at TP=2 with graphs, n = 5..8 degenerate and n = 16
# does not; capping the engine at 4 sequences (`--max-num-seqs 4`) is clean at 8
# and 16 requests in flight, so the trigger is the width of one forward pass.
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
MODEL="${MODEL:-/srv/models/Qwen4-35B-A3B-W4A8}"
NS="${NS-4,5,6,7,8,16}"
REPS="${REPS-3}"
PORT=8123
mkdir -p /results/probe
echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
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
  echo "FATAL: VRAM not released"; return 1
}
wait_health() {
  local ok=0
  for i in $(seq 1 1200); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "SERVE_DIED_EARLY"; break; fi
    sleep 2
  done
  echo "SERVE_HEALTH_OK=$ok"
  [ "$ok" = 1 ] || { echo "FATAL: serve never healthy"; tail -30 "$LOG"; return 1; }
  return 0
}
LOG=/results/serve-eager.log
echo "=== vllm serve tag=eager cudagraph_mode=NONE ==="
vllm serve "$MODEL" --tensor-parallel-size 2 --trust-remote-code \
  --served-model-name qwen4-speed --port $PORT \
  --max-num-seqs 128 --async-scheduling --enable-prefix-caching \
  --seed 42 --generation-config=auto \
  --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 \
  --optimization-level 3 -cc.cudagraph_mode=NONE \
  -cc.pass_config.fuse_norm_quant=True > "$LOG" 2>&1 &
SERVE_PID=$!
if wait_health; then
  grep -c "cudagraph_mode" "$LOG" >/dev/null 2>&1 || true
  timeout -k 30 3000 python3 /work/decprobe.py --mode stats --tag eager \
    --ns "$NS" --reps "$REPS" --max-tokens 64 --out /results/probe 2>&1 | tail -110
else
  echo "ARM_START_FAILED=eager"
fi
stop_serve
echo "=== SESSION END ==="
