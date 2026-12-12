#!/usr/bin/env bash
# Where exactly does the TP=2 cliff end? Two engines (degen-band-1, degen-tpctrl-1)
# agree: n = 5..8 broken, n = 16 clean. Path N stops at 8 rows and the graph
# request bucket list is 1,2,4,8,16,... so n = 9..15 is the only stretch where
# "path N is off" and "the bucket is still 8-padded" disagree. Mapping it says
# which of the two the cliff follows, and nothing else about the engine changes.
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
MODEL="${MODEL:-/srv/models/Qwen4-35B-A3B-W4A8}"
NS="${NS-8,9,10,11,12,13,14,15,16}"
REPS="${REPS-2}"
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
  [ "$ok" = 1 ] || { echo "FATAL: serve never healthy"; tail -30 /results/serve-band2.log; return 1; }
  return 0
}
LOG=/results/serve-band2.log
vllm serve "$MODEL" --tensor-parallel-size 2 --trust-remote-code \
  --served-model-name qwen4-speed --port $PORT \
  --max-num-seqs 128 --async-scheduling --enable-prefix-caching \
  --seed 42 --generation-config=auto \
  --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 \
  --optimization-level 3 -cc.cudagraph_mode=FULL_DECODE_ONLY \
  --max-cudagraph-capture-size 256 -cc.pass_config.fuse_norm_quant=True \
  > "$LOG" 2>&1 &
SERVE_PID=$!
if wait_health; then
  timeout -k 30 3000 python3 /work/decprobe.py --mode stats --tag band2 \
    --ns "$NS" --reps "$REPS" --max-tokens 64 --out /results/probe 2>&1 | tail -120
else
  echo "ARM_START_FAILED=band2"
fi
stop_serve
echo "=== SESSION END ==="
