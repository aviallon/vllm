#!/usr/bin/env bash
# The CLEAN version of the same question, because the first session's answer was
# confounded: with `--enable-prefix-caching` the rows of a batch are a MIX of
# cached and recomputed sequences, so "the rows disagree" cannot be attributed
# to the batch mathematics — the cached row is, by construction, the one that
# keeps the first run's numbers.
#
# Everything else is the production switch set, and the sweep is the same one.
#
#   nopc        no prefix caching: every row of every batch is computed
#   nopc-c4     the same, with the W4A8 seam called in <= 4-row slices (the band
#               it is known good in) — the MoE hypothesis, cache-free
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
MODEL="${MODEL:-/srv/models/Qwen4-35B-A3B-W4A8}"
ARMS="${ARMS-nopc nopc-c4}"
NS="${NS-1,2,4,5,8}"
MAXTOK="${MAXTOK-12}"
PORT=8123
mkdir -p /results/probe

echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
echo "arms: $ARMS ns: $NS"
export PYTHONPATH_ORIG="${PYTHONPATH:-}"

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
  [ "$ok" = 1 ] || { echo "FATAL: serve never healthy"; tail -40 "$LOG"; return 1; }
  grep -nE "GPU KV cache size|Maximum concurrency" "$LOG" | cut -c1-160
}

start_serve() {  # start_serve <tag> <chunk4>
  local tag="$1" c4="$2"
  LOG="/results/serve-$tag.log"
  export VLLM_ROCM_DENSE_GEMM_PATH_N=1
  export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
  if [ "$c4" = 1 ]; then
    export PYTHONPATH="/work/dbg${PYTHONPATH_ORIG:+:$PYTHONPATH_ORIG}"
    export VLLM_DBG_MOE_CHUNK4=1
  else
    export PYTHONPATH="$PYTHONPATH_ORIG"
    unset VLLM_DBG_MOE_CHUNK4
  fi
  echo "=== vllm serve tag=$tag chunk4=$c4 (log $LOG) ==="
  vllm serve "$MODEL" --tensor-parallel-size 2 --trust-remote-code \
    --served-model-name qwen4-speed --port $PORT \
    --max-num-seqs 128 --async-scheduling --no-enable-prefix-caching \
    --seed 42 --generation-config=auto \
    --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 \
    --optimization-level 3 -cc.cudagraph_mode=FULL_DECODE_ONLY \
    --max-cudagraph-capture-size 256 -cc.pass_config.fuse_norm_quant=True \
    > "$LOG" 2>&1 &
  SERVE_PID=$!
  wait_health || return 1
  tr '\0' '\n' < "/proc/$SERVE_PID/environ" 2>/dev/null \
    | grep -E '^VLLM_(ROCM_DENSE_GEMM_PATH_N|DBG_MOE_CHUNK4)=' | sed 's/^/ENV_OF_PID: /'
  grep -nE "degen-dbg" "$LOG" | head -5
}

run_arm() {
  local tag="$1" c4="$2"
  start_serve "$tag" "$c4" || { echo "ARM_START_FAILED=$tag"; return 1; }
  echo "=== sweep ($tag) ==="
  timeout -k 30 900 python3 /work/decprobe.py --mode sweep --tag "$tag" \
    --ns "$NS" --max-tokens "$MAXTOK" --topk 5 --out /results/probe 2>&1 | tail -40
  echo "=== text ($tag) ==="
  timeout -k 30 900 python3 /work/decprobe.py --mode text --tag "$tag" \
    --ns 1,8 --max-tokens 48 --out /results/probe 2>&1 | tail -25
  echo "=== ppl ($tag) ==="
  timeout -k 30 600 python3 /work/decprobe.py --mode ppl --tag "$tag" \
    --ns 1,5 --topk 5 --out /results/probe 2>&1 | tail -6
  stop_serve
  echo "=== ARM_END=$tag ==="
}

for arm in $ARMS; do
  case "$arm" in
    nopc)    run_arm nopc 0 ;;
    nopc-c4) run_arm nopc-c4 1 ;;
    *) echo "unknown arm $arm" ;;
  esac
done

echo "=== SESSION END ==="
