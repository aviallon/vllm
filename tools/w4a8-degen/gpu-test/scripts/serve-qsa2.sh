#!/usr/bin/env bash
# The one TP=2-only code path in this model that nobody has excluded.
#
# `supports_fused_pre_indexer` requires num_kv_heads == 1, and that is the
# PER-RANK count: 2 at TP=1, 1 at TP=2. So the fork's fused QSA prepare kernel
# (`qwen4_exp_qsa_prepare_with_output`: norm + rope + gate + the indexer's
# compressed-key state, one launch) runs ONLY when the engine is tensor-parallel
# — the one structural difference between the served TP=1 engine, which is on
# the model's floor at n = 1..16, and the served TP=2 engine, which is 0/16 at
# n = 8 and 30/32 at n = 16. The earlier QSA arm (`degen-arms2-2`, `qsa`)
# row-looped the SPARSE ATTENTION, not this prepare kernel.
#
#   base    the production switch set
#   unfused VLLM_DBG_QSA_UNFUSED=1: supports_fused_pre_indexer -> False, so the
#           fused prepare is not taken and the unfused path runs instead
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
MODEL="${MODEL:-/srv/models/Qwen4-35B-A3B-W4A8}"
NS="${NS-1,4,5,8,16}"
REPS="${REPS-3}"
ARMS="${ARMS-unfused}"
PORT=8123
mkdir -p /results/probe
export PYTHONPATH_ORIG="${PYTHONPATH:-}"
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
  grep -nE "degen-dbg" "$LOG" | cut -c1-160 | head -4 || true
  return 0
}
run_arm() {  # run_arm <tag> <unfused 0|1>
  local tag="$1" unfused="$2"
  LOG="/results/serve-$tag.log"
  if [ "$unfused" = 1 ]; then
    export PYTHONPATH="/work/dbg${PYTHONPATH_ORIG:+:$PYTHONPATH_ORIG}"
    export VLLM_DBG_QSA_UNFUSED=1
  else
    export PYTHONPATH="$PYTHONPATH_ORIG"
    unset VLLM_DBG_QSA_UNFUSED
  fi
  echo "=== vllm serve tag=$tag qsa_unfused=$unfused ==="
  vllm serve "$MODEL" --tensor-parallel-size 2 --trust-remote-code \
    --served-model-name qwen4-speed --port $PORT \
    --max-num-seqs 128 --async-scheduling --enable-prefix-caching \
    --seed 42 --generation-config=auto \
    --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 \
    --optimization-level 3 -cc.cudagraph_mode=FULL_DECODE_ONLY \
    --max-cudagraph-capture-size 256 -cc.pass_config.fuse_norm_quant=True \
    > "$LOG" 2>&1 &
  SERVE_PID=$!
  wait_health || { echo "ARM_START_FAILED=$tag"; return 1; }
  timeout -k 30 3000 python3 /work/decprobe.py --mode stats --tag "$tag" \
    --ns "$NS" --reps "$REPS" --max-tokens 64 --out /results/probe 2>&1 | tail -110
  stop_serve
  echo "=== ARM_END=$tag ==="
}
for arm in $ARMS; do
  case "$arm" in
    base)    run_arm base    0 ;;
    unfused) run_arm unfused 1 ;;
    *)       echo "unknown arm $arm" ;;
  esac
done
echo "=== SESSION END ==="
