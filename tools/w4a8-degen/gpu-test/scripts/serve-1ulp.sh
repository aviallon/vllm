#!/usr/bin/env bash
# Controlled test of the "1 bf16 ULP is amplified by MoE routing" hypothesis.
# measure: real path N, eager, with per-call reference and router top-8 flip census.
# base: real path N, normal decode graphs.
# ref: exact path-N-off dispatcher, but still runs path N as an unused control.
# roll1/roll17: reference + path N's exact bf16 bit deltas moved to other elements.
# neg: reference - path N's observed delta (same elements, opposite direction).
# onlyrouter/norouter: select the returned (256,2048) router GEMM result.
# synth*: reference with deterministic 1-ULP flips at 1/8192 elements, no path-N launch.
# streamoff: path N everywhere, but the shared expert cannot race it on the aux stream.
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
MODEL="${MODEL:-/srv/models/Qwen4-35B-A3B-W4A8}"
ARMS="${ARMS-measure base ref roll1 neg onlyrouter norouter}"
REPS="${REPS-3}"
MAXTOK="${MAXTOK-64}"
PORT=8123
mkdir -p /results/probe
export PYTHONPATH_ORIG="${PYTHONPATH:-}"
echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
echo "arms: $ARMS reps=$REPS maxtok=$MAXTOK"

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
  [ "$ok" = 1 ] || { echo "FATAL: serve never healthy"; tail -80 "$LOG"; return 1; }
  grep -nE "all-reduce backends|path N ACTIVE|pathn .*ACTIVE" "$LOG" | cut -c1-180 | head -12 || true
  return 0
}

run_arm() {
  local tag="$1" mode="$2" graph="$3"
  LOG="/results/serve-$tag.log"
  export VLLM_ROCM_DENSE_GEMM_PATH_N=1
  export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
  export VLLM_DBG_PATHN=1
  export VLLM_DBG_PATHN_MODE="$mode"
  export VLLM_DBG_PATHN_OUT=/results/probe
  export VLLM_DISABLE_SHARED_EXPERTS_STREAM="${STREAMOFF:-0}"
  export PYTHONPATH="/work/dbg:${PYTHONPATH_ORIG}"
  echo "=== vllm serve tag=$tag mode=$mode graph=$graph ==="
  vllm serve "$MODEL" --tensor-parallel-size 2 --trust-remote-code \
    --served-model-name qwen4-speed --port $PORT \
    --max-num-seqs 128 --async-scheduling --enable-prefix-caching \
    --seed 42 --generation-config=auto \
    --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 \
    --optimization-level 3 -cc.cudagraph_mode="$graph" \
    --max-cudagraph-capture-size 256 -cc.pass_config.fuse_norm_quant=True \
    > "$LOG" 2>&1 &
  SERVE_PID=$!
  wait_health || { echo "ARM_START_FAILED=$tag"; return 1; }
  local ns=5,8,16
  if [ "$mode" = measure ] || [ "$mode" = measure_race ]; then ns=6,8; fi
  timeout -k 30 2400 python3 /work/decprobe.py --mode stats --tag "$tag" \
    --ns "$ns" --reps "$REPS" --max-tokens "$MAXTOK" --out /results/probe
  if [ "$mode" = measure ] || [ "$mode" = measure_race ]; then
    mkdir -p "/results/probe/$tag"
    cp /results/probe/pathn-measure-rank*.json "/results/probe/$tag/"
  fi
  stop_serve
  echo "=== ARM_END=$tag ==="
}

for arm in $ARMS; do
  case "$arm" in
    measure)    run_arm measure measure NONE ;;
    measure_race) run_arm measure_race measure_race NONE ;;
    base)       run_arm base path FULL_DECODE_ONLY ;;
    ref)        run_arm ref ref FULL_DECODE_ONLY ;;
    roll1)      run_arm roll1 roll1 FULL_DECODE_ONLY ;;
    roll17)     run_arm roll17 roll17 FULL_DECODE_ONLY ;;
    neg)        run_arm neg neg FULL_DECODE_ONLY ;;
    onlyrouter) run_arm onlyrouter onlyrouter FULL_DECODE_ONLY ;;
    norouter)   run_arm norouter norouter FULL_DECODE_ONLY ;;
    onlyshared) run_arm onlyshared onlyshared FULL_DECODE_ONLY ;;
    noshared)   run_arm noshared noshared FULL_DECODE_ONLY ;;
    synth)      run_arm synth synth FULL_DECODE_ONLY ;;
    synthrouter) run_arm synthrouter synthrouter FULL_DECODE_ONLY ;;
    synthshared) run_arm synthshared synthshared FULL_DECODE_ONLY ;;
    streamoff)  STREAMOFF=1 run_arm streamoff path FULL_DECODE_ONLY ;;
    *)          echo "unknown arm $arm" ;;
  esac
done
echo "=== SESSION END ==="
