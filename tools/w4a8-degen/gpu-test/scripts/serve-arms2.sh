#!/usr/bin/env bash
# What the first matrix did NOT vary, and the offline bisect could not see.
#
# Cleared already: the vendored path-N dense band, the cudagraph regime, the
# custom all-reduce (PYNCCL alone still fails) and the W4A8 seam's GEMV band.
# The offline bisect (TP=1, no HTTP, no async scheduling, short decode) shows a
# 1-ULP row difference at layer 0 and IDENTICAL completions — so the defect
# needs one of the four things that differ between that run and the served one:
#
#   nopc     prefix caching off           (the served probes share a prompt)
#   noasync  --async-scheduling off       (the served engine feeds tokens from
#                                          the GPU without a host sync)
#   qsa      the Qwen4 sparse attention called one row at a time: its split-K
#            degree is 64 for rows*2 <= 8 (rows <= 4) and 32 above
#   tp1      tensor parallel 1: no all-reduce at all (38.8 GiB fits one MI210)
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
MODEL="${MODEL:-/srv/models/Qwen4-35B-A3B-W4A8}"
ARMS="${ARMS-nopc noasync qsa tp1}"
NS="${NS-1,2,4,5,6,8}"
MAXTOK="${MAXTOK-24}"
PORT=8123
mkdir -p /results/probe
export PYTHONPATH_ORIG="${PYTHONPATH:-}"

echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
echo "arms: $ARMS ns: $NS maxtok=$MAXTOK"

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
  # NOT the last command: under `set -o pipefail` a grep that finds nothing
  # returns 1, and this function's status is the arm's start status. (Measured:
  # a healthy TP=1 engine was reported as ARM_START_FAILED that way.)
  grep -nE "degen-dbg|all-reduce backends" "$LOG" | cut -c1-170 | head -4 || true
  return 0
}

start_serve() {  # start_serve <tag> <qsa:0|1> <tp> <flags...>
  local tag="$1" qsa="$2" tp="$3"
  shift 3
  LOG="/results/serve-$tag.log"
  export VLLM_ROCM_DENSE_GEMM_PATH_N=1
  export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
  if [ "$qsa" = 1 ]; then
    export PYTHONPATH="/work/dbg${PYTHONPATH_ORIG:+:$PYTHONPATH_ORIG}"
    export VLLM_DBG_QSA_ROWLOOP=1
  else
    export PYTHONPATH="$PYTHONPATH_ORIG"
    unset VLLM_DBG_QSA_ROWLOOP
  fi
  echo "=== vllm serve tag=$tag qsa=$qsa tp=$tp extra='$*' (log $LOG) ==="
  vllm serve "$MODEL" --tensor-parallel-size "$tp" --trust-remote-code \
    --served-model-name qwen4-speed --port $PORT \
    --max-num-seqs 128 --async-scheduling --enable-prefix-caching \
    --seed 42 --generation-config=auto \
    --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 \
    --optimization-level 3 -cc.cudagraph_mode=FULL_DECODE_ONLY \
    --max-cudagraph-capture-size 256 -cc.pass_config.fuse_norm_quant=True \
    "$@" > "$LOG" 2>&1 &
  SERVE_PID=$!
  wait_health || return 1
}

run_arm() {  # run_arm <tag> <qsa> <tp> [flags...]
  local tag="$1"
  start_serve "$@" || { echo "ARM_START_FAILED=$tag"; return 1; }
  echo "=== sweep ($tag) ==="
  timeout -k 30 1200 python3 /work/decprobe.py --mode sweep --tag "$tag" \
    --ns "$NS" --max-tokens "$MAXTOK" --topk 5 --out /results/probe 2>&1 | tail -40
  echo "=== text ($tag) ==="
  timeout -k 30 1200 python3 /work/decprobe.py --mode text --tag "$tag" \
    --ns 1,8 --max-tokens 64 --out /results/probe 2>&1 | tail -22
  stop_serve
  echo "=== ARM_END=$tag ==="
}

for arm in $ARMS; do
  case "$arm" in
    nopc)    run_arm nopc    0 2 --no-enable-prefix-caching ;;
    noasync) run_arm noasync 0 2 --no-async-scheduling ;;
    qsa)     run_arm qsa     1 2 ;;
    tp1)     run_arm tp1     0 1 --max-model-len 4096 ;;
    *) echo "unknown arm $arm" ;;
  esac
done

echo "=== SESSION END ==="
