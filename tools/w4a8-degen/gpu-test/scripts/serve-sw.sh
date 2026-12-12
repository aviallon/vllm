#!/usr/bin/env bash
# The fork switches nobody has varied yet, at TP=2, in ONE pod.
#
# Seven dispatches are already excluded (the W4A8 GEMV band, path N, the graph
# regime, the custom all-reduce, prefix caching, async scheduling, QSA split-K),
# each with its instrument proved to have engaged. What the arm matrix never
# varied is the three fork switches that are ON in production and change the
# ARITHMETIC of every decode step rather than a band of it:
#
#   fnq0       -cc.pass_config.fuse_norm_quant=False   the fused rmsnorm+int8
#              quantisation feeding the W4A8 seam (per-token scale)
#   skinny0    VLLM_ROCM_USE_SKINNY_GEMM=0             removes wvSplitK, so the
#              dense GEMMs run the SAME fall-through at n <= 4 as at n >= 5.
#              gfx90a deliberately excludes n == 5 from wvSplitK, so 4 -> 5 is
#              where the dense path switches; this arm asks whether the switch
#              is the boundary of the defect by making both sides equal.
#   unitout0   VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=0   the shared-expert gate
#              ([1,K] weight) computed as an fp32 dot instead of hipBLASLt.
#
# `base` is repeated in THIS pod so the arms are paired against an engine on the
# same two cards, same boot, same client. The battery is repeated per n and each
# request asks a different checkable product (the collapse is not deterministic).
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
MODEL="${MODEL:-/srv/models/Qwen4-35B-A3B-W4A8}"
NS="${NS-1,4,5,8}"
REPS="${REPS-3}"
MAXTOK="${MAXTOK-64}"
ARMS="${ARMS-base fnq0 skinny0 unitout0}"
PORT=8123
mkdir -p /results/probe
export PYTHONPATH_ORIG="${PYTHONPATH:-}"

echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
echo "arms: $ARMS ns: $NS reps=$REPS maxtok=$MAXTOK tp=2"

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
  grep -nE "all-reduce backends|FLA packed-decode|unit-output|path N ACTIVE" "$LOG" \
    | cut -c1-170 | head -4 || true
  return 0
}

start_serve() {  # start_serve <tag> <skinny> <uo> [flags...]
  local tag="$1" skinny="$2" uo="$3"
  shift 3
  LOG="/results/serve-$tag.log"
  export VLLM_ROCM_DENSE_GEMM_PATH_N=1
  export VLLM_ROCM_USE_SKINNY_GEMM="$skinny"
  export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION="$uo"
  echo "=== vllm serve tag=$tag skinny=$skinny uo=$uo extra='$*' (log $LOG) ==="
  vllm serve "$MODEL" --tensor-parallel-size 2 --trust-remote-code \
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

run_arm() {  # run_arm <tag> <skinny> <uo> [flags...]
  local tag="$1"
  start_serve "$@" || { echo "ARM_START_FAILED=$tag"; return 1; }
  echo "=== stats ($tag) ==="
  timeout -k 30 2400 python3 /work/decprobe.py --mode stats --tag "$tag" \
    --ns "$NS" --reps "$REPS" --max-tokens "$MAXTOK" --out /results/probe 2>&1 | tail -90
  stop_serve
  echo "=== ARM_END=$tag ==="
}

for arm in $ARMS; do
  case "$arm" in
    base)     run_arm base     1 1 ;;
    fnq0)     run_arm fnq0     1 1 -cc.pass_config.fuse_norm_quant=False ;;
    skinny0)  run_arm skinny0  0 1 ;;
    unitout0) run_arm unitout0 1 0 ;;
    *)        echo "unknown arm $arm" ;;
  esac
done

echo "=== SUMMARY (ok/total per arm, n) ==="
python3 - <<'PY'
import glob, json, os
for f in sorted(glob.glob("/results/probe/stats-*.json")):
    d = json.load(open(f))
    tag = d["tag"]
    cells = " ".join(
        f"n{n}={r['ok']}/{r['total']}" for n, r in sorted(d["records"].items(), key=lambda kv: int(kv[0]))
    )
    print(f"{tag:>12}  {cells}")
PY
echo "=== SESSION END ==="
