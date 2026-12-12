#!/usr/bin/env bash
# Where does the served TP=2 decode stop being the model, in n?
#
# Established, in paired engines of this image: TP=1 with the same battery is
# clean at 8 and 16 in flight (22/24, 43/48, the misses are the model's own
# arithmetic) while TP=2 at the same n is 1/24 and 4/15. So the corruption needs
# tensor parallelism. What is left is WHERE in the batch size it starts and
# which kernel changes there.
#
# Arm 1 (`base-lo`) resolves the band: n = 4, 5, 6, 7, 8 and 16. Path N serves
# 6..8 rows only, and a decode step of 5..7 sequences is PADDED by the graph
# request bucket to 8 rows, so "6..8 on the wire" and ">= 5 requests" are the
# same thing up to n = 8. n = 16 is outside the band and outside the graph
# padding of the 8-bucket: if the collapse stops at 8, the band is on the wire.
#
# Then the kernel census: the same pod, flags and image twice under rocprofv3
# with ONLY the number of sequences in flight differing (4 vs 5, short prompt so
# the prefill is one step in both), and a diff of kernel names, counts and
# grids — the unbiased form of "what changes at 4 -> 5", with no dispatch
# guessed in advance.
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
MODEL="${MODEL:-/srv/models/Qwen4-35B-A3B-W4A8}"
NS="${NS-1,4,5,6,7,8,16}"
REPS="${REPS-2}"
MAXTOK="${MAXTOK-64}"
LOAD_NS="${LOAD_NS-4 5}"
LOAD_TOKENS="${LOAD_TOKENS-16}"
PORT=8123
PROF="$(command -v rocprofv3 || true)"
mkdir -p /results/probe
echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
echo "rocprofv3: ${PROF:-ABSENT}"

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
  grep -nE "all-reduce backends|path N ACTIVE|FLA packed-decode" "$LOG" | cut -c1-150 \
    | head -3 || true
  return 0
}

serve_cmd() {
  vllm serve "$MODEL" --tensor-parallel-size 2 --trust-remote-code \
    --served-model-name qwen4-speed --port $PORT \
    --max-num-seqs 128 --async-scheduling --enable-prefix-caching \
    --seed 42 --generation-config=auto \
    --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 \
    --optimization-level 3 -cc.cudagraph_mode=FULL_DECODE_ONLY \
    --max-cudagraph-capture-size 256 -cc.pass_config.fuse_norm_quant=True
}

echo "=== ARM base-lo: the band in n ==="
LOG=/results/serve-band.log
serve_cmd > "$LOG" 2>&1 &
SERVE_PID=$!
if wait_health; then
  timeout -k 30 2400 python3 /work/decprobe.py --mode stats --tag band \
    --ns "$NS" --reps "$REPS" --max-tokens "$MAXTOK" --out /results/probe 2>&1 | tail -100
  timeout -k 30 900 python3 /work/decprobe.py --mode text --tag band \
    --ns 1,8 --max-tokens 48 --out /results/probe 2>&1 | tail -24
else
  echo "ARM_START_FAILED=band"
fi
stop_serve
echo "=== ARM_END=band ==="

if [ -z "$PROF" ]; then
  echo "NO_ROCPROFV3 — census skipped"
  echo "=== SESSION END ==="
  exit 0
fi

one_load() {  # one_load <n>
  local n="$1" tag="n$1"
  LOG="/results/serve-$tag.log"
  mkdir -p "/results/prof-$tag"
  echo "=== profiled serve ($tag), load = $n x $LOAD_TOKENS tokens, short prompt ==="
  "$PROF" --kernel-trace -f csv -d "/results/prof-$tag" -o "serve-$tag" -- \
    vllm serve "$MODEL" \
    --tensor-parallel-size 2 --trust-remote-code \
    --served-model-name qwen4-speed --port $PORT \
    --max-num-seqs 128 --async-scheduling --enable-prefix-caching \
    --seed 42 --generation-config=auto \
    --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 \
    --optimization-level 3 -cc.cudagraph_mode=FULL_DECODE_ONLY \
    --max-cudagraph-capture-size 256 -cc.pass_config.fuse_norm_quant=True \
    > "$LOG" 2>&1 &
  SERVE_PID=$!
  wait_health || { stop_serve; return 1; }
  python3 /work/decprobe.py --mode load --n "$n" --max-tokens 4 --short \
    --out /results > "/results/warm-$tag.log" 2>&1
  echo "WARM_${tag}_RC=$?"
  timeout -k 60 2400 python3 /work/decprobe.py --mode load --n "$n" \
    --max-tokens "$LOAD_TOKENS" --short --out /results > "/results/load-$tag.log" 2>&1
  echo "LOAD_${tag}_RC=$?"
  tail -2 "/results/load-$tag.log"
  stop_serve
  echo "=== census ($tag) ==="
  python3 /work/kcensus.py --trace "/results/prof-$tag" --tag "$tag" \
    --out /results 2>&1 | head -14
  du -sh "/results/prof-$tag" 2>/dev/null
}

for n in $LOAD_NS; do one_load "$n" || echo "CENSUS_ARM_FAILED=n$n"; done

echo "=== DIFF n4 -> n5 (only what differs) ==="
python3 /work/kcensus.py --diff /results/census-n4.json /results/census-n5.json \
  2>&1 | tee /results/census-diff.log | head -120
echo "=== SESSION END ==="
