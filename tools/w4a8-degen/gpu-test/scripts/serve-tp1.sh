#!/usr/bin/env bash
# THE MISSING LINK: does the degeneracy exist at TP=1 in the SERVED engine?
#
# Every arm so far ran TP=2 (where the defect is loud) or was offline LLM()
# (where the divergence is 1 bf16 ULP and harmless). The served TP=1 arm was
# rendered twice and never measured: the first try died on KV sizing, the retry
# came up healthy and was thrown away by a `pipefail` + `grep` bug in the
# harness. It is the one arm that says whether the corruption is on the TP=2
# path (per-rank preparation, inter-rank communication) or in the served decode
# step itself.
#
# The battery is REPEATED, per n, and every request asks a different checkable
# product: the collapse is not deterministic (7/15 at n=5 on another pod), so a
# single batch of 8 is not a measurement. n = 16 is included: if TP=1 is clean at
# 1..16 in flight, the ">= 5 sequences" threshold is a TP=2 fact.
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
MODEL="${MODEL:-/srv/models/Qwen4-35B-A3B-W4A8}"
NS="${NS-1,4,5,8,16}"
REPS="${REPS-3}"
MAXTOK="${MAXTOK-64}"
PORT=8123
mkdir -p /results/probe
export PYTHONPATH_ORIG="${PYTHONPATH:-}"

echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
echo "ns: $NS reps=$REPS maxtok=$MAXTOK tp=1"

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
  # returns 1 and this function's status becomes the arm's start status — that
  # is how degen-tp1-1 lost a healthy engine.
  grep -nE "degen-dbg|all-reduce backends|FLA packed-decode|unit-output" "$LOG" \
    | cut -c1-170 | head -4 || true
  return 0
}

start_serve() {  # start_serve <tag> <skinny 0|1> [flags...]
  local tag="$1" skinny="$2"
  shift 2
  LOG="/results/serve-$tag.log"
  export VLLM_ROCM_DENSE_GEMM_PATH_N=1
  export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
  export VLLM_ROCM_USE_SKINNY_GEMM="$skinny"
  export PYTHONPATH="$PYTHONPATH_ORIG"
  echo "=== vllm serve tag=$tag skinny=$skinny extra='$*' (log $LOG) ==="
  vllm serve "$MODEL" --tensor-parallel-size 1 --trust-remote-code \
    --served-model-name qwen4-speed --port $PORT \
    --max-num-seqs 128 --async-scheduling --enable-prefix-caching \
    --seed 42 --generation-config=auto \
    --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 \
    --max-model-len 4096 \
    --optimization-level 3 -cc.cudagraph_mode=FULL_DECODE_ONLY \
    --max-cudagraph-capture-size 256 -cc.pass_config.fuse_norm_quant=True \
    "$@" > "$LOG" 2>&1 &
  SERVE_PID=$!
  wait_health || return 1
}

run_arm() {  # run_arm <tag> <skinny 0|1> [flags...]
  local tag="$1"
  start_serve "$@" || { echo "ARM_START_FAILED=$tag"; return 1; }
  echo "=== stats ($tag) ==="
  timeout -k 30 2400 python3 /work/decprobe.py --mode stats --tag "$tag" \
    --ns "$NS" --reps "$REPS" --max-tokens "$MAXTOK" --out /results/probe 2>&1 | tail -80
  echo "=== sweep ($tag) ==="
  timeout -k 30 1200 python3 /work/decprobe.py --mode sweep --tag "$tag" \
    --ns 1,4,5,8 --max-tokens 24 --topk 5 --out /results/probe 2>&1 | tail -30
  stop_serve
  echo "=== ARM_END=$tag ==="
}

defect_rows() {  # total lost rows at n >= 5 across every stats file
  python3 - <<'PY'
import glob, json
worst = 0
for f in glob.glob("/results/probe/stats-*.json"):
    d = json.load(open(f))
    for n, rec in d["records"].items():
        if int(n) >= 5 and rec["ok"] < rec["total"]:
            print(f"  DEFECT {f} n={n} {rec['ok']}/{rec['total']}")
            worst += rec["total"] - rec["ok"]
print(f"DEFECT_ROWS={worst}")
PY
}

run_arm tp1 1 --max-model-len 4096
lost="$(defect_rows | tail -1)"
echo "TP1_VERDICT $lost"

# If the served TP=1 engine collapses too, then a 1-GPU pod can bisect, and the
# first thing to separate is the dense-GEMM band switch that sits exactly at
# 4 -> 5 on gfx90a: wvSplitK serves n <= 4 and is deliberately excluded at n = 5,
# so with the skinny path off BOTH sides run the fall-through. If the collapse
# then moves down to n <= 4, the band switch is not the boundary of the defect;
# if TP=1 is clean, the second arm is not worth a GPU-minute.
case "$lost" in
  DEFECT_ROWS=0*) echo "=== TP=1 CLEAN at n = $NS in flight x$REPS: the defect needs TP=2 ===" ;;
  *)
    echo "=== TP=1 REPRODUCES: bisecting the dense-GEMM band on one GPU ==="
    run_arm tp1noskinny 0 --max-model-len 4096
    defect_rows
    ;;
esac

echo "=== SESSION END ==="
