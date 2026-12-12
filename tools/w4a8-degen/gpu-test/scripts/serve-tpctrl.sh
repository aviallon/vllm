#!/usr/bin/env bash
# Three controls that separate the TP=2 defect from its covariates.
#
# Paired engines of this image already say the corruption needs tensor
# parallelism: the same battery, same pod, same switches gives TP=1 22/24 at
# n = 8 and 43/48 at n = 16, and TP=2 1/24 at n = 8 and 4/15 at n = 5. But the
# TP=1 arm could only start with --max-model-len 4096 (the checkpoint's
# 1048576 needs 20.91 GiB of KV on one card), so TP and max_model_len changed
# together. Arm `mm4096` is that control: TP=2 with the same short max_model_len.
#
#   mm4096   TP=2 + --max-model-len 4096: if the collapse survives, TP is the
#            factor and the TP=1 arm was a fair comparison
#   seqs4    TP=2 + --max-num-seqs 4, still 8 requests in flight: does the
#            collapse follow the FORWARD width (<= 4 rows always) or the number
#            of live requests in the scheduler? Two very different layers.
#   pathn0   TP=2 + VLLM_ROCM_DENSE_GEMM_PATH_N=0: the one arm of the earlier
#            matrix whose eight answers at n = 8 were all coherent (its report
#            scored it 1/8 because the battery only counted the arithmetic one).
#            Replicated against a paired `base` in this pod.
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
MODEL="${MODEL:-/srv/models/Qwen4-35B-A3B-W4A8}"
NS="${NS-1,4,5,8,16}"
REPS="${REPS-2}"
MAXTOK="${MAXTOK-64}"
ARMS="${ARMS-base mm4096 seqs4 pathn0}"
PORT=8123
mkdir -p /results/probe
export PYTHONPATH_ORIG="${PYTHONPATH:-}"
echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
echo "arms: $ARMS ns: $NS reps=$REPS"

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
  grep -nE "all-reduce backends|path N ACTIVE" "$LOG" | cut -c1-150 | head -3 || true
  return 0
}

start_serve() {  # start_serve <tag> <pathn> <seqs> [flags...]
  local tag="$1" pathn="$2" seqs="$3"
  shift 3
  LOG="/results/serve-$tag.log"
  export VLLM_ROCM_DENSE_GEMM_PATH_N="$pathn"
  export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
  echo "=== vllm serve tag=$tag PATH_N=$pathn max_num_seqs=$seqs extra='$*' ==="
  vllm serve "$MODEL" --tensor-parallel-size 2 --trust-remote-code \
    --served-model-name qwen4-speed --port $PORT \
    --max-num-seqs "$seqs" --async-scheduling --enable-prefix-caching \
    --seed 42 --generation-config=auto \
    --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 \
    --optimization-level 3 -cc.cudagraph_mode=FULL_DECODE_ONLY \
    --max-cudagraph-capture-size 256 -cc.pass_config.fuse_norm_quant=True \
    "$@" > "$LOG" 2>&1 &
  SERVE_PID=$!
  wait_health || return 1
}

run_arm() {  # run_arm <tag> <pathn> <seqs> [flags...]
  local tag="$1"
  start_serve "$@" || { echo "ARM_START_FAILED=$tag"; return 1; }
  timeout -k 30 2400 python3 /work/decprobe.py --mode stats --tag "$tag" \
    --ns "$NS" --reps "$REPS" --max-tokens "$MAXTOK" --out /results/probe 2>&1 | tail -80
  stop_serve
  echo "=== ARM_END=$tag ==="
}

for arm in $ARMS; do
  case "$arm" in
    base)    run_arm base    1 128 ;;
    mm4096)  run_arm mm4096  1 128 --max-model-len 4096 ;;
    seqs4)   run_arm seqs4   1 4 ;;
    pathn0)  run_arm pathn0  0 128 ;;
    *)       echo "unknown arm $arm" ;;
  esac
done

echo "=== SUMMARY (ok/total per arm, n) ==="
python3 - <<'PY'
import glob, json
for f in sorted(glob.glob("/results/probe/stats-*.json")):
    d = json.load(open(f))
    cells = " ".join(
        f"n{n}={r['ok']}/{r['total']}"
        for n, r in sorted(d["records"].items(), key=lambda kv: int(kv[0]))
    )
    print(f"{d['tag']:>10}  {cells}")
PY
echo "=== SESSION END ==="
