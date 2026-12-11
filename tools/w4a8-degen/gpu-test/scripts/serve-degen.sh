#!/usr/bin/env bash
# The small-M decode diagnosis: ONE image, ONE pod, one VARIABLE PER ARM.
#
# The observed defect (sub-406): 1..4 requests in flight answer correctly, 5 and
# more are ruined FROM THE FIRST TOKEN — on the production anchor image and on
# the repaired chain, so it is neither the fuse chain nor the wrapper repair.
# Several things switch between 4 and 5, so the arms separate them instead of
# confirming a guess:
#
#   base         the production switch set (VLLM_ROCM_DENSE_GEMM_PATH_N=1) and
#                the deployment's cudagraph mode — must reproduce the defect
#   pathn0       base with VLLM_ROCM_DENSE_GEMM_PATH_N=0: removes the vendored
#                n = 6..8 dense bf16 kernel. A 5-sequence decode step is padded
#                to the 8-row capture graph, so it is inside that band.
#   gnone        base with cudagraph_mode=NONE: decode runs at its REAL token
#                count, so a 5-sequence step is n = 5 (outside 6..8) while
#                n = 8 stays inside — one arm that separates "n >= 5" from
#                "n in 6..8" without touching a kernel.
#   pathn0gnone  both switches: the control that says the two are independent
#   bi           VLLM_BATCH_INVARIANT=1: every reduction made batch-shape
#                independent. If this alone fixes the text, no kernel is broken
#                and the defect is a batch-composition reduction somewhere.
#   noar         --disable-custom-all-reduce: the TP=2 reduction off the custom
#                kernel (its message size grows with M: 4 KB per token).
#   chunk4       the W4A8 seam called in <= 4-row slices (sitecustomize hook):
#                the band the seam is known good in, everything else untouched.
#                Exact, because the seam's rows are independent.
#
# Every arm is probed greedy with the SAME prompt in every request of a batch,
# so all requests of a batch must return the SAME top-k (token, logprob) stream:
# the numbers, not the text, are the verdict.
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
export PYTHONPATH_ORIG="${PYTHONPATH:-}"
MODEL="${MODEL:-/srv/models/Qwen4-35B-A3B-W4A8}"
ARMS="${ARMS-base pathn0 gnone pathn0gnone bi noar chunk4}"
NS="${NS-1,2,4,5,6,7,8}"
MAXTOK="${MAXTOK-12}"
PORT=8123
mkdir -p /results/probe

echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
python3 -c 'import torch;print("torch",torch.__version__,"devices",torch.cuda.device_count())'
echo "arms: $ARMS   ns: $NS   maxtok: $MAXTOK"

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
  echo "FATAL: VRAM not released after 20 min"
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
  [ "$ok" = 1 ] || { echo "FATAL: serve never healthy"; tail -60 "$LOG"; return 1; }
  grep -nE "GPU KV cache size|Maximum concurrency" "$LOG" | cut -c1-200
  echo "--- serve.log lines: $(wc -l < "$LOG") ---"
}

start_serve() {  # start_serve <tag> <pathn> <graphmode> <batch-invariant> <chunk4> [flags...]
  local tag="$1" pathn="$2" gm="$3" bi="$4" c4="$5"
  shift 5
  LOG="/results/serve-$tag.log"
  export VLLM_ROCM_DENSE_GEMM_PATH_N="$pathn"
  export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
  # Set explicitly per arm: a `VAR=x func` prefix LEAKS into the caller's
  # environment in bash, so an arm would silently inherit the previous one's.
  if [ "$bi" = 1 ]; then export VLLM_BATCH_INVARIANT=1; else unset VLLM_BATCH_INVARIANT; fi
  if [ "$c4" = 1 ]; then
    export PYTHONPATH="/work/dbg${PYTHONPATH:+:$PYTHONPATH}"
    export VLLM_DBG_MOE_CHUNK4=1
  else
    export PYTHONPATH="${PYTHONPATH_ORIG:-}"
    unset VLLM_DBG_MOE_CHUNK4
  fi
  local BASE=(vllm serve "$MODEL" --tensor-parallel-size 2 --trust-remote-code
    --served-model-name qwen4-speed --port $PORT
    --max-num-seqs 128 --async-scheduling --enable-prefix-caching
    --seed 42 --generation-config=auto
    --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096
    --optimization-level 3
    "-cc.cudagraph_mode=$gm"
    --max-cudagraph-capture-size 256
    -cc.pass_config.fuse_norm_quant=True
    "$@")
  echo "=== vllm serve tag=$tag PATH_N=$pathn cudagraph_mode=$gm BATCH_INVARIANT=${bi} CHUNK4=${c4} extra='$*' (log $LOG) ==="
  "${BASE[@]}" > "$LOG" 2>&1 &
  SERVE_PID=$!
  echo "SERVE_PID=$SERVE_PID"
  sleep 2
  tr '\0' '\n' < "/proc/$SERVE_PID/environ" 2>/dev/null \
    | grep -E '^VLLM_(ROCM_(DENSE_GEMM_PATH_N|UNIT_OUTPUT_GEMM_REDUCTION)|BATCH_INVARIANT)=' \
    | sed 's/^/ENV_OF_PID: /'
  wait_health || return 1
  echo "--- the switches the engine reported ---"
  grep -nE "path N ACTIVE|unit-output reduction ACTIVE|attention backend|Capturing CUDA graphs|captured|triton_attn 3d segments|batch.invariant|degen-dbg" \
    "$LOG" | cut -c1-190 | head -25
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > "/results/clocks-$tag-loaded.txt" 2>&1
}

run_arm() {  # run_arm <tag> <pathn> <graphmode> <batch-invariant> <chunk4> [extra flags...]
  local tag="$1"
  start_serve "$@" || { echo "ARM_START_FAILED=$tag"; return 1; }
  echo "=== sweep ($tag) ==="
  timeout -k 30 900 python3 /work/decprobe.py --mode sweep --tag "$tag" \
    --ns "$NS" --max-tokens "$MAXTOK" --topk 5 --out /results/probe 2>&1 | tail -60
  echo "=== text battery ($tag) ==="
  timeout -k 30 900 python3 /work/decprobe.py --mode text --tag "$tag" \
    --ns 1,8 --max-tokens 48 --out /results/probe 2>&1 | tail -30
  echo "=== prompt_logprobs, 1 vs 5 in one batch ($tag) ==="
  timeout -k 30 900 python3 /work/decprobe.py --mode ppl --tag "$tag" \
    --ns 1,5 --topk 5 --out /results/probe 2>&1 | tail -10
  stop_serve
  echo "=== ARM_END=$tag ==="
}

for arm in $ARMS; do
  case "$arm" in
    base)        run_arm base         1 FULL_DECODE_ONLY 0 0 ;;
    pathn0)      run_arm pathn0       0 FULL_DECODE_ONLY 0 0 ;;
    gnone)       run_arm gnone        1 NONE             0 0 ;;
    pathn0gnone) run_arm pathn0gnone  0 NONE             0 0 ;;
    bi)          run_arm bi           1 FULL_DECODE_ONLY 1 0 ;;
    noar)        run_arm noar         1 FULL_DECODE_ONLY 0 0 --disable-custom-all-reduce ;;
    chunk4)      run_arm chunk4       1 FULL_DECODE_ONLY 0 1 ;;
    *) echo "unknown arm $arm" ;;
  esac
done

echo "=== CROSS-ARM COMPARE ==="
set -f
python3 /work/decprobe.py --mode compare --ref base --arms $ARMS \
  --out /results/probe 2>&1 | tee /results/compare.log
echo "COMPARE_RC=$?"
set +f

echo "=== CLOCKS AFTER ==="
rocm-smi --showclocks --showtemp --showuse 2>&1 | head -6
echo "=== SESSION END ==="
