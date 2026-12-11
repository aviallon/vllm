#!/usr/bin/env bash
# Session 2 (2 GPUs): the FUSE-CHAIN serving arms, c=1, one env setting per serve.
#
#   ARM=0  the pre-wave path  (both torch casts, triad schedule)
#   ARM=1  W1 only            (kernels read bf16, write bf16)
#   ARM=3  W1+W2              (+ one prep launch instead of six)
#   ARM=-   default, i.e. no VLLM_W4A8_FUSE_CHAIN at all (must reproduce ARM=3)
#
# Each arm: greedy battery (coherence), then aiperf F1 c=1 (isl 1024 / osl 256),
# then the profiled arm's kernel census. Same image, same day, same clocks, same
# client: the arms differ by ONE environment variable.
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
# The production deployment's own switches (the arm must match what serves).
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
MODEL=/srv/models/Qwen4-35B-A3B-W4A8
RPROF="$(command -v rocprofv3 || true)"
mkdir -p /results
PORT=8123

echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
python3 -c 'import torch;print("torch",torch.__version__,"devices",torch.cuda.device_count())'
echo "image: @IMAGE@"

echo "=== aiperf (pinned, the campaign's version) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install aiperf==0.14.0 >> /results/aiperf-install.log 2>&1
echo "AIPERF_INSTALL_RC=$?"
/work/av/bin/aiperf --version || echo "AIPERF_UNAVAILABLE"

echo "=== clocks at session start ==="
rocm-smi --showclocks 2>&1 | grep -E "sclk|mclk" | head -4

(
  for i in $(seq 1 2200); do
    echo "--- $(date -u +%FT%TZ)"
    rocm-smi --showuse --showmeminfo vram --showtemp --showclocks 2>&1
    sleep 5
  done
) > /results/gpu-sample.txt 2>&1 &
SAMPLER=$!
echo "SAMPLER_PID=$SAMPLER"

vram_released() {
  rocm-smi --showmeminfo vram 2>/dev/null | python3 -c '
import re, sys
v = [int(m) for m in re.findall(r"VRAM Total Used Memory \(B\): (\d+)", sys.stdin.read())]
sys.exit(0 if v and max(v) < 2 * 2**30 else 1)'
}

set -m

stop_serve() {
  kill -TERM -"$SERVE_PID" 2>/dev/null
  for i in $(seq 1 150); do
    kill -0 "$SERVE_PID" 2>/dev/null || break
    sleep 1
  done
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
  [ "$ok" = 1 ] || { echo "FATAL: serve never healthy"; tail -80 "$LOG"; return 1; }
  grep -nE "GPU KV cache size|Maximum concurrency|Performance mode set to" "$LOG" | cut -c1-200
  grep -nE "Gfx90aW4A8Int8Experts|moe-backend" "$LOG" | cut -c1-200 | head -4
  echo "--- serve.log lines: $(wc -l < "$LOG") ---"
}

start_serve() {  # start_serve <tag> <profile: 0|1>
  local tag="$1" prof="$2"
  LOG="/results/serve-$tag.log"
  local BASE=(vllm serve "$MODEL" --tensor-parallel-size 2 --trust-remote-code
    --served-model-name qwen4-speed --port $PORT
    --max-num-seqs 128 --async-scheduling --enable-prefix-caching
    --seed 42 --generation-config=auto
    --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096
    --optimization-level 3
    -cc.cudagraph_mode=FULL_DECODE_ONLY
    --max-cudagraph-capture-size 256
    -cc.pass_config.fuse_norm_quant=True)
  echo "=== vllm serve tag=$tag profile=$prof VLLM_W4A8_FUSE_CHAIN=${ARM-unset} (log $LOG) ==="
  if [ "$prof" = 1 ]; then
    mkdir -p "/results/prof-$tag"
    "$RPROF" --kernel-trace -f csv -d "/results/prof-$tag" -o "serve-$tag" -- \
      "${BASE[@]}" > "$LOG" 2>&1 &
  else
    "${BASE[@]}" > "$LOG" 2>&1 &
  fi
  SERVE_PID=$!
  echo "SERVE_PID=$SERVE_PID"
  wait_health || return 1
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram \
    > "/results/clocks-$tag-loaded.txt" 2>&1
}

f1() {  # f1 <tag>
  local tag="$1"
  echo "=== F1 c=1 (isl 1024, osl 256) arm=$tag [no profiler] ==="
  timeout -k 30 1800 /work/av/bin/aiperf profile --model qwen4-speed --streaming \
    --endpoint-type completions --tokenizer "$MODEL" --tokenizer-trust-remote-code \
    --url "http://127.0.0.1:$PORT" --use-server-token-count --random-seed 1234 \
    --ui none --export-level summary \
    --concurrency 1 --request-count 4 --isl 1024 --osl 256 --warmup-request-count 2 \
    --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \
    --output-artifact-dir "/results/aiperf-$tag" > "/results/aiperf-$tag.log" 2>&1
  echo "F1_${tag}_RC=$?"
  python3 /work/extract.py "/results/aiperf-$tag" "$tag"
}

profiled_load() {  # profiled_load <tag>
  local tag="$1"
  echo "=== the profiled decode load ($tag) ==="
  python3 /work/client.py --mode load --n 24 --max-tokens 32 --tag "$tag" \
    2>&1 | tee "/results/load-$tag.log"
}

read_arm() {  # read_arm <tag> [profile]
  local tag="$1" prof="${2:-0}"
  export ARM="$3"
  if [ "$3" = "default" ]; then unset ARM; fi
  start_serve "$tag" "$prof" || return 1
  python3 /work/client.py --mode greedy --max-tokens 64 --tag "$tag" > "/results/greedy-$tag.log" 2>&1
  echo "GREEDY_${tag}_RC=$?"
  tail -2 "/results/greedy-$tag.log"
  if [ "$prof" = 1 ]; then
    profiled_load "$tag"
  else
    f1 "$tag"
  fi
  stop_serve
  return 0
}

echo "=== ARMS: unprofiled F1 (the numbers) ==="
read_arm arm0 0 0
read_arm arm1 0 1
read_arm arm3 0 3
read_arm armdef 0 default

echo "=== ARMS: profiled census (the proof the new kernels run) ==="
read_arm prof0 1 0
read_arm prof3 1 3

echo "=== CENSUS ==="
for tag in prof0 prof3; do
  python3 /work/census.py "/results/prof-$tag" --tag "$tag" --out /results 2>&1 | head -40
  echo "--- trace files ($tag):"
  find "/results/prof-$tag" -type f -printf '%s %p\n' 2>/dev/null | sort -rn | head -5
done

kill "$SAMPLER" 2>/dev/null
echo "=== SUMMARY ==="
for t in arm0 arm1 arm3 armdef; do
  echo "--- $t ---"
  grep -E "output_token_throughput|inter_token_latency|request_latency" "/results/f1-$t.json" 2>/dev/null \
    | head -6 || echo "   (no export)"
  tail -2 "/results/load-$t.log" 2>/dev/null
done
echo "=== clocks after ==="
rocm-smi --showclocks --showtemp --showuse 2>&1 | grep -E "sclk|mclk|Temperature" | head -4
echo "=== SERVE SESSION END ==="
