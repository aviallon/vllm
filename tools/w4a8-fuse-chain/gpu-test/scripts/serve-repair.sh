#!/usr/bin/env bash
# The fuse-chain SERVING arms, after the wrapper repair: one env setting per
# serve, every arm on the same pod, the same clocks and the same client.
#
#   ARM=0  the pre-wave path  (both torch casts, triad schedule)
#   ARM=1  W1 only            (kernels read bf16, write bf16)
#   ARM=3  W1+W2              (+ one prep launch instead of six)
#   ARM=-  the shipped DEFAULT (must reproduce ARM=3)
#
# Per arm: aiperf F1 c=1 TWICE (the number), then the coherence probes — the
# greedy battery, 8 requests in flight at once (the M=8 decode band, and the
# concurrency degeneracy the campaign saw), and a ~1024-token prompt with
# prompt_logprobs (the GEMM band, and the profile-run shape that crashed) — then
# `probe.py --mode compare` diffs every arm against ARM=0. A fused arm whose
# text or logprobs drift from the control is a finding, not a slow arm.
#
# Last: one profiled serve per side (rocprofv3), for the census — the fused
# kernels by NAME and COUNT on the wire, and the old paths gone.
#
# ARMS / PROF_ARMS are session inputs (the anchor image runs ARMS="unset" and
# PROF_ARMS="" to save the clock budget).
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
# The production deployment's own switches (an arm must match what serves).
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
MODEL="${MODEL:-/srv/models/Qwen4-35B-A3B-W4A8}"
ARMS="${ARMS-0 1 3 unset}"
PROF_ARMS="${PROF_ARMS-0 unset}"
REF_TAG="${REF_TAG-c0}"
RPROF="$(command -v rocprofv3 || true)"
mkdir -p /results/probe
PORT=8123

tag_of() {  # tag_of <arm>  -> c0 | c1 | c3 | cdef | anchor
  case "$1" in
    unset|default|-) echo "${ANCHOR_TAG:-cdef}" ;;
    *) echo "c$1" ;;
  esac
}

echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
python3 -c 'import torch;print("torch",torch.__version__,"devices",torch.cuda.device_count())'
echo "image: @IMAGE@"
echo "arms: $ARMS   profiled: $PROF_ARMS   ref: $REF_TAG"

echo "=== aiperf (pinned, the campaign's version) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install aiperf==0.14.0 >> /results/aiperf-install.log 2>&1
echo "AIPERF_INSTALL_RC=$?"
/work/av/bin/aiperf --version || echo "AIPERF_UNAVAILABLE"

echo "=== clocks at session start ==="
rocm-smi --showclocks 2>&1 | grep -E "sclk|mclk" | head -4

(
  for i in $(seq 1 2400); do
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
  [ "$ok" = 1 ] || { echo "FATAL: serve never healthy"; tail -100 "$LOG"; return 1; }
  grep -nE "GPU KV cache size|Maximum concurrency" "$LOG" | cut -c1-200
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
  echo "=== vllm serve tag=$tag profile=$prof VLLM_W4A8_FUSE_CHAIN=${VLLM_W4A8_FUSE_CHAIN-unset} (log $LOG) ==="
  if [ "$prof" = 1 ]; then
    mkdir -p "/results/prof-$tag"
    "$RPROF" --kernel-trace -f csv -d "/results/prof-$tag" -o "serve-$tag" -- \
      "${BASE[@]}" > "$LOG" 2>&1 &
  else
    "${BASE[@]}" > "$LOG" 2>&1 &
  fi
  SERVE_PID=$!
  echo "SERVE_PID=$SERVE_PID"
  sleep 2
  # Read the switch back from the process that will actually run the kernel:
  # an `export` in this shell proves nothing about what the engine inherited.
  echo "CHAIN_ENV_OF_PID=$(tr '\0' '\n' < "/proc/$SERVE_PID/environ" 2>/dev/null \
    | grep -m1 '^VLLM_W4A8_FUSE_CHAIN=' || echo 'VLLM_W4A8_FUSE_CHAIN=<unset>')"
  wait_health || return 1
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram \
    > "/results/clocks-$tag-loaded.txt" 2>&1
}

f1() {  # f1 <tag> <pass>
  local tag="$1" pass="$2"
  echo "=== F1 c=1 pass $pass (isl 1024, osl 256) arm=$tag [no profiler] ==="
  timeout -k 30 1800 /work/av/bin/aiperf profile --model qwen4-speed --streaming \
    --endpoint-type completions --tokenizer "$MODEL" --tokenizer-trust-remote-code \
    --url "http://127.0.0.1:$PORT" --use-server-token-count --random-seed 1234 \
    --ui none --export-level summary \
    --concurrency 1 --request-count 4 --isl 1024 --osl 256 --warmup-request-count 2 \
    --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \
    --output-artifact-dir "/results/aiperf-$tag-p$pass" \
    > "/results/aiperf-$tag-p$pass.log" 2>&1
  echo "F1_${tag}_p${pass}_RC=$?"
  python3 /work/extract.py "/results/aiperf-$tag-p$pass" "$tag-p$pass"
}

probes() {  # probes <tag>
  local tag="$1"
  echo "=== probes: greedy / 8-in-flight / 1024-token logprobs ($tag) ==="
  python3 /work/client.py --mode greedy --max-tokens 64 --tag "$tag" \
    > "/results/greedy-$tag.log" 2>&1
  echo "GREEDY_${tag}_RC=$?"
  tail -2 "/results/greedy-$tag.log"
  if [ -f "/results/greedy-$tag.json" ]; then
    python3 - "/results/greedy-$tag.json" "$tag" <<'PY'
import json, os, sys
src, tag = sys.argv[1], sys.argv[2]
g = json.load(open(src))
out = f"/results/probe/probe-{tag}.json"
old = json.load(open(out)) if os.path.exists(out) else {}
old["greedy"] = {"mode": "greedy", "tag": tag,
                 "requests": [{"i": i, "prompt": r["prompt"],
                               "completion": r["completion"],
                               "top1": [], "finish_reason": r["finish_reason"]}
                              for i, r in enumerate(g)]}
json.dump(old, open(out, "w"), indent=1)
print(f"merged greedy into {out}")
PY
  fi
  timeout -k 30 1200 python3 /work/probe.py --mode concurrent --n 8 \
    --max-tokens 96 --tag "$tag" --out /results/probe 2>&1 | tail -12 \
    | tee "/results/probe-$tag.log"
  echo "CONCURRENT_${tag}_RC=$?"
  timeout -k 30 1200 python3 /work/probe.py --mode prefill --tokens 1024 \
    --tag "$tag" --out /results/probe 2>&1 | tee -a "/results/probe-$tag.log"
  echo "PREFILL_${tag}_RC=$?"
  timeout -k 30 1200 python3 /work/probe.py --mode bracket --tag "$tag" \
    --out /results/probe 2>&1 | tee -a "/results/probe-$tag.log"
  echo "BRACKET_${tag}_RC=$?"
}

profiled_load() {  # profiled_load <tag>
  local tag="$1"
  echo "=== the profiled decode load ($tag) ==="
  timeout -k 30 2400 python3 /work/client.py --mode load --n 24 --max-tokens 32 \
    --tag "$tag" 2>&1 | tee "/results/load-$tag.log"
  echo "LOAD_${tag}_RC=$?"
}

read_arm() {  # read_arm <tag> <profile> <arm-value>
  local tag="$1" prof="$2"
  # THE SWITCH IS THE ENV VAR THE WRAPPER READS. Exporting anything else (a
  # shell variable named ARM, say) makes every "arm" the shipped default and
  # every number an anecdote — the campaign's first session did exactly that.
  if [ "$3" = "unset" ]; then
    unset VLLM_W4A8_FUSE_CHAIN
  else
    export VLLM_W4A8_FUSE_CHAIN="$3"
  fi
  start_serve "$tag" "$prof" || return 1
  if [ "$prof" = 1 ]; then
    profiled_load "$tag"
  else
    f1 "$tag" 1
    f1 "$tag" 2
    probes "$tag"
  fi
  stop_serve
  return 0
}

echo "=== ARMS: unprofiled F1 x2 (the numbers) ==="
for arm in $ARMS; do
  t="$(tag_of "$arm")"
  read_arm "$t" 0 "$arm" || echo "ARM_FAILED=$t"
done

echo "=== PROBE COMPARE (every arm against $REF_TAG) ==="
set -f
python3 /work/probe.py --mode compare --ref "$REF_TAG" --arms $REF_TAG \
  $(for arm in $ARMS; do t="$(tag_of "$arm")"; [ "$t" = "$REF_TAG" ] || echo "$t"; done) \
  --out /results/probe 2>&1 | tee /results/probe-compare.log
echo "PROBE_COMPARE_RC=$?"
set +f

if [ -n "$PROF_ARMS" ] && [ -n "$RPROF" ]; then
  echo "=== ARMS: profiled census (the proof the new kernels run) ==="
  for arm in $PROF_ARMS; do
    t="p$(tag_of "$arm")"
    read_arm "$t" 1 "$arm" || echo "PROF_ARM_FAILED=$t"
  done
  echo "=== CENSUS ==="
  for arm in $PROF_ARMS; do
    t="p$(tag_of "$arm")"
    python3 /work/census.py "/results/prof-$t" --tag "$t" --out /results 2>&1 | head -40
    echo "--- trace files ($t):"
    find "/results/prof-$t" -type f -printf '%s %p\n' 2>/dev/null | sort -rn | head -5
  done
else
  echo "=== census skipped (PROF_ARMS='$PROF_ARMS', rocprofv3='$RPROF') ==="
fi

kill "$SAMPLER" 2>/dev/null
echo "=== SUMMARY ==="
for arm in $ARMS; do
  t="$(tag_of "$arm")"
  for p in 1 2; do
    echo "--- $t pass $p ---"
    grep -E "out_tok/s|tok/s/user|ITL_ms" "/results/f1-$t-p$p.json" 2>/dev/null \
      | head -8 || echo "   (no export)"
  done
done
echo "=== clocks after ==="
rocm-smi --showclocks --showtemp --showuse 2>&1 | grep -E "sclk|mclk|Temperature" | head -4
echo "=== SERVE SESSION END ==="
