#!/usr/bin/env python3
"""Render a Qwen4-35B-A3B *profiling* session TOML (BF16 vs W4A8-int4).

Adds to the validated speed session (make_ab_session.py) only what a rocprofv3
kernel trace needs, and changes nothing about the serve flag set, the image or
the measured surface:

  * the same forms re-run WITHOUT the profiler, so a profiler that shifts the
    picture is visible instead of assumed away;
  * a serve started UNDER rocprofv3 --kernel-trace, driven by
    profile_client.py's phased load (streamed, so each request's decode window
    is a measured interval on the same CLOCK_MONOTONIC the trace uses);
  * a standalone microbench of the seam op at the serving shapes, under three
    timing protocols (amortized / sync-per-rep / L2-flushed) and both TP
    geometries, which is what separates "wrapper tax" from "kernel slower at
    TP=2 shapes".

Modes:
  decode  c=1 (three sequential 128-token requests) then c=8 (eight 96-token),
          plus the unprofiled aiperf F1/F2a reference.
  prefill one 131k-token cold prefill, then two, under --performance-mode
          throughput, plus the unprofiled aiperf reference.
  mix     the decode load under the profiler, then the prefill load under the
          profiler, per arm; and for the W4A8 arm only, one diagnostic serve
          with -cc.cudagraph_mode=none (NEVER quoted as a performance number —
          it answers "does capture help this op at all").

Usage: make_profile_session.py --mode decode|prefill|mix [--image IMG] > s.toml
"""

from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent

IMAGE = (
    "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.31.1rc0-05ebd35c43-justai121@"
    "sha256:649411d4e0de241baa44275be6bcfaa536d1d668ef5a33bb1730839918f9f9bf"
)
AIPERF = "aiperf==0.14.0"

SERVE_ARGS = """\
  --tensor-parallel-size 2 --trust-remote-code \\
  --served-model-name qwen4-speed --port 8123 \\
  --max-num-seqs 128 --async-scheduling --enable-prefix-caching \\
  --seed 42 --generation-config=auto \\
  --gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 \\
  --optimization-level 3 \\
  -cc.cudagraph_mode=FULL_DECODE_ONLY \\
  --max-cudagraph-capture-size 256 \\
  -cc.pass_config.fuse_norm_quant=True"""

AIPERF_COMMON = """\
  --model qwen4-speed --streaming --endpoint-type completions \\
  --tokenizer "$MODEL" --tokenizer-trust-remote-code --url http://127.0.0.1:8123 \\
  --use-server-token-count --random-seed 1234 --ui none --export-level summary"""

FORMS_DECODE = """
  echo "=== F1 single stream (c=1, isl 1024, osl 256) [no profiler] ==="
  timeout -k 30 1800 /work/av/bin/aiperf profile \\
  {common} \\
    --concurrency 1 --request-count 4 --isl 1024 --osl 256 --warmup-request-count 2 \\
    --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \\
    --output-artifact-dir "/results/aiperf-$ARM-f1-c1" > "/results/aiperf-$ARM-f1-c1.log" 2>&1
  echo "F1_RC=$?"
  echo "=== F2a concurrent (c=8, isl 1024, osl 128) [no profiler] ==="
  timeout -k 30 1800 /work/av/bin/aiperf profile \\
  {common} \\
    --concurrency 8 --request-count 16 --isl 1024 --osl 128 --warmup-request-count 8 \\
    --shared-system-prompt-length 256 --extra-inputs min_tokens:128 \\
    --output-artifact-dir "/results/aiperf-$ARM-f2-c8" > "/results/aiperf-$ARM-f2-c8.log" 2>&1
  echo "F2a_RC=$?"
"""

FORMS_PREFILL = """
  echo "=== F3 prefill (c=1, isl 131072, osl 32, cold) [no profiler] ==="
  timeout -k 30 3000 /work/av/bin/aiperf profile \\
  {common} \\
    --concurrency 1 --request-count 2 --isl 131072 --isl-stddev 0 --osl 32 \\
    --extra-inputs min_tokens:32 \\
    --output-artifact-dir "/results/aiperf-$ARM-f3-isl131072" \\
    > "/results/aiperf-$ARM-f3-isl131072.log" 2>&1
  echo "F3_RC=$?"
"""

# --- per-mode run_arm bodies ------------------------------------------------
RUN_ARM_DECODE = """
  # 1. unprofiled reference (aiperf F1/F2a)
  start_serve "$MODEL" "$ARM" interactivity "" || exit 1
  probe_dispatch_gate
{forms}
  stop_serve || exit 1
  # 2. the traced serve
  start_serve "$MODEL" "$ARM" interactivity prof || exit 1
  run_client "$ARM" decode
  stop_serve || exit 1
  trace_report "$ARM" interactivity-prof
"""

RUN_ARM_PREFILL = """
  start_serve "$MODEL" "$ARM" throughput "" || exit 1
  probe_dispatch_gate
{forms}
  stop_serve || exit 1
  start_serve "$MODEL" "$ARM" throughput prof || exit 1
  run_client "$ARM" prefill
  stop_serve || exit 1
  trace_report "$ARM" throughput-prof
"""

RUN_ARM_MIX = """
  # (a) decode load, traced
  start_serve "$MODEL" "$ARM" interactivity prof || exit 1
  probe_dispatch_gate
  run_client "$ARM" decode
  stop_serve || exit 1
  trace_report "$ARM" interactivity-prof
  # (b) prefill load, traced (needs the throughput-mode engine)
  start_serve "$MODEL" "$ARM" throughput prof || exit 1
  run_client "$ARM" prefill
  stop_serve || exit 1
  trace_report "$ARM" throughput-prof
  # (c) W4A8 only: DIAGNOSTIC no-cudagraph serve, unprofiled. This is not a
  # performance number; it measures whether capture helps this op at all.
  if [ "$ARM" = w4a8 ]; then
    start_serve "$MODEL" "$ARM" interactivity "" "-cc.cudagraph_mode=none" || exit 1
    run_client "$ARM" decode nograph
    stop_serve || exit 1
  fi
"""

TEMPLATE = """\
# Qwen4-35B-A3B PROFILING session (@@MODE@@): BF16 vs W4A8-int4, TP=2 on 2x MI210.
#
# The question: why is the W4A8 arm SLOWER than BF16 in serving (0.83x at c=1,
# 0.78x at c=8) when the standalone kernel won 2.62x at M=1?
#
# What makes it answerable:
#   * rocprofv3 --kernel-trace on one serve per arm, so per-kernel time AND the
#     gaps between kernels are measured, not inferred;
#   * a streamed phased load, so each request's decode window is an exact
#     interval on the same CLOCK_MONOTONIC the trace timestamps use;
#   * a standalone microbench of the same op at the serving shapes, three
#     timing protocols and both TP geometries, so "serving vs standalone" and
#     "wrapper tax vs TP=2 geometry" are measurements;
#   * the same forms WITHOUT the profiler in the same session, so any
#     profiler-induced distortion is visible.
#
# Measured surface: http://127.0.0.1:8123 INSIDE the pod.
# lock_clocks=true: the clock-lock sidecar locks the DRA-granted BDFs.
owner = "aviallon"
gpus = 2
lock_clocks = true
image = "@@IMAGE@@"
cpu = "30"   # the clock-lock sidecar adds 50m; the queue quota is 32 total
memory = "120Gi"
shm_size = "16Gi"
active_deadline_seconds = 7200
# keep the Job after it finishes: one session that died early was deleted by
# ttlSecondsAfterFinished=0 before its log could be read
ttl_seconds_after_finished = 86400
results = true

script = '''
set -uo pipefail
mkdir -p /work /results
BF16="/srv/models/Qwen4-35B-A3B"
W4A8="/srv/models/Qwen4-35B-A3B-W4A8"
for M in "$BF16" "$W4A8"; do
  if [ ! -f "$M/config.json" ]; then echo "FATAL: $M/config.json absent — /srv/models not mounted"; exit 1; fi
done

@@IDENTITY@@

# ---- the session's own tools, inlined so the pod needs nothing from the repo
mkdir -p /work
cat > /work/profile_client.py <<'PROFILECLIENTEOF'
@@PROFILE_CLIENT@@
PROFILECLIENTEOF
cat > /work/op_microbench.py <<'OPBENCHEOF'
@@OP_MICROBENCH@@
OPBENCHEOF
python3 -c "import ast; [ast.parse(open(p).read()) for p in ('/work/profile_client.py','/work/op_microbench.py')]" \\
  && echo "INLINED_TOOLS_OK"

# ---------------------------------------------------------------- env ----
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
unset VLLM_LOGGING_LEVEL

echo "=== clocks at session start (lock sidecar acked above) ==="
rocm-smi --showclocks | grep -E "sclk|mclk" | head -8

# ------------------------------------------------ standalone microbench ----
# Both TP geometries: tp=1 is the standalone campaign's shape (I=512 per rank),
# tp=2 is what serving actually runs (I_local=256). Same three protocols.
for TP in @@MICROBENCH_TPS@@; do
  echo "=== standalone microbench: seam op, TP=$TP shapes ==="
  timeout -k 10 900 python3 /work/op_microbench.py --tp "$TP" --reps 300 \\
    --out "/results/op_microbench-tp$TP.json" 2>&1 | tail -25
  echo "MICROBENCH_TP${TP}_RC=$?"
done

# ------------------------------------------------------------- aiperf ----
echo "=== aiperf client (@@AIPERF@@) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install @@AIPERF@@ >> /results/aiperf-install.log 2>&1
echo "AIPERF_INSTALL_RC=$?"
/work/av/bin/aiperf --version

(
  for i in $(seq 1 1700); do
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
v = [int(m) for m in re.findall(r"VRAM Total Used Memory \\(B\\): (\\d+)", sys.stdin.read())]
sys.exit(0 if v and max(v) < 2 * 2**30 else 1)'
}

set -m   # background jobs get their own process group -> kill -TERM -PID works

stop_serve() {
  # SIGTERM, briefly: vLLM shuts down cleanly on it. Then SIGKILL the group —
  # rocprofv3's SIGTERM handler logs "caught signal 15" per iteration and once
  # wrote 4.5 GB of it, so it is not given time to do that again.
  kill -TERM -"$SERVE_PID" 2>/dev/null
  for i in $(seq 1 40); do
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
  rocm-smi --showmeminfo vram | tail -8
  return 1
}

wait_health() {
  ok=0
  for i in $(seq 1 600); do
    if curl -sf http://127.0.0.1:8123/health >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "SERVE_DIED_EARLY"; break; fi
    sleep 2
  done
  echo "SERVE_HEALTH_OK=$ok"
  if [ "$ok" != 1 ]; then echo "FATAL: serve never healthy"; tail -60 "$LOG"; return 1; fi
  echo "--- engine config / KV cache (from $LOG) ---"
  grep -nE "GPU KV cache size|Maximum concurrency|Memory after warmup|Performance mode set to" "$LOG" | cut -c1-240
  echo "--- MoE dispatch / capture ---"
  grep -nE "Gfx90aW4A8Int8Experts|TritonExperts|Capturing CUDA graphs|Graph capturing finished" "$LOG" | cut -c1-200 | head -6
}

start_serve() {   # start_serve <model> <arm> <mode> <profile?> [extra flags]
  local model="$1" arm="$2" mode="$3" prof="$4"
  local extra="${5:-}"
  local tag="$mode"
  if [ -n "$prof" ]; then tag="$mode-prof"; else tag="$mode-noprof"; fi
  if [ -n "$extra" ]; then tag="$tag-nograph"; fi
  LOG="/results/serve-$arm-$tag.log"
  echo "=== vllm serve arm=$arm mode=$mode profile=${prof:-no} extra='$extra' (log $LOG) ==="
  if [ -n "$prof" ]; then
    mkdir -p "/results/prof-$arm-$tag"
    "$RPROF" --kernel-trace -f csv -d "/results/prof-$arm-$tag" \\
      -o "serve-$arm-$tag$PROF_PIDSPEC" -- \\
      vllm serve "$model" @@SERVE_ARGS@@ --performance-mode "$mode" $extra > "$LOG" 2>&1 &
  else
    vllm serve "$model" @@SERVE_ARGS@@ --performance-mode "$mode" $extra > "$LOG" 2>&1 &
  fi
  SERVE_PID=$!
  echo "SERVE_PID=$SERVE_PID"
  wait_health || return 1
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > "/results/clocks-$arm-$tag-loaded.txt" 2>&1
}

probe_dispatch_gate() {
  grep -nE "moe \\| .*\\| (Gfx90aW4A8Int8Experts|TritonExperts)" "$LOG" | head -3
}

run_client() {   # run_client <arm> <client mode> [label]
  echo "=== PHASED LOAD ($2) under the profiler for $1 ==="
  PROFILE_GAP_S=@@GAP@@ timeout -k 30 3600 python3 /work/profile_client.py \\
    --mode "$2" --tag "$1" 2>&1 | tee "/results/client-$1${3:+-$3}.log"
  echo "CLIENT_RC=$?"
}

trace_report() {  # trace_report <arm> <tag>
  for f in "/results/prof-$1-$2"/*.csv; do
    if [ -f "$f" ]; then echo "TRACE $f lines=$(wc -l < "$f")"; fi
  done
  du -sh "/results/prof-$1-$2" 2>/dev/null || true
}

run_arm() {
  ARM="$1"; MODEL="$2"
  echo "########## ARM $ARM ($MODEL) ##########"
@@RUN_ARM@@
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > "/results/clocks-$ARM-after.txt" 2>&1
  echo "########## END ARM $ARM ##########"
}

run_arm bf16 "$BF16"
run_arm w4a8 "$W4A8"

echo "=== SUMMARY (unprofiled forms, parsed from each aiperf JSON export) ==="
python3 - <<'SUMEOF'
import glob
import json
import os

FIELDS = [
    ("output_token_throughput", "out_tok/s"),
    ("output_token_throughput_per_user", "tok/s/user"),
    ("inter_token_latency", "ITL_ms"),
    ("time_to_first_token", "TTFT_ms"),
    ("input_sequence_length", "ISL"),
    ("output_sequence_length", "OSL"),
    ("prefill_throughput_per_user", "prefill_tok/s/user"),
]
for d in sorted(glob.glob("/results/aiperf-*-f*")):
    js = glob.glob(os.path.join(d, "profile_export_aiperf.json"))
    if not js:
        print(f"{os.path.basename(d)}: NO JSON EXPORT")
        continue
    m = json.load(open(js[0]))
    print(f"--- {os.path.basename(d)}")
    for key, label in FIELDS:
        v = m.get(key)
        if isinstance(v, dict):
            print(f"    {label:>22} avg={v.get('avg')} p50={v.get('p50')} p99={v.get('p99')}")
SUMEOF

echo "--- unprofiled client decode rates (the profiler-free step time) ---"
grep -h "^REQ " /results/client-*.log 2>/dev/null | head -40

kill "$SAMPLER" 2>/dev/null
echo "=== session files ==="
ls -la /results
du -sh /results/prof-* 2>/dev/null
exit 0
'''"""

IDENTITY = """\
echo "=== identity (seam-merged wheel 05ebd35c43) ==="
python3 -c 'import torch; print("device_count", torch.cuda.device_count()); [print(i, torch.cuda.get_device_properties(i).name, getattr(torch.cuda.get_device_properties(i),"gcnArchName","?"), round(torch.cuda.get_device_properties(i).total_memory/2**30,1), "GiB") for i in range(torch.cuda.device_count())]'
python3 - <<'IDEOF'
import importlib.metadata as m

import torch
import vllm
import vllm._custom_ops as _cops  # loads libvllm_rocm_C: plain `import vllm` does NOT

print("vllm", vllm.__version__)
print("dist:", "vllm", m.version("vllm"))
try:
    print("SEAM_OP_REGISTERED:", torch.ops._rocm_C.moe_w4a8_moe_gfx90a)
except AttributeError as e:
    print("SEAM_OP_MISSING:", e)
print("ROCm:", getattr(torch.version, "hip", "?"))
IDEOF
du -sh "$BF16" "$W4A8"
df -h /dev/shm | tail -1

echo "=== rocprofv3 discovery ==="
RPROF="$(command -v rocprofv3 || true)"
if [ -z "$RPROF" ]; then RPROF="$(ls /usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/bin/rocprofv3 2>/dev/null || true)"; fi
echo "ROCPROF=$RPROF"
if [ -n "$RPROF" ]; then
  "$RPROF" --version > /results/rocprof-version.txt 2>&1 || true
  "$RPROF" --help > /results/rocprof-help.txt 2>&1 || true
  head -4 /results/rocprof-version.txt
fi

# A 5 s canary decides the exact invocation BEFORE a 5-minute model load is
# spent on it: does -f csv + --kernel-trace work, and does the %p output
# specifier name the TP ranks apart?
PROF_PIDSPEC=""
canary_try() {
  local spec="$1"
  local outdir="/tmp/canary$spec"
  rm -rf "$outdir"
  mkdir -p "$outdir"
  "$RPROF" --kernel-trace -f csv -d "$outdir" -o "c$spec" -- python3 -c '
import torch
a = torch.randn(128, 128, device="cuda")
b = a @ a
torch.cuda.synchronize()
print("CANARY_OUT", float(b.sum()))' > "/tmp/canary$spec.log" 2>&1
  local rc=$?
  local n
  n=$(ls "$outdir"/*.csv 2>/dev/null | wc -l)
  echo "CANARY spec='$spec' rc=$rc csv_files=$n" | tee -a /results/rocprof-canary.txt
  if [ "$rc" = 0 ] && [ "$n" -ge 1 ]; then PROF_PIDSPEC="$spec"; return 0; fi
  return 1
}
: > /results/rocprof-canary.txt
if [ -n "$RPROF" ]; then
  canary_try "-%p" || canary_try "" || echo "WARN: rocprofv3 canary failed"
fi
echo "PROF_PIDSPEC='$PROF_PIDSPEC'" | tee -a /results/rocprof-canary.txt
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=IMAGE)
    ap.add_argument("--mode", default="decode", choices=["decode", "prefill", "mix"])
    ap.add_argument("--gap", default="12")
    ap.add_argument("--microbench-tps", default="1 2")
    a = ap.parse_args()
    if a.mode == "decode":
        forms, run_arm = FORMS_DECODE, RUN_ARM_DECODE
    elif a.mode == "prefill":
        forms, run_arm = FORMS_PREFILL, RUN_ARM_PREFILL
    else:
        forms, run_arm = "", RUN_ARM_MIX
    out = (
        TEMPLATE
        .replace("@@IMAGE@@", a.image)
        .replace("@@AIPERF@@", AIPERF)
        .replace("@@SERVE_ARGS@@", SERVE_ARGS)
        .replace("@@MICROBENCH_TPS@@", a.microbench_tps)
        .replace("@@GAP@@", a.gap)
        .replace("@@MODE@@", a.mode)
        .replace("@@IDENTITY@@", IDENTITY)
        .replace("@@RUN_ARM@@", run_arm.replace("{forms}", forms.replace(
            "{common}", AIPERF_COMMON)))
        .replace("@@PROFILE_CLIENT@@", (HERE / "profile_client.py").read_text().rstrip("\n"))
        .replace("@@OP_MICROBENCH@@", (HERE / "w4a8_op_microbench.py").read_text().rstrip("\n"))
    )
    assert "@@" not in out, "unsubstituted placeholder left in the rendered session"
    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
