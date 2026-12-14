#!/usr/bin/env python3
"""Render the validation session TOML for the Qwen4-35B-A3B W4A8 release.

One session, one arm (W4A8), image `justai127`, TP=2 on 2 MI210 — the release's
own arm — for the c=1 DECODE fp32/wrapper accounting (research/w4a8-fuse-casts/):

  1. an UNPROFILED serve: greedy battery (coherence) + aiperf F1 (c=1 tok/s and
     ITL, the baseline the fusion must move) + F2a (c=8, the arm behaves as the
     release). F3 (isl 131k prefill) is DROPPED here: it cannot inform a c=1
     decode accounting and costs ~200 s of GPU time.
  2. a serve started UNDER `rocprofv3 --kernel-trace` (csv + rocpd where the
     image supports it), driven by this tree's `profile_client.py`, whose phase
     list adds **A2**: same c=1 decode but isl 64 / osl 256, so its segment is
     DECODE time (the F1-shape phase's three isl-1024 prefills would otherwise be
     charged to its decode steps). Phases WARMUP / A (F1 shape) / A2
     (accounting) / B (c=8), cut from the tail at every 12 s gap.
  3. a census of the trace by kernel NAME and per phase (`kernel_census.py`),
     which reports calls AND total_us per kernel per segment. That is the input
     of `analyze/account_c1.py`: per-step microseconds per kernel family, plus
     every kernel firing exactly 40x/step (one per MoE layer) named whatever it
     is, so a wrapper kernel cannot hide behind an unrecognised torch symbol.

The payloads are carried as xz+base64 and DECOMPRESSED on the way out (the
campaign's own recorded trap: a payload written without its decompression step
starts with 0xfd and every section after it dies on SyntaxError), then parsed
with ast before anything runs.

Usage: make_session.py > gpu-test/sessions/<name>.toml
"""

from __future__ import annotations

import base64
import lzma
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PAYLOAD = HERE / "payload"

IMAGE = (
    "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:"
    "v0.31.1rc0-42b3d6bea7-justai127@"
    "sha256:b82e22547031546555d39397948b29b725f4ab9f17143a3646576384ad4f265c"
)

SERVE_FLAGS = """\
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


def payload(name: str) -> str:
    raw = (PAYLOAD / name).read_bytes()
    return base64.b64encode(lzma.compress(raw, preset=6)).decode()


SCRIPT = r'''
set -uo pipefail
mkdir -p /work /results
MODEL="/srv/models/Qwen4-35B-A3B-W4A8"
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent — /srv/models not mounted"; exit 1; }
echo "MODEL=$MODEL"
echo "RELEASE_ENV: HSA_ENABLE_IPC_MODE_LEGACY=$HSA_ENABLE_IPC_MODE_LEGACY VLLM_ROCM_DENSE_GEMM_PATH_N=$VLLM_ROCM_DENSE_GEMM_PATH_N VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=$VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION VLLM_W4A8_WEIGHT_LAYOUT=${VLLM_W4A8_WEIGHT_LAYOUT:-<default v5>}"

echo "=== identity ==="
python3 -c 'import torch; print("device_count", torch.cuda.device_count()); [print(i, torch.cuda.get_device_properties(i).name, getattr(torch.cuda.get_device_properties(i),"gcnArchName","?"), round(torch.cuda.get_device_properties(i).total_memory/2**30,1), "GiB") for i in range(torch.cuda.device_count())]'
python3 - <<'IDEOF'
import importlib.metadata as m
import json

import torch
import vllm
import vllm._custom_ops as _cops  # loads libvllm_rocm_C

print("vllm", vllm.__version__)
print("dist vllm", m.version("vllm"), "| torch", torch.__version__)
print("ROCm:", getattr(torch.version, "hip", "?"))
try:
    print("SEAM_OP_REGISTERED:", torch.ops._rocm_C.moe_w4a8_moe_gfx90a)
    print("SEAM_OP_WRAPPER:", _cops.moe_w4a8_moe_gfx90a)
except AttributeError as e:
    print("SEAM_OP_MISSING:", e)
for name in ("dense_gemm_bf16_gfx90a", "dense_gemm_bf16_gfx90a_stats"):
    print(f"OP {name}:", getattr(torch.ops._rocm_C, name, "MISSING"))
from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import w4a8_weight_layout
print("w4a8_weight_layout() =", w4a8_weight_layout())
import vllm.envs as _ev  # module-level __getattr__ (envs.py:2741)
print("env VLLM_ROCM_DENSE_GEMM_PATH_N =", _ev.VLLM_ROCM_DENSE_GEMM_PATH_N)
print("env VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION =", _ev.VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION)
cfg = json.load(open("/srv/models/Qwen4-35B-A3B-W4A8/config.json"))
qc = cfg.get("quantization_config", {})
print("checkpoint w4a8_weight_layout field =", qc.get("w4a8_weight_layout", "<absent = v1>"))
print("checkpoint quant_method =", qc.get("quant_method"), "format", qc.get("format"))
IDEOF
du -sh "$MODEL" 2>/dev/null; df -h /dev/shm | tail -1

# ------------------------------------------------------------------ tools
mk_payload() {  # mk_payload <dest> <base64-xz>
  local dest="$1" data="$2"
  printf '%s' "$data" | base64 -d | xz -dc > "$dest" || { echo "FATAL: payload $dest did not decompress"; exit 1; }
}
mk_payload /work/profile_client.py '__PROFILE_CLIENT__'
mk_payload /work/kernel_census.py '__KERNEL_CENSUS__'
python3 -c "import ast; [ast.parse(open(p).read()) for p in ('/work/profile_client.py','/work/kernel_census.py')]" && echo "INLINED_TOOLS_OK"

echo "=== rocprofv3 discovery ==="
RPROF="$(command -v rocprofv3 || true)"
[ -z "$RPROF" ] && RPROF="$(ls /usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/bin/rocprofv3 2>/dev/null || true)"
echo "ROCPROF=$RPROF"
"$RPROF" --version > /results/rocprof-version.txt 2>&1 || true
cat /results/rocprof-version.txt | head -5
"$RPROF" --help > /results/rocprof-help.txt 2>&1 || true
grep -nE "output-file|output-format|kernel-trace|--pid|%p" /results/rocprof-help.txt | head -20 || true

# A 5 s canary decides the exact invocation BEFORE a 5-minute model load is spent
# on it: which output formats this image's rocprofv3 accepts, and whether the
# %p output specifier names the TP ranks apart or collides.
: > /results/rocprof-canary.txt
fmt_probe() {  # fmt_probe <-f args...>
  local tag="$1"; shift
  local outdir="/tmp/fmt-$tag"
  rm -rf "$outdir"; mkdir -p "$outdir"
  "$RPROF" --kernel-trace "$@" -d "$outdir" -o "c-$tag" -- python3 -c '
import torch
a = torch.randn(128, 128, device="cuda")
b = a @ a
torch.cuda.synchronize()
print("CANARY_OUT", float(b.sum()))' > "/tmp/fmt-$tag.log" 2>&1
  local rc=$?
  local n; n=$(ls "$outdir" | wc -l)
  echo "FMT tag=$tag args='$*' rc=$rc files=$n $(ls "$outdir" | tr '\n' ' ')" | tee -a /results/rocprof-canary.txt
  [ "$rc" = 0 ] && [ "$n" -ge 1 ]
}
PROF_FMT="-f csv"
if [ -n "$RPROF" ]; then
  fmt_probe rocpd -f rocpd && fmt_probe both -f csv rocpd && PROF_FMT="-f csv rocpd" || true
  grep -q "tag=both" /results/rocprof-canary.txt || { grep -q "tag=rocpd" /results/rocprof-canary.txt && PROF_FMT="-f rocpd" || PROF_FMT="-f csv"; }
fi
echo "PROF_FMT='$PROF_FMT'" | tee -a /results/rocprof-canary.txt

PROF_PIDSPEC=""
pid_probe() {  # pid_probe <spec>
  local spec="$1"
  # ⚠ a second statement: with `set -u`, `local a="$1" b="…$a"` expands $a
  # while it is already local-and-unset, and the shell dies on the binding.
  local outdir="/tmp/canary$spec"
  rm -rf "$outdir"; mkdir -p "$outdir"
  "$RPROF" --kernel-trace -f csv -d "$outdir" -o "c$spec" -- python3 -c '
import torch
a = torch.randn(64, 64, device="cuda")
b = a @ a
torch.cuda.synchronize()
print("OK", float(b.sum()))' > "/tmp/canary$spec.log" 2>&1
  local rc=$? n; n=$(ls "$outdir"/*.csv 2>/dev/null | wc -l)
  echo "CANARY spec='$spec' rc=$rc csv_files=$n" | tee -a /results/rocprof-canary.txt
  [ "$rc" = 0 ] && [ "$n" -ge 1 ]
}
if [ -n "$RPROF" ]; then
  pid_probe "-%p" || pid_probe "" || echo "FATAL: rocprofv3 canary failed"
fi
echo "PROF_PIDSPEC='$PROF_PIDSPEC'" | tee -a /results/rocprof-canary.txt
[ -n "$RPROF" ] || echo "FATAL: rocprofv3 absent — no trace, the gate cannot pass"

# ---------------------------------------------------------------- aiperf
echo "=== aiperf client (aiperf==0.14.0) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install aiperf==0.14.0 >> /results/aiperf-install.log 2>&1
echo "AIPERF_INSTALL_RC=$?"
/work/av/bin/aiperf --version || echo "AIPERF_UNAVAILABLE (the rocprofv3 gate does not depend on it)"

echo "=== clocks at session start (lock sidecar acked above) ==="
rocm-smi --showclocks 2>&1 | grep -E "GPU\[|sclk|mclk" | head -20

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
v = [int(m) for m in re.findall(r"VRAM Total Used Memory \(B\): (\d+)", sys.stdin.read())]
sys.exit(0 if v and max(v) < 2 * 2**30 else 1)'
}

set -m   # background jobs get their own process group -> kill -TERM -PID works

stop_serve() {
  # SIGTERM to the whole group: rocprofv3 flushes its trace on the way out, and a
  # bare SIGKILL would truncate it.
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
  rocm-smi --showmeminfo vram | tail -8
  return 1
}

wait_health() {
  ok=0
  for i in $(seq 1 900); do
    if curl -sf http://127.0.0.1:8123/health >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "SERVE_DIED_EARLY"; break; fi
    sleep 2
  done
  echo "SERVE_HEALTH_OK=$ok"
  [ "$ok" = 1 ] || { echo "FATAL: serve never healthy"; tail -60 "$LOG"; return 1; }
  echo "--- engine config / KV cache ---"
  grep -nE "GPU KV cache size|Maximum concurrency|Memory after warmup|Performance mode set to" "$LOG" | cut -c1-260
  echo "--- MoE backend chosen ---"
  grep -nE "Gfx90aW4A8Int8Experts|TritonExperts|MoE backend|moe-backend" "$LOG" | cut -c1-220 | head -6
  echo "--- dense path N dispatch lines (count is the per-rank proof of routing) ---"
  grep -c "dense GEMM path N ACTIVE" "$LOG" || true
  grep -m3 "dense GEMM path N ACTIVE" "$LOG" | cut -c1-200
  echo "--- serve.log lines: $(wc -l < "$LOG") ---"
}

start_serve() {   # start_serve <mode> <profile?>
  local prof="$1"
  LOG="/results/serve-w4a8-${prof:-plain}.log"
  echo "=== vllm serve w4a8 profile=${prof:-no} (log $LOG) ==="
  if [ -n "$prof" ]; then
    mkdir -p "/results/prof-w4a8"
    "$RPROF" --kernel-trace $PROF_FMT -d "/results/prof-w4a8" \
      -o "serve-w4a8$PROF_PIDSPEC" -- \
      vllm serve "$MODEL" __SERVE_FLAGS__ > "$LOG" 2>&1 &
  else
    vllm serve "$MODEL" __SERVE_FLAGS__ > "$LOG" 2>&1 &
  fi
  SERVE_PID=$!
  echo "SERVE_PID=$SERVE_PID"
  wait_health || return 1
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > "/results/clocks-${prof:-plain}-loaded.txt" 2>&1
}

greedy_battery() {
  echo "=== greedy battery (temperature 0, 64 tokens, coherent text expected) ==="
  python3 - <<'GREOF' 2>&1 | tee /results/greedy.txt
import json
import urllib.request

PROMPTS = [
    "What is 17 * 23? Answer with the number only, then one short sentence.",
    "Name the capital of France, then of Japan, one per line.",
    "Write a Python one-liner that reverses a string s.",
    "Complete the sentence: The three primary colours are",
    "List the first five prime numbers, comma separated.",
    "Explain in one sentence why the sky is blue.",
    "Translate to French: 'The cat is sleeping on the warm roof.'",
    "Write one sentence about the ocean.",
]
out = []
for p in PROMPTS:
    body = json.dumps({"model": "qwen4-speed", "prompt": p, "temperature": 0.0,
                       "max_tokens": 64}).encode()
    req = urllib.request.Request("http://127.0.0.1:8123/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    txt = r["choices"][0]["text"]
    out.append({"prompt": p, "completion": txt,
                "usage": r.get("usage"), "finish_reason": r["choices"][0].get("finish_reason")})
    print(f"--- {p}\n{txt!r}\n")
json.dump(out, open("/results/greedy.json", "w"), indent=1)
print("WROTE /results/greedy.json", sum(1 for o in out if o["completion"].strip()), "of", len(out), "non-empty")
GREOF
  echo "GREEDY_RC=$?"
}

forms() {
  echo "=== F1 single stream (c=1, isl 1024, osl 256) [no profiler] ==="
  timeout -k 30 1800 /work/av/bin/aiperf profile __AIPERF_COMMON__ \
    --concurrency 1 --request-count 4 --isl 1024 --osl 256 --warmup-request-count 2 \
    --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \
    --output-artifact-dir "/results/aiperf-w4a8-f1-c1" > "/results/aiperf-w4a8-f1-c1.log" 2>&1
  echo "F1_RC=$?"
  echo "=== F2a concurrent (c=8, isl 1024, osl 128) [no profiler] ==="
  timeout -k 30 1800 /work/av/bin/aiperf profile __AIPERF_COMMON__ \
    --concurrency 8 --request-count 16 --isl 1024 --osl 128 --warmup-request-count 8 \
    --shared-system-prompt-length 256 --extra-inputs min_tokens:128 \
    --output-artifact-dir "/results/aiperf-w4a8-f2-c8" > "/results/aiperf-w4a8-f2-c8.log" 2>&1
  echo "F2a_RC=$?"
  # F3 (isl 131072 prefill) is NOT run here: this session is the c=1 DECODE
  # accounting, and a 131k prefill costs ~200 s of GPU time it cannot inform.
}

# ---- 1. unprofiled reference: coherence + numbers
start_serve "" || exit 1
greedy_battery
forms
stop_serve || exit 1

# ---- 2. the traced serve (THE GATE)
[ -n "$RPROF" ] || { echo "FATAL: no rocprofv3 — the deployment gate cannot pass"; exit 1; }
start_serve prof || exit 1
echo "=== PHASED LOAD under rocprofv3 $(echo $PROF_FMT) ==="
PROFILE_GAP_S=12 timeout -k 30 3600 python3 /work/profile_client.py --mode decode \
  --tag w4a8 2>&1 | tee /results/client-w4a8.log
echo "CLIENT_RC=$?"
echo "--- trace files before shutdown ---"
ls -la /results/prof-w4a8 || true
stop_serve || exit 1
echo "--- trace files after shutdown ---"
ls -la /results/prof-w4a8 || true
for f in $(find /results/prof-w4a8 -name '*.csv'); do echo "TRACE $f lines=$(wc -l < "$f")"; done
du -sh /results/prof-w4a8 2>/dev/null

# ---- 3. the census (kernel names, per phase)
echo "=== kernel census (the deployment gate) ==="
python3 /work/kernel_census.py /results/prof-w4a8 --gap 10 --out /results --segment-csv 1 2>&1 | tee /results/census.txt
echo "CENSUS_RC=$?"

rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-after.txt 2>&1
kill "$SAMPLER" 2>/dev/null

echo "=== SUMMARY (unprofiled aiperf forms) ==="
python3 - <<'SUMEOF'
import glob
import json
import os

FIELDS = [("output_token_throughput", "out_tok/s"),
          ("output_token_throughput_per_user", "tok/s/user"),
          ("inter_token_latency", "ITL_ms"),
          ("time_to_first_token", "TTFT_ms"),
          ("input_sequence_length", "ISL"),
          ("output_sequence_length", "OSL")]
for d in sorted(glob.glob("/results/aiperf-w4a8-f*")):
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
echo "=== session files ==="
ls -la /results
exit 0
'''


def main() -> int:
    body = (
        SCRIPT.replace("__PROFILE_CLIENT__", payload("profile_client.py"))
        .replace("__KERNEL_CENSUS__", payload("kernel_census.py"))
        .replace("__SERVE_FLAGS__", SERVE_FLAGS)
        .replace("__AIPERF_COMMON__", AIPERF_COMMON)
    )
    header = f"""\
# Qwen4-35B-A3B **W4A8** — the c=1 DECODE fp32/wrapper accounting session
# (research/w4a8-fuse-casts/). The question is not "is the release good" (that
# gate already ran): it is WHERE the fp32 sits on the decode path, what each
# piece costs per step, and what removing the two bf16<->fp32 casts per MoE layer
# would return.
#
# Arm = the LIVE deployment, byte for byte: image justai127, checkpoint
# /srv/models/Qwen4-35B-A3B-W4A8, TP=2 on 2x MI210, the approved serving flag
# set, and the SAME five env vars the live Deployment carries (read from
# `kubectl -n vllm get deploy qwen4-35b-a3b-w4a8-kserve`). Two variables listed
# in the campaign brief are deliberately ABSENT: `VLLM_USE_V2_MODEL_RUNNER` was
# removed upstream (this tree reads it nowhere — REBASE-PREP-REPORT.md:382) and
# `VLLM_MEMORY_PROFILER_ESTIMATE_CUDGRAPHS` is not in vllm/envs.py, so both would
# be silent no-ops that make the arm LOOK different from the one 87.9 tok/s was
# measured on.
#
# The measured surface is the in-pod engine on http://127.0.0.1:8123.
#
# Measured surface: http://127.0.0.1:8123 INSIDE the pod (the pod's own engine).
# lock_clocks=true: a kernel table is not readable otherwise.
owner = "aviallon"
gpus = 2
lock_clocks = true
image = "{IMAGE}"
active_deadline_seconds = 7200
results = true
cpu = "30"   # the clock-lock sidecar adds ~50m; the queue quota is 32 in total
memory = "120Gi"
shm_size = "16Gi"
# keep the Job readable after it finishes: a session that dies early must not
# disappear before its log was pulled
ttl_seconds_after_finished = 86400

# The stock session renderer has no way to reach the node's model store (the
# campaign's kernel sessions used synthetic weights); this one must read the real
# 77 GB checkpoint.
host_mounts = [
  {{ path = "/srv/models", mount_path = "/srv/models", read_only = true }},
]

script = '''
{body.rstrip()}
'''

# The release's env, byte for byte: the three of the approved set plus the two
# kernel switches the release turns ON. Nothing else — an extra variable would
# make this a different arm than the one the chart describes.
# ⚠ LAST in the file on purpose: in TOML every key after a table header belongs
# to that table (a `script` written below `[env]` becomes `env.script`).
[env]
HSA_ENABLE_IPC_MODE_LEGACY = "0"
VLLM_WORKER_MULTIPROC_METHOD = "spawn"
PYTHONDONTWRITEBYTECODE = "1"
VLLM_ROCM_DENSE_GEMM_PATH_N = "1"
VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION = "1"
"""
    sys.stdout.write(header)
    return 0


if __name__ == "__main__":
    sys.exit(main())
