#!/usr/bin/env python3
"""Render the Qwen4-35B-A3B A/B speed session TOML (BF16 vs W4A8-int4).

One session runs BOTH arms sequentially, each with the two approved
`--performance-mode` phases, so the A/B cannot straddle two sessions with
different conditions and one session stays in reserve.

The serve flag set is the operator-approved one and is spelled out in SERVE_ARGS
below, flag by flag, with what is deliberately NOT passed. It is identical for
both arms except the tensor-parallel size: `--tp-bf16` / `--tp-w4a8` default to 2
(the original both-arms-TP=2 A/B); the W4A8-vs-BF16 comparison that asks whether
the quantised checkpoint serves on ONE card renders `--tp-w4a8 1 --tp-bf16 2`.

Usage: make_ab_session.py [--image IMG] [--tp-bf16 N] [--tp-w4a8 N] > session.toml
"""

from __future__ import annotations

import argparse
import sys

IMAGE = (
    "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.31.1rc0-05ebd35c43-justai121@"
    "sha256:649411d4e0de241baa44275be6bcfaa536d1d668ef5a33bb1730839918f9f9bf"
)

# aiperf pinned: the recipes in ~/Programing/Pro/aiperf-venv were written against
# this version, and a floating install would make the two arms non-comparable.
AIPERF = "aiperf==0.14.0"

# Operator-approved serve flag set, identical for both arms. Deliberately NOT
# passed: --max-model-len (auto, from the checkpoint's max_position_embeddings
# 1048576), --enforce-eager (disallowed), --quantization (from the checkpoint),
# --moe-backend (auto), --kv-cache-dtype (separate future item).
SERVE_ARGS = """\
  --trust-remote-code \\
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

TEMPLATE = """\
# Qwen4-35B-A3B A/B speed session: BF16 vs W4A8-int4 on the FINAL seam-merged
# wheel (05ebd35c43), TP=2 on 2x MI210 (gfx90a).
#
# One session, both arms, so the A/B shares one machine state and one day; each
# arm runs the two approved performance-mode phases (interactivity for F1/F2,
# throughput for F3), which needs a server restart between them.
#
# Measured surface: http://127.0.0.1:8123 INSIDE the pod (client and server in
# the same pod). This is NOT the public API and not the ingress path.
#
# lock_clocks=false: clocks are not lockable in-session, so rocm-smi snapshots
# are taken before/after each arm plus a 5 s sampler for the whole run.
owner = "aviallon"
gpus = 2
lock_clocks = false
image = "{image}"
active_deadline_seconds = 7200
results = true
cpu = "32"
memory = "120Gi"
shm_size = "16Gi"

script = '''
set -uo pipefail
mkdir -p /work /results
BF16="/srv/models/Qwen4-35B-A3B"
W4A8="/srv/models/Qwen4-35B-A3B-W4A8"
# F3 length: the approved protocol asks for ~70 % of the effective context. With
# max-model-len auto at 1,048,576 that is 734,003 tokens; the session falls back
# to {f3_fallback_isl} tokens if that form fails, and the fallback is then used by
# BOTH arms so the A/B stays comparable.
F3_LEN={f3_isl}
F3_REQ={f3_requests}
F3_FALLBACK_LEN={f3_fallback_isl}
F3_FALLBACK_REQ={f3_fallback_requests}
for M in "$BF16" "$W4A8"; do
  [ -f "$M/config.json" ] || { echo "FATAL: $M/config.json absent — /srv/models not mounted (patch_models_mount.py skipped?)"; exit 1; }
done

echo "=== identity (FINAL seam-merged wheel 05ebd35c43) ==="
python3 -c 'import torch; print("device_count", torch.cuda.device_count()); [print(i, torch.cuda.get_device_properties(i).name, getattr(torch.cuda.get_device_properties(i),"gcnArchName","?"), round(torch.cuda.get_device_properties(i).total_memory/2**30,1), "GiB") for i in range(torch.cuda.device_count())]'
python3 - <<'IDEOF'
import importlib.metadata as m

import torch
import vllm
from vllm.platforms import current_platform
from vllm.platforms.rocm import on_gfx90a

print("vllm", vllm.__version__)
print("dist:", "vllm", m.version("vllm"), "| orjson", m.version("orjson"))
print("platform", current_platform.device_name, "is_rocm", current_platform.is_rocm(),
      "on_gfx90a", on_gfx90a())
print("SEAM_OP_REGISTERED:", torch.ops._rocm_C.moe_w4a8_moe_gfx90a)
IDEOF
echo "--- checkpoints ---"
du -sh "$BF16" "$W4A8"
echo "--- tokenizer byte identity across arms ---"
sha256sum "$BF16"/tokenizer_config.json "$BF16"/tokenization_qwen4.py "$BF16"/tiktoken.model "$BF16"/generation_config.json
sha256sum "$W4A8"/tokenizer_config.json "$W4A8"/tokenization_qwen4.py "$W4A8"/tiktoken.model "$W4A8"/generation_config.json
echo "--- max_position_embeddings (max-model-len is auto) ---"
python3 -c 'import json; [print(p, json.load(open(p+"/config.json")).get("text_config", json.load(open(p+"/config.json"))).get("max_position_embeddings")) for p in ("/srv/models/Qwen4-35B-A3B","/srv/models/Qwen4-35B-A3B-W4A8")]'
df -h /dev/shm | tail -1

echo "=== aiter / softmax top-k route (prep image vs the merge's gfx90a guard) ==="
env | grep -iE "aiter|VLLM_ROCM" | sort || echo "(no aiter/rocm env set)"
python3 - <<'AIEOF'
import os

from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    dispatch_topk_softmax_func,
)

use = rocm_aiter_ops.is_fused_moe_enabled()
print("VLLM_ROCM_USE_AITER =", os.environ.get("VLLM_ROCM_USE_AITER"))
print("is_fused_moe_enabled =", use)
print("is_topk_gating_enabled =", rocm_aiter_ops.is_topk_gating_enabled())
fn = dispatch_topk_softmax_func(use_rocm_aiter=use)
print("SOFTMAX_TOPK_ROUTE =", getattr(fn, "__module__", "?"),
      getattr(fn, "__qualname__", fn))
AIEOF

echo "=== engram default (must stay cpu_offload=True in both arms) ==="
python3 - <<'ENEOF'
from vllm.config.engram import EngramConfig

c = EngramConfig()
print("EngramConfig.cpu_offload =", c.cpu_offload, "| disk_offload =", c.disk_offload)
ENEOF

echo "=== aiperf client ({aiperf}) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install {aiperf} >> /results/aiperf-install.log 2>&1
echo "AIPERF_INSTALL_RC=$?"
tail -2 /results/aiperf-install.log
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

# far-coop lesson: the nightly's HSA_ENABLE_IPC_MODE_LEGACY=1 breaks
# hipIpcGetMemHandle on ROCm 10 / gfx90a, and TP=2 needs IPC.
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1
# Approved env. VLLM_USE_V2_MODEL_RUNNER=1 is redundant on this wheel (Model
# Runner V1 was removed) and logs a warning saying so — kept so the intent is on
# the record, see SPEED-REPORT.md.
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
unset VLLM_LOGGING_LEVEL

vram_released() {
  rocm-smi --showmeminfo vram 2>/dev/null | python3 -c '
import re, sys
v = [int(m) for m in re.findall(r"VRAM Total Used Memory \\(B\\): (\\d+)", sys.stdin.read())]
sys.exit(0 if v and max(v) < 2 * 2**30 else 1)'
}

stop_serve() {
  kill "$SERVE_PID" 2>/dev/null
  for i in $(seq 1 120); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 1; done
  kill -9 "$SERVE_PID" 2>/dev/null
  wait "$SERVE_PID" 2>/dev/null
  for i in $(seq 1 120); do
    if vram_released; then echo "VRAM_RELEASED_AFTER=${i}0s"; return 0; fi
    sleep 10
  done
  echo "FATAL: VRAM not released after 20 min — not starting another engine on top"
  rocm-smi --showmeminfo vram | tail -8
  return 1
}

start_serve() {
  local model="$1" arm="$2" mode="$3" tp="$4"
  echo "=== vllm serve arm=$arm mode=$mode tensor_parallel_size=$tp ==="
  echo "SERVE_ARGS {serve_args} --tensor-parallel-size $tp --performance-mode $mode"
  # shellcheck disable=SC2086
  vllm serve "$model" {serve_args} --tensor-parallel-size "$tp" --performance-mode "$mode" \\
    > "/results/serve-$arm-$mode.log" 2>&1 &
  SERVE_PID=$!
  ok=0
  for i in $(seq 1 450); do
    if curl -sf http://127.0.0.1:8123/health >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "SERVE_DIED_EARLY (see /results/serve-$arm-$mode.log)"; break; fi
    sleep 2
  done
  echo "SERVE_HEALTH_OK=$ok"
  local log="/results/serve-$arm-$mode.log"
  if [ "$ok" != 1 ]; then
    # A failed load is a FINDING, not a reason to lose the other arm of the
    # session: record everything about it and let the caller move on.
    echo "ARM_SERVE_FAILED arm=$arm mode=$mode tp=$tp (full log kept: $log)"
    echo "--- load-failure / OOM markers ---"
    grep -nEi "out of memory|OutOfMemory|HIP error|RuntimeError|ValueError|not enough|GiB|Traceback" "$log" | tail -40 | cut -c1-300
    echo "--- last 60 lines of $log ---"
    tail -60 "$log"
    echo "--- serve log line count: $(wc -l < "$log") ---"
    kill "$SERVE_PID" 2>/dev/null
    wait "$SERVE_PID" 2>/dev/null
    rocm-smi --showmeminfo vram | tail -8
    return 1
  fi
  echo "--- engine config / max_model_len / KV cache (from $log) ---"
  grep -nE "Initializing a V1 LLM engine|GPU KV cache size|Maximum concurrency|Memory after warmup|Performance mode set to" "$log" | cut -c1-300
  echo "--- engram offload (must be cpu_offload=True) ---"
  grep -nE "Resolved Engram configuration" "$log" | cut -c1-300
  echo "--- MoE dispatch ---"
  grep -nE "Gfx90aW4A8Int8Experts|TritonExperts|MoE backend|moe  " "$log" | cut -c1-220 | head -5
  echo "--- cudagraph / model runner / env findings ---"
  grep -nE "Cudagraph|cudagraph_mode|VLLM_USE_V2_MODEL_RUNNER|Model Runner|redundant" "$log" | cut -c1-220 | head -8
  echo "--- serve.log line count: $(wc -l < "$log") ---"
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > "/results/clocks-$arm-$mode-loaded.txt" 2>&1
}

smoke() {
  echo "=== smoke: one greedy completion through /v1/completions ==="
  python3 - <<'SRVEOF'
import json
import urllib.request

body = json.dumps({
    "model": "qwen4-speed", "prompt": "The capital of France is",
    "temperature": 0.0, "max_tokens": 32,
}).encode()
req = urllib.request.Request("http://127.0.0.1:8123/v1/completions", data=body,
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=600) as r:
    d = json.load(r)
t = d["choices"][0]["text"]
print("SMOKE_GENERATED:", t)
print("SMOKE_OK" if t.strip() else "SMOKE_EMPTY")
SRVEOF
  echo "SMOKE_RC=$?"
}

{f3_fn}
run_arm() {
  ARM="$1"; MODEL="$2"; TP="$3"
  echo "########## ARM $ARM ($MODEL, tensor_parallel_size=$TP) ##########"
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > "/results/clocks-$ARM-before.txt" 2>&1
  cat "/results/clocks-$ARM-before.txt"

  if [ -n "{have_f12}" ]; then
    if start_serve "$MODEL" "$ARM" interactivity "$TP"; then
      smoke
{forms_f12}
      stop_serve || return 1
    else
      echo "ARM_INTERACTIVITY_SKIPPED arm=$ARM"
    fi
  fi

  if [ -n "{have_f3}" ]; then
    if start_serve "$MODEL" "$ARM" throughput "$TP"; then
      smoke
{forms_f3}
      stop_serve || return 1
    else
      echo "ARM_THROUGHPUT_SKIPPED arm=$ARM"
    fi
  fi

  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > "/results/clocks-$ARM-after.txt" 2>&1
  echo "########## END ARM $ARM ##########"
}

# BF16 (the reference) first: a failed load on the other arm cannot then cost
# the session its reference numbers.
run_arm bf16 "$BF16" {tp_bf16}
run_arm w4a8 "$W4A8" {tp_w4a8}

echo "=== SUMMARY (parsed from each form's aiperf JSON export) ==="
python3 - <<'SUMEOF'
import glob
import json
import os

FIELDS = [
    ("output_token_throughput", "out_tok/s"),
    ("output_token_throughput_per_user", "tok/s/user"),
    ("inter_token_latency", "ITL_ms"),
    ("time_to_first_token", "TTFT_ms"),
    ("request_latency", "req_ms"),
    ("input_sequence_length", "ISL"),
    ("output_sequence_length", "OSL"),
    ("request_error_rate", "err_%"),
    ("benchmark_duration", "dur_s"),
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
        if not isinstance(v, dict):
            continue
        print(f"    {label:>22} avg={v.get('avg')} p50={v.get('p50')} p99={v.get('p99')}")
SUMEOF

kill "$SAMPLER" 2>/dev/null
echo "=== session files ==="
ls -la /results
exit 0
'''"""

# F1 single stream + F2 concurrent, run under --performance-mode interactivity.
FORMS_F12 = """
  echo "=== F1 single stream (c=1, isl 1024, osl 512) ==="
  timeout -k 10 2400 /work/av/bin/aiperf profile \\
  {common} \\
    --concurrency 1 --request-count 8 --isl 1024 --osl 512 --warmup-request-count 2 \\
    --shared-system-prompt-length 256 --extra-inputs min_tokens:512 \\
    --output-artifact-dir "/results/aiperf-$ARM-f1-c1" > "/results/aiperf-$ARM-f1-c1.log" 2>&1
  echo "F1_RC=$?"

  echo "=== F2a concurrent (c=8, isl 1024, osl 256) ==="
  timeout -k 10 2400 /work/av/bin/aiperf profile \\
  {common} \\
    --concurrency 8 --request-count 32 --isl 1024 --osl 256 --warmup-request-count 8 \\
    --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \\
    --output-artifact-dir "/results/aiperf-$ARM-f2-c8" > "/results/aiperf-$ARM-f2-c8.log" 2>&1
  echo "F2a_RC=$?"

  echo "=== F2b concurrent (c=32, isl 1024, osl 256) ==="
  timeout -k 10 3000 /work/av/bin/aiperf profile \\
  {common} \\
    --concurrency 32 --request-count 128 --isl 1024 --osl 256 --warmup-request-count 32 \\
    --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \\
    --output-artifact-dir "/results/aiperf-$ARM-f2-c32" > "/results/aiperf-$ARM-f2-c32.log" 2>&1
  echo "F2b_RC=$?"
"""

# F3 prefill, run under --performance-mode throughput. 131072 tokens is 12.5 % of
# the checkpoint's 1,048,576 configured length: 70 % of it (734k tokens) needs
# ~35 GiB of KV for a single sequence at the measured 48.5 KB/token, which
# exceeds the whole BF16 KV pool. No shared prefix, no warmup => cold prefill.
F3_FN = """
run_f3() {
  echo "=== F3 prefill (c=1, isl $F3_LEN, osl 32, cold, unique prompts) ==="
  timeout -k 10 3600 /work/av/bin/aiperf profile \\
  {common} \\
    --concurrency 1 --request-count "$F3_REQ" --isl "$F3_LEN" --isl-stddev 0 --osl 32 \\
    --extra-inputs min_tokens:32 \\
    --output-artifact-dir "/results/aiperf-$ARM-f3-isl$F3_LEN" \\
    > "/results/aiperf-$ARM-f3-isl$F3_LEN.log" 2>&1
  F3_RC=$?
  echo "F3_RC=$F3_RC"
  echo "F3_LEN_USED=$F3_LEN"
}
"""

# Called per arm; a failed long form is retried once at the fallback length and
# that length then sticks for the second arm, so the A/B stays comparable.
FORMS_F3 = """
  run_f3
  if [ "$F3_RC" != 0 ] && [ "$F3_FALLBACK_LEN" != 0 ] && [ "$F3_LEN" != "$F3_FALLBACK_LEN" ]; then
    echo "F3 FAILED at isl $F3_LEN; falling back to isl $F3_FALLBACK_LEN for BOTH arms"
    echo "--- last 40 lines of the failed form ---"
    tail -40 "/results/aiperf-$ARM-f3-isl$F3_LEN.log"
    F3_LEN="$F3_FALLBACK_LEN"
    F3_REQ="$F3_FALLBACK_REQ"
    run_f3
  fi
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=IMAGE)
    ap.add_argument("--forms", default="both", choices=["both", "f12", "f3"])
    ap.add_argument("--tp-bf16", default=2, type=int)
    ap.add_argument("--tp-w4a8", default=2, type=int)
    ap.add_argument("--f3-isl", default=131072, type=int)
    ap.add_argument("--f3-requests", default=4, type=int)
    ap.add_argument("--f3-fallback-isl", default=0, type=int)
    ap.add_argument("--f3-fallback-requests", default=4, type=int)
    a = ap.parse_args()
    forms_f12 = FORMS_F12.replace("{common}", AIPERF_COMMON) if a.forms != "f3" else ""
    forms_f3 = FORMS_F3.replace("{common}", AIPERF_COMMON) if a.forms != "f12" else ""
    out = (
        TEMPLATE.replace("{image}", a.image)
        .replace("{aiperf}", AIPERF)
        .replace("{serve_args}", SERVE_ARGS)
        .replace("{forms_f12}", forms_f12)
        .replace("{forms_f3}", forms_f3)
        .replace("{f3_fn}", F3_FN.replace("{common}", AIPERF_COMMON))
        .replace("{have_f12}", "1" if a.forms != "f3" else "")
        .replace("{have_f3}", "1" if a.forms != "f12" else "")
        .replace("{tp_bf16}", str(a.tp_bf16))
        .replace("{tp_w4a8}", str(a.tp_w4a8))
        .replace("{f3_isl}", str(a.f3_isl))
        .replace("{f3_requests}", str(a.f3_requests))
        .replace("{f3_fallback_isl}", str(a.f3_fallback_isl))
        .replace("{f3_fallback_requests}", str(a.f3_fallback_requests))
    )
    assert "{forms_" not in out and "{common}" not in out, "unsubstituted placeholder"
    assert "{tp_" not in out, "unsubstituted placeholder"
    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
