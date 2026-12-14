#!/usr/bin/env python3
"""Render a Qwen4-35B-A3B SPEED session TOML (one arm: bf16 or w4a8).

Both arms run the SAME script, the same serve flags, the same aiperf recipes and
the same random seed; only --model differs. The three measurement forms live
here, as constants, so the two arms' TOMLs cannot drift.

Usage:
  make_speed_session.py --model DIR --arm bf16|w4a8 [--forms f1,f2,f3] [--tag aiperf]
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

# Serve flags, identical in both arms. enforce_eager + no cudagraphs is what the
# validation sessions used; max-num-seqs is 32 because the bf16 arm's own log
# reports "Maximum concurrency for 4,096 tokens per request: 86.24x".
SERVE = (
    "--tensor-parallel-size 2 --trust-remote-code --enforce-eager "
    "--gpu-memory-utilization 0.92 --max-model-len 4096 --max-num-seqs 32 "
    "--served-model-name qwen4-speed --port 8123"
)

# The aiperf invocation common to every form: same tokenizer handling, same
# server-side token accounting, same seed.
AIPERF_COMMON = """\
  --model qwen4-speed --streaming --endpoint-type completions \\
  --tokenizer "$MODEL" --tokenizer-trust-remote-code --url http://127.0.0.1:8123 \\
  --use-server-token-count --random-seed 1234 --ui none --export-level summary"""

FORM_F1 = """
echo "=== F1 single stream (c=1, isl~1k, osl 512) ==="
timeout -k 10 1800 /work/av/bin/aiperf profile \\
{common} \\
  --concurrency 1 --request-count 8 --isl 1024 --osl 512 --warmup-request-count 2 \\
  --shared-system-prompt-length 256 --extra-inputs min_tokens:512 \\
  --output-artifact-dir /results/{tag}-f1-c1 > /results/{tag}-f1-c1.log 2>&1
echo "F1_RC=$?"
"""

FORM_F2 = """
echo "=== F2a concurrent (c=8, isl~1k, osl 256) ==="
timeout -k 10 1800 /work/av/bin/aiperf profile \\
{common} \\
  --concurrency 8 --request-count 32 --isl 1024 --osl 256 --warmup-request-count 8 \\
  --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \\
  --output-artifact-dir /results/{tag}-f2-c8 > /results/{tag}-f2-c8.log 2>&1
echo "F2a_RC=$?"

echo "=== F2b concurrent (c=32, isl~1k, osl 256) ==="
timeout -k 10 2400 /work/av/bin/aiperf profile \\
{common} \\
  --concurrency 32 --request-count 128 --isl 1024 --osl 256 --warmup-request-count 32 \\
  --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \\
  --output-artifact-dir /results/{tag}-f2-c32 > /results/{tag}-f2-c32.log 2>&1
echo "F2b_RC=$?"
"""

# No shared system prompt and no warmup phase: aiperf's CLI rejects 0 for both,
# so they are simply omitted (omitting = no shared prefix, no warmup) — which is
# what a COLD prefill measurement needs, with 8 unique prompts.
FORM_F3 = """
echo "=== F3 prefill (c=1, isl~3.2k = 70% of max-model-len, osl 32, cold, unique prompts) ==="
timeout -k 10 1200 /work/av/bin/aiperf profile \\
{common} \\
  --concurrency 1 --request-count 8 --isl 3200 --isl-stddev 0 --osl 32 \\
  --extra-inputs min_tokens:32 \\
  --output-artifact-dir /results/{tag}-f3-prefill > /results/{tag}-f3-prefill.log 2>&1
echo "F3_RC=$?"
"""

FORMS = {"f1": FORM_F1, "f2": FORM_F2, "f3": FORM_F3}

TEMPLATE = """\
# Qwen4-35B-A3B SPEED measurement, arm = {arm}, on the FINAL seam-merged wheel
# (05ebd35c43), TP=2 on 2x MI210 (gfx90a). Same wheel, same day, same harness,
# same serve flags and same aiperf seed as the other arm — only the checkpoint
# differs.
#
# Forms measured with aiperf against the session-local server
# (http://127.0.0.1:8123 INSIDE the pod; this is NOT the public API):
#   F1 single stream   c=1,  isl 1024 / osl 512  -> tok/s/user, ITL, TTFT
#   F2 concurrent      c=8 and c=32, isl 1024 / osl 256 -> aggregate tok/s, ITL, TTFT
#   F3 prefill         c=1, isl 3200 (70% of max-model-len) / osl 32, no shared
#                      prefix, no warmup -> prefill tok/s = isl/TTFT
#
# lock_clocks=false: clocks are not lockable in-session, so rocm-smi snapshots
# are taken before load, after load and after the forms, plus a 5 s sampler for
# the whole run (/results/gpu-sample.txt) so every number carries its conditions.
owner = "aviallon"
gpus = 2
lock_clocks = false
image = "{image}"
active_deadline_seconds = 5400
results = true
cpu = "24"
memory = "120Gi"
shm_size = "16Gi"

script = '''
set -uo pipefail
mkdir -p /work /results
MODEL="{model}"
ARM="{arm}"
echo "=== arm=$ARM model=$MODEL forms={forms_list} tag={tag} ==="
# The stock job template mounts no checkpoint: submit must have gone through
# tools/rebase-prep/w4a8-qwen4/patch_models_mount.py. Fail loudly here rather
# than 4 minutes into a serve that dies on a path transformers reads as a repo id.
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent — /srv/models not mounted (patch_models_mount.py skipped?)"; exit 1; }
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
echo "checkpoint:"; du -sh "$MODEL"; ls "$MODEL"/*.safetensors | wc -l
echo "--- tokenizer byte identity across arms (same tokenization) ---"
sha256sum "$MODEL"/tokenizer_config.json "$MODEL"/tokenization_qwen4.py "$MODEL"/tiktoken.model 2>/dev/null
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

echo "=== GPU clocks/temp BEFORE any GPU work (lock_clocks=false) ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-before.txt 2>&1
cat /results/clocks-before.txt

echo "=== aiperf client ({aiperf}) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install {aiperf} >> /results/aiperf-install.log 2>&1
echo "AIPERF_INSTALL_RC=$?"
tail -2 /results/aiperf-install.log
/work/av/bin/aiperf --version

# 5 s sampler for the whole run: every number in the report carries its clocks.
(
  for i in $(seq 1 1200); do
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
unset VLLM_LOGGING_LEVEL

echo "=== vllm serve (production entrypoint, flags identical in both arms) ==="
echo "SERVE_ARGS {serve}"
vllm serve "$MODEL" {serve} > /results/serve.log 2>&1 &
SERVE_PID=$!
ok=0
for i in $(seq 1 600); do
  if curl -sf http://127.0.0.1:8123/health >/dev/null 2>&1; then ok=1; break; fi
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "SERVE_DIED_EARLY (see /results/serve.log)"; break; fi
  sleep 2
done
echo "SERVE_HEALTH_OK=$ok"
[ "$ok" = 1 ] || { echo "FATAL: serve never became healthy"; tail -40 /results/serve.log; kill "$SAMPLER" 2>/dev/null; exit 1; }

echo "--- engine config, KV cache and MoE module table (quoted from serve.log) ---"
grep -nE "Initializing a V1 LLM engine|GPU KV cache size|Maximum concurrency|Memory after warmup" /results/serve.log | cut -c1-260
grep -nE "Gfx90aW4A8Int8Experts|MoE backend|moe  " /results/serve.log | cut -c1-200 | head -5
echo "--- serve.log line count: $(wc -l < /results/serve.log) ---"
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-after-load.txt 2>&1
echo "AFTER_LOAD:"; grep -iE "gfx|vram|temp|use" /results/clocks-after-load.txt | cut -c1-160 | head -20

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
with urllib.request.urlopen(req, timeout=300) as r:
    d = json.load(r)
t = d["choices"][0]["text"]
print("SMOKE_GENERATED:", t)
print("SMOKE_OK" if t.strip() else "SMOKE_EMPTY")
SRVEOF
echo "SMOKE_RC=$?"

{forms}

echo "=== GPU clocks/temp AFTER the forms ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-after-forms.txt 2>&1
cat /results/clocks-after-forms.txt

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
for d in sorted(glob.glob("/results/{tag}-f*")):
    js = glob.glob(os.path.join(d, "profile_export_aiperf.json"))
    if not js:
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
kill "$SERVE_PID" 2>/dev/null
wait "$SERVE_PID" 2>/dev/null
echo "serve stopped"
echo "=== session files ==="
ls -la /results
exit 0
'''"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True, choices=["bf16", "w4a8"])
    ap.add_argument("--forms", default="f1,f2,f3")
    ap.add_argument("--tag", default="aiperf")
    ap.add_argument("--image", default=IMAGE)
    a = ap.parse_args()
    picked = [f.strip() for f in a.forms.split(",") if f.strip()]
    unknown = [f for f in picked if f not in FORMS]
    if unknown:
        raise SystemExit(f"unknown form(s): {unknown}")
    body = "".join(
        FORMS[f].replace("{common}", AIPERF_COMMON).replace("{tag}", a.tag)
        for f in picked
    )
    out = (
        TEMPLATE.replace("{arm}", a.arm)
        .replace("{model}", a.model)
        .replace("{image}", a.image)
        .replace("{serve}", SERVE)
        .replace("{aiperf}", AIPERF)
        .replace("{tag}", a.tag)
        .replace("{forms_list}", ",".join(picked))
        .replace("{forms}", body)
    )
    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
