#!/usr/bin/env python3
"""Render a Qwen4-35B-A3B W4A8-vs-BF16 SPEED session TOML (one arm per session).

LOCAL VARIANT of tools/w4a8-wave12/make_e2e_session.py, for the GEMV-band
(M<=4) campaign: the F1 single-stream form runs --request-count 4 (concurrency
1), as the operator's directive for THIS campaign states, instead of wave-12's
8. Everything else — the approved serve flags, the aiperf pin, the F2/F3
shapes, the identity gate — is the wave-12 harness verbatim, so a wave-12 arm
and an m4-band arm differ only in that request count.


HARNESS ADAPTATION of the sub-360 harness
(vllm-rebase-prep-tp1/tools/rebase-prep/w4a8-qwen4/make_speed_session.py):
same identity gate, same in-pod aiperf client (pinned aiperf==0.14.0), same
clocks/temperature sampling, same serve-entrypoint discipline. What changed:

  * the image is the wave-12 wheel (tag passed in, never hardcoded);
  * the serve flags are the operator's CURRENT approved set (the one sub-360's
    `speed-f3-1` session ran): no --enforce-eager,
    -cc.cudagraph_mode=FULL_DECODE_ONLY, --max-cudagraph-capture-size 256,
    -cc.pass_config.fuse_norm_quant=True, --max-num-seqs 128,
    --async-scheduling, --enable-prefix-caching, --seed 42,
    --generation-config=auto, --gpu-memory-utilization 0.95,
    --max-num-batched-tokens 4096, --optimization-level 3, and
    --performance-mode interactivity for F1/F2 and throughput for F3 (an engine
    argument, so the latency forms and the prefill form are two launches of the
    same checkpoint);
  * the F3 prefill form uses 70 % of the resolved max-model-len (1 048 576 for
    Qwen4 -> 734 003), the prompt size sub-360 measured;
  * the model store reaches the pod through the local gpu-test renderer's
    `host_mounts` key (the shared renderer cannot mount a host path).

Substitution is @TOKEN@-based (.replace), never str.format: the bodies are
shell and Python, and brace escaping makes a harness that lies.

Usage:
  make_e2e_session.py --model DIR --arm bf16|w4a8 \\
      --image TAG@sha256:... [--forms f1,f2,f3] [--tag aiperf] [--deadline 9000]
"""

from __future__ import annotations

import argparse
import sys

# Pinned: the recipes in ~/Programing/Pro/aiperf-venv were written against this
# version, and a floating install would make the two arms non-comparable.
AIPERF = "aiperf==0.14.0"

# Serve flags, identical in both arms; only the performance mode differs, per
# form. This is sub-360's `speed-f3-1` SERVE_ARGS verbatim up to the mode.
SERVE_COMMON = (
    "--tensor-parallel-size 2 --trust-remote-code "
    "--served-model-name qwen4-speed --port 8123 "
    "--max-num-seqs 128 --async-scheduling --enable-prefix-caching "
    "--seed 42 --generation-config=auto "
    "--gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 "
    "--optimization-level 3 "
    "-cc.cudagraph_mode=FULL_DECODE_ONLY --max-cudagraph-capture-size 256 "
    "-cc.pass_config.fuse_norm_quant=True"
)

# Common to every form: same tokenizer handling, same server-side token
# accounting, same seed (sub-360's, kept so the campaigns are comparable).
AIPERF_COMMON = (
    "--model qwen4-speed --streaming --endpoint-type completions "
    '--tokenizer "$MODEL" --tokenizer-trust-remote-code '
    "--url http://127.0.0.1:8123 "
    "--use-server-token-count --random-seed 1234 --ui none --export-level summary"
)

FORM_F1 = """
echo "=== F1 single stream (c=1, request-count 4, isl~1k, osl 512) ==="
timeout -k 10 1800 /work/av/bin/aiperf profile \\
@COMMON@ \\
  --concurrency 1 --request-count 4 --isl 1024 --osl 512 --warmup-request-count 2 \\
  --shared-system-prompt-length 256 --extra-inputs min_tokens:512 \\
  --output-artifact-dir /results/@TAG@-f1-c1 > /results/@TAG@-f1-c1.log 2>&1
echo "F1_RC=$?"
"""

FORM_F2 = """
echo "=== F2a concurrent (c=8, isl~1k, osl 256) ==="
timeout -k 10 1800 /work/av/bin/aiperf profile \\
@COMMON@ \\
  --concurrency 8 --request-count 32 --isl 1024 --osl 256 --warmup-request-count 8 \\
  --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \\
  --output-artifact-dir /results/@TAG@-f2-c8 > /results/@TAG@-f2-c8.log 2>&1
echo "F2a_RC=$?"

echo "=== F2b concurrent (c=32, isl~1k, osl 256) ==="
timeout -k 10 2400 /work/av/bin/aiperf profile \\
@COMMON@ \\
  --concurrency 32 --request-count 128 --isl 1024 --osl 256 --warmup-request-count 32 \\
  --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \\
  --output-artifact-dir /results/@TAG@-f2-c32 > /results/@TAG@-f2-c32.log 2>&1
echo "F2b_RC=$?"
"""

# ONE request of 734 003 tokens (70 % of Qwen4's 1 048 576), output <= 64, no
# shared prefix and no warmup: a COLD prefill measurement. The metric is
# prompt_tokens / TTFT, never aiperf's run-amortised Input Token Throughput.
FORM_F3 = """
echo "=== F3 prefill (c=1, isl 734003 = 70% of max-model-len, osl <=64, cold) ==="
timeout -k 10 3000 /work/av/bin/aiperf profile \\
@COMMON@ \\
  --concurrency 1 --request-count 1 --isl 734003 --isl-stddev 0 --osl 64 \\
  --extra-inputs min_tokens:64 \\
  --output-artifact-dir /results/@TAG@-f3-prefill > /results/@TAG@-f3-prefill.log 2>&1
echo "F3_RC=$?"
"""

# f0 is the coherence probe only (~6k-token prompt, chunked by the 4 096
# max-num-batched-tokens, so it walks the MoE kernel's SEPARATE pipeline): no
# aiperf, no measurement — it is the numeric gate that a broken long-prefill
# path would fail loudly instead of quietly writing a garbage KV cache.
FORM_F0 = """
echo "=== deep smoke: ~6k-token prompt (separate MoE pipeline) + greedy answer ==="
python3 - <<'DEEPEOF'
import json
import urllib.request

filler = (
    "The archive room held three thousand ledgers, each recording a year of "
    "shipping manifests, port duties, and the names of the clerks who signed "
    "them. "
)
prompt = filler * 200 + "\\nQuestion: what is 17*23? Answer:"
body = json.dumps(
    {
        "model": "qwen4-speed",
        "prompt": prompt,
        "temperature": 0.0,
        "max_tokens": 48,
    }
).encode()
req = urllib.request.Request(
    "http://127.0.0.1:8123/v1/completions",
    data=body,
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=1800) as r:
    d = json.load(r)
txt = d["choices"][0]["text"]
print("DEEP_PROMPT_TOKENS:", d.get("usage", {}).get("prompt_tokens"))
print("DEEP_391_PRESENT:", "391" in txt)
print("DEEP_GENERATED:", txt[:300])
DEEPEOF
echo "DEEP_SMOKE_RC=$?"
"""

FORM_MODES = {
    "f0": "throughput",
    "f1": "interactivity",
    "f2": "interactivity",
    "f3": "throughput",
}
FORMS = {"f0": FORM_F0, "f1": FORM_F1, "f2": FORM_F2, "f3": FORM_F3}

SERVE_BLOCK = """
echo "=== vllm serve arm=@ARM@ mode=@MODE@ (forms @FORMS_NAMES@) ==="
echo "SERVE_ARGS @SERVE@ --performance-mode @MODE@"
vllm serve "$MODEL" @SERVE@ --performance-mode @MODE@ > /results/serve-@MODE@.log 2>&1 &
SERVE_PID=$!
ok=0
for i in $(seq 1 600); do
  if curl -sf http://127.0.0.1:8123/health >/dev/null 2>&1; then ok=1; break; fi
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "SERVE_DIED_EARLY (see /results/serve-@MODE@.log)"; break; fi
  sleep 2
done
echo "SERVE_HEALTH_OK=@MODE@:$ok"
if [ "$ok" = 1 ]; then
  echo "--- engine config, KV cache and MoE module table (quoted from serve log) ---"
  grep -nE "Initializing a V1 LLM engine|GPU KV cache size|Maximum concurrency|Memory after warmup" /results/serve-@MODE@.log | cut -c1-260
  grep -nE "Gfx90aW4A8Int8Experts|MoE backend|moe  " /results/serve-@MODE@.log | cut -c1-220 | head -5
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-loaded-@MODE@.txt 2>&1

  echo "=== smoke: one greedy completion through /v1/completions ==="
  python3 - <<'SRVEOF'
import json
import urllib.request

body = json.dumps(
    {
        "model": "qwen4-speed",
        "prompt": "The capital of France is",
        "temperature": 0.0,
        "max_tokens": 32,
    }
).encode()
req = urllib.request.Request(
    "http://127.0.0.1:8123/v1/completions",
    data=body,
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=300) as r:
    d = json.load(r)
t = d["choices"][0]["text"]
print("SMOKE_GENERATED:", t)
print("SMOKE_OK" if t.strip() else "SMOKE_EMPTY")
SRVEOF
  echo "SMOKE_RC=$?"
@FORMS_BODY@
else
  echo "FATAL: serve (@MODE@) never became healthy"
  tail -40 /results/serve-@MODE@.log
  FORM_FAILED=1
fi
kill "$SERVE_PID" 2>/dev/null
wait "$SERVE_PID" 2>/dev/null
sleep 10
rocm-smi --showmeminfo vram > /results/vram-after-@MODE@.txt 2>&1
echo "SERVE_STOPPED=@MODE@"
"""

TEMPLATE = """\
# Qwen4-35B-A3B SPEED measurement, arm = @ARM@, on the WAVE-12 wheel
# (@IMAGE@), TP=2 on 2x MI210 (gfx90a). Same image, same day, same harness, same
# serve flags and same aiperf seed as the other arm — only the checkpoint
# differs (the W4A8 arm's MoE runs the wave-12 vendored HIP kernel with the V5
# packed-weight layout; the bf16 arm's runs the stock Triton experts).
#
# Measured surface: the session-local server INSIDE the pod
# (http://127.0.0.1:8123) — this is the pod's own serving engine, NOT the
# public API and NOT a Service object.
#
# lock_clocks=false: clocks are not lockable in-session, so rocm-smi snapshots
# are taken before load, after each load and after the forms, plus a 5 s
# sampler for the whole run (/results/gpu-sample.txt) so every number carries
# its conditions — including any GPU work another campaign holds on this node.
owner = "aviallon"
gpus = 2
lock_clocks = false
image = "@IMAGE@"
active_deadline_seconds = @DEADLINE@
# A finished-or-failed Job keeps its pod (and its log) for an hour: with the
# wave-12 default (ttl 0) a session that dies in 20 s leaves NOTHING behind,
# which is how a missing /srv/models mount had to be diagnosed from the
# results hostPath instead of from the pod log.
ttl_seconds_after_finished = 3600
results = true
cpu = "@CPU@"
memory = "@MEMORY@"
shm_size = "16Gi"

host_mounts = [
  { path = "/srv/models", mount_path = "/srv/models", read_only = true },
]

env = { VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS = "0" }

script = '''
set -uo pipefail
mkdir -p /work /results
MODEL="@MODEL@"
ARM="@ARM@"
echo "=== arm=$ARM model=$MODEL forms=@FORMS_LIST@ tag=@TAG@ ==="
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent (host_mounts not applied)"; exit 1; }

echo "=== identity (wave-12 wheel) ==="
python3 -c 'import torch; print("device_count", torch.cuda.device_count()); [print(i, torch.cuda.get_device_properties(i).name, getattr(torch.cuda.get_device_properties(i),"gcnArchName","?"), round(torch.cuda.get_device_properties(i).total_memory/2**30,1), "GiB") for i in range(torch.cuda.device_count())]'
python3 - <<'IDEOF'
import importlib.metadata as m

import torch
import vllm
import vllm._rocm_C  # noqa: F401  (lazy upstream: this import registers ops)
from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
    w4a8_weight_layout,
)
from vllm.platforms import current_platform
from vllm.platforms.rocm import on_gfx90a

print("vllm", vllm.__version__)
print("dist:", "vllm", m.version("vllm"), "| orjson", m.version("orjson"))
print(
    "platform",
    current_platform.device_name,
    "is_rocm",
    current_platform.is_rocm(),
    "on_gfx90a",
    on_gfx90a(),
)
print("SEAM_OP_SCHEMA:", torch.ops._rocm_C.moe_w4a8_moe_gfx90a._schemas)
print("W4A8_LAYOUT:", w4a8_weight_layout())
IDEOF
echo "checkpoint:"; du -sh "$MODEL"; ls "$MODEL"/*.safetensors | wc -l
echo "--- tokenizer byte identity across arms (same tokenization) ---"
sha256sum "$MODEL"/tokenizer_config.json "$MODEL"/tokenization_qwen4.py "$MODEL"/tiktoken.model 2>/dev/null
echo "--- max_position_embeddings (max-model-len is auto: never passed) ---"
python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); print(sys.argv[1], c["max_position_embeddings"])' "$MODEL"
df -h /dev/shm | tail -1

echo "=== GPU clocks/temp BEFORE any GPU work (lock_clocks=false) ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-before.txt 2>&1
cat /results/clocks-before.txt

echo "=== aiperf client (@AIPERF@) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install @AIPERF@ >> /results/aiperf-install.log 2>&1
echo "AIPERF_INSTALL_RC=$?"
tail -2 /results/aiperf-install.log
/work/av/bin/aiperf --version

(
  for i in $(seq 1 1800); do
    echo "--- $(date -u +%FT%TZ)"
    rocm-smi --showuse --showmeminfo vram --showtemp --showclocks 2>&1
    sleep 5
  done
) > /results/gpu-sample.txt 2>&1 &
SAMPLER=$!
echo "SAMPLER_PID=$SAMPLER"

export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1
unset VLLM_LOGGING_LEVEL

FORM_FAILED=0
@SERVE_BLOCKS@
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
for d in sorted(glob.glob("/results/@TAG@-f*")):
    js = glob.glob(os.path.join(d, "profile_export_aiperf.json"))
    if not js:
        continue
    m = json.load(open(js[0]))
    print("--- " + os.path.basename(d))
    for key, label in FIELDS:
        v = m.get(key)
        if not isinstance(v, dict):
            continue
        print("    %22s avg=%s p50=%s p99=%s" % (label, v.get("avg"), v.get("p50"), v.get("p99")))
SUMEOF

kill "$SAMPLER" 2>/dev/null
echo "sampler stopped"
echo "=== session files ==="
ls -la /results
echo "=== ARM @ARM@ DONE (form_failed=$FORM_FAILED) ==="
exit 0
'''"""


def render_serve_block(arm: str, mode: str, names: str, body: str) -> str:
    return (
        SERVE_BLOCK.replace("@ARM@", arm)
        .replace("@MODE@", mode)
        .replace("@FORMS_NAMES@", names)
        .replace("@FORMS_BODY@", body)
        .replace("@SERVE@", SERVE_COMMON)
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True, choices=["bf16", "w4a8"])
    ap.add_argument("--image", required=True, help="TAG@sha256:digest")
    ap.add_argument("--forms", default="f1,f2,f3")
    ap.add_argument("--tag", default="aiperf")
    ap.add_argument("--deadline", default="9000")
    # The gpu-test ClusterQueue holds 32 cpu / 128Gi for the WHOLE cohort and
    # every pod carries 50m/128Mi of overhead, so a second co-tenant session
    # leaves ~22 cpu / ~94Gi: the numbers are arguments, not a sed on the TOML.
    ap.add_argument("--cpu", default="22")
    ap.add_argument("--memory", default="94Gi")
    a = ap.parse_args()
    picked = [f.strip() for f in a.forms.split(",") if f.strip()]
    unknown = [f for f in picked if f not in FORMS]
    if unknown:
        raise SystemExit(f"unknown form(s): {unknown}")

    def form_body(f: str) -> str:
        return FORMS[f].replace("@COMMON@", AIPERF_COMMON).replace("@TAG@", a.tag)

    serve_blocks = ""
    for mode in ("interactivity", "throughput"):
        mine = [f for f in picked if FORM_MODES[f] == mode]
        if not mine:
            continue
        serve_blocks += render_serve_block(
            a.arm, mode, ",".join(mine), "".join(form_body(f) for f in mine)
        )

    out = (
        TEMPLATE.replace("@ARM@", a.arm)
        .replace("@MODEL@", a.model)
        .replace("@IMAGE@", a.image)
        .replace("@AIPERF@", AIPERF)
        .replace("@TAG@", a.tag)
        .replace("@DEADLINE@", str(a.deadline))
        .replace("@CPU@", a.cpu)
        .replace("@MEMORY@", a.memory)
        .replace("@FORMS_LIST@", ",".join(picked))
        .replace("@SERVE_BLOCKS@", serve_blocks)
    )
    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
