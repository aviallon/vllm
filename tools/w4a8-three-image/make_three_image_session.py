#!/usr/bin/env python3
"""Render ONE gpu-test session per (arm, form) for the three-image benchmark.

Arms (three images, one serving config):
  bf16-upstream   docker.io/vllm/vllm-openai-rocm@<digest>  + /srv/models/Qwen4-35B-A3B
                  (vLLM nu: no fork. The Dockerfile's own pinned base predates
                  Qwen4, so the reference is the newest upstream ROCm image that
                  carries the model -- the reason is in the report.)
  first-prod      justai127 (= 42b3d6bea7, first image served for this model)
  latest          justaiNN  (= HEAD overlay; tag passed in, never hardcoded)

Forms (recipes of ~/Programing/Pro/aiperf-venv, keys never embedded):
  c16      decode, --concurrency 16,  --request-count 64,  1-token input, 2048 out
  c64      decode, --concurrency 64,  --request-count 256, 1-token input, 2048 out
  prefill  ONE stream, isl 16384, osl <=64, --max-num-batched-tokens 16384

Every session runs its own serve (prod's exact flag set), TWO passes of its
form, then the coherence battery. Nothing is patched to make a number appear:
a serve that will not start, or a pass that fails, is reported as such.

Usage: make_three_image_session.py --arm bf16-upstream --form c16 --out X.toml
"""

from __future__ import annotations

import argparse
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
PAYLOADS = HERE / "payload"

REPO = "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a"

ARMS = {
    "bf16-upstream": {
        "model": "/srv/models/Qwen4-35B-A3B",
        "image": "",
        "tag": "upstream-nightly",
    },
    "first-prod": {
        "model": "/srv/models/Qwen4-35B-A3B-W4A8",
        "image": f"{REPO}:v0.31.1rc0-42b3d6bea7-justai127"
        "@sha256:b82e22547031546555d39397948b29b725f4ab9f17143a3646576384ad4f265c",
        "tag": "justai127",
    },
    "latest": {
        "model": "/srv/models/Qwen4-35B-A3B-W4A8",
        "image": "",
        "tag": "latest",
    },
}

# Production's own serving flags, quoted from the live pod's
# VLLM_ADDITIONAL_ARGS (2026-12-13, revision 4). Only the model path, the served
# name and (prefill only) the chunked-prefill bound differ per session.
SERVE_FLAGS = (
    "--tensor-parallel-size 2 --trust-remote-code "
    "--served-model-name qwen4-speed --port 8123 "
    "--max-num-seqs 128 --async-scheduling --enable-prefix-caching "
    "--seed 42 --generation-config=auto --gpu-memory-utilization 0.95 "
    "--max-num-batched-tokens @BNB@ --optimization-level 3 "
    "-cc.cudagraph_mode=FULL_DECODE_ONLY --max-cudagraph-capture-size 256 "
    "-cc.pass_config.fuse_norm_quant=True "
    "--enable-auto-tool-choice --tool-call-parser qwen4"
)
TOOL_FLAGS = "--enable-auto-tool-choice --tool-call-parser qwen4"

# aiperf 0.14.0, the campaign's pin. `records` so TTFT has a per-request
# distribution and not just a mean.
AIPERF = (
    '--model qwen4-speed --streaming --endpoint-type chat '
    '--tokenizer "$MODEL" --tokenizer-trust-remote-code '
    "--url http://127.0.0.1:8123 --use-server-token-count "
    "--ui none --export-level records"
)

FORMS = {
    # The decode recipe (aiperf-decode.sh): 1 synthetic input token, 2048 out,
    # a 256-token shared system prompt, min_tokens 2048 so every request really
    # decodes 2048, server-side token counting, ITL SLA at 50 tok/s/user.
    "c16": {
        "bnb": "4096",
        "args": (
            "--concurrency 16 --request-count 64 --warmup-request-count 16 "
            "--isl 1 --osl 2048 --shared-system-prompt-length 256 "
            "--extra-inputs min_tokens:2048 --itl-sla-ms 20"
        ),
        "load": True,
    },
    "c64": {
        "bnb": "4096",
        "args": (
            "--concurrency 64 --request-count 256 --warmup-request-count 64 "
            "--isl 1 --osl 2048 --shared-system-prompt-length 256 "
            "--extra-inputs min_tokens:2048 --itl-sla-ms 20"
        ),
        "load": True,
    },
    # ONE stream, 16 384-token prompt (the prod default chunks at 4 096: that is
    # the variable), <=64 out, three requests per pass with a different seed per
    # pass so no prompt is ever a prefix-cache hit.
    "prefill": {
        "bnb": "16384",
        "args": (
            "--concurrency 1 --request-count 3 --isl 16384 --isl-stddev 0 "
            "--osl 64 --extra-inputs min_tokens:64"
        ),
        "load": False,
    },
}

SCRIPT = r'''
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# Production's two dense-linear switches (on in every W4A8 release since
# justai127; unknown to the upstream image, where an unused env var is inert).
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
ARM="@ARM@"; FORM="@FORM@"; TAG=@TAG@
MODEL="@MODEL@"
PORT=8123
mkdir -p /work /results/probe
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent (host_mounts)"; exit 1; }

echo "=== identity ==="
date -u +%FT%TZ
echo "arm=$ARM form=$FORM tag=$TAG"
echo "image: @IMAGE@"
echo "model: $MODEL"
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))' 2>&1 | tail -1
python3 -c 'import torch; print("torch", torch.__version__, "devices", torch.cuda.device_count(), [
  (i, torch.cuda.get_device_properties(i).name, getattr(torch.cuda.get_device_properties(i),"gcnArchName","?"),
   round(torch.cuda.get_device_properties(i).total_memory/2**30,1)) for i in range(torch.cuda.device_count())])' 2>&1 | tail -1
python3 - "$MODEL" <<'IDEOF'
import hashlib
import json
import sys

d = sys.argv[1]
c = json.load(open(d + "/config.json"))
t = c.get("text_config", {})
print("arch", c.get("architectures"), "model_type", c.get("model_type"),
      "dtype", t.get("dtype", c.get("torch_dtype")),
      "quant", json.dumps(c.get("quantization_config"))[:160] if c.get("quantization_config") else None)
print("config_sha256", hashlib.sha256(open(d + "/config.json", "rb").read()).hexdigest())
# The files an overlay release replaces. Their digests are the release's
# identity: the version string carries the BASE commit for overlays, so it cannot
# tell justai127 from justai149 -- these can. Resolved from the import, not a
# hardcoded path: the images are not all the same Python.
import importlib.util
import os

PKG = os.path.dirname(importlib.util.find_spec("vllm").origin) + "/"
print("pkg", PKG)
for f in ("envs.py", "kernels/triton/fused_sigmoid_gate_mul.py",
          "model_executor/models/qwen3_moe.py",
          "model_executor/layers/fused_moe/modular_kernel.py",
          "models/qwen4_exp/amd/model.py",
          "models/qwen4_exp/amd/hyperconnection.py",
          "models/qwen4_exp/amd/ops/hc_ar.py"):
    p = PKG + f
    if os.path.exists(p):
        print("sha256", f, hashlib.sha256(open(p, "rb").read()).hexdigest())
    else:
        print("absent", f)
IDEOF
sha256sum "$MODEL"/config.json
echo "--- tokenizer identity (same tokenization across arms) ---"
sha256sum "$MODEL"/tokenizer_config.json "$MODEL"/tokenization_qwen4.py 2>/dev/null

cat > /work/decprobe.py <<'DECPROBE'
@DECPROBE@
DECPROBE
cat > /work/longgen.py <<'LONGGEN'
@LONGGEN@
LONGGEN
cat > /work/summarize.py <<'SUMMARIZE'
@SUMMARIZE@
SUMMARIZE

# The prefill form needs the kernel's chunked-prefill bound, which is the whole
# point of that form on this stack (prod chunks at 4 096).


echo "=== aiperf (pinned 0.14.0) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install aiperf==0.14.0 xgrammar >> /results/aiperf-install.log 2>&1
echo "XGRAMMAR=$(VIRTUAL_ENV=/work/av /work/av/bin/python -c 'import xgrammar; print(xgrammar.__version__)' 2>&1 | tail -1)"
echo "AIPERF_INSTALL_RC=$?"
/work/av/bin/aiperf --version 2>&1 | tail -1

echo "=== clocks BEFORE any GPU work ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-before.txt 2>&1
grep -E "sclk|mclk|Temperature|GPU use" /results/clocks-before.txt | head -12

(
  for i in $(seq 1 3000); do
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
alive() { local s; s="$(ps -o stat= -p "$1" 2>/dev/null)"; s="${s// /}"; [ -n "$s" ] && [ "${s#Z}" = "$s" ]; }
kill_serves() {
  local p
  for p in $(pgrep -f -- 'python3 /usr/local/bin/vllm serve' 2>/dev/null); do
    [ "$p" = "$$" ] && continue
    [ "$p" = "$BASHPID" ] && continue
    kill -KILL "$p" 2>/dev/null
  done
}

wait_health() {
  local ok=0
  for i in $(seq 1 900); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "SERVE_DIED_EARLY"; break; fi
    sleep 2
  done
  echo "SERVE_HEALTH_OK=$ok"
  [ "$ok" = 1 ] || return 1
  grep -nE "GPU KV cache size|Maximum concurrency|Performance mode set to|Initializing a V1 LLM engine" \
    "$LOG" | cut -c1-220
  echo "SERVE_LOG_LINES=$(wc -l < "$LOG")"
}

start_serve() {  # start_serve <flags>
  local flags="$1"
  LOG="/results/serve-$ARM-$FORM.log"
  echo "=== vllm serve arm=$ARM form=$FORM bnb=@BNB@ ==="
  echo "SERVE_FLAGS $flags"
  vllm serve "$MODEL" $flags > "$LOG" 2>&1 &
  SERVE_PID=$!
  echo "SERVE_PID=$SERVE_PID"
  sleep 5
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then
    echo "SERVE_PID_DEAD_IMMEDIATELY"; tail -40 "$LOG"; return 1
  fi
  wait_health || { tail -60 "$LOG"; return 1; }
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > "/results/clocks-loaded-$ARM-$FORM.txt" 2>&1
  # Which release is on the wire, from the process environment, not the version
  # string (an overlay keeps the base's version).
  for p in $(pgrep -f 'VLLM::Worker_TP' 2>/dev/null | head -1); do
    echo "WORKER_ENV pid=$p $(tr '\0' '\n' < /proc/$p/environ 2>/dev/null \
      | grep -E '^(VLLM_HC_AR_FUSION|VLLM_ROWGATE_FUSION|VLLM_MOE_OUTPUT_ALIAS|VLLM_ROCM_DENSE_GEMM_PATH_N|VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION|VLLM_W4A8_WEIGHT_LAYOUT)=' \
      | sort | tr '\n' ' ')"
  done
  echo "--- branch proof lines (hc_ar path / rowgate), if the release has them:"
  grep -E "hc_combine_norm_ar|fallback_hc_ar|rowgate" "$LOG" | head -4 || true
}

stop_serve() {
  local p
  kill -TERM -- "-$SERVE_PID" 2>/dev/null
  for i in $(seq 1 120); do alive "$SERVE_PID" || break; sleep 1; done
  kill -KILL -- "-$SERVE_PID" 2>/dev/null
  kill_serves
  for i in $(seq 1 30); do
    [ -z "$(pgrep -f -- 'python3 /usr/local/bin/vllm serve' 2>/dev/null)" ] && break
    sleep 1
  done
  wait "$SERVE_PID" 2>/dev/null
  for i in $(seq 1 90); do
    if vram_released; then echo "VRAM_RELEASED_AFTER=${i}0s"; return 0; fi
    sleep 10
  done
  echo "FATAL: VRAM not released after 15 min"
  return 1
}

run_pass() {  # run_pass <pass> [seed]
  local pass="$1" seed="${2:-1234}"
  local out="/results/$ARM-$FORM-p$pass"
  local log="/results/$ARM-$FORM-p$pass.log"
  echo "=== PASS $pass arm=$ARM form=$FORM ($(date -u +%FT%TZ)) ==="
  # shellcheck disable=SC2086
  timeout -k 30 @PASSTIMEOUT@ /work/av/bin/aiperf profile @AIPERF@ --random-seed "$seed" @FORMARGS@ \
    --output-artifact-dir "$out" > "$log" 2>&1
  echo "PASS_${pass}_RC=$?"
  python3 /work/summarize.py "$out" "$ARM-$FORM-p$pass" 2>&1 | tail -14
}

coherence() {
  echo "=== coherence: arithmetic/comprehension battery (greedy, n=1,4,8,16) ==="
  timeout -k 30 2400 python3 /work/decprobe.py --mode stats --tag "$ARM" \
    --ns 1,4,8,16 --reps 2 --max-tokens 12 --out /results/probe
  echo "DEGEN_RC=$?"
  echo "=== coherence: long generation (700 tokens, loop/distinct/content) ==="
  timeout -k 30 1200 python3 /work/longgen.py --base-url http://127.0.0.1:8123/v1/completions \
    --model qwen4-speed --max-tokens 700 2>&1 | tail -20
  echo "LONGGEN_RC=$?"
}

SERVE_OK=0
FLAGSET=prod
start_serve "@SERVE@" || {
  # One retry with ONLY the tool-parser flags dropped, and it is reported: a
  # reference arm that cannot start on the production flag set is a finding, not
  # a reason to hide the flag difference.
  echo "RETRY_WITHOUT_TOOL_FLAGS"
  stop_serve >/dev/null 2>&1 || true
  FLAGSET=no-tool-flags
  start_serve "@SERVE_NOTOOL@" || { echo "FATAL: serve never healthy on either flag set"; kill "$SAMPLER" 2>/dev/null; exit 1; }
}
SERVE_OK=1
echo "SERVE_FLAGSET=$FLAGSET"

if [ "$FORM" = "prefill" ]; then
  # Different seed per pass: with prefix caching on (prod's flag), an identical
  # prompt would be a cache hit and its TTFT would measure the cache, not the
  # prefill. Two seeds, six distinct prompts.
  run_pass 1 1234
  run_pass 2 7741
else
  run_pass 1
  run_pass 2
fi

coherence
stop_serve || true
kill "$SAMPLER" 2>/dev/null
echo "=== clocks AFTER ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-after.txt 2>&1
echo "=== results tree ==="
ls -la /results
echo "=== SESSION END arm=$ARM form=$FORM flagset=$FLAGSET ==="
exit 0
'''

TEMPLATE = """\
# Three-image benchmark -- arm = @ARM@, form = @FORM@.
#
# ONE session per (arm, form): its own serve with the production flag set, two
# passes of its form, then the coherence battery. Kueue admits what the
# gpu-test quota allows and queues the rest, so these are submitted all at once
# and land as capacity frees.
owner = "aviallon"
gpus = 2
lock_clocks = true
numa = @NUMA@
image = "@IMAGE@"
active_deadline_seconds = @DEADLINE@
results = true
cpu = "@CPU@"
memory = "@MEMORY@"
shm_size = "16Gi"
ttl_seconds_after_finished = 86400

host_mounts = [
  { path = "/srv/models", mount_path = "/srv/models", read_only = true },
]

env = { VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS = "0" }

script = '''
@SCRIPT@
'''"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--form", required=True, choices=sorted(FORMS))
    ap.add_argument("--image", default="", help="override image (arm latest / bf16-upstream)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--numa", type=int, default=0, choices=(0, 1))
    ap.add_argument("--cpu", default="10")
    ap.add_argument("--memory", default="96Gi")
    ap.add_argument("--deadline", type=int, default=10800)
    ap.add_argument("--pass-timeout", default="3600")
    a = ap.parse_args()

    arm, form = ARMS[a.arm], FORMS[a.form]
    image = a.image or arm["image"]
    if not image:
        raise SystemExit(f"--image is required for arm {a.arm}")
    tag = arm["tag"] if a.arm != "latest" else image.split(":", 1)[1].split("@")[0]
    serve = SERVE_FLAGS.replace("@BNB@", form["bnb"])
    serve_notool = " ".join(serve.replace(TOOL_FLAGS, "").split())
    body = (
        SCRIPT.replace("@ARM@", a.arm)
        .replace("@FORM@", a.form)
        .replace("@TAG@", tag)
        .replace("@MODEL@", arm["model"])
        .replace("@IMAGE@", image)
        .replace("@BNB@", form["bnb"])
        .replace("@SERVE@", serve)
        .replace("@SERVE_NOTOOL@", serve_notool)
        .replace("@FORMARGS@", form["args"])
        .replace("@AIPERF@", AIPERF)
        .replace("@PASSTIMEOUT@", a.pass_timeout)
        .replace("@DECPROBE@", (PAYLOADS / "decprobe.py").read_text().strip("\n"))
        .replace("@LONGGEN@", (PAYLOADS / "longgen.py").read_text().strip("\n"))
        .replace("@SUMMARIZE@", (PAYLOADS / "summarize.py").read_text().strip("\n"))
    )
    if "'''" in body:
        raise SystemExit("session body would break the TOML literal string")
    out = (
        TEMPLATE.replace("@SCRIPT@", body.strip("\n"))
        .replace("@ARM@", a.arm)
        .replace("@FORM@", a.form)
        .replace("@IMAGE@", image)
        .replace("@NUMA@", str(a.numa))
        .replace("@CPU@", a.cpu)
        .replace("@MEMORY@", a.memory)
        .replace("@DEADLINE@", str(a.deadline))
    )
    pathlib.Path(a.out).write_text(out)
    print(f"wrote {a.out} ({len(out)} bytes) arm={a.arm} form={a.form} numa={a.numa}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
