#!/usr/bin/env python3
"""Render ONE gpu-test session for the two follow-up measurements.

  A. prefill at TP=1 (and, on the same day, TP=2 -- the control the TP=1
     number is compared against, and a bf16 TP=2 prefill as the quantisation
     reference). 16 384-token unique cold prompts, --max-num-batched-tokens
     16384, <=64 out, `prompt_tokens/TTFT` the metric.
  B. very small requests: --max-num-batched-tokens 2048, 2 048-token prompt,
     256 forced output tokens, concurrency 1/8/16, two passes per cell, run
     twice: once on the Python frontend and once on the Rust frontend
     (VLLM_USE_RUST_FRONTEND=1, the mechanism the tree actually implements).

Both reuse the campaign's session pattern (clock-lock sidecar, DRA claim pinned
to one NUMA, prod's own flag set, per-pass aiperf export, coherence battery).
Nothing is patched to make a number appear: a serve that will not start or a
pass that fails is printed as such and stays in the record.

Usage:
  make_session.py --kind prefill --tp 1 --out specs/ps-pf-tp1.toml
  make_session.py --kind small --frontend rust --out specs/ps-small-rs.toml
"""

from __future__ import annotations

import argparse
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
PAYLOADS = HERE / "payload"
THREE_IMAGE = HERE.parent / "w4a8-three-image" / "payload"

REPO = "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a"

ARMS = {
    # The image production serves, and the one the TP=2 prefill was measured on
    # (three-image benchmark, 2026-12-13). Same digest: the comparison is
    # between parallelisms, not between images.
    "w4a8": {
        "model": "/srv/models/Qwen4-35B-A3B-W4A8",
        "image": f"{REPO}:v0.31.1rc0-75ab820b7c-justai149"
        "@sha256:003c3e1a4c1090a873c296c3d4f7ccea65d90db2e0bc711cbdd62c7d1350c4e8",
        "tag": "justai149",
    },
    # Stock upstream, the bf16 reference. Cannot be served at TP=1 (35 B bf16 is
    # ~70 GB against 68.7 GB per card), so it only ever runs TP=2.
    "bf16-upstream": {
        "model": "/srv/models/Qwen4-35B-A3B",
        "image": "docker.io/vllm/vllm-openai-rocm"
        "@sha256:9a3186ce74fc4fa5a71a2921312188826c0f66593c33d289f4c6de79616a3e93",
        "tag": "upstream-nightly",
    },
}

# Production's own serving flags (live pod, revision 5), with the two variables
# this campaign turns: the tensor-parallel size and the chunked-prefill bound.
SERVE_FLAGS = (
    "--tensor-parallel-size @TP@ --trust-remote-code "
    "--served-model-name qwen4-speed --port 8123 @MAXLEN@"
    " --max-num-seqs 128 --async-scheduling --enable-prefix-caching "
    "--seed 42 --generation-config=auto --gpu-memory-utilization 0.95 "
    "--max-num-batched-tokens @BNB@ --optimization-level 3 "
    "-cc.cudagraph_mode=FULL_DECODE_ONLY --max-cudagraph-capture-size 256 "
    "-cc.pass_config.fuse_norm_quant=True "
    "--enable-auto-tool-choice --tool-call-parser qwen4"
)
TOOL_FLAGS = "--enable-auto-tool-choice --tool-call-parser qwen4"

AIPERF = (
    '--model qwen4-speed --streaming --endpoint-type chat '
    '--tokenizer "$MODEL" --tokenizer-trust-remote-code '
    "--url http://127.0.0.1:8123 --use-server-token-count "
    "--ui none --export-level records"
)

# `cells` is the list of (name, aiperf args) a session runs, each one twice with
# a different seed, so a pass never rides on the previous pass's prefix cache.
FORMS = {
    "prefill": {
        "bnb": "16384",
        "cells": [
            (
                "pf",
                "--concurrency 1 --request-count 3 --isl 16384 --isl-stddev 0 "
                "--osl 64 --extra-inputs min_tokens:64",
            )
        ],
    },
    # Nine cells: three concurrencies x three streaming intervals. The interval
    # is the per-request `stream_interval` field the engine's output processor
    # honours (max of the server's --stream-interval and the request's value;
    # first and last chunks always go out immediately).
    "small": {
        "bnb": "2048",
        "cells": [
            (
                f"c{c}i{i}",
                f"--concurrency {c} --request-count {n} --warmup-request-count {w} "
                "--isl 2048 --isl-stddev 0 --osl 256 "
                "--extra-inputs min_tokens:256"
                + (f" stream_interval:{i}" if i > 1 else ""),
            )
            for c, n, w in ((1, 8, 2), (8, 32, 8), (16, 64, 16))
            for i in (1, 2, 3)
        ],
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
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
@FRONTEND_EXPORT@
ARM="@ARM@"; KIND="@KIND@"; TAG=@TAG@; FRONTEND=@FRONTEND@
MODEL="@MODEL@"
PORT=8123
mkdir -p /work /results/probe
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent (host_mounts)"; exit 1; }

echo "=== identity ==="
date -u +%FT%TZ
echo "arm=$ARM kind=$KIND frontend=$FRONTEND tag=$TAG"
echo "image: @IMAGE@"
echo "model: $MODEL"
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))' 2>&1 | tail -1
python3 -c 'import torch; print("torch", torch.__version__, "devices", torch.cuda.device_count(), [
  (i, torch.cuda.get_device_properties(i).name, getattr(torch.cuda.get_device_properties(i),"gcnArchName","?"),
   round(torch.cuda.get_device_properties(i).total_memory/2**30,1)) for i in range(torch.cuda.device_count())])' 2>&1 | tail -1
# The frontend mechanism, read where the code reads it: the binary next to the
# package, and the env var that selects it. A missing binary is the finding.
python3 - "$MODEL" <<'IDEOF' 2>&1 | tail -20
import hashlib
import importlib.util
import json
import os
import sys

d = sys.argv[1]
c = json.load(open(d + "/config.json"))
t = c.get("text_config", {})
print("arch", c.get("architectures"), "model_type", c.get("model_type"),
      "dtype", t.get("dtype", c.get("torch_dtype")),
      "quant", json.dumps(c.get("quantization_config"))[:160] if c.get("quantization_config") else None)
print("config_sha256", hashlib.sha256(open(d + "/config.json", "rb").read()).hexdigest())
PKG = os.path.dirname(importlib.util.find_spec("vllm").origin) + "/"
print("pkg", PKG)
for f in ("envs.py", "kernels/triton/fused_sigmoid_gate_mul.py",
          "model_executor/models/qwen3_moe.py",
          "model_executor/layers/fused_moe/modular_kernel.py",
          "models/qwen4_exp/amd/model.py",
          "models/qwen4_exp/amd/hyperconnection.py",
          "models/qwen4_exp/amd/ops/hc_ar.py"):
    p = PKG + f
    print("sha256" if os.path.exists(p) else "absent", f,
          hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else "")
rs = PKG + "vllm-rs"
print("rust_binary", "present" if os.path.isfile(rs) else "ABSENT", rs,
      hashlib.sha256(open(rs, "rb").read()).hexdigest()[:16] if os.path.isfile(rs) else "")
print("VLLM_USE_RUST_FRONTEND=", os.environ.get("VLLM_USE_RUST_FRONTEND", "<unset>"))
IDEOF
sha256sum "$MODEL"/config.json

cat > /work/decprobe.py <<'DECPROBE'
@DECPROBE@
DECPROBE
cat > /work/rust_preflight.py <<'RUSTPREFLIGHT'
@RUSTPREFLIGHT@
RUSTPREFLIGHT
cat > /work/utf8probe.py <<'UTF8PROBE'
@UTF8PROBE@
UTF8PROBE
cat > /work/summarize.py <<'SUMMARIZE'
@SUMMARIZE@
SUMMARIZE

echo "=== aiperf (pinned 0.14.0, the campaign's instrument) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install aiperf==0.14.0 xgrammar >> /results/aiperf-install.log 2>&1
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
  grep -nE "GPU KV cache size|Maximum concurrency|Model loading took|Available KV cache|Initializing a V1 LLM engine" \
    "$LOG" | cut -c1-220 | head -12
  echo "SERVE_LOG_LINES=$(wc -l < "$LOG")"
}

# Which frontend is on the wire: the process table, not the flag we passed.
frontend_proof() {
  echo "--- frontend processes (proof of who serves HTTP):"
  ps -eo pid,args 2>/dev/null | grep -E 'vllm-rs frontend|api_server|vllm serve' \
    | grep -v grep | cut -c1-160 | head -8
  echo "FRONTEND_RUST_BINARY=$(command -v vllm-rs 2>/dev/null || echo none)"
}

# `vllm-rs frontend --dry-run` runs the frontend's own startup checks on the
# exact --args-json the Python supervisor would hand it, with no engine and no
# sockets. It is the frontend's OWN verdict on our flag set, printed before a
# serve is attempted, so a rejected flag is a finding rather than a lost session.
preflight() {  # preflight <flags>
  [ "$FRONTEND" = rust ] || return 0
  local json rc
  echo "=== rust frontend preflight: --dry-run on the exact args-json ==="
  json=$(python3 /work/rust_preflight.py "$MODEL" $1 2>/results/rust-preflight.err \
    | grep '^ARGS_JSON ' | cut -c11-)
  if [ -z "$json" ]; then
    echo "RUST_DRYRUN=NO_ARGS_JSON"; tail -4 /results/rust-preflight.err
    return 1
  fi
  echo "ARGS_JSON_LEN=${#json}"
  VLLM_USE_RUST_FRONTEND=1 vllm-rs frontend --args-json "$json" --dry-run \
    > /results/rust-dryrun.json 2>&1
  rc=$?
  echo "RUST_DRYRUN_RC=$rc"
  tail -c 700 /results/rust-dryrun.json
  echo
  return $rc
}

start_serve() {  # start_serve <flags>
  local flags="$1"
  LOG="/results/serve-$ARM-$KIND-$FRONTEND.log"
  echo "=== vllm serve arm=$ARM kind=$KIND frontend=$FRONTEND bnb=@BNB@ ==="
  echo "SERVE_FLAGS $flags"
  vllm serve "$MODEL" $flags > "$LOG" 2>&1 &
  SERVE_PID=$!
  echo "SERVE_PID=$SERVE_PID"
  sleep 5
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then
    echo "SERVE_PID_DEAD_IMMEDIATELY"; tail -40 "$LOG"; return 1
  fi
  wait_health || { tail -60 "$LOG"; return 1; }
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > "/results/clocks-loaded-$ARM-$KIND-$FRONTEND.txt" 2>&1
  frontend_proof
  for p in $(pgrep -f 'VLLM::Worker_TP' 2>/dev/null | head -1); do
    echo "WORKER_ENV pid=$p $(tr '\0' '\n' < /proc/$p/environ 2>/dev/null \
      | grep -E '^(VLLM_HC_AR_FUSION|VLLM_ROWGATE_FUSION|VLLM_MOE_OUTPUT_ALIAS|VLLM_ROCM_DENSE_GEMM_PATH_N|VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION|VLLM_USE_RUST_FRONTEND)=' \
      | sort | tr '\n' ' ')"
  done
  grep -E "hc_combine_norm_ar|fallback_hc_ar|rowgate" "$LOG" | head -4 || true
}

stop_serve() {
  local p
  kill -TERM -- "-$SERVE_PID" 2>/dev/null
  for i in $(seq 1 120); do alive "$SERVE_PID" || break; sleep 1; done
  kill -KILL -- "-$SERVE_PID" 2>/dev/null
  kill_serves
  # The Rust frontend is a child of the serve process; make sure it is gone too.
  pkill -KILL -f -- 'vllm-rs frontend' 2>/dev/null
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

@CELL_ARGS@

run_pass() {  # run_pass <cell> <pass> <seed>
  local cell="$1" pass="$2" seed="$3"
  if [ "${SERVE_OK:-0}" = 1 ] && ! kill -0 "$SERVE_PID" 2>/dev/null; then
    echo "PASS_${cell}_${pass}_RC=3 SERVE_DEAD — stopping the campaign here"
    tail -25 "$LOG"
    SERVE_OK=0
    kill "$SAMPLER" 2>/dev/null
    exit 1
  fi
  local out="/results/$ARM-$KIND-$FRONTEND-$cell-p$pass"
  local log="/results/$ARM-$KIND-$FRONTEND-$cell-p$pass.log"
  local args
  args="$(cell_args "$cell")"
  [ -n "$args" ] || { echo "PASS_${cell}_${pass}_RC=2 UNKNOWN_CELL"; return 2; }
  echo "=== PASS $cell/$pass arm=$ARM kind=$KIND frontend=$FRONTEND seed=$seed ($(date -u +%FT%TZ)) ==="
  local t0 t1
  t0=$(date +%s)
  # shellcheck disable=SC2086
  timeout -k 30 @PASSTIMEOUT@ /work/av/bin/aiperf profile @AIPERF@ --random-seed "$seed" $args \
    --output-artifact-dir "$out" > "$log" 2>&1
  local rc=$?
  t1=$(date +%s)
  echo "PASS_${cell}_${pass}_RC=$rc WALL_S=$((t1 - t0))"
  python3 /work/summarize.py "$out" "$ARM-$KIND-$FRONTEND-$cell-p$pass" 2>&1 | tail -16
}

coherence() {
  echo "=== coherence: arithmetic/comprehension battery (greedy, n=1,8,16) ==="
  timeout -k 30 2400 python3 /work/decprobe.py --mode stats --tag "$ARM-$FRONTEND" \
    --ns 1,8,16 --reps 2 --max-tokens 12 --out /results/probe
  echo "DEGEN_RC=$?"
}

utf8_check() {
  echo "=== UTF-8 across chunk boundaries (French text, interval 1/2/3) ==="
  # Two prompts: the Python-frontend arm ran `default` at 120 tokens, so the
  # Rust arm repeats it byte for byte for comparability, then `french` forces
  # an accent-dense answer (the model otherwise streams an English reasoning
  # trace and only quotes accented characters).
  timeout -k 30 300 python3 /work/utf8probe.py --prompt default --max-tokens 120
  echo "UTF8_RC_default=$?"
  timeout -k 30 300 python3 /work/utf8probe.py --prompt french --max-tokens 300
  echo "UTF8_RC_french=$?"
}

report_failure() {
  cp "$LOG" /results/serve-failed.log 2>/dev/null
  echo "--- failure root cause (first 40 lines mentioning an error):"
  grep -nE "ERROR |Error|error:|ValueError|AssertionError|RuntimeError|MemoryError" "$LOG" \
    | cut -c1-400 | head -20
  echo "--- end of the failing serve log:"
  tail -40 "$LOG"
}

SERVE_OK=0
FLAGSET=prod
if [ "$FRONTEND" = rust ] && ! preflight "@SERVE@"; then
  echo "PROD_FLAGSET_REJECTED_BY_RUST_FRONTEND"
  FLAGSET=no-tool-flags
  preflight "@SERVE_NOTOOL@" || echo "RUST_DRYRUN_ALSO_FAILED_ON_NO_TOOL_FLAGSET"
  start_serve "@SERVE_NOTOOL@" || { report_failure; echo "FATAL: rust serve never healthy"; kill "$SAMPLER" 2>/dev/null; exit 1; }
fi
if [ "$FLAGSET" != prod ]; then
  :
elif ! start_serve "@SERVE@"; then
  report_failure
  # One retry with ONLY the tool-parser pair dropped, and it is reported: a
  # frontend that cannot take production's flag set is a finding, not a reason
  # to hide the flag difference.
  echo "RETRY_WITHOUT_TOOL_FLAGS"
  stop_serve >/dev/null 2>&1 || true
  FLAGSET=no-tool-flags
  start_serve "@SERVE_NOTOOL@" || { report_failure; echo "FATAL: serve never healthy on either flag set"; kill "$SAMPLER" 2>/dev/null; exit 1; }
fi
SERVE_OK=1
echo "SERVE_FLAGSET=$FLAGSET"

@RUN_PASSES@

if [ "@KIND@" = "small" ]; then utf8_check; fi
coherence
stop_serve || true
kill "$SAMPLER" 2>/dev/null
echo "=== clocks AFTER ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-after.txt 2>&1
echo "=== results tree ==="
ls -la /results
echo "=== SESSION END arm=$ARM kind=$KIND frontend=$FRONTEND flagset=$FLAGSET ==="
exit 0
'''

TEMPLATE = """\
# Prefill TP=1 / small-request frontend A/B -- arm = @ARM@, kind = @KIND@,
# frontend = @FRONTEND@.
#
# ONE session per (arm, kind, frontend): its own serve on production's flag set,
# two passes per cell with a different seed per pass, then the coherence
# battery. NUMA is pinned because two sessions on one hive interfere on the
# load-to-first-pass transition (measured in the three-image benchmark).
owner = "aviallon"
gpus = @GPUS@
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
    ap.add_argument("--kind", required=True, choices=sorted(FORMS))
    ap.add_argument("--arm", default="w4a8", choices=sorted(ARMS))
    ap.add_argument("--frontend", default="python", choices=("python", "rust"))
    ap.add_argument("--tp", type=int, default=2)
    # TP=1 does not fit production's KV budget: one card's KV cache for the
    # model's declared 1 048 576-token length is 20.91 GiB against 17.53 GiB
    # available (measured, evidence-pf-small/ps-pf-tp1-failed). The prompt
    # lengths here are 16 K, so a cap that fits changes nothing this campaign
    # measures -- and it is reported as the flag it is.
    ap.add_argument("--max-model-len", type=int, default=None)
    # The Rust-frontend arm ships the same package plus one file, so it is a
    # different tag with its own digest (Dockerfile.rust-frontend).
    ap.add_argument("--image", default="", help="override the arm image")
    ap.add_argument("--out", required=True)
    ap.add_argument("--numa", type=int, default=1, choices=(0, 1))
    ap.add_argument("--cpu", default="10")
    ap.add_argument("--memory", default="96Gi")
    ap.add_argument("--deadline", type=int, default=5400)
    ap.add_argument("--pass-timeout", default="1800")
    a = ap.parse_args()

    arm, form = dict(ARMS[a.arm]), FORMS[a.kind]
    if a.image:
        arm["image"] = a.image
    if a.arm == "bf16-upstream" and a.tp == 1:
        raise SystemExit("bf16 cannot be served at TP=1: 35 B bf16 is ~70 GB/card")
    if a.frontend == "rust" and a.arm != "w4a8":
        raise SystemExit("the Rust-frontend arm only exists on the campaign image")
    # A TP=1 serve claims one card; TP=2 claims two. The claim count is what
    # Kueue counts, so it has to match the serve.
    gpus = 1 if a.tp == 1 else 2
    maxlen = f"--max-model-len {a.max_model_len}" if a.max_model_len else ""
    serve = (
        SERVE_FLAGS.replace("@TP@", str(a.tp))
        .replace("@BNB@", form["bnb"])
        .replace("@MAXLEN@", maxlen)
    )
    serve = " ".join(serve.split())
    serve_notool = " ".join(serve.replace(TOOL_FLAGS, "").split())

    runs = []
    cases = [
        f'    {cell}) echo "{args}" ;;' for cell, args in form["cells"]
    ]
    cell_args = "cell_args() {\n  case \"$1\" in\n" + "\n".join(cases) + "\n  esac\n}"
    # One distinct --random-seed per (cell, pass), and the SAME set in both
    # frontend sessions: within a session no pass can be a prefix-cache hit of
    # another cell (the first pass of the first cell did exactly that in the
    # Python session: it measured a cold prompt at 336 ms TTFT while the next
    # cells reused its prompts and saw 180 ms), and across the two arms the
    # prompts are identical so the A/B compares like with like.
    for idx, (cell, _) in enumerate(form["cells"], start=1):
        for i in (1, 2):
            runs.append(f'run_pass "{cell}" {i} {idx * 100 + i}')
    body = (
        SCRIPT.replace("@ARM@", a.arm)
        .replace("@KIND@", a.kind)
        .replace("@TAG@", arm["tag"])
        .replace("@FRONTEND@", a.frontend)
        .replace("@FRONTEND_EXPORT@",
                 "export VLLM_USE_RUST_FRONTEND=1" if a.frontend == "rust"
                 else ": # Python frontend (VLLM_USE_RUST_FRONTEND unset)")
        .replace("@MODEL@", arm["model"])
        .replace("@IMAGE@", arm["image"])
        .replace("@BNB@", form["bnb"])
        .replace("@SERVE@", serve)
        .replace("@SERVE_NOTOOL@", serve_notool)
        .replace("@RUN_PASSES@", "\n".join(runs))
        .replace("@CELL_ARGS@", cell_args)
        .replace("@AIPERF@", AIPERF)
        .replace("@PASSTIMEOUT@", a.pass_timeout)
        .replace("@DECPROBE@", (THREE_IMAGE / "decprobe.py").read_text().strip("\n"))
        .replace("@UTF8PROBE@", (PAYLOADS / "utf8probe.py").read_text().strip("\n"))
        .replace("@RUSTPREFLIGHT@", (PAYLOADS / "rust_preflight.py").read_text().strip("\n"))
        .replace("@SUMMARIZE@", (PAYLOADS / "summarize.py").read_text().strip("\n"))
    )
    for cell, args in form["cells"]:
        body = body.replace(f"@CELL_{cell}@", args)
    if "'''" in body:
        raise SystemExit("session body would break the TOML literal string")
    out = (
        TEMPLATE.replace("@SCRIPT@", body.strip("\n"))
        .replace("@ARM@", a.arm)
        .replace("@KIND@", a.kind)
        .replace("@FRONTEND@", a.frontend)
        .replace("@IMAGE@", arm["image"])
        .replace("@NUMA@", str(a.numa))
        .replace("@GPUS@", str(gpus))
        .replace("@CPU@", a.cpu)
        .replace("@MEMORY@", a.memory)
        .replace("@DEADLINE@", str(a.deadline))
    )
    pathlib.Path(a.out).write_text(out)
    print(
        f"wrote {a.out} ({len(out)} bytes) arm={a.arm} kind={a.kind} "
        f"frontend={a.frontend} tp={a.tp} gpus={gpus} numa={a.numa}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
