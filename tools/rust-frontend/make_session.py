#!/usr/bin/env python3
"""Emit one gpu-test session TOML that measures the Python frontend and the Rust
frontend in the SAME pod, one after the other.

Why one session and not two: the two arms must be measured on the same hives, at
the same clocks, on the same day, and the NUMA pin is exclusive — a second
session would either wait for this one or share its NUMA (measured co-tenancy
cost: 0.35 %, see research/w4a8-c8-harvest/PREFILL-TP1-AND-SMALL-REQ.md §4.3).
The pod pins `numaNode == 1` through a DRA CEL selector because the deployed
service holds the NUMA-0 cards.

Per arm, in order: the frontend's own dry-run verdict (Rust only), the serve, the
first request (where a frontend that cannot decode the engine's first output
dies), the greedy text probe (token ids, both frontends), the tool-call /
reasoning battery, the aiperf passes of the kind, the coherence battery, then a
clean stop. After both arms a comparison section prints the cross-frontend
verdicts — same tokens, same tool calls.

Kinds:
  small    TP=2, --max-num-batched-tokens 2048, 2 048-token prompts, 256 forced
           output tokens, concurrency 1 / 16 / 64
  prefill  TP=2, --max-num-batched-tokens 16384, one 16 384-token cold prompt,
           64 output tokens

The payload travels as one base64 tarball in a single shell assignment: the
session harness indents the body by 14 columns, which silently breaks a heredoc
terminator (learned in tools/toolcall-repro/gpu-test).

Usage: make_session.py --kind small --image <ref> --out specs/x.toml
"""

from __future__ import annotations

import argparse
import base64
import io
import pathlib
import tarfile

HERE = pathlib.Path(__file__).resolve().parent
PAYLOAD = HERE / "payload"
REPO = HERE.parent.parent
MODEL = "/srv/models/Qwen4-35B-A3B-W4A8"

# Production's serving flags, verbatim, with the two variables this campaign
# turns (the tensor-parallel size and --max-num-batched-tokens).
# `--reasoning-parser qwen4` is the one flag ADDED, for the tool-call/reasoning
# battery: production serves without it, so its chain of thought lands in
# `content`. It is a frontend-side parse switch and cannot move token throughput.
SERVE = (
    "--tensor-parallel-size 2 --trust-remote-code "
    "--served-model-name qwen4-speed --port 8123 "
    "--max-num-seqs 128 --async-scheduling --enable-prefix-caching "
    "--seed 42 --generation-config=auto --gpu-memory-utilization 0.95 "
    "--max-num-batched-tokens @BNB@ --optimization-level 3 "
    "-cc.cudagraph_mode=FULL_DECODE_ONLY --max-cudagraph-capture-size 256 "
    "-cc.pass_config.fuse_norm_quant=True "
    "--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4"
)

AIPERF = (
    "--model qwen4-speed --streaming --endpoint-type chat "
    '--tokenizer "$MODEL" --tokenizer-trust-remote-code '
    "--url http://127.0.0.1:8123 --use-server-token-count "
    "--ui none --export-level records"
)

FORMS = {
    # Probe-only: the survival/identity/tool-call battery, no aiperf passes.
    "e2e": {
        "bnb": "2048",
        "isl": "2048",
        "osl": "256",
        "cells": [],
    },
    "small": {
        "bnb": "2048",
        "isl": "2048",
        "osl": "256",
        "cells": [
            ("c1", "1", "8", "2"),
            ("c16", "16", "32", "16"),
            ("c64", "64", "128", "16"),
        ],
    },
    "prefill": {
        "bnb": "16384",
        "isl": "16384",
        "osl": "64",
        # aiperf refuses --warmup-request-count 0, so the warmup request is a
        # fourth UNIQUE 16 K prompt: with --isl-stddev 0 every request is a
        # distinct random 16 K prompt, so nothing in a pass is a cache hit.
        "cells": [("pf", "1", "4", "1")],
    },
}

SCRIPT = r"""
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
ARM=@TAG@; KIND=@KIND@; MODEL="@MODEL@"; PORT=8123; P=/work/payload
mkdir -p "$P" /results
PAYLOAD_B64='@PAYLOAD_B64@'
printf '%s' "$PAYLOAD_B64" | base64 -d | tar -xzf - -C "$P"
ls -l "$P"
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent (host_mounts)"; exit 1; }

echo "=== identity ==="
date -u +%FT%TZ
echo "kind=$KIND image=@IMAGE@"
python3 "$P/identity.py" "$MODEL"
echo "=== the engine's field order, on the shipped code ==="
PYTHONPATH="$P" python3 -c "import sys; sys.path.insert(0, '$P'); import test_engine_core_output_fields as t; t.test_engine_core_output_fields_only_grow_at_the_end(); t.test_progress_fields_are_the_last_slots_on_the_wire(); print('FIELD_ORDER_TESTS_PASS')"
echo "FIELD_ORDER_RC=$?"

echo "=== aiperf (pinned 0.14.0, the campaign's instrument) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install aiperf==0.14.0 xgrammar >> /results/aiperf-install.log 2>&1
/work/av/bin/aiperf --version 2>&1 | tail -1

echo "=== clocks BEFORE any GPU work ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-before.txt 2>&1
grep -E "sclk|mclk|Temperature|GPU use" /results/clocks-before.txt | head -12

(
  for i in $(seq 1 3600); do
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
  grep -nE "GPU KV cache size|Model loading took|Available KV cache" "$LOG" | cut -c1-200 | head -8
  echo "SERVE_LOG_LINES=$(wc -l < "$LOG")"
}

# Which frontend is on the wire: the process table, not the flag we passed.
frontend_proof() {
  echo "--- frontend processes (proof of who serves HTTP):"
  ps -eo pid,args 2>/dev/null | grep -E 'vllm-rs frontend|vllm serve' \
    | grep -v grep | cut -c1-150 | head -6
  echo "FRONTEND_RUST_BINARY=$(command -v vllm-rs 2>/dev/null || echo none)"
}

preflight() {
  [ "$FRONTEND" = rust ] || return 0
  local json rc
  echo "=== rust frontend preflight: --dry-run on the exact args-json ==="
  json=$(python3 "$P/rust_preflight.py" "$MODEL" $1 2>"/results/rust-preflight-$FRONTEND.err" \
    | grep '^ARGS_JSON ' | cut -c11-)
  if [ -z "$json" ]; then
    echo "RUST_DRYRUN=NO_ARGS_JSON"; tail -4 "/results/rust-preflight-$FRONTEND.err"
    return 1
  fi
  echo "ARGS_JSON_LEN=${#json}"
  VLLM_USE_RUST_FRONTEND=1 vllm-rs frontend --args-json "$json" --dry-run \
    > "/results/rust-dryrun-$FRONTEND.json" 2>&1
  rc=$?
  echo "RUST_DRYRUN_RC=$rc"
  tail -c 600 "/results/rust-dryrun-$FRONTEND.json"
  echo
  return $rc
}

start_serve() {
  LOG="/results/serve-$KIND-$FRONTEND.log"
  echo "=== vllm serve kind=$KIND frontend=$FRONTEND ==="
  if [ "$FRONTEND" = rust ]; then
    env VLLM_USE_RUST_FRONTEND=1 vllm serve "$MODEL" $1 > "$LOG" 2>&1 &
  else
    env -u VLLM_USE_RUST_FRONTEND vllm serve "$MODEL" $1 > "$LOG" 2>&1 &
  fi
  SERVE_PID=$!
  echo "SERVE_PID=$SERVE_PID"
  sleep 5
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then
    echo "SERVE_PID_DEAD_IMMEDIATELY"; tail -40 "$LOG"; return 1
  fi
  wait_health || { tail -60 "$LOG"; return 1; }
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > "/results/clocks-loaded-$KIND-$FRONTEND.txt" 2>&1
  frontend_proof
}

stop_serve() {
  [ -n "${SERVE_PID:-}" ] || return 0
  kill -TERM -- "-$SERVE_PID" 2>/dev/null
  for i in $(seq 1 120); do alive "$SERVE_PID" || break; sleep 1; done
  kill -KILL -- "-$SERVE_PID" 2>/dev/null
  kill_serves
  pkill -KILL -f -- 'vllm-rs frontend' 2>/dev/null
  for i in $(seq 1 30); do
    [ -z "$(pgrep -f -- 'python3 /usr/local/bin/vllm serve' 2>/dev/null)" ] && break
    sleep 1
  done
  wait "$SERVE_PID" 2>/dev/null
  SERVE_PID=""
  for i in $(seq 1 90); do
    if vram_released; then echo "VRAM_RELEASED_AFTER=${i}0s"; return 0; fi
    sleep 10
  done
  echo "FATAL: VRAM not released after 15 min"
  return 1
}

# The three things the repair must show, in this order: the frontend SURVIVES the
# engine's first output, it agrees token for token with the other frontend, and
# its tool calls parse. Every probe writes its own JSON into /results, so the
# comparison at the end is between files, not between memories.
e2e_probe() {
  echo "=== first request + greedy text probe ($FRONTEND) ==="
  timeout -k 30 900 python3 "$P/textprobe.py" run "/results/text-$KIND-$FRONTEND.json"
  echo "TEXTPROBE_RC=$?"
  echo "=== same tokens? the chat route, with token ids ($FRONTEND) ==="
  timeout -k 30 900 python3 "$P/chatprobe.py" run "/results/chat-$KIND-$FRONTEND.json"
  echo "CHATPROBE_RC=$?"
  echo "=== tool calls / reasoning battery ($FRONTEND) ==="
  VLLM_BASE="http://127.0.0.1:$PORT" VLLM_MODEL=qwen4-speed \
    REPORT_PATH="/results/toolcall-$KIND-$FRONTEND.json" \
    timeout -k 30 1800 python3 "$P/probe_service.py" > "/results/toolcall-$KIND-$FRONTEND.log" 2>&1
  echo "TOOLCALL_RC=$?"
  grep -E 'VIOLATIONS|^wrote ' "/results/toolcall-$KIND-$FRONTEND.log" | tail -8
}

cell_args() {
  case "$1" in
@CELL_ARGS@
  esac
}

run_pass() {
  local cell="$1" pass="$2" seed="$3"
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then
    echo "PASS_${cell}_${pass}_RC=3 SERVE_DEAD - stopping this arm here"
    tail -25 "$LOG"
    return 1
  fi
  local out="/results/$KIND-$FRONTEND-$cell-p$pass"
  local log="/results/$KIND-$FRONTEND-$cell-p$pass.log"
  local args; args="$(cell_args "$cell")"
  [ -n "$args" ] || { echo "PASS_${cell}_${pass}_RC=2 UNKNOWN_CELL"; return 2; }
  echo "=== PASS $cell/$pass kind=$KIND frontend=$FRONTEND seed=$seed ($(date -u +%FT%TZ)) ==="
  local t0 t1
  t0=$(date +%s)
  timeout -k 30 1800 /work/av/bin/aiperf profile @AIPERF@ --random-seed "$seed" $args \
    --output-artifact-dir "$out" > "$log" 2>&1
  local rc=$?
  t1=$(date +%s)
  echo "PASS_${cell}_${pass}_RC=$rc WALL_S=$((t1 - t0))"
  python3 "$P/summarize.py" "$out" "$KIND-$FRONTEND-$cell-p$pass" 2>&1 | tail -14
  return $rc
}

coherence() {
  echo "=== coherence: arithmetic battery (greedy, n=1,8,16) $FRONTEND ==="
  timeout -k 30 2400 python3 "$P/decprobe.py" --mode stats --tag "$ARM-$FRONTEND" \
    --ns 1,8,16 --reps 2 --max-tokens 12 --out "/results/probe-$FRONTEND"
  echo "DEGEN_RC=$?"
}

report_failure() {
  cp "$LOG" "/results/serve-failed-$KIND-$FRONTEND.log" 2>/dev/null
  echo "--- first lines of $LOG mentioning an error:"
  grep -nE "ERROR |Error|error:|ValueError|AssertionError|RuntimeError" "$LOG" | cut -c1-400 | head -20
  echo "--- end of the failing serve log:"
  tail -40 "$LOG"
}

arm() {
  FRONTEND="$1"
  echo "############ ARM $FRONTEND ($(date -u +%FT%TZ)) ############"
  if ! preflight "@SERVE@"; then
    echo "PROD_FLAGSET_REJECTED_BY_RUST_FRONTEND"
    report_failure
    return 1
  fi
  if ! start_serve "@SERVE@"; then
    report_failure
    return 1
  fi
  e2e_probe
  if [ -n "@CELLS@" ]; then
    local i=0
    for cell in @CELLS@; do
      i=$((i + 1))
      run_pass "$cell" 1 $((i * 100 + 1)) || break
      run_pass "$cell" 2 $((i * 100 + 2)) || break
    done
    coherence
  else
    echo "no perf cells in this kind: probes only"
  fi
  stop_serve
  return 0
}

# ---- the mutation arm -------------------------------------------------------
# Put the defect back on the SHIPPED image and watch it bite: the field-order
# test must fail, and a Rust serve must die on the engine's first output with the
# decoder error the operator reported. Then restore the file and re-check. A fix
# that is not the thing the failure depended on cannot pass this.
mutation_probe() {
  local PKGDIR
  PKGDIR=$(python3 -c 'import importlib.util,os;print(os.path.dirname(importlib.util.find_spec("vllm").origin))')
  echo "############ MUTATION: two fields back at positions 11-12 ############"
  install -m 0644 "$P/engine_mid_insert.py" "$PKGDIR/v1/engine/__init__.py"
  find "$PKGDIR" -name __pycache__ -prune -exec rm -rf {} +
  python3 "$P/identity.py" "$MODEL" | grep -E 'engine_init_sha256|EngineCoreOutput_fields'
  if PYTHONPATH="$P" python3 -c "import sys; sys.path.insert(0, '$P'); import test_engine_core_output_fields as t; t.test_engine_core_output_fields_only_grow_at_the_end(); print('FIELD_ORDER_TESTS_PASS')"; then
    echo "MUTATION_NOT_DETECTED=1 (the field-order test is blind)"
  else
    echo "MUTATION_DETECTED_BY_FIELD_ORDER_TEST=1"
  fi
  LOG_MUT="/results/serve-mutation.log"
  env VLLM_USE_RUST_FRONTEND=1 vllm serve "$MODEL" @SERVE@ > "$LOG_MUT" 2>&1 &
  MUT_PID=$!
  local ok=0
  for i in $(seq 1 900); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ok=1; break; fi
    kill -0 "$MUT_PID" 2>/dev/null || break
    sleep 2
  done
  echo "MUTATION_SERVE_HEALTH_OK=$ok"
  if [ "$ok" = 1 ]; then
    echo "=== one chat request against the mutated engine ==="
    curl -s -m 300 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
      -H 'Content-Type: application/json' \
      -d '{"model":"qwen4-speed","messages":[{"role":"user","content":"Say hi."}],"max_tokens":8,"temperature":0}' \
      -o "/results/mutation-response.json" -w 'HTTP_STATUS=%{http_code}\n' || echo "CURL_FAILED"
    sleep 8
  fi
  echo "--- the decoder error, from the serve log:"
  grep -nE 'failed to decode output message|expected u32|permanently unhealthy|died with exit code' \
    "$LOG_MUT" | cut -c1-300 | head -6
  if grep -qE 'expected u32|failed to decode output message' "$LOG_MUT"; then
    echo "MUTATION_CRASH_REPRODUCED=1"
  else
    echo "MUTATION_CRASH_REPRODUCED=0 (the mutation did not bite: check the arm)"
  fi
  kill -TERM -- "-$MUT_PID" 2>/dev/null
  for i in $(seq 1 120); do alive "$MUT_PID" || break; sleep 1; done
  kill -KILL -- "-$MUT_PID" 2>/dev/null
  kill_serves
  pkill -KILL -f -- 'vllm-rs frontend' 2>/dev/null
  wait "$MUT_PID" 2>/dev/null
  for i in $(seq 1 90); do vram_released && break; sleep 10; done
  echo "=== restoring the shipped engine file ==="
  install -m 0644 "$P/engine_fixed.py" "$PKGDIR/v1/engine/__init__.py"
  find "$PKGDIR" -name __pycache__ -prune -exec rm -rf {} +
  python3 "$P/identity.py" "$MODEL" | grep -E 'engine_init_sha256|EngineCoreOutput_fields'
  if PYTHONPATH="$P" python3 -c "import sys; sys.path.insert(0, '$P'); import test_engine_core_output_fields as t; t.test_engine_core_output_fields_only_grow_at_the_end(); t.test_progress_fields_are_the_last_slots_on_the_wire(); print('FIELD_ORDER_TESTS_PASS')"; then
    echo "RESTORED_AND_PASSING=1"
  else
    echo "RESTORED_AND_PASSING=0"
  fi
}

arm python
PY_RC=$?
arm rust
RS_RC=$?
mutation_probe
echo "ARM_RC_python=$PY_RC ARM_RC_rust=$RS_RC"

echo "=== CROSS-FRONTEND VERDICT ($KIND) ==="
python3 "$P/textprobe.py" compare \
  "/results/text-$KIND-python.json" "/results/text-$KIND-rust.json"
echo "SAME_TOKENS_RC=$?"
if [ -s "/results/chat-$KIND-rust.json" ]; then
  python3 "$P/chatprobe.py" compare \
    "/results/chat-$KIND-python.json" "/results/chat-$KIND-rust.json"
  echo "SAME_TOKEN_IDS_RC=$?"
else
  echo "SAME_TOKEN_IDS_RC=4 NO_RUST_CHAT_PROBE"
fi
if [ -s "/results/toolcall-$KIND-rust.json" ]; then
  python3 "$P/compare_toolcalls.py" \
    "/results/toolcall-$KIND-python.json" "/results/toolcall-$KIND-rust.json"
  echo "SAME_TOOLCALLS_RC=$?"
else
  echo "SAME_TOOLCALLS_RC=4 NO_RUST_TOOLCALL_REPORT (the Rust arm produced none)"
fi

kill "$SAMPLER" 2>/dev/null
echo "=== clocks AFTER ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-after.txt 2>&1
echo "=== results tree ==="
ls -la /results | head -40
echo "=== SESSION END kind=$KIND py_rc=$PY_RC rs_rc=$RS_RC ==="
exit 0
"""

TEMPLATE = """\
# Rust vs Python frontend, kind = @KIND@.
#
# One pod, two serves, in order python then rust, both measured on the same
# hives and clocks. Pinned to NUMA 1: the deployed service holds the NUMA-0
# cards, and one job per NUMA keeps the 0.35 % co-tenancy cost out of the
# comparison.
owner = "aviallon"
gpus = 2
lock_clocks = true
image = "@IMAGE@"
active_deadline_seconds = @DEADLINE@
results = true
cpu = "16"
memory = "120Gi"
shm_size = "16Gi"
ttl_seconds_after_finished = 86400
device_selectors = ['device.attributes["gpu.amd.com"].numaNode == 1']
host_mounts = [
  { path = "/srv/models", mount_path = "/srv/models", read_only = true },
]

env = { VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS = "0" }

script = '''
@SCRIPT@
'''"""


ENGINE = REPO / "vllm/v1/engine/__init__.py"
APPENDED = (
    "    # Only set on partial-prefill outputs of requests with return_progress.\n"
    "    # Appended last so `array_like` positional serialization stays compatible.\n"
    "    num_computed_tokens: int | None = None\n"
    "    num_cached_tokens: int | None = None\n"
)
ANCHOR = "    prefill_stats: PrefillStats | None = None\n"


def mid_insert_variant() -> bytes:
    """The shipped engine with the two progress fields back at positions 11-12.

    This is what `102350d21b` wrote and what the delivered image has: the exact
    defect, kept here so a session can put it back on the real image and watch
    the Rust frontend die on it (the mutation arm), instead of trusting a claim
    that the append is the fix.
    """
    src = ENGINE.read_text()
    if src.count(APPENDED) != 1 or src.count(ANCHOR) != 1:
        raise SystemExit(
            "engine file shape changed: cannot build the mid-insert variant"
        )
    # Drop the appended block (and the blank line before it), then re-insert the
    # two fields right after `prefill_stats`, in the order 102350d21b used.
    broken = src.replace("\n" + APPENDED, "")
    inserted = (
        ANCHOR
        + "    # Only set on partial-prefill outputs of requests with return_progress.\n"
        + "    num_computed_tokens: int | None = None\n"
        + "    num_cached_tokens: int | None = None\n"
    )
    return broken.replace(ANCHOR, inserted).encode()


def tarball() -> str:
    files = {p.name: p.read_bytes() for p in sorted(PAYLOAD.glob("*.py"))}
    files["test_engine_core_output_fields.py"] = (
        REPO / "tests/v1/engine/test_engine_core_output_fields.py"
    ).read_bytes()
    files["engine_fixed.py"] = ENGINE.read_bytes()
    files["engine_mid_insert.py"] = mid_insert_variant()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=sorted(FORMS))
    ap.add_argument("--image", required=True)
    ap.add_argument("--tag", default="rustfix")
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline", type=int, default=9000)
    a = ap.parse_args()

    form = FORMS[a.kind]
    cells = [c[0] for c in form["cells"]]
    cell_args = "\n".join(
        f'    {cell}) echo "--concurrency {c} --request-count {n} '
        f"--warmup-request-count {w} --isl {form['isl']} --isl-stddev 0 "
        f'--osl {form["osl"]} --extra-inputs min_tokens:{form["osl"]}" ;;'
        for cell, c, n, w in form["cells"]
    )
    serve = " ".join(SERVE.replace("@BNB@", form["bnb"]).split())
    body = (
        SCRIPT.replace("@TAG@", a.tag)
        .replace("@KIND@", a.kind)
        .replace("@MODEL@", MODEL)
        .replace("@IMAGE@", a.image)
        .replace("@PAYLOAD_B64@", tarball())
        .replace("@SERVE@", serve)
        .replace("@CELLS@", " ".join(cells))
        .replace("@CELL_ARGS@", cell_args)
        .replace("@AIPERF@", AIPERF)
    )
    if "'''" in body:
        raise SystemExit("session body would break the TOML literal string")
    out = (
        TEMPLATE.replace("@SCRIPT@", body.strip("\n"))
        .replace("@KIND@", a.kind)
        .replace("@IMAGE@", a.image)
        .replace("@DEADLINE@", str(a.deadline))
    )
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(out)
    print(f"wrote {a.out} ({len(out)} bytes) kind={a.kind} cells={cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
