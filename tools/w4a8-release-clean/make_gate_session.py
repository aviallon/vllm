#!/usr/bin/env python3
"""Render the release gates as gpu-test sessions for ONE image.

This is `tools/w4a8-release-plugin/make_gate_session.py`, kept as a copy rather
than edited in place: the `justai4` gates' evidence is what its rendered specs
mean, so they must keep rendering the same bytes. Two things change here, both
for the image that carries NO plugin:

  * the identity block asserts the ABSENCE of the plugin -- no `gfx90a` entry
    point, no `vllm_gfx90a_plugin` module, and `op_registry_oot` still empty
    after vLLM's own `load_general_plugins()` has run -- instead of asserting
    its presence;
  * it also prints the served ROUTING TOP-K predicate, which is the fact this
    release turns on and a kernel census can only infer: c35e338b18 dropped
    `aiter_topk_usable()` (7b78f7aa88 moved that veto into the order-80
    `register_oot_aiter_gate` hook, closed only by the plugin), so with no
    plugin installed the gate is OPEN and AITER may serve the routing top-k on
    gfx90a. `served_router_topk` names the function that would run.

The census list keeps `_gfx90a_router_gemv_kernel` and `wvSplitK_hf_sml_`, and
`census_expected.py` inverts the first one's verdict: zero is the pass.

Three forms, one Kueue job each (they are submitted one at a time: a session on
NUMA 1 must never share the hive with another, and the production service owns
NUMA 0):

  census   the numerics gates run on the GPU in-process (row-gate: bit-identical
           against the eager chain; hc-ar fused seam: bit-identical `out`, 1-ULP
           `y`), then TWO rocprofv3-traced serves -- one loading n=8 requests,
           one n=16 -- and the kernel census of both, per rank.
  degen    the degeneracy battery, n = 1,2,4,8,16, three reps (so n=8 is scored
           out of 24, the denominator the production figure is quoted in), plus
           the long-generation loop check.
  bench    aiperf, two passes of each form: c=1, c=8, c=16, c=64 (decode, the
           production flag set, --max-num-batched-tokens 4096), then a second
           serve at 16384 for the 16 K prefill with a different seed per pass so
           no prompt of pass 2 is a prefix-cache hit of pass 1.

Every session carries production's exact flag set and env (quoted from the live
pod, `BENCH-THREE-IMAGES.md` §6.1), so a number here is comparable to the ones
`justai150` reports. `--enforce-eager` appears nowhere.

Usage: make_gate_session.py --form census|degen|bench --image IMAGE --out SPEC.toml
"""

from __future__ import annotations

import argparse
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
HARVEST = HERE.parent / "w4a8-c8-harvest"
THREE = HERE.parent / "w4a8-three-image"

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

AIPERF = (
    '--model qwen4-speed --streaming --endpoint-type chat '
    '--tokenizer "$MODEL" --tokenizer-trust-remote-code '
    "--url http://127.0.0.1:8123 --use-server-token-count "
    "--ui none --export-level records"
)

#: The forms measured at 4 096 batched tokens, i.e. the decode ones. `--forms`
#: renders a subset of these (plus `prefill`, which needs its own serve).
DECODE_FORMS = ("c1", "c8", "c16", "c64")

# c=16 and c=64 are the two forms the production figure is quoted in; c=1 and
# c=8 are the mission's, and the prefill is the 16 K cold prompt.
FORMS = {
    "c1": (
        "4096",
        "--concurrency 1 --request-count 8 --warmup-request-count 2 "
        "--isl 1 --osl 2048 --shared-system-prompt-length 256 "
        "--extra-inputs min_tokens:2048 --itl-sla-ms 20",
    ),
    "c8": (
        "4096",
        "--concurrency 8 --request-count 32 --warmup-request-count 8 "
        "--isl 1 --osl 2048 --shared-system-prompt-length 256 "
        "--extra-inputs min_tokens:2048 --itl-sla-ms 20",
    ),
    "c16": (
        "4096",
        "--concurrency 16 --request-count 64 --warmup-request-count 16 "
        "--isl 1 --osl 2048 --shared-system-prompt-length 256 "
        "--extra-inputs min_tokens:2048 --itl-sla-ms 20",
    ),
    "c64": (
        "4096",
        "--concurrency 64 --request-count 256 --warmup-request-count 64 "
        "--isl 1 --osl 2048 --shared-system-prompt-length 256 "
        "--extra-inputs min_tokens:2048 --itl-sla-ms 20",
    ),
    "prefill": (
        "16384",
        "--concurrency 1 --request-count 3 --isl 16384 --isl-stddev 0 "
        "--osl 64 --extra-inputs min_tokens:64",
    ),
}

HEAD = r'''
set -uo pipefail
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# Production's two dense-linear switches, on in every W4A8 release since
# justai127. The fused hc-ar seam and the row-gate fusion are left at their
# defaults (both ON) -- that is what the release ships, so that is what runs.
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
MODEL=/srv/models/Qwen4-35B-A3B-W4A8
RPROF="$(command -v rocprofv3 || true)"
PORT=8123
mkdir -p /work /results/probe
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent (host_mounts)"; exit 1; }

echo "=== identity ==="
date -u +%FT%TZ
echo "form=@FORM@ image=@IMAGE@ tag=@TAG@"
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
python3 -c 'import torch; print("torch", torch.__version__, "devices", torch.cuda.device_count(), [
  (i, torch.cuda.get_device_properties(i).name, getattr(torch.cuda.get_device_properties(i),"gcnArchName","?"),
   round(torch.cuda.get_device_properties(i).total_memory/2**30,1)) for i in range(torch.cuda.device_count())])'
echo "rocprofv3: ${RPROF:-ABSENT}"
echo "=== the plugin: ABSENT, through vLLM's own loader (not just its registration) ==="
python3 - <<'PLUGEOF'
import importlib.metadata as m

eps = [(e.name, e.value, e.dist.version) for e in m.entry_points(group="vllm.general_plugins")]
print("entry_points vllm.general_plugins:", eps)
print("gfx90a entry present:", any(n == "gfx90a" for n, _, _ in eps))

import torch
import vllm.plugins as P
from vllm.model_executor.custom_op import op_registry_oot

print("op_registry_oot BEFORE loader:", op_registry_oot.get("GateLinear"))
print("op BEFORE loader:", hasattr(torch.ops.vllm, "gfx90a_router_gemv_dispatch"))
P.load_general_plugins()
oot = op_registry_oot.get("GateLinear")
print("op_registry_oot AFTER  loader:", f"{getattr(oot, '__module__', '?')}.{getattr(oot, '__name__', '?')}")
print("op AFTER  loader:", hasattr(torch.ops.vllm, "gfx90a_router_gemv_dispatch"))
try:
    import vllm_gfx90a_plugin  # noqa: F401
    print("plugin_importable: YES")
except ModuleNotFoundError:
    print("plugin_importable: NO")

# The gate this release moved: c35e338b18 names no device in the router and
# leaves the gfx90a veto to the order-80 hook. With no plugin, does AITER
# serve the routing top-k here?
import vllm._aiter_ops as A
from vllm.model_executor.layers.fused_moe.router import fused_topk_router as F
print("aiter_topk_usable_present:", hasattr(F, "aiter_topk_usable"))
print("aiter_fused_moe_enabled:", A.rocm_aiter_ops.is_fused_moe_enabled())
print("aiter_topk_gating_enabled:", A.rocm_aiter_ops.is_topk_gating_enabled())
print("aiter_topk_routing_enabled:", A.rocm_aiter_ops.is_topk_routing_enabled())
print("oot_aiter_gates:", dict(A._oot_aiter_gates) or "EMPTY (no plugin registered one)")
served = F.dispatch_topk_softmax_func(use_rocm_aiter=True)
print("served_router_topk:", f"{served.__module__}.{served.__name__}")
served_sig = F.dispatch_topk_sigmoid_func(use_rocm_aiter=True)
print("served_router_sigmoid:", f"{served_sig.__module__}.{served_sig.__name__}")
PLUGEOF

python3 - <<'IDEOF'
import hashlib, importlib.util, json, os
try:
    spec = importlib.util.find_spec("vllm_gfx90a_plugin")
except ModuleNotFoundError:
    spec = None
print("plugin_files", sorted(os.listdir(os.path.dirname(spec.origin))) if spec else "NO MODULE")
PKG = os.path.dirname(importlib.util.find_spec("vllm").origin) + "/"
print("pkg", PKG)
# The files the release's thirteen features touch. Their digests, not the
# version string, are the release identity.
for f in ("envs.py", "kernels/triton/ar_norm_quant.py",
          "kernels/triton/fused_sigmoid_gate_mul.py",
          "model_executor/layers/utils.py",
          "model_executor/layers/mhc.py",
          "model_executor/kernels/mhc/fused_seam.py",
          "model_executor/models/qwen3_moe.py",
          "model_executor/layers/fused_moe/modular_kernel.py",
          "models/qwen4_exp/amd/model.py",
          "models/qwen4_exp/amd/hyperconnection.py",
          "models/qwen4_exp/amd/ops/hc_ar.py",
          "tool_parsers/qwen4_engine_tool_parser.py",
          "distributed/device_communicators/quick_all_reduce.py"):
    p = PKG + f
    if os.path.exists(p):
        print("sha256", f, hashlib.sha256(open(p, "rb").read()).hexdigest())
    else:
        print("ABSENT", f)
print("rust_binary", "PRESENT" if os.path.exists(PKG + "vllm-rs") else "absent")
c = json.load(open("/srv/models/Qwen4-35B-A3B-W4A8/config.json"))
t = c.get("text_config", {})
print("arch", c.get("architectures"), "quant", json.dumps(c.get("quantization_config"))[:120])
IDEOF
sha256sum "$MODEL"/config.json

cat > /work/decprobe.py <<'DECPROBE'
@DECPROBE@
DECPROBE
cat > /work/client.py <<'CLIENT'
@CLIENT@
CLIENT
cat > /work/census.py <<'CENSUS'
@CENSUS@
CENSUS
cat > /work/census_expected.py <<'CEXP'
@CEXP@
CEXP
cat > /work/topk.py <<'TOPK'
@TOPK@
TOPK
@EXTRA_PAYLOADS@

echo "=== clocks BEFORE any GPU work ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-before.txt 2>&1
grep -E "sclk|mclk|Temperature|GPU use" /results/clocks-before.txt | head -12
# The VRAM each card holds before this session touches anything: production's
# share included, since it is not this session's to give back.
rocm-smi --showmeminfo vram 2>/dev/null \
  | grep -o "VRAM Total Used Memory (B): [0-9]*" > /results/vram-baseline.txt
echo "VRAM_BASELINE_CARDS=$(wc -l < /results/vram-baseline.txt)"

(
  for i in $(seq 1 3000); do
    echo "--- $(date -u +%FT%TZ)"
    rocm-smi --showuse --showmeminfo vram --showtemp --showclocks 2>&1
    sleep 5
  done
) > /results/gpu-sample.txt 2>&1 &
SAMPLER=$!
echo "SAMPLER_PID=$SAMPLER"

# Released means "back to what the box held before this session", per card --
# not "every card is empty": the production service keeps 67 GB on the cards of
# its own NUMA for the whole campaign, so a global `max(v) < 2 GiB` can never be
# true here and every stop_serve paid the full 15 minutes for nothing.
VRAM_BASELINE=/results/vram-baseline.txt
vram_released() {
  # This image ships no rocm-smi (`rocm-smi: command not found`, measured), so
  # the read below can never answer and every stop_serve would pay its full 15
  # minutes for nothing -- the same class of defect as the 0335 campaign's
  # "VRAM not released" loop. No instrument, no wait: teardown still waits for
  # the serve process to die, which is what actually frees the cards.
  command -v rocm-smi >/dev/null 2>&1 || return 0
  rocm-smi --showmeminfo vram 2>/dev/null | python3 -c '
import re, sys
now = [int(m) for m in re.findall(r"VRAM Total Used Memory \(B\): (\d+)", sys.stdin.read())]
base = [int(m) for m in re.findall(r"(\d+)$", open("/results/vram-baseline.txt").read(), re.M)]
if not now or len(base) != len(now):
    sys.exit(0 if now and max(now) < 2 * 2**30 else 1)
sys.exit(0 if all(n <= b + 2 * 2**30 for n, b in zip(now, base)) else 1)'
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

start_serve() {  # start_serve <tag> <flags> <traced 0|1>
  local tag="$1" flags="$2" traced="$3"
  LOG="/results/serve-$tag.log"
  echo "=== vllm serve tag=$tag traced=$traced ==="
  echo "SERVE_FLAGS $flags"
  if [ "$traced" = 1 ]; then
    [ -n "$RPROF" ] || { echo "FATAL: rocprofv3 absent, the census cannot be taken"; return 1; }
    mkdir -p "/results/trace-$tag"
    # --log-level fatal is not optional: at the default level rocprofv3 writes a
    # line per dispatch and the serve log reached 10.8 GB once.
    "$RPROF" --kernel-trace -f csv -d "/results/trace-$tag" --log-level fatal -- \
      vllm serve "$MODEL" $flags > "$LOG" 2>&1 &
  else
    vllm serve "$MODEL" $flags > "$LOG" 2>&1 &
  fi
  SERVE_PID=$!
  echo "SERVE_PID=$SERVE_PID"
  sleep 6
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then
    echo "SERVE_PID_DEAD_IMMEDIATELY"; tail -60 "$LOG"; return 1
  fi
  wait_health || { tail -80 "$LOG"; return 1; }
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > "/results/clocks-$tag-loaded.txt" 2>&1
  for p in $(pgrep -f 'VLLM::Worker_TP' 2>/dev/null | head -1); do
    echo "WORKER_ENV pid=$p $(tr '\0' '\n' < /proc/$p/environ 2>/dev/null \
      | grep -E '^(VLLM_HC_AR_FUSION|VLLM_ROWGATE_FUSION|VLLM_MHC_FUSED_SEAM|VLLM_ROCM_DENSE_GEMM_PATH_N|VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION)=' \
      | sort | tr '\n' ' ')"
  done
  echo "--- branch-proof lines (plugin / fused seam / rowgate / path N):"
  grep -nE "gfx90a plugin|gate_linear ->|hc_combine_norm_ar|fused regime|rowgate|dense GEMM path N ACTIVE" "$LOG" | head -8 || true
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
  if ! command -v rocm-smi >/dev/null 2>&1; then
    echo "VRAM_WAIT_SKIPPED=no rocm-smi in this image (no instrument, no claim)"
    sleep 60
    return 0
  fi
  for i in $(seq 1 90); do
    if vram_released; then echo "VRAM_RELEASED_AFTER=${i}0s"; return 0; fi
    sleep 10
  done
  echo "FATAL: VRAM not released after 15 min"
  return 1
}

aiperf_install() {
  echo "=== aiperf (pinned 0.14.0) ==="
  # py3.12, and NOT --system-site-packages: the image's interpreter is 3.14 and
  # aiperf 0.14.0's dataset_manager exits 1 under it ("Required service
  # dataset_manager died before registering"). Measured 2026-12-15: the same
  # invocation on a 3.12 venv starts the service and reaches the HTTP phase.
  uv venv /work/av --python 3.12 > /results/aiperf-install.log 2>&1
  VIRTUAL_ENV=/work/av uv pip install --python /work/av/bin/python aiperf==0.14.0 xgrammar \
    >> /results/aiperf-install.log 2>&1
  echo "AIPERF_INSTALL_RC=$?"
  echo "XGRAMMAR=$(VIRTUAL_ENV=/work/av /work/av/bin/python -c 'import xgrammar; print(xgrammar.__version__)' 2>&1 | tail -1)"
  /work/av/bin/aiperf --version 2>&1 | tail -1
}

run_pass() {  # run_pass <tag> <pass> <bnb> <args> [seed]
  local tag="$1" pass="$2" bnb="$3" fargs="$4" seed="${5:-1234}"
  local out="/results/$tag-p$pass"
  local log="/results/$tag-p$pass.log"
  echo "=== PASS $pass tag=$tag bnb=$bnb ($(date -u +%FT%TZ)) ==="
  # shellcheck disable=SC2086
  timeout -k 30 3600 /work/av/bin/aiperf profile @AIPERF@ --random-seed "$seed" $fargs \
    --output-artifact-dir "$out" > "$log" 2>&1
  echo "PASS_${pass}_RC=$?"
  python3 /work/summarize.py "$out" "$tag-p$pass" 2>&1 | tail -14
}
@BODY@
echo "=== SESSION END form=@FORM@ ==="
exit 0
'''

CENSUS_BODY = r'''
echo "=== numerics gate 1: fused row gate vs the eager chain it replaces ==="
timeout -k 30 900 python3 /work/rowgate_num.py 2>&1 | tee /results/rowgate-numerics.log
echo "NUMERICS_ROWGATE_RC=$?"

echo "=== numerics gate 2: fused hc-ar seam (combine + norm, epilogue half) ==="
timeout -k 30 900 python3 /work/hc_ar_num.py 2>&1 | tee /results/hc-ar-numerics.log
echo "NUMERICS_HCAR_RC=$?"

# Two traced serves, because the census is per shape: n=8 sits in the dense
# path-N band and in the degeneracy band, n=16 is the shape the production
# census was taken at. One load each, then the trace is read.
for spec in "n8 8" "n16 16"; do
  set -- $spec; TAG="census-$1"; N="$2"
  start_serve "$TAG" "@SERVE@" 1 || { echo "FATAL: traced serve $TAG never healthy"; kill "$SAMPLER" 2>/dev/null; exit 1; }
  echo "=== traced decode load n=$N ($TAG) ==="
  timeout -k 30 1200 python3 /work/client.py --mode load --n "$N" --max-tokens 32 --tag "$TAG" \
    2>&1 | tee "/results/load-$TAG.log"
  echo "LOAD_${TAG}_RC=$?"
  echo "SERVE_LOG_BYTES=$(stat -c %s "$LOG" 2>/dev/null)"; df -h /results | tail -1
  stop_serve || true
  python3 /work/census.py "/results/trace-$TAG" _gfx90a_router_gemv_kernel \
    wvSplitK_hf_sml_ topkGating hc_combine_norm cross_device_reduce \
    rowgate sigmoid_kernel_cuda dense_gemm_n_kernel dense_gemm_m_kernel \
    dense_gemm_v_kernel moe_gemm_w4a8 moe_prep_decode moe_topk moe_hist \
    moe_schedule moe_scatter moe_align moe_act_quant 2>&1 | tee "/results/census-$TAG.txt"
  echo "CENSUS_${TAG}_RC=$?"
  SHAPE=$([ "$N" = 8 ] && echo n8 || echo n16)
  python3 /work/census_expected.py "/results/trace-$TAG" "$SHAPE" \
    2>&1 | tee "/results/census-expected-$TAG.txt"
  echo "CENSUS_EXPECTED_${TAG}_RC=$?"
  python3 /work/topk.py "/results/trace-$TAG" 30 2>&1 | tee "/results/census-topk-$TAG.txt"
  echo "CENSUS_TOPK_${TAG}_RC=$?"
done

echo "=== the census, both shapes side by side ==="
for f in /results/census-census-*.txt; do echo "### $f"; head -30 "$f"; done
'''

PROBE_BODY = r'''
start_serve "probe" "@SERVE@" 1 || { echo "FATAL: traced serve never healthy"; tail -60 "$LOG"; kill "$SAMPLER" 2>/dev/null; exit 1; }
# The n=8 decode trace carried neither the hc-ar fused seam nor path N, and a
# trace alone cannot say whether the dispatcher refused them or the tracer cannot
# see a launch it did not make itself. Both are gated on the TOKEN COUNT of the
# call -- path N at n = 6..8 (`_PATH_N_MIN_TOKENS`..`_PATH_N_MAX_TOKENS` of
# `layers/utils.py`), the seam at rows <= FUSE_MAX_ROWS = 32 -- and decode never
# leaves a cudagraph on this image.
#
# So the probe asks the same predicates on an EAGER call instead:
# `--max-num-batched-tokens 8` makes every prefill chunk exactly 8 rows, and
# chunked prefill is never captured, so an 8-row dispatch lands in the trace.
# `--max-num-seqs 8` is not decoration: the server refuses a batched-token budget
# smaller than max_num_seqs at startup, and one request is in flight here anyway.
# Only the model path is copied from the production flag set; this is a
# diagnostic serve.
echo "=== eager probe: bnb=8, so every prefill chunk is exactly 8 rows ==="
curl -s -X POST "http://127.0.0.1:$PORT/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen4-speed", "prompt": "The quick brown fox jumps over the lazy dog, and the dog is not amused by any of it, twice over, and then a third time for good measure.", "max_tokens": 8, "temperature": 0}' \
  -o /results/probe.json -w 'PROBE_HTTP_CODE=%{http_code}\n'
head -c 300 /results/probe.json; echo
echo "=== the seam's and path N's own decisions, from the serve log ==="
grep -nE "hc_combine_norm_ar|fused regime|dense GEMM path N ACTIVE" "$LOG" | tail -8 || true
stop_serve || true
python3 /work/census_expected.py "/results/trace-probe" probe 2>&1 | tee /results/census-probe.txt
echo "CENSUS_PROBE_RC=$?"
python3 /work/topk.py "/results/trace-probe" 30 2>&1 | tee /results/census-topk-probe.txt
echo "CENSUS_TOPK_PROBE_RC=$?"
'''

PROBE2_BODY = r'''
# The wrapper form (`rocprofv3 -- vllm serve`) records the FIRST ~100-120 s of
# kernel activity and nothing after it, which on this image is the weight load
# plus the profile run: measured 2026-12-15 on `release-clean-probe`, the trace
# ended 115 s in, before the request was served, and the served window -- the
# only one that can answer the question -- was absent. So this probe ATTACHES to
# the already-healthy serve for the request instead of tracing the serve: the
# load phase costs nothing, the window is the one that matters, and the ring
# cannot fill on a load that is not recorded.
# `rocprofv3 --attach` refuses a target that was not started with attach
# support: measured 2026-12-15 on `release-clean-probe2` and `-probe3`,
# "'rocp-bg-attach' thread not found. The target process does not appear to have
# attach support enabled. Start the target with ROCP_TOOL_ATTACH=1".
# `ROCP_TOOL_ATTACH=1` alone was not enough (probe3, with the right pid: the
# thread was still absent), because the ATTACH THREAD lives in
# librocprofiler-register, which is not loaded into the target unless
# `ROCPROFILER_REGISTER_FORCE_LOAD` asks for it -- both names are in that
# library's own strings. The two variables enable the thread and load the
# library that starts it; neither traces anything until an attach happens.
export ROCP_TOOL_ATTACH=1
export ROCPROFILER_REGISTER_FORCE_LOAD=1
start_serve "probe2" "@SERVE@" 0 || { echo "FATAL: serve never healthy"; tail -60 "$LOG"; kill "$SAMPLER" 2>/dev/null; exit 1; }
REQ='{"model": "qwen4-speed", "prompt": "The quick brown fox jumps over the lazy dog, and the dog is not amused by any of it, twice over, and then a third time for good measure.", "max_tokens": 8, "temperature": 0}'
# A warm-up request OUTSIDE the window: compile/capture and the one-shot fusion
# decisions happen there, so the traced request is steady state.
curl -s -X POST "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
  -d "$REQ" -o /results/probe2-warmup.json -w 'WARMUP_HTTP_CODE=%{http_code}\n'
# The pid comes from the serve's OWN log line, not from `pgrep -f EngineCore`:
# the engine is a spawn child whose cmdline carries no such string, and pgrep
# answered `1` (the container's init) on `release-clean-probe2`.
ENGINE_PID=$(grep -oE 'EngineCore pid=[0-9]+' "$LOG" | head -1 | cut -d= -f2)
echo "ENGINE_PID=$ENGINE_PID"
[ -n "$ENGINE_PID" ] || { echo "FATAL: no EngineCore pid in $LOG"; exit 1; }
TP_PIDS=$(grep -oE 'Worker_TP[01] pid=[0-9]+' "$LOG" | cut -d= -f2 | sort -u | tr '\n' ' ')
echo "TP_PIDS=$TP_PIDS"
mkdir -p /results/trace-probe2
"$RPROF" --kernel-trace -f csv -d /results/trace-probe2 --log-level fatal \
  --attach "$ENGINE_PID" --attach-duration-msec 12000 --attach-sync-output \
  > /results/attach.log 2>&1 &
ATTACH_PID=$!
sleep 4
curl -s -X POST "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
  -d "$REQ" -o /results/probe2.json -w 'PROBE_HTTP_CODE=%{http_code}\n'
head -c 300 /results/probe2.json; echo
wait "$ATTACH_PID"; echo "ATTACH_RC=$?"
tail -5 /results/attach.log
ls -la /results/trace-probe2/ 2>&1 | head
stop_serve || true
python3 /work/census_expected.py "/results/trace-probe2" probe 2>&1 | tee /results/census-probe2.txt
echo "CENSUS_PROBE2_RC=$?"
python3 /work/topk.py "/results/trace-probe2" 30 2>&1 | tee /results/census-topk-probe2.txt
echo "CENSUS_TOPK_PROBE2_RC=$?"
'''

SMOKE_BODY = r'''
start_serve "smoke" "@SERVE@" 0 || { echo "FATAL: serve never healthy"; tail -80 "$LOG"; kill "$SAMPLER" 2>/dev/null; exit 1; }
echo "SMOKE_SERVE_OK=1"
timeout -k 30 600 python3 /work/decprobe.py --mode stats --tag smoke --ns 1 --reps 1 \
  --max-tokens 12 --out /results/probe 2>&1 | tee /results/smoke.log
echo "SMOKE_RC=$?"
echo "--- every branch-proof line the release logs:"
grep -nE "hc_combine_norm_ar|fused regime|rowgate|dense GEMM path N ACTIVE|W4A8|moe_w4a8" "$LOG" | head -20 || true
stop_serve || true
'''

DEGEN_BODY = r'''
aiperf_install >/dev/null 2>&1 || true
start_serve "degen" "@SERVE@" 0 || { echo "FATAL: serve never healthy"; kill "$SAMPLER" 2>/dev/null; exit 1; }
echo "=== coherence: arithmetic/comprehension battery, n=1,2,4,8,16 x3 reps ==="
echo "    (three reps so n=8 is scored out of 24, the denominator the production"
echo "     figure is quoted in: 'n=8 ~21-23/24')"
timeout -k 30 3600 python3 /work/decprobe.py --mode stats --tag release0335 \
  --ns 1,2,4,8,16 --reps 3 --max-tokens 12 --out /results/probe 2>&1 | tee /results/degen.log
echo "DEGEN_RC=$?"
echo "=== coherence: long generation (700 tokens, loop/distinct/content) ==="
timeout -k 30 1200 python3 /work/longgen.py --base-url http://127.0.0.1:8123/v1/completions \
  --model qwen4-speed --max-tokens 700 2>&1 | tee /results/longgen.log | tail -20
echo "LONGGEN_RC=$?"
stop_serve || true
'''

BENCH_DECODE = r'''
aiperf_install
start_serve "bench-4096" "@SERVE@" 0 || { echo "FATAL: serve never healthy"; kill "$SAMPLER" 2>/dev/null; exit 1; }
# Unrolled on purpose: the per-form aiperf args are substituted at render time,
# so a bash loop variable would leave the placeholder in the command line (and a
# literal `@<ARGS_$form>@` is exactly the kind of break that costs a 60-minute
# session to discover).
@DECODE_PASSES@'''

BENCH_PREFILL = r'''# The degeneracy battery is already measured on this image (session degen:
# n=1 3/3, n=2 6/6, n=4 9/12, n=8 21/24, n=16 43/48) and is not repeated here.
stop_serve || true
start_serve "bench-16384" "@SERVE_16384@" 0 || { echo "FATAL: 16 K serve never healthy"; kill "$SAMPLER" 2>/dev/null; exit 1; }
# A different seed per pass: prefix caching is on (production's flag), so an
# identical prompt would be a cache hit and measure the cache, not the prefill.
run_pass "release-prefill" 1 16384 "@<ARGS_prefill>@" 1234
run_pass "release-prefill" 2 16384 "@<ARGS_prefill>@" 7741

'''

BENCH_TAIL = r'''stop_serve || true
echo "=== clocks AFTER ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-after.txt 2>&1
'''

TEMPLATE = """\
# Release gates -- form = @FORM@, image = @TAG@.
#
# One Kueue job; submitted alone on NUMA 1 (the production service owns NUMA 0).
owner = "aviallon"
gpus = 2
lock_clocks = true
numa_node = 1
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


def read(p: pathlib.Path) -> str:
    return p.read_text()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--form",
        required=True,
        choices=("census", "degen", "bench", "smoke", "probe", "probe2"),
    )
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", default="31")
    ap.add_argument("--memory", default="96Gi")
    ap.add_argument("--deadline", type=int, default=10800)
    ap.add_argument(
        "--forms",
        default="",
        help=(
            "bench form: comma-separated subset of " + ",".join(FORMS) + " "
            "(default: all of them). A subset renders only those passes, and "
            "skips the 16 K serve unless prefill is asked for"
        ),
    )
    ap.add_argument(
        "--bnb",
        default="",
        help=(
            "max-num-batched-tokens for the probe form, REQUIRED there: it is "
            "the shape control (every prefill chunk becomes bnb rows)"
        ),
    )
    a = ap.parse_args()
    if a.form in ("probe", "probe2") and not a.bnb:
        ap.error(f"--form {a.form} needs --bnb: it is the shape the probe asks for")

    tag = a.image.split(":", 1)[1].split("@")[0]
    bnb = a.bnb or "4096"
    serve = SERVE_FLAGS.replace("@BNB@", bnb)
    if a.form in ("probe", "probe2"):
        # The server refuses a batched-token budget below max_num_seqs, and the
        # probes want chunks of exactly `bnb` rows. The capture size follows the
        # sequence count so nothing is captured above what the server admits.
        serve = serve.replace("--max-num-seqs 128", f"--max-num-seqs {bnb}")
        serve = serve.replace(
            "--max-cudagraph-capture-size 256", f"--max-cudagraph-capture-size {bnb}"
        )
    serve_16384 = SERVE_FLAGS.replace("@BNB@", "16384")

    extra = "\n".join(
        f"cat > /work/{name} <<'{mark}'\n{body}\n{mark}"
        for name, mark, body in (
            ("rowgate_num.py", "NUM", read(HARVEST / "payload/rowgate_num.py")),
            ("hc_ar_num.py", "HCAR", read(HARVEST / "payload/hc_ar_num.py")),
        )
    )
    if a.form != "census":
        extra = "\n".join(
            f"cat > /work/{name} <<'{mark}'\n{body}\n{mark}"
            for name, mark, body in (
                ("summarize.py", "SUMM", read(THREE / "payload/summarize.py")),
                ("longgen.py", "LONG", read(THREE / "payload/longgen.py")),
            )
        )
    else:
        extra += "\n" + f"cat > /work/summarize.py <<'SUMM'\n{read(THREE / 'payload/summarize.py')}\nSUMM"

    body = {
        "census": CENSUS_BODY,
        "degen": DEGEN_BODY,
        "bench": BENCH_DECODE + BENCH_PREFILL + BENCH_TAIL,
        "smoke": SMOKE_BODY,
        "probe": PROBE_BODY,
        "probe2": PROBE2_BODY,
    }[a.form]
    body = body.replace("@BNB@", bnb)
    # The eager shape probe runs in its OWN session: it needs a different
    # `--max-num-batched-tokens`, and a traced serve costs a 15-minute VRAM wait
    # before the next serve can start (rocprofv3's parent survives SIGTERM).
    if a.form == "bench":
        wanted = [f.strip() for f in a.forms.split(",")] if a.forms else list(FORMS)
        unknown = [f for f in wanted if f not in FORMS]
        if unknown:
            ap.error(f"--forms: unknown form(s) {unknown}; known {list(FORMS)}")
        # Only the requested forms are rendered, so a control arm can replay ONE
        # cell of the recipe (c=1 is where this pair's delta is) in a session a
        # quarter the length. A restricted run does not start the 16 K serve.
        passes = "".join(
            f'run_pass "release-{form}" {p} {FORMS[form][0]} "{FORMS[form][1]}"\n'
            for form in wanted
            if form in DECODE_FORMS
            for p in (1, 2)
        )
        # Drop the 16 K block BEFORE anything inside it is substituted, or the
        # removal matches nothing and a c=1-only arm still starts a second serve.
        if "prefill" not in wanted:
            body = body.replace(BENCH_PREFILL, "")
        body = body.replace("@DECODE_PASSES@", passes)
        for form, (_bnb, fargs) in FORMS.items():
            body = body.replace(f"@<ARGS_{form}>@", fargs)
        if "prefill" in wanted:
            body = body.replace("@SERVE_16384@", serve_16384)
    body = body.replace("@DECODE_PASSES@", "")
    body = body.replace("@SERVE@", serve)

    script = (
        HEAD.replace("@FORM@", a.form)
        .replace("@IMAGE@", a.image)
        .replace("@TAG@", tag)
        .replace("@DECPROBE@", read(THREE / "payload/decprobe.py"))
        .replace("@CLIENT@", read(HARVEST / "payload/client.py"))
        .replace("@CENSUS@", read(HARVEST / "tools/census.py"))
        .replace("@CEXP@", read(HERE / "payload/census_expected.py"))
        .replace("@TOPK@", read(HERE / "payload/topk.py"))
        .replace("@EXTRA_PAYLOADS@", extra)
        .replace("@BODY@", body)
        .replace("@AIPERF@", AIPERF)
    )
    pathlib.Path(a.out).write_text(
        TEMPLATE.replace("@FORM@", a.form)
        .replace("@TAG@", tag)
        .replace("@IMAGE@", a.image)
        .replace("@CPUF@", a.cpu)
        .replace("@CPU@", a.cpu)
        .replace("@MEMORY@", a.memory)
        .replace("@DEADLINE@", str(a.deadline))
        .replace("@SCRIPT@", script)
    )
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
