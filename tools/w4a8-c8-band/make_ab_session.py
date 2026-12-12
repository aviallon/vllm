#!/usr/bin/env python3
"""Render the c=8 A/B: the widened MoE prep band, one pod, one image.

Arms, back to back in the same pod, differing only by VLLM_W4A8_FUSE_CHAIN:
  chain=1  W1 only  — the pre-wave six-launch prep at c=8 (the control)
  unset    default  — the same chain with the prep fused at c=8 (the change)

Per arm: aiperf F2a (c=8) twice — the number — then F1 (c=1) twice for the
non-regression, then the campaign's greedy battery, then a traced serve whose
kernel census is the proof of use: `moe_prep_decode_kernel` on the wire at
M=8 in the default arm, and hist/schedule/scatter/act_quant gone with it —
and the reverse in the chain=1 arm.

Usage: make_ab_session.py --image TAG --out SPEC.toml
"""

from __future__ import annotations

import argparse
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
PAYLOADS = HERE.parent / "w4a8-fuse-chain/gpu-test/payload"

SERVE = (
    "vllm serve $MODEL --tensor-parallel-size 2 --trust-remote-code "
    "--served-model-name qwen4-speed --port 8123 "
    "--max-num-seqs 128 --async-scheduling --enable-prefix-caching "
    "--seed 42 --generation-config=auto "
    "--gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 "
    "--optimization-level 3 -cc.cudagraph_mode=FULL_DECODE_ONLY "
    "--max-cudagraph-capture-size 256 -cc.pass_config.fuse_norm_quant=True "
    "--performance-mode interactivity"
)

AIPERF_COMMON = (
    "--model qwen4-speed --streaming --endpoint-type completions "
    '--tokenizer "$MODEL" --tokenizer-trust-remote-code '
    "--url http://127.0.0.1:8123 --use-server-token-count "
    "--random-seed 1234 --ui none --export-level summary"
)

SCRIPT = r'''
set -uo pipefail
mkdir -p /work /results/probe
MODEL=/srv/models/Qwen4-35B-A3B-W4A8
PORT=8123
echo "=== c=8 prep-band A/B: image=@IMAGE@ tag=@TAG@ ==="
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent"; exit 1; }

cat > /work/client.py <<'CEOF'
@CLIENT@
CEOF
cat > /work/probe.py <<'PEOF'
@PROBE@
PEOF
cat > /work/extract.py <<'XEOF'
@EXTRACT@
XEOF

echo "=== identity ==="
python3 -c 'import importlib.metadata as m; import vllm, torch; print("vllm", m.version("vllm"), "| torch", torch.__version__)'
python3 -c 'import torch; [print("dev",i,torch.cuda.get_device_properties(i).name,getattr(torch.cuda.get_device_properties(i),"gcnArchName","?")) for i in range(torch.cuda.device_count())]'

echo "=== aiperf (pinned, the campaign's version) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install aiperf==0.14.0 >> /results/aiperf-install.log 2>&1
echo "AIPERF_INSTALL_RC=$?"
/work/av/bin/aiperf --version || echo "AIPERF_UNAVAILABLE"

echo "=== clocks at session start ==="
rocm-smi --showclocks 2>&1 | grep -E "sclk|mclk" | head -4
(
  for i in $(seq 1 1600); do
    echo "--- $(date -u +%FT%TZ)"
    rocm-smi --showuse --showmeminfo vram --showtemp --showclocks 2>&1
    sleep 5
  done
) > /results/gpu-sample.txt 2>&1 &
SAMPLER=$!
echo "SAMPLER_PID=$SAMPLER"

export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
export PYTHONDONTWRITEBYTECODE=1
RPROF="$(command -v rocprofv3 || true)"

vram_released() {
  rocm-smi --showmeminfo vram 2>/dev/null | python3 -c '
import re, sys
v = [int(m) for m in re.findall(r"VRAM Total Used Memory \(B\): (\d+)", sys.stdin.read())]
sys.exit(0 if v and max(v) < 2 * 2**30 else 1)'
}

stop_serve() {
  kill -TERM -"$SERVE_PID" 2>/dev/null
  for i in $(seq 1 180); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 1; done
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
  [ "$ok" = 1 ] || { echo "FATAL: serve never healthy"; tail -60 "$LOG"; return 1; }
  grep -nE "GPU KV cache size|Maximum concurrency" "$LOG" | cut -c1-200
  for p in $(pgrep -f 'VLLM::Worker_TP'); do
    echo "WORKER_ENV pid=$p $(tr '\0' '\n' < /proc/$p/environ 2>/dev/null \
      | grep -E '^(VLLM_ROCM_DENSE_GEMM_PATH_N|VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION|VLLM_W4A8_FUSE_CHAIN)=' \
      | tr '\n' ' ')"
    break
  done
}

start_serve() {  # start_serve <tag> <profile 0|1>
  local tag="$1" prof="$2"
  LOG="/results/serve-$tag.log"
  echo "=== vllm serve tag=$tag profile=$prof chain=${VLLM_W4A8_FUSE_CHAIN-unset} ==="
  if [ "$prof" = 1 ]; then
    rm -rf "/results/trace-$tag"; mkdir -p "/results/trace-$tag"
    setsid "$RPROF" --kernel-trace -f csv -d "/results/trace-$tag" --log-level fatal -- \
      @SERVE@ > "$LOG" 2>&1 &
  else
    setsid @SERVE@ > "$LOG" 2>&1 &
  fi
  SERVE_PID=$!
  sleep 3
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then
    echo "SERVE_PID_DEAD_IMMEDIATELY tag=$tag"; tail -40 "$LOG" 2>/dev/null; return 1
  fi
  wait_health || return 1
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > "/results/clocks-$tag-loaded.txt" 2>&1
}

f2a() {  # f2a <tag> <pass>
  local tag="$1" pass="$2"
  echo "=== F2a c=8 pass $pass arm=$tag ==="
  timeout -k 30 1800 /work/av/bin/aiperf profile @COMMON@ \
    --concurrency 8 --request-count 32 --isl 1024 --osl 256 --warmup-request-count 8 \
    --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \
    --output-artifact-dir "/results/$tag-f2a-c8-p$pass" > "/results/$tag-f2a-c8-p$pass.log" 2>&1
  echo "F2a_${tag}_p${pass}_RC=$?"
  python3 /work/extract.py "/results/$tag-f2a-c8-p$pass" "$tag-f2a-c8-p$pass"
}

f1() {  # f1 <tag> <pass>
  local tag="$1" pass="$2"
  echo "=== F1 c=1 pass $pass arm=$tag ==="
  timeout -k 30 1800 /work/av/bin/aiperf profile @COMMON@ \
    --concurrency 1 --request-count 4 --isl 1024 --osl 256 --warmup-request-count 2 \
    --shared-system-prompt-length 256 --extra-inputs min_tokens:256 \
    --output-artifact-dir "/results/$tag-f1-c1-p$pass" > "/results/$tag-f1-c1-p$pass.log" 2>&1
  echo "F1_${tag}_p${pass}_RC=$?"
  python3 /work/extract.py "/results/$tag-f1-c1-p$pass" "$tag-f1-c1-p$pass"
}

greedy() {  # greedy <tag>
  local tag="$1"
  echo "=== greedy battery arm=$tag ==="
  timeout -k 30 900 python3 /work/client.py --mode greedy --max-tokens 64 --tag "$tag" \
    > "/results/greedy-$tag.log" 2>&1
  echo "GREEDY_${tag}_RC=$?"
  tail -3 "/results/greedy-$tag.log"
  if [ -f "/results/greedy-$tag.json" ]; then
    python3 - "/results/greedy-$tag.json" "$tag" <<'PYEOF'
import json, os, sys
src, tag = sys.argv[1], sys.argv[2]
g = json.load(open(src))
out = f"/results/probe/probe-{tag}.json"
old = json.load(open(out)) if os.path.exists(out) else {}
old["greedy"] = {"mode": "greedy", "tag": tag,
                 "requests": [{"i": i, "prompt": r["prompt"], "completion": r["completion"],
                               "top1": [], "finish_reason": r["finish_reason"]}
                              for i, r in enumerate(g)]}
json.dump(old, open(out, "w"), indent=1)
print("merged greedy into", out)
PYEOF
  fi
}

census() {  # census <tag>
  local tag="$1"
  for f in $(find "/results/trace-$tag" -name '*_kernel_trace.csv'); do
    echo "-- trace $f ($(wc -l < "$f") rows)"
    python3 - "$f" <<'PYEOF'
import collections, csv, sys
tot = collections.Counter(); cnt = collections.Counter()
for r in csv.DictReader(open(sys.argv[1], newline="")):
    try:
        d = int(r["End_Timestamp"]) - int(r["Start_Timestamp"])
    except (KeyError, TypeError, ValueError):
        continue
    tot[r["Kernel_Name"]] += d; cnt[r["Kernel_Name"]] += 1
print(f"   {'n':>7} {'us_total':>11}  kernel")
for k, v in tot.most_common(28):
    print(f"   {cnt[k]:7d} {v/1e3:11.1f}  {k[:86]}")
print("   --- the prep kernels, by name:")
for k in sorted(tot):
    if any(s in k for s in ("moe_prep", "moe_hist", "moe_schedule", "moe_scatter",
                            "moe_act_quant", "moe_gemm_w4a8", "moe_gemv")):
        print(f"   {cnt[k]:7d} {tot[k]/1e3:11.1f}  {k[:86]}")
PYEOF
  done
}

read_arm() {  # read_arm <arm> <tag> <profile>
  local arm="$1" tag="$2" prof="$3"
  if [ "$arm" = "unset" ]; then unset VLLM_W4A8_FUSE_CHAIN; else export VLLM_W4A8_FUSE_CHAIN="$arm"; fi
  start_serve "$tag" "$prof" || return 1
  if [ "$prof" = 1 ]; then
    echo "=== the traced c=8 load ($tag) ==="
    timeout -k 30 1200 python3 /work/client.py --mode load --n 16 --max-tokens 32 --tag "$tag" \
      2>&1 | tee "/results/load-$tag.log"
    echo "LOAD_${tag}_RC=$?"
    kill -TERM -- "-$SERVE_PID" 2>/dev/null
    for i in $(seq 1 120); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 2; done
    kill -0 "$SERVE_PID" 2>/dev/null && { echo "PROFILER_STILL_RUNNING"; kill -TERM "$SERVE_PID"; }
    sleep 8
    wait "$SERVE_PID" 2>/dev/null
    census "$tag"
  else
    f2a "$tag" 1
    f2a "$tag" 2
    f1 "$tag" 1
    f1 "$tag" 2
    greedy "$tag"
    stop_serve
  fi
}

echo "=== ARM chain=1 (the pre-wave prep at c=8) ==="
read_arm 1 a1 0 || { echo "FATAL: arm a1 failed"; ARM_FAILED=1; }
echo "=== ARM default (the fused prep at c=8) ==="
read_arm unset adef 0 || { echo "FATAL: arm adef failed"; ARM_FAILED=1; }

echo "=== GREEDY COMPARE (adef against a1) ==="
set -f
timeout -k 30 600 python3 /work/probe.py --mode compare --ref a1 --arms a1 adef \
  --out /results/probe 2>&1 | tee /results/probe-compare.log
echo "PROBE_COMPARE_RC=$?"
set +f

if [ -n "$RPROF" ]; then
  echo "=== TRACED ARM chain=1 ==="
  read_arm 1 pa1 1 || echo ARM_FAILED=pa1
  echo "=== TRACED ARM default ==="
  read_arm unset padef 1 || echo ARM_FAILED=padef
else
  echo "no rocprofv3: census skipped"
fi

kill "$SAMPLER" 2>/dev/null
echo "=== SUMMARY ==="
for t in a1 adef; do
  for p in 1 2; do
    echo "--- $t f2a c=8 pass $p ---"
    grep -E "out_tok/s|tok/s/user|ITL_ms" "/results/f1-$t-f2a-c8-p$p.json" 2>/dev/null | head -4 || echo "   (no export)"
  done
  for p in 1 2; do
    echo "--- $t f1 c=1 pass $p ---"
    grep -E "out_tok/s|tok/s/user|ITL_ms" "/results/f1-$t-f1-c1-p$p.json" 2>/dev/null | head -4 || echo "   (no export)"
  done
done
echo "=== clocks after ==="
rocm-smi --showclocks --showtemp --showuse 2>&1 | grep -E "sclk|mclk|Temperature" | head -4
echo "=== SERVE SESSION END tag=@TAG@ ==="
exit 0
'''

TEMPLATE = """\
# The c=8 prep-band A/B, both arms in one pod, one image. Measures.
owner = "aviallon"
gpus = 2
lock_clocks = true
image = "@IMAGE@"
active_deadline_seconds = 7200
results = true
cpu = "14"
memory = "94Gi"
shm_size = "16Gi"

host_mounts = [
  { path = "/srv/models", mount_path = "/srv/models", read_only = true },
]

env = { VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS = "0" }

script = '''
@SCRIPT@
'''"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="TAG (repo prefix is added)")
    ap.add_argument("--tag", default="c8ab")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    repo = "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a"
    image = a.image if "/" in a.image else f"{repo}:{a.image}"
    body = (
        SCRIPT.replace("@IMAGE@", image)
        .replace("@TAG@", a.tag)
        .replace("@SERVE@", SERVE)
        .replace("@COMMON@", AIPERF_COMMON)
        .replace("@CLIENT@", (PAYLOADS / "client.py").read_text().strip("\n"))
        .replace("@PROBE@", (PAYLOADS / "probe.py").read_text().strip("\n"))
        .replace("@EXTRACT@", (PAYLOADS / "extract.py").read_text().strip("\n"))
    )
    if "'''" in body:
        raise SystemExit("session body would break the TOML literal string")
    out = TEMPLATE.replace("@IMAGE@", image).replace("@SCRIPT@", body.strip("\n"))
    pathlib.Path(a.out).write_text(out)
    print(f"wrote {a.out} ({len(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
