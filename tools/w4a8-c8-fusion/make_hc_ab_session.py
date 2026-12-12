#!/usr/bin/env python3
"""Render the HC-fused-projection A/B: one image, one pod, two arms.

Arms, back to back in the same pod, differing only by
`VLLM_QWEN4_HC_FUSED_INJECT`:
  =0     the control: the down+inject projection, then a standalone silu launch
  unset  the change: the projection emits silu() in path N's own store

Per arm: an op-level numeric gate (fused vs two-step, max ULP), aiperf F2a (c=8)
twice and F1 (c=1) once, the campaign's greedy battery, and the n=1..8
degeneracy battery. Then a traced serve per arm whose kernel census is the proof
of use: `_hc_silu_kernel` on the wire in the control arm and gone in the fused
one.

Usage: make_hc_ab_session.py --image TAG --out SPEC.toml [--tag NAME]
"""

from __future__ import annotations

import argparse
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
PROFILE = HERE.parent / "w4a8-c8-profile"
BAND = HERE.parent / "w4a8-c8-band"
FUSECHAIN = HERE.parent / "w4a8-fuse-chain/gpu-test"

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
echo "=== HC fused-projection A/B: image=@IMAGE@ ==="
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent"; exit 1; }

cat > /work/client.py <<'CEOF'
@CLIENT@
CEOF
cat > /work/extract.py <<'XEOF'
@EXTRACT@
XEOF
cat > /work/decprobe.py <<'DEOF'
@DECPROBE@
DEOF
cat > /work/opgate.py <<'OEOF'
@OPGATE@
OEOF

echo "=== identity ==="
python3 -c 'import importlib.metadata as m; import vllm, torch; print("vllm", m.version("vllm"), "| torch", torch.__version__)'
python3 -c 'import torch; [print("dev",i,torch.cuda.get_device_properties(i).name,getattr(torch.cuda.get_device_properties(i),"gcnArchName","?")) for i in range(torch.cuda.device_count())]'
python3 -c 'import os; print("HC switch:", os.environ.get("VLLM_QWEN4_HC_FUSED_INJECT", "<unset>"))'

rocm-smi --showclocks 2>&1 | grep -E "sclk|mclk" | head -4
(
  for i in $(seq 1 2400); do
    echo "--- $(date -u +%FT%TZ)"
    rocm-smi --showuse --showmeminfo vram --showtemp --showclocks 2>&1
    sleep 5
  done
) > /results/gpu-sample.txt 2>&1 &
SAMPLER=$!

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
  for i in $(seq 1 120); do vram_released && { echo "VRAM_RELEASED"; return 0; }; sleep 10; done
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
  grep -nE "GPU KV cache size|Maximum concurrency|dense GEMM path N ACTIVE|no split-K region" "$LOG" | cut -c1-220 | head -6
  for p in $(pgrep -f 'VLLM::Worker_TP'); do
    echo "WORKER_ENV pid=$p $(tr '\0' '\n' < /proc/$p/environ 2>/dev/null \
      | grep -E '^(VLLM_QWEN4_HC_FUSED_INJECT|VLLM_ROCM_DENSE_GEMM_PATH_N|VLLM_W4A8_FUSE_CHAIN)=' \
      | tr '\n' ' ')"
    break
  done
}

start_serve() {  # start_serve <tag> <trace 0|1>
  local tag="$1" trace="$2"
  LOG="/results/serve-$tag.log"
  echo "=== vllm serve tag=$tag trace=$trace switch=${VLLM_QWEN4_HC_FUSED_INJECT-unset} ==="
  if [ "$trace" = 1 ]; then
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
  timeout -k 30 900 python3 /work/client.py --conc 8 --osl 64 --isl-filler 26 \
    --out "/results/greedy-$tag.json" > "/results/greedy-$tag.log" 2>&1
  echo "GREEDY_${tag}_RC=$?"
  tail -4 "/results/greedy-$tag.log"
}

degen() {  # degen <tag>
  local tag="$1"
  echo "=== degeneracy battery arm=$tag (n=1..8, 2 reps) ==="
  timeout -k 30 1500 python3 /work/decprobe.py --mode stats --ns 1,2,4,6,7,8 \
    --reps 2 --tag "$tag" --out "/results/probe" > "/results/degen-$tag.log" 2>&1
  echo "DEGEN_${tag}_RC=$?"
  tail -20 "/results/degen-$tag.log"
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
for k, v in tot.most_common(30):
    print(f"   {cnt[k]:7d} {v/1e3:11.1f}  {k[:92]}")
print("   --- the HC seam and the fused projection, by name:")
for k in sorted(tot):
    if any(s in k for s in ("_hc_", "dense_gemm_n_kernel", "moe_prep", "moe_act_quant",
                            "moe_gemv", "bfloat16_copy", "fillBuffer")):
        print(f"   {cnt[k]:7d} {tot[k]/1e3:11.1f}  {k[:92]}")
PYEOF
  done
}

echo "=== AIPERF (pinned, the campaign's version) ==="
uv venv /work/av --python 3.12 --system-site-packages > /results/aiperf-install.log 2>&1
VIRTUAL_ENV=/work/av uv pip install aiperf==0.14.0 >> /results/aiperf-install.log 2>&1
echo "AIPERF_INSTALL_RC=$?"
/work/av/bin/aiperf --version || echo "AIPERF_UNAVAILABLE"

if [ "@BATTERIES@" = 1 ]; then
echo "=== OP-LEVEL NUMERIC GATE (one GPU, no server) ==="
python3 /work/opgate.py --out /results/opgate.json 2>&1 | tee /results/opgate.log
echo "OPGATE_RC=$?"
fi

echo "=== ARM control (VLLM_QWEN4_HC_FUSED_INJECT=0) ==="
export VLLM_QWEN4_HC_FUSED_INJECT=0
start_serve ctl 0 || echo "ARM_FAILED=ctl"
f2a ctl 1; f2a ctl 2; f2a ctl 3; f1 ctl 1; greedy ctl; if [ "@BATTERIES@" = 1 ]; then degen ctl; fi
stop_serve

echo "=== ARM fused (VLLM_QWEN4_HC_FUSED_INJECT unset) ==="
unset VLLM_QWEN4_HC_FUSED_INJECT
start_serve fus 0 || echo "ARM_FAILED=fus"
f2a fus 1; f2a fus 2; f2a fus 3; f1 fus 1; greedy fus; if [ "@BATTERIES@" = 1 ]; then degen fus; fi
stop_serve

if [ "@TRACED@" = 1 ] && [ -n "$RPROF" ]; then
  echo "=== TRACED ARM control ==="
  export VLLM_QWEN4_HC_FUSED_INJECT=0
  start_serve pctl 1 && {
    timeout -k 30 1200 python3 /work/client.py --conc 8 --osl 32 --isl-filler 26 \
      --out /results/client-pctl.json > /results/load-pctl.log 2>&1
    echo "LOAD_pctl_RC=$?"
    kill -TERM -- "-$SERVE_PID" 2>/dev/null
    for i in $(seq 1 120); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 2; done
    kill -0 "$SERVE_PID" 2>/dev/null && kill -TERM "$SERVE_PID"
    sleep 8; wait "$SERVE_PID" 2>/dev/null
    census pctl
  }
  stop_serve
  echo "=== TRACED ARM fused ==="
  unset VLLM_QWEN4_HC_FUSED_INJECT
  start_serve pfus 1 && {
    timeout -k 30 1200 python3 /work/client.py --conc 8 --osl 32 --isl-filler 26 \
      --out /results/client-pfus.json > /results/load-pfus.log 2>&1
    echo "LOAD_pfus_RC=$?"
    kill -TERM -- "-$SERVE_PID" 2>/dev/null
    for i in $(seq 1 120); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 2; done
    kill -0 "$SERVE_PID" 2>/dev/null && kill -TERM "$SERVE_PID"
    sleep 8; wait "$SERVE_PID" 2>/dev/null
    census pfus
  }
  stop_serve
else
  echo "no rocprofv3: census skipped"
fi

kill "$SAMPLER" 2>/dev/null
echo "=== SUMMARY ==="
for t in ctl fus; do
  for p in 1 2; do
    echo "--- $t f2a c=8 pass $p ---"
    grep -E "out_tok/s|tok/s/user|ITL_ms" "/results/f1-$t-f2a-c8-p$p.json" 2>/dev/null | head -4 || echo "   (no export)"
  done
  echo "--- $t f1 c=1 pass 1 ---"
  grep -E "out_tok/s|tok/s/user|ITL_ms" "/results/f1-$t-f1-c1-p1.json" 2>/dev/null | head -4 || echo "   (no export)"
done
echo "=== clocks after ==="
rocm-smi --showclocks --showtemp --showuse 2>&1 | grep -E "sclk|mclk|Temperature" | head -4
echo "=== SESSION DONE ==="
exit 0
'''

TEMPLATE = """\
# The HC fused-projection A/B, both arms in one pod, one image. Measures.
owner = "aviallon"
gpus = 2
lock_clocks = true
image = "@IMAGE@"
active_deadline_seconds = 10800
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


def read(p: pathlib.Path) -> str:
    return p.read_text().strip("\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--no-trace", action="store_true",
                    help="skip the two traced serves (saves ~20 min)")
    ap.add_argument("--no-batteries", action="store_true",
                    help="skip the op gate and the degeneracy battery")
    a = ap.parse_args()
    repo = "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a"
    image = a.image if "/" in a.image else f"{repo}:{a.image}"
    body = (
        SCRIPT.replace("@IMAGE@", image)
        .replace("@SERVE@", SERVE)
        .replace("@COMMON@", AIPERF_COMMON)
        .replace("@CLIENT@", read(PROFILE / "client.py"))
        .replace("@EXTRACT@", read(FUSECHAIN / "payload" / "extract.py"))
        .replace("@DECPROBE@", read(pathlib.Path(
            "/home/aviallon/Programing/Pro/vllm-meta/vllm-degen-1ulp/tools/"
            "w4a8-degen/gpu-test/payload/decprobe.py")))
        .replace("@OPGATE@", read(HERE / "payload" / "opgate.py"))
        .replace("@TRACED@", "0" if a.no_trace else "1")
        .replace("@BATTERIES@", "0" if a.no_batteries else "1")
    )
    if "'''" in body:
        raise SystemExit("session body would break the TOML literal string")
    out = TEMPLATE.replace("@IMAGE@", image).replace("@SCRIPT@", body.strip("\n"))
    pathlib.Path(a.out).write_text(out)
    print(f"wrote {a.out} ({len(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
