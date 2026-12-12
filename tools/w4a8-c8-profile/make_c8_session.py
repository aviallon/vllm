#!/usr/bin/env python3
"""Render a gpu-test session that decomposes a c=8 decode step.

One serve launch on the image under test, TP=2, the production flag set
verbatim; an unprofiled serve gives the wall ITL (c=8 and c=1), then a
trace-wrapped serve gives one whole-lifetime rocprofv3 kernel trace from which
the decode windows of both concurrencies are cut by monotonic clock. The
analyses run in-pod and land in /results; the trace stays on the node.

Nothing is optimised here: this session only measures.

  make_c8_session.py --image TAG --out SPEC.toml [--forms c8,c1]
"""

from __future__ import annotations

import argparse
import pathlib

HERE = pathlib.Path(__file__).resolve().parent

SERVE_COMMON = (
    "--tensor-parallel-size 2 --trust-remote-code "
    "--served-model-name qwen4-speed --port 8123 "
    "--max-num-seqs 128 --async-scheduling --enable-prefix-caching "
    "--seed 42 --generation-config=auto "
    "--gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 "
    "--optimization-level 3 "
    "-cc.cudagraph_mode=FULL_DECODE_ONLY --max-cudagraph-capture-size 256 "
    "-cc.pass_config.fuse_norm_quant=True "
    "--performance-mode interactivity"
)

SCRIPT = r'''
set -uo pipefail
mkdir -p /work /results
MODEL="@MODEL@"
echo "=== c=8 decomposition: image=@IMAGE@ tag=@TAG@ forms=@FORMS@ ==="
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent"; exit 1; }

cat > /work/client.py <<'CLIENTEOF'
@CLIENT@
CLIENTEOF
cat > /work/analyze_trace.py <<'ATEOF'
@ANALYZE_TRACE@
ATEOF
cat > /work/analyze_step.py <<'ASEOF'
@ANALYZE_STEP@
ASEOF
cat > /work/analyze_dense.py <<'ADEOF'
@ANALYZE_DENSE@
ADEOF

echo "=== identity ==="
python3 - <<'IDEOF'
import torch
import vllm

print("vllm", vllm.__version__, "| torch", torch.__version__)
print("device_count", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(" gpu", i, p.name, getattr(p, "gcnArchName", "?"))
try:
    from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
        w4a8_weight_layout,
    )

    print("W4A8_LAYOUT:", w4a8_weight_layout())
except Exception as e:
    print("W4A8_LAYOUT: n/a", type(e).__name__)
import os

for k in ("VLLM_ROCM_DENSE_GEMM_PATH_N", "VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION",
          "VLLM_W4A8_FUSE_CHAIN"):
    print("env", k, "=", os.environ.get(k, "<unset>"))
IDEOF

echo "=== GPU clocks BEFORE ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-before.txt 2>&1
grep -E "sclk|mclk" /results/clocks-before.txt | head -4

(
  for i in $(seq 1 1200); do
    echo "--- $(date -u +%FT%TZ)"
    rocm-smi --showuse --showmeminfo vram --showtemp --showclocks 2>&1
    sleep 5
  done
) > /results/gpu-sample.txt 2>&1 &
SAMPLER=$!

export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
export PYTHONDONTWRITEBYTECODE=1
# The production switches. They are also printed back from the serve process's
# own /proc/<pid>/environ below, because an `export` here proves nothing about
# what the engine inherited.
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
unset VLLM_W4A8_FUSE_CHAIN

run_serve() {  # run_serve <tag> <trace 0|1> <forms>
  tag="$1"; trace="$2"; forms="$3"
  echo "=== vllm serve tag=$tag trace=$trace forms=$forms ==="
  if [ "$trace" = 1 ]; then
    rm -rf "/results/trace-$tag"; mkdir -p "/results/trace-$tag"
    setsid rocprofv3 --kernel-trace -f csv -d "/results/trace-$tag" \
        --log-level fatal -- \
        vllm serve "$MODEL" @SERVE@ > "/results/serve-$tag.log" 2>&1 &
  else
    vllm serve "$MODEL" @SERVE@ > "/results/serve-$tag.log" 2>&1 &
  fi
  SRV=$!
  ok=0
  for i in $(seq 1 1200); do
    if curl -sf http://127.0.0.1:8123/health >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "$SRV" 2>/dev/null; then echo "SERVE_DIED_EARLY tag=$tag"; break; fi
    sleep 2
  done
  echo "SERVE_HEALTH_OK=$tag:$ok"
  if [ "$ok" != 1 ]; then
    tail -60 "/results/serve-$tag.log"
    kill -TERM -- "-$SRV" 2>/dev/null
    return 1
  fi
  # Read the switches back from the process that will run the kernels.
  for p in $(pgrep -f 'VLLM::Worker_TP'); do
    echo "WORKER_ENV pid=$p $(tr '\0' '\n' < /proc/$p/environ 2>/dev/null \
      | grep -E '^(VLLM_ROCM_DENSE_GEMM_PATH_N|VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION|VLLM_W4A8_FUSE_CHAIN)=' \
      | tr '\n' ' ')"
    break
  done
  grep -nE "all-reduce backends|GPU KV cache size|Maximum concurrency" \
      "/results/serve-$tag.log" | cut -c1-240 | head -4
  rocm-smi --showclocks --showtemp --showuse --showmeminfo vram \
      > "/results/clocks-$tag-loaded.txt" 2>&1

  echo "--- warmup tag=$tag"
  python3 /work/client.py --conc 8 --osl 48 --isl-filler 26 \
      --out "/results/client-$tag-warmup.json" | tail -6

  case "$forms" in
    *c8*) echo "--- c=8 tag=$tag (osl 128)"
          python3 /work/client.py --conc 8 --osl 128 --isl-filler 26 \
              --out "/results/client-$tag-c8.json" | tail -14 ;;
  esac
  case "$forms" in
    *c1*) echo "--- c=1 tag=$tag (osl 256)"
          python3 /work/client.py --conc 1 --osl 256 --isl-filler 26 \
              --out "/results/client-$tag-c1.json" | tail -14 ;;
  esac

  if [ "$trace" = 1 ]; then
    # SIGTERM the process GROUP so rocprofv3 finalises its own CSVs.
    kill -TERM -- "-$SRV" 2>/dev/null
    for i in $(seq 1 90); do kill -0 "$SRV" 2>/dev/null || break; sleep 2; done
    kill -0 "$SRV" 2>/dev/null && { echo "PROFILER_STILL_RUNNING"; kill -TERM "$SRV"; }
    sleep 8
    find "/results/trace-$tag" -name '*.csv' -printf '%s %p\n' | sort -rn
    du -sh "/results/trace-$tag"
  else
    kill "$SRV" 2>/dev/null
  fi
  wait "$SRV" 2>/dev/null
  sleep 8
  echo "SERVE_STOPPED=$tag"
}

# 1. the unprofiled wall reference: every wall ITL number comes from here.
run_serve base 0 @FORMS@ || echo BASE_SERVE_FAILED
# 2. the traced serve: one whole-lifetime trace, both concurrencies inside it.
TRACE_OK=0
run_serve trace 1 @FORMS@ && TRACE_OK=1 || echo TRACE_SERVE_FAILED

if [ "$TRACE_OK" = 1 ]; then
  echo "=== TRACE INVENTORY ==="
  TRACE=$(find /results/trace-trace -name '*_kernel_trace.csv' -printf '%s %p\n' \
    | sort -rn | head -1 | cut -d' ' -f2-)
  echo "picked trace: $TRACE ($(wc -l < "$TRACE") rows)"
  for form in c8 c1; do
    CJ="/results/client-trace-$form.json"
    [ -f "$CJ" ] || { echo "no client for $form"; continue; }
    echo "=== ANALYZE $form (buckets, occupancy, per-step) ==="
    python3 /work/analyze_step.py "$TRACE" "$CJ" --steps 30 --per-step \
        > "/results/step-$form.txt" 2>&1
    echo "STEP_RC_$form=$?"
    cat "/results/step-$form.txt"
    echo "=== ANALYZE $form (dense inventory) ==="
    python3 /work/analyze_dense.py inventory "$TRACE" "$CJ" --steps 30 \
        > "/results/dense-inv-$form.txt" 2>&1
    echo "DENSE_INV_RC_$form=$?"
    head -60 "/results/dense-inv-$form.txt"
  done
fi

echo "=== GPU clocks AFTER ==="
rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-after.txt 2>&1
kill "$SAMPLER" 2>/dev/null
echo "=== files ==="
ls -la /results
echo "=== SESSION DONE tag=@TAG@ ==="
exit 0
'''

TEMPLATE = """\
# c=8 decode-step decomposition on @IMAGE@. Measures; optimises nothing.
owner = "aviallon"
gpus = 2
lock_clocks = @LOCK@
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
    ap.add_argument("--model", default="/srv/models/Qwen4-35B-A3B-W4A8")
    ap.add_argument("--tag", default="c8")
    ap.add_argument("--forms", default="c8,c1")
    ap.add_argument("--no-lock-clocks", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    repo = "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a"
    image = a.image if "/" in a.image else f"{repo}:{a.image}"
    body = (
        SCRIPT.replace("@MODEL@", a.model)
        .replace("@IMAGE@", image)
        .replace("@TAG@", a.tag)
        .replace("@FORMS@", a.forms)
        .replace("@SERVE@", SERVE_COMMON)
        .replace("@CLIENT@", (HERE / "client.py").read_text().strip("\n"))
        .replace(
            "@ANALYZE_TRACE@", (HERE / "analyze_trace.py").read_text().strip("\n")
        )
        .replace(
            "@ANALYZE_STEP@", (HERE / "analyze_step.py").read_text().strip("\n")
        )
        .replace(
            "@ANALYZE_DENSE@", (HERE / "analyze_dense.py").read_text().strip("\n")
        )
    )
    if "'''" in body:
        raise SystemExit("session body would break the TOML literal string")
    out = (
        TEMPLATE.replace("@IMAGE@", image)
        .replace("@LOCK@", "false" if a.no_lock_clocks else "true")
        .replace("@SCRIPT@", body.strip("\n"))
    )
    pathlib.Path(a.out).write_text(out)
    print(f"wrote {a.out} ({len(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
