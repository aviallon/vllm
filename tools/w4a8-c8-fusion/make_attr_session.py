#!/usr/bin/env python3
"""Render a gpu-test session that ATTRIBUTES every decode-step launch to a call site.

One serve, TP=2, the production flag set verbatim EXCEPT `cudagraph_mode=NONE`:
inside a graph replay the kernels are issued by the graph, so kineto has no
CPU op to correlate them with, and the whole instrument returns unattributed
rows. Turning capture off (not `--enforce-eager`: the graph is skipped, the
torch.compile artifact is kept) makes every launch carry its `cpu_op` and its
`Input Dims`, which is what this session is for. NO performance number is read
from this arm -- the kernel COUNTS are the artifact, and they are the same.

Usage: make_attr_session.py --image TAG --out SPEC.toml
"""

from __future__ import annotations

import argparse
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
PAYLOAD = HERE / "payload"

SERVE = (
    "vllm serve $MODEL --tensor-parallel-size 2 --trust-remote-code "
    "--served-model-name qwen4-speed --port 8123 "
    "--max-num-seqs 128 --async-scheduling --enable-prefix-caching "
    "--seed 42 --generation-config=auto "
    "--gpu-memory-utilization 0.95 --max-num-batched-tokens 4096 "
    "--optimization-level 3 -cc.cudagraph_mode=NONE "
    "-cc.pass_config.fuse_norm_quant=True "
    "--performance-mode interactivity "
    '--profiler-config \'{"profiler":"torch",'
    '"torch_profiler_dir":"/results/tprof",'
    '"torch_profiler_with_stack":true,'
    '"torch_profiler_record_shapes":true}\''
)

SCRIPT = r'''
set -uo pipefail
mkdir -p /work /results
MODEL=/srv/models/Qwen4-35B-A3B-W4A8
echo "=== launch attribution: image=@IMAGE@ tag=@TAG@ ==="
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent"; exit 1; }

cat > /work/client.py <<'CEOF'
@CLIENT@
CEOF
cat > /work/attribute_kernels.py <<'AEOF'
@ATTRIBUTE@
AEOF

echo "=== identity ==="
python3 -c 'import importlib.metadata as m; import vllm, torch; print("vllm", m.version("vllm"), "| torch", torch.__version__)'
python3 -c 'import torch; [print("dev",i,torch.cuda.get_device_properties(i).name,getattr(torch.cuda.get_device_properties(i),"gcnArchName","?")) for i in range(torch.cuda.device_count())]'

rocm-smi --showclocks 2>&1 | grep -E "sclk|mclk" | head -4
(
  for i in $(seq 1 1000); do
    rocm-smi --showuse --showmeminfo vram --showtemp --showclocks 2>&1
    sleep 5
  done
) > /results/gpu-sample.txt 2>&1 &
SAMPLER=$!

export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
export PYTHONDONTWRITEBYTECODE=1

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
  for i in $(seq 1 120); do vram_released && return 0; sleep 10; done
  echo "FATAL: VRAM not released"
  return 1
}

LOG=/results/serve-attr.log
echo "=== vllm serve tag=attr (cudagraph OFF, torch profiler ON) ==="
setsid @SERVE@ > "$LOG" 2>&1 &
SERVE_PID=$!
sleep 3
kill -0 "$SERVE_PID" 2>/dev/null || { echo "SERVE_PID_DEAD_IMMEDIATELY"; tail -40 "$LOG"; exit 1; }
ok=0
for i in $(seq 1 900); do
  if curl -sf http://127.0.0.1:8123/health >/dev/null 2>&1; then ok=1; break; fi
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "SERVE_DIED_EARLY"; break; fi
  sleep 2
done
echo "SERVE_HEALTH_OK=$ok"
[ "$ok" = 1 ] || { tail -60 "$LOG"; exit 1; }
grep -nE "cudagraph|profiler" "$LOG" | cut -c1-200 | head -6

echo "--- warmup (compile + kernels) ---"
python3 /work/client.py --conc 8 --osl 32 --isl-filler 26 \
    --out /results/client-warm.json > /results/client-warm.log 2>&1
tail -6 /results/client-warm.log

echo "--- START_PROFILE ---"
curl -sf -X POST http://127.0.0.1:8123/start_profile -H 'Content-Type: application/json' \
    -d '{}' -o /results/start_profile.out -w 'start_rc=%{http_code}\n'
sleep 2
echo "--- the c=8 decode load, under the profiler ---"
timeout -k 30 900 python3 /work/client.py --conc 8 --osl 24 --isl-filler 26 \
    --out /results/client-attr.json > /results/client-attr.log 2>&1
echo "CLIENT_ATTR_RC=$?"
tail -8 /results/client-attr.log
sleep 3
echo "--- STOP_PROFILE ---"
curl -sf -X POST http://127.0.0.1:8123/stop_profile -o /results/stop_profile.out \
    -w 'stop_rc=%{http_code}\n'
for i in $(seq 1 60); do
  T=$(find /results/tprof -name '*.json*' -newer /results/start_profile.out 2>/dev/null | head -1)
  [ -n "$T" ] && break
  sleep 5
done
find /results/tprof -type f -printf '%s %p\n' | sort -rn | head -5
T=$(find /results/tprof -name '*.json*' -printf '%s %p\n' | sort -rn | head -1 | cut -d' ' -f2-)
echo "TRACE=$T"
if [ -n "$T" ]; then
  python3 /work/attribute_kernels.py "$T" --top 45 > /results/attribution.txt 2>&1
  echo "ATTRIB_RC=$?"
  sed -n '1,120p' /results/attribution.txt
fi

stop_serve
kill "$SAMPLER" 2>/dev/null
echo "=== files ==="
ls -la /results
echo "=== SESSION DONE tag=@TAG@ ==="
exit 0
'''

TEMPLATE = """\
# Launch attribution on @IMAGE@. Instrument only: no throughput is read here.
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
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    repo = "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a"
    image = a.image if "/" in a.image else f"{repo}:{a.image}"
    body = (
        SCRIPT.replace("@MODEL@", "/srv/models/Qwen4-35B-A3B-W4A8")
        .replace("@IMAGE@", image)
        .replace("@TAG@", "attr")
        .replace("@SERVE@", SERVE)
        .replace("@CLIENT@", (PAYLOAD.parent.parent / "w4a8-c8-profile/client.py")
                 .read_text().strip("\n"))
        .replace("@ATTRIBUTE@", (PAYLOAD / "attribute_kernels.py")
                 .read_text().strip("\n"))
    )
    if "'''" in body:
        raise SystemExit("session body would break the TOML literal string")
    out = TEMPLATE.replace("@IMAGE@", image).replace("@SCRIPT@", body.strip("\n"))
    pathlib.Path(a.out).write_text(out)
    print(f"wrote {a.out} ({len(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
