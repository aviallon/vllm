#!/usr/bin/env python3
"""Render a short session that says WHY the HC fused projection is not selected.

One traced serve at the shipped default, one c=8 decode load, then:

  * the serve log's own verdict lines (`HC fused inject ...`, emitted once per
    distinct set of inputs, so the prefill refusal and the decode refusal are
    separate lines);
  * a kernel census reduced to the two ratios that decide it:
    `_hc_silu_kernel / topkGating` (2.0 = one silu per block input, i.e. the
    fused branch never ran; ~0 = it did) and
    `dense_gemm_n_kernel / topkGating` (the projections themselves).

The ratios are load-length independent, which is why the session can be short.

Usage: make_hc_probe_session.py --image TAG[@sha256:...] --out SPEC.toml
"""

from __future__ import annotations

import argparse
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
PROFILE = HERE.parent / "w4a8-c8-profile"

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

SCRIPT = r'''
set -uo pipefail
mkdir -p /work /results
MODEL=/srv/models/Qwen4-35B-A3B-W4A8
echo "=== HC fused-inject selection probe: image=@IMAGE@ ==="
[ -f "$MODEL/config.json" ] || { echo "FATAL: $MODEL/config.json absent"; exit 1; }

cat > /work/client.py <<'CEOF'
@CLIENT@
CEOF

python3 -c 'import importlib.metadata as m; import vllm, torch; print("vllm", m.version("vllm"), "| torch", torch.__version__)'
python3 -c 'import os; print("HC switch:", os.environ.get("VLLM_QWEN4_HC_FUSED_INJECT", "<unset>"))'
rocm-smi --showclocks 2>&1 | grep -E "sclk|mclk" | head -4

export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
export PYTHONDONTWRITEBYTECODE=1
RPROF="$(command -v rocprofv3 || true)"
[ -n "$RPROF" ] || { echo "FATAL: no rocprofv3"; exit 1; }

LOG=/results/serve-probe.log
rm -rf /results/trace-probe; mkdir -p /results/trace-probe
echo "=== vllm serve under rocprofv3 ==="
setsid "$RPROF" --kernel-trace -f csv -d /results/trace-probe --log-level fatal -- \
  @SERVE@ > "$LOG" 2>&1 &
SERVE_PID=$!
sleep 3
kill -0 "$SERVE_PID" 2>/dev/null || { echo "SERVE_PID_DEAD_IMMEDIATELY"; tail -40 "$LOG"; exit 1; }
ok=0
for i in $(seq 1 600); do
  if curl -sf http://127.0.0.1:8123/health >/dev/null 2>&1; then ok=1; break; fi
  if ! kill -0 "$SERVE_PID" 2>/dev/null; then echo "SERVE_DIED_EARLY"; break; fi
  sleep 2
done
echo "SERVE_HEALTH_OK=$ok"
[ "$ok" = 1 ] || { tail -60 "$LOG"; exit 1; }
grep -nE "dense GEMM path N ACTIVE.*272,8192" "$LOG" | cut -c1-200 | head -2
for p in $(pgrep -f 'VLLM::Worker_TP'); do
  echo "WORKER_ENV pid=$p $(tr '\0' '\n' < /proc/$p/environ 2>/dev/null \
    | grep -E '^VLLM_QWEN4_HC_FUSED_INJECT=' | tr '\n' ' ')"; break
done

echo "--- warmup (compile + capture) ---"
python3 /work/client.py --conc 8 --osl 16 --isl-filler 26 \
  --out /results/client-warm.json > /results/client-warm.log 2>&1
echo "WARM_RC=$?"
tail -4 /results/client-warm.log

echo "--- the c=8 decode load the census is taken over ---"
timeout -k 30 600 python3 /work/client.py --conc 8 --osl 32 --isl-filler 26 \
  --out /results/client-load.json > /results/client-load.log 2>&1
echo "LOAD_RC=$?"
tail -6 /results/client-load.log

kill -TERM -- "-$SERVE_PID" 2>/dev/null
for i in $(seq 1 120); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 2; done
kill -0 "$SERVE_PID" 2>/dev/null && { echo "PROFILER_STILL_RUNNING"; kill -TERM "$SERVE_PID"; }
sleep 8
wait "$SERVE_PID" 2>/dev/null

echo "=== THE VERDICT LINES ==="
grep -nE "HC fused inject" "$LOG" | cut -c1-320 || echo "(no verdict line at all: the branch was never reached)"
echo "=== every path-N activation line (the prewarm set) ==="
grep -oE "weight \[[0-9]+,[0-9]+\]" "$LOG" | sort -u | tr '\n' ' '; echo

echo "=== CENSUS ==="
for f in $(find /results/trace-probe -name '*_kernel_trace.csv'); do
  echo "-- $f ($(wc -l < "$f") rows)"
  python3 - "$f" <<'PYEOF'
import collections, csv, sys
c = collections.Counter()
for r in csv.DictReader(open(sys.argv[1], newline="")):
    c[r["Kernel_Name"]] += 1
base = sum(v for k, v in c.items() if k.startswith("vllm::moe::topkGating"))
def n(sub):
    return sum(v for k, v in c.items() if sub in k)
print(f"   topkGating (one per MoE call) = {base}")
for name, sub in (("_hc_silu_kernel", "_hc_silu_kernel"),
                  ("_hc_combine_norm_kernel", "_hc_combine_norm_kernel"),
                  ("_hc_gate_mix_kernel", "_hc_gate_mix_kernel")):
    v = n(sub)
    print(f"   {name:26s} {v:7d}   per MoE call = {v / base:.3f}" if base else "   no base")
PYEOF
done

echo "=== SESSION DONE ==="
exit 0
'''

TEMPLATE = """\
# Why the HC fused projection is not selected, on @IMAGE@. Diagnosis only.
owner = "aviallon"
gpus = 2
lock_clocks = true
image = "@IMAGE@"
active_deadline_seconds = 3600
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
        SCRIPT.replace("@IMAGE@", image)
        .replace("@SERVE@", SERVE)
        .replace("@CLIENT@", (PROFILE / "client.py").read_text().strip("\n"))
    )
    if "'''" in body:
        raise SystemExit("session body would break the TOML literal string")
    out = TEMPLATE.replace("@IMAGE@", image).replace("@SCRIPT@", body.strip("\n"))
    pathlib.Path(a.out).write_text(out)
    print(f"wrote {a.out} ({len(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
