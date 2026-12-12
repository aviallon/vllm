#!/usr/bin/env python3
"""Render one serving session that censuses the prep kernels AND measures the n=8 degeneracy.

The c=8 A/B's greedy battery (8 requests in flight, temperature 0) produced one
token-salad completion out of eight in the default arm and none in its control.
`REPORT-W3-ROUTER.md` §6 and `REPORT-REPAIR.md` §6 record the same symptom as
**pre-existing** on this model at n >= 5 (`bracket` probe: 2/5 at n=5, 1/8 at
n=8) on the *anchor* image, so the control has to be measured on that image with
the same form — otherwise the salad is attributed to whatever changed last.

With `--trace 1`: one traced serve, a c=8 decode load, then the census — the
proof that the fused prep is on the wire in the engine. Either way, three greedy
batteries (8 in flight) and three bracket sweeps (n = 1, 2, 4, 5, 8), because the
degeneracy is a race and one pass says nothing.

Usage: make_degen_session.py --image TAG --out SPEC.toml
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

SCRIPT = r'''
set -uo pipefail
mkdir -p /work /results
MODEL=/srv/models/Qwen4-35B-A3B-W4A8
echo "=== n=8 degeneracy control: image=@IMAGE@ tag=@TAG@ ==="
cat > /work/client.py <<'CEOF'
@CLIENT@
CEOF
cat > /work/probe.py <<'PEOF'
@PROBE@
PEOF
python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))'
python3 -c 'import torch; [print("dev",i,torch.cuda.get_device_properties(i).name) for i in range(torch.cuda.device_count())]'
rocm-smi --showclocks 2>&1 | grep -E "sclk|mclk" | head -4
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
export PYTHONDONTWRITEBYTECODE=1

LOG=/results/serve-@TAG@.log
RPROF="$(command -v rocprofv3 || true)"
if [ "@TRACE@" = "1" ] && [ -n "$RPROF" ]; then
  rm -rf "/results/trace-@TAG@"; mkdir -p "/results/trace-@TAG@"
  setsid "$RPROF" --kernel-trace -f csv -d "/results/trace-@TAG@" --log-level fatal -- \
    @SERVE@ > "$LOG" 2>&1 &
else
  setsid @SERVE@ > "$LOG" 2>&1 &
fi
SRV=$!
sleep 3
kill -0 "$SRV" 2>/dev/null || { echo "SERVE_PID_DEAD"; tail -30 "$LOG"; exit 1; }
ok=0
for i in $(seq 1 900); do
  curl -sf http://127.0.0.1:8123/health >/dev/null 2>&1 && { ok=1; break; }
  kill -0 "$SRV" 2>/dev/null || { echo "SERVE_DIED_EARLY"; break; }
  sleep 2
done
echo "SERVE_HEALTH_OK=$ok"
[ "$ok" = 1 ] || { tail -40 "$LOG"; exit 1; }

if [ "@TRACE@" = "1" ]; then
  echo "=== the c=8 decode load (traced serve) ==="
  timeout -k 30 1200 python3 /work/client.py --mode load --n 16 --max-tokens 32 \
    --tag "@TAG@" > "/results/load-@TAG@.log" 2>&1
  echo "LOAD_@TAG@_RC=$?"
fi

# three passes: the degeneracy is a race, so one pass says nothing
for pass in 1 2 3; do
  echo "=== greedy battery pass $pass ==="
  timeout -k 30 900 python3 /work/client.py --mode greedy --max-tokens 64 \
    --tag "@TAG@-p$pass" > "/results/greedy-@TAG@-p$pass.log" 2>&1
  echo "GREEDY_@TAG@_p${pass}_RC=$?"
  python3 - "/results/greedy-@TAG@-p$pass.json" "$pass" <<'PYEOF'
import json, sys
try:
    g = json.load(open(sys.argv[1]))
except Exception as e:
    print("no greedy json:", e)
    raise SystemExit(0)
bad = 0
for i, r in enumerate(g):
    c = r["completion"]
    toks = c.split()
    uniq = len(set(toks))
    # the campaign's own symptom: a short cycle repeated over and over
    salad = (len(toks) > 12 and uniq <= 3) or 0 < len(c.strip()) < 8
    bad += 1 if salad else 0
    print(f"  [{i}] salad={salad} uniq={uniq} n_tok={len(toks)} {c[:60]!r}")
print(f"GREEDY_pass{sys.argv[2]}_SALAD={bad}/8")
PYEOF
  echo "=== bracket probe pass $pass (n = 1,2,4,5,8) ==="
  timeout -k 30 1200 python3 /work/probe.py --mode bracket --tag "@TAG@-p$pass" \
    --out /results/probe 2>&1 | tail -8
  echo "BRACKET_@TAG@_p${pass}_RC=$?"
done

kill -TERM -- "-$SRV" 2>/dev/null
for i in $(seq 1 90); do kill -0 "$SRV" 2>/dev/null || break; sleep 2; done
sleep 8
if [ "@TRACE@" = "1" ]; then
  for f in $(find "/results/trace-@TAG@" -name '*_kernel_trace.csv'); do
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
print("   the prep and MoE kernels, by name:")
for k in sorted(tot):
    if any(s in k for s in ("moe_prep", "moe_hist", "moe_schedule", "moe_scatter",
                            "moe_act_quant", "moe_gemm_w4a8", "moe_gemv", "topkGating")):
        print(f"   {cnt[k]:7d} {tot[k]/1e3:11.1f}  {k[:86]}")
print("   the dense GEMMs (path N proof):")
by = collections.Counter()
for k in tot:
    if "dense_gemm_n_kernel" in k or k.startswith("Cijk_"):
        by[k] += cnt[k]
print(f"   {sum(by.values()):7d} {sum(tot[k] for k in by)/1e3:11.1f}  "
      f"({len(by)} distinct names)")
PYEOF
  done
fi
echo "=== done tag=@TAG@ ==="
exit 0
'''

TEMPLATE = """\
# The n=8 degeneracy, measured on an image named on the command line.
owner = "aviallon"
gpus = 2
lock_clocks = true
image = "@IMAGE@"
active_deadline_seconds = 3600
results = true
cpu = "14"
memory = "124Gi"
shm_size = "16Gi"

host_mounts = [
  { path = "/srv/models", mount_path = "/srv/models", read_only = true },
]

script = '''
@SCRIPT@
'''"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="TAG (repo prefix is added)")
    ap.add_argument("--tag", default="degen")
    ap.add_argument("--trace", default="0",
                    help="1: wrap the serve in rocprofv3 and census the trace")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    repo = "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a"
    image = a.image if "/" in a.image else f"{repo}:{a.image}"
    body = (
        SCRIPT.replace("@IMAGE@", image)
        .replace("@TAG@", a.tag)
        .replace("@TRACE@", a.trace)
        .replace("@SERVE@", SERVE)
        .replace("@CLIENT@", (PAYLOADS / "client.py").read_text().strip("\n"))
        .replace("@PROBE@", (PAYLOADS / "probe.py").read_text().strip("\n"))
    )
    if "'''" in body:
        raise SystemExit("session body would break the TOML literal string")
    out = TEMPLATE.replace("@IMAGE@", image).replace("@SCRIPT@", body.strip("\n"))
    pathlib.Path(a.out).write_text(out)
    print(f"wrote {a.out} ({len(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
