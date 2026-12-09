#!/usr/bin/env python3
"""Render a gpu-test session that runs ONLY the isolated MoE microbench.

No checkpoint is served, no aiperf, no model load: the session allocates the
TP=2 shard's weights in the layout each path expects and times one MoE layer.
It exists because a per-call number is only readable next to the protocol that
produced it, and because the BF16 reference has to be the Triton path serving
runs, not a bare torch GEMM.

Three things run, in this order:
  1. the unprofiled comparison: {w4a8, bf16} x M {1,8,32} x {amortized,
     sync_per_rep, l2_flush};
  2. a SHORT profiled pass (rocprofv3 --kernel-trace, 20 reps) per path at
     M=1 and M=8, whose only job is to prove the standalone runs the SAME
     kernels the serving trace shows, at the same per-call cost — the check
     that turns "fused_experts_impl is the BF16 path" from a claim into a
     measurement;
  3. the BF16 Triton config resolved per M (tuned file vs default), so nobody
     can dismiss the BF16 side as untuned.

Usage: make_microbench_session.py [--tp 2] [--gpus 1] > s.toml
"""

from __future__ import annotations

import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent

IMAGE = (
    "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.31.1rc0-05ebd35c43-justai121@"
    "sha256:649411d4e0de241baa44275be6bcfaa536d1d668ef5a33bb1730839918f9f9bf"
)

TEMPLATE = """\
# Isolated MoE microbench: the seam's W4A8 op vs the BF16 Triton reference, at
# the TP=2 serving shapes. No server, no model load — one MoE layer per call.
#
# Question: at the shapes serving actually runs, does the ISOLATED W4A8 kernel
# already beat the BF16 path, and by how much per M? That separates "the kernel
# has work to do" from "the serving plumbing costs the difference".
#
# lock_clocks=true: a 90 us per-call table is not readable with roaming clocks.
owner = "aviallon"
gpus = @@GPUS@@
lock_clocks = true
image = "@@IMAGE@@"
cpu = "30"   # the clock-lock sidecar adds 50m; the queue quota is 32 total
memory = "120Gi"
shm_size = "16Gi"
active_deadline_seconds = 3600
ttl_seconds_after_finished = 86400
results = true

script = '''
set -uo pipefail
mkdir -p /work /results
MODEL="/srv/models/Qwen4-35B-A3B"
if [ ! -f "$MODEL/config.json" ]; then echo "FATAL: $MODEL/config.json absent — /srv/models not mounted"; exit 1; fi

echo "=== identity ==="
python3 -c 'import torch; [print(i, torch.cuda.get_device_properties(i).name, getattr(torch.cuda.get_device_properties(i),"gcnArchName","?"), round(torch.cuda.get_device_properties(i).total_memory/2**30,1), "GiB") for i in range(torch.cuda.device_count())]'
python3 - <<'IDEOF'
import importlib.metadata as m

import torch
import vllm
import vllm._custom_ops as _cops

print("vllm", vllm.__version__, "dist", m.version("vllm"))
try:
    print("SEAM_OP_REGISTERED:", torch.ops._rocm_C.moe_w4a8_moe_gfx90a)
except AttributeError as e:
    print("SEAM_OP_MISSING:", e)
print("ROCm:", getattr(torch.version, "hip", "?"), "torch", torch.__version__)
IDEOF
echo "=== clocks (lock sidecar acked) ==="
rocm-smi --showclocks | grep -E "sclk|mclk" | head -6

cat > /work/moe_path_microbench.py <<'MBEOF'
@@MICROBENCH@@
MBEOF
python3 -c "import ast; ast.parse(open('/work/moe_path_microbench.py').read())" && echo "INLINED_TOOL_OK"

RPROF="$(command -v rocprofv3 || true)"
if [ -z "$RPROF" ]; then RPROF="$(ls /usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/bin/rocprofv3 2>/dev/null || true)"; fi
echo "ROCPROF=$RPROF"

# ---- 1. the unprofiled comparison -------------------------------------
# M = tokens in the step: 1/8/32 are the c=1/c=8/c=32 decode bands, 64 and 128
# are beyond it and show where the int4 path crosses BF16. Protocols: the three
# wall ones the campaign used, plus `graph` (captured replay = the serving
# regime, free of the per-call host cost a plain loop pays for the Triton path)
# and `cpu` (that host cost itself).
echo "=== comparison: w4a8 vs bf16, TP=@@TP@@ shapes, M=1,8,32,64,128 ==="
timeout -k 10 1800 python3 /work/moe_path_microbench.py --path both --tp @@TP@@ \\
  --ms 1,8,32,64,128 --reps 300 \\
  --out /results/moe_path_tp@@TP@@.json 2>&1 | tee /results/microbench-tp@@TP@@.log
echo "MICROBENCH_RC=${PIPESTATUS[0]}"
grep -c '^RESULT' /results/microbench-tp@@TP@@.log | sed 's/^/RESULT_LINES=/'

# ---- 2. the "same kernels as serving" proof ---------------------------
# A 20-rep run per path at M=1 and M=8 under rocprofv3: the CSV must contain the
# kernel multiset the serving trace shows, and the per-call totals must land on
# the serving per-layer cost.
if [ -n "$RPROF" ]; then
  for PATHNAME in w4a8 bf16; do
    for M in 1 8 32; do
      d="/results/prof-$PATHNAME-M$M"
      mkdir -p "$d"
      timeout -k 10 600 "$RPROF" --kernel-trace -f csv -d "$d" -o "mb-$PATHNAME-M$M" -- \\
        python3 /work/moe_path_microbench.py --path "$PATHNAME" --tp @@TP@@ \\
          --ms "$M" --reps 20 --out "/results/mb-$PATHNAME-M$M.json" \\
          > "/results/prof-$PATHNAME-M$M.log" 2>&1
      echo "PROF $PATHNAME M=$M rc=$? csv=$(ls "$d"/*.csv 2>/dev/null | wc -l)"
      grep -E "^RESULT" "/results/prof-$PATHNAME-M$M.log" | head -3
    done
  done
else
  echo "WARN: rocprofv3 not found — no kernel-identity proof"
fi

echo "=== kernel names seen in the profiled runs ==="
python3 - <<'PYEOF'
import collections
import csv
import glob
import os

for d in sorted(glob.glob("/results/prof-*")):
    files = glob.glob(os.path.join(d, "*kernel_trace*.csv"))
    if not files:
        print(f"{os.path.basename(d)}: NO CSV")
        continue
    c = collections.Counter()
    for f in files:
        with open(f, newline="") as fh:
            rd = csv.DictReader(fh)
            col = next((x for x in (rd.fieldnames or []) if "Kernel_Name" in x), None)
            if not col:
                continue
            for row in rd:
                c[row[col]] += 1
    print(f"--- {os.path.basename(d)} ({sum(c.values())} dispatches)")
    for name, n in c.most_common(10):
        print(f"    {n:6d}  {name[:110]}")
PYEOF

rocm-smi --showclocks --showtemp --showuse --showmeminfo vram > /results/clocks-after.txt 2>&1
echo "=== session files ==="
ls -la /results
exit 0
'''"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=IMAGE)
    ap.add_argument("--tp", default="2")
    ap.add_argument("--gpus", default="1")
    a = ap.parse_args()
    out = (
        TEMPLATE.replace("@@IMAGE@@", a.image)
        .replace("@@TP@@", a.tp)
        .replace("@@GPUS@@", a.gpus)
        .replace("@@MICROBENCH@@",
                 (HERE / "w4a8_op_microbench.py").read_text().rstrip("\n"))
    )
    assert "@@" not in out, "unsubstituted placeholder"
    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
