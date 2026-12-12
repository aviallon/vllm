#!/usr/bin/env python3
"""Render a gpu-test session that gates the widened MoE prep band.

One GPU, one image, three arms differing only by VLLM_W4A8_FUSE_CHAIN
(1 = W1 only, i.e. the pre-wave six-launch prep; 3 = W1+W2, the fused prep;
7 = the shipped default). Per arm:

  * the op against an fp32 emulation of the kernel's pipeline, built from the
    logical int4 codes (the repo's own reference cannot read a V5 buffer), at
    M = 1, 4 (GEMV band) and 8 (the GEMM band this change touches);
  * the op output dumped at each M, so the arms can be diffed with each other;
  * the op timed at M = 8, to price the launch removal;
  * a rocprofv3 kernel trace of the timed loop, which names the kernels: the
    proof is `moe_prep_decode_kernel` present and hist/schedule/scatter/
    act_quant gone in the W2 arm, and the reverse in the W1 arm.

Usage:
  make_gate_session.py --image TAG --out SPEC.toml
"""

from __future__ import annotations

import argparse
import pathlib

HERE = pathlib.Path(__file__).resolve().parent

SCRIPT = r'''
set -uo pipefail
mkdir -p /work /results
cd /work
echo "=== prep-band gate: image=@IMAGE@ tag=@TAG@ ==="

cat > /work/prep_probe.py <<'PEOF'
@PROBE@
PEOF

echo "=== identity ==="
python3 -c 'import importlib.metadata as m; import vllm, torch; print("vllm", m.version("vllm"), "| torch", torch.__version__)'
python3 -c 'import torch; [print("dev",i,torch.cuda.get_device_properties(i).name,getattr(torch.cuda.get_device_properties(i),"gcnArchName","?")) for i in range(torch.cuda.device_count())]'
rocm-smi --showclocks --showtemp --showuse 2>&1 | grep -E "sclk|mclk|Temperature" | head -4

PY=python3

export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1
export PYTHONDONTWRITEBYTECODE=1
RPROF="$(command -v rocprofv3 || true)"
echo "rocprofv3: ${RPROF:-<absent>}"

for arm in 1 3 unset; do
  if [ "$arm" = "unset" ]; then unset VLLM_W4A8_FUSE_CHAIN; else export VLLM_W4A8_FUSE_CHAIN=$arm; fi
  echo
  echo "############ ARM chain=$arm ############"
  echo "--- numeric + timing (M=1,4,8) ---"
  timeout -k 10 1800 "$PY" /work/prep_probe.py "$arm" 200 "/results/out-$arm" \
      > "/results/probe-$arm.log" 2>&1
  echo "PROBE_RC_$arm=$?"
  grep -E '^(arm=|chain env|M=|TIME|OP_VS_REFERENCE_VERDICT|CELLS)' "/results/probe-$arm.log" || tail -20 "/results/probe-$arm.log"

  if [ -n "$RPROF" ]; then
    echo "--- the census: rocprofv3 around the same loop at M=8 ---"
    rm -rf "/results/trace-$arm"; mkdir -p "/results/trace-$arm"
    timeout -k 10 1800 "$RPROF" --kernel-trace -f csv -d "/results/trace-$arm" --log-level fatal -- \
        "$PY" /work/prep_probe.py "$arm" 100 \
        > "/results/trace-run-$arm.log" 2>&1
    echo "TRACE_RC_$arm=$?"
    for f in $(find "/results/trace-$arm" -name '*_kernel_trace.csv'); do
      echo "-- $f"
      python3 - "$f" <<'PYEOF'
import collections, csv, sys
tot = collections.Counter(); cnt = collections.Counter()
for r in csv.DictReader(open(sys.argv[1], newline="")):
    try:
        d = int(r["End_Timestamp"]) - int(r["Start_Timestamp"])
    except (KeyError, TypeError, ValueError):
        continue
    tot[r["Kernel_Name"]] += d; cnt[r["Kernel_Name"]] += 1
print(f"   {'n':>6} {'us_total':>10}  kernel")
for k, v in tot.most_common():
    print(f"   {cnt[k]:6d} {v/1e3:10.1f}  {k[:88]}")
PYEOF
    done
  fi
done

echo
echo "=== CROSS-ARM: the op's output at the same inputs ==="
python3 - <<'PYEOF'
import torch
for M in (1, 4, 8):
    try:
        a = torch.load(f"/results/out-1-M{M}.pt", weights_only=True)
        b = torch.load(f"/results/out-3-M{M}.pt", weights_only=True)
        bd = torch.load(f"/results/out-unset-M{M}.pt", weights_only=True)
    except Exception as e:
        print(f"M={M}: no dump ({e})"); continue
    den = b.abs().amax().clamp(min=1e-6)
    r13 = ((a - b).abs().amax() / den).item()
    r3d = ((bd - b).abs().amax() / den).item()
    n13 = (a != b).sum().item()
    print(f"M={M}: chain1 vs chain3 rel_dev={r13:.3e} differing={n13}/{a.numel()}"
          f" | chain3 vs unset rel_dev={r3d:.3e}")
PYEOF

echo "=== clocks after ==="
rocm-smi --showclocks --showtemp --showuse 2>&1 | grep -E "sclk|mclk|Temperature" | head -4
ls -la /results
echo "=== GATE SESSION DONE tag=@TAG@ ==="
exit 0
'''

TEMPLATE = """\
# The widened MoE prep band, gated through the production op. One GPU.
owner = "aviallon"
gpus = 1
lock_clocks = true
image = "@IMAGE@"
active_deadline_seconds = 3600
results = true
cpu = "3"
memory = "32Gi"
shm_size = "8Gi"

host_mounts = [
  { path = "/srv/models", mount_path = "/srv/models", read_only = true },
]

script = '''
@SCRIPT@
'''"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="TAG (repo prefix is added)")
    ap.add_argument("--tag", default="c8gate")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    repo = "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a"
    image = a.image if "/" in a.image else f"{repo}:{a.image}"
    body = (
        SCRIPT.replace("@IMAGE@", image)
        .replace("@TAG@", a.tag)
        .replace("@PROBE@", (HERE / "payload/prep_probe.py").read_text().strip("\n"))
    )
    if "'''" in body:
        raise SystemExit("session body would break the TOML literal string")
    out = TEMPLATE.replace("@IMAGE@", image).replace("@SCRIPT@", body.strip("\n"))
    pathlib.Path(a.out).write_text(out)
    print(f"wrote {a.out} ({len(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
