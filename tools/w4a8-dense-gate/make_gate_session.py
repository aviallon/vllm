#!/usr/bin/env python3
"""Generate the gpu-test-session TOML for the DENSE-LINEAR gate (phase 2,
step 0 of DENSE-LINEAR-PROPOSAL.md).

Session `w4a8-dense-gate1` on aragorn's MI210 (gfx90a): benches the 16 dense
linear shape families of the proposal's §1 at n = 1,2,3,4,5,6,8,16,32 against
every implementation already in the image (ops.wvSplitK, F.linear, LLMM1, the
unit-output reduction, aiter's gemm_a16w16/tgemm, and the dispatcher entry
point itself). No kernel is built: this is the gate that decides whether one
is needed.

Usage: make_gate_session.py <out.toml> [bench_dense_gate.py|bench_dense_gate_graph.py]
Submit with tools/gpu-test-session-16443.sh submit <out.toml>.
"""

# ruff: noqa: TID251, B023, SIM115, B007, F841, E501, D403, SIM905, F541
# - the closures over loop variables are the point: every measured cell
#   builds its own captured graph, and the CSV writers live for the run.
# - the long lines are the printed tables, kept one row one line.

import base64
import hashlib
import os
import sys
from datetime import date

IMAGE = (
    "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:"
    "v0.31.1rc0-987685cbd8-justai124@sha256:"
    "1957b55fc0e9137c126e2b1d459fed3e6999f44aa7629f8176bcc9c4d8b7ab2b"
)

SCRIPT = """\
set -u
echo "=== toolchain ==="
command -v python3 >/dev/null 2>&1 || { echo "FATAL: no python3"; exit 1; }
python3 -c 'import torch; print("torch", torch.__version__)'
echo "=== GPU snapshot BEFORE (rocm-smi / amd-smi) ==="
( rocm-smi --showtemp --showuse --showmemuse --showpower 2>&1 || true ) | head -60
( amd-smi metric --clock --temperature --power --usage 2>&1 || true ) | head -80
cd /work
echo "=== decode the bench source ==="
base64 -d > __SCRIPT__ <<'B64EOF'
__B64__
B64EOF
wc -c __SCRIPT__
sha256sum __SCRIPT__
echo "=== the gate ==="
timeout 3600 python3 __SCRIPT__
RC=$?
echo "=== gate rc=$RC ==="
echo "=== GPU snapshot AFTER ==="
( rocm-smi --showtemp --showuse --showmemuse --showpower 2>&1 || true ) | head -60
( amd-smi metric --clock --temperature --power --usage 2>&1 || true ) | head -80
echo "=== artifacts in /results ==="
ls -la /results 2>/dev/null || true
echo "=== head of the CSV ==="
head -5 /results/dense-gate.csv 2>/dev/null || true
exit $RC
"""


def main() -> None:
    out = sys.argv[1]
    which = sys.argv[2] if len(sys.argv) > 2 else "bench_dense_gate.py"
    here = os.path.dirname(os.path.abspath(__file__))
    src = f"{here}/{which}"
    with open(src, "rb") as f:
        raw = f.read()
    b64 = base64.b64encode(raw).decode()
    wrapped = "\n".join(b64[i : i + 76] for i in range(0, len(b64), 76))
    script = SCRIPT.replace("__B64__", wrapped).replace("__SCRIPT__", which)
    sha = hashlib.sha256(raw).hexdigest()[:12]
    toml = f"""# gpu-test session — DENSE-LINEAR gate (DENSE-LINEAR-PROPOSAL.md phase 2,
# step 0): the 16 dense linear shape families of §1 x n = 1,2,3,4,5,6,8,16,32
# x every implementation already present in the image. Generated
# {date.today().isoformat()} by tools/w4a8-dense-gate/make_gate_session.py
# from {which} (sha256 {sha}...). Nothing is built here: no
# kernel, no wheel. Full log:
# /srv/gpu-test-sessions/gpu-test-<session>/session.log on aragorn.
owner = "aviallon"
gpus = 1
lock_clocks = true
image = "{IMAGE}"
active_deadline_seconds = 5400
# keep the Job+pod after completion so a failure is post-mortem-readable
ttl_seconds_after_finished = 86400

script = '''
{script}'''
"""
    with open(out, "w") as f:
        f.write(toml)
    print(f"wrote {out} ({len(toml)} bytes, bench sha256 {sha})")


if __name__ == "__main__":
    main()
