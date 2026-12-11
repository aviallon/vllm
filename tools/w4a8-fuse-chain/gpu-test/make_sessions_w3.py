#!/usr/bin/env python3
"""Render the W3 (router/top-k) sessions.

  w3-probe-1   1 GPU, the SHIPPED image: decompose the cost of the generic
               selection before writing anything. k=1 vs k=8 isolates the
               per-k-round butterfly, zeros-bias vs no-bias swaps the algorithm
               inside one binary, so both the arithmetic and the price of the
               two selections are measured on the image that is deployed.
  w3-ab-1      2 GPUs, the image WITH the port: the same A/B (now across two
               algorithms rather than two addresses), then the campaign's own
               serving protocol on the new image — two aiperf F1 c=1 passes,
               the coherence probes, and one profiled serve for the census, in
               which topkGating's per-call time at the decode grid is the
               number that says whether the port reached the wire.

Usage: make_sessions_w3.py --image TAG@sha256:DIGEST [--only probe|ab]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import lzma
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAYLOAD = HERE / "payload"
OUT = HERE / "specs"

XZDECODE = (
    'python3 -c "import base64,lzma,sys;'
    'sys.stdout.buffer.write(lzma.decompress(base64.b64decode(sys.stdin.read())))"'
)

HEAD_PROBE = """# W3 router/top-k session — @WHAT@
#
# @WHY@
owner = "aviallon"
gpus = 1
lock_clocks = true
image = "@IMAGE@"
active_deadline_seconds = 3600
results = true
cpu = "4"
memory = "16Gi"
ttl_seconds_after_finished = 86400

script = \'\'\'
set -uo pipefail
mkdir -p /work /results
export HSA_ENABLE_IPC_MODE_LEGACY=0

echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import torch;print("device_count",torch.cuda.device_count());
[print(i,torch.cuda.get_device_properties(i).name,getattr(torch.cuda.get_device_properties(i),"gcnArchName","?")) for i in range(torch.cuda.device_count())]'
python3 -c 'import importlib.metadata as m;print("vllm",m.version("vllm"))'
rocm-smi --showclocks 2>&1 | grep -E "sclk|mclk" | head -4

@EMBEDS@
echo "=== the router: numerics + timing decomposition ==="
timeout -k 10 1200 python3 /work/topk_bench.py --out /results/topk-bench.json
echo "TOPK_BENCH_RC=$?"

rocm-smi --showclocks 2>&1 | grep -E "sclk|mclk" | head -4
\'\'\'

# LAST in the file on purpose: a key after a table header belongs to that table.
[env]
HSA_ENABLE_IPC_MODE_LEGACY = "0"
PYTHONDONTWRITEBYTECODE = "1"
"""

HEAD_AB = """# W3 router/top-k session — @WHAT@
#
# @WHY@
owner = "aviallon"
gpus = 2
lock_clocks = true
image = "@IMAGE@"
active_deadline_seconds = 10800
results = true
cpu = "14"
memory = "120Gi"
shm_size = "16Gi"
ttl_seconds_after_finished = 86400

host_mounts = [
  { path = "/srv/models", mount_path = "/srv/models", read_only = true },
]

script = \'\'\'
set -uo pipefail
mkdir -p /work /results
export HSA_ENABLE_IPC_MODE_LEGACY=0
export VLLM_ROCM_DENSE_GEMM_PATH_N=1
export VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION=1

echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import torch;print("device_count",torch.cuda.device_count());
[print(i,torch.cuda.get_device_properties(i).name,getattr(torch.cuda.get_device_properties(i),"gcnArchName","?")) for i in range(torch.cuda.device_count())]'
python3 -c 'import importlib.metadata as m;print("vllm",m.version("vllm"))'
echo "image: @IMAGE@"

@EMBEDS@
echo "=== A. the router, both algorithms, one binary ==="
timeout -k 10 1200 python3 /work/topk_bench.py --out /results/topk-bench.json \\
  | tee /results/topk-bench.log
echo "TOPK_BENCH_RC=$?"
# A failing bitwise gate stops the session: a serving number from a selection
# that does not agree with the one it replaces is not worth measuring.
grep -q "^TOPK_NUMERIC_OK=1" /results/topk-bench.log || \\
  { echo "FATAL: the two selections disagree; stopping before serving"; exit 1; }

echo "=== B. the campaign's serving protocol on this image ==="
"""

TAIL = """\'\'\'

# LAST in the file on purpose: in TOML every key after a table header belongs to
# that table (a `script` written below [env] becomes env.script).
[env]
@EXTRA_ENV@HSA_ENABLE_IPC_MODE_LEGACY = "0"
VLLM_WORKER_MULTIPROC_METHOD = "spawn"
PYTHONDONTWRITEBYTECODE = "1"
VLLM_ROCM_DENSE_GEMM_PATH_N = "1"
VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION = "1"
"""

PROBE_WHAT = "the shipped image (justai130), 1 GPU"
PROBE_WHY = """# W3 replaces the generic k-round butterfly in `topkGating` with the CUDA path's
# one-row-per-lane-group selection. Before writing it, measure what the shipped
# kernel spends: the census gives 16.6 us per decode call (512 rows) against a
# ~2.6 us launch floor, and nothing attributes that gap. Same binary,
# `bias=zeros` forces the generic loop and `bias=None` the fast path, so the
# timing and the bitwise comparison of the two selections come out of one build.
"""

AB_WHAT = "the image with the port (justai131), 2 GPUs"
AB_WHY = """# The same A/B as w3-probe-1, now across two ALGORITHMS instead of two
# addresses, and then the campaign's own serving protocol on the new image so the
# number lands beside justai130's. The census is what decides whether the port
# reached the wire: topkGating's per-call time at the decode grid, in a trace
# taken over the same load and the same flags."""

SESSION = {
    "probe": dict(name="w3-probe-2", payloads=("topk_bench.py",)),
    "ab": dict(
        name="w3-ab-1",
        payloads=("topk_bench.py", "probe.py", "client.py", "census.py", "extract.py"),
    ),
}

EXTRA_ENV = {
    "probe": "",
    # One arm: the shipped default (7). The port is unconditional on this image.
    "ab": 'ARMS = "unset"\nPROF_ARMS = "unset"\nREF_TAG = "cdef"\n',
}


def embed(dest: str, path: Path) -> str:
    blob = base64.b64encode(lzma.compress(path.read_bytes(), preset=9)).decode()
    return (
        f"{XZDECODE} > {dest} <<'B64'\n{blob}\nB64\n"
        f'echo "{hashlib.sha256(path.read_bytes()).hexdigest()}  {dest}" | sha256sum -c -\n'
    )


def render(key: str, image: str) -> Path:
    spec = SESSION[key]
    embeds = "".join(embed(f"/work/{p}", PAYLOAD / p) for p in spec["payloads"])
    if key == "probe":
        text = HEAD_PROBE.replace("@WHAT@", PROBE_WHAT).replace("@WHY@", PROBE_WHY)
    else:
        body = (HERE / "scripts/serve-repair.sh").read_text().replace("@IMAGE@", image)
        text = (
            HEAD_AB.replace("@WHAT@", AB_WHAT).replace("@WHY@", AB_WHY)
            + body.replace("@IMAGE@", image)
            + TAIL.replace("@EXTRA_ENV@", EXTRA_ENV[key])
        )
    text = text.replace("@EMBEDS@", embeds).replace("@IMAGE@", image)
    path = OUT / f"{spec['name']}.toml"
    path.write_text(text)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="TAG@sha256:DIGEST as served")
    ap.add_argument("--only", default="", help="comma-separated subset of session keys")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for key in [k for k in SESSION if not args.only or k in args.only.split(",")]:
        path = render(key, args.image)
        size = len(path.read_text())
        print(f"{path}  {size} bytes{'  (OVER 120 KiB!)' if size > 120_000 else ''}")


if __name__ == "__main__":
    main()
