#!/usr/bin/env python3
"""Render the W3 (router/top-k) sessions.

  w3-probe-1   1 GPU, the SHIPPED image: decompose the cost of the generic
               selection before writing anything. k=1 vs k=8 isolates the
               per-k-round butterfly, zeros-bias vs no-bias swaps the algorithm
               inside one binary, so both the arithmetic and the price of the
               two selections are measured on the image that is deployed.

Usage: make_sessions_w3.py --image TAG@sha256:DIGEST [--only probe]
"""

from __future__ import annotations

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAYLOAD = HERE / "payload"
OUT = HERE / "specs"

HEAD = """# W3 router/top-k session — @WHAT@
#
# @WHY@
owner = "aviallon"
gpus = @GPUS@
lock_clocks = true
image = "@IMAGE@"
active_deadline_seconds = @DEADLINE@
results = true
cpu = "@CPU@"
memory = "@MEMORY@"
ttl_seconds_after_finished = 86400

script = \'\'\'
set -uo pipefail
mkdir -p /work /results
export HSA_ENABLE_IPC_MODE_LEGACY=0

echo "=== identity ==="
date -u +%FT%TZ
python3 -c 'import torch;print("device_count",torch.cuda.device_count());
[print(i,torch.cuda.get_device_properties(i).name,getattr(torch.cuda.get_device_properties(i),"gcnArchName","?")) for i in range(torch.cuda.device_count())]'
python3 -c 'import vllm;print("vllm",vllm.__version__)'
rocm-smi --showclocks 2>&1 | grep -E "sclk|mclk" | head -4

cat > /work/topk_bench.py <<'PYEOF'
@PAYLOAD@
PYEOF
sha256sum /work/topk_bench.py | tee /results/topk-bench-sha.txt
echo "EXPECTED_SHA=@PAYLOAD_SHA@"

echo "=== the router: numerics + timing decomposition ==="
timeout -k 10 1200 python3 /work/topk_bench.py --out /results/topk-bench.json
echo "TOPK_BENCH_RC=$?"

rocm-smi --showclocks 2>&1 | grep -E "sclk|mclk" | head -4
'''

# LAST in the file on purpose: a key after a table header belongs to that table.
[env]
HSA_ENABLE_IPC_MODE_LEGACY = "0"
PYTHONDONTWRITEBYTECODE = "1"
"""

PROBE_WHAT = "the shipped image (justai130), 1 GPU"
PROBE_WHY = """# W3 replaces the generic k-round butterfly in `topkGating` with the CUDA
# path's one-row-per-warp selection. Before writing it, measure what the shipped
# kernel actually spends: the census gives 16.6 us per decode call (512 rows)
# against a ~2.6 us launch floor, and nothing attributes that gap. Same binary,
# `bias=zeros` forces the generic loop and `bias=None` the fast path, so the
# timing and the bitwise comparison of the two selections come out of one build.
"""

SESSION = {
    "probe": dict(
        name="w3-probe-1",
        gpus=1,
        deadline=3600,
        cpu="4",
        memory="16Gi",
        what=PROBE_WHAT,
        why=PROBE_WHY,
    ),
}


def render(key: str, image: str) -> Path:
    spec = SESSION[key]
    payload = (PAYLOAD / "topk_bench.py").read_text()
    if "'''" in payload:
        raise SystemExit("payload contains the session's own quote delimiter")
    import hashlib

    text = HEAD
    for token, value in {
        "@WHAT@": spec["what"],
        "@WHY@": spec["why"],
        "@GPUS@": str(spec["gpus"]),
        "@DEADLINE@": str(spec["deadline"]),
        "@CPU@": spec["cpu"],
        "@MEMORY@": spec["memory"],
        "@IMAGE@": image,
        "@PAYLOAD_SHA@": hashlib.sha256(payload.encode()).hexdigest(),
        "@PAYLOAD@": payload.rstrip("\n"),
    }.items():
        text = text.replace(token, value)
    path = OUT / f"{spec['name']}.toml"
    path.write_text(text)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="TAG@sha256:DIGEST as served")
    ap.add_argument("--only", default="", help="comma-separated subset of session keys")
    args = ap.parse_args()
    keys = [k for k in SESSION if not args.only or k in args.only.split(",")]
    for key in keys:
        print(render(key, args.image))


if __name__ == "__main__":
    main()
