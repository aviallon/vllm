#!/usr/bin/env python3
"""Render the FUSE-CHAIN gpu-test sessions (two TOMLs, payloads embedded).

  fuse-chain-kernel-1  1 GPU, the kernel gates: rebuild the vendored .hip with
                       the image's own hipcc, the fp64 reference on the fp32 arm,
                       the exact --ab-casts diff on the bf16 arm, per-stage
                       graph timings for the triad and the fused prep.
  fuse-chain-serve-2   2 GPUs, the serving arms + the profiled census.

Payloads travel base64+xz as heredocs (the renderer's argv cap is 128 KiB per
element, so the .hip is xz -9'd and the scripts are trimmed).

Usage: make_sessions.py --image TAG@sha256:DIGEST [--only kernel|serve]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import lzma
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
HIP = WT / "csrc/rocm/moe_w4a8_gfx90a_kernel.hip"
PAYLOAD = HERE / "payload"
OUT = HERE / "specs"

XZDECODE = (
    'python3 -c "import base64,lzma,sys;'
    'sys.stdout.buffer.write(lzma.decompress(base64.b64decode(sys.stdin.read())))"'
)


def embed(dest: str, path: Path) -> str:
    blob = base64.b64encode(lzma.compress(path.read_bytes(), preset=9)).decode()
    return (f'{XZDECODE} > {dest} <<\'B64\'\n{blob}\nB64\n'
            f'echo "{hashlib.sha256(path.read_bytes()).hexdigest()}  {dest}" '
            f'| sha256sum -c -\n')


KERNEL_HEAD = """# FUSE-CHAIN session 1 — the kernel gates for W1 (casts) + W2 (fused prep).
#
# One GPU, no serving: this session answers whether the two fused kernels are
# arithmetically the SAME as the ones they replace, in the only two places that
# matter — x_q / x_scale must be bit-identical (bf16 widening is exact) and the
# bf16 output must sit within one bf16 ulp of bf16(fp32 arm), whose residual
# difference is the atomic accumulation ORDER and nothing else.
#
# The fp32 arm runs the campaign's own external fp64 reference first: if the
# wave broke the shipped path, nothing below it means anything.
owner = "aviallon"
gpus = 1
lock_clocks = true
image = "@IMAGE@"
active_deadline_seconds = 7200
results = true
cpu = "8"
memory = "32Gi"
ttl_seconds_after_finished = 86400

# The kernel source is too big to embed (see the header of the session body):
# it is staged on the node and mounted read-only. sha256 is checked in-pod
# against the digest printed in this spec.
host_mounts = [
  { path = "/srv/gpu-test-sessions/fuse-chain-payload", mount_path = "/payload", read_only = true },
]

script = '''
"""

SERVE_HEAD = """# FUSE-CHAIN session 2 — the serving arms at c=1, one env setting per serve.
#
# Same image, same day, same clocks, same client; the arms differ by
# VLLM_W4A8_FUSE_CHAIN only:
#   0        the pre-wave path (both torch casts, triad schedule)
#   1        W1: the kernels read bf16 and write bf16
#   3        W1+W2: one prep launch instead of six
#   unset    the shipped DEFAULT, which must reproduce arm 3
# Then a profiled serve per side, for the census: the new kernel names and their
# call counts on the wire, and the old paths gone.
owner = "aviallon"
gpus = 2
lock_clocks = true
image = "@IMAGE@"
active_deadline_seconds = 10800
results = true
cpu = "30"
memory = "120Gi"
shm_size = "16Gi"
ttl_seconds_after_finished = 86400

host_mounts = [
  { path = "/srv/models", mount_path = "/srv/models", read_only = true },
]

script = '''
"""

SERVE_TAIL = """'''

# LAST in the file on purpose: in TOML every key after a table header belongs to
# that table (a `script` written below [env] becomes env.script).
[env]
HSA_ENABLE_IPC_MODE_LEGACY = "0"
VLLM_WORKER_MULTIPROC_METHOD = "spawn"
PYTHONDONTWRITEBYTECODE = "1"
VLLM_ROCM_DENSE_GEMM_PATH_N = "1"
VLLM_ROCM_UNIT_OUTPUT_GEMM_REDUCTION = "1"
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="TAG@sha256:digest")
    ap.add_argument("--only", choices=("kernel", "serve"), default=None)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    if a.only in (None, "kernel"):
        script = (KERNEL_HEAD
                  + embed("verify_numeric_bf16.py",
                          PAYLOAD / "verify_numeric_bf16.py")
                  + "\n"
                  + (HERE / "scripts/kernel-gate.sh").read_text()
                  .replace("@HIP_SHA@", hashlib.sha256(HIP.read_bytes()).hexdigest())
                  + "'''\n")
        (OUT / "fuse-chain-kernel-1.toml").write_text(
            script.replace("@IMAGE@", a.image))
        print("wrote specs/fuse-chain-kernel-1.toml")

    if a.only in (None, "serve"):
        script = (SERVE_HEAD
                  + embed("client.py", PAYLOAD / "client.py")
                  + embed("census.py", PAYLOAD / "census.py")
                  + embed("extract.py", PAYLOAD / "extract.py")
                  + "\n"
                  + (HERE / "scripts/serve-arms.sh").read_text()
                  .replace("@IMAGE@", a.image)
                  + SERVE_TAIL)
        (OUT / "fuse-chain-serve-2.toml").write_text(
            script.replace("@IMAGE@", a.image))
        print("wrote specs/fuse-chain-serve-2.toml")

    for f in sorted(OUT.glob("fuse-chain-*.toml")):
        n = len(f.read_text())
        print(f"  {f.name}: {n} bytes"
              f"{'  (OVER 120 KiB!)' if n > 120_000 else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
