#!/usr/bin/env python3
# ruff: noqa: E501  (its body is a shell template, not Python prose)
"""Render the QuickReduce probe gpu-test session TOML with the probes inlined.

The session container has no checkout of this repo, so both probes are embedded
verbatim as bash heredocs: what runs is what is committed here, and the session
cannot drift from the files it claims to measure.

Usage: make_session.py > ../sessions/<name>.toml
"""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent

# The wheel that served Qwen4-35B-A3B W4A8 (W4A8-QWEN4-RUN.md). Its
# vllm/distributed/device_communicators/{custom,quick}_all_reduce.py and
# csrc/rocm/quickreduce/ are byte-identical to this branch's HEAD
# (`git diff --stat 05ebd35c43..HEAD -- <those paths>` is empty), so the code
# read on the station is the code measured here.
IMAGE = (
    "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:"
    "v0.31.1rc0-05ebd35c43-justai121@"
    "sha256:649411d4e0de241baa44275be6bcfaa536d1d668ef5a33bb1730839918f9f9bf"
)

HEREDOCS = {
    "qr_probe.py": "QRPROBE",
    "hip_ipc_probe.py": "HIPIPC",
}

TEMPLATE = """\
# QuickReduce vs CUSTOM all-reduce at the Qwen4-35B-A3B W4A8 payload sizes,
# TP=2 on 2x MI210 (gfx90a), on the wheel that served the model.
#
# The question: the engine ships a second ROCm collective (`quick_all_reduce`,
# quantised, two-phase) that is DISABLED by default and absent from the served
# dispatch chain (`Using ['CUSTOM', 'PYNCCL']`). Is enabling it a lever?
#
# What is measured, per arm, on the engine's own classes (CustomAllreduce /
# QuickAllReduce built on a gloo group exactly as CudaCommunicator does):
#   * `should_custom_ar` / `should_quick_allreduce` at 4096 B (c1: 1x2048x2),
#     32768 B (c8: 8x2048x2) and 81920 B (the DeepSeek-V4.1 c8 reference);
#   * per-call cost of each, eager AND inside an 80-call CUDA graph (the
#     regime the server runs), so the numbers include no Python tax;
#   * the numeric distance between the two collectives' outputs.
#
# Arms differ only by environment, and all four run back-to-back in one pod so
# they share clocks and neighbours:
#   A  (unset)                     the engine default = the served path
#   D  INT8                        the flag alone: initialises, stays ineligible
#   B  INT8 + MIN_SIZE_BYTES_MB=0  the flag made reachable
#   C  FP   + MIN_SIZE_BYTES_MB=0  same, lossless codec
#
# `hip_ipc_probe.py` runs first, twice: the image BAKES
# `HSA_ENABLE_IPC_MODE_LEGACY=1` (`docker/Dockerfile.rocm:404`) and on gfx90a
# that breaks `hipIpcGetMemHandle`/`hsa_amd_ipc_memory_create` with
# INVALID_ARGUMENT -- which is exactly how the first run of this session died.
# Production serving pods export `=0`; the two runs below reproduce both sides
# in one pod. Resources match the serving session that hosts this model on the
# same node (22 CPU / 94Gi / 16Gi shm).
owner = "w4a8-quickreduce"
gpus = 2
lock_clocks = false
image = "__IMAGE__"
active_deadline_seconds = 1800
results = true
cpu = "22"
memory = "94Gi"
shm_size = "16Gi"

script = \'\'\'
set -uo pipefail
mkdir -p /work /results
__EMBED__
echo "=== identity ==="
python3 - <<'PYEOF'
import torch
print("device_count", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(i, p.name, getattr(p, "gcnArchName", "?"),
          round(p.total_memory / 2**30, 1), "GiB")
import vllm, torch.version
print("vllm", vllm.__version__, "torch", torch.__version__)
from vllm import _custom_ops as ops
print("qr_max_size_bytes", ops.qr_max_size())
PYEOF
rocm-smi --showclocks --showtemp 2>/dev/null | head -30 || true

echo "=== hip ipc probe: LEGACY=1 (the value the image bakes) ==="
env HSA_ENABLE_IPC_MODE_LEGACY=1 python3 /work/hip_ipc_probe.py 2>&1 | grep -v queue_controller
echo "=== hip ipc probe: LEGACY=0 (what the serving pods export) ==="
env HSA_ENABLE_IPC_MODE_LEGACY=0 python3 /work/hip_ipc_probe.py 2>&1 | grep -v queue_controller
echo "=== hip ipc probe done ==="

# The servicing sessions export this; without it the collectives cannot
# allocate their IPC buffers on gfx90a.
export HSA_ENABLE_IPC_MODE_LEGACY=0

run_arm() {
  local arm="$1"; shift
  echo "=== arm $arm  env: $* ==="
  timeout -k 5 300 env QR_ARM="$arm" VLLM_LOGGING_LEVEL=INFO "$@" python3 /work/qr_probe.py
  echo "=== arm $arm rc=$? ==="
}

run_arm A
run_arm D VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT8
run_arm B VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT8 VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=0
run_arm C VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=FP VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB=0

echo "=== session files ==="
ls -la /results
echo "=== QR PROBE DONE ==="
exit 0
\'\'\'
"""


def embed() -> str:
    out = []
    for name, tag in HEREDOCS.items():
        body = (HERE / name).read_text()
        assert f"\n{tag}\n" not in body, f"{name} contains the heredoc tag {tag}"
        assert "'''" not in body, f"{name} contains a triple quote"
        if not body.endswith("\n"):
            body += "\n"
        out.append(f"cat > /work/{name} <<'{tag}'\n{body}{tag}\n")
    return "\n".join(out)


def main() -> int:
    # A hand-copied digest silently loses a character and the API refuses the
    # pod with InvalidImageName; the length is the whole contract.
    assert IMAGE.count("@sha256:") == 1
    assert len(IMAGE.rsplit("@sha256:", 1)[1]) == 64, "digest is not 64 hex chars"
    out = TEMPLATE.replace("__IMAGE__", IMAGE).replace("__EMBED__", embed())
    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
