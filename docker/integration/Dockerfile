# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# The interpreter a release candidate is proven in, for
# `scripts/integrate_release.py` (see docs/BRANCHING.md).
#
# It carries vllm's *declared* Python dependencies and torch (CPU wheel), and
# nothing of vllm itself: the candidate is bind-mounted at /src and imported
# through PYTHONPATH, so the code under test is always the candidate commit and
# never a stale install. The compiled extensions (`vllm._C`) are absent on
# purpose -- importing vllm tolerates their absence, and a selection that needs
# them declares `needs_gpu` and is skipped here.
#
# Build:
#   podman build -f docker/integration/Dockerfile -t vllm-integration .
#
# vllm's requirements are copied from the build context rather than pinned again
# here, so the image follows `requirements/common.txt` instead of drifting from it.
FROM docker.io/library/python:3.12-slim@sha256:4a68d3169325c47e1bafbb86425220f03fbdff6f079a419e8d39407183288217

# torch and numpy need libgomp; OpenCV (a common.txt dependency) needs libglib.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements/common.txt /tmp/common.txt

# torch and torchvision are pinned to the pair `requirements/cpu.txt` names,
# from the CPU index: the same wheels on every architecture, no CUDA/ROCm
# payload. torchvision is not optional -- transformers' Qwen2-VL image
# processor imports it at module level, and a model registry that reaches one
# through `vllm.model_executor.models` fails without it.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        "torch==2.14.0+cpu" "torchvision==0.29.0+cpu" \
    && pip install --no-cache-dir -r /tmp/common.txt \
    && pip install --no-cache-dir pytest tblib==3.1.0 \
    && rm /tmp/common.txt

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# This image has no accelerator, and says so. Without it vllm resolves
# `UnspecifiedPlatform` -- there is no installed vllm whose version could be
# inspected -- and its test cleanup then calls `torch.accelerator.empty_cache()`
# on a device that does not exist, turning every selection into an error at
# teardown. `VLLM_TARGET_DEVICE=cpu` is how vllm's own CI declares a CPU run.
ENV VLLM_TARGET_DEVICE=cpu

WORKDIR /src
