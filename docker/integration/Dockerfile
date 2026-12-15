# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# The environment a release candidate is proven in, for
# `scripts/integrate_release.py` (see docs/BRANCHING.md).
#
# It is deliberately the same base image the release itself is built on
# (`docker/Dockerfile.release` in the campaign repo names the same digest), so
# "the candidate compiles here" means "the candidate compiles where the image
# that serves it is built": the same ROCm toolchain, the same torch, the same
# `_rocm_sdk_devel` layout that makes `ROCM_HOME` a python package directory
# rather than `/opt/rocm`.
#
# Three things are removed or added, and nothing else:
#
#   * the base's own `vllm` is uninstalled. The candidate is bind-mounted at
#     `/src` and imported through PYTHONPATH, so what runs is always the
#     candidate commit; an installed copy would shadow it in the paths that
#     read `vllm.__file__` instead of importing it, and the base's `_C` would
#     answer for the candidate's. Its entrypoint goes with it (`ENTRYPOINT []`):
#     the tools run `python <argv>` in this image, never `vllm serve`.
#   * the triton kernels `cmake` fetches are baked in, because the container
#     runs with `--network none` and configure would otherwise fail on the
#     download. The pin is the tree's own
#     (`cmake/external_projects/triton_kernels.cmake`), and
#     `scripts/check_compiles.py` compares it before configuring, so the image
#     cannot silently configure against a different source tree.
#   * the tree's declared runtime requirements (`requirements/common.txt`) are
#     installed, plus `tblib` for the tests' own conftest. The serving image
#     carries what a *server* needs, not what the release declares: `orjson` is
#     missing from it, and `tests/models/test_registry.py` imports
#     `tests/utils.py`, which reaches `vllm.entrypoints.cli.serve`, which needs
#     it -- the selection then errors during collection, which reads as a
#     candidate defect. The list is copied from the tree rather than pinned a
#     second time here, so the image follows the release instead of drifting
#     from it.
#
# Beyond that, the base already has `cmake` (3.31), `ninja`, `hipcc`,
# `clang++`, `python3` (3.14) with `pytest` and `pyyaml`, `git`, and torch
# 2.14.0+rocm10.1.0 -- that is why it is the base.
#
# Build: about 30 GB, of which the base is 29.7 GB. **The context is a vllm
# tree** (any release checkout), not this branch: `requirements/common.txt`
# comes from there, and this branch carries no vllm source.
#   podman build -f <ci-checkout>/docker/integration/Dockerfile \
#                -t vllm-integration:0.35-rocm <a-vllm-tree>
FROM docker.io/vllm/vllm-openai-rocm@sha256:9a3186ce74fc4fa5a71a2921312188826c0f66593c33d289f4c6de79616a3e93

# `cmake/external_projects/triton_kernels.cmake` resolves this directory at
# configure time; the last assertion refuses an image whose pin no longer
# matches the tree it is about to configure.
ARG ROCM_TRITON_KERNELS_COMMIT=3ef5021860f07f76820cce2e4c8e92d5e834bf39
ENV TRITON_KERNELS_SRC_DIR=/opt/rocm-triton-kernels
RUN set -eux; \
    curl -fsSL --retry 3 \
      "https://codeload.github.com/ROCm/triton/tar.gz/${ROCM_TRITON_KERNELS_COMMIT}" \
      -o /tmp/rocm-triton.tar.gz; \
    mkdir -p "${TRITON_KERNELS_SRC_DIR}"; \
    tar -xzf /tmp/rocm-triton.tar.gz -C "${TRITON_KERNELS_SRC_DIR}" --strip-components=4 \
      "triton-${ROCM_TRITON_KERNELS_COMMIT}/python/triton_kernels/triton_kernels"; \
    rm -f /tmp/rocm-triton.tar.gz; \
    test -f "${TRITON_KERNELS_SRC_DIR}/__init__.py"

# The candidate is the only vllm in this image. `pip uninstall` also drops
# `/usr/local/bin/vllm`, which is why the entrypoint below has to be cleared.
#
# `/app/vllm` goes too: upstream's image ships its benchmarks and examples
# there, and with `/app` as the working directory a `python -c` run from it
# resolves them as a `vllm` namespace package. It is not a shadowing risk while
# PYTHONPATH puts `/src` first, but an image that can answer `import vllm`
# without the candidate is exactly what this image must not be.
WORKDIR /tmp
RUN set -eux; \
    python3 -m pip uninstall -y vllm; \
    rm -rf /app/vllm; \
    python3 -c 'import importlib.util; \
      assert importlib.util.find_spec("vllm") is None, "vllm is still installed"; \
      print("no vllm installed")'; \
    test ! -e /usr/local/bin/vllm

# The tools invoke `python`, not `python3`; the base only ships the latter.
RUN ln -sf /usr/bin/python3 /usr/local/bin/python

# `tests/conftest.py` imports tblib at module level (it re-renders a test
# failure from another process, which is what the test harness does), so every
# selection fails to collect without it. The base carries pytest and pyyaml but
# not this one, and not the release's own requirement list either.
COPY requirements/common.txt /tmp/common.txt
RUN python3 -m pip install --no-cache-dir -r /tmp/common.txt tblib==3.1.0 \
    && rm -f /tmp/common.txt \
    && python3 -c 'import tblib, orjson; print("tblib", tblib.__version__)'

# The base's entrypoint is `vllm serve`, which no longer exists and is not how
# this image is used: the tools run `python <argv>` against the mounted tree.
ENTRYPOINT []
CMD []

# `VLLM_TARGET_DEVICE=cpu` is deliberate and is not a contradiction with a ROCm
# image: it says which *platform* the selections run on, and this container has
# no device. `vllm/platforms/rocm.py` reads the device arch at import time and
# raises `RuntimeError: No CUDA GPUs are available` on a machine without one, so
# every selection would error out at collection -- vllm's own CI declares a
# device-less run this way. The *build* target is a separate question and the
# compile check answers it explicitly: `scripts/check_compiles.py` configures
# with `-DVLLM_TARGET_DEVICE=rocm -DPYTORCH_ROCM_ARCH=gfx90a` in its own
# environment, so what it compiles is the ROCm `_C` the release ships.
ENV VLLM_TARGET_DEVICE=cpu \
    PYTORCH_ROCM_ARCH=gfx90a \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Everything the candidate gate needs, checked once at build time rather than
# discovered as a failing selection later.
RUN set -eux; \
    for tool in cmake ninja hipcc clang++ python python3 git; do \
      command -v "$tool" >/dev/null || { echo "missing: $tool"; exit 1; }; \
    done; \
    python3 -c 'import pytest, yaml, torch, orjson, transformers; \
      assert "rocm" in torch.__version__, torch.__version__; \
      print("torch", torch.__version__, "pytest", pytest.__version__, \
            "transformers", transformers.__version__)'; \
    python3 -c 'from torch.utils.cpp_extension import ROCM_HOME; \
      import os; assert ROCM_HOME and os.path.isdir(ROCM_HOME), ROCM_HOME; \
      print("ROCM_HOME", ROCM_HOME)'; \
    cmake --version | head -1

WORKDIR /src
