# syntax=docker/dockerfile:1
#
# The `justai` release image: the release tree's vLLM, compiled, on the ROCm
# nightly it pins, plus the two runtime pieces the cluster needs -- the `nixl`
# stub module and the ROCr runtime patched for the named-socket IPC fix.
#
# ONE command builds it from a checkout of a release commit and nothing else:
# `docker/justai/build.sh`. That script assembles this context (the tree's
# `git archive` under `vllm/`, this file, the gates, the pinned patch, the stub
# module), and the four stages below are the whole recipe:
#
#   rocrbuilder   ROCr 1.21.0 from the commit the image's own runtime names,
#                 with `patches/rocr-named-socket-1.21.0.patch` applied. Gated
#                 on the sha256 of the produced `.so`, so the library shipped is
#                 byte-identical to the one production has proven -- not merely
#                 "built from the same commit".
#   mooncakebuilder
#                 the Mooncake HIP transport wheel, from upstream `v0.3.14` plus
#                 the two patches in `patches/mooncake-*.patch`. Gated on the
#                 sha256 of the produced `engine.so`, by the same reasoning as
#                 ROCr. `MOONCAKE-PIN` carries that source pin.
#   rustbuilder   `vllm-rs` against the runtime image's glibc (2.35): the
#                 nightly carries no cargo, and the base's glibc is newer.
#   builder       only the vLLM wheel (`setup.py bdist_wheel`), gated on the
#                 tree's own content and on the six checks in between.
#   final         the nightly with `dist-packages/vllm` replaced by our wheel,
#                 the rebuilt `vllm-rs`, the `nixl` stub, the patched ROCr `.so`
#                 in both `_rocm_sdk_*` copies and our Mooncake wheel in place of
#                 the PyPI one.
#
# Every stage fails the BUILD, not the pod, when its piece is not the one
# intended: `verify_image.py` runs in here on the INSTALLED package (identity,
# stub, runtime), and `build.sh` runs the same file *from the checkout* against
# the finished image, so the gate that passes is not the image's own copy.
#
# WHY EACH PIECE EXISTS, in one line each:
#
#   * `nixl` stub -- the ROCm wheels install NIXL as `nixl_rocm`, and KServe's
#     P/D templates inject `--kv-transfer-config` only when `import nixl`
#     succeeds; without it a pair boots, answers 200, and transfers nothing.
#   * named-socket ROCr -- HSA IPC publishes on an ABSTRACT unix socket, which
#     lives in the network namespace two pods do not share, so cross-pod dmabuf
#     import cannot work and KV transfer falls back to host staging
#     (0.8 GB/s measured vs 14.3 GB/s with the fix). `docker/justai/ROCR-PIN`
#     carries the source pin and why a tag does not work.
#   * patched Mooncake HIP transport -- stock `v0.3.14` transfers a KV block to
#     the wrong GPU address while returning success (the HIP IPC handle covers
#     the whole allocation, not the sub-buffer registerLocalMemory was handed),
#     and refuses a peer in another pod of the same machine that shares
#     /dev/shm. Both matter for a P/D pair in two pods; `MOONCAKE-PIN` carries
#     the measurements. The wheel is built in the image upstream's ROCm release
#     workflow builds it in, because a binary no run has proven is worth less
#     than the byte-equality gate that pin buys.
#
# ARGs are the whole pin set: a different base, commit or library is a build-arg
# change, not an edit.

ARG NIGHTLY=docker.io/vllm/vllm-openai-rocm@sha256:9a3186ce74fc4fa5a71a2921312188826c0f66593c33d289f4c6de79616a3e93
ARG RUST_BASE=docker.io/library/ubuntu:22.04
# The image upstream `.github/workflows/release-rocm.yaml` builds the official
# ROCm wheel in, i.e. the one the measured wheel came from. It is NOT the
# runtime image (ROCm 7.2.3 here, 10.1 there); `MOONCAKE-PIN` says why that is a
# deliberate choice and what it costs.
ARG MOONCAKE_BASE=docker.io/rocm/dev-ubuntu-22.04:7.2.3-complete@sha256:b64aecbed6cc2d8227407899831d5c53fa8450d4db08f6a2400c29587ce15be9

# ---------------------------------------------------------------------------
# rocrbuilder -- the named-socket ROCr runtime, from the pinned commit.
# ---------------------------------------------------------------------------
FROM ${NIGHTLY} AS rocrbuilder

ARG ROCR_REPO=https://github.com/ROCm/rocm-systems.git
ARG ROCR_COMMIT=4baa0670543683461635633d59c1f665c82a9fd8
ARG ROCR_PATCH=patches/rocr-named-socket-1.21.0.patch
ARG ROCR_PATCH_SHA256=0e3621a73cfa8940737e120e62d0159c10eb82c04d096c4fe325c18b4cf4f1a3

# NOT a tag, and the reason is a hard one: `therock-10.1` and `therock-10.2`
# both call `get_version("1.21.0")` but predate `hsa_amd_signal_create_v2`, which
# `libamdhip64.so.7` requires -- an image built from either dies on
# `import torch` with `undefined symbol: hsa_amd_signal_create_v2, version
# ROCR_1`. The commit below is the one the base image's own runtime was built
# from; its embedded build id says so (`1.21.0-local-build-4baa067`).
COPY ${ROCR_PATCH} /src/patch/

# sparse + blobless: `rocm-systems` is a monorepo and only one project is built,
# so the clone carries that project's tree and the one commit asked for.
RUN set -eux; \
    apt-get update -qq; \
    apt-get install -y --no-install-recommends \
      libelf-dev libnuma-dev libdrm-dev pkg-config; \
    rm -rf /var/lib/apt/lists/*; \
    git clone --filter=blob:none --no-checkout --sparse "${ROCR_REPO}" /src/rocm-systems; \
    cd /src/rocm-systems; \
    git sparse-checkout set projects/rocr-runtime; \
    git fetch --depth 1 origin "${ROCR_COMMIT}"; \
    git checkout -q FETCH_HEAD; \
    test "$(git rev-parse HEAD)" = "${ROCR_COMMIT}"

# Gate A -- the source is the version the image's runtime reports, and it is
# new enough to carry the symbol the HIP runtime needs. A tree missing either is
# the wrong commit, and the failure it would produce lands at `import torch` in
# a pod instead of here.
RUN set -eux; \
    SRC=/src/rocm-systems/projects/rocr-runtime; \
    grep -q 'get_version("1.21.0")' "$SRC/CMakeLists.txt"; \
    grep -q 'hsa_amd_signal_create_v2' "$SRC/runtime/hsa-runtime/inc/hsa_ext_amd.h"; \
    echo "rocr source OK: 1.21.0, hsa_amd_signal_create_v2 present"

# Gate B -- the patch is the pinned one and it applies to THIS source. It is
# not tolerated when it does not apply: a patch that silently does nothing
# ships an image that behaves exactly like the unpatched one.
RUN set -eux; \
    echo "${ROCR_PATCH_SHA256}  /src/patch/rocr-named-socket-1.21.0.patch" | sha256sum -c -; \
    cd /src/rocm-systems; \
    git apply --check /src/patch/rocr-named-socket-1.21.0.patch; \
    git apply /src/patch/rocr-named-socket-1.21.0.patch; \
    grep -q '/dev/shm/xhsa%i' \
      projects/rocr-runtime/runtime/hsa-runtime/core/runtime/runtime.cpp; \
    ! grep -q 'sun_path\[0\] = 0' \
      projects/rocr-runtime/runtime/hsa-runtime/core/util/lnx/os_linux.cpp; \
    echo "named-socket patch OK: filesystem socket, abstract-namespace writes gone"

# `-ffile-prefix-map` because this runtime EMBEDS its source paths: `.rodata`
# carries a `__FILE__` string per translation unit (64 bytes of them here), so
# the binary's bytes depend on where the tree was checked out. Mapping the clone
# root to `/src` normalises that -- the recipe no longer depends on where the
# context lives, and the sha256 gate below can be byte equality instead of a
# symbol-list approximation. It is the standard reproducibility flag, not a
# workaround: without it two checkouts of the same commit are two binaries.
RUN set -eux; \
    cd /src/rocm-systems/projects/rocr-runtime; \
    PREFIX_MAP="-ffile-prefix-map=/src/rocm-systems=/src"; \
    cmake -S . -B /src/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_FLAGS="${PREFIX_MAP}" -DCMAKE_CXX_FLAGS="${PREFIX_MAP}"; \
    cmake --build /src/build --target hsa-runtime64 -j 8; \
    mkdir -p /out; \
    cp "$(find /src/build -name libhsa-runtime64.so.1.21.0 | head -1)" /out/libhsa-runtime64.so.1.21.0

# Gate C -- the produced library is the one production proved. The sha256 is
# byte equality with the shipped `.so`, not "built from the same commit": the
# build is reproducible (verified 2026-12-16 by rebuilding this recipe in a
# different build directory and getting the same 32 bytes), so this is a real
# gate and a moved source, a lost patch or a changed flag fails it.
ARG ROCR_SO_SHA256=78f24f5c97b9cd0e025ab98b040e076feef995bf5c2948b647218bfa047e9f9b
RUN set -eux; \
    SO=/out/libhsa-runtime64.so.1.21.0; \
    strings "$SO" | grep -qx '/dev/shm/xhsa%i'; \
    strings "$SO" | grep -q 'ROCR BUILD ID: "1.21.0-local-build-4baa067054-dirty"'; \
    nm -D --defined-only "$SO" | grep -q 'hsa_amd_signal_create_v2@@ROCR_1'; \
    test "$(nm -D --defined-only "$SO" | wc -l)" = 283; \
    echo "${ROCR_SO_SHA256}  $SO" | sha256sum -c -; \
    echo "rocr runtime OK: named socket, build id, symbol, 283 exported symbols, sha256 pinned"

# ---------------------------------------------------------------------------
# mooncakebuilder -- the Mooncake HIP transport wheel, from the pinned tag.
# ---------------------------------------------------------------------------
FROM ${MOONCAKE_BASE} AS mooncakebuilder

ARG MOONCAKE_REPO=https://github.com/kvcache-ai/Mooncake.git
# `v0.3.14`, the tag the two patches are cut against. The fixes were developed
# on a local branch that has never been pushed (`fix/hip-ipc-across-pods-
# shared-shm`), so the build takes the tag and the two commits as patch files:
# a reader of this directory rebuilds the wheel from what they can fetch.
ARG MOONCAKE_COMMIT=e1ea5d31bb5e46ff2df9f90e7c2fbaf52fcdee8c
ARG MOONCAKE_PATCH_1=patches/mooncake-0001-hip-ipc-relocate-from-allocation-base.patch
ARG MOONCAKE_PATCH_1_SHA256=11eef4d392dc3c3841f0f518e8ab6f7d5589506ca6a0c500bd275ab5eee63da4
ARG MOONCAKE_PATCH_2=patches/mooncake-0002-hip-ipc-across-pods-shared-shm.patch
ARG MOONCAKE_PATCH_2_SHA256=69374efbd56bcb8f1988b9eef20ed6f6ab6e3cc4dfe444a9ece5cf824faab40a
# The interpreter is pinned as an IMMUTABLE TARBALL at the exact path the proven
# `engine.so` embeds, and both halves of that matter:
#
#   * `engine.so` embeds the PYTHON INCLUDE PATH of every pybind11 header it
#     included (`/…/include/python3.14/cpython/listobject.h` and friends), so its
#     bytes are a function of WHERE the interpreter lives, not only of its
#     version. Built against `/opt/python3.14`, the same tree produces
#     `9df3410f…`; at the path below it produces the proven `e521deac…`.
#   * `uv python install 3.14` is the wrong mechanism for a gate: it resolves the
#     newest release its index offers, and that index MOVED during this work —
#     3.14.11 an hour before the first build, 3.14.8 after — so the same
#     Dockerfile stopped reproducing its own pin without a word. A pinned
#     tarball cannot do that.
ARG PYTHON_URL=https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.14.11%2B20261215-x86_64-unknown-linux-gnu-install_only.tar.gz
ARG PYTHON_SHA256=a4077fcbc4043af06bde0e6739bacc660dcbacb52d39d0f69287031f6113d018
ARG PYTHON_VERSION=3.14.11
ARG PYTHON_DIR=/root/.local/share/uv/python/cpython-3.14.11-linux-x86_64-gnu
ARG MAX_JOBS=8

COPY ${MOONCAKE_PATCH_1} ${MOONCAKE_PATCH_2} /patch/

# The dev image ships no git, and `dependencies.sh` (below) needs it before
# anything else. `/opt/rocm/llvm/bin` goes on PATH for the wheel stage: the
# interpreter's `sysconfig` names `clang` as the C compiler for its own
# `_fast_copy` extension, and the dev image keeps clang there rather than on
# PATH (a wheel built without it dies on `No such file or directory: 'clang'`).
ENV PATH=/opt/rocm/llvm/bin:/opt/rocm/bin:/usr/local/bin:${PATH}
RUN set -eux; \
    apt-get update -qq; \
    apt-get install -y --no-install-recommends \
      git curl ca-certificates build-essential sudo pkg-config ninja-build; \
    rm -rf /var/lib/apt/lists/*; \
    git --version

# The source is at `/src`, the path the measured wheel was built at: the
# compiler embeds `__FILE__` per translation unit, so a different clone path is
# a different binary and the byte-equality gate below could not be a gate.
RUN set -eux; \
    git clone --filter=blob:none "${MOONCAKE_REPO}" /src; \
    cd /src; \
    git fetch --depth 1 origin "${MOONCAKE_COMMIT}"; \
    git checkout -q FETCH_HEAD; \
    test "$(git rev-parse HEAD)" = "${MOONCAKE_COMMIT}"

# Gate A -- `extern/pybind11` is how this tree gets `pybind11_add_module`
# outside a PEP-517 build (`CMakeLists.txt` includes it unconditionally in that
# branch). A clone without submodules configures 40 lines further on with
# "Unknown CMake command pybind11_add_module", which names neither the module
# nor the cause.
RUN set -eux; \
    cd /src; \
    git submodule update --init --recursive --depth 1; \
    test -f extern/pybind11/include/pybind11/pybind11.h; \
    echo "mooncake source OK: $(git rev-parse HEAD), pybind11 submodule present"

# Gate B -- both patches are the pinned ones and they apply to THIS tree. Not
# tolerated when they do not: a patch that silently does nothing ships an image
# that behaves exactly like the unpatched one, which here means a KV transfer
# into the wrong GPU address that reports success.
RUN set -eux; \
    cd /src; \
    echo "${MOONCAKE_PATCH_1_SHA256}  /patch/$(basename ${MOONCAKE_PATCH_1})" | sha256sum -c -; \
    echo "${MOONCAKE_PATCH_2_SHA256}  /patch/$(basename ${MOONCAKE_PATCH_2})" | sha256sum -c -; \
    git apply --check -v /patch/$(basename ${MOONCAKE_PATCH_1}); \
    git apply --check -v /patch/$(basename ${MOONCAKE_PATCH_2}); \
    git apply /patch/$(basename ${MOONCAKE_PATCH_1}); \
    git apply /patch/$(basename ${MOONCAKE_PATCH_2}); \
    grep -q 'MC_HIP_SHARED_SHM_IPC' \
      mooncake-transfer-engine/include/multi_transport_locality.h; \
    grep -q 'hipMemGetAddressRange' \
      mooncake-transfer-engine/src/transport/hip_transport/hip_transport.cpp; \
    grep -q 'refusing to register non-device' \
      mooncake-transfer-engine/src/transport/hip_transport/hip_transport.cpp; \
    echo "hip-transport patches OK: allocation base, shared-/dev/shm opt-in"

# CPython 3.14.11 from the pinned tarball, extracted at ${PYTHON_DIR}. The
# version is asserted after the extraction rather than requested from a
# resolver, and the directory is the one the provenance section of MOONCAKE-PIN
# names.
RUN set -eux; \
    curl -fsSL --retry 3 "${PYTHON_URL}" -o /tmp/python.tar.gz; \
    echo "${PYTHON_SHA256}  /tmp/python.tar.gz" | sha256sum -c -; \
    mkdir -p "${PYTHON_DIR}"; \
    tar -xzf /tmp/python.tar.gz -C "${PYTHON_DIR}" --strip-components=1; \
    rm -f /tmp/python.tar.gz; \
    ln -sf "${PYTHON_DIR}/bin/python3.14" /usr/local/bin/python3.14; \
    python3.14 --version; \
    test "$(python3.14 --version)" = "Python ${PYTHON_VERSION}" \
      || { echo "FATAL: the pinned tarball is $(python3.14 --version), this recipe was measured with ${PYTHON_VERSION}"; exit 1; }; \
    python3.14 -m pip --version; \
    command -v clang

# `dependencies.sh` is the script upstream CI runs (apt packages, the Go 1.26
# the etcd wrapper is built with, the pybind11 submodule). Re-implementing its
# package list here would drift from the tree it belongs to.
RUN set -eux; \
    cd /src; \
    bash -x dependencies.sh -y > /tmp/dependencies.log 2>&1 || { tail -50 /tmp/dependencies.log; exit 1; }; \
    PATH=/usr/local/go/bin:$PATH go version

# The ROCm release recipe of `.github/workflows/release-rocm.yaml`, plus the two
# things that workflow gets from elsewhere: `-DCMAKE_HIP_ARCHITECTURES=gfx90a`
# (the CI matrix does not set one) and the interpreter.
RUN set -eux; \
    cd /src; \
    mkdir -p build; \
    cd build; \
    PATH=/opt/rocm/bin:$PATH cmake -G Ninja .. \
      -DUSE_HIP=ON -DUSE_CUDA=OFF -DWITH_EP=OFF \
      -DENABLE_MULTI_PROTOCOL=ON \
      -DUSE_HTTP=ON -DUSE_ETCD=ON -DSTORE_USE_ETCD=ON \
      -DBUILD_UNIT_TESTS=OFF -DENABLE_DEBUG_SYMBOLS=OFF \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_HIP_ARCHITECTURES=gfx90a \
      -DPython3_EXECUTABLE=/usr/local/bin/python3.14 > /tmp/cmake.log 2>&1 \
      || { tail -60 /tmp/cmake.log; exit 1; }; \
    PATH=/opt/rocm/bin:$PATH:/usr/local/go/bin cmake --build . -j "${MAX_JOBS}" > /tmp/build.log 2>&1 \
      || { tail -80 /tmp/build.log; exit 1; }; \
    cmake --install . > /tmp/install.log 2>&1; \
    echo "mooncake built (HIP transport, gfx90a only)"

# The wheel, by the tree's own builder -- it renames the package to
# `mooncake-transfer-engine-rocm` under `HIP_BUILD=1` and runs `auditwheel
# repair`, which is what makes the tag `manylinux_2_35`.
RUN set -eux; \
    cd /src; \
    PATH="${PYTHON_DIR}/bin:$PATH" \
    HIP_BUILD=1 PYTHON_VERSION=3.14 OUTPUT_DIR=dist-rocm-py314 \
      ./scripts/build_wheel.sh > /tmp/wheel.log 2>&1 \
      || { tail -60 /tmp/wheel.log; exit 1; }; \
    ls -la mooncake-wheel/dist-rocm-py314/; \
    mkdir -p /out; \
    cp mooncake-wheel/dist-rocm-py314/*.whl /out/

# Gate C -- the produced `engine.so` is the one the two-pod run proved: the
# sha256 is byte equality with the shipped library, not "built from the same
# commit". The build is reproducible (rebuilt 2026-12-21 in a different build
# directory, same bytes), so a moved tag, a lost patch or a changed flag fails
# it. The other wheel members are deliberately not gated: the Go-built ones
# (`_store`, `mooncake_client`, `mooncake_master`) and `_fast_copy` differ
# between two builds by build ids, and none of them is this transport.
ARG MOONCAKE_ENGINE_SO_SHA256=e521deac6db41ae530a3be980d0d0daeee8a02d47c5bd1b050c1e2a7b04a286e
RUN set -eux; \
    cd /tmp; \
    rm -rf unz && mkdir unz && cd unz; \
    unzip -q /out/*.whl mooncake/engine.so; \
    test "$(stat -c %s mooncake/engine.so)" = 6102649; \
    strings mooncake/engine.so | grep -qx 'MC_HIP_SHARED_SHM_IPC'; \
    strings mooncake/engine.so | grep -q 'refusing to register non-device memory'; \
    echo "${MOONCAKE_ENGINE_SO_SHA256}  mooncake/engine.so" | sha256sum -c -; \
    echo "mooncake engine.so OK: HIP transport, shared-/dev/shm opt-in, sha256 pinned"

# ---------------------------------------------------------------------------
# rustbuilder -- `vllm-rs` against the RUNTIME image's glibc.
# ---------------------------------------------------------------------------
FROM ${RUST_BASE} AS rustbuilder

ENV DEBIAN_FRONTEND=noninteractive \
    CARGO_HOME=/cargo \
    RUSTUP_HOME=/rustup \
    PATH=/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

# `rust-toolchain.toml` at the tree's root names channel 1.95 and lives outside
# the `rust/` directory that gets copied, so the toolchain is named here.
ARG RUST_TOOLCHAIN=1.95
RUN apt-get update -qq \
 && apt-get install -y -qq --no-install-recommends \
      curl ca-certificates gcc g++ libc6-dev make perl pkg-config binutils \
 && rm -rf /var/lib/apt/lists/* \
 && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --default-toolchain "${RUST_TOOLCHAIN}" --profile minimal \
 && rustc --version && cargo --version

# The context is the tree archived under `vllm/`, so the workspace arrives at
# `vllm/rust/`.
COPY vllm/rust/ /src/rust/
ARG VLLM_RS_BUILD_VERSION=0.0.0+unknown
ENV VLLM_RS_BUILD_VERSION=${VLLM_RS_BUILD_VERSION}

# `protox` compiles the .proto files in pure Rust, so no protoc binary is needed.
RUN cd /src/rust \
 && cargo build --release --bin vllm-rs --features native-tls-vendored \
 && install -m 0755 /src/rust/target/release/vllm-rs /opt/vllm-rs \
 && /opt/vllm-rs --version

# Gate -- the binary must not need a newer glibc than the runtime image's 2.35.
RUN set -eux; \
    NEEDED=$(readelf --dyn-syms --wide /opt/vllm-rs \
               | grep -o 'GLIBC_[0-9.]*' | sort -Vu | tail -1 | sed 's/GLIBC_//'); \
    echo "highest glibc symbol required: ${NEEDED}"; \
    printf '%s\n2.35\n' "${NEEDED}" | sort -V | tail -1 | grep -qx 2.35 \
      || { echo "FATAL: vllm-rs needs glibc ${NEEDED} > 2.35, it will not start in the runtime image"; exit 1; }

# ---------------------------------------------------------------------------
# builder -- compile ONLY the vLLM wheel (setup.py bdist_wheel).
# ---------------------------------------------------------------------------
FROM ${NIGHTLY} AS builder

ARG VLLM_VERSION=0.35.0+SHA10PLACEHOLDER
ENV VLLM_VERSION_OVERRIDE=${VLLM_VERSION}
ENV PYTORCH_ROCM_ARCH=gfx90a
# Rust frontend NOT built here: no cargo in the nightly, and setuptools-rust is
# optional while VLLM_REQUIRE_RUST_FRONTEND is unset. The binary comes from the
# rustbuilder stage and is installed into the package by the final stage.
ARG MAX_JOBS=8
ENV MAX_JOBS=${MAX_JOBS}

# triton_kernels: pinned to the tree's own cmake pin, fetched at build time from
# codeload (the one network dependency of the wheel stage), and asserted to have
# landed before anything is compiled against it.
ARG ROCM_TRITON_KERNELS_COMMIT=3ef5021860f07f76820cce2e4c8e92d5e834bf39
ENV TRITON_KERNELS_SRC_DIR=/opt/rocm-triton-kernels
RUN curl -fsSL --retry 3 \
      "https://codeload.github.com/ROCm/triton/tar.gz/${ROCM_TRITON_KERNELS_COMMIT}" \
      -o /tmp/rocm-triton.tar.gz \
 && mkdir -p "${TRITON_KERNELS_SRC_DIR}" \
 && tar -xzf /tmp/rocm-triton.tar.gz -C "${TRITON_KERNELS_SRC_DIR}" --strip-components=4 \
      "triton-${ROCM_TRITON_KERNELS_COMMIT}/python/triton_kernels/triton_kernels" \
 && test -f "${TRITON_KERNELS_SRC_DIR}/__init__.py" \
 && rm -f /tmp/rocm-triton.tar.gz

COPY vllm/ /src/vllm/

# Gate 1 -- the two gfx90a artifacts, byte for byte as this tree has them.
# The MoE pin moved when the fused act rotation landed in moe_quant_row
# (release/v0.35.0+justai1.6): the file is still the vendored campaign kernel
# plus that one in-register block, and the pin is what makes any further edit
# to it deliberate rather than accidental. It moved again for the 128-row
# prefill tile (BLOCK_M 128, prefill only): the campaign kernel's own
# pick_block_m gained the tier, so the vendored copy carries it verbatim.
# It moved once more for the prefill A-reuse grid (the N tile on blockIdx.x in
# the separate large-M band, RAPPORT-MOE-TILE.md): one runtime kernel argument
# and the launch geometry, no arithmetic.
RUN set -eux; \
    cd /src/vllm; \
    echo "dbd4ddef170164934f3620383ad1e8e34a90d6b1a3c86d5278b5c9c914dcf6aa  csrc/rocm/moe_w4a8_gfx90a_kernel.hip" | sha256sum -c -; \
    echo "07050040918a5d6416dc3cbe87dcbd6d70771aa7915d7cc81f1ce10d47539c89  csrc/rocm/dense_gemm_bf16_gfx90a_kernel.hip" | sha256sum -c -; \
    grep -q 'moe_gemm_w4a8_kernel' csrc/rocm/moe_w4a8_gfx90a_kernel.hip; \
    grep -q 'dense_gemm_n_kernel' csrc/rocm/dense_gemm_bf16_gfx90a_kernel.hip; \
    grep -q 'static const NPlanRow kPlanN\[\]' csrc/rocm/dense_gemm_bf16_gfx90a_kernel.hip; \
    echo "kernel artifacts OK (MoE + dense-path-N sha256, symbols, plan table)"

# Gate 2 -- the release is the tree the features live in. Every file below is
# the one python surface of an integrated feature; a candidate missing one of
# them is not this release, and it is cheaper to learn that here than after the
# compile.
#
# `vllm/kernels/triton/ar_norm_quant.py` is the file a9df98d830 did NOT have, and
# without which no Qwen4 model loads at all: `hc_ar.py` imports it at module level
# and `hyperconnection.py` imports `hc_ar` unconditionally (ImportError, not a
# fallback -- `VLLM_HC_AR_FUSION` defaults to 1). The release repaired that in
# `2c99bf4bdd`, so this gate checks a file the tree carries rather than one a
# harness restored.
RUN set -eux; \
    cd /src/vllm; \
    test -f vllm/models/qwen4_exp/amd/ops/hc_ar.py; \
    grep -q '_hc_combine_norm_ar_kernel' vllm/models/qwen4_exp/amd/ops/hc_ar.py; \
    grep -q 'def hc_combine_norm_ar' vllm/models/qwen4_exp/amd/ops/hc_ar.py; \
    grep -q 'from vllm.kernels.triton import ar_norm_quant' vllm/models/qwen4_exp/amd/ops/hc_ar.py; \
    test -f vllm/kernels/triton/ar_norm_quant.py; \
    grep -q '_norm_quant_int8_kernel' vllm/kernels/triton/ar_norm_quant.py; \
    test -f vllm/model_executor/kernels/mhc/fused_seam.py; \
    grep -q 'VLLM_MHC_FUSED_SEAM' vllm/model_executor/layers/mhc.py; \
    test -f vllm/kernels/triton/fused_sigmoid_gate_mul.py; \
    grep -q '_fused_rowgate_sigmoid_mul_kernel' vllm/kernels/triton/fused_sigmoid_gate_mul.py; \
    test -f vllm/tool_parsers/qwen4_engine_tool_parser.py; \
    grep -q 'VLLM_CUSTOM_ALLREDUCE_ALGO' vllm/envs.py; \
    grep -q 'VLLM_ROCM_DENSE_GEMM_PATH_N' vllm/envs.py; \
    grep -q '"Qwen4MoeForConditionalGeneration"' vllm/model_executor/models/registry.py; \
    grep -q 'rust_frontend\|VLLM_RUST_FRONTEND_PATH' vllm/envs.py; \
    echo "release content gates OK (hc-ar seam, rowgate, custom AR, path N, qwen4 model+parser, rust env)"

# Gate 3 -- the build wiring: one OBJECT lib per gfx90a artifact, gfx90a only.
RUN set -eux; \
    cd /src/vllm; \
    grep -q '_rocm_C_dense_gemm OBJECT' CMakeLists.txt; \
    grep -q 'VLLM_ROCM_HAS_DENSE_GEMM_GFX90A ON' CMakeLists.txt; \
    grep -q 'csrc/rocm/moe_w4a8_gfx90a.cu' CMakeLists.txt; \
    grep -q 'dense_gemm_bf16_gfx90a_prewarm' vllm/_custom_ops.py; \
    grep -q 'moe_w4a8_moe_gfx90a' csrc/rocm/torch_bindings.cpp; \
    echo "build wiring gates OK"

# Gate 4 -- the tree's CMakeLists nests. `cmake` does not diagnose a missing
# `endif()` where it is missing: on a9df98d830 it reported "Flow control
# statements are not properly nested" 300 lines away, inside another feature's
# section, and the wheel never configured. Two closers were dropped when the
# W4A8 and dense-path-N blocks were integrated beside each other.
COPY check_cmake_nesting.py /opt/check_cmake_nesting.py
COPY check_sources_nesting.py /opt/check_sources_nesting.py
RUN python3 /opt/check_cmake_nesting.py /src/vllm/CMakeLists.txt
# Gate 5 -- the same defect class in the sources. `torch_bindings.cpp` lost the
# `#endif` that closes its RDNA-attention block when the W4A8 registration was
# inserted after it; clang then reports "expected '}' at end of input" at the
# file's first line and nothing about the site.
RUN python3 /opt/check_sources_nesting.py /src/vllm/csrc /src/vllm/cmake \
      /src/vllm/CMakeLists.txt

# Gate 6 -- no undefined name anywhere in `vllm/`. Gate 2 covers unresolved
# modules and gate 5 covers nesting, but `set_kernel_parameter(...)` was CALLED
# without its import: the wheel built, every earlier gate passed, and the
# NameError appeared at model load on the GPU. ruff's F821 is the instrument for
# that class.
ARG RUFF_VERSION=0.17.7
RUN python3 -m pip install --no-cache-dir "ruff==${RUFF_VERSION}" \
 && ruff --version \
 && ruff check --no-cache --isolated --select F821 /src/vllm/vllm

RUN mkdir -p /out/wheels && cd /src/vllm \
 && python3 setup.py bdist_wheel --dist-dir /out/wheels \
 && ls -la /out/wheels

# ---------------------------------------------------------------------------
# final -- the nightly, with dist-packages/vllm replaced by our wheel, the
# rebuilt vllm-rs, the `nixl` stub, the patched ROCr runtime and our Mooncake
# HIP transport wheel.
# ---------------------------------------------------------------------------
FROM ${NIGHTLY} AS final

ARG VLLM_VERSION=0.35.0+SHA10PLACEHOLDER
ARG ROCR_SO_SHA256=78f24f5c97b9cd0e025ab98b040e076feef995bf5c2948b647218bfa047e9f9b
# The Mooncake wheel is installed in `final`, so the pin has to be visible there
# as well as in `mooncakebuilder`, where it is asserted against the build.
ARG MOONCAKE_ENGINE_SO_SHA256=e521deac6db41ae530a3be980d0d0daeee8a02d47c5bd1b050c1e2a7b04a286e
# The two copies of the same library: `_rocm_sdk_devel` is what the workers map
# (checked with /proc/self/maps in the image), `_rocm_sdk_core` is what other
# tools load. Replacing one and not the other is how a patch looks applied and
# is not.
ENV PY_SITE=/usr/local/lib/python3.14/dist-packages
ENV ROCR_DEVEL=${PY_SITE}/_rocm_sdk_devel/lib/libhsa-runtime64.so.1.21.0
ENV ROCR_CORE=${PY_SITE}/_rocm_sdk_core/lib/libhsa-runtime64.so.1

# The interpreter and its site directory are asserted, not assumed: the COPY
# destinations below are literal paths, and a base that moved would otherwise
# receive them in a directory nothing imports from.
RUN set -eux; \
    python3 -c 'import sys; assert sys.version_info[:2] == (3, 14), sys.version'; \
    test -d "${PY_SITE}" -a -f "${ROCR_DEVEL}" -a -f "${ROCR_CORE}"; \
    python3 -c 'import nixl_rocm, torch; print("nixl_rocm", nixl_rocm.__file__, "hip", torch.version.hip)'

RUN apt-get update -qq \
 && apt-get install -y --no-install-recommends numactl \
 && apt-get clean \
 && rm -rf /var/lib/apt/lists/* \
 && command -v numactl

COPY --from=builder /out/wheels/ /tmp/wheels/
# The base is 0.35.0rc1.dev892, i.e. NEWER than the tree's v0.35.0 tag, and pip
# reports three conflicts with the tree's declared pins:
#
#   transformers   tree wants >=5.16.1,<5.26.0; the base has 5.27.0
#   tilelang       tree wants 0.1.10;                the base has 0.1.15
#   apache-tvm-ffi tree wants 0.1.11;                the base has 0.1.12
#
# transformers is the one the qwen4 model and its tool parser sit on, and
# 5.27 is outside the range the tree declares, so it is installed back inside
# that range. tilelang/tvm-ffi keep the base's versions: the campaign's seam
# decision pinned 0.1.15 + 0.1.12 and every image since has served on them, so
# moving them would change two things at once.
#
# orjson is the only declared requirement the base does not carry at all
# (checked against the base's own 306 distributions, not assumed).
RUN python3 -m pip uninstall -y vllm \
 && python3 -m pip install --no-deps --no-cache-dir /tmp/wheels/*.whl \
 && python3 -m pip install --no-cache-dir "transformers>=5.16.1,<5.26.0" orjson==3.13.0 \
 && python3 -c "import transformers, orjson; print('transformers', transformers.__version__, 'orjson', orjson.__version__)" \
 && rm -rf /tmp/wheels /root/.cache/pip

# The Mooncake wheel REPLACES the PyPI `mooncake-transfer-engine-rocm==0.3.14`
# the base carries: same distribution name and version, so pip would consider
# the requirement satisfied and keep the stock one. Uninstall first, install
# ours second, and let gate H prove which `engine.so` is on disk -- two copies
# of that library is how a patched transport looks installed and is not.
COPY --from=mooncakebuilder /out/*.whl /tmp/mooncake/
RUN set -eux; \
    python3 -m pip uninstall -y mooncake-transfer-engine-rocm; \
    python3 -m pip install --no-deps --no-cache-dir /tmp/mooncake/*.whl; \
    rm -rf /tmp/mooncake /root/.cache/pip; \
    test "$(ls /usr/local/lib/python3.14/dist-packages/mooncake/engine*.so | wc -l)" = 1

COPY --from=rustbuilder /opt/vllm-rs /opt/vllm-rs
COPY verify_image.py /opt/verify_image.py
COPY manifest.sha256 /opt/manifest.sha256
COPY source-manifest.sha256 /opt/source-manifest.sha256

RUN set -eux; \
    PKG=$(python3 -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("vllm").origin))'); \
    install -m 0755 /opt/vllm-rs "$PKG/vllm-rs"; \
    ln -sf "$PKG/vllm-rs" /usr/local/bin/vllm-rs; \
    "$PKG/vllm-rs" --version

# Gate D -- this is the image of THIS release: the version string the build was
# asked for, the twenty python surfaces of the thirteen features hashed from
# `git cat-file blob HEAD:<path>`, the op schemas, the routing table, the qwen4
# model and parser, and the rebuilt Rust frontend resolving and running.
RUN HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
      python3 /opt/verify_image.py identity "${VLLM_VERSION}" /opt/manifest.sha256

# Gate E -- the `nixl` stub. One COPY of one module, then the import the cluster
# tests and the re-export identity that makes it un-driftable.
COPY nixl/ /usr/local/lib/python3.14/dist-packages/nixl/
RUN python3 /opt/verify_image.py stub

# Gate F -- the patched runtime, in both copies, checked by the gate that reads
# the files rather than by the COPY that wrote them.
COPY --from=rocrbuilder /out/libhsa-runtime64.so.1.21.0 ${ROCR_DEVEL}
COPY --from=rocrbuilder /out/libhsa-runtime64.so.1.21.0 ${ROCR_CORE}
RUN python3 /opt/verify_image.py rocr "${ROCR_SO_SHA256}"

# Gate H -- the Mooncake HIP transport: the sha256 of the `engine.so` the import
# loads, the two patch markers in it, `SUPPORT_HIP` true, and exactly one
# `engine*.so` in the package. Read off the installed tree rather than off the
# wheel, because the wheel being ours in `/tmp` says nothing about what Python
# will import.
RUN python3 /opt/verify_image.py mooncake "${MOONCAKE_ENGINE_SO_SHA256}"

# Gate G -- all four again, in one process, on the finished image: the run
# that proves the image is the sum of its parts instead of four separate greens.
RUN HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
      python3 /opt/verify_image.py all "${VLLM_VERSION}" /opt/manifest.sha256 \
        "${ROCR_SO_SHA256}" "${MOONCAKE_ENGINE_SO_SHA256}"

WORKDIR /app
