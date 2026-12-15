#!/usr/bin/env bash
# build-rocr.sh — build the named-socket ROCr runtime for the image's ROCr 1.21.0
# and drop it here as `libhsa-runtime64.so.1.21.0-patched` (the file Dockerfile.rocr
# COPYs into the image).
#
# The source pinned here is NOT the right one for a deployable image yet: see
# ../w4a8-release-nixlstub/README.md and the report's §5.1 — the wheel's runtime
# exports `hsa_amd_signal_create_v2`, which `therock-10.1`/`therock-10.2` do not
# define, so a library built from those tags is ABI-incompatible with the image's
# libamdhip64 and must not be shipped. This script exists so the moment the pin is
# found, the build is one command.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="${SRC:-$HOME/.cache/rocr-build/rocm-systems}"
BASE="${BASE:-y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.35.0-c35e338b18-justai6}"
PATCH="${PATCH:-$HOME/Programing/Pro/vllm-meta/patches/rocr-named-socket-1.21.0.patch}"
export TMPDIR="${XDG_CACHE_HOME:-$HOME/.cache}/tmp"; mkdir -p "$TMPDIR"

if [ ! -d "$SRC/projects/rocr-runtime" ]; then
  echo "# fetching ROCm/rocm-systems @ ${TAG:-therock-10.1} (sparse, blobless)"
  git clone --filter=blob:none --sparse --depth 1 --branch "${TAG:-therock-10.1}" \
    https://github.com/ROCm/rocm-systems.git "$SRC"
  git -C "$SRC" sparse-checkout set projects/rocr-runtime
fi
# Re-applying an already applied patch is a no-op, not an error.
git -C "$SRC" apply --check "$PATCH" 2>/dev/null && git -C "$SRC" apply "$PATCH" || true

mkdir -p "$HERE/out"
podman run --rm -v "$SRC:/src:Z" -v "$HERE/out:/out:Z" --entrypoint bash "$BASE" -c '
set -e
apt-get update -qq && apt-get install -y --no-install-recommends libelf-dev libnuma-dev libdrm-dev pkg-config
cd /src/projects/rocr-runtime
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target hsa-runtime64 -j 8
cp "$(find build -name libhsa-runtime64.so.1.21.0 | head -1)" /out/libhsa-runtime64.so.1.21.0-patched
'
strings "$HERE/out/libhsa-runtime64.so.1.21.0-patched" | grep -qx '/dev/shm/xhsa%i' \
  && echo "PASS the built runtime carries /dev/shm/xhsa%i"
