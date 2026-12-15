#!/usr/bin/env bash
# build-rocr.sh — build the named-socket ROCr runtime for the image's ROCr 1.21.0
# and drop it here as `out/libhsa-runtime64.so.1.21.0-patched` (the file
# Dockerfile.rocr COPYs into the image).
#
# THE SOURCE IS NOT A TAG. The image's own runtime says where it came from:
#
#   $ strings .../_rocm_sdk_devel/lib/libhsa-runtime64.so.1.21.0 | grep 'ROCR BUILD ID'
#   ROCR BUILD ID: "1.21.0-local-build-4baa067"
#
# `4baa067` is a rocm-systems sha, and it is the only source that produces a
# runtime ABI-compatible with this image: `therock-10.1` and `therock-10.2` both
# call `get_version("1.21.0")` but predate `hsa_amd_signal_create_v2`, which
# `libamdhip64.so.7` requires — an image built from a tag dies on `import torch`
# with `undefined symbol: hsa_amd_signal_create_v2, version ROCR_1`.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="${SRC:-$HOME/.cache/rocr-build/rs4baa}"
COMMIT="${COMMIT:-4baa0670543683461635633d59c1f665c82a9fd8}"
BASE="${BASE:-y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:v0.35.0-c35e338b18-justai6}"
PATCH="${PATCH:-$HOME/Programing/Pro/vllm-meta/patches/rocr-named-socket-1.21.0.patch}"
export TMPDIR="${XDG_CACHE_HOME:-$HOME/.cache}/tmp"; mkdir -p "$TMPDIR"

if [ ! -d "$SRC/projects/rocr-runtime" ]; then
  echo "# fetching ROCm/rocm-systems @ $COMMIT (sparse, blobless, depth 1)"
  rm -rf "$SRC"
  git clone --filter=blob:none --no-checkout --sparse \
    https://github.com/ROCm/rocm-systems.git "$SRC"
  git -C "$SRC" sparse-checkout set projects/rocr-runtime
  git -C "$SRC" fetch --depth 1 origin "$COMMIT"
  git -C "$SRC" checkout -q FETCH_HEAD
fi

# The version in the tree must be the version the image's .so reports, or the
# library would be loaded under the wrong name and the ABI check is meaningless.
grep -q 'get_version("1.21.0")' "$SRC/projects/rocr-runtime/CMakeLists.txt" \
  || { echo "FATAL: $SRC is not the 1.21.0 rocr-runtime" >&2; exit 1; }
grep -rq 'hsa_amd_signal_create_v2' \
  "$SRC/projects/rocr-runtime/runtime/hsa-runtime/inc/hsa_ext_amd.h" \
  || { echo "FATAL: source lacks hsa_amd_signal_create_v2 (wrong commit)" >&2; exit 1; }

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
OUT="$HERE/out/libhsa-runtime64.so.1.21.0-patched"
strings "$OUT" | grep -qx '/dev/shm/xhsa%i' \
  && echo "PASS the built runtime carries /dev/shm/xhsa%i"
strings "$OUT" | grep -q "ROCR BUILD ID: \"1.21.0-local-build-${COMMIT:0:9}" \
  && echo "PASS the build id names ${COMMIT:0:9} (our patch makes it -dirty)"
nm -D --defined-only "$OUT" | grep -q 'hsa_amd_signal_create_v2@@ROCR_1' \
  && echo "PASS hsa_amd_signal_create_v2 is exported"
sha256sum "$OUT"
