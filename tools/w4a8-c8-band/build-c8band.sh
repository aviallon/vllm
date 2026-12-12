#!/usr/bin/env bash
# build-c8band.sh -- build the c=8 prep-band vLLM image on the WORKSTATION
# (podman), optionally push it to Harbor, and prove the registry digest.
#
# HARNESS ADAPTATION of tools/w4a8-fuse-chain/build-fusechain.sh: same
# context-by-git-archive, same one-arch wheel build, same uninstall+install
# swap, same tag-allocation and digest proof. Differences:
#   * the Dockerfile adds gate 1f, which pins W2's prep band at 64 slots (the
#     wave's only code change);
#   * the harness dirs of this wave are excluded from the wheel context.
#
# Usage:
#   ./build-wave12.sh              # prepare + build + local identity gate
#   PUSH=1 ./build-wave12.sh       # also push to Harbor + prove the digest
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WT="${WT:-$(git -C "$HERE" rev-parse --show-toplevel)}"
BRANCH="${BRANCH:-c8-throughput-v1}"
NN="${NN:-131}"
PUSH="${PUSH:-0}"
PODMAN="${PODMAN:-podman}"
MAX_JOBS="${MAX_JOBS:-8}"
BASE_VERSION="${BASE_VERSION:-0.31.1rc0}"
NIGHTLY="${NIGHTLY:-docker.io/vllm/vllm-openai-rocm@sha256:94e39a6e8237e21877efb70c8a33485557c051eac892cdee425483a7f5c0257f}"
REPO="${REPO:-y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a}"
ARAGORN_REPO="${ARAGORN_REPO:-$HOME/Programing/Pro/aragorn}"
REGISTRY_PASSWORD_FILE="${REGISTRY_PASSWORD_FILE:-$ARAGORN_REPO/helmfile/secrets/ovh-registry-password.txt}"
REGVERIFY="$ARAGORN_REPO/research/deepseek-v41-flash-int4-2026-12-02/engram-clean-2026-12-07/verify_registry_digest.sh"

die() { echo "FATAL: $*" >&2; exit 1; }

# --- attribution ---------------------------------------------------------------
[ -z "$(git -C "$WT" status --porcelain=v1 --untracked-files=no)" ] \
  || { git -C "$WT" status --short --untracked-files=no; die "$WT has tracked modifications"; }
[ "$(git -C "$WT" rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || die "wrong branch"
HEAD_COMMIT="$(git -C "$WT" rev-parse HEAD)"; SHA10="${HEAD_COMMIT:0:10}"
echo "# attribution OK ($BRANCH @ $SHA10, no tracked modifications)"

# --- context (git archive, no .git) ---------------------------------------------
export TMPDIR="${XDG_CACHE_HOME:-$HOME/.cache}/tmp"; mkdir -p "$TMPDIR"
[ "$(stat -f -c %T "$TMPDIR")" = tmpfs ] && die "TMPDIR=$TMPDIR is a tmpfs; point it at disk"
CTX="$TMPDIR/ctx-c8band-$SHA10"; EVID="$HERE/evidence-$SHA10"
mkdir -p "$EVID"; rm -rf "$CTX"; mkdir -p "$CTX/vllm"
cp "$HERE/Dockerfile.c8band" "$CTX/Dockerfile"
cp "$HERE/verify_wave12_identity.py" "$CTX/"
# The harness directory is NOT part of the wheel: excluding it keeps a harness
# edit from invalidating the (hour-long) builder layer, and the image has no
# business carrying session specs or build evidence.
git -C "$WT" archive HEAD | tar -x -C "$CTX/vllm" --exclude='tools/w4a8-c8-band' --exclude='tools/w4a8-c8-profile'
test -f "$CTX/vllm/setup.py" || die "the archive does not look like the tree"
test ! -e "$CTX/vllm/tools/w4a8-c8-band" || die "the harness dir leaked into the context"
test ! -e "$CTX/vllm/tools/w4a8-c8-profile" || die "the harness dir leaked into the context"
test ! -e "$CTX/vllm/.git" || die "the context carries a .git"

VLLM_VERSION="$BASE_VERSION+$SHA10"
TAG_MAIN="v$BASE_VERSION-$SHA10-justai$NN"
TAG_DESC="w4a8-c8prep-e2e-$SHA10"
LOCAL="vllm-gfx90a:c8prep-$SHA10"

if [ "$PUSH" = "1" ]; then
  test -r "$REGISTRY_PASSWORD_FILE" || die "no readable registry password file"
  export REGISTRY_PASSWORD_FILE
  for _ in $(seq 1 30); do
    if timeout -k 5 120 "$REGVERIFY" --exists-only "$TAG_MAIN" >/dev/null 2>&1; then
      echo "# $TAG_MAIN already exists in the registry; next numero"
      NN=$((NN + 1)); TAG_MAIN="v$BASE_VERSION-$SHA10-justai$NN"; continue
    fi
    break
  done
  echo "# free on the registry: $TAG_MAIN"
fi

{
  echo "image:        $REPO:$TAG_MAIN   (= $TAG_DESC, local $LOCAL)"
  echo "vllm branch:  $BRANCH"
  echo "vllm commit:  $HEAD_COMMIT"
  echo "kernel:       csrc/rocm/moe_w4a8_gfx90a_kernel.hip sha256 6fe54103... (fuse-chain, 6ba26ce16 + W1/W2)"
  echo "layouts:      VLLM_W4A8_WEIGHT_LAYOUT=v5 default (id 4, pad 512)"
  echo "kernel:       csrc/rocm/dense_gemm_bf16_gfx90a_kernel.hip sha256 $(sha256sum "$WT/csrc/rocm/dense_gemm_bf16_gfx90a_kernel.hip" | cut -c1-8)... (path N + the HC fused-store epilogue)"
  echo "change:       the HC down+inject projection emits silu() in path N's store;"
  echo "              VLLM_QWEN4_HC_FUSED_INJECT=0 is the two-launch control arm"
  echo "base image:   $NIGHTLY"
  echo "VLLM_VERSION $VLLM_VERSION   MAX_JOBS $MAX_JOBS   PYTORCH_ROCM_ARCH=gfx90a"
  echo "built-at:     $(date -Is)"
} | tee "$EVID/provenance-$SHA10.txt"

FREE_GB="$(df -BG --output=avail "$($PODMAN info --format '{{.Store.GraphRoot}}')" | tail -1 | tr -dc '0-9')"
echo "# podman store free: ${FREE_GB} GiB"; [ "${FREE_GB:-0}" -ge 120 ] || die "need ~120 GiB free"
$PODMAN image exists "$NIGHTLY" || timeout -k 5 3600 $PODMAN pull "$NIGHTLY"

date -Is | tee "$EVID/build-start-$SHA10.txt"
timeout -k 5 10800 $PODMAN build --build-arg "NIGHTLY=$NIGHTLY" \
  --build-arg "VLLM_VERSION=$VLLM_VERSION" --build-arg "MAX_JOBS=$MAX_JOBS" \
  -t "$LOCAL" -f "$CTX/Dockerfile" "$CTX" > "$EVID/build-$SHA10.log" 2>&1
BUILD_RC=$?
tail -40 "$EVID/build-$SHA10.log"
[ "$BUILD_RC" = 0 ] || die "image build failed (rc=$BUILD_RC), see $EVID/build-$SHA10.log"
date -Is | tee "$EVID/build-done-$SHA10.txt"
$PODMAN image inspect --format '{{.Id}} {{.Size}}' "$LOCAL" | tee "$EVID/image-$SHA10.txt"

if [ "$PUSH" = "1" ]; then
  cat "$REGISTRY_PASSWORD_FILE" | timeout -k 5 120 $PODMAN login \
    y3992984.c1.gra9.container-registry.ovh.net --username 'robot$aragorn' --password-stdin \
    || die "registry login failed"
  $PODMAN tag "$LOCAL" "$REPO:$TAG_MAIN"; $PODMAN tag "$LOCAL" "$REPO:$TAG_DESC"
  timeout -k 5 5400 $PODMAN push "$REPO:$TAG_MAIN" > "$EVID/push-$SHA10.txt" 2>&1
  PUSH_RC=$?; tail -3 "$EVID/push-$SHA10.txt"
  [ "$PUSH_RC" = 0 ] || die "push of $TAG_MAIN failed (rc=$PUSH_RC)"
  timeout -k 5 5400 $PODMAN push "$REPO:$TAG_DESC" >> "$EVID/push-$SHA10.txt" 2>&1 \
    || die "push of $TAG_DESC failed"
  "$REGVERIFY" "$LOCAL" "$TAG_MAIN" "$TAG_DESC" | tee "$EVID/registry-digest-$SHA10.txt"
  echo "$TAG_MAIN" > "$EVID/tag-$SHA10.txt"
fi
echo "# BUILD GATE DONE: $LOCAL (push=$PUSH)"
