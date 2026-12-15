#!/usr/bin/env bash
# build-release.sh -- build the image of `release/v0.35.0+justai1` (c35e338b18,
# tag `v0.35.0+justai1.1`) on the WORKSTATION (podman), optionally push it to
# Harbor, and prove the registry digest.
#
# HARNESS ADAPTATION of tools/w4a8-release-0335/build-release.sh, which built
# `justai3` (c83edda7dc, the release tree plus one restored module and two
# source repairs). This build is the CLEAN release instead:
#
#   * the tree is the tagged release itself, checked out DETACHED at
#     `RELEASE_SHA`, so `git archive HEAD` IS `git archive c35e338b18` -- no
#     restored module, no repair, no CI overlay (`justai/ci` carries those);
#   * NO PLUGIN. `w4a8-release-plugin/Dockerfile.release` installs the
#     `vllm-gfx90a-plugin` wheel; this Dockerfile is the `0335` one, which does
#     not, because the plugin's +4.8 % did not reproduce on the release image
#     (`research/release-0335-plugin-gates/REPORT.md` section 8);
#   * the base is the 2026-12-13 ROCm nightly, because the tree pins
#     torch == 2.14.0 and the campaign base carries 2.12;
#   * `vllm-rs` is built inside the Dockerfile (an Ubuntu 22.04 stage), so the
#     image is one artefact instead of an image plus a host binary;
#   * a sha256 manifest of the python surfaces of all thirteen features is
#     generated from `git cat-file blob` and verified against the INSTALLED
#     wheel inside the build.
#
# Usage:
#   ./build-release.sh              # prepare + build + the in-image identity gate
#   PUSH=1 ./build-release.sh       # also push to Harbor + prove the digest
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WT="${WT:-$HOME/Programing/Pro/vllm-meta/vllm.worktrees/release-clean}"
BRANCH="${BRANCH:-detached-at-release}"
RELEASE_SHA="${RELEASE_SHA:-c35e338b18}"
NN="${NN:-5}"
PUSH="${PUSH:-0}"
PODMAN="${PODMAN:-podman}"
MAX_JOBS="${MAX_JOBS:-8}"
BASE_VERSION="${BASE_VERSION:-0.35.0}"
NIGHTLY="${NIGHTLY:-docker.io/vllm/vllm-openai-rocm@sha256:9a3186ce74fc4fa5a71a2921312188826c0f66593c33d289f4c6de79616a3e93}"
REPO="${REPO:-y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a}"
ARAGORN_REPO="${ARAGORN_REPO:-$HOME/Programing/Pro/aragorn}"
REGISTRY_PASSWORD_FILE="${REGISTRY_PASSWORD_FILE:-$ARAGORN_REPO/helmfile/secrets/ovh-registry-password.txt}"
REGVERIFY="$ARAGORN_REPO/research/deepseek-v41-flash-int4-2026-12-02/engram-clean-2026-12-07/verify_registry_digest.sh"

die() { echo "FATAL: $*" >&2; exit 1; }

# --- attribution ---------------------------------------------------------------
# The tree is the release itself: the worktree is DETACHED at the release
# commit, so what is built is `git archive c35e338b18` and nothing else. A
# branch would allow an extra commit to slip in, so the check is equality, not
# ancestry.
[ -z "$(git -C "$WT" status --porcelain=v1 --untracked-files=no)" ] \
  || { git -C "$WT" status --short --untracked-files=no; die "$WT has tracked modifications"; }
HEAD_COMMIT="$(git -C "$WT" rev-parse HEAD)"; SHA10="${HEAD_COMMIT:0:10}"
case "$HEAD_COMMIT" in
  "$RELEASE_SHA"*) ;;
  *) die "$WT is at $HEAD_COMMIT, not at the release $RELEASE_SHA" ;;
esac
[ "$(git -C "$WT" rev-parse --abbrev-ref HEAD)" != "HEAD" ] \
  || echo "# worktree HEAD is detached (as required for the clean release)"
echo "# attribution OK (${BRANCH} @ $SHA10, release $RELEASE_SHA, no tracked modifications)"

# --- context (git archive, no .git) ---------------------------------------------
export TMPDIR="${XDG_CACHE_HOME:-$HOME/.cache}/tmp"; mkdir -p "$TMPDIR"
[ "$(stat -f -c %T "$TMPDIR")" = tmpfs ] && die "TMPDIR=$TMPDIR is a tmpfs; point it at disk"
CTX="$TMPDIR/ctx-release$SHA10"; EVID="$HERE/evidence-$SHA10"
mkdir -p "$EVID"; rm -rf "$CTX"; mkdir -p "$CTX/vllm"
cp "$HERE/Dockerfile.release" "$CTX/Dockerfile"
cp "$HERE/verify_release_identity.py" "$CTX/"
cp "$HERE/check_cmake_nesting.py" "$CTX/"
cp "$HERE/check_sources_nesting.py" "$CTX/"
git -C "$WT" archive HEAD | tar -x -C "$CTX/vllm"
test -f "$CTX/vllm/setup.py" || die "the archive does not look like the tree"
test ! -e "$CTX/vllm/.git" || die "the context carries a .git"

# The manifest: every python surface of the thirteen integrated features, hashed
# from the git object store (not from the working tree), verified in-image.
MANIFEST_FILES=(
  vllm/envs.py
  vllm/_custom_ops.py
  vllm/model_executor/layers/utils.py
  vllm/model_executor/layers/mhc.py
  vllm/model_executor/layers/fused_moe/modular_kernel.py
  vllm/model_executor/layers/fused_moe/router/fused_topk_router.py
  vllm/model_executor/layers/fused_moe/router/aiter_shared_routed_fused_moe_router.py
  vllm/model_executor/kernels/mhc/fused_seam.py
  vllm/model_executor/kernels/mhc/branch_stats.py
  vllm/model_executor/models/qwen3_moe.py
  vllm/model_executor/models/registry.py
  vllm/models/qwen4_exp/amd/model.py
  vllm/models/qwen4_exp/amd/hyperconnection.py
  vllm/models/qwen4_exp/amd/ops/hc_ar.py
  vllm/kernels/triton/ar_norm_quant.py
  vllm/kernels/triton/fused_sigmoid_gate_mul.py
  vllm/tool_parsers/qwen4_engine_tool_parser.py
  vllm/distributed/device_communicators/quick_all_reduce.py
  vllm/platforms/rocm.py
  vllm/v1/engine/__init__.py
)
: > "$CTX/manifest.sha256"
for f in "${MANIFEST_FILES[@]}"; do
  git -C "$WT" cat-file -e "HEAD:$f" || die "manifest file $f is not in the tree"
  printf '%s  %s\n' \
    "$(git -C "$WT" show "HEAD:$f" | sha256sum | cut -d' ' -f1)" "$f" >> "$CTX/manifest.sha256"
done
echo "# manifest: ${#MANIFEST_FILES[@]} files hashed from git cat-file"

VLLM_VERSION="$BASE_VERSION+$RELEASE_SHA"
TAG_MAIN="v$BASE_VERSION-$RELEASE_SHA-justai$NN"
TAG_DESC="release-$RELEASE_SHA-justai$NN"
LOCAL="vllm-gfx90a:release-$SHA10"

if [ "$PUSH" = "1" ]; then
  test -r "$REGISTRY_PASSWORD_FILE" || die "no readable registry password file"
  export REGISTRY_PASSWORD_FILE
  for _ in $(seq 1 30); do
    if timeout -k 5 120 "$REGVERIFY" --exists-only "$TAG_MAIN" >/dev/null 2>&1; then
      echo "# $TAG_MAIN already exists in the registry; next numero"
      NN=$((NN + 1)); TAG_MAIN="v$BASE_VERSION-$RELEASE_SHA-justai$NN"; continue
    fi
    break
  done
  echo "# free on the registry: $TAG_MAIN"
fi

{
  echo "image:        $REPO:$TAG_MAIN   (= $TAG_DESC, local $LOCAL)"
  echo "release:      release/v0.35.0+justai1 = tag v0.35.0+justai1.1 @ $RELEASE_SHA (v0.35.0 + 14 commits)"
  echo "tree built:   $RELEASE_SHA, DETACHED, == the release tree (no restored module, no repair)"
  echo "plugin:       ABSENT (this Dockerfile installs no wheel; the 0335 one, not the plugin one)"
  echo "ci overlay:   not in the tree (justai/ci); the 10 CI files of e54aa5aa44 are not here"
  echo "vs justai4:   tree differs in the 10 CI files AND the 2 router files (7b78f7aa88 is not in this release)"
  echo "kernels:      moe_w4a8_gfx90a_kernel.hip  sha256 6fe54103... (W4A8 MoE gfx90a)"
  echo "              dense_gemm_bf16_gfx90a_kernel.hip sha256 07050040... (dense path N)"
  echo "rust:         vllm-rs rebuilt from this tree in ubuntu:22.04 (glibc 2.35)"
  echo "base image:   $NIGHTLY"
  echo "VLLM_VERSION $VLLM_VERSION   MAX_JOBS $MAX_JOBS   PYTORCH_ROCM_ARCH=gfx90a"
  echo "built-at:     $(date -Is)"
} | tee "$EVID/provenance-$SHA10.txt"

FREE_GB="$(df -BG --output=avail "$($PODMAN info --format '{{.Store.GraphRoot}}')" | tail -1 | tr -dc '0-9')"
echo "# podman store free: ${FREE_GB} GiB"; [ "${FREE_GB:-0}" -ge 120 ] || die "need ~120 GiB free"
$PODMAN image exists "$NIGHTLY" || timeout -k 5 3600 $PODMAN pull "$NIGHTLY"

date -Is | tee "$EVID/build-start-$SHA10.txt"
timeout -k 5 14400 $PODMAN build --build-arg "NIGHTLY=$NIGHTLY" \
  --build-arg "VLLM_VERSION=$VLLM_VERSION" --build-arg "MAX_JOBS=$MAX_JOBS" \
  --build-arg "VLLM_RS_BUILD_VERSION=$VLLM_VERSION" \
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
