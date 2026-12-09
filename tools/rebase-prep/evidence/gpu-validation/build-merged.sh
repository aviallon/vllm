#!/usr/bin/env bash
# build-merged.sh -- GPU-validation gate 1: build the Strategy-B merged tree
# (rebase-prep-qwen4-20261208 @ 3c66771cd6) into the campaign image via the proven
# dsv41 wheel-only route, on the WORKSTATION (podman), push to Harbor, prove the
# registry digest. HARNESS ADAPTATION of build-engram-clean.sh (2026-12-07):
# attribution gates relaxed to "no tracked modifications" (the prep worktree carries
# untracked evidence), arm-specific gates replaced by merge lineage gates
# (Dockerfile.merged), tag counter starts at the next free justaiNN.
#
# Usage:
#   ./build-merged.sh              # prepare + build + local identity gate
#   PUSH=1 ./build-merged.sh       # also push + prove the registry digest
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WT="${WT:-$HOME/Programing/Pro/vllm-meta/vllm-rebase-prep}"
BRANCH="${BRANCH:-rebase-prep-qwen4-20261208}"
EXPECTED="${EXPECTED:-3c66771cd6}"
NN="${NN:-120}"
PUSH="${PUSH:-0}"
PODMAN="${PODMAN:-podman}"
MAX_JOBS="${MAX_JOBS:-8}"
BASE_VERSION="${BASE_VERSION:-0.31.1rc0}"
NIGHTLY="${NIGHTLY:-docker.io/vllm/vllm-openai-rocm@sha256:94e39a6e8237e21877efb70c8a33485557c051eac892cdee425483a7f5c0257f}"
REPO="${REPO:-y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a}"
ARAGORN_REPO="${ARAGORN_REPO:-$HOME/Programing/Pro/aragorn}"
REGISTRY_PASSWORD_FILE="${REGISTRY_PASSWORD_FILE:-$ARAGORN_REPO/helmfile/secrets/ovh-registry-password.txt}"
REGVERIFY="$ARAGORN_REPO/research/deepseek-v41-flash-int4-2026-12-02/engram-clean-2026-12-07/verify_registry_digest.sh"
TABLE="$ARAGORN_REPO/research/deepseek-v41-flash-int4-2026-12-02/splitk-mla-2026-12-03/E=48,N=2304,device_name=AMD_Instinct_MI210,dtype=int4_w4a16.json"

die() { echo "FATAL: $*" >&2; exit 1; }

# --- attribution ---------------------------------------------------------------
test -e "$WT/.git" || die "no worktree at $WT"
[ -z "$(git -C "$WT" status --porcelain=v1 --untracked-files=no)" ] \
  || { git -C "$WT" status --short --untracked-files=no; die "$WT has tracked modifications"; }
[ "$(git -C "$WT" rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || die "wrong branch"
HEAD_COMMIT="$(git -C "$WT" rev-parse HEAD)"; SHA10="${HEAD_COMMIT:0:10}"
[ "$SHA10" = "$EXPECTED" ] || die "HEAD $SHA10 != expected $EXPECTED"
echo "# attribution OK ($BRANCH @ $SHA10, no tracked modifications)"

# --- context (git archive, no .git) ---------------------------------------------
export TMPDIR="${XDG_CACHE_HOME:-$HOME/.cache}/tmp"; mkdir -p "$TMPDIR"
[ "$(stat -f -c %T "$TMPDIR")" = tmpfs ] && die "TMPDIR=$TMPDIR is a tmpfs; point it at disk"
CTX="$TMPDIR/ctx-merged-$SHA10"; EVID="$HERE/evidence-$SHA10"
mkdir -p "$EVID"; rm -rf "$CTX"; mkdir -p "$CTX/vllm"
cp "$HERE/Dockerfile.merged" "$CTX/Dockerfile"
cp "$HERE/Dockerfile.table.merged" "$CTX/Dockerfile.table"
cp "$HERE/verify_merged_identity.py" "$CTX/"
cp "$TABLE" "$CTX/moe-table.json"
git -C "$WT" archive HEAD | tar -x -C "$CTX/vllm"
test -f "$CTX/vllm/setup.py" || die "the archive does not look like the tree"
test ! -e "$CTX/vllm/.git" || die "the context carries a .git"

VLLM_VERSION="$BASE_VERSION+$SHA10"
TAG_MAIN="v$BASE_VERSION-$SHA10-justai$NN"
TAG_DESC="strategy-b-merged-validation-$SHA10"
LOCAL_WHEEL="vllm-gfx90a:merged-$SHA10-wheel"
LOCAL="vllm-gfx90a:merged-$SHA10"

if [ "$PUSH" = "1" ]; then
  test -r "$REGISTRY_PASSWORD_FILE" || die "no readable registry password file"
  export REGISTRY_PASSWORD_FILE
  for _ in $(seq 1 20); do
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
  echo "vllm commit:  $HEAD_COMMIT   (campaign base 11903fab15 + upstream/main b624cae81f)"
  echo "base image:   $NIGHTLY"
  echo "moe table:    $(basename "$TABLE")"
  echo "VLLM_VERSION $VLLM_VERSION   MAX_JOBS $MAX_JOBS   PYTORCH_ROCM_ARCH=gfx90a"
  echo "built-at:     $(date -Is)"
} | tee "$EVID/provenance-$SHA10.txt"

FREE_GB="$(df -BG --output=avail "$($PODMAN info --format '{{.Store.GraphRoot}}')" | tail -1 | tr -dc '0-9')"
echo "# podman store free: ${FREE_GB} GiB"; [ "${FREE_GB:-0}" -ge 120 ] || die "need ~120 GiB free"
$PODMAN image exists "$NIGHTLY" || timeout -k 5 3600 $PODMAN pull "$NIGHTLY"

date -Is | tee "$EVID/build-start-$SHA10.txt"
timeout -k 5 7200 $PODMAN build --build-arg "NIGHTLY=$NIGHTLY" \
  --build-arg "VLLM_VERSION=$VLLM_VERSION" --build-arg "MAX_JOBS=$MAX_JOBS" \
  -t "$LOCAL_WHEEL" -f "$CTX/Dockerfile" "$CTX" > "$EVID/build-$SHA10.log" 2>&1
BUILD_RC=$?
tail -40 "$EVID/build-$SHA10.log"
[ "$BUILD_RC" = 0 ] || die "wheel build failed (rc=$BUILD_RC), see $EVID/build-$SHA10.log"
WHEEL_ID="$($PODMAN image inspect --format '{{.Id}}' "$LOCAL_WHEEL" 2>/dev/null || true)"
[ -n "$WHEEL_ID" ] || die "the wheel image is gone after the build"
timeout -k 5 3600 $PODMAN build --build-arg "WHEEL_IMAGE=$WHEEL_ID" \
  -t "$LOCAL" -f "$CTX/Dockerfile.table" "$CTX" \
  > "$EVID/build-table-$SHA10.log" 2>&1
TABLE_RC=$?
tail -20 "$EVID/build-table-$SHA10.log"
[ "$TABLE_RC" = 0 ] || die "table stage failed (rc=$TABLE_RC), see $EVID/build-table-$SHA10.log"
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