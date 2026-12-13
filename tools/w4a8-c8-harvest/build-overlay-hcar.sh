#!/usr/bin/env bash
# build-overlay.sh -- build the c8-harvest THIN overlay image on the workstation
# (podman), push it to Harbor, and prove the registry digest.
#
# The image is `FROM <delivered digest>` + three Python files, gated by
# overlay_gate.py (base identity, every shipped file differs, and after the
# copy EXACTLY those files differ). No csrc, no wheel, so the build is seconds
# -- which is the whole point of the overlay: the wave's changes are Python.
#
# Usage:
#   ./build-overlay.sh            # build + local gates
#   PUSH=1 ./build-overlay.sh     # also push to Harbor + prove the digest
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WT="${WT:-$(git -C "$HERE" rev-parse --show-toplevel)}"
BRANCH="${BRANCH:-c8-micro-win-harvest}"
BASE_TAG="${BASE_TAG:-v0.31.1rc0-056e421556-justai143}"
BASE_DIGEST="${BASE_DIGEST:-sha256:6c86cbe73948ef5a26cd7fd5de0fe84203f2433efc8b8d687e41ea551eb29c52}"
REPO="${REPO:-y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a}"
NN="${NN:-}"
PUSH="${PUSH:-0}"
PODMAN="${PODMAN:-podman}"
BASE="$REPO:$BASE_TAG@$BASE_DIGEST"
ARAGORN_REPO="${ARAGORN_REPO:-$HOME/Programing/Pro/aragorn}"
REGISTRY_PASSWORD_FILE="${REGISTRY_PASSWORD_FILE:-$ARAGORN_REPO/helmfile/secrets/ovh-registry-password.txt}"

die() { echo "FATAL: $*" >&2; exit 1; }

[ -z "$(git -C "$WT" status --porcelain=v1 --untracked-files=no)" ] \
  || { git -C "$WT" status --short --untracked-files=no; die "$WT has tracked modifications"; }
[ "$(git -C "$WT" rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || die "wrong branch"
HEAD_COMMIT="$(git -C "$WT" rev-parse HEAD)"; SHA10="${HEAD_COMMIT:0:10}"
echo "# attribution OK ($BRANCH @ $SHA10, no tracked modifications)"

export TMPDIR="${XDG_CACHE_HOME:-$HOME/.cache}/tmp"; mkdir -p "$TMPDIR"
[ "$(stat -f -c %T "$TMPDIR")" = tmpfs ] && die "TMPDIR=$TMPDIR is a tmpfs; point it at disk"
CTX="$TMPDIR/ctx-hcar-$SHA10"; EVID="$HERE/evidence-hcar-$SHA10"
mkdir -p "$EVID"; rm -rf "$CTX"; mkdir -p "$CTX/vllm/models/qwen4_exp/amd/ops"
cp "$HERE/Dockerfile.overlay-hcar" "$CTX/Dockerfile"
cp "$HERE/overlay_gate_hcar.py" "$CTX/overlay_gate_hcar.py"
# Only the four shipped files enter the build context: an overlay that copied
# the whole tree would carry whatever else the worktree holds.
cp "$WT/vllm/envs.py" "$CTX/vllm/envs.py"
cp "$WT/vllm/models/qwen4_exp/amd/model.py" "$CTX/vllm/models/qwen4_exp/amd/"
cp "$WT/vllm/models/qwen4_exp/amd/hyperconnection.py" "$CTX/vllm/models/qwen4_exp/amd/"
cp "$WT/vllm/models/qwen4_exp/amd/ops/hc_ar.py" "$CTX/vllm/models/qwen4_exp/amd/ops/"
(cd "$CTX" && fd -t f . | sort | while read -r f; do sha256sum "$f"; done) \
  > "$EVID/context-$SHA10.txt"
cat "$EVID/context-$SHA10.txt"

if [ -n "$NN" ]; then
  TAG_MAIN="v0.31.1rc0-$SHA10-justai$NN"
else
  TAG_MAIN=""
fi
LOCAL="vllm-gfx90a:hcar-$SHA10"

{
  echo "image:        $REPO:<tag>  (= w4a8-c8-harvest-$SHA10, local $LOCAL)"
  echo "vllm branch:  $BRANCH"
  echo "vllm commit:  $HEAD_COMMIT"
  echo "base image:   $BASE"
  echo "overlay:      4 Python files (envs.py, models/qwen4_exp/amd/model.py,"
  echo "              models/qwen4_exp/amd/hyperconnection.py,"
  echo "              models/qwen4_exp/amd/ops/hc_ar.py NEW) -- no csrc"
  echo "switches:     VLLM_HC_AR_FUSION default 1 (operator 2026-12-13); 0 = control"
  echo "built-at:     $(date -Is)"
} | tee "$EVID/provenance-$SHA10.txt"

FREE_GB="$(df -BG --output=avail "$($PODMAN info --format '{{.Store.GraphRoot}}')" | tail -1 | tr -dc '0-9')"
echo "# podman store free: ${FREE_GB} GiB"; [ "${FREE_GB:-0}" -ge 60 ] || die "need ~60 GiB free"
$PODMAN image exists "$BASE" || timeout -k 5 5400 $PODMAN pull "$BASE" || die "pull of the base failed"

date -Is > "$EVID/build-start-$SHA10.txt"
timeout -k 5 3600 $PODMAN build --build-arg "BASE=$BASE" \
  -t "$LOCAL" -f "$CTX/Dockerfile" "$CTX" 2>&1 | tee "$EVID/build-$SHA10.log" | tail -25
BUILD_RC=${PIPESTATUS[0]}
[ "$BUILD_RC" = 0 ] || die "image build failed (rc=$BUILD_RC), see $EVID/build-$SHA10.log"
date -Is > "$EVID/build-done-$SHA10.txt"
$PODMAN image inspect --format '{{.Id}} {{.Size}}' "$LOCAL" | tee "$EVID/image-$SHA10.txt"

if [ "$PUSH" = "1" ]; then
  test -r "$REGISTRY_PASSWORD_FILE" || die "no readable registry password file"
  # Next free tag, read from the registry (never from memory): the numero is
  # shared with the other agents' waves.
  cat "$REGISTRY_PASSWORD_FILE" | timeout -k 5 120 $PODMAN login \
    y3992984.c1.gra9.container-registry.ovh.net --username 'robot$aragorn' \
    --password-stdin >/dev/null || die "registry login failed"
  TAGS="$(curl -sf -u "robot\$aragorn:$(cat "$REGISTRY_PASSWORD_FILE")" \
    "https://y3992984.c1.gra9.container-registry.ovh.net/v2/brio/vllm-gfx90a/tags/list?n=200" \
    | python3 -c 'import json,sys; print(" ".join(json.load(sys.stdin).get("tags",[])))')" \
    || die "cannot list registry tags"
  echo "$TAGS" > "$EVID/registry-tags-$SHA10.txt"
  LAST="$(echo "$TAGS" | tr ' ' '\n' | grep -oE 'justai[0-9]+$' | sed 's/justai//' | sort -n | tail -1)"
  LAST="${LAST:-0}"; NN="${NN:-$((LAST + 1))}"
  TAG_MAIN="v0.31.1rc0-$SHA10-justai$NN"
  echo "# registry's last numero: justai$LAST -> this build is $TAG_MAIN"
  echo "$TAGS" | tr ' ' '\n' | grep -q "^$TAG_MAIN$" && die "$TAG_MAIN already exists"
  $PODMAN tag "$LOCAL" "$REPO:$TAG_MAIN"
  timeout -k 5 5400 $PODMAN push "$REPO:$TAG_MAIN" 2>&1 | tail -3 | tee "$EVID/push-$SHA10.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || die "push of $TAG_MAIN failed"
  echo "$TAG_MAIN" > "$EVID/tag-$SHA10.txt"
  # Digest proof: the tag is pulled BACK and its config digest compared to the
  # local image's, so "pushed" is a fact about the registry, not about podman's
  # local store.
  LOCAL_ID="$($PODMAN image inspect --format '{{.Id}}' "$LOCAL")"
  $PODMAN rmi "$REPO:$TAG_MAIN" >/dev/null 2>&1 || true
  timeout -k 5 3600 $PODMAN pull "$REPO:$TAG_MAIN" >/dev/null 2>&1 || die "pull-back failed"
  REMOTE_ID="$($PODMAN image inspect --format '{{.Id}}' "$REPO:$TAG_MAIN")"
  [ "$LOCAL_ID" = "$REMOTE_ID" ] || die "digest mismatch: $LOCAL_ID vs $REMOTE_ID"
  echo "digest OK: $TAG_MAIN resolves to $REMOTE_ID (= the local image id)" \
    | tee "$EVID/registry-digest-$SHA10.txt"
  # The image ID is NOT a reference: `repo@sha256:<id>` asks the registry for a
  # manifest that does not exist, and the pull then fails with "unexpected
  # media type application/octet-stream" -- measured on the first attempt to
  # run justai144. The MANIFEST digest is the citable one, so record it and
  # prove it resolves by reference.
  MANIFEST_DIGEST="$($PODMAN inspect --format '{{.Digest}}' "$REPO:$TAG_MAIN")"
  [ -n "$MANIFEST_DIGEST" ] || die "podman reports no manifest digest for $TAG_MAIN"
  echo "manifest digest: $TAG_MAIN -> $MANIFEST_DIGEST" \
    | tee -a "$EVID/registry-digest-$SHA10.txt"
  $PODMAN rmi "$REPO:$TAG_MAIN" >/dev/null 2>&1 || true
  timeout -k 5 3600 $PODMAN pull "$REPO@$MANIFEST_DIGEST" >/dev/null 2>&1 \
    || die "the manifest digest $MANIFEST_DIGEST does not pull by reference"
  echo "by-reference pull OK: $REPO@$MANIFEST_DIGEST" \
    | tee -a "$EVID/registry-digest-$SHA10.txt"
fi
echo "# BUILD GATE DONE: $LOCAL${TAG_MAIN:+ -> $TAG_MAIN}"
