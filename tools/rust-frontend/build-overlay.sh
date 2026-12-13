#!/usr/bin/env bash
# build-overlay.sh -- build the THIN image that repairs the engine wire for the
# Rust frontend, prove it, and (optionally) push it.
#
# FROM the delivered digest + exactly two files: the fixed
# `vllm/v1/engine/__init__.py` and a `vllm-rs` built from the same tree. No csrc,
# no wheel, so the build is seconds -- which is the point: the repair is two
# appended fields and a decoder that declares them.
#
# `COMPAT=1` additionally builds the same overlay carrying the frontend binary of
# the PREVIOUS overlay image (d73c155b…), to show that a binary built before the
# change reads the repaired engine unchanged (msgspec's append-only contract is
# what makes that true; that arm is the proof, not a hope).
#
# Usage:
#   ./build-overlay.sh                 # build + local gates (main + compat if COMPAT=1)
#   PUSH=1 ./build-overlay.sh          # also push the main image and prove its digest
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WT="${WT:-$(git -C "$HERE" rev-parse --show-toplevel)}"
BRANCH="${BRANCH:-gfx90a-rust-frontend}"
BASE_TAG="${BASE_TAG:-v0.31.1rc0-75ab820b7c-justai149}"
BASE_DIGEST="${BASE_DIGEST:-sha256:003c3e1a4c1090a873c296c3d4f7ccea65d90db2e0bc711cbdd62c7d1350c4e8}"
REPO="${REPO:-y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a}"
OLD_RUST_IMAGE="${OLD_RUST_IMAGE:-$REPO:v0.31.1rc0-75ab820b7c-justai149-rust@sha256:d73c155b7c18ab960e3e34faa2d5ecab1abff3d543a994b9790f9fce4ee2e429}"
RUST_BIN="${RUST_BIN:-${XDG_CACHE_HOME:-$HOME/.cache}/vllm-rs-rustfrontend/target/release/vllm-rs}"
NN="${NN:-}"
PUSH="${PUSH:-0}"
COMPAT="${COMPAT:-0}"
PODMAN="${PODMAN:-podman}"
BASE="$REPO:$BASE_TAG@$BASE_DIGEST"
ARAGORN_REPO="${ARAGORN_REPO:-$HOME/Programing/Pro/aragorn}"
REGISTRY_PASSWORD_FILE="${REGISTRY_PASSWORD_FILE:-$ARAGORN_REPO/helmfile/secrets/ovh-registry-password.txt}"

die() { echo "FATAL: $*" >&2; exit 1; }

[ -z "$(git -C "$WT" status --porcelain=v1 --untracked-files=no)" ] \
  || { git -C "$WT" status --short --untracked-files=no; die "$WT has tracked modifications"; }
[ "$(git -C "$WT" rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || die "wrong branch"
[ -x "$RUST_BIN" ] || die "no vllm-rs at $RUST_BIN (run tools/rust-frontend/build-rust.sh)"
HEAD_COMMIT="$(git -C "$WT" rev-parse HEAD)"; SHA10="${HEAD_COMMIT:0:10}"
RUST_SHA="$(sha256sum "$RUST_BIN" | cut -d' ' -f1)"
echo "# attribution OK ($BRANCH @ $SHA10, clean); vllm-rs sha256 $RUST_SHA"

export TMPDIR="${XDG_CACHE_HOME:-$HOME/.cache}/tmp"; mkdir -p "$TMPDIR"
[ "$(stat -f -c %T "$TMPDIR")" = tmpfs ] && die "TMPDIR=$TMPDIR is a tmpfs; point it at disk"
CTX="$TMPDIR/ctx-rustfix-$SHA10"; EVID="$HERE/evidence-$SHA10"
mkdir -p "$EVID"; rm -rf "$CTX"; mkdir -p "$CTX"
cp "$HERE/Dockerfile.overlay" "$CTX/Dockerfile"
cp "$HERE/overlay_check.py" "$CTX/overlay_check.py"
cp "$WT/vllm/v1/engine/__init__.py" "$CTX/engine-init.py"
cp "$RUST_BIN" "$CTX/vllm-rs"
(cd "$CTX" && fd -t f . | sort | while read -r f; do sha256sum "$f"; done) \
  > "$EVID/context-$SHA10.txt"
cat "$EVID/context-$SHA10.txt"

LOCAL="vllm-gfx90a:rustfix-$SHA10"
{
  echo "image:        $REPO:<tag>  (local $LOCAL)"
  echo "vllm branch:  $BRANCH"
  echo "vllm commit:  $HEAD_COMMIT"
  echo "base image:   $BASE"
  echo "overlay:      vllm/v1/engine/__init__.py (EngineCoreOutput, two fields"
  echo "              appended last) + vllm/vllm-rs built from $HEAD_COMMIT"
  echo "vllm-rs:      $RUST_SHA"
  echo "built-at:     $(date -Is)"
} | tee "$EVID/provenance-$SHA10.txt"

FREE_GB="$(df -BG --output=avail "$($PODMAN info --format '{{.Store.GraphRoot}}')" | tail -1 | tr -dc '0-9')"
echo "# podman store free: ${FREE_GB} GiB"; [ "${FREE_GB:-0}" -ge 40 ] || die "need ~40 GiB free"
$PODMAN image exists "$BASE" || timeout -k 5 5400 $PODMAN pull "$BASE" || die "pull of the base failed"

date -Is > "$EVID/build-start-$SHA10.txt"
timeout -k 5 3600 $PODMAN build --build-arg "BASE=$BASE" --build-arg "RUST_SHA256=$RUST_SHA" \
  -t "$LOCAL" -f "$CTX/Dockerfile" "$CTX" 2>&1 | tee "$EVID/build-$SHA10.log" | tail -30
BUILD_RC=${PIPESTATUS[0]}
[ "$BUILD_RC" = 0 ] || die "image build failed (rc=$BUILD_RC), see $EVID/build-$SHA10.log"
date -Is > "$EVID/build-done-$SHA10.txt"
$PODMAN image inspect --format '{{.Id}} {{.Size}}' "$LOCAL" | tee "$EVID/image-$SHA10.txt"

if [ "$COMPAT" = "1" ]; then
  # The frontend binary built BEFORE this change, inside the SAME repaired image:
  # if the append-only contract holds, it serves without a rebuild.
  $PODMAN image exists "$OLD_RUST_IMAGE" || timeout -k 5 5400 $PODMAN pull "$OLD_RUST_IMAGE" \
    || die "pull of the previous Rust overlay failed"
  CTR="$($PODMAN create "$OLD_RUST_IMAGE")"
  $PODMAN cp "$CTR:/usr/local/lib/python3.12/dist-packages/vllm/vllm-rs" "$CTX/vllm-rs.old" \
    || { $PODMAN rm "$CTR" >/dev/null; die "cannot extract the old binary"; }
  $PODMAN rm "$CTR" >/dev/null
  OLD_SHA="$(sha256sum "$CTX/vllm-rs.old" | cut -d' ' -f1)"
  echo "# previous frontend binary sha256 $OLD_SHA"
  cp "$CTX/vllm-rs.old" "$CTX/vllm-rs"
  CTX_COMPAT="$TMPDIR/ctx-rustfix-compat-$SHA10"
  rm -rf "$CTX_COMPAT"; cp -a "$CTX" "$CTX_COMPAT"
  "$CTX_COMPAT/vllm-rs" --version 2>/dev/null || true
  timeout -k 5 3600 $PODMAN build --build-arg "BASE=$BASE" --build-arg "RUST_SHA256=$OLD_SHA" \
    -t "vllm-gfx90a:rustfix-compat-$SHA10" -f "$CTX_COMPAT/Dockerfile" "$CTX_COMPAT" \
    2>&1 | tee "$EVID/build-compat-$SHA10.log" | tail -20
  [ "${PIPESTATUS[0]}" = 0 ] || die "compat image build failed"
  echo "$OLD_SHA" > "$EVID/old-rust-sha-$SHA10.txt"
fi

if [ "$PUSH" = "1" ]; then
  test -r "$REGISTRY_PASSWORD_FILE" || die "no readable registry password file"
  cat "$REGISTRY_PASSWORD_FILE" | timeout -k 5 120 $PODMAN login \
    y3992984.c1.gra9.container-registry.ovh.net --username 'robot$aragorn' \
    --password-stdin >/dev/null || die "registry login failed"
  TAGS="$(curl -sf -u "robot\$aragorn:$(cat "$REGISTRY_PASSWORD_FILE")" \
    "https://y3992984.c1.gra9.container-registry.ovh.net/v2/brio/vllm-gfx90a/tags/list?n=500" \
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
  # Digest proof: the tag is pulled back and its manifest digest read from the
  # registry, so "pushed" is a fact about the registry, not about podman's store.
  DIGEST="$(curl -sf -I -H 'Accept: application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json' \
    -u "robot\$aragorn:$(cat "$REGISTRY_PASSWORD_FILE")" \
    "https://y3992984.c1.gra9.container-registry.ovh.net/v2/brio/vllm-gfx90a/manifests/$TAG_MAIN" \
    | grep -i '^docker-content-digest:' | tr -d '\r' | cut -d' ' -f2)"
  [ -n "$DIGEST" ] || die "could not read back the pushed manifest digest"
  echo "digest OK: $TAG_MAIN resolves to $DIGEST" | tee "$EVID/registry-digest-$SHA10.txt"
  echo "$REPO:$TAG_MAIN@$DIGEST" > "$EVID/image-ref-$SHA10.txt"
fi
echo "# BUILD GATE DONE: $LOCAL${TAG_MAIN:+ -> $TAG_MAIN}"
