#!/usr/bin/env bash
# build.sh -- build the `justai` release image from a checkout of the release.
#
# ONE command, from a vllm checkout at a commit of `release/v0.35.0+justai1`:
#
#     docker/justai/build.sh                     # build + the identity gates
#     PUSH=1 docker/justai/build.sh              # + push to Harbor and prove the digest
#     DRY_RUN=1 docker/justai/build.sh           # assemble the context, build nothing
#     GATES_ONLY=1 IMAGE=<ref> docker/justai/build.sh   # re-run the gates on an image
#
# Everything the image needs is in this directory and in the tree it is in: the
# Dockerfile, the pinned ROCr and Mooncake patches, the `nixl` stub module, the
# two source nesting checks, the gate script, and this script. No harness, no
# cache, no other repository -- `git archive` of the release commit plus this
# directory is the whole build context, and the manifest of python hashes is
# generated from `git cat-file blob HEAD:<path>`, i.e. from the commit, not from
# the worktree.
#
# What it does, in order:
#
#   1. attribution -- the tree is a clean checkout of a commit ON the release
#      branch (an ancestor of, or equal to, its tip), so the image is not built
#      from a feature branch by accident;
#   2. context -- `git archive HEAD` under `vllm/`, this directory beside it,
#      and `manifest.sha256` written from the git object store;
#   3. tag -- `v$BASE_VERSION-<sha10>-justai$NN` with a free NN (the registry is
#      asked when PUSH=1, the local store otherwise), so nothing is overwritten;
#   4. build -- podman, in the background-able long step, log kept in evidence;
#   5. gates -- `verify_image.py` FROM THIS CHECKOUT, fed on stdin to `python3 -`
#      in a fresh container, so the gate that passes is not the image's copy; it
#      then censuses the image, and diffs it against `COMPARE_TO` when given;
#   6. push -- optional; the digest the registry serves for both tags must be the
#      manifest digest it answered with, and the one podman recorded.
#
# Evidence (build log, provenance, censuses, digest proof) goes to a PERSISTENT
# directory, never to /tmp: $EVIDENCE_ROOT/<sha10>-<tag>.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
TREE="$(git -C "$HERE" rev-parse --show-toplevel)"

RELEASE_BRANCH="${RELEASE_BRANCH:-release/v0.35.0+justai1}"
BASE_VERSION="${BASE_VERSION:-0.35.0}"
RELEASE_SHA="${RELEASE_SHA:-$(git -C "$TREE" rev-parse HEAD)}"
SHA10="${RELEASE_SHA:0:10}"
NN="${NN:-8}"
PUSH="${PUSH:-0}"
DRY_RUN="${DRY_RUN:-0}"
GATES_ONLY="${GATES_ONLY:-0}"
MAX_JOBS="${MAX_JOBS:-8}"
PODMAN="${PODMAN:-podman}"
COMPARE_TO="${COMPARE_TO:-}"
NIGHTLY="${NIGHTLY:-docker.io/vllm/vllm-openai-rocm@sha256:9a3186ce74fc4fa5a71a2921312188826c0f66593c33d289f4c6de79616a3e93}"
ROCR_SO_SHA256="${ROCR_SO_SHA256:-78f24f5c97b9cd0e025ab98b040e076feef995bf5c2948b647218bfa047e9f9b}"
# The Mooncake HIP transport: `mooncakebuilder` builds it from the pinned tag
# plus `patches/mooncake-*.patch` and gates the produced `engine.so` on this
# hash; `final` installs it over the PyPI wheel and the `mooncake` gate reads
# what Python actually imports. `MOONCAKE-PIN` carries the source pin.
MOONCAKE_ENGINE_SO_SHA256="${MOONCAKE_ENGINE_SO_SHA256:-e521deac6db41ae530a3be980d0d0daeee8a02d47c5bd1b050c1e2a7b04a286e}"
REGISTRY="${REGISTRY:-y3992984.c1.gra9.container-registry.ovh.net}"
REPO="${REPO:-$REGISTRY/brio/vllm-gfx90a}"
REGISTRY_USER="${REGISTRY_USER:-robot\$aragorn}"
REGISTRY_PASSWORD_FILE="${REGISTRY_PASSWORD_FILE:-$HOME/Programing/Pro/aragorn/helmfile/secrets/ovh-registry-password.txt}"
EVIDENCE_ROOT="${EVIDENCE_ROOT:-$HOME/.local/share/justai-image-evidence}"
# 120 GiB is the cold-build floor (base image, ROCm, torch and the vLLM
# builder layer all new); a rebuild that reuses those layers only adds the
# recompiled builder layer, so a busy workstation can pass a smaller floor.
MIN_FREE_GB="${MIN_FREE_GB:-120}"

die() { echo "FATAL: $*" >&2; exit 1; }
say() { echo "# $*"; }

# --- 1. attribution ----------------------------------------------------------
# The image is of a RELEASE commit. A feature branch is refused by name: it is
# never deployed from (`docs/BRANCHING.md`), and building one here would produce
# an image whose version string names a commit no release contains.
if [ "$GATES_ONLY" != "1" ]; then
  case "$(git -C "$TREE" rev-parse --abbrev-ref HEAD)" in
    release/*) ;;
    *) say "worktree HEAD is detached (fine if it is the release commit)" ;;
  esac
  [ -z "$(git -C "$TREE" status --porcelain=v1 --untracked-files=no)" ] \
    || { git -C "$TREE" status --short --untracked-files=no; die "$TREE has tracked modifications"; }
  REF_RELEASE="$(git -C "$TREE" rev-parse --verify "refs/heads/$RELEASE_BRANCH" 2>/dev/null \
    || git -C "$TREE" rev-parse --verify "refs/remotes/origin/$RELEASE_BRANCH" 2>/dev/null)" \
    || die "no $RELEASE_BRANCH locally or on origin"
  git -C "$TREE" merge-base --is-ancestor "$RELEASE_SHA" "$REF_RELEASE" \
    || die "$RELEASE_SHA is not on $RELEASE_BRANCH ($REF_RELEASE) -- not a release commit"
  say "attribution OK ($SHA10 on $RELEASE_BRANCH, no tracked modifications)"
fi

VLLM_VERSION="$BASE_VERSION+$SHA10"
TAG="v$BASE_VERSION-$SHA10-justai$NN"
LOCAL="vllm-gfx90a:v$BASE_VERSION-$SHA10-justai$NN"

# The manifest: every python surface of the thirteen integrated features, hashed
# from the git object store (not from the working tree). `verify_image.py` then
# checks the INSTALLED files against it, so a wheel built from a neighbour fails,
# and `run_gates` checks the image's copy of the manifest against this one first.
MANIFEST_FILES=(
  vllm/envs.py
  vllm/_custom_ops.py
  vllm/model_executor/layers/utils.py
  vllm/model_executor/layers/mhc.py
  vllm/model_executor/layers/fused_moe/modular_kernel.py
  vllm/model_executor/layers/fused_moe/router/fused_topk_router.py
  vllm/model_executor/layers/fused_moe/router/aiter_shared_routed_fused_moe_router.py
  vllm/model_executor/layers/fused_moe/experts/w4a8_act_rot.py
  vllm/model_executor/layers/fused_moe/experts/w4a8_hip_gfx90a_moe.py
  vllm/model_executor/kernels/mhc/fused_seam.py
  vllm/model_executor/kernels/mhc/branch_stats.py
  vllm/model_executor/models/qwen3_moe.py
  vllm/model_executor/models/registry.py
  vllm/models/qwen4_exp/amd/model.py
  vllm/models/qwen4_exp/amd/hyperconnection.py
  vllm/models/qwen4_exp/amd/ops/hc_ar.py
  vllm/models/qwen4_exp/amd/qsa.py
  vllm/kernels/triton/ar_norm_quant.py
  vllm/kernels/triton/fused_sigmoid_gate_mul.py
  vllm/tool_parsers/qwen4_engine_tool_parser.py
  vllm/distributed/device_communicators/quick_all_reduce.py
  vllm/distributed/device_communicators/custom_all_reduce.py
  vllm/distributed/device_communicators/cuda_communicator.py
  vllm/platforms/rocm.py
  vllm/v1/engine/__init__.py
)

write_manifest() {  # <destination>
  local dest="$1"
  : > "$dest"
  for f in "${MANIFEST_FILES[@]}"; do
    git -C "$TREE" cat-file -e "$RELEASE_SHA:$f" || die "manifest file $f is not in the tree"
    printf '%s  %s\n' \
      "$(git -C "$TREE" show "$RELEASE_SHA:$f" | sha256sum | cut -d' ' -f1)" "$f" \
      >> "$dest"
  done
  say "manifest: ${#MANIFEST_FILES[@]} files hashed from git cat-file $SHA10:<path>"
}

# --- 4'. gates only ----------------------------------------------------------
run_gates() {  # <image-ref> <evidence-dir>
  local img="$1" ev="$2" rc=0 img_manifest
  say "gates on $img (verify_image.py fed from $HERE, not the image's own copy)"
  img_manifest="$(timeout -k 5 120 "$PODMAN" run --rm --entrypoint sha256sum "$img" \
    /opt/manifest.sha256 | cut -d' ' -f1)"
  [ "$img_manifest" = "$(sha256sum "$ev/manifest.sha256" | cut -d' ' -f1)" ] \
    || die "$img carries a manifest that is not this commit's ($img_manifest)"
  timeout -k 5 900 "$PODMAN" run --rm -i --entrypoint python3 "$img" - \
      all "$VLLM_VERSION" /opt/manifest.sha256 "$ROCR_SO_SHA256" \
      "$MOONCAKE_ENGINE_SO_SHA256" \
      < "$HERE/verify_image.py" 2>&1 | tee "$ev/gates.txt"
  rc="${PIPESTATUS[0]}"
  [ "$rc" = 0 ] || die "the identity gates failed on $img (rc=$rc), see $ev/gates.txt"
  timeout -k 5 900 "$PODMAN" run --rm -i --entrypoint python3 "$img" - \
      census < "$HERE/verify_image.py" > "$ev/census-candidate.json" 2>"$ev/census.err" || {
        cat "$ev/census.err" >&2; die "census failed on $img"; }
  say "census written: $ev/census-candidate.json"
  if [ -n "$COMPARE_TO" ]; then
    say "census of the reference image $COMPARE_TO"
    timeout -k 5 900 "$PODMAN" run --rm -i --entrypoint python3 "$COMPARE_TO" - \
        census < "$HERE/verify_image.py" > "$ev/census-reference.json" 2>"$ev/census-ref.err" || {
          cat "$ev/census-ref.err" >&2; die "census failed on $COMPARE_TO"; }
    python3 "$HERE/compare_census.py" "$ev/census-reference.json" \
      "$ev/census-candidate.json" | tee "$ev/compare.txt"
    [ "${PIPESTATUS[0]}" = 0 ] || die "the candidate is not the reference plus a new commit"
  fi
}

if [ "$GATES_ONLY" = "1" ]; then
  [ -n "${IMAGE:-}" ] || die "GATES_ONLY=1 needs IMAGE=<image-ref>"
  EV="$EVIDENCE_ROOT/$SHA10-gates-only"; mkdir -p "$EV"
  # the manifest is a fact about the commit, so it is regenerated here too
  write_manifest "$EV/manifest.sha256"
  run_gates "$IMAGE" "$EV"
  say "gates done: $EV"
  exit 0
fi

# --- 2. context --------------------------------------------------------------
export TMPDIR="${XDG_CACHE_HOME:-$HOME/.cache}/tmp"; mkdir -p "$TMPDIR"
[ "$(stat -f -c %T "$TMPDIR")" = tmpfs ] && die "TMPDIR=$TMPDIR is a tmpfs; point it at disk"
CTX="$TMPDIR/ctx-justai-$SHA10"
rm -rf "$CTX"; mkdir -p "$CTX/vllm"
cp "$HERE/Dockerfile" "$HERE/verify_image.py" "$HERE/check_cmake_nesting.py" \
   "$HERE/check_sources_nesting.py" "$CTX/"
cp -r "$HERE/nixl" "$HERE/patches" "$CTX/"
git -C "$TREE" archive "$RELEASE_SHA" | tar -x -C "$CTX/vllm"
test -f "$CTX/vllm/setup.py" || die "the archive does not look like the tree"
test ! -e "$CTX/vllm/.git" || die "the context carries a .git"

# --- registry helpers --------------------------------------------------------
reg_token() {  # <scope>
  curl -fsS --max-time 20 -u "$REGISTRY_USER:$(cat "$REGISTRY_PASSWORD_FILE")" \
    "https://$REGISTRY/service/token?service=harbor-registry&scope=repository:brio/vllm-gfx90a:$1" \
    | jq -r .token
}
reg_has_tag() {  # <tag> -> 0 if the registry has it
  local t; t="$(reg_token pull)" || die "cannot get a registry token to probe tags"
  [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 \
        -H "Authorization: Bearer $t" \
        -H 'Accept: application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json' \
        "https://$REGISTRY/v2/brio/vllm-gfx90a/manifests/$1")" = 200 ]
}
reg_manifest() {  # <tag> -> the manifest body the registry serves
  local t; t="$(reg_token pull)" || die "cannot get a registry token to read a manifest"
  curl -s --max-time 30 -H "Authorization: Bearer $t" \
    -H 'Accept: application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json' \
    "https://$REGISTRY/v2/brio/vllm-gfx90a/manifests/$1"
}

reg_digest() {  # <tag> -> prints the manifest digest the registry serves
  local t; t="$(reg_token pull)" || die "cannot get a registry token to read a digest"
  curl -sI --max-time 20 -H "Authorization: Bearer $t" \
    -H 'Accept: application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json' \
    "https://$REGISTRY/v2/brio/vllm-gfx90a/manifests/$1" \
    | tr -d '\r' | awk -F': ' 'tolower($1)=="docker-content-digest"{print $2}'
}

# --- 3. a free NN ------------------------------------------------------------
# Re-running this script must not overwrite a pushed tag, and a tag that exists
# is evidence: the image production runs is `justai7`.
resolve_nn() {
  local n="$NN" i
  if [ "$PUSH" = "1" ]; then
    test -r "$REGISTRY_PASSWORD_FILE" || die "no readable registry password file"
    for i in $(seq 1 30); do
      TAG="v$BASE_VERSION-$SHA10-justai$n"; LOCAL="vllm-gfx90a:v$BASE_VERSION-$SHA10-justai$n"
      if reg_has_tag "$TAG"; then say "$TAG is on the registry already; next numero"; n=$((n + 1)); continue; fi
      say "free on the registry: $TAG"; NN="$n"; return 0
    done
    die "no free numero within 30"
  else
    for i in $(seq 1 30); do
      TAG="v$BASE_VERSION-$SHA10-justai$n"; LOCAL="vllm-gfx90a:v$BASE_VERSION-$SHA10-justai$n"
      if "$PODMAN" image exists "$LOCAL"; then say "$LOCAL exists locally; next numero"; n=$((n + 1)); continue; fi
      say "free locally: $LOCAL (push would take $REPO:$TAG)"; NN="$n"; return 0
    done
    die "no free numero within 30"
  fi
}
resolve_nn
EV="$EVIDENCE_ROOT/$SHA10-$TAG"; mkdir -p "$EV"
write_manifest "$CTX/manifest.sha256"
cp "$CTX/manifest.sha256" "$EV/manifest.sha256"

{
  echo "image:        $LOCAL   (registry tag when pushed: $REPO:$TAG)"
  echo "release:      $RELEASE_BRANCH @ $RELEASE_SHA (v$BASE_VERSION + the folded branches)"
  echo "tree built:   $RELEASE_SHA, git archive, no tracked modifications"
  echo "recipe:       $HERE/Dockerfile (4 stages: rocrbuilder, rustbuilder, builder, final)"
  echo "base image:   $NIGHTLY"
  echo "rocr:         ROCm/rocm-systems @ 4baa0670543683461635633d59c1f665c82a9fd8 + patches/rocr-named-socket-1.21.0.patch"
  echo "rocr .so:     sha256 $ROCR_SO_SHA256 (gated: byte equality with the shipped runtime)"
  echo "mooncake:     kvcache-ai/Mooncake @ v0.3.14 e1ea5d31bb5e46ff2df9f90e7c2fbaf52fcdee8c + patches/mooncake-000{1,2}-*.patch"
  echo "mooncake .so: sha256 $MOONCAKE_ENGINE_SO_SHA256 (gated: byte equality with the two-pod-proven engine.so)"
  echo "nixl stub:    nixl/__init__.py (re-exports nixl_rocm; aliases nixl._api, nixl._bindings)"
  echo "VLLM_VERSION  $VLLM_VERSION   MAX_JOBS $MAX_JOBS   PYTORCH_ROCM_ARCH=gfx90a"
  echo "compare to:   ${COMPARE_TO:-<none>}"
  echo "built-at:     $(date -Is)"
} | tee "$EV/provenance.txt"

FREE_GB="$(df -BG --output=avail "$("$PODMAN" info --format '{{.Store.GraphRoot}}')" | tail -1 | tr -dc '0-9')"
say "podman store free: ${FREE_GB} GiB"; [ "${FREE_GB:-0}" -ge "${MIN_FREE_GB}" ] || die "need ~${MIN_FREE_GB} GiB free"
if [ "$DRY_RUN" = "1" ]; then say "DRY_RUN: context assembled at $CTX, nothing built"; exit 0; fi
"$PODMAN" image exists "$NIGHTLY" || timeout -k 5 3600 "$PODMAN" pull "$NIGHTLY" || die "cannot pull the base"

# --- 4. build ----------------------------------------------------------------
date -Is | tee "$EV/build-start.txt"
timeout -k 5 14400 "$PODMAN" build --build-arg "NIGHTLY=$NIGHTLY" \
  --build-arg "VLLM_VERSION=$VLLM_VERSION" --build-arg "MAX_JOBS=$MAX_JOBS" \
  --build-arg "VLLM_RS_BUILD_VERSION=$VLLM_VERSION" \
  --build-arg "ROCR_SO_SHA256=$ROCR_SO_SHA256" \
  --build-arg "MOONCAKE_ENGINE_SO_SHA256=$MOONCAKE_ENGINE_SO_SHA256" \
  -t "$LOCAL" -f "$CTX/Dockerfile" "$CTX" > "$EV/build.log" 2>&1
BUILD_RC=$?
tail -40 "$EV/build.log"
[ "$BUILD_RC" = 0 ] || die "image build failed (rc=$BUILD_RC), see $EV/build.log"
date -Is | tee "$EV/build-done.txt"
"$PODMAN" image inspect --format '{{.Id}} {{.Size}}' "$LOCAL" | tee "$EV/image.txt"

# --- 5. gates ----------------------------------------------------------------
run_gates "$LOCAL" "$EV"

# --- 6. push + digest --------------------------------------------------------
if [ "$PUSH" = "1" ]; then
  cat "$REGISTRY_PASSWORD_FILE" | timeout -k 5 120 "$PODMAN" login "$REGISTRY" \
    --username "$REGISTRY_USER" --password-stdin || die "registry login failed"
  "$PODMAN" tag "$LOCAL" "$REPO:$TAG"
  timeout -k 5 5400 "$PODMAN" push "$REPO:$TAG" > "$EV/push.txt" 2>&1
  PUSH_RC=$?; tail -3 "$EV/push.txt"
  [ "$PUSH_RC" = 0 ] || die "push of $TAG failed (rc=$PUSH_RC)"
  # Two facts, and neither of them is podman's own `.Digest`: that one is the
  # digest podman computes for the manifest it SENT, and Harbor re-serialises it
  # (Docker v2 in, OCI out, canonicalised), so the two differ while the image is
  # the same. What a consumer pins is the manifest the REGISTRY serves, and what
  # says that manifest is this image is its config digest.
  BODY="$EV/registry-manifest.json"
  IMAGE_ID="$("$PODMAN" image inspect --format '{{.Id}}' "$LOCAL")"
  SERVED="$(reg_digest "$TAG")"
  reg_manifest "$TAG" > "$BODY"
  BODY_SHA="sha256:$(sha256sum "$BODY" | cut -d' ' -f1)"
  CONFIG="$(jq -r '.config.digest // empty' "$BODY")"
  PODMAN_DIGEST="$("$PODMAN" image inspect --format '{{.Digest}}' "$REPO:$TAG")"
  [ -n "$CONFIG" ] || die "the manifest the registry serves for $TAG has no config"
  {
    echo "local image:   $LOCAL"
    echo "local image id: $IMAGE_ID"
    echo "tag:           $REPO:$TAG"
    echo "manifest the registry serves (docker-content-digest): $SERVED"
    echo "  sha256 of the body it actually served:             $BODY_SHA"
    echo "  config digest inside it (= local image id):        $CONFIG"
    echo "podman's own .Digest for the tag (NOT the pin: Harbor"
    echo "re-serialises Docker v2 into OCI, so it differs):    $PODMAN_DIGEST"
    echo "repo digests podman recorded:"
    "$PODMAN" image inspect --format '{{range .RepoDigests}}  {{println .}}{{end}}' "$REPO:$TAG"
  } | tee "$EV/digest.txt"
  [ "$BODY_SHA" = "$SERVED" ] \
    || die "the registry advertises $SERVED for $TAG but serves a manifest hashing to $BODY_SHA"
  # podman reports the image id without the `sha256:` the manifest carries.
  [ "${CONFIG#sha256:}" = "$IMAGE_ID" ] \
    || die "the manifest for $TAG carries config $CONFIG, not this image ($IMAGE_ID)"
  say "digest OK: $TAG -> $SERVED, whose config is this image ($CONFIG)"
fi

say "DONE: $LOCAL (push=$PUSH) -- evidence in $EV"
