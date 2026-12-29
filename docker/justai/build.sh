#!/usr/bin/env bash
# build.sh -- build the `justai` release image from a checkout of the release.
#
# ONE command, from a vllm checkout at a commit of `release/v0.35.0+justai1`:
#
#     docker/justai/build.sh                     # build + the identity gates
#     PUSH=1 docker/justai/build.sh              # + push to Harbor and prove the digest
#     DRY_RUN=1 docker/justai/build.sh           # assemble the context, build nothing
#     docker/justai/build.sh research <id>        # traced experiment, never a release
#
# A release accepts no branch/sha/version override: its annotated release tag,
# origin/release/* and origin/justai/ci:branches.yaml decide all three.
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

MODE="${1:-release}"
[ "$MODE" = release ] || [ "$MODE" = candidate ] || [ "$MODE" = research ] || {
  echo "usage: $0 [release] | candidate | research <trace-id>" >&2; exit 2;
}
RELEASE_SHA="$(git -C "$TREE" rev-parse HEAD)"
SHA10="${RELEASE_SHA:0:10}"
NN="${NN:-8}"
PUSH="${PUSH:-0}"
DRY_RUN="${DRY_RUN:-0}"
MAX_JOBS="${MAX_JOBS:-8}"
PODMAN="${PODMAN:-podman}"
COMPARE_TO="${COMPARE_TO:-}"
NIGHTLY="${NIGHTLY:-docker.io/vllm/vllm-openai-rocm@sha256:9a3186ce74fc4fa5a71a2921312188826c0f66593c33d289f4c6de79616a3e93}"
ROCR_SO_SHA256="${ROCR_SO_SHA256:-78f24f5c97b9cd0e025ab98b040e076feef995bf5c2948b647218bfa047e9f9b}"
MOONCAKE_ENGINE_SO_SHA256="${MOONCAKE_ENGINE_SO_SHA256:-e521deac6db41ae530a3be980d0d0daeee8a02d47c5bd1b050c1e2a7b04a286e}"
REGISTRY="${REGISTRY:-y3992984.c1.gra9.container-registry.ovh.net}"
REGISTRY_USER="${REGISTRY_USER:-robot\$aragorn}"
REGISTRY_PASSWORD_FILE="${REGISTRY_PASSWORD_FILE:-$HOME/Programing/Pro/aragorn/helmfile/secrets/ovh-registry-password.txt}"
EVIDENCE_ROOT="${EVIDENCE_ROOT:-$HOME/.local/share/justai-image-evidence}"
# 120 GiB is the cold-build floor (base image, ROCm, torch and the vLLM
# builder layer all new); a rebuild that reuses those layers only adds the
# recompiled builder layer, so a busy workstation can pass a smaller floor.
MIN_FREE_GB="${MIN_FREE_GB:-120}"
CI_REF=origin/justai/ci
ATTESTATION_TYPE=https://justai.co/attestation/vllm-image/v1

if [ "$MODE" = release ]; then
  IMAGE_NAME=vllm-gfx90a
  REPO="$REGISTRY/brio/vllm-gfx90a"
  EXPECTED_WORKFLOW="aviallon/vllm/.github/workflows/release-image.yml@refs/heads/justai/ci"
elif [ "$MODE" = candidate ]; then
  IMAGE_NAME=vllm-gfx90a-candidate
  REPO="$REGISTRY/brio/vllm-gfx90a-candidate"
  EXPECTED_WORKFLOW="aviallon/vllm/.github/workflows/candidate-image.yml@refs/heads/justai/ci"
else
  RESEARCH_ID="${2:-}"
  [[ "$RESEARCH_ID" =~ ^[a-z0-9][a-z0-9-]{1,39}$ ]] || {
    echo "FATAL: research needs a trace id of 2..40 lowercase alnum/dash characters" >&2; exit 2;
  }
  IMAGE_NAME=vllm-gfx90a-research
  REPO="$REGISTRY/brio/vllm-gfx90a-research"
  EXPECTED_WORKFLOW="aviallon/vllm/.github/workflows/research-image.yml@refs/heads/justai/ci"
fi

die() { echo "FATAL: $*" >&2; exit 1; }
say() { echo "# $*"; }

# --- 1. attribution ----------------------------------------------------------
export TMPDIR="${XDG_CACHE_HOME:-$HOME/.cache}/tmp"; mkdir -p "$TMPDIR"
[ "$(stat -f -c %T "$TMPDIR")" = tmpfs ] && die "TMPDIR=$TMPDIR is a tmpfs; point it at disk"
[ -z "$(git -C "$TREE" status --porcelain=v1 --untracked-files=no)" ] \
  || { git -C "$TREE" status --short --untracked-files=no; die "$TREE has tracked modifications"; }

run_ci_python() {
  if python3 -c 'import yaml' >/dev/null 2>&1; then
    python3 "$@"
  elif command -v uv >/dev/null 2>&1; then
    uv run --quiet --no-project --with pyyaml python3 "$@"
  elif command -v nix >/dev/null 2>&1; then
    nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in [ (p.python3.withPackages (ps: [ ps.pyyaml ])) ]' -c python3 "$@"
  else
    die "release provenance needs PyYAML through python3, uv, or nix"
  fi
}

CI_HOME="$TMPDIR/release-ci-$SHA10"
PROVENANCE="$TMPDIR/provenance-$MODE-$SHA10"
rm -rf "$CI_HOME" "$PROVENANCE"
mkdir -p "$CI_HOME" "$PROVENANCE"
git -C "$TREE" rev-parse --verify "$CI_REF^{commit}" >/dev/null \
  || die "$CI_REF is required; fetch the CI overlay, not a feature branch"
git -C "$TREE" archive "$CI_REF" branches.yaml scripts | tar -x -C "$CI_HOME"

if [ "$MODE" = release ]; then
  mapfile -t RELEASE_TAGS < <(git -C "$TREE" tag --points-at "$RELEASE_SHA" --list 'v*+justai*.*')
  [ "${#RELEASE_TAGS[@]}" = 1 ] \
    || die "release HEAD needs exactly one annotated vX.Y.Z+justaiN.Y tag; found: ${RELEASE_TAGS[*]:-<none>}"
  RELEASE_TAG="${RELEASE_TAGS[0]}"
  run_ci_python "$CI_HOME/scripts/release_guard.py" provenance \
    --manifest "$CI_HOME/branches.yaml" --repo "$TREE" \
    --release-tag "$RELEASE_TAG" --online --output "$PROVENANCE" \
    || die "release attribution failed for $RELEASE_TAG"
  if [[ "$RELEASE_TAG" =~ ^(v[0-9]+\.[0-9]+\.[0-9]+)\+justai([1-9][0-9]*)\.[0-9]+$ ]]; then
    BASE_VERSION="${BASH_REMATCH[1]#v}"
    RELEASE_BRANCH="release/${BASH_REMATCH[1]}+justai${BASH_REMATCH[2]}"
  else
    die "$RELEASE_TAG is not a vX.Y.Z+justaiN.Y release tag"
  fi
  VLLM_VERSION="$BASE_VERSION+$SHA10"
  TAG="v$BASE_VERSION-$SHA10-justai$NN"
  LOCAL="vllm-gfx90a:$TAG"
  PREDICATE="$PROVENANCE/release-predicate.json"
  say "release attribution OK ($RELEASE_TAG -> $RELEASE_BRANCH@$SHA10)"
elif [ "$MODE" = candidate ]; then
  run_ci_python "$CI_HOME/scripts/release_guard.py" candidate \
    --manifest "$CI_HOME/branches.yaml" --repo "$TREE" \
    --head "$RELEASE_SHA" --online --output "$PROVENANCE" \
    || die "candidate attribution failed: HEAD is not the official release tip"
  RELEASE_BRANCH="$(jq -r .releaseBranch "$PROVENANCE/candidate-predicate.json")"
  if [[ "$RELEASE_BRANCH" =~ ^release/(v[0-9]+\.[0-9]+\.[0-9]+)\+justai[1-9][0-9]*$ ]]; then
    BASE_VERSION="${BASH_REMATCH[1]#v}"
  else
    die "$RELEASE_BRANCH is not a release/vX.Y.Z+justaiN branch"
  fi
  VLLM_VERSION="$BASE_VERSION+$SHA10.candidate"
  TAG="v$BASE_VERSION-candidate-$SHA10-justai$NN"
  LOCAL="$IMAGE_NAME:$TAG"
  PREDICATE="$PROVENANCE/candidate-predicate.json"
  say "candidate attribution OK ($RELEASE_BRANCH@$SHA10, repository $REPO)"
else
  run_ci_python "$CI_HOME/scripts/release_guard.py" tree \
    --repo "$TREE" --commit "$RELEASE_SHA" --output "$PROVENANCE" \
    || die "cannot hash the research source tree"
  BASE_TAG="$(git -C "$TREE" tag --merged "$RELEASE_SHA" --list 'v*' \
    | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sort -V | tail -1)"
  [ -n "$BASE_TAG" ] || die "research HEAD has no upstream vX.Y.Z ancestor"
  BASE_VERSION="${BASE_TAG#v}"
  RELEASE_BRANCH="$(git -C "$TREE" rev-parse --abbrev-ref HEAD)"
  RESEARCH_VERSION_ID="${RESEARCH_ID//-/.}"
  VLLM_VERSION="$BASE_VERSION+$SHA10.research.$RESEARCH_VERSION_ID"
  TAG="v$BASE_VERSION-research-$RESEARCH_ID-$SHA10-justai$NN"
  LOCAL="vllm-gfx90a-research:$TAG"
  jq '. + {imageClass:"research", researchId:$id, sourceBranch:$branch}' \
    --arg id "$RESEARCH_ID" --arg branch "$RELEASE_BRANCH" \
    "$PROVENANCE/tree-predicate.json" > "$PROVENANCE/research-predicate.json"
  PREDICATE="$PROVENANCE/research-predicate.json"
  say "research attribution OK ($RESEARCH_ID -> $RELEASE_BRANCH@$SHA10, repository $REPO)"
fi

if [ "$PUSH" = 1 ]; then
  command -v cosign >/dev/null 2>&1 \
    || die "push requires cosign keyless attestation; install it through the tool environment"
  [ "${GITHUB_ACTIONS:-}" = true ] && [ "${GITHUB_WORKFLOW_REF:-}" = "$EXPECTED_WORKFLOW" ] \
    || die "push is restricted to $EXPECTED_WORKFLOW; local/manual pushes are not releases"
  if [ "$MODE" = release ]; then
    for gate in NUMERIC CENSUS DEGENERACY AIPERF; do
      var="GATE_${gate}_SHA256"
      [[ "${!var-}" =~ ^[0-9a-f]{64}$ ]] \
        || die "$var must carry the release evidence digest, supplied by the protected workflow"
    done
    [[ "${CANDIDATE_DIGEST:-}" =~ ^sha256:[0-9a-f]{64}$ ]] \
      || die "CANDIDATE_DIGEST must pin the measured candidate image"
    [ "${CANDIDATE_COMMIT:-}" = "$RELEASE_SHA" ] \
      || die "CANDIDATE_COMMIT must equal release HEAD ($RELEASE_SHA), evidence from another tree is refused"
    [ "$CANDIDATE_DIGEST" = "$(jq -r .candidateDigest "$PREDICATE")" ] \
      || die "CANDIDATE_DIGEST differs from the annotated tag's Justai-Candidate-Digest"
    [[ "${CANDIDATE_CONFIG_DIGEST:-}" =~ ^sha256:[0-9a-f]{64}$ ]] \
      || die "CANDIDATE_CONFIG_DIGEST must pin the candidate's image config"
    [ "$CANDIDATE_CONFIG_DIGEST" = "$(jq -r .candidateConfigDigest "$PREDICATE")" ] \
      || die "CANDIDATE_CONFIG_DIGEST differs from the annotated tag's Justai-Candidate-Config-Digest"
    [ "$CANDIDATE_COMMIT" = "$(jq -r .candidateCommit "$PREDICATE")" ] \
      || die "CANDIDATE_COMMIT differs from the annotated tag's Justai-Candidate-Commit"
    for gate in NUMERIC CENSUS DEGENERACY AIPERF; do
      var="GATE_${gate}_SHA256"
      expected="$(jq -r ".releaseGates.${gate,,}" "$PREDICATE")"
      [ "${!var-}" = "$expected" ] \
        || die "$var differs from the annotated tag's Justai-Gate-${gate,,}"
    done
  fi
fi

# The full source manifest covers every git blob; the installed manifest covers
# every tracked vllm/*.py file. The release predicate is produced by the CI
# combinator's own guard, not by a hand-maintained subset on the branch built.
write_manifest() {  # <destination>
  cp "$PROVENANCE/manifest.sha256" "$1"
  say "manifest: $(wc -l < "$1") installed Python files; full source: $(wc -l < "$PROVENANCE/source-manifest.sha256") blobs"
}

# --- 2. gates ----------------------------------------------------------------
run_gates() {  # <image-ref> <evidence-dir>
  local img="$1" ev="$2" rc=0 img_manifest img_source
  say "gates on $img (verify_image.py fed from $HERE, not the image's own copy)"
  img_manifest="$(timeout -k 5 120 "$PODMAN" run --rm --entrypoint sha256sum "$img" \
    /opt/manifest.sha256 | cut -d' ' -f1)"
  [ "$img_manifest" = "$(sha256sum "$ev/manifest.sha256" | cut -d' ' -f1)" ] \
    || die "$img carries a manifest that is not this commit's ($img_manifest)"
  img_source="$(timeout -k 5 120 "$PODMAN" run --rm --entrypoint sha256sum "$img" \
    /opt/source-manifest.sha256 | cut -d' ' -f1)"
  [ "$img_source" = "$(sha256sum "$ev/source-manifest.sha256" | cut -d' ' -f1)" ] \
    || die "$img carries a full-source manifest that is not this commit's ($img_source)"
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

# --- 3. context --------------------------------------------------------------
CTX="$TMPDIR/ctx-justai-$SHA10"
rm -rf "$CTX"; mkdir -p "$CTX/vllm"
cp "$HERE/Dockerfile" "$HERE/verify_image.py" "$HERE/check_cmake_nesting.py" \
   "$HERE/check_sources_nesting.py" "$CTX/"
cp -r "$HERE/nixl" "$HERE/patches" "$CTX/"
git -C "$TREE" archive "$RELEASE_SHA" | tar -x -C "$CTX/vllm"
test -f "$CTX/vllm/setup.py" || die "the archive does not look like the tree"
test ! -e "$CTX/vllm/.git" || die "the context carries a .git"

# --- registry helpers --------------------------------------------------------
REPO_PATH="${REPO#"$REGISTRY"/}"

reg_token() {  # <scope>
  curl -fsS --max-time 20 -u "$REGISTRY_USER:$(cat "$REGISTRY_PASSWORD_FILE")" \
    "https://$REGISTRY/service/token?service=harbor-registry&scope=repository:$REPO_PATH:$1" \
    | jq -r .token
}
reg_has_tag() {  # <tag> -> 0 if the registry has it
  local t; t="$(reg_token pull)" || die "cannot get a registry token to probe tags"
  [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 \
        -H "Authorization: Bearer $t" \
        -H 'Accept: application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json' \
        "https://$REGISTRY/v2/$REPO_PATH/manifests/$1")" = 200 ]
}
reg_manifest() {  # <tag> -> the manifest body the registry serves
  local t; t="$(reg_token pull)" || die "cannot get a registry token to read a manifest"
  curl -s --max-time 30 -H "Authorization: Bearer $t" \
    -H 'Accept: application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json' \
    "https://$REGISTRY/v2/$REPO_PATH/manifests/$1"
}

reg_digest() {  # <tag> -> prints the manifest digest the registry serves
  local t; t="$(reg_token pull)" || die "cannot get a registry token to read a digest"
  curl -sI --max-time 20 -H "Authorization: Bearer $t" \
    -H 'Accept: application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json' \
    "https://$REGISTRY/v2/$REPO_PATH/manifests/$1" \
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
      case "$MODE" in
        release) TAG="v$BASE_VERSION-$SHA10-justai$n" ;;
        candidate) TAG="v$BASE_VERSION-candidate-$SHA10-justai$n" ;;
        research) TAG="v$BASE_VERSION-research-$RESEARCH_ID-$SHA10-justai$n" ;;
      esac
      LOCAL="$IMAGE_NAME:$TAG"
      if reg_has_tag "$TAG"; then say "$TAG is on the registry already; next numero"; n=$((n + 1)); continue; fi
      say "free on the registry: $TAG"; NN="$n"; return 0
    done
    die "no free numero within 30"
  else
    for i in $(seq 1 30); do
      case "$MODE" in
        release) TAG="v$BASE_VERSION-$SHA10-justai$n" ;;
        candidate) TAG="v$BASE_VERSION-candidate-$SHA10-justai$n" ;;
        research) TAG="v$BASE_VERSION-research-$RESEARCH_ID-$SHA10-justai$n" ;;
      esac
      LOCAL="$IMAGE_NAME:$TAG"
      if "$PODMAN" image exists "$LOCAL"; then say "$LOCAL exists locally; next numero"; n=$((n + 1)); continue; fi
      say "free locally: $LOCAL (push would take $REPO:$TAG)"; NN="$n"; return 0
    done
    die "no free numero within 30"
  fi
}
resolve_nn
EV="$EVIDENCE_ROOT/$SHA10-$TAG"; mkdir -p "$EV"
write_manifest "$CTX/manifest.sha256"
cp "$PROVENANCE/source-manifest.sha256" "$CTX/source-manifest.sha256"
cp "$CTX/manifest.sha256" "$EV/manifest.sha256"
cp "$CTX/source-manifest.sha256" "$EV/source-manifest.sha256"
cp "$PREDICATE" "$EV/predicate-input.json"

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
  if [ "$MODE" = release ]; then
    [ "$CONFIG" = "$CANDIDATE_CONFIG_DIGEST" ] \
      || die "release image config $CONFIG differs from candidate config $CANDIDATE_CONFIG_DIGEST; a rebuild cannot inherit its evidence"
  fi

  FINAL_PREDICATE="$EV/attestation-predicate.json"
  if [ "$MODE" = release ]; then
    GATE_JSON="$(jq -n \
      --arg numeric "$GATE_NUMERIC_SHA256" --arg census "$GATE_CENSUS_SHA256" \
      --arg degeneracy "$GATE_DEGENERACY_SHA256" --arg aiperf "$GATE_AIPERF_SHA256" \
      '{numeric:$numeric,census:$census,degeneracy:$degeneracy,aiperf:$aiperf}')"
  else
    GATE_JSON=null
  fi
  jq '. + {
        releaseGates: $gates,
        candidateDigest: $candidateDigest,
        candidateCommit: $candidateCommit,
        imageRepository: $repo,
        imageTag: $tag,
        imageDigest: $digest,
        imageConfigDigest: $imageConfig,
        baseImage: $base,
        rocrSoSha256: $rocr,
        mooncakeEngineSoSha256: $mooncake,
        identityGates: "pass",
        sourceArchive: "git archive " + .releaseCommit // .sourceCommit
      }' \
    --arg repo "$REPO" --arg tag "$TAG" --arg digest "$SERVED" \
    --arg base "$NIGHTLY" --arg rocr "$ROCR_SO_SHA256" \
    --arg mooncake "$MOONCAKE_ENGINE_SO_SHA256" \
    --argjson gates "$GATE_JSON" \
    --arg candidateDigest "${CANDIDATE_DIGEST:-}" \
    --arg candidateCommit "${CANDIDATE_COMMIT:-}" \
    --arg imageConfig "$CONFIG" \
    "$PREDICATE" > "$FINAL_PREDICATE"
  COSIGN_EXPERIMENTAL=1 timeout -k 5 300 cosign attest --yes \
    --predicate "$FINAL_PREDICATE" --type "$ATTESTATION_TYPE" \
    "$REPO@$SERVED" > "$EV/attestation.txt" 2>&1 \
    || { cat "$EV/attestation.txt" >&2; die "keyless attestation failed for $REPO@$SERVED"; }
  say "attestation OK: $ATTESTATION_TYPE on $REPO@$SERVED"
fi

say "DONE: $LOCAL (push=$PUSH) -- evidence in $EV"
