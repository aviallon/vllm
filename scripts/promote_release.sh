#!/usr/bin/env bash
# Promote the measured candidate digest; never rebuild an artifact for release.
set -euo pipefail

RELEASE_INPUT="${RELEASE_INPUT:?missing annotated release tag}"
CANDIDATE_DIGEST="${CANDIDATE_DIGEST:?missing candidate manifest digest}"
CANDIDATE_CONFIG_DIGEST="${CANDIDATE_CONFIG_DIGEST:?missing candidate config digest}"
CANDIDATE_COMMIT="${CANDIDATE_COMMIT:?missing candidate commit}"
REGISTRY="${REGISTRY:-y3992984.c1.gra9.container-registry.ovh.net}"
REGISTRY_USER="${REGISTRY_USER:-robot\$aragorn}"
CANDIDATE_REPO="$REGISTRY/brio/vllm-gfx90a-candidate"
RELEASE_REPO="$REGISTRY/brio/vllm-gfx90a"
ATTESTATION_TYPE=https://justai.co/attestation/vllm-image/v1
EVIDENCE_ROOT="${EVIDENCE_ROOT:-$HOME/.local/share/justai-image-evidence}"
EV="$EVIDENCE_ROOT/${CANDIDATE_COMMIT:0:10}-$RELEASE_INPUT-promotion"
mkdir -p "$EV"

fail() { echo "FATAL: $*" >&2; exit 1; }
# OCI tags forbid '+', which git release tags carry; keep the git tag intact
# in the predicate and publish under its dash-normalised OCI tag.
RELEASE_IMAGE_TAG="${RELEASE_INPUT//+/-}"
[[ "$RELEASE_IMAGE_TAG" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]] \
  || fail "release tag $RELEASE_INPUT cannot be mapped to a valid OCI tag"
run_ci_python() {
  if python3 -c 'import yaml' >/dev/null 2>&1; then
    python3 "$@"
  elif command -v uv >/dev/null 2>&1; then
    uv run --quiet --no-project --with pyyaml python3 "$@"
  else
    nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in [ (p.python3.withPackages (ps: [ ps.pyyaml ])) ]' -c python3 "$@"
  fi
}

CI_HOME="$RUNNER_TEMP/release-ci"
PROVENANCE="$RUNNER_TEMP/release-predicate"
rm -rf "$CI_HOME" "$PROVENANCE"
mkdir -p "$CI_HOME" "$PROVENANCE"
git archive origin/justai/ci branches.yaml scripts | tar -x -C "$CI_HOME"
run_ci_python "$CI_HOME/scripts/release_guard.py" provenance \
  --manifest "$CI_HOME/branches.yaml" --repo . \
  --release-tag "$RELEASE_INPUT" --online --output "$PROVENANCE" \
  || fail "annotated release evidence is invalid for $RELEASE_INPUT"

[ "$(git rev-parse "$RELEASE_INPUT^{}")" = "$CANDIDATE_COMMIT" ] \
  || fail "candidate commit differs from the release tag"
[ "$CANDIDATE_DIGEST" = "$(jq -r .candidateDigest "$PROVENANCE/release-predicate.json")" ] \
  || fail "candidate digest differs from the annotated tag"
[ "$CANDIDATE_CONFIG_DIGEST" = "$(jq -r .candidateConfigDigest "$PROVENANCE/release-predicate.json")" ] \
  || fail "candidate config digest differs from the annotated tag"
for gate in NUMERIC CENSUS DEGENERACY AIPERF; do
  var="GATE_${gate}_SHA256"
  [ "${!var-}" = "$(jq -r ".releaseGates.${gate,,}" "$PROVENANCE/release-predicate.json")" ] \
    || fail "$var differs from the annotated tag"
done

CANDIDATE_IMAGE="$CANDIDATE_REPO@$CANDIDATE_DIGEST"
CANDIDATE_URL="docker://$CANDIDATE_IMAGE"
COSIGN_EXPERIMENTAL=1 timeout -k 5 300 cosign verify-attestation \
  --type "$ATTESTATION_TYPE" \
  --certificate-identity "https://github.com/aviallon/vllm/.github/workflows/candidate-image.yml@refs/heads/justai/ci" \
  --certificate-oidc-issuer "https://token.actions.githubusercontent.com" \
  "$CANDIDATE_IMAGE" > "$EV/candidate-attestation.json" \
  || fail "candidate attestation is missing or invalid"
skopeo inspect --raw "$CANDIDATE_URL" > "$EV/source-manifest.json"
SOURCE_CONFIG="$(jq -r '.config.digest // empty' "$EV/source-manifest.json")"
[ "$SOURCE_CONFIG" = "$CANDIDATE_CONFIG_DIGEST" ] \
  || fail "registry candidate config $SOURCE_CONFIG differs from $CANDIDATE_CONFIG_DIGEST"

# OCI is pinned explicitly. Harbor may still reserialize the manifest; the
# source and target manifest digests are recorded, while the image config must
# remain byte-identical. The build is deliberately absent from this path.
timeout -k 5 120 skopeo login "$REGISTRY" --username "$REGISTRY_USER" \
  --password-stdin < "$REGISTRY_PASSWORD_FILE" \
  || fail "registry login failed"
timeout -k 5 5400 skopeo copy --all --format oci \
  "$CANDIDATE_URL" "docker://$RELEASE_REPO:$RELEASE_IMAGE_TAG" \
  > "$EV/skopeo-copy.txt" 2>&1 \
  || { cat "$EV/skopeo-copy.txt" >&2; fail "candidate digest copy failed"; }
skopeo inspect --raw "docker://$RELEASE_REPO:$RELEASE_IMAGE_TAG" > "$EV/target-manifest.json"
TARGET_DIGEST="$(skopeo inspect --format '{{.Digest}}' "docker://$RELEASE_REPO:$RELEASE_IMAGE_TAG")"
TARGET_CONFIG="$(jq -r '.config.digest // empty' "$EV/target-manifest.json")"
[ "$TARGET_CONFIG" = "$CANDIDATE_CONFIG_DIGEST" ] \
  || fail "release config $TARGET_CONFIG differs from candidate config $CANDIDATE_CONFIG_DIGEST"

jq '. + {
      imageRepository: $repo,
      imageTag: $tag,
      imageDigest: $targetDigest,
      imageConfigDigest: $targetConfig,
      identityGates: "pass"
    }' \
  --arg repo "$RELEASE_REPO" --arg tag "$RELEASE_IMAGE_TAG" \
  --arg targetDigest "$TARGET_DIGEST" --arg targetConfig "$TARGET_CONFIG" \
  "$PROVENANCE/release-predicate.json" > "$EV/attestation-predicate.json"
COSIGN_EXPERIMENTAL=1 timeout -k 5 300 cosign attest --yes \
  --predicate "$EV/attestation-predicate.json" --type "$ATTESTATION_TYPE" \
  "$RELEASE_REPO@$TARGET_DIGEST" > "$EV/attestation.txt" 2>&1 \
  || { cat "$EV/attestation.txt" >&2; fail "release attestation failed"; }

{
  echo "candidate: $CANDIDATE_IMAGE"
  echo "candidate config: $SOURCE_CONFIG"
  echo "release: $RELEASE_REPO:$RELEASE_IMAGE_TAG"
  echo "release manifest digest: $TARGET_DIGEST"
  echo "release config digest: $TARGET_CONFIG"
  echo "release commit: $CANDIDATE_COMMIT"
} | tee "$EV/promotion.txt"
