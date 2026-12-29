#!/usr/bin/env bash
# Shared by release-image.yml and research-image.yml; the caller supplies no
# source branch override. The build script remains the final attribution gate.
set -euo pipefail

MODE="${1:?usage: ci_image_build.sh release|research}"
INPUT="${RELEASE_INPUT:?missing tag/commit input}"
PASSWORD_FILE="$RUNNER_TEMP/ovh-registry-password"
umask 077
printf '%s' "${REGISTRY_PASSWORD:?missing OVH registry password}" > "$PASSWORD_FILE"
export REGISTRY_PASSWORD_FILE="$PASSWORD_FILE"
export PUSH=1

case "$MODE" in
  release)
    [[ "$INPUT" =~ ^v[0-9]+\.[0-9]+\.[0-9]+\+justai[1-9][0-9]*\.[0-9]+$ ]] || {
      echo "FATAL: release input must be vX.Y.Z+justaiN.Y" >&2; exit 2;
    }
    for gate in NUMERIC CENSUS DEGENERACY AIPERF; do
      var="GATE_${gate}_SHA256"
      [[ "${!var-}" =~ ^[0-9a-f]{64}$ ]] || {
        echo "FATAL: $var must be the 64-hex evidence digest; the workflow never invents it" >&2
        exit 2
      }
    done
    git switch --detach "$INPUT"
    git show origin/justai/ci:scripts/promote_release.sh > "$RUNNER_TEMP/promote_release.sh"
    bash "$RUNNER_TEMP/promote_release.sh"
    ;;
  candidate)
    [[ "$INPUT" =~ ^release/v[0-9]+\.[0-9]+\.[0-9]+\+justai[1-9][0-9]*$ ]] || {
      echo "FATAL: candidate input must be release/vX.Y.Z+justaiN" >&2; exit 2;
    }
    git fetch --no-tags origin "+refs/heads/$INPUT:refs/remotes/origin/$INPUT"
    git switch --detach "origin/$INPUT"
    bash docker/justai/build.sh candidate
    ;;
  research)
    [[ "$INPUT" =~ ^[0-9a-f]{40}$ ]] || {
      echo "FATAL: research input must be a full commit SHA" >&2; exit 2;
    }
    git cat-file -e "$INPUT^{commit}"
    git switch --detach "$INPUT"
    bash docker/justai/build.sh research "${RESEARCH_ID_INPUT:?missing research id}"
    ;;
  *)
    echo "FATAL: unknown image mode $MODE" >&2
    exit 2
    ;;
esac
