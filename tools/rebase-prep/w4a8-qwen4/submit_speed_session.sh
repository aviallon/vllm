#!/usr/bin/env bash
# Submit a gpu-test speed session WITH the /srv/models hostPath mount.
#
# The stock job-template.yaml has no checkpoint mount (kernel sessions used
# synthetic weights), so a checkpoint-loading session must be patched between
# render and apply — the same labelled adjustment the BF16 session qwen4-bf1-1
# used (tools/rebase-prep/w4a8-qwen4/patch_models_mount.py). The submit path of
# gpu-test-session.sh pipes render straight into kubectl, with no place to patch,
# so this wrapper does the three steps explicitly and keeps the rendered and
# patched manifests as evidence.
#
# Usage: submit_speed_session.sh <session.toml>
# A session name is used ONCE: this refuses an existing Job or an archived spec.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
# The session harness lives in the infra repo (it owns the Job template and the
# Kueue queue), not here; the path is overridable because it has moved once.
HARNESS="${GPU_TEST_SESSION_SH:-$HOME/Programing/Pro/aragorn/scripts/gpu-test-session.sh}"
# Where the rendered/patched manifests and the session spec are kept.
SESS="${QWEN4_SESS_DIR:-$REPO/tools/rebase-prep/evidence/qwen4-bf1-final}"
NS="microbench"
export KUBECONFIG="$HOME/.kube/aragorn-16443.yaml"

[ -n "${1:-}" ] || { echo "usage: $0 <session.toml>" >&2; exit 1; }
src="$1"
[ -f "$src" ] || { echo "no such session file: $src" >&2; exit 1; }
name="$(basename "$src" .toml)"
echo "$name" | grep -Eq '^[a-z0-9]([-a-z0-9]*[a-z0-9])?$' \
  || { echo "session name '$name' is not DNS-1123" >&2; exit 1; }

kubectl -n "$NS" get job "gpu-test-$name" >/dev/null 2>&1 \
  && { echo "job gpu-test-$name already exists — a session name is used once." >&2; exit 1; }
[ -e "$SESS/gpu-test-sessions/$name.toml" ] \
  && { echo "$SESS/gpu-test-sessions/$name.toml exists — name already used." >&2; exit 1; }

ev="$SESS"
mkdir -p "$ev/gpu-test-sessions"
[ -x "$HARNESS" ] || { echo "no session harness at $HARNESS" >&2; exit 1; }
"$HARNESS" render "$src" > "$ev/rendered-$name.yaml"
uv run --no-project --with pyyaml python "$HERE/patch_models_mount.py" < "$ev/rendered-$name.yaml" > "$ev/patched-$name.yaml"

grep -q "mountPath: /srv/models" "$ev/patched-$name.yaml" \
  || { echo "patch did not add the /srv/models mount" >&2; exit 1; }
echo "+ rendered $ev/rendered-$name.yaml"
echo "+ patched  $ev/patched-$name.yaml (adds read-only /srv/models)"

cp "$src" "$SESS/gpu-test-sessions/$name.toml"
kubectl apply -n "$NS" -f "$ev/patched-$name.yaml"
kubectl -n "$NS" get jobs | head -3
