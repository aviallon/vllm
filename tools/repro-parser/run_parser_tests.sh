#!/usr/bin/env bash
# Run this worktree's parser tests inside the deployed qwen4 pod.
#
# The pod runs the exact image under test (its site-packages `vllm` is
# byte-identical to the image commit) and has pytest + torch, which the
# workstation does not. `VLLM_SRC` picks which vllm the tests import:
#   patch  -> /tmp/vllmpatch/vllm, a full copy with parser_engine.py replaced
#   image  -> the installed package, untouched
# This is a test run, not a deployment: nothing in the cluster changes.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
KC="${KUBECONFIG:-$HOME/.kube/aragorn-16443.yaml}"
NS=vllm
POD="${POD:-qwen4-35b-a3b-w4a8-kserve-7d96575bd4-z7bfm}"
VLLM_SRC="${VLLM_SRC:-patch}"
KUBECTL_TIMEOUT="${KUBECTL_TIMEOUT:-300}"
K() { timeout -k 5 "$KUBECTL_TIMEOUT" kubectl --kubeconfig "$KC" -n "$NS" "$@"; }

# 1. payload: the parser test tree, flattened into /tmp/t
rm -rf /tmp/parser-tests /tmp/parser-tests.tgz
mkdir -p /tmp/parser-tests/tests/parser
cp "$REPO/tests/__init__.py" /tmp/parser-tests/tests/__init__.py
: > /tmp/parser-tests/tests/parser/__init__.py
cp -a "$REPO/tests/parser/engine" /tmp/parser-tests/tests/parser/
for f in "$REPO"/tests/parser/*.py; do cp -a "$f" /tmp/parser-tests/tests/parser/; done
mkdir -p /tmp/parser-tests/src/engine /tmp/parser-tests/src
cp -a "$REPO/vllm/parser/engine/parser_engine.py" /tmp/parser-tests/src/engine/parser_engine.py
cp -a "$REPO/vllm/parser/abstract_parser.py" /tmp/parser-tests/src/abstract_parser.py
tar -czf /tmp/parser-tests.tgz -C /tmp/parser-tests .

# 2. push it, and refresh the patched vllm copy (created once, reused after)
K exec -i "$POD" -- sh -c '
  set -e
  if [ ! -d /tmp/vllmpatch/vllm ]; then
    mkdir -p /tmp/vllmpatch
    cp -a /usr/local/lib/python3.12/dist-packages/vllm /tmp/vllmpatch/vllm
    find /tmp/vllmpatch/vllm -name __pycache__ -prune -exec rm -rf {} +
    echo "patch tree created"
  fi
  rm -rf /tmp/t && mkdir -p /tmp/t
  tar -xz --no-same-owner -f - -C /tmp/t || true
  [ -d /tmp/t/tests ] || { echo "FATAL: payload extraction failed"; exit 1; }
  cp /tmp/t/src/engine/parser_engine.py /tmp/vllmpatch/vllm/parser/engine/parser_engine.py
  cp /tmp/t/src/abstract_parser.py /tmp/vllmpatch/vllm/parser/abstract_parser.py
' < /tmp/parser-tests.tgz

# 3. run
PYP=/tmp/t
if [ "$VLLM_SRC" = patch ]; then PYP=/tmp/vllmpatch:/tmp/t; fi
TARGET="${TARGET:-tests/parser/engine}"
K exec "$POD" -- sh -c "cd /tmp/t && PYTHONPATH=$PYP python3 -m pytest $TARGET $* -q -o addopts= -p no:cacheprovider"
