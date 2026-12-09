#!/usr/bin/env bash
# CPU-runnable verification for the gfx90a<->prep merge (gfx90a-qwen4-merge).
#
# Runs against the MERGED source tree, on the prep branch's built image (which
# supplies the compiled extensions and pinned deps). The merged pure-python
# sources are overlaid onto a throwaway copy of the installed package, and a
# pytest plugin stubs gfx90a device properties for the duration of vLLM's
# import-time platform resolution (a ROCm build reports cuda.is_available()
# with no device, and get_device_properties then raises).
#
# Phase 1: the W4A8 seam CPU suite (11 tests).
# Phase 2: the AITER topk dispatch tests, where this merge re-expressed the
#          campaign's gfx90a routing guard on upstream's new dispatch.
# Phase 3: mutation proof for that guard — remove it, phase 2 must go red.
#
# Usage: tools/merge-gfx90a/run_cpu_suites.sh [image]
set -euo pipefail

REPO=${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
IMAGE=${1:-localhost/vllm-gfx90a:engram-clean-c22e8f340d}
STUB_SRC=${STUB_SRC:-$HOME/.local/share/w4a8-integration-evidence/merge-05ebd35c43-ctx/stub_gfx90a_plugin.py}

if [[ ! -f $STUB_SRC ]]; then
	echo "stub plugin missing: $STUB_SRC" >&2
	exit 2
fi

podman run --rm \
	-v "$REPO/vllm:/merged/vllm:ro" \
	-v "$REPO/tests:/merged/tests:ro" \
	-v "$REPO/tools/merge-gfx90a:/merged/tools:ro" \
	-v "$STUB_SRC:/overlay/stub_gfx90a_plugin.py:ro" \
	--entrypoint bash "$IMAGE" -lc '
set -euo pipefail
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= TMPDIR=/var/tmp
SP=/usr/local/lib/python3.12/dist-packages

overlay() {
	rm -rf "${1:-/work}" && mkdir -p "${1:-/work}"
	cp -a "$SP/vllm" "${1:-/work}/vllm"
	(cd /merged/vllm && find . -name "*.py" -print0 \
		| tar --null -cf - -T -) | tar -xf - -C "${1:-/work}/vllm"
}
overlay /work
mkdir -p /work/tests/quantization /work/tests/model_executor
cp /merged/tests/quantization/test_w4a8_int8_gfx90a_seam.py /work/tests/quantization/
cp /merged/tests/model_executor/test_enabled_custom_ops.py \
	/work/tests/model_executor/

echo "=== source under test (must be /work/vllm, never /merged) ==="
PYTHONPATH=/work:/overlay python3 - <<PY
import stub_gfx90a_plugin  # noqa: F401  stubs device properties before vllm
import vllm
from vllm.model_executor.layers.fused_moe.oracle import w4a8_int8
print("  vllm:", vllm.__file__)
print("  seam oracle:", w4a8_int8.__file__)
PY

PYTEST="python3 -m pytest -p stub_gfx90a_plugin --noconftest --import-mode=importlib -p no:cacheprovider --no-header -q"
cd /work

echo
echo "=== PHASE 1: W4A8 seam CPU suite ==="
PYTHONPATH=/work:/overlay $PYTEST /work/tests/quantization/test_w4a8_int8_gfx90a_seam.py

echo
echo "=== PHASE 2: AITER topk dispatch (gfx90a guard re-expressed) ==="
PYTHONPATH=/work:/overlay $PYTEST /work/tests/model_executor/test_enabled_custom_ops.py -k topk

echo
echo "=== PHASE 3: mutation proof — the guard must be load-bearing ==="
overlay /mut
PYTHONPATH=/mut python3 - <<PY
import pathlib
p = pathlib.Path("/mut/vllm/model_executor/layers/fused_moe/router/fused_topk_router.py")
s = p.read_text()
guard = "        if on_gfx90a():\n            return vllm_topk_softmax\n"
assert guard in s, "guard absent: the mutation would be vacuous"
p.write_text(s.replace(guard, "", 1))
print("  guard removed from the mutated copy")
PY
# The mutated package must be the one that runs: `python -m` puts the cwd on
# sys.path, so stay out of /work and assert the mutation is live in the module
# the tests will import.
cd /var/tmp
PYTHONPATH=/mut:/overlay python3 - <<PY
import inspect
import stub_gfx90a_plugin  # noqa: F401
from vllm.model_executor.layers.fused_moe.router import fused_topk_router as m
exported = inspect.getsource(m.dispatch_topk_softmax_func)
assert "on_gfx90a()" not in exported, "mutation is NOT live in the imported module"
print("  mutated module imported from:", m.__file__)
print("  guard absent from its dispatch source: proven")
PY
if PYTHONPATH=/mut:/overlay python3 -m pytest -p stub_gfx90a_plugin \
	--noconftest --import-mode=importlib -p no:cacheprovider --no-header -q \
	/work/tests/model_executor/test_enabled_custom_ops.py -k topk >/var/tmp/mut.log 2>&1; then
	echo "  MUTATION SURVIVED — the guard is decoration, not a guard"
	tail -5 /var/tmp/mut.log
	exit 1
fi
echo "  mutation killed, as required:"
grep -E "^[0-9]+ failed" /var/tmp/mut.log | tail -1
echo
echo "ALL PHASES GREEN"
' 2>&1
