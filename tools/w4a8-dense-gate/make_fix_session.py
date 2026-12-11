#!/usr/bin/env python3
"""Generate the gpu-test-session TOML that validates the dispatcher fix.

Session `w4a8-dense-gate4`: proof that the one-line change in
vllm/model_executor/layers/utils.py is what it says it is (diff against the
image's own copy), an A/B of the decision per shape at n=1 in the same graph
protocol as the gate, the numerics of the swap on lm_head's real shape, and
the guard's own tests run against the patched tree inside the pod.

Usage: make_fix_session.py <out.toml>
"""

# ruff: noqa: TID251, B023, SIM115, B007, F841, E501, D403, SIM905, F541
# - the closures over loop variables are the point: every measured cell
#   builds its own captured graph, and the CSV writers live for the run.
# - the long lines are the printed tables, kept one row one line.

import base64
import hashlib
import os
import sys
from datetime import date

IMAGE = (
    "y3992984.c1.gra9.container-registry.ovh.net/brio/vllm-gfx90a:"
    "v0.31.1rc0-987685cbd8-justai124@sha256:"
    "1957b55fc0e9137c126e2b1d459fed3e6999f44aa7629f8176bcc9c4d8b7ab2b"
)

SCRIPT = """\
set -u
echo "=== toolchain ==="
python3 -c 'import torch; print("torch", torch.__version__)'
command -v pytest >/dev/null && echo "pytest present" || echo "pytest absent"
cd /work
base64 -d > utils_patched.py <<'B64EOF1'
__B64_UTILS__
B64EOF1
base64 -d > test_guard_patched.py <<'B64EOF2'
__B64_TEST__
B64EOF2
base64 -d > validate_dispatcher_fix.py <<'B64EOF3'
__B64_VALIDATE__
B64EOF3
SHIPPED=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/utils.py
echo "=== the patch, against the image's own copy ==="
sha256sum utils_patched.py $SHIPPED
cp $SHIPPED utils_shipped.py
diff -u utils_shipped.py utils_patched.py || true
echo "=== end diff ==="
echo
echo "=== A/B (shipped dispatcher vs the patched decision) + numerics ==="
timeout 1800 python3 validate_dispatcher_fix.py
echo "=== A/B rc=$? ==="
echo
echo "=== the guard's tests, A/B: stock image first, then the patched tree ==="
mkdir -p /work/tests/model_executor/layers
cp test_guard_patched.py /work/tests/model_executor/layers/test_lmhead_skinny_gemm_guard.py
if command -v pytest >/dev/null; then
  cd /work
  echo "--- BASELINE: stock image utils.py (patch NOT installed) ---"
  timeout 1800 python3 -m pytest -q -p no:randomly \\
    tests/model_executor/layers/test_lmhead_skinny_gemm_guard.py 2>&1 \\
    | tail -12
  echo "--- PATCHED: patch installed over the image's copy ---"
  cp utils_patched.py $SHIPPED
  python3 -c '
import hashlib
p = "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/utils.py"
src = open(p).read()
print("installed:", p, hashlib.sha256(src.encode()).hexdigest()[:16])
print("patched predicate present:", "weight.nbytes > _skinny_gemm_max_weight_bytes()" in src)
'
  timeout 1800 python3 -m pytest -q -p no:randomly \\
    tests/model_executor/layers/test_lmhead_skinny_gemm_guard.py 2>&1 \\
    | tail -12
  echo "=== pytest (patched) done ==="
else
  echo "pytest absent; running the two tests directly instead"
  cd /work && timeout 1800 python3 - <<'PYEOF'
import sys
sys.path.insert(0, "/work")
import types
import torch
import vllm.model_executor.layers.utils as vu
from vllm import _custom_ops as ops

class MP:
    # the one monkeypatch surface the helper needs
    def __init__(self): self.saved = []
    def context(self): return self
    def __enter__(self): return self
    def __exit__(self, *a):
        for mod, name, old in self.saved:
            setattr(mod, name, old)
        return False
    def setattr(self, mod, name, val):
        self.saved.append((mod, name, getattr(mod, name)))
        setattr(mod, name, val)

def dispatch_took(monkeypatch, fn_name, x, w):
    calls = 0
    orig = getattr(ops, fn_name)
    def spy(*a):
        nonlocal calls
        calls += 1
        return orig(*a)
    with monkeypatch.context() as m:
        m.setattr(ops, fn_name, spy)
        out = vu.rocm_unquantized_gemm_impl(x, w, None)
    return calls == 1, out

torch.manual_seed(0)
BIG, SMALL, ODD = (32320, 5120), (2048, 7168), (32321, 5120)
ok = True
for shape, n, want in ((BIG, 1, True), (SMALL, 1, False), (ODD, 1, False), (BIG, 4, False)):
    w = torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
    x = torch.randn(n, shape[1], dtype=torch.bfloat16, device="cuda")
    ref = torch.nn.functional.linear(x, w)
    took, out = dispatch_took(MP(), "LLMM1", x, w)
    close = torch.allclose(out, ref, rtol=2e-2, atol=2e-1)
    print(f"  shape={shape} n={n}: LLMM1 taken={took} (want {want}), "
          f"close={close}")
    ok = ok and took == want and close
print("DIRECT TESTS:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PYEOF
  echo "=== direct tests rc=$? ==="
fi
echo "=== artifacts ==="
ls -la /results 2>/dev/null || true
"""

DIAG = """\
set -u
cd /work
base64 -d > utils_patched.py <<'B64EOF1'
__B64_UTILS__
B64EOF1
base64 -d > test_guard_patched.py <<'B64EOF2'
__B64_TEST__
B64EOF2
SHIPPED=/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/utils.py
PYCACHE=$(dirname $SHIPPED)/__pycache__
cat > /work/pred.py <<'PYEOF'
import inspect
import torch
import vllm.model_executor.layers.utils as vu

src = inspect.getsource(vu)
print("  module file      :", vu.__file__)
print("  patched predicate:", "weight.nbytes > _skinny_gemm_max_weight_bytes()" in src)
code = vu.rocm_unquantized_gemm_impl.__code__
print("  code firstlineno :", code.co_firstlineno, " names:", len(code.co_names))
cap = vu._skinny_gemm_max_weight_bytes()
w = torch.zeros(32320, 5120, dtype=torch.bfloat16, device="cuda")
x = torch.zeros(1, 5120, dtype=torch.bfloat16, device="cuda")
n = x.numel() // x.size(-1)
m, k = w.shape
print(f"  cap={cap} weight={w.nbytes} over_cap={w.nbytes > cap} "
      f"m%4={m % 4} k={k} n={n} contig={w.is_contiguous()} "
      f"skinny_env={vu.envs.VLLM_ROCM_USE_SKINNY_GEMM}")
calls = {"n": 0}
orig = vu.ops.LLMM1
def spy(*a):
    calls["n"] += 1
    return orig(*a)
vu.ops.LLMM1 = spy
try:
    vu.rocm_unquantized_gemm_impl(x, w, None)
finally:
    vu.ops.LLMM1 = orig
print("  LLMM1 calls     :", calls["n"], "(want 1 with the patch, 0 without)")
PYEOF
echo "=== BASELINE (stock image) ==="
python3 /work/pred.py
echo "=== install the patch, drop the bytecode cache, re-check ==="
cp utils_patched.py $SHIPPED
rm -rf "$PYCACHE"
python3 /work/pred.py
echo "=== the three tests, patched ==="
mkdir -p /work/tests/model_executor/layers
cp test_guard_patched.py /work/tests/model_executor/layers/test_lmhead_skinny_gemm_guard.py
cd /work && timeout 1800 python3 -m pytest -q -p no:randomly \
  tests/model_executor/layers/test_lmhead_skinny_gemm_guard.py -k "llmm1 or n5_big or no_op" 2>&1 | tail -14
echo "=== gate rc=$? ==="
"""


def embed(raw: bytes) -> str:
    b64 = base64.b64encode(raw).decode()
    return "\n".join(b64[i : i + 76] for i in range(0, len(b64), 76))


def main() -> None:
    out = sys.argv[1]
    which = sys.argv[2] if len(sys.argv) > 2 else "fix"
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    utils = open(f"{here}/vllm/model_executor/layers/utils.py", "rb").read()
    test = open(
        f"{here}/tests/model_executor/layers/test_lmhead_skinny_gemm_guard.py", "rb"
    ).read()
    val = open(f"{here}/tools/w4a8-dense-gate/validate_dispatcher_fix.py", "rb").read()
    base = SCRIPT if which == "fix" else DIAG
    script = (
        base.replace("__B64_UTILS__", embed(utils))
        .replace("__B64_TEST__", embed(test))
        .replace("__B64_VALIDATE__", embed(val))
    )
    shas = {
        "utils": hashlib.sha256(utils).hexdigest()[:12],
        "test": hashlib.sha256(test).hexdigest()[:12],
        "validate": hashlib.sha256(val).hexdigest()[:12],
    }
    toml = f"""# gpu-test session — validation of the dense-gate dispatcher fix.
# Generated {date.today().isoformat()} by tools/w4a8-dense-gate/make_fix_session.py
# from vllm/model_executor/layers/utils.py (sha256 {shas["utils"]}...),
# tests/model_executor/layers/test_lmhead_skinny_gemm_guard.py
# (sha256 {shas["test"]}...) and validate_dispatcher_fix.py
# (sha256 {shas["validate"]}...). The pod installs the patched utils.py over
# its own copy to run the guard's tests against the real patch; the A/B runs
# first, against the unmodified image. Full log:
# /srv/gpu-test-sessions/gpu-test-<session>/session.log on aragorn.
owner = "aviallon"
gpus = 1
lock_clocks = true
image = "{IMAGE}"
active_deadline_seconds = 3600
ttl_seconds_after_finished = 86400

script = '''
{script}'''
"""
    with open(out, "w") as f:
        f.write(toml)
    print(f"wrote {out} ({len(toml)} bytes); shas {shas}")


if __name__ == "__main__":
    main()
