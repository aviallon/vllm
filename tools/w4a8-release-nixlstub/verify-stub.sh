#!/usr/bin/env bash
# verify-stub.sh <base-image-ref> <stub-image-ref>
#
# Proves the stub image is the base image plus ONE python package, and that the
# module does what it exists for. Compares, between the two images:
#   * `vllm.__version__` (the engine's own identity string),
#   * the sha256 of every python surface the W4A8 release touches (the same
#     list the release's own identity gate uses),
#   * the interpreter's package set EXCLUDING `nixl`.
# Then it checks `import nixl`, `import nixl._api` and that `nixl.nixl_agent` IS
# `nixl_rocm.nixl_agent` (a re-export, not a copy that could drift).
set -uo pipefail
BASE="${1:?base image}"
STUB="${2:?stub image}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/evidence"; mkdir -p "$OUT"

PROBE='
import hashlib, importlib.metadata as m, json, os, sys
PKG = os.path.dirname(__import__("vllm").__file__)
FILES = ["envs.py","_custom_ops.py","kernels/triton/ar_norm_quant.py",
 "kernels/triton/fused_sigmoid_gate_mul.py","model_executor/layers/utils.py",
 "model_executor/layers/mhc.py","model_executor/kernels/mhc/fused_seam.py",
 "model_executor/models/qwen3_moe.py",
 "model_executor/layers/fused_moe/modular_kernel.py",
 "models/qwen4_exp/amd/model.py","models/qwen4_exp/amd/hyperconnection.py",
 "models/qwen4_exp/amd/ops/hc_ar.py","tool_parsers/qwen4_engine_tool_parser.py",
 "distributed/device_communicators/quick_all_reduce.py"]
out = {"vllm_version": m.version("vllm")}
for f in FILES:
    p = os.path.join(PKG, f)
    out[f] = hashlib.sha256(open(p,"rb").read()).hexdigest() if os.path.exists(p) else "ABSENT"
dists = sorted(d.metadata["Name"].lower() for d in m.distributions() if d.metadata["Name"])
out["dist_count"] = len(dists)
out["dist_hash"] = hashlib.sha256(("\n".join(dists)).encode()).hexdigest()
try:
    import nixl as N
    out["import_nixl"] = "OK " + N.__file__
    import nixl_rocm as R
    out["reexport_identity"] = (N.nixl_agent is R.nixl_agent)
except Exception as e:
    out["import_nixl"] = f"FAIL {type(e).__name__}: {e}"
print(json.dumps(out, indent=1))
'

podman run --rm --entrypoint python3 "$BASE" -c "$PROBE" > "$OUT/base.json" 2>/dev/null
podman run --rm --entrypoint python3 "$STUB" -c "$PROBE" > "$OUT/stub.json" 2>/dev/null
echo "=== base"; cat "$OUT/base.json"
echo "=== stub"; cat "$OUT/stub.json"

STATUS=0
python3 - "$OUT/base.json" "$OUT/stub.json" <<'PY' || STATUS=1
import json, sys
b = json.load(open(sys.argv[1])); s = json.load(open(sys.argv[2]))
diff = {k: (b.get(k), s.get(k)) for k in b if k in s and b.get(k) != s.get(k) and k not in ("import_nixl",)}
print("\n=== differences other than the stub:", diff or "NONE — same version, same python surfaces, same package set")
for k, v in diff.items():
    print("CHANGED", k, v)
need = {"import_nixl_ok": s.get("import_nixl", "").startswith("OK"),
        "reexport_is_the_same_object": s.get("reexport_identity") is True,
        "same_vllm_version": b.get("vllm_version") == s.get("vllm_version"),
        "same_python_surfaces": all(b.get(k) == s.get(k) for k in b if k not in ("import_nixl",)),
        "base_had_no_nixl": b.get("import_nixl", "").startswith("FAIL")}
for k, v in need.items():
    print(("PASS " if v else "FAIL ") + k)
sys.exit(0 if all(need.values()) else 1)
PY
exit "$STATUS"
