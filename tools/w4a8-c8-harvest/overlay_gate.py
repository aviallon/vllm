#!/usr/bin/env python3
"""Identity gates for the c8-harvest thin overlay.

The overlay ships THREE Python files on top of a delivered vLLM digest and
nothing else, so the image's identity claim is exactly: "the base image's vllm
package, with these three files replaced". Two gates hold that claim:

  base    record a sha256 manifest of the installed package and assert every
          shipped file really differs from the base's copy (an overlay that
          ships the base's own bytes is a no-op that measures the control arm
          in both arms -- fail here, not after an hour of A/B);
  verify  recompute the manifest and assert the set of changed paths is
          EXACTLY the three files (a stray edit or a stale .py from another
          wave must not ride along).

Usage: overlay_gate.py base|verify
"""

from __future__ import annotations

import hashlib
import json
import sys

PKG = "/usr/local/lib/python3.12/dist-packages/vllm"
OVERLAY = "/opt/overlay"
MANIFEST = "/opt/base-manifest.json"

# (shipped file, path inside the package)
SHIPPED = [
    ("envs.py", "envs.py"),
    ("fused_sigmoid_gate_mul.py", "kernels/triton/fused_sigmoid_gate_mul.py"),
    ("qwen3_moe.py", "model_executor/models/qwen3_moe.py"),
    ("modular_kernel.py", "model_executor/layers/fused_moe/modular_kernel.py"),
]


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest() -> dict[str, str]:
    import os

    out = {}
    for root, _dirs, files in os.walk(PKG):
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(root, name)
            out[os.path.relpath(path, PKG)] = sha(path)
    return out


def base() -> int:
    before = manifest()
    if len(before) < 3000:
        print(f"FAIL: only {len(before)} .py files found under {PKG}", file=sys.stderr)
        return 1
    identical = []
    for shipped, rel in SHIPPED:
        ours = sha(f"{OVERLAY}/{shipped}")
        theirs = before.get(rel)
        if theirs is None:
            print(f"FAIL: {rel} is not in the base package", file=sys.stderr)
            return 1
        if ours == theirs:
            identical.append(rel)
        print(f"  {rel}: base {theirs[:16]} -> overlay {ours[:16]}"
              f" {'SAME (no-op!)' if ours == theirs else ''}")
    if identical:
        print(f"FAIL: the overlay does not change {identical}", file=sys.stderr)
        return 1
    with open(MANIFEST, "w") as f:
        json.dump(before, f)
    print(f"base manifest: {len(before)} .py files recorded;"
          f" all {len(SHIPPED)} shipped files differ")
    return 0


def verify() -> int:
    with open(MANIFEST) as f:
        before = json.load(f)
    after = manifest()
    changed = sorted(
        k for k in set(before) | set(after) if before.get(k) != after.get(k)
    )
    want = sorted(rel for _, rel in SHIPPED)
    for rel in changed:
        print(f"  changed: {rel}")
    if changed != want:
        print(f"FAIL: changed set {changed} != expected {want}", file=sys.stderr)
        return 1
    print(f"identity OK: exactly {len(want)} files differ from the base digest")
    return 0


def wired() -> int:
    """The op is DEFINED, the model CALLS it, and the switch defaults to it.

    Read with `ast`, not by importing: importing `vllm` in a GPU-less build
    container initializes torch.cuda and dies (vllm/platforms/rocm.py:217), so
    the campaign's identity gates never import it either. A grep would accept a
    call site in a comment or dead branch; this resolves the call inside
    `Qwen3MoeMLP.forward`.
    """
    import ast

    pkg = PKG if __import__("os").path.isdir(PKG) else f"{OVERLAY}"
    kernel_src = open(f"{pkg}/kernels/triton/fused_sigmoid_gate_mul.py").read()
    model_src = open(f"{pkg}/model_executor/models/qwen3_moe.py").read()
    envs_src = open(f"{pkg}/envs.py").read()

    names = {
        n.name for n in ast.parse(kernel_src).body if isinstance(n, ast.FunctionDef)
    }
    if "fused_rowgate_sigmoid_mul" not in names:
        print("FAIL: the op is not defined", file=sys.stderr)
        return 1

    calls = 0
    for node in ast.walk(ast.parse(model_src)):
        if not isinstance(node, ast.FunctionDef) or node.name != "forward":
            continue
        for inner in ast.walk(node):
            if (
                isinstance(inner, ast.Call)
                and getattr(inner.func, "id", None) == "fused_rowgate_sigmoid_mul"
            ):
                calls += 1
    if calls != 1:
        print(f"FAIL: {calls} calls to the op inside Qwen3MoeMLP.forward"
              " (want exactly 1)", file=sys.stderr)
        return 1

    default_on = 'os.getenv("VLLM_ROWGATE_FUSION", "1")' in envs_src
    declared = '"VLLM_ROWGATE_FUSION": lambda: bool(' in envs_src
    if not (default_on and declared):
        print(f"FAIL: switch declared={declared} default-on={default_on}",
              file=sys.stderr)
        return 1
    print("wired OK: op defined, exactly 1 call inside Qwen3MoeMLP.forward,"
          " switch declared with default ON")
    return 0


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.exit({"base": base, "verify": verify, "wired": wired}.get(mode, lambda: 2)())
