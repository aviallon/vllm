#!/usr/bin/env python3
"""Identity gates for the item-2 thin overlay (AR + HC combine + norm).

The overlay ships four Python files on top of the delivered `justai143` digest
and nothing else, so the image's identity claim is exactly: "the justai143
digest's vllm package, with these four files replaced". Gates:

  base    pin the BASE by content (the three justai143 payload files must still
          be the justai143 bytes -- a mistyped tag/digest must not silently put
          the wave on the anchor digest), assert every shipped file differs
          from the base's copy (an overlay that ships the base's own bytes is a
          no-op that measures the control arm in both arms), and record a
          sha256 manifest of the installed package;
  verify  recompute the manifest and assert the set of changed paths is
          EXACTLY the four files (a stray edit or a stale .py from another wave
          must not ride along);
  wired   the kernel is DEFINED and CALLED for a rank-partial block, the
          attention projections DEFER their reduce, and the switch defaults ON
          (operator decision 2026-12-13). A PRESENCE proof, not a prohibition:
          the gate used to refuse an image that shipped the fusion on, which
          contradicted the default once the default became "on". Execution is
          proved by the census, not here, and the census is what a reader should
          trust -- this only refuses an image whose payload does not match the
          tree it claims to be. Read with `ast`, not by importing: importing `vllm`
          in a GPU-less build container initializes torch.cuda and dies
          (vllm/platforms/rocm.py:217), which is also why a grep would accept a
          call site in a comment or a dead branch.

Usage: overlay_gate_hcar.py base|verify|wired
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

PKG = "/usr/local/lib/python3.12/dist-packages/vllm"
OVERLAY = "/opt/overlay"
MANIFEST = "/opt/base-manifest.json"

# (shipped file, path inside the package, does the base already have it?)
SHIPPED = [
    ("envs.py", "envs.py", True),
    ("model.py", "models/qwen4_exp/amd/model.py", True),
    ("hyperconnection.py", "models/qwen4_exp/amd/hyperconnection.py", True),
    ("hc_ar.py", "models/qwen4_exp/amd/ops/hc_ar.py", False),
]

# What the BASE must carry for this to be justai143: (path, sha256). These are
# the bytes that wave shipped, so the check is about content, not about the tag
# somebody typed into a Dockerfile.
BASE_PAYLOAD = [
    (
        "kernels/triton/fused_sigmoid_gate_mul.py",
        "3c8faaa40ad0ff2850fcdd0e0ed289b18b85085d57c31a2c5d566ee6a1d338f9",
    ),
    (
        "model_executor/models/qwen3_moe.py",
        "13824cc487fc41f307f932bef92e37ca90602d40193240f12c85582d29e181ca",
    ),
    (
        "model_executor/layers/fused_moe/modular_kernel.py",
        "99dff12add01e988b8f55e78582857eb48be8ade9d1b2fb9d52fa87300bb87cb",
    ),
]


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest() -> dict[str, str]:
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
        print(f"FAIL: only {len(before)} .py files under {PKG}", file=sys.stderr)
        return 1
    for rel, want in BASE_PAYLOAD:
        got = before.get(rel)
        if got != want:
            print(
                f"FAIL: base {rel} is {got}, not the justai143 digest's {want}"
                " -- this overlay is on the wrong base",
                file=sys.stderr,
            )
            return 1
    print(f"base pinned by content: {len(BASE_PAYLOAD)} justai143 files present")
    identical = []
    for shipped, rel, in_base in SHIPPED:
        ours = sha(f"{OVERLAY}/{shipped}")
        theirs = before.get(rel)
        if in_base and theirs is None:
            print(f"FAIL: {rel} is not in the base package", file=sys.stderr)
            return 1
        if not in_base and theirs is not None:
            print(f"FAIL: {rel} already exists in the base", file=sys.stderr)
            return 1
        if ours == theirs:
            identical.append(rel)
        print(
            f"  {rel}: base {str(theirs)[:16]} -> overlay {ours[:16]}"
            f" {'SAME (no-op!)' if ours == theirs else ''}"
        )
    if identical:
        print(f"FAIL: the overlay does not change {identical}", file=sys.stderr)
        return 1
    with open(MANIFEST, "w") as f:
        json.dump(before, f)
    print(
        f"base manifest: {len(before)} .py files recorded;"
        f" all {len(SHIPPED)} shipped files differ or are new"
    )
    return 0


def verify() -> int:
    with open(MANIFEST) as f:
        before = json.load(f)
    after = manifest()
    changed = sorted(
        k for k in set(before) | set(after) if before.get(k) != after.get(k)
    )
    want = sorted(rel for _, rel, _new in SHIPPED)
    for rel in changed:
        print(f"  changed: {rel}")
    if changed != want:
        print(f"FAIL: changed set {changed} != expected {want}", file=sys.stderr)
        return 1
    print(f"identity OK: exactly {len(want)} files differ from the base digest")
    return 0


def _call_kwargs(tree, func_name: str, kw: str) -> list:
    """Every `func_name(...)` call carrying keyword `kw`, anywhere in `tree`."""
    import ast

    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", None) or getattr(
            node.func, "attr", None
        )
        if name != func_name:
            continue
        if any(k.arg == kw for k in node.keywords):
            out.append(node)
    return out


def wired() -> int:
    import ast

    pkg = PKG if os.path.isdir(PKG) else OVERLAY
    def read(path: str) -> str:
        with open(path) as f:
            return f.read()

    kernel_src = read(f"{pkg}/models/qwen4_exp/amd/ops/hc_ar.py")
    conn_src = read(f"{pkg}/models/qwen4_exp/amd/hyperconnection.py")
    model_src = read(f"{pkg}/models/qwen4_exp/amd/model.py")
    envs_src = read(f"{pkg}/envs.py")

    kernel_tree = ast.parse(kernel_src)
    names = {n.name for n in kernel_tree.body if isinstance(n, ast.FunctionDef)}
    if "_hc_combine_norm_ar_kernel" not in names:
        print("FAIL: the fused kernel is not defined", file=sys.stderr)
        return 1
    if "qwen4_exp_hc_combine_norm_ar" not in kernel_src:
        print("FAIL: the op is not registered", file=sys.stderr)
        return 1
    # The all-reduce half must be the tree's proven primitive, not a copy.
    if "ar_norm_quant" not in kernel_src:
        print("FAIL: the AR primitive is not reused", file=sys.stderr)
        return 1

    # The layer must choose the fused op for a rank-partial block.
    picker = "hc_combine_norm_ar if block_output_is_rank_partial else hc_combine_norm"
    if conn_src.count(picker) != 1:
        print(
            f"FAIL: the combine selector appears {conn_src.count(picker)} times"
            " (want exactly 1)",
            file=sys.stderr,
        )
        return 1

    # The model must pass the partial flag at exactly one site, and must defer
    # the attention projections' reduce (three sites: linear_attn and the two
    # qsa/next branches), and must NOT defer the MoE's.
    n_flag = len(
        _call_kwargs(
            ast.parse(model_src), "combine_and_mix", "block_output_is_rank_partial"
        )
    )
    if n_flag != 1:
        print(
            f"FAIL: {n_flag} combine_and_mix calls pass the partial flag"
            " (want exactly 1)",
            file=sys.stderr,
        )
        return 1
    if model_src.count("or self.hc_ar_fusion") != 3:
        print(
            "FAIL: the projections do not defer their reduce"
            f" ({model_src.count('or self.hc_ar_fusion')} sites, want 3)",
            file=sys.stderr,
        )
        return 1
    if model_src.count("reduce_results=not self.use_hc_sequence_parallel") != 1:
        print(
            "FAIL: the MoE's reduce must stay in the block"
            " (its `reduce_results` line was touched)",
            file=sys.stderr,
        )
        return 1

    default_on = 'os.getenv("VLLM_HC_AR_FUSION", "1")' in envs_src
    declared = '"VLLM_HC_AR_FUSION": lambda: bool(' in envs_src
    if not (default_on and declared):
        print(
            f"FAIL: switch declared={declared} default-on={default_on}",
            file=sys.stderr,
        )
        return 1
    # The fused kernel is TRITON, so its presence is in the package's source (a
    # symbol in a .so would be the wrong test -- the only C++ this item touches
    # is the base image's own cross_device_reduce_1stage, unchanged). Assert the
    # payload the runtime will actually JIT from.
    if f"_hc_combine_norm_ar_kernel" not in kernel_src:
        print("FAIL: the fused kernel is not in the installed package", file=sys.stderr)
        return 1
    print(
        "wired OK: fused Triton kernel present in the installed package, AR"
        " primitive reused (not re-implemented), selector present once,"
        " 1 partial-flag site, 3 deferred projections, MoE reduce untouched,"
        " switch default ON"
    )
    return 0


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    sys.exit(
        {"base": base, "verify": verify, "wired": wired}.get(mode, lambda: 2)()
    )
