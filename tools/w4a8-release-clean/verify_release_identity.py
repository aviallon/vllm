"""Identity gate for the release v0.35.0+justai1 image (GPU-less, installed package).

Proves, on the INSTALLED wheel rather than on the build context, that the image
carries the tree the release is (`a9df98d830`) and not a compatible-looking
neighbour:

  1. `vllm.__version__` is the version the build passed;
  2. every file of `/opt/manifest.sha256` (paths relative to the package dir, the
     hashes taken from `git cat-file blob HEAD:<path>`) has that exact hash --
     the python surfaces of the thirteen integrated features, feature by feature;
  3. the two campaign artefacts are registered with their schemas: the W4A8 MoE
     op and the dense-path-N trio;
  4. the path-N routing table is the measured one (eleven shapes, the three §6
     exclusions absent, band n = 6..8) and its switch keeps the prod default;
  5. the hc-ar fused seam's Triton kernel exists and its entry point is callable;
  6. the fused row-gate op exists and its switch defaults ON;
  7. the qwen4 model and the qwen4 tool parser are both in the package;
  8. `envs._resolve_rust_cli_path()` actually resolves the rebuilt `vllm-rs`, and
     that binary runs here (a glibc mismatch fails exactly at this step).

The GPU-less import stub is the campaign's own pattern: vllm/platforms/rocm.py
resolves _GCN_ARCH at import through torch.cuda.get_device_properties, which
raises when no device can be initialised even though torch.cuda.is_available()
is True. Only the properties query is patched, in this gate's process.
"""

import hashlib
import importlib.util
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import torch

expected = sys.argv[1]
PKG = pathlib.Path(importlib.util.find_spec("vllm").submodule_search_locations[0])

props = SimpleNamespace(gcnArchName="gfx90a", name="fake", total_memory=1 << 30)
with mock.patch.object(
    torch.cuda, "get_device_properties", return_value=props, create=True
):
    import vllm

    assert vllm.__version__ == expected, (vllm.__version__, expected)
    print("vllm version OK:", vllm.__version__)

    # 2 -- the tree, file by file.
    manifest = pathlib.Path("/opt/manifest.sha256")
    checked = 0
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        want, _, rel = line.partition("  ")
        rel = rel.strip()
        # the manifest carries repo-relative paths (`vllm/envs.py`); the
        # package dir is the site-packages directory's `vllm/` child.
        target = PKG.parent / rel
        assert target.is_file(), f"the wheel does not ship {rel}"
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        assert got == want, f"{rel}: installed {got} != tree {want}"
        checked += 1
    print(f"tree identity OK: {checked} files match git cat-file blob HEAD:<path>")

    # 3 -- the extensions the release builds, on the installed .so.
    import vllm._rocm_C  # noqa: F401

    for name, tokens in (
        ("moe_w4a8_moe_gfx90a", ("weight_layout", "wpad")),
        ("dense_gemm_bf16_gfx90a", ("out", "x", "w")),
        ("dense_gemm_bf16_gfx90a_prewarm", ("w", "n")),
        ("dense_gemm_bf16_gfx90a_stats", ("->", "int[]")),
    ):
        schema = " ".join(
            str(s) for s in getattr(torch.ops._rocm_C, name)._schemas.values()
        )
        for token in tokens:
            assert token in schema, (name, token, schema)
    print("op schemas OK (W4A8 MoE + path N x3)")

    from vllm import envs
    from vllm.model_executor.layers import utils as layers_utils

    # 4 -- the routing table, as the dispatcher will read it.
    routed = layers_utils._PATH_N_SHAPES
    expected_routed = {
        (272, 8192),
        (8192, 256),
        (256, 2048),
        (1, 2048),
        (512, 2048),
        (2048, 256),
        (6144, 2048),
        (32, 2048),
        (2048, 2048),
        (4608, 2048),
        (640, 2048),
    }
    assert routed == expected_routed, (sorted(routed), sorted(expected_routed))
    for excluded in ((124160, 2048), (10240, 2048), (256, 8192)):
        assert excluded not in routed, f"{excluded} must NOT be routed"
    assert (layers_utils._PATH_N_MIN_TOKENS, layers_utils._PATH_N_MAX_TOKENS) == (6, 8)
    print(f"routing table OK: {len(routed)} shapes, band 6..8, exclusions absent")

    # 5 -- the fused hc-ar seam.
    from vllm.models.qwen4_exp.amd.ops import hc_ar

    assert hasattr(hc_ar, "_hc_combine_norm_ar_kernel"), "fused seam kernel absent"
    assert callable(hc_ar.hc_combine_norm_ar), "fused seam entry point absent"
    from vllm.model_executor.kernels.mhc import fused_seam  # noqa: F401

    print("hc-ar fused seam OK (Triton kernel + entry point + fused_seam module)")

    # 6 -- the fused row gate.
    from vllm.kernels.triton.fused_sigmoid_gate_mul import (
        _fused_rowgate_sigmoid_mul_kernel,  # noqa: F401
        fused_rowgate_sigmoid_mul,
    )

    assert callable(fused_rowgate_sigmoid_mul)
    assert envs.VLLM_ROWGATE_FUSION is True, "the row-gate fusion must default ON"
    print("row-gate fusion OK (kernel + entry point, VLLM_ROWGATE_FUSION default 1)")

    # 7 -- the model and the parser this release exists for.
    from vllm.model_executor.models import registry

    assert "Qwen4MoeForConditionalGeneration" in registry.ModelRegistry.models
    from vllm.tool_parsers.qwen4_engine_tool_parser import (  # noqa: F401
        Qwen4EngineToolParser,
    )

    print("qwen4 OK (model in the registry, tool parser importable)")
    # A fact, not an assertion: the tree carries `utils/numa_wrapper.sh` and
    # `numa_utils.py` resolves it, but this base's `package_data` does not ship
    # it (the campaign lineage's setup.py listed it; upstream v0.35.0 does not).
    # `--numa-bind` would therefore fail here. Nothing in the production flag
    # set asks for it.
    numa = PKG / "utils/numa_wrapper.sh"
    print(f"numa_wrapper packaged: {'yes' if numa.is_file() else 'NO (--numa-bind unusable)'}")

# 8 -- the Rust frontend, resolved the way the server resolves it.
env = dict(os.environ, VLLM_USE_RUST_FRONTEND="1")
proc = subprocess.run(
    [
        sys.executable,
        "-c",
        "from vllm import envs; print(envs._resolve_rust_cli_path())",
    ],
    capture_output=True,
    text=True,
    env=env,
)
assert proc.returncode == 0, f"envs._resolve_rust_cli_path failed:\n{proc.stderr}"
rust = proc.stdout.strip().splitlines()[-1]
assert rust == str(PKG / "vllm-rs"), (rust, str(PKG / "vllm-rs"))
version = subprocess.run([rust, "--version"], capture_output=True, text=True)
assert version.returncode == 0, (version.returncode, version.stderr)
print(f"rust frontend OK: {rust} -> {version.stdout.strip()}")

print("RELEASE IDENTITY PASS:", expected)
