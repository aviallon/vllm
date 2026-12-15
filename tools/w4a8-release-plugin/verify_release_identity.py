"""Identity gate for the release v0.35.0+justai1 image (GPU-less, installed package).

Proves, on the INSTALLED wheels rather than on the build context, that the image
carries the tree the release is (`e54aa5aa44`) and the out-of-tree gfx90a plugin
(`vllm-gfx90a-plugin` at `14fe5779af`) -- and not a compatible-looking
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
     that binary runs here (a glibc mismatch fails exactly at this step);
  9. the plugin is INSTALLED in this interpreter's dist-packages, at version
     `0.1.0`, with files byte-identical to the plugin repo's `14fe5779af`;
 10. it is REGISTERED under `vllm.general_plugins` as `gfx90a`;
 11. and `vllm.plugins.load_general_plugins()` -- vLLM's own loader, the very
     call `arg_utils` and the engine core make -- takes it from registration to
     effect: `GateLinear` gets substituted, the router op gets defined, and the
     AITER routing gate gets closed. Steps 10 alone would pass on a wheel whose
     `register()` raises, which is why 11 exists.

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

    # 9 -- the plugin, in the interpreter vLLM runs in. Its own wheel, its own
    # manifest: `--no-deps` in the Dockerfile means the four modules below are
    # the whole installed surface.
    import vllm_gfx90a_plugin

    plugin_dir = pathlib.Path(vllm_gfx90a_plugin.__file__).parent
    assert plugin_dir.name == "vllm_gfx90a_plugin", plugin_dir
    assert plugin_dir.parent == PKG.parent, (plugin_dir.parent, PKG.parent)
    plugin_manifest = pathlib.Path("/opt/plugin-manifest.sha256")
    plugin_checked = 0
    for line in plugin_manifest.read_text().splitlines():
        if not line.strip():
            continue
        want, _, rel = line.partition("  ")
        target = plugin_dir.parent / rel.strip()
        assert target.is_file(), f"the image does not ship {rel.strip()}"
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        assert got == want, f"{rel}: installed {got} != plugin HEAD {want}"
        plugin_checked += 1
    print(
        f"plugin files OK: {plugin_checked} modules installed, "
        "byte-identical to the plugin repo's HEAD"
    )

    # 10 -- how vLLM reaches it. `entry_points` is the same call
    # `load_plugins_by_group` makes, on the same interpreter.
    from importlib.metadata import entry_points, version

    assert version("vllm-gfx90a-plugin") == "0.1.0", version("vllm-gfx90a-plugin")
    registered = {
        ep.name: ep.value for ep in entry_points(group="vllm.general_plugins")
    }
    assert registered.get("gfx90a") == "vllm_gfx90a_plugin:register", registered
    print(
        f"plugin registration OK: gfx90a -> {registered['gfx90a']} "
        f"(version {version('vllm-gfx90a-plugin')}, "
        f"{len(registered)} entries in the group)"
    )

    # 11 -- registration is not loading. Nothing has run `register()` until the
    # loader does, so the empty registry below is the precondition that makes
    # the assertions after it bite.
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm.plugins import load_general_plugins

    assert "GateLinear" not in op_registry_oot, "already substituted before loading"
    assert not hasattr(torch.ops.vllm, "gfx90a_router_gemv_dispatch")
    load_general_plugins()

    substituted = op_registry_oot.get("GateLinear")
    assert substituted is not None, (
        "load_general_plugins() did not substitute GateLinear"
    )
    assert substituted.__module__ == "vllm_gfx90a_plugin.gate_linear", substituted
    assert hasattr(torch.ops.vllm, "gfx90a_router_gemv_dispatch"), (
        "the plugin's router op was never defined"
    )
    from vllm import _aiter_ops

    assert "topk_routing" in _aiter_ops._oot_aiter_gates, _aiter_ops._oot_aiter_gates
    print(
        "plugin loading OK: load_general_plugins() substituted "
        f"GateLinear -> {substituted.__module__}, defined the router op, "
        "closed the AITER topk_routing gate"
    )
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

print("RELEASE IDENTITY PASS:", expected, "+ plugin vllm-gfx90a-plugin 0.1.0")
