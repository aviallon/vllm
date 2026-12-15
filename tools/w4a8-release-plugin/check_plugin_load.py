"""Cold-load proof for the gfx90a plugin inside a built image (GPU-less).

`verify_release_identity.py` proves the plugin is installed and that vLLM's
loader takes it from registration to effect; that runs in the Dockerfile, on the
build's own context. This script asks the FINAL image the narrower question, from
a fresh process with no build state:

    start `python3` in the image, call `vllm.plugins.load_general_plugins()` --
    the call `arg_utils`/`vllm.v1.engine.core` make before a model is built --
    and observe what it produced.

It is deliberately separate, and deliberately runnable against an image WITHOUT
the plugin: on such an image every assertion below fails and the script exits
non-zero, which is what makes it a check rather than a description. That is how
it is used as a mutation twin in the evidence (run against the `justai3` image,
same release, no plugin).

The GPU-less stub is the campaign's: `vllm/platforms/rocm.py` reads `_GCN_ARCH`
at import through `torch.cuda.get_device_properties`, which raises when no device
can be initialised even though `torch.cuda.is_available()` is True.
"""

import importlib.metadata
import pathlib
from types import SimpleNamespace
from unittest import mock

import torch

props = SimpleNamespace(gcnArchName="gfx90a", name="fake", total_memory=1 << 30)
with mock.patch.object(
    torch.cuda, "get_device_properties", return_value=props, create=True
):
    import vllm

    print("vllm:", vllm.__version__)

    # 1 -- installed, and in the interpreter that owns vllm.
    import vllm_gfx90a_plugin

    plugin_dir = pathlib.Path(vllm_gfx90a_plugin.__file__).parent
    print("plugin:", importlib.metadata.version("vllm-gfx90a-plugin"), plugin_dir)
    assert plugin_dir.name == "vllm_gfx90a_plugin", plugin_dir

    # 2 -- registered where vLLM looks.
    registered = {
        ep.name: ep.value
        for ep in importlib.metadata.entry_points(group="vllm.general_plugins")
    }
    assert registered.get("gfx90a") == "vllm_gfx90a_plugin:register", registered
    print("entry point: gfx90a ->", registered["gfx90a"])

    # 3 -- the loader ran `register()` and it took effect.
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm.plugins import load_general_plugins

    assert "GateLinear" not in op_registry_oot, "already substituted at import"
    load_general_plugins()
    substituted = op_registry_oot.get("GateLinear")
    assert substituted is not None, "load_general_plugins() substituted nothing"
    assert substituted.__module__ == "vllm_gfx90a_plugin.gate_linear", substituted
    assert hasattr(torch.ops.vllm, "gfx90a_router_gemv_dispatch"), "router op absent"
    from vllm import _aiter_ops

    assert "topk_routing" in _aiter_ops._oot_aiter_gates, _aiter_ops._oot_aiter_gates
    print("GateLinear ->", substituted.__module__)
    print("router op: torch.ops.vllm.gfx90a_router_gemv_dispatch defined")
    print("AITER gate: topk_routing ->", _aiter_ops._oot_aiter_gates["topk_routing"])

print("PLUGIN LOAD PASS")
