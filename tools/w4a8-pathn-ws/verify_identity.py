"""Identity gate for the wave-12 W4A8 image (GPU-less, installed package).

Checks, on the INSTALLED wheel:
  1. vllm.__version__ == the version the build passed;
  2. the gfx90a W4A8 op's schema carries the two layout arguments (weight_layout,
     wpad) -- a stale wheel from before this change would fail here, which is the
     point: the image must be the one that can read the V5 buffer;
  3. the loader's default layout is the shipped V5 (id 4, pad 512);
  4. the tiled layout's real serving shapes grow by the documented fractions
     (FORMAT-V5.md §4: +0.8 % on w13, +6.3 % on w2) -- the arithmetic is
     re-derived here rather than trusted;
  5. the Qwen4 architectures are registered.

The GPU-less import stub is the campaign's own pattern: vllm/platforms/rocm.py
resolves _GCN_ARCH at import through torch.cuda.get_device_properties, which
raises when no device can be initialised even though torch.cuda.is_available()
is True. Only the properties query is patched, in this gate's process.
"""

import importlib.util
import os
import sys
from types import SimpleNamespace
from unittest import mock

import torch

expected = sys.argv[1]
props = SimpleNamespace(gcnArchName="gfx90a", name="fake", total_memory=1 << 30)
with mock.patch.object(
    torch.cuda, "get_device_properties", return_value=props, create=True
):
    import vllm

    assert vllm.__version__ == expected, (vllm.__version__, expected)
    print("vllm version OK:", vllm.__version__)

    # Platform resolution is LAZY upstream: importing vllm does not load the
    # extension, so the op namespace is empty until the .so is imported. Import
    # it exactly as the platform module does (that is what "triggers op
    # registration").
    import vllm._rocm_C  # noqa: F401

    schema = " ".join(
        str(s) for s in torch.ops._rocm_C.moe_w4a8_moe_gfx90a._schemas.values()
    )
    for token in ("weight_layout", "wpad"):
        assert token in schema, (token, schema)
    print("op schema OK (topk, weight_layout, wpad):", schema)

    from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
        _W4A8_LAYOUT_IDS,
        _to_w4a8_tiled,
        w4a8_weight_layout,
    )

    assert w4a8_weight_layout() == ("v5", 4, 512), w4a8_weight_layout()
    assert _W4A8_LAYOUT_IDS == {"v1": 0, "v2": 1, "v5": 4}, _W4A8_LAYOUT_IDS
    print("loader default layout OK: v5 (id 4, pad 512)")

    # The TP=2 serving shard of Qwen4-35B-A3B: N1=512, K=2048 (gate_up) and
    # N2=2048, K=256 (down), E=256. Both layouts' byte counts, from the loader.
    for name, n, k, e, v5_frac in (
        ("w13", 512, 2048, 256, (66048 - 65536) / 65536),
        ("w2", 2048, 256, 256, (8704 - 8192) / 8192),
    ):
        v1 = torch.empty(e, n, k // 2, dtype=torch.uint8)
        v5 = _to_w4a8_tiled(v1, n, k, 512)
        assert v5.numel() == e * (n // 64) * ((k // 2 // 32) * 64 * 32 + 512)
        assert v5.dtype == torch.uint8 and v5.shape[0] == e
        print(
            f"layout numel OK: {name} V5 {v5.numel()} vs V1 {v1.numel()}"
            f" (+{100 * (v5.numel() / v1.numel() - 1):.2f} %,"
            f" documented +{100 * v5_frac:.2f} %)"
        )

    # Path N's seam: the op the dispatcher calls, and the routing table that
    # decides which shapes reach it. A wheel from before this wave has the op
    # but no per-stream workspace; the workspace itself is proven by the serve
    # sessions (one scratch pointer per stream in the log), not here.
    for op in (
        "dense_gemm_bf16_gfx90a",
        "dense_gemm_bf16_gfx90a_prewarm",
        "dense_gemm_bf16_gfx90a_stats",
    ):
        assert hasattr(torch.ops._rocm_C, op), f"_rocm_C.{op} missing"
    from vllm.model_executor.layers import utils as layer_utils

    assert len(layer_utils._PATH_N_SHAPES) == 11, layer_utils._PATH_N_SHAPES
    assert (layer_utils._PATH_N_MIN_TOKENS, layer_utils._PATH_N_MAX_TOKENS) == (6, 8)
    print("path N seam OK (3 ops registered, 11 routed shapes, n = 6..8)")

    from vllm.model_executor.models.registry import ModelRegistry

    archs = ModelRegistry.get_supported_archs()
    for a in ("Qwen4MoeForConditionalGeneration", "Qwen4ExpForCausalLM"):
        assert a in archs, f"{a} not registered"
    print("registrations OK:", ", ".join(a for a in archs if a.startswith("Qwen4")))

pkg = importlib.util.find_spec("vllm").submodule_search_locations[0]
assert os.path.isfile(os.path.join(pkg, "utils/numa_wrapper.sh"))
print("numa_wrapper.sh packaged OK")
print("device probe: get_device_properties stubbed to gfx90a for the GPU-less import")
