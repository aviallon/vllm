"""Identity gate for the merged-branch validation image (GPU-less, installed package).

HARNESS file for the GPU validation of rebase-prep-qwen4-20261208 @ 3c66771cd6.
Checks: version, campaign module imports, model registrations, packaged numa_wrapper.sh.

The GPU-less import stub is the campaign's own pattern (verify_moe_finalize_ar.py,
moe-finalize-ar-image2-2026-12-05): vllm/platforms/rocm.py resolves _GCN_ARCH at
import time through torch.cuda.get_device_properties, which raises when no device
can be initialised even though torch.cuda.is_available() is True. The stub replaces
ONLY the properties query, is scoped to this process, and this gate runs only in the
GPU-less build stage — a real device is never stubbed.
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
    # fused_seam imports only torch/triton: GPU-less-safe. layers/mhc.py probes
    # aiter at import (HAS_AITER_MHC -> aiter.ops.mhc -> rocminfo chip detection),
    # which cannot work in a GPU-less builder; its real import is proven by the
    # mhc GPU suites (int-gpu1). Here: presence in the installed package.
    import vllm.model_executor.kernels.mhc.fused_seam as seam  # noqa: F401

    print("fused_seam import OK:", seam.__file__)
    pkg0 = importlib.util.find_spec("vllm").submodule_search_locations[0]
    mhc_path = os.path.join(pkg0, "model_executor/layers/mhc.py")
    assert os.path.isfile(mhc_path), mhc_path
    print("layers/mhc.py present OK:", mhc_path)
    from vllm.model_executor.models.registry import ModelRegistry

    archs = ModelRegistry.get_supported_archs()
    for a in (
        "DeepseekV41ForCausalLM",
        "Qwen4MoeForConditionalGeneration",
        "Qwen4ExpForCausalLM",
    ):
        assert a in archs, f"{a} not registered"
    print(
        "registrations OK:",
        ", ".join(a for a in archs if a.startswith(("DeepseekV41", "Qwen4"))),
    )
pkg = importlib.util.find_spec("vllm").submodule_search_locations[0]
wrapper = os.path.join(pkg, "utils/numa_wrapper.sh")
assert os.path.isfile(wrapper), wrapper
print("numa_wrapper.sh packaged OK:", wrapper)
print("device probe: get_device_properties stubbed to gfx90a for the GPU-less import")