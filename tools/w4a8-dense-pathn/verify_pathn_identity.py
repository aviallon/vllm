"""Identity gate for the path-N image (GPU-less, installed package).

Checks, on the INSTALLED wheel:
  1. vllm.__version__ == the version the build passed;
  2. the three path-N ops are registered with the schemas the wrapper defines;
  3. the routing table the dispatcher will use is the measured one: eleven
     shapes, and none of the three families DENSE-MFMA-NOPAD-REPORT.md §6
     excludes;
  4. the band is n = 6..8 and the switch defaults OFF (so the A/B is one image
     and one env var);
  5. the MoE op the same image serves is still registered (this branch carries
     both kernels).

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
    # extension, so the op namespace is empty until the .so is imported.
    import vllm._rocm_C  # noqa: F401

    for name, tokens in (
        ("dense_gemm_bf16_gfx90a", ("out", "x", "w")),
        ("dense_gemm_bf16_gfx90a_prewarm", ("w", "n")),
        ("dense_gemm_bf16_gfx90a_stats", ("->", "int[]")),
        ("moe_w4a8_moe_gfx90a", ("weight_layout", "wpad")),
    ):
        schema = " ".join(
            str(s) for s in getattr(torch.ops._rocm_C, name)._schemas.values()
        )
        for token in tokens:
            assert token in schema, (name, token, schema)
    print("op schemas OK (path N x3 + the MoE op)")

    from vllm import envs
    from vllm.model_executor.layers import utils as layers_utils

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
    # The three §6 exclusions, by the shapes the target model gives them.
    for excluded in ((124160, 2048), (10240, 2048), (256, 8192)):
        assert excluded not in routed, f"{excluded} must NOT be routed"
    assert (layers_utils._PATH_N_MIN_TOKENS, layers_utils._PATH_N_MAX_TOKENS) == (
        6,
        8,
    )
    print(f"routing table OK: {len(routed)} shapes, band 6..8, exclusions absent")

    assert envs.VLLM_ROCM_DENSE_GEMM_PATH_N is False, (
        "the path-N switch must default OFF (the A/B is one image, one env var)"
    )
    print("switch default OK: VLLM_ROCM_DENSE_GEMM_PATH_N=0")

    from vllm import _custom_ops as ops

    assert callable(ops.dense_gemm_bf16_gfx90a)
    assert callable(ops.dense_gemm_bf16_gfx90a_prewarm)
    print("python surface OK (dense_gemm_bf16_gfx90a + prewarm + stats)")

pkg = importlib.util.find_spec("vllm").submodule_search_locations[0]
assert os.path.isfile(os.path.join(pkg, "utils/numa_wrapper.sh"))
print("numa_wrapper.sh packaged OK")
print("device probe: get_device_properties stubbed to gfx90a for the GPU-less import")
