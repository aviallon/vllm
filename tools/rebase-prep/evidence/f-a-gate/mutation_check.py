#!/usr/bin/env python3
"""F-A mutation proof for the GPU method-stack test's scale-install gate.

Exercises the SHIPPED helper
  tests/kernels/moe/test_moe_w4a8_gfx90a_integration.py::
  assert_installed_scales_match_checkpoint
on a CPU CT registration flow (the CPU seam test's pattern: mocked gfx90a
platform, kernel assembly patched out). Three arms:

  clean      — install intact                     -> helper must PASS
  no_install — set_kernel_parameter is a no-op    -> helper must FAIL (equality)
  retired    — install correct scales, leave them
               retired (replace_parameter only)   -> helper must FAIL (liveness)

Mutations are pod-only monkeypatch overrides, never repo patches. Run inside
the ROCm image with the worktree at /work (PYTHONPATH=/work) and the host GPU
passed so vllm.platforms.rocm imports; the registration tensors are CPU.
"""

import importlib.util
import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

WT = "/work"
spec = importlib.util.spec_from_file_location(
    "gpu_integration_mod",
    f"{WT}/tests/kernels/moe/test_moe_w4a8_gfx90a_integration.py",
)
gpu_mod = importlib.util.module_from_spec(spec)
# The module guards itself with a module-level pytest.skip when the HIP op is
# absent; outside pytest collection that call RAISES Skipped and aborts the
# import before the helper is defined. Neutralize skip for the import only so
# the shipped helper loads (the module is never collected as a test here).
_orig_skip = pytest.skip
pytest.skip = lambda *a, **k: None
try:
    spec.loader.exec_module(gpu_mod)
finally:
    pytest.skip = _orig_skip
helper = gpu_mod.assert_installed_scales_match_checkpoint

from compressed_tensors.quantization import (  # noqa: E402
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation  # noqa: E402
from vllm.model_executor.layers.fused_moe.config import (  # noqa: E402
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.oracle import w4a8_int8  # noqa: E402
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E402,E501
    compressed_tensors_moe_w4a8_int8 as ct_mod,
)
from vllm.model_executor.utils import replace_parameter  # noqa: E402

GROUP = 128
E, I, H = 4, 128, 256


def _moe_config():
    par = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=1,
        ep_size=1,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=False,
        all2all_backend="none",
        enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=E,
        experts_per_token=4,
        hidden_dim=H,
        intermediate_size=I,
        num_local_experts=E,
        num_logical_experts=E,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=par,
        in_dtype=torch.bfloat16,
    )


def _mock_platform(stack):
    stack.enter_context(
        patch.object(w4a8_int8.current_platform, "is_cpu", return_value=False)
    )
    stack.enter_context(
        patch.object(w4a8_int8.current_platform, "is_rocm", return_value=True)
    )
    stack.enter_context(patch("vllm.platforms.rocm.on_gfx90a", return_value=True))


def register(mutation=None):
    with ExitStack() as stack:
        _mock_platform(stack)
        wq = QuantizationArgs(
            num_bits=4,
            type=QuantizationType.INT,
            strategy=QuantizationStrategy.GROUP,
            group_size=GROUP,
            symmetric=True,
            dynamic=False,
        )
        iq = QuantizationArgs(
            num_bits=8,
            type=QuantizationType.INT,
            strategy=QuantizationStrategy.TOKEN,
            dynamic=True,
            symmetric=True,
        )
        method = ct_mod.CompressedTensorsW4A8Int8MoEMethod(wq, iq, _moe_config())
        layer = torch.nn.Module()
        layer._expert_routing_tables = lambda: None
        method.create_weights(
            layer,
            num_experts=E,
            hidden_size=H,
            intermediate_size_per_partition=I,
            params_dtype=torch.bfloat16,
        )
        g = torch.Generator().manual_seed(1234)
        w13_q = torch.randint(-7, 8, (E, 2 * I, H), dtype=torch.int8, generator=g)
        w2_q = torch.randint(-7, 8, (E, H, I), dtype=torch.int8, generator=g)
        w13_s = torch.rand(E, 2 * I, H // GROUP, generator=g) + 0.5
        w2_s = torch.rand(E, H, I // GROUP, generator=g) + 0.5
        with torch.no_grad():
            layer.w13_weight.copy_(w13_q)
            layer.w2_weight.copy_(w2_q)
            layer.w13_weight_scale.copy_(w13_s)
            layer.w2_weight_scale.copy_(w2_s)
        # Kernel assembly is the GPU test's job; this harness owns the
        # registration contract only (same patch as the CPU seam test).
        stack.enter_context(
            patch.object(ct_mod, "make_w4a8_int8_moe_kernel", return_value=None)
        )
        if mutation == "no_install":
            stack.enter_context(
                patch.object(ct_mod, "set_kernel_parameter", lambda *a, **k: None)
            )
        elif mutation == "retired":

            def install_but_leave_retired(layer, name, tensor):
                # replace_parameter keeps the param object, so the retired
                # flag set by retire_parameter survives (set_kernel_parameter
                # is what pops it). Correct data, still retired.
                replace_parameter(layer, name, tensor)

            stack.enter_context(
                patch.object(ct_mod, "set_kernel_parameter", install_but_leave_retired)
            )
        method.process_weights_after_loading(layer)
    return layer, w13_s, w2_s


def arm(name, mutation, expect_fail):
    layer, w13_s, w2_s = register(mutation)
    try:
        helper(layer, w13_s, w2_s, I)
        failed, msg = False, ""
    except AssertionError as e:
        failed, msg = True, str(e).splitlines()[0]
    ok = failed == expect_fail
    verdict = "PASS" if ok else "WRONG"
    print(
        f"[{verdict}] arm={name} expected_fail={expect_fail} "
        f"actual_fail={failed} :: {msg}"
    )
    return ok


def main():
    results = [
        arm("clean", None, expect_fail=False),
        arm("no_install", "no_install", expect_fail=True),
        arm("retired", "retired", expect_fail=True),
    ]
    if all(results):
        print("MUTATION PROOF OK: the helper discriminates the scale-install landmine")
        return 0
    print("MUTATION PROOF FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())