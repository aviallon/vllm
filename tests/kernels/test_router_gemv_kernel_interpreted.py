# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the low-M fp32 router GEMV kernel body without a GPU.

Triton's interpreter mode executes a kernel's Python semantics on CPU, so this
covers what a device-free dispatch test cannot: the index arithmetic, the K
tiling, the ``pid_m``/``pid_n`` decomposition at N=384, the row mask at M<8 and
the unmasked weight load. Those are exactly the parts a new shape perturbs, and
an unmasked load past the end of a row raises IndexError there instead of
returning garbage.

It runs in a subprocess because ``TRITON_INTERPRET`` is read when Triton is
imported, and the kernel module is loaded from its file so that the request
never touches the router package (which resolves the GPU arch at import time).

What this does NOT prove: anything about codegen, register pressure, memory
transactions or speed on gfx90a. Only the on-device test does that.
"""

import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("triton")

_HIDDEN = 5120
_EXPERTS = 384

_SCRIPT = textwrap.dedent(
    """
    import importlib.util
    import pathlib
    import sys

    import torch
    import triton

    import vllm

    source = pathlib.Path(vllm.__file__).parent / (
        "model_executor/layers/fused_moe/router/rocm_fp32_router_gemm.py"
    )
    spec = importlib.util.spec_from_file_location("_router_gemm_under_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def reference(x, weight):
        # fp32 math on both operands: exact for a bf16 weight (bf16 is a subset of
        # fp32) and exact products for bf16 x bf16, so what is left is the order of
        # the accumulation -- the only thing the kernel can differ by.
        return torch.nn.functional.linear(x.float(), weight.float())

    worst = 0.0
    assert hasattr(  # noqa: S101
        module._rocm_fp32_router_gemm_kernel, "__getitem__"
    ), "the kernel is not a Triton jit function: vLLM fell back to its placeholder"
    # (weight dtype, tolerance): 5e-4 for fp32 weights, where every product rounds;
    # 2.5e-4 for the shipped bf16 weight, where they are exact in fp32.
    for weight_dtype, tolerance in ((torch.float32, 5e-4), (torch.bfloat16, 2.5e-4)):
        for num_tokens in (1, 2, 5, 8):
            torch.manual_seed(1012 + num_tokens)
            x = torch.randn(num_tokens, {hidden}, dtype=torch.bfloat16)
            weight = torch.randn({experts}, {hidden}, dtype=weight_dtype)
            out = torch.empty(num_tokens, {experts}, dtype=torch.float32)

            block_m, block_k, num_warps = module._launch_config(
                {hidden}, {experts}, num_tokens
            )
            grid = (triton.cdiv(num_tokens, block_m) * {experts},)
            module._rocm_fp32_router_gemm_kernel[grid](            x,
                weight,
                out,
                M=num_tokens,
                K={hidden},
                N={experts},
                BLOCK_M=block_m,
                BLOCK_K=block_k,
                num_warps=num_warps,
                num_stages=1,
            )
            expected = reference(x, weight)
            assert out.shape == expected.shape, (out.shape, expected.shape)
            error = (out - expected).abs().max().item()
            assert error < tolerance, (weight_dtype, num_tokens, error, tolerance)
            worst = max(worst, error)
    print(f"interpreter max abs error {{worst:.3e}}")
    """
)


@pytest.mark.slow_test
def test_kernel_body_matches_the_reference_under_the_interpreter() -> None:
    environment = dict(os.environ, TRITON_INTERPRET="1")
    # An empty CUDA_VISIBLE_DEVICES is the one case vLLM's Triton import check
    # accepts with zero active drivers; without it a GPU-less box gets the
    # placeholder module, whose ``jit`` returns an undecorated function.
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment.pop("TRITON_CACHE_DIR", None)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            _SCRIPT.format(hidden=_HIDDEN, experts=_EXPERTS),
        ],
        capture_output=True,
        text=True,
        timeout=900,
        env=environment,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    assert "max abs error" in completed.stdout
