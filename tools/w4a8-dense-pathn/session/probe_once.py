"""One routed call, for a rocprofv3 kernel trace.

Small on purpose: the trace is the proof that the KERNEL ran, so the script must
do one thing and exit, and the kernel name in the trace must be the discriminator
between the arms.
"""

import os

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl

print("flag", os.environ.get("VLLM_ROCM_DENSE_GEMM_PATH_N"))
for m, k in ((2048, 2048), (256, 2048), (6144, 2048)):
    torch.manual_seed(m + k)
    x = torch.randn(8, k, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    y = rocm_unquantized_gemm_impl(x, w)
    torch.cuda.synchronize()
    print("call", (m, k), "n=8 ->", tuple(y.shape), "sum", float(y.float().abs().sum()))
print("stats (MT, split-K, burst, grid):", ops.dense_gemm_bf16_gfx90a_stats())
