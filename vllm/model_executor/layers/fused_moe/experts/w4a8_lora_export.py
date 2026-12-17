# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Triton export of the W4A8 MoE intermediate activation `h`.

The gfx90a W4A8 kernel keeps `h = silu(gate)*up` as the int8 `yq` its down GEMM
consumes. A LoRA adapter's down_proj delta needs `h` back in the model dtype, in
(token, topk) pair order, so a kernel has to dequantise `yq` with the per-row
(`ys_stride == 1`, the SEPARATE pipeline) or per-32-column (`ys_stride == I/32`,
the FUSED pipeline) scales it was quantised with.

This module owns that dequantisation, out of the HIP kernel and in Triton, so the
node that writes `h` is an ordinary Triton kernel like the Punica ones the same
captured graphs already replay successfully. The caller passes the three regions
the op hands back (`yq`, `ys`, `sorted`) plus the target buffer; nothing is
allocated here.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _export_h_fused_kernel(
    yq_ptr,      # int8  [total, I]
    ys_ptr,      # fp32  [total, I/32]
    pair_ptr,    # int32 [total]   slot -> (token, topk) pair
    h_ptr,       # bf16/fp16/fp32 [total, h_stride]
    h_stride,
    I: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per routed slot; per-32-column scales (fused pipeline)."""
    p = tl.program_id(0)
    pair = tl.load(pair_ptr + p)
    j = tl.arange(0, BLOCK)
    mask = j < I
    q = tl.load(yq_ptr + p * I + j, mask=mask, other=0).to(tl.float32)
    s = tl.load(ys_ptr + p * (I // 32) + (j // 32), mask=mask, other=0.0)
    v = q * s
    tl.store(h_ptr + pair * h_stride + j, v.to(h_ptr.dtype.element_ty),
             mask=mask)


@triton.jit
def _export_h_separate_kernel(
    yq_ptr,      # int8  [total, I]
    ys_ptr,      # fp32  [total]      one scale per row
    pair_ptr,    # int32 [total]
    h_ptr,       # bf16/fp16/fp32 [total, h_stride]
    h_stride,
    I: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per routed slot; one scale per row (separate pipeline)."""
    p = tl.program_id(0)
    pair = tl.load(pair_ptr + p)
    s = tl.load(ys_ptr + p)
    j = tl.arange(0, BLOCK)
    mask = j < I
    q = tl.load(yq_ptr + p * I + j, mask=mask, other=0).to(tl.float32)
    tl.store(h_ptr + pair * h_stride + j, (q * s).to(h_ptr.dtype.element_ty),
             mask=mask)


def export_h(
    yq: torch.Tensor,
    ys: torch.Tensor,
    sorted_ids: torch.Tensor,
    h: torch.Tensor,
    ys_stride: int,
    intermediate: int,
    total: int,
) -> None:
    """Dequantise `yq` into `h` in (token, topk) pair order.

    `h` is the caller's buffer, `[total, h.stride(0)]` with the row stride free
    (the delta path uses a slice of the framework's workspace); `yq` is the int8
    activation, `ys` the scales (`ys_stride == 1` per row, else per 32 columns),
    and `sorted_ids` maps a routed slot to its pair index.
    """
    if total == 0:
        return
    block = triton.next_power_of_2(intermediate)
    grid = (total,)
    if ys_stride == 1:
        _export_h_separate_kernel[grid](
            yq, ys, sorted_ids, h, h.stride(0),
            I=intermediate, BLOCK=block,
        )
    else:
        _export_h_fused_kernel[grid](
            yq, ys, sorted_ids, h, h.stride(0),
            I=intermediate, BLOCK=block,
        )
