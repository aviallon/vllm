# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grouped INT8 ``wo_a`` projection for DeepSeek-V4.1.

``wo_a`` is a block-diagonal projection, not a dense GEMM:
``out[t, g, r] = sum_k a[t, g, k] * W[g, r, k]`` over ``G`` groups. ROCm's
correctness path used to dequantize the checkpoint's MXFP8 ``wo_a`` to bf16
once and read it as bf16 through ``torch.einsum`` -- two bytes per parameter on
every step, for a GEMM whose arithmetic intensity at decode batch is about one.
CDNA2 has no FP8 unit, so the checkpoint bytes cannot be fed to the tensor
cores as they are; INT8 they can (``v_mfma_i32_16x16x16i8``), which halves the
weight traffic.

Layout of the quantized operands, and why the group axis survives:

* ``a`` is ``[T, G * K]`` int8 with one scale per ``(token, group)`` row, so a
  group's K slice is contiguous and carries its own scale;
* ``W`` is ``[G * R, K]`` int8, row-major, with one scale per output channel --
  the shape the int8 scaled_mm kernels keep in *storage* while exposing it
  transposed as ``[K, N]``;
* output columns are group-major, so a ``BLOCK_N`` tile never straddles two
  groups as long as ``R % BLOCK_N == 0``, and picks its group's slice of ``a``
  from the tile index alone. Nothing is permuted: ``wo_a_int8_row_major``
  checks the shapes rather than trusting them.

This module deliberately imports neither vLLM nor its compiled extensions: the
kernel body is executed on CPU by Triton's interpreter in
``tests/kernels/test_dsv41_int8_wo_a_bmm_interpreted.py``, which loads it from
this file. The custom-op wrapper (which needs the device quantizer) lives in
``rocm_aiter_mla_sparse.py``, beside the MXFP8 variant it mirrors.
"""

import torch
import triton
import triton.language as tl


def wo_a_int8_row_major(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    n_groups: int,
    o_lora_rank: int,
    group_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[G * R, K]`` int8 weight and ``[G * R]`` scale from the kernel's layout.

    ``weight`` is the layer parameter *as the int8 scaled_mm kernels leave it*:
    transposed to ``[K, N]`` with strides ``(1, K)``. Its storage order is still
    row-major ``[N, K]``, so ``.t()`` is a view and not a copy -- asserted here,
    because the whole point of the INT8 path is not to materialize a second
    weight. Call it with the untransposed parameter and the shape check below
    fires: a ``.view`` on the ``[K, N]`` form fails on the strides, and a
    ``.reshape`` would succeed with the group and rank axes silently swapped.
    """
    if weight.dtype is not torch.int8:
        raise ValueError(f"expected an int8 weight, got {weight.dtype}")
    row_major = weight.t()
    expected = (n_groups * o_lora_rank, group_dim)
    if tuple(row_major.shape) != expected:
        raise ValueError(
            "wo_a int8 weight is not in the scaled_mm layout: expected "
            f"{expected} after the transpose, got {tuple(row_major.shape)} "
            f"(parameter shape {tuple(weight.shape)})"
        )
    if not row_major.is_contiguous():
        raise ValueError(
            "wo_a int8 weight transposes to a non-contiguous tensor; the "
            "scaled_mm kernels store it row-major, so this is a layout bug"
        )
    return row_major, weight_scale.reshape(-1)


def int8_wo_a_bmm_config(num_tokens: int, n_groups: int) -> tuple[int, ...]:
    """(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages), keyed on the work.

    A heuristic table, and NON VÉRIFIÉ on the gain: it mirrors the MXFP8
    variant's tiers (same work tiers, int8-halved tiles) so that neither arm can
    be flattered by a tile choice. ``BLOCK_N`` must divide ``o_lora_rank`` so a
    tile stays inside one group; ``BLOCK_K`` must divide ``group_dim``.
    Autotuning this family is the last lever of the campaign, not the first.
    """
    work = num_tokens * n_groups
    if work <= 64:
        return 16, 32, 1024, 2, 3
    if work <= 128:
        return 32, 32, 1024, 2, 3
    if work <= 256:
        return 32, 64, 512, 2, 3
    if work <= 512:
        return 64, 64, 512, 4, 3
    if work <= 1024:
        return 64, 64, 512, 4, 2
    if work <= 2048:
        return 64, 128, 256, 4, 2
    if work <= 4096:
        return 128, 128, 256, 8, 2
    return 128, 128, 256, 4, 2


@triton.jit
def _int8_wo_a_bmm_kernel(
    a_ptr,  # [T, G * K] int8
    as_ptr,  # [T, G] fp32, one scale per (token, group) row
    w_ptr,  # [G * R, K] int8, row-major
    ws_ptr,  # [G * R] fp32, one scale per output channel
    out_ptr,  # [T, G * R] bf16
    num_tokens,
    stride_at,
    stride_ast,
    stride_wn,
    stride_out,
    R: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    # Output columns are group-major and R % BLOCK_N == 0, so a tile never
    # straddles two groups and its A slice is selected by the tile index.
    group = (pid_n * BLOCK_N) // R
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < num_tokens
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_at + (group * K + offs_k)[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for _ in range(K // BLOCK_K):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0)
        w = tl.load(w_ptrs)
        acc = tl.dot(a, w.T, acc, out_dtype=tl.int32)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    a_s = tl.load(as_ptr + offs_m * stride_ast + group, mask=m_mask, other=0.0)
    w_s = tl.load(ws_ptr + offs_n)
    out = acc.to(tl.float32) * a_s[:, None] * w_s[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * stride_out + offs_n[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None],
    )


def int8_wo_a_bmm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    n_groups: int,
    o_lora_rank: int,
) -> torch.Tensor:
    """``out[t, g, :] = a[t, g, :] @ W[g].T`` in int8, bf16 out.

    ``a`` is the [T, G * K] int8 attention output and ``a_scale`` its [T, G]
    per-row scales; ``weight``/``weight_scale`` are the layer's int8 parameter
    and per-channel scale, in the scaled_mm layout.
    """
    if a.dim() != 2:
        raise ValueError(f"expected a [T, G * K] int8 activation, got {a.shape}")
    num_tokens, width = a.shape
    if width % n_groups != 0:
        raise ValueError(
            f"activation width {width} is not a multiple of n_groups={n_groups}"
        )
    group_dim = width // n_groups
    out = torch.empty(
        (num_tokens, n_groups * o_lora_rank), dtype=torch.bfloat16, device=a.device
    )
    if num_tokens == 0:
        return out
    # The kernel walks the output channels flat, so it wants the [G * R, K]
    # row-major view and its own row stride, not the 3-D grouping.
    row_major, scale1d = wo_a_int8_row_major(
        weight, weight_scale, n_groups, o_lora_rank, group_dim
    )

    block_m, block_n, block_k, num_warps, num_stages = int8_wo_a_bmm_config(
        num_tokens, n_groups
    )
    assert o_lora_rank % block_n == 0, (
        f"BLOCK_N={block_n} does not divide o_lora_rank={o_lora_rank}; a tile "
        "would straddle two groups"
    )
    assert group_dim % block_k == 0, (
        f"BLOCK_K={block_k} does not divide the group dim {group_dim}"
    )
    grid = (n_groups * o_lora_rank // block_n, triton.cdiv(num_tokens, block_m))
    _int8_wo_a_bmm_kernel[grid](
        a,
        a_scale,
        row_major,
        scale1d,
        out,
        num_tokens,
        a.stride(0),
        a_scale.stride(0),
        row_major.stride(0),
        out.stride(0),
        R=o_lora_rank,
        K=group_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
