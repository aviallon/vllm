# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One launch for a dense LoRA linear: shrink and expand in the same kernel.

Punica's dense path materialises the rank-dim intermediate in a global fp32
buffer, so an adapted module costs three launches (zero the buffer, shrink,
expand). At decode batch sizes that intermediate is a handful of floats per
token, so the buffer trips are pure latency: on a 40-layer model with a narrow
adapter the launches, not the arithmetic, are what a step pays for.

This kernel keeps the intermediate in registers, exactly like the in-tree
one-shot MoE kernel (``fused_moe_lora_op._fused_moe_lora_one_shot_kernel``),
whose shrink/expand structure it copies. The arithmetic is unchanged from the
two-kernel path: the shrink accumulates in fp32, is scaled there, is cast to the
LoRA dtype, and the expand adds its result to the output in that dtype -- the
same sequence ``do_shrink_kernel`` + ``do_expand_kernel`` performs, so a test
pins the two against each other at a tolerance.

It is not a drop-in for every shape: the kernel recomputes the shrink per output
tile, so the caller keeps the two-kernel path for ranks the register-resident
intermediate cannot hold, and for dtype mixes the kernel does not carry. A cold
module (one the active adapter has no weights for) exits before that
recomputation at any batch size, which is what keeps a prefill from paying for
403 modules it does not need.
"""

import torch

from vllm.lora.ops.triton_ops.utils import _get_lora_a_ptr, _get_lora_b_ptr
from vllm.triton_utils import HAS_TRITON, tl, triton

MIN_BLOCK_M = 16
"""tl.dot needs at least 16 rows; a decode batch is smaller than that."""

MAX_RANK = 64
"""Rank the fp32 (BLOCK_M, BLOCK_R) intermediate holds without rank tiling."""



@triton.jit
def _lora_linear_kernel(
    x_ptr,
    lora_a_ptrs,
    lora_b_ptrs,
    out_ptr,
    token_indices_sorted_by_lora_ids,
    num_tokens_per_lora,
    lora_token_start_loc,
    lora_ids,
    slot_used_ptr,
    slice_start_loc,
    output_hs_ptr,
    scaling,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_a_lora,
    stride_a_k,
    stride_a_r,
    ls_d0_ptr,
    ls_d1_ptr,
    ls_d2_ptr,
    stride_om,
    stride_on,
    NPID_FACTOR: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    RANK: tl.constexpr,
    NUM_SLICES: tl.constexpr,
    SAME_STRIDE: tl.constexpr,
    EVEN_K: tl.constexpr,
    ADD_INPUTS: tl.constexpr,
    HAS_SLOT_USED: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    pid_n_outer = pid % NPID_FACTOR
    pid_m = pid // NPID_FACTOR
    slice_id = tl.program_id(axis=1)
    lora_idx = tl.program_id(axis=2)

    lora_id = tl.load(lora_ids + lora_idx)
    if lora_id == -1:
        # No adapter on any token of this slot.
        return
    # A module with no weights for the adapter in this slot contributes nothing,
    # and most wrapped modules are cold for a narrow adapter.
    if HAS_SLOT_USED and tl.load(slot_used_ptr + lora_idx) == 0:
        return

    lora_m_size = tl.load(num_tokens_per_lora + lora_idx)
    cta_m_offset = pid_m * BLOCK_M
    if cta_m_offset >= lora_m_size:
        return

    # The B-side strides and widths are either shared by every slice (ints) or
    # read per slice (device tensors), as in `_lora_expand_kernel`.
    if SAME_STRIDE:
        cur_b_lora = ls_d0_ptr
        cur_b_n = ls_d1_ptr
        cur_b_r = ls_d2_ptr
    else:
        cur_b_lora = tl.load(ls_d0_ptr + slice_id)
        cur_b_n = tl.load(ls_d1_ptr + slice_id)
        cur_b_r = tl.load(ls_d2_ptr + slice_id)

    if NUM_SLICES == 1:
        cur_a_ptr = lora_a_ptrs
        cur_b_ptr = lora_b_ptrs
        n_slice = N
        slice_start = slice_start_loc
    else:
        cur_a_ptr = tl.load(lora_a_ptrs + slice_id).to(
            tl.pointer_type(out_ptr.dtype.element_ty)
        )
        cur_b_ptr = tl.load(lora_b_ptrs + slice_id).to(
            tl.pointer_type(out_ptr.dtype.element_ty)
        )
        n_slice = N if SAME_STRIDE else tl.load(output_hs_ptr + slice_id)
        slice_start = tl.load(slice_start_loc + slice_id)

    # Tokens of this slot, in the order both the shrink and the expand read.
    offs_m = tl.arange(0, BLOCK_M)
    m_mask = offs_m < lora_m_size - cta_m_offset
    row_start = tl.load(lora_token_start_loc + lora_idx) + cta_m_offset
    rows = tl.load(
        token_indices_sorted_by_lora_ids + row_start + offs_m, mask=m_mask, other=0
    ).to(tl.int64)

    # SHRINK: tmp[BLOCK_M, BLOCK_R] = scale * (x @ A^T), fp32 registers.
    offs_r = tl.arange(0, BLOCK_R)
    rank_mask = offs_r < RANK
    safe_offs_r = tl.where(rank_mask, offs_r, 0)
    offs_k = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + rows[:, None] * stride_xm + offs_k[None, :] * stride_xk
    a_ptrs = (
        cur_a_ptr
        + lora_id * stride_a_lora
        + offs_k[:, None] * stride_a_k
        + safe_offs_r[None, :] * stride_a_r
    )

    tmp = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    if EVEN_K:
        for _ in range(0, K, BLOCK_K):
            x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
            a = tl.load(a_ptrs, mask=rank_mask[None, :], other=0.0)
            tmp += tl.dot(x, a)
            x_ptrs += BLOCK_K * stride_xk
            a_ptrs += BLOCK_K * stride_a_k
    else:
        for kb in range(0, K, BLOCK_K):
            k_mask = offs_k < K - kb
            x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            a = tl.load(a_ptrs, mask=k_mask[:, None] & rank_mask[None, :], other=0.0)
            tmp += tl.dot(x, a)
            x_ptrs += BLOCK_K * stride_xk
            a_ptrs += BLOCK_K * stride_a_k
    tmp_typed = (tmp * scaling).to(out_ptr.dtype.element_ty)

    # EXPAND: out += tmp @ B^T, over the N range this program owns.
    n_per_outer = tl.cdiv(n_slice, NPID_FACTOR)
    n_lo = pid_n_outer * n_per_outer
    n_hi = tl.minimum(n_lo + n_per_outer, n_slice)

    for n_start in range(n_lo, n_hi, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        n_mask = offs_n < n_hi
        wb_ptrs = (
            cur_b_ptr
            + lora_id * cur_b_lora
            + safe_offs_r[:, None] * cur_b_r
            + offs_n[None, :] * cur_b_n
        )
        b = tl.load(wb_ptrs, mask=rank_mask[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(tmp_typed, b).to(out_ptr.dtype.element_ty)

        out_ptrs = (
            out_ptr
            + rows[:, None] * stride_om
            + (slice_start + offs_n)[None, :] * stride_on
        )
        out_mask = m_mask[:, None] & n_mask[None, :]
        if ADD_INPUTS:
            acc += tl.load(out_ptrs, mask=out_mask, other=0.0)
        tl.store(out_ptrs, acc, mask=out_mask)


def _npid_factor(n_slice: int) -> int:
    """How many programs share the N range of one (slice, LoRA) pair.

    Independent of the batch size for the same reason `_supports_one_shot` is:
    it feeds the grid, and only the grid may depend on a traced size.
    """
    return max(1, min(8, triton.cdiv(n_slice, 256)))


def _lora_linear_one_shot(
    inputs: torch.Tensor,
    lora_a_weights: list[torch.Tensor],
    lora_b_weights: list[torch.Tensor],
    output_tensor: torch.Tensor,
    token_lora_mapping: torch.Tensor,
    token_indices_sorted_by_lora_ids: torch.Tensor,
    num_tokens_per_lora: torch.Tensor,
    lora_token_start_loc: torch.Tensor,
    lora_ids: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    num_active_loras: torch.Tensor,
    scaling: float,
    output_slices: list[int],
    offset_start: int = 0,
    add_inputs: bool = True,
    slot_used: torch.Tensor | None = None,
) -> None:
    """Shrink and expand in one launch, with the same contract as Punica.

    Semantics, for slice i owning the `output_slices[i]` columns at
    `slice_start[i]`: y[:, o:o+N] (+)= scale * (x @ A_i^T) @ B_i^T, with A
    stacked [lora, rank, K] and B [lora, N, rank].
    """
    assert inputs.size(0) == 0 or inputs.size(1) == lora_a_weights[0].size(-1)
    assert output_tensor.is_contiguous()
    assert lora_a_weights[0].dtype == output_tensor.dtype
    assert slot_used is None or slot_used.numel() >= lora_ids.numel()
    assert len(lora_a_weights) == len(lora_b_weights) == len(output_slices)
    # Both exits live here rather than in the caller: `add_lora_linear` is traced,
    # and a host read of a data-dependent value there cannot be guarded on.
    if no_lora_flag_cpu.item() or inputs.size(0) == 0:
        return

    M = inputs.size(0)
    K = lora_a_weights[0].size(-1)
    rank = lora_a_weights[0].size(-2)

    # A is stacked as [lora, rank, K]: `_get_lora_a_ptr` yields the lora, rank
    # and K strides in that order.
    lora_ptr_tensor, stride_a_lora, stride_a_r, stride_a_k = _get_lora_a_ptr(
        lora_a_weights, inputs.device
    )
    (
        slice_start_loc,
        lora_ptr_b,
        ls_d0,
        ls_d1,
        ls_d2,
        output_hs,
        same_stride,
        max_n,
    ) = _get_lora_b_ptr(lora_b_weights, offset_start, inputs.device)

    block_r = max(MIN_BLOCK_M, triton.next_power_of_2(rank))
    # Fixed at the tl.dot minimum: M is a decode batch, so one row tile covers
    # it and keeps the compiled kernel independent of the batch.
    block_m = MIN_BLOCK_M
    block_n = 256 if max_n >= 256 else max(MIN_BLOCK_M, triton.next_power_of_2(max_n))
    block_k = 128
    num_tiles_m = triton.cdiv(M, block_m)
    npid = _npid_factor(max_n)

    grid = (num_tiles_m * npid, len(lora_a_weights), int(num_active_loras.item()))
    _lora_linear_kernel[grid](
        inputs,
        lora_ptr_tensor,
        lora_ptr_b,
        output_tensor,
        token_indices_sorted_by_lora_ids,
        num_tokens_per_lora,
        lora_token_start_loc,
        lora_ids,
        lora_ids if slot_used is None else slot_used,
        slice_start_loc,
        output_hs,
        scaling,
        max_n,
        K,
        inputs.stride(0),
        inputs.stride(1),
        stride_a_lora,
        stride_a_k,
        stride_a_r,
        ls_d0,
        ls_d1,
        ls_d2,
        output_tensor.stride(0),
        output_tensor.stride(1),
        npid,
        block_m,
        block_n,
        block_k,
        block_r,
        rank,
        len(lora_a_weights),
        same_stride,
        K % block_k == 0,
        add_inputs,
        slot_used is not None,
        num_warps=4,
        num_stages=2,
    )


def _supports_one_shot(
    inputs: torch.Tensor,
    lora_a_weights: list[torch.Tensor],
    lora_b_weights: list[torch.Tensor],
) -> bool:
    """Whether this site can take the one-shot kernel at all.

    Deliberately independent of the batch size: the choice is made while the
    model is traced, and a compiled piece is traced at a mock token count (the
    top of its range) while it is captured and replayed at a much smaller one --
    with backed dynamic shapes and `evaluate_guards` off, a batch-size test taken
    at trace time is baked and would send every decode step down the two-kernel
    path. Batch-dependent cost is handled inside the kernel (the `slot_used`
    guard makes a cold module free at any batch size) and in the grid, which is
    computed at capture, where the token count is concrete.
    """
    if not HAS_TRITON:
        return False
    rank = lora_a_weights[0].size(-2)
    if rank > MAX_RANK:
        return False
    dtype = lora_a_weights[0].dtype
    if dtype not in (torch.float16, torch.bfloat16) or inputs.dtype != dtype:
        return False
    return all(w.dtype == dtype for w in (*lora_a_weights, *lora_b_weights))


try:
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="lora_linear_one_shot",
        op_func=_lora_linear_one_shot,
        mutates_args=["output_tensor"],
    )
    lora_linear_one_shot = torch.ops.vllm.lora_linear_one_shot
except (AttributeError, ImportError):
    lora_linear_one_shot = _lora_linear_one_shot
