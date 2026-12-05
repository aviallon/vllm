# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels behind :mod:`moe_finalize_ar`.

Two launches, no grid barrier, no persistent grid:

1. :func:`store_partial` — one contiguous copy of the local partial into the
   rank's symmetric slot, then the *last* CTA publishes the epoch flag. That
   trick turns "every CTA of this rank is done" into a single release store, so
   the flag write is ordered after all of this rank's data stores.
2. :func:`reduce_and_normalize` — every CTA waits until all peers published the
   current epoch, then does accumulate + residual + RMSNorm in one pass.

Why two kernels and not a persistent grid: a CTA spinning in kernel 2 can only
wait on *another GPU* (kernel 1 of a peer rank), so it never competes for a CU
with the producer it is waiting for. That removes the residency requirement
entirely — the property triton-distributed has to buy with a cooperative launch
and a fixed 32-CTA comm grid.

gfx90a constraints, all measured and load-bearing:

* flags are **int32** in coarse-grained memory: fp32 atomics on fine-grained
  memory are a silent no-op on MI200, so such a flag is simply never seen;
* the peer wait is ``tl.atomic_add(ptr, 0, sem="acquire", scope="sys")``, not a
  plain load: a relaxed load of a peer-written flag carries no acquire, so the
  data can be read before the store is visible. The AMD port of
  triton-distributed hit exactly this (its ``signal_wait_until`` is a relaxed
  system wait) and had to add a system fence afterwards;
* the spin is bounded. A peer that never arrives makes its own rows visibly
  wrong (zeros) instead of wedging the worker, because a kernel that waits
  forever never comes back.

The ``sem``/``scope`` spellings compile on gfx90a (proved by the off-GPU
compile test and re-proved in the GPU probe), and every pointer argument is a
tensor: Triton types a Python ``int`` as a scalar and cannot dereference it.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Long enough for a straggler of a few ms, short enough that a dead peer fails
# the step instead of hanging the worker.
MAX_SPIN_ITERS = 1 << 26


@triton.jit
def _store_partial_kernel(
    partial_ptr,
    slot_ptr,
    # counter/flag arrive as 1-element int32 *tensors*, never as a
    # `data_ptr()`: Triton types a Python int as an i64 scalar and then
    # refuses to dereference it (`Pointer argument of store instruction is
    # triton.language.int64`). Only a tensor argument becomes a pointer.
    counter_ptr,
    flag_ptr,
    epoch,
    n_elem,
    NUM_CTAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    tl.store(slot_ptr + offs, tl.load(partial_ptr + offs, mask=mask), mask=mask)

    # release + system scope: this CTA's stores are visible to peers before the
    # counter bump.
    arrived = tl.atomic_add(counter_ptr, 1, sem="release", scope="sys")
    if arrived == NUM_CTAS - 1:
        # Last CTA: reset for the next call, then publish the epoch.
        tl.atomic_xchg(counter_ptr, 0, sem="relaxed", scope="sys")
        tl.atomic_xchg(flag_ptr, epoch, sem="release", scope="sys")


@triton.jit
def _spin_for_epoch(flag_ptr, epoch, MAX_SPIN: tl.constexpr):
    """Bounded spin on ``flag_ptr``; returns the last value read.

    The bound lives in the loop condition, not in an early ``return``: Triton
    cannot express a ``return`` inside a ``while``/``for`` (this function is
    inlined into the rank loop below). The caller decides success by comparing
    the returned value to ``epoch``, which is also the only place a timeout can
    be turned into the explicit fallback.
    """
    spin = 0
    value = tl.atomic_add(flag_ptr, 0, sem="acquire", scope="sys")
    while value != epoch and spin < MAX_SPIN:
        spin += 1
        value = tl.atomic_add(flag_ptr, 0, sem="acquire", scope="sys")
    return value


@triton.jit
def _reduce_and_normalize_kernel(
    slot_ptrs,
    own_total_ptr,
    flag_ptrs,
    residual_ptr,
    weight_ptr,
    normed_ptr,
    residual_out_ptr,
    poison_ptr,
    epoch,
    M,
    N,
    eps,
    TP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_SPIN: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    n_offsets = tl.arange(0, BLOCK_N)
    out_dtype = normed_ptr.dtype.element_ty

    unpublished = 0
    for rank in tl.static_range(TP):
        flag_ptr = tl.cast(tl.load(flag_ptrs + rank), tl.pointer_type(tl.int32))
        if _spin_for_epoch(flag_ptr, epoch, MAX_SPIN) != epoch:
            unpublished = 1

    if unpublished != 0:
        # A peer is gone. Leave a trace and make the result visibly wrong
        # rather than returning a plausible-looking partial sum.
        tl.atomic_xchg(poison_ptr, 1, sem="relaxed", scope="sys")
        for n0 in range(0, N, BLOCK_N):
            cols = n0 + n_offsets
            mask = row_mask[:, None] & (cols < N)[None, :]
            offsets = rows[:, None] * N + cols[None, :]
            tl.store(
                normed_ptr + offsets,
                tl.zeros((BLOCK_M, BLOCK_N), out_dtype),
                mask=mask,
            )
            tl.store(
                residual_out_ptr + offsets,
                tl.zeros((BLOCK_M, BLOCK_N), out_dtype),
                mask=mask,
            )
    else:
        # Pass 1: accumulate the peers, add the residual, accumulate squares.
        # The value is materialized once in this rank's own total slot, so pass
        # 2 never re-reads a peer.
        square_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for n0 in range(0, N, BLOCK_N):
            cols = n0 + n_offsets
            mask = row_mask[:, None] & (cols < N)[None, :]
            offsets = rows[:, None] * N + cols[None, :]
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for rank in tl.static_range(TP):
                peer = tl.cast(tl.load(slot_ptrs + rank), tl.pointer_type(tl.float32))
                acc += tl.load(peer + offsets, mask=mask, other=0.0)
            acc += tl.load(residual_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            tl.store(own_total_ptr + offsets, acc, mask=mask)
            square_sum += tl.sum(tl.where(mask, acc * acc, 0.0), axis=1)

        inv_rms = 1.0 / tl.sqrt(square_sum / N + eps)

        # Pass 2: scale and store, reading back from this rank's own slot.
        for n0 in range(0, N, BLOCK_N):
            cols = n0 + n_offsets
            col_mask = cols < N
            mask = row_mask[:, None] & col_mask[None, :]
            offsets = rows[:, None] * N + cols[None, :]
            values = tl.load(own_total_ptr + offsets, mask=mask, other=0.0)
            gain = tl.load(weight_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            tl.store(
                normed_ptr + offsets,
                (values * inv_rms[:, None] * gain[None, :]).to(out_dtype),
                mask=mask,
            )
            tl.store(residual_out_ptr + offsets, values.to(out_dtype), mask=mask)


def store_partial(partial: torch.Tensor, workspace, epoch: int) -> None:
    """Publish ``partial`` into this rank's slot and set the epoch flag."""
    flat = partial.reshape(-1)
    n_elem = flat.numel()
    block = 1024
    grid = triton.cdiv(n_elem, block)
    _store_partial_kernel[(grid,)](
        flat,
        workspace.own_partial.reshape(-1),
        workspace.counter,
        workspace.own_flag,
        epoch,
        n_elem,
        NUM_CTAS=grid,
        BLOCK=block,
        num_warps=4,
    )


def reduce_and_normalize(
    workspace,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    epoch: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-reduce the peers' partials, add the residual, RMSNorm — one pass."""
    M, N = residual.shape
    normed = torch.empty_like(residual)
    residual_out = torch.empty_like(residual)
    poison = workspace.poison

    block_m = 1 if M <= 8 else 4
    block_n = min(2048, triton.next_power_of_2(N))
    grid = (triton.cdiv(M, block_m),)
    _reduce_and_normalize_kernel[grid](
        workspace.slot_ptrs,
        workspace.own_total,
        workspace.flag_ptrs,
        residual,
        weight,
        normed,
        residual_out,
        poison,
        epoch,
        M,
        N,
        eps,
        TP=workspace.tp_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        MAX_SPIN=MAX_SPIN_ITERS,
        num_warps=4,
    )
    # Not checked here on purpose: an .item() per step would cost more than the
    # fusion saves. A timeout makes the rows zeros and sets `workspace.poison`,
    # which the caller's smoke test reads.
    return normed, residual_out
