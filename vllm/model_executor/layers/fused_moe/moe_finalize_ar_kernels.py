# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels behind :mod:`moe_finalize_ar`.

Two launches, no grid barrier, no persistent grid:

1. :func:`store_partial` — one contiguous copy of the local partial into the
   rank's symmetric slot, then the *last* CTA writes the epoch into every peer's
   mailbox. That trick turns "every CTA of this rank is done" into a single
   step, and the arrival is a **push into the peer's memory**, never a poll of it.
2. :func:`reduce_and_normalize` — every CTA waits until all ranks pushed the
   current epoch into *this* rank's mailbox, then does accumulate + residual +
   RMSNorm in one pass.

Why two kernels and not a persistent grid: a CTA spinning in kernel 2 can only
wait on *another GPU* (kernel 1 of a peer rank), so it never competes for a CU
with the producer it is waiting for. That removes the residency requirement
entirely — the property triton-distributed has to buy with a cooperative launch
and a fixed 32-CTA comm grid.

gfx90a constraints, all measured or read in the ISA, all load-bearing:

* **A rank may only poll memory it owns.** The MI200 ISA (§9.1.10) gives a
  ``GLC=1`` load exactly one extra guarantee: it "intentionally misses the GPU
  L1 and reads from L2. If there was a line in the GPU L1 that matched, it is
  invalidated; L2 is reread." That is sufficient for a *local* line, whose home
  is this GPU's L2 — so a peer's remote store over XGMI is in it. It is *not*
  sufficient for a peer's line: rereading our own L2 cache for a line whose home
  is the other GPU is guaranteed nowhere, and it measured as one call in three
  giving up on a flag that already held the right epoch (the first version polled
  the peer's flag). Hence the mailbox push, and ``cache_modifier=".cv"`` on the
  poll. There is no ``SC0``/``SC1`` modifier to reach for on this target, but
  ``tl``'s ``sem``/``scope`` **do** survive the AMD backend: the encoding has no
  scope field, so the *instruction* is the same either way and the scope is
  carried by the L2 control instructions around it (``buffer_wbl2`` for release,
  ``buffer_invl2`` for acquire, and only at ``scope="sys"`` — an ``agent``
  acquire invalidates the L1 alone). Read the sequence, never the atomic alone.
* flags are **int32** in coarse-grained device memory: fp32 atomics on
  fine-grained memory are a silent no-op on MI200.
* the spin is bounded. A peer that never arrives makes its own rows visibly
  wrong (zeros + a poison flag) instead of wedging the worker, because a kernel
  that waits forever never comes back.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Measured on this card, an iteration of the poll costs **315 ns** (a launch that
# spins 2^20 times takes 330 ms), so the bound is chosen in *time*, not in
# iterations: 1 << 16 is **20.6 ms**.
#
# Both sides of that choice are measured. Below it, a peer whose host is merely
# late must not be declared dead — ranks are separate processes and a launch skew
# of milliseconds is ordinary. Above it, a dead peer costs a stall; the previous
# 1 << 26 was 21 s, and the window before this one watched a 30-call loop exceed
# 600 s because of it. 20 ms is the point where a real straggler still fits and a
# corpse does not.
MAX_SPIN_ITERS = 1 << 16


@triton.jit
def _slot_offset(parity, index, SLOT_ELEMS):
    """Element offset of the linear ``index`` inside a rank's ``parity`` slot.

    The **only** place that knows how far apart the two buffers are, and it is
    called by both kernels with the same arguments: the store used to pass the
    bucket capacity as the stride while the reduce multiplied ``parity * M * N``
    by the batch, and `_bucket_tokens` floors at 8, so the two disagreed for any
    batch below the bucket — the normal shape of a decode step. The reduce then
    read a region that had never been written: exactly the odd calls, 50.0 %,
    measured off-engine on this protocol. `index` is a *linear* index inside one
    slot, row-major at the slot's own width, which is also how the store lays its
    contiguous copy out.
    """
    return parity * SLOT_ELEMS + index


@triton.jit
def _store_partial_kernel(
    partial_ptr,
    slot_base_ptr,
    # counter/inbox arrive as tensors, never as a `data_ptr()`: Triton types a
    # Python int as an i64 scalar and then refuses to dereference it
    # (`Pointer argument of store instruction is triton.language.int64`). Only a
    # tensor argument becomes a pointer.
    counter_ptr,
    inbox_ptrs,
    epoch_ptr,
    n_elem,
    SLOT_ELEMS,
    RANK,
    NUM_CTAS: tl.constexpr,
    BLOCK: tl.constexpr,
    TP: tl.constexpr,
):
    pid = tl.program_id(axis=0)

    # The call's epoch is read here and advanced by the last CTA below, entirely
    # on the device. A host-side counter would be baked into a captured decode
    # graph and every replay would reuse it: the peers' mailboxes would already
    # hold it, the poll would succeed before the peer had written, and the
    # reduce would read a previous call's slot. Every CTA of this launch sees the
    # same value because only *our own* last CTA ever bumps it, at the end.
    parity = (tl.load(epoch_ptr) + 1) & 1

    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    tl.store(
        slot_base_ptr + _slot_offset(parity, offs, SLOT_ELEMS),
        tl.load(partial_ptr + offs, mask=mask),
        mask=mask,
    )

    arrived = tl.atomic_add(counter_ptr, 1, sem="release", scope="sys")
    if arrived == NUM_CTAS - 1:
        # Last CTA: reset for the next call, advance the epoch, then tell every
        # rank (this one included) that our slot is ready. Writing into each
        # peer's mailbox is a remote store over XGMI; the reader's poll then
        # hits a line it owns.
        tl.atomic_xchg(counter_ptr, 0, sem="relaxed", scope="sys")
        epoch = tl.atomic_add(epoch_ptr, 1, sem="acq_rel", scope="sys") + 1
        for rank in tl.static_range(TP):
            box = tl.cast(tl.load(inbox_ptrs + rank), tl.pointer_type(tl.int32))
            # An **atomic**, not a plain store: an RMW is performed in the home
            # L2 of the address (the peer's), which is the line the peer's poll
            # reads. A plain remote store is write-allocated in *our* L2 and the
            # peer never sees it — measured: both ranks abandoned 198 of 200.
            tl.atomic_xchg(box + RANK, epoch, sem="release", scope="sys")


@triton.jit
def _reduce_and_normalize_kernel(
    own_inbox_ptr,
    slot_ptrs,
    own_total_ptr,
    residual_ptr,
    weight_ptr,
    normed_ptr,
    residual_out_ptr,
    poison_ptr,
    epoch_ptr,
    M,
    N,
    SLOT_ELEMS,
    eps,
    TP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_SPIN: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    # The peer writes its slot with a plain store, so the arrival does not carry
    # the payload in: `glc` on our load drops the L1 only, and the slot's lines are
    # reused every other call (epoch parity) so a stale copy survives in L2. This
    # value-neutral RMW on a line we own is the acquire that emits `buffer_invl2`,
    # the one instruction which invalidates L2 (scope="agent" stops at the L1).
    tl.atomic_add(poison_ptr, 0, sem="acquire", scope="sys")
    # Advanced by this call's store kernel, which is ordered before us on the
    # stream, so the value is this call's and not a captured constant.
    epoch = tl.load(epoch_ptr)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    n_offsets = tl.arange(0, BLOCK_N)
    out_dtype = normed_ptr.dtype.element_ty
    parity = epoch & 1

    unpublished = 0
    for rank in tl.static_range(TP):
        # **Our own** mailbox, entry `rank`. `.cv` is `glc`, which invalidates the
        # L1 line and rereads our L2 — the home of this address, so the peer's
        # push into it is there. Polling a peer's mailbox instead is what turned
        # one call in three into an abandon: `glc` only rereads *our* L2.
        #
        # The wait is **monotone** and must stay that way. The box is a single
        # int32 that a peer overwrites with its latest epoch, so the value we
        # want is gone the moment the peer publishes the next one: it published
        # ours, moved on, and `value == epoch` can never match again. Measured
        # off-engine on this protocol at the real 80 KiB payload: 97.0 % of calls
        # wrong, locked in after ONE one-call skew, and 76.8 % with the epoch
        # frozen by a captured graph. Accepting `value >= epoch` is sound: a peer
        # that published at least `epoch` has finished writing `epoch`'s payload
        # into the parity slot we are about to read, and it cannot overwrite that
        # slot before our own next store — to reach `epoch + 2` it must first
        # publish `epoch + 1`, which needs our `epoch + 1`, which we push only
        # after this launch has read slot `epoch`. That bound is why the double
        # buffer and the monotone epoch are one mechanism, not two.
        value = tl.load(own_inbox_ptr + rank, cache_modifier=".cv")
        spin = 0
        while value < epoch and spin < MAX_SPIN:
            spin += 1
            value = tl.load(own_inbox_ptr + rank, cache_modifier=".cv")
        if value < epoch:
            unpublished = 1

    if unpublished != 0:
        # A peer is gone. Leave a trace and make the result visibly wrong rather
        # than returning a plausible-looking partial sum.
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
            if HAS_RESIDUAL:
                tl.store(
                    residual_out_ptr + offsets,
                    tl.zeros((BLOCK_M, BLOCK_N), out_dtype),
                    mask=mask,
                )
    elif not HAS_RESIDUAL:
        # The node used as its collective alone: sum the peers into `normed`.
        # No residual to add and nothing to normalize, so the two-pass staging
        # through `own_total` would be paid for a value nobody reads.
        for n0 in range(0, N, BLOCK_N):
            cols = n0 + n_offsets
            mask = row_mask[:, None] & (cols < N)[None, :]
            offsets = rows[:, None] * N + cols[None, :]
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for rank in tl.static_range(TP):
                base = tl.cast(tl.load(slot_ptrs + rank), tl.pointer_type(tl.float32))
                acc += tl.load(
                    base + _slot_offset(parity, offsets, SLOT_ELEMS),
                    mask=mask,
                    other=0.0,
                )
            tl.store(normed_ptr + offsets, acc.to(out_dtype), mask=mask)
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
                base = tl.cast(tl.load(slot_ptrs + rank), tl.pointer_type(tl.float32))
                acc += tl.load(
                    base + _slot_offset(parity, offsets, SLOT_ELEMS),
                    mask=mask,
                    other=0.0,
                )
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


def store_partial(partial: torch.Tensor, workspace) -> None:
    """Publish ``partial`` into this rank's slot and push the epoch to everyone.

    Which of the two slots, and which epoch, are decided on the device: a
    captured decode graph replays a launch with its arguments frozen, so neither
    may come from the host.
    """
    flat = partial.reshape(-1)
    n_elem = flat.numel()
    block = 1024
    grid = triton.cdiv(n_elem, block)
    _store_partial_kernel[(grid,)](
        flat,
        workspace.partial_base,
        workspace.counter,
        workspace.inbox_ptrs,
        workspace.epoch_ptr,
        n_elem,
        # The stride between the two slots, from ONE place. The reduce is handed
        # the same property, so no launch can derive it from its own batch size.
        workspace.slot_elems,
        workspace.tp_rank,
        NUM_CTAS=grid,
        BLOCK=block,
        TP=workspace.tp_size,
        num_warps=4,
    )


def _launch_reduce(
    workspace,
    residual: torch.Tensor | None,
    out: torch.Tensor,
    residual_out: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    max_spin: int,
) -> None:
    M, N = out.shape
    slot_cols, slot_rows = workspace.hidden, workspace.max_tokens
    if slot_cols != N or slot_rows < M:
        # The reduce addresses a slot as `parity * slot_elems + row * N + col`,
        # which is the store's layout only while the width is the slot's own and
        # the rows fit in it. Both are properties of the workspace, so a mismatch
        # is a caller bug, not a shape to adapt to.
        raise ValueError(
            f"reduce shape {(M, N)} does not fit the workspace's "
            f"{workspace.max_tokens} x {workspace.hidden} slot"
        )
    block_m = 1 if M <= 8 else 4
    block_n = min(2048, triton.next_power_of_2(N))
    grid = (triton.cdiv(M, block_m),)
    _reduce_and_normalize_kernel[grid](
        workspace.own_inbox,
        workspace.slot_ptrs,
        workspace.own_total,
        # `residual` / `weight` are absent on the sum-only path; the kernel's
        # HAS_RESIDUAL branch is the only one that dereferences them, so the
        # output tensor stands in for a pointer it never reads.
        out if residual is None else residual,
        out if weight is None else weight,
        out,
        residual_out,
        workspace.poison,
        workspace.epoch_ptr,
        M,
        N,
        workspace.slot_elems,
        eps,
        TP=workspace.tp_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        MAX_SPIN=max_spin,
        HAS_RESIDUAL=residual is not None,
        num_warps=4,
    )


def reduce_and_normalize(
    workspace,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    max_spin: int = MAX_SPIN_ITERS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-reduce the peers' partials, add the residual, RMSNorm — one pass."""
    normed = torch.empty_like(residual)
    residual_out = torch.empty_like(residual)
    _launch_reduce(workspace, residual, normed, residual_out, weight, eps, max_spin)
    # Not checked here on purpose: an .item() per step would cost more than the
    # fusion saves. A timeout makes the rows zeros and sets `workspace.poison`,
    # which the caller's smoke test reads.
    return normed, residual_out


def reduce_partials(
    workspace,
    num_tokens: int,
    hidden: int,
    dtype: torch.dtype,
    max_spin: int = MAX_SPIN_ITERS,
) -> torch.Tensor:
    """The node's collective alone: the peer sum, nothing else.

    Same kernel, so a profile counts these launches with the fused ones. The
    residual add and the RMSNorm are skipped: their only consumer is a caller
    holding a plain residual stream, and the MoE runner holds mHC's four-stream
    mix instead.
    """
    total = torch.empty((num_tokens, hidden), dtype=dtype, device=workspace.device)
    _launch_reduce(workspace, None, total, total, None, 0.0, max_spin)
    return total
