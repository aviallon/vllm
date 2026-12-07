# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels behind :mod:`moe_finalize_ar`.

Two launches, no persistent grid:

1. :func:`store_partial` — one contiguous copy of the local partial into the
   rank's symmetric slot, then the *last* CTA writes the epoch into every peer's
   mailbox. That trick turns "every CTA of this rank is done" into a single
   step, and the arrival is a **push into the peer's memory**, never a poll of it.
2. :func:`reduce_and_normalize` — every CTA waits until all ranks pushed the
   current epoch into *this* rank's mailbox, drops the L2 of the reader, then
   does accumulate + residual + RMSNorm in one pass.

The split is what keeps the *producer* of a flag out of the kernel that waits on
it: a CTA spinning in kernel 2 can only wait on *another GPU* (kernel 1 of a peer
rank), so it never competes for a CU with the producer, and the cross-rank wait
needs no residency. What the reduce **does** need resident is its own grid, and
only for the intra-rank half of the L2 drop (below).

Why the reader has to drop its L2 at all, and why that has to happen *after* the
wait: a peer writes its slot with a plain store, so the arrival does not carry
the payload in. The slot is reused every other call (epoch parity), so the
reader's L2 may still hold the lines it read two calls ago, and ``.cv``/``glc``
only drops the L1. The instruction that drops L2 is ``buffer_invl2``, reached
only through a ``scope="sys"`` acquire.

Two ways to emit it, and the cheap one is measured at **3.8x**:

* **every CTA drops L2** (:data:`INVL_ALL_CTAS`). One line of asm, no
  coordination, no residency — and 44.3 us per 80 KiB call on two MI210s, because
  the flush is paid 104 times a call at 104 CTAs.
* **one CTA drops it, then a grid barrier releases the readers**
  (:data:`INVL_ONE_CTA`). Same instruction, once per call, plus a grid barrier —
  and 11.85 us. This is the form the engine uses; the barrier is why the grid
  has to be fully resident, which is why the launch checks it.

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

import os
import re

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

#: How the reader drops its L2 before it reads a peer's slot.
INVL_ALL_CTAS = 0
INVL_ONE_CTA = 1
#: The mutant: no drop at all. Only reachable through the env override below.
INVL_NONE = 2

# Triton refuses module-level globals inside a `@triton.jit` body unless they are
# `tl.constexpr` *instances*, so the kernel-side copies are declared that way and
# the plain ints above stay usable from Python.
_INVL_ALL_CTAS: tl.constexpr = tl.constexpr(0)
_INVL_ONE_CTA: tl.constexpr = tl.constexpr(1)
_INVL_NONE: tl.constexpr = tl.constexpr(2)

#: `num_warps` for both kernels, so the asm block knows its CTA size (``THREADS``)
#: without a second source of truth.
NUM_WARPS = 4
THREADS_PER_CTA = 64 * NUM_WARPS

#: The env override the window uses to run this node's own variants (a mutation
#: harness must be able to remove the flush or the barrier without a rebuild).
#: Unset in production: the launch picks `INVL_ONE_CTA` when the grid is resident.
INVL_ENV = "VLLM_MOE_FINALIZE_AR_INVL"
_INVL_BY_NAME = {
    "one": INVL_ONE_CTA,
    "all": INVL_ALL_CTAS,
    "none": INVL_NONE,
}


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
def _grid_barrier(
    barrier_ptr,
    target,
    NUM_CTAS: tl.constexpr,
    MAX_SPIN: tl.constexpr,
):
    """Cross a grid barrier. ``target`` is arithmetic, never a reversed sense.

    ``arrive -> atomic_add(cnt, 1)`` once per CTA (measured: a *scalar*
    ``tl.atomic_add`` runs once per CTA, at 1, 2 and 4 warps), ``wait ->
    load(cnt, .cv) >= target``. Each caller passes ``(k+1) * NUM_CTAS``-shaped
    targets, spelled as ``base - NUM_CTAS`` then ``base`` because the grid size
    changes with the batch and the history of grids lives in ``base``.

    The sense-reversing form (reset the counter, flip a generation) was written
    first and does not work: it needs the arrival's *return value* to be uniform
    across the CTA, and Triton only guarantees the atomic runs once per CTA —
    measured, it left ``gen=56, cnt=15`` after 100 barriers on a 42-CTA grid. A
    monotone counter needs neither a leader nor a reset, and a stale read only
    delays the waiter.

    Returns ``1`` if the wait exhausted its bound (only possible on a grid that
    is not resident, which the launch refuses to build), else ``0``. Bounded on
    purpose: a barrier that never returns is indefensible in a worker.
    """
    tl.atomic_add(barrier_ptr, 1, sem="acq_rel", scope="sys")
    spin = 0
    seen = tl.load(barrier_ptr, cache_modifier=".cv", volatile=True)
    while seen < target and spin < MAX_SPIN:
        spin += 1
        seen = tl.load(barrier_ptr, cache_modifier=".cv", volatile=True)
    gave_up = 0
    if seen < target:
        gave_up = 1
    # `s.barrier`: a CTA leaves only once *every* one of its waves has arrived,
    # so "the CTA arrived" means what the counter says it means.
    tl.debug_barrier()
    return gave_up


@triton.jit
def _invalidate_l2(poison_ptr, THREADS: tl.constexpr):
    """Drop this GPU's L2, from every wave of whichever CTA executes this.

    Emitted as inline asm, not as ``tl.atomic_add(ptr, 0, acquire)``, because
    Triton **scalarises a scalar atomic** to one lane of the CTA (measured
    2026-12-06, ``emitScalarAtomic``: ``icmp eq (wave | lane), 0``), and an
    elementwise asm whose operand has one element per thread is executed by all
    of them. `s_waitcnt`` is inside the block: LLVM cannot see that an opaque asm
    string depends on the loads issued before it.

    ``buffer_invl2`` drops the whole L2 of the GPU, which is why one CTA's flush
    is enough for all of them — and why the fold of the result into a value the
    kernel uses is load-bearing: an unused result is elided.
    """
    lanes = tl.arange(0, THREADS).to(tl.int32)
    inv = tl.inline_asm_elementwise(
        asm=(
            "s_waitcnt vmcnt(0)\n"
            "buffer_invl2\n"
            "buffer_wbinvl1_vol\n"
            "s_waitcnt lgkmcnt(0)\n"
            "s_mov_b32 $0, 0"
        ),
        constraints="=r,r",
        args=[lanes],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    if tl.max(inv) > 0:
        tl.atomic_xchg(poison_ptr, 0, sem="relaxed", scope="gpu")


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
    barrier_base_ptr,
    n_elem,
    SLOT_ELEMS,
    RANK,
    REDUCE_CTAS,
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
        # Publish this call's *reduce* plan before anyone can read `epoch`: the
        # reduce's grid changes with the batch (it is `cdiv(M, BLOCK_M)`), so its
        # monotone barrier target cannot be arithmetic without the sum of the
        # grids that came before. This launch is stream-ordered before that
        # reduce, so the value it reads is this call's tail.
        tl.atomic_add(
            barrier_base_ptr,
            tl.cast(2 * REDUCE_CTAS, tl.int64),
            sem="release",
            scope="sys",
        )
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
    barrier_ptr,
    barrier_base_ptr,
    M,
    N,
    SLOT_ELEMS,
    eps,
    TP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_SPIN: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    INVL: tl.constexpr,
    THREADS: tl.constexpr,
):
    pid = tl.program_id(axis=0)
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

    # The reader's L2 has to be dropped **here** — after the wait, inside the
    # call — and not in the prologue. `buffer_invl2` in the prologue runs before
    # the peer has written, so it protects nothing (measured: 0 % effect on the
    # failure rate), and a flush by every CTA costs 44.3 us per 80 KiB call
    # against 11.85 us for one flush plus this barrier.
    if INVL == _INVL_ONE_CTA:
        # `tail` is the tail of this call: the store added `2 * NUM_CTAS`.
        tail = tl.load(barrier_base_ptr)
        # First barrier: every CTA has finished its wait, so the single flush
        # below is ordered after every peer write this rank was waiting for.
        gave_up = _grid_barrier(
            barrier_ptr,
            tail - NUM_CTAS,
            NUM_CTAS=NUM_CTAS,
            MAX_SPIN=MAX_SPIN,
        )
        if gave_up > 0:
            tl.atomic_xchg(poison_ptr, 1, sem="relaxed", scope="sys")
        if pid == 0:
            # `buffer_invl2` empties the whole L2 of the GPU, so one CTA is
            # enough — and the barrier above is what makes "one CTA" legal.
            _invalidate_l2(poison_ptr, THREADS)
        # Second barrier: nobody may read a peer slot before that flush. Drop it
        # and the fast CTAs read lines the flush has not dropped yet.
        gave_up = _grid_barrier(
            barrier_ptr,
            tail,
            NUM_CTAS=NUM_CTAS,
            MAX_SPIN=MAX_SPIN,
        )
        if gave_up > 0:
            tl.atomic_xchg(poison_ptr, 1, sem="relaxed", scope="sys")
    elif INVL == _INVL_ALL_CTAS:
        # The old form, kept for a grid that is not resident: every CTA drops
        # the L2 itself, which needs no coordination and therefore no residency,
        # and costs one flush per CTA per call.
        _invalidate_l2(poison_ptr, THREADS)
    # INVL == INVL_NONE: the mutant — no flush at all, which must read stale
    # slots. Reachable only through the env override the window uses.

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
    may come from the host. The one thing the host does pass is the *reduce's*
    grid, because the reduce is not launched yet and the barrier's monotone
    target needs the sum of the grids that came before.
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
        workspace.barrier_base,
        n_elem,
        # The stride between the two slots, from ONE place. The reduce is handed
        # the same property, so no launch can derive it from its own batch size.
        workspace.slot_elems,
        workspace.tp_rank,
        _reduce_plan(partial.shape[0], partial.shape[1])[2],
        NUM_CTAS=grid,
        BLOCK=block,
        TP=workspace.tp_size,
        num_warps=NUM_WARPS,
    )


def _reduce_plan(M: int, N: int) -> tuple[int, int, int]:
    """``(BLOCK_M, BLOCK_N, grid)`` — the one place that decides the reduce grid.

    The store kernel publishes this grid before the reduce exists, so it has to
    be a pure function of the shapes: both launches call it, and neither may
    derive its half from the other.
    """
    block_m = 1 if M <= 8 else 4
    block_n = min(2048, triton.next_power_of_2(N))
    return block_m, block_n, triton.cdiv(M, block_m)


# ---------------------------------------------------------------------------
# Residency: computed from the kernel's own resources, never assumed
# ---------------------------------------------------------------------------

#: Machine limits of gfx90a, from the ISA and from measurement: 4 SIMDs per CU,
#: 10 wave slots per SIMD, 512 VGPR per SIMD (128 KiB of registers per SIMD, i.e.
#: **512** per lane -- the 256 that circulates is GCN's), 64 KiB of LDS per CU,
#: 2048 threads per CU, 64 lanes per wave.
_SIMD_PER_CU = 4
_WAVES_PER_SIMD = 10
_VGPR_PER_SIMD = 512
_LDS_PER_CU = 64 * 1024
_THREADS_PER_CU = 2048
_WAVE_LANES = 64
_MAX_CTA_PER_CU = 4096


def _ceil4(n: int) -> int:
    """VGPRs are allocated in granules of 4."""
    return (n + 3) & ~3


def resident_cta_cap(*, vgpr: int, lds: int, num_warps: int, num_cu: int) -> int:
    """CTAs this kernel can have co-resident, from its own resource demands.

    Three terms, and the *smallest* wins — not "VGPR first": on RDNA3 the thread
    term is what commands, and a formula that only looked at VGPRs over-estimated
    by 60 % there. Each term is CTAs per CU:

    * VGPR: ``min(10, 512 / ceil4(vgpr))`` waves per SIMD, times 4 SIMDs, divided
      by the waves one CTA occupies;
    * LDS: 64 KiB per CU over what one CTA reserves (unbounded if it asks none);
    * threads: 2048 per CU over the CTA's own ``64 * num_warps``.
    """
    waves_per_cta = num_warps
    waves_by_vgpr = min(_WAVES_PER_SIMD, _VGPR_PER_SIMD // _ceil4(vgpr))
    by_vgpr = waves_by_vgpr * _SIMD_PER_CU // waves_per_cta
    by_lds = _LDS_PER_CU // lds if lds > 0 else _MAX_CTA_PER_CU
    by_threads = _THREADS_PER_CU // (_WAVE_LANES * num_warps)
    return min(by_vgpr, by_lds, by_threads, _MAX_CTA_PER_CU) * num_cu


def kernel_resources(asm: str) -> tuple[int, int]:
    """``(vgpr, lds)`` as the assembler recorded them in the ``.amdgcn`` text."""
    vgpr = re.search(r"next_free_vgpr[:\s]+(\d+)", asm)
    lds = re.search(r"group_segment_fixed_size[:\s]+(\d+)", asm)
    if vgpr is None or lds is None:
        raise RuntimeError(
            "the reduce kernel's resource directives are missing from its "
            ".amdgcn: refusal to guess a residency cap"
        )
    return int(vgpr.group(1)), int(lds.group(1))


#: ``key -> (cap, INVL the cap was measured on)``. Populated on the first launch
#: of a shape, from the artefact that launch produced.
_RESIDENT_CAP: dict[tuple, tuple[int, int]] = {}


def _reduce_cap_key(workspace, M: int, N: int, has_residual: bool) -> tuple:
    block_m, block_n, _ = _reduce_plan(M, N)
    return (
        str(workspace.device),
        block_m,
        block_n,
        int(workspace.tp_size),
        has_residual,
    )


def _env_invl() -> int | None:
    """The window's variant switch, never set in production."""
    raw = os.environ.get(INVL_ENV)
    if not raw:
        return None
    try:
        return _INVL_BY_NAME[raw.strip().lower()]
    except KeyError:
        raise RuntimeError(
            f"{INVL_ENV}={raw!r} is not one of {sorted(_INVL_BY_NAME)}"
        ) from None


def choose_invl(grid: int, cap: int | None, forced: int | None = None) -> int:
    """Pick the L2-drop form, and refuse loudly when the barrier form is not legal.

    ``INVL_ONE_CTA`` needs the whole grid resident: the barrier waits for every
    CTA, so one that is not scheduled yet is never arrived at, and the wait then
    runs its bound out on every call (measured: 41 ms per call for a grid that is
    not co-resident). ``INVL_ALL_CTAS`` needs no coordination at all.
    """
    if forced == INVL_NONE:
        return INVL_NONE
    if forced == INVL_ALL_CTAS:
        return INVL_ALL_CTAS
    if forced == INVL_ONE_CTA and cap is not None and grid > cap:
        raise RuntimeError(
            f"the reduce grid has {grid} CTAs but only {cap} are co-resident "
            f"for this kernel: the grid barrier would never be crossed. "
            f"Set {INVL_ENV}=all, or reduce the grid."
        )
    if forced == INVL_ONE_CTA:
        return INVL_ONE_CTA
    return INVL_ONE_CTA if cap is not None and grid <= cap else INVL_ALL_CTAS


def _device_cu_count(device: torch.device) -> int:
    return int(torch.cuda.get_device_properties(device).multi_processor_count)


def _remember_cap(workspace, key: tuple, compiled, invl: int, grid: int) -> None:
    """Record the cap of the artefact just launched, and refuse a bad one.

    Measured once per (shape, variant): the parse walks the whole `.amdgcn` text, and
    this runs on the MoE layer's hot path — forty times a step.
    """
    previous = _RESIDENT_CAP.get(key)
    if previous is not None and previous[1] == invl:
        return
    asm = getattr(compiled, "asm", None)
    if not asm or "amdgcn" not in asm:
        return
    vgpr, lds = kernel_resources(asm["amdgcn"])
    cap = resident_cta_cap(
        vgpr=vgpr,
        lds=lds,
        num_warps=NUM_WARPS,
        num_cu=_device_cu_count(workspace.device),
    )
    _RESIDENT_CAP[key] = (cap, invl)
    if invl == INVL_ONE_CTA and grid > cap:
        # The cap the *chooser* used came from another artefact (the shape's
        # first launch has to be the one that needs no residency), so this is
        # the authoritative check, and it fires rather than letting a barrier
        # that cannot be crossed poison every call.
        raise RuntimeError(
            f"the reduce kernel needs {grid} co-resident CTAs but its own "
            f"resources allow {cap} ({vgpr} VGPR, {lds} B LDS, "
            f"{NUM_WARPS} warps, {_device_cu_count(workspace.device)} CUs)"
            + (f"; the previous measurement was {previous}" if previous else "")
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
    has_residual = residual is not None
    block_m, block_n, grid = _reduce_plan(M, N)
    key = _reduce_cap_key(workspace, M, N, has_residual)
    cached = _RESIDENT_CAP.get(key)
    cap = cached[0] if cached is not None else None
    invl = choose_invl(grid, cap, forced=_env_invl())
    compiled = _reduce_and_normalize_kernel[(grid,)](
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
        workspace.barrier,
        workspace.barrier_base,
        M,
        N,
        workspace.slot_elems,
        eps,
        TP=workspace.tp_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        MAX_SPIN=max_spin,
        HAS_RESIDUAL=has_residual,
        NUM_CTAS=grid,
        INVL=invl,
        THREADS=THREADS_PER_CTA,
        num_warps=NUM_WARPS,
    )
    _remember_cap(workspace, key, compiled, invl, grid)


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
