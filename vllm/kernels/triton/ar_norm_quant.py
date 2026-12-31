# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton fused residual-add + RMSNorm + per-token int8 quant (v2 "norm+quant"),
and its one-shot two-rank all-reduce variant (the "3-way": AR + norm + quant in
a single Triton kernel).

Numeric contract (research/ar-rms-quant-v2-spec-2026-10-22.md section 3.2) --
the target is the chain the engine *executes* at the w8a8 decode sites:

    x_f    = bf16(fp32(x_self) + fp32(x_peer))   # AR output, bf16 (no peer: x)
    s      = fp32(x_f) + fp32(residual)          # residual add IN FP32
    res_out = bf16(s)                            # residual rounded HERE
    var    = mean_over_hidden(s * s)             # fp32, non-rounded values
    y      = s * rsqrt(var + eps) * w_fp32       # weight is fp32 (Gemma 1+w)
    y_bf16 = bf16(y)                             # single norm output rounding
    amax   = max_over_hidden(|y_bf16|)           # order independent
    scale  = amax / 127                          # NO clamp
    inv_s  = 0 if amax == 0 else 127 / amax      # zero special-case, 1 division
    q      = clamp(rint(y_bf16 * inv_s), -128, 127)   # nearbyint, half-to-even

Only the reduction order of ``var`` (class-3, ~1e-7) and the ``rsqrt``
primitive may differ from the baseline: the baseline's ``torch.rsqrt`` is
inductor-compiled, and pinning its exact lowering against ours
(``tl.math.rsqrt`` -> ``v_rsq_f32``) is the still-open S0 item (REPORT
section 2). Everything else is bit-exact by construction.

This mirrors, expression for expression, the native
``vllm/ir/ops/layernorm.py::fused_add_rms_norm`` decomposition followed by
``_C.dynamic_scaled_int8_quant`` (``csrc/libtorch_stable/quantization/w8a8/
int8/scaled_quant.cu``: ``scale_out = absmax/127`` without clamp,
``inv_s = (absmax == 0) ? 0 : 127/absmax``, ``float_to_int8_rn`` =
``nearbyint`` + saturate). Only the reduction order of ``var`` can differ
(class-3 divergence, ~1e-7); the quant path is bit-exact given identical
``y_bf16`` (amax/scale/inv_s are order independent).

The one-shot all-reduce path uses the data shape proven on gfx90a by the
2026-10-22 micro-experiment (research/ar-rms-quant-v2-spec-2026-10-22.md
section 1.5): each rank *publishes* its row with a plain LOCAL store into its
own symmetric slot, releases a per-row int32 flag with
``atomic_xchg(sem="release", scope="sys")``, spins on the peer's flag with
``atomic_add(0, sem="acquire", scope="sys")`` (the non-hoistable spin form),
then *loads* the peer's row (the proven direction -- plain peer STORES were
anomalous in the probe, peer loads were exact). All flags/accumulators are
integers: MI200 Infinity Fabric has NO FP32 atomic add (silent NOP). The
sequence number is derived IN-KERNEL from the persistent flag slot, never
passed as an argument -- a baked scalar would be captured in the CUDA graph
and replay #2+ would sail through the barrier on a stale sequence.

Rank count (TP=2 and TP=4, one hive each): the staging buffer is a RING of
``peers = world_size - 1`` slots per rank, indexed by ``seq % peers``, with
one publish flag per ``(slot, row)``. At TP=2 that is one slot -- byte for
byte the mono-slot behaviour measured on 2026-10-22 -- and at TP=4 it is three
slots, so a peer up to two calls behind still finds ITS slot intact instead
of reading the next call's data. The ring is a BOUND, not a proof: a peer
exactly ``peers`` calls behind lands on the same slot carrying ``seq -/+ peers``
and the ``!=`` spin hangs it loudly rather than letting it read silently wrong
data. Reporting the C++ ``barrier_at_end`` (WAIT B) into this kernel would
close the window entirely, but it costs a full second cross-rank round -- the
same barrier latency the kernel exists to remove -- so it is deliberately NOT
done (see ``PEERS_MAX``).
"""

import threading
from typing import Any

import torch
import triton
import triton.language as tl

from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# rounding primitive: half-to-even (FE_TONEAREST), the ROCm form of
# ``float_to_int8_rn``'s std::nearbyint. tl.math has no rint in Triton 3.8;
# libdevice is the documented lowering of llvm rint/nearbyint on both backends.
# ---------------------------------------------------------------------------
try:
    from triton.language.extra.hip.libdevice import nearbyint as _nearbyint
except ImportError:  # pragma: no cover - non-ROCm toolchains
    from triton.language.extra.cuda.libdevice import nearbyint as _nearbyint

# Fused-regime row bound. The spec borrowed the one-stage custom-AR bound
# (kMaxBlocks=80); the real decode universe of this deployment is bounded by
# max_num_seqs (128) and by the captured decode graphs (cudagraph_capture_sizes
# ends at 256), while prefill/mixed chunks run up to max_num_batched_tokens
# (4096). Sizing the comm buffers for 256 rows covers EVERY captured decode
# graph with the fused kernel (peers x 256 x hidden x 2 bytes per rank: 1 MiB
# at TP=2, 7,5 MiB at TP=4 for hidden=5120) and leaves only prefill-scale
# calls on the exact-chain fallback. At 80, the fallback would have taken
# c96..c256 decode -- and the eager fallback chain costs ~7 extra launches per
# site vs the compiled baseline (measured cost model, 2026-10-22).
MAX_ROWS = 256
"""Decode-only regime bound (matches the one-stage custom-AR limit)."""

FUSE_MAX_ROWS = 32
"""Measured fused-regime row bound (research/ar-vol-count-2026-10-25, ETAPE-B3).

Above this bound the one-stage kernel is SLOWER than the chain it replaces
(serie M, 2026-10-25, 128 rows: 31.29 vs 27.74 us/call, +2.3% end-to-end at
c128), so the AR op takes the fused path at rows <= 32 only and answers with
the TWO-STAGE chain above (all-reduce + the rank-local norm+quant kernel of
``triton_norm_quant_int8``, same expressions). The decode universe stays
covered without the eager chain -- whose ~7 extra launches per site are
themselves a regression (measured cost model 2026-10-22).

``MAX_ROWS`` above is the COMM-BUFFER capacity; this is the PROFITABLE
regime. Two different facts sharing one kernel."""

FLAG_STRIDE_BYTES = 128
"""Padding between per-row flags (AITER Signal layout: flags must not share a
cache line -- the 2026-10-22 probe's data-then-flag anomaly tracked a
req/ack/data set sharing 16-byte allocation granularity)."""

PEERS_MAX = 3
"""Ring depth ceiling: ``peers = world_size - 1``.

TP=2 -> 1 peer, one ring slot: the mono-slot behaviour measured on 2026-10-22,
unchanged byte for byte. TP=4 -> 3 peers, three ring slots. TP=4 is EXACTLY
one hive on this machine -- every pair one XGMI hop at 81 GB/s, no cross-hive
-- which is what makes the widening sensible at all; TP=8 spans two hives and
declines in ``_local_readiness`` before a buffer is allocated.

The ring is what bounds the buffer reuse, and the bound is provable from the
barrier that is already in the kernel:

* skew ``k < peers`` calls: I write slot ``(n + k) % peers``, which is NOT
  the slot the straggler is about to read, so it finds ITS slot carrying ITS
  ``seq`` and proceeds -- correct, and it never waits;
* skew ``k = peers`` (the ring turned under the reader): the slot it reads now
  carries ``seq -/+ peers``, which is not its ``seq``, so the existing
  ``while v != seq`` spin HANGS it loudly. Reading another call's data --
  silent corruption -- is exactly what ``!=`` (rather than the spec's ``<``)
  forbids, and the rotation is what keeps that check reachable instead of
  letting it be satisfied one call too late.

Reporting WAIT B (``barrier_at_end``, ``csrc/custom_all_reduce.cuh:96``) into
this kernel would close the window outright and is deliberately NOT done: it
costs a second full cross-rank round -- the same barrier latency (~25-57
us/appel, the dominant term of the 60,0 us the kernel exists to remove) --
on top of the arrival barrier already paid. Doubling the per-call cost to
protect a 1,0-3,4 ms/pas ceiling costs more than the ceiling. The ring costs
ONE local store and ONE modulo per row and keeps the whole budget; its price
is a bounded window (peers - 1 calls) instead of a proof."""

_NUM_WARPS = 8


@triton.jit
def _ar_row(
    x_ptr,
    peer0_p,
    peer1_p,
    peer2_p,
    row,
    stride_x,
    slot_off,
    offs,
    m,
    NP: tl.constexpr,
):
    """``x_f`` of one block of one row: the all-reduce half of the contract.

    NP == 0 returns ``x`` itself (no AR at all). NP >= 1 sums my block and the
    NP peer blocks in fp32 and rounds ONCE to bf16, the executed baseline's
    ``bf16(all_reduce(x))``: the fp32 accumulation order (self, then peers in
    index order) is the class-3 divergence against NCCL's own tree order
    (~1e-7), the only place this kernel may differ.
    """
    if NP:
        acc = tl.load(
            x_ptr + row * stride_x + offs, mask=m, other=0.0
        ).to(tl.float32)
        acc += tl.load(peer0_p + slot_off + offs, mask=m, other=0.0).to(
            tl.float32
        )
        if NP > 1:
            acc += tl.load(peer1_p + slot_off + offs, mask=m, other=0.0).to(
                tl.float32
            )
        if NP > 2:
            acc += tl.load(peer2_p + slot_off + offs, mask=m, other=0.0).to(
                tl.float32
            )
        out = acc.to(tl.bfloat16)
    else:
        out = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0)
    return out


@triton.jit
def _norm_quant_int8_kernel(
    x_ptr,
    res_ptr,
    weight_ptr,
    out_ptr,
    scale_ptr,
    normed_ptr,
    slot_ptr,
    peer0_ptr,
    peer1_ptr,
    peer2_ptr,
    flag_ptr,
    pflag0_ptr,
    pflag1_ptr,
    pflag2_ptr,
    eps,
    stride_x,
    stride_res,
    stride_out,
    stride_normed,
    stride_ring,
    stride_flags,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NP: tl.constexpr,
    FLAG_STRIDE: tl.constexpr,
):
    """One program per row; the full row is reduced inside the program.

    ``NP`` = number of TP peers (1 at TP=2, 3 at TP=4): adds the publish +
    barrier + peer-sum phases (3-way). NP == 0 takes ``x`` itself as ``x_f``
    (norm+quant only). Both share one numeric chain.

    The publish ring has ``NP`` slots per rank, ``slot = seq % NP``, the same
    on every rank of the group (they are in the same call). The publish flags
    are per ``(slot, row)``, so a peer that is k < NP calls behind still finds
    ITS slot with ITS ``seq`` and proceeds; a peer exactly NP calls behind
    lands on a flag carrying ``seq -/+ NP`` and the ``!=`` spin hangs it loudly
    instead of letting it read another call's data. That is the reuse bound --
    see ``PEERS_MAX`` for why it is a ring and not a reported WAIT B.
    """
    row = tl.program_id(0)

    # int64 scalar args -> pointers (the peer buffers arrive as raw addresses
    # opened from hipIpc handles; the 2026-10-22 probe proved this exact cast
    # form on gfx90a). All zero when NP=0, never dereferenced there.
    # The explicit promotion to i64 is load-bearing: the Triton JIT infers a
    # Python int argument as i32 when it fits (the NP=0 dummies are 0), and
    # tt.int_to_ptr REJECTS an i32 operand (measured 2026-10-22 on aragorn:
    # "'tt.int_to_ptr' op operand #0 must be 64-bit signless integer").
    slot_p = tl.cast(slot_ptr.to(tl.int64), tl.pointer_type(tl.bfloat16))
    flag_p = tl.cast(flag_ptr.to(tl.int64), tl.pointer_type(tl.int32))
    peer0_p = tl.cast(peer0_ptr.to(tl.int64), tl.pointer_type(tl.bfloat16))
    peer1_p = tl.cast(peer1_ptr.to(tl.int64), tl.pointer_type(tl.bfloat16))
    peer2_p = tl.cast(peer2_ptr.to(tl.int64), tl.pointer_type(tl.bfloat16))
    pflag0_p = tl.cast(pflag0_ptr.to(tl.int64), tl.pointer_type(tl.int32))
    pflag1_p = tl.cast(pflag1_ptr.to(tl.int64), tl.pointer_type(tl.int32))
    pflag2_p = tl.cast(pflag2_ptr.to(tl.int64), tl.pointer_type(tl.int32))

    # where this row sits inside one ring slot (the slots are stride_ring
    # apart, the rows H apart inside a slot)
    slot_off = row * H
    if NP:
        # ---- phase 0 (NP): publish my row into MY ring slot, release my
        # per-(slot,row) flag, then wait on EVERY peer's flag for that same
        # slot and sequence. Order is load-bearing: data stores strictly
        # before the release xchg (release/acquire pair gives the peers the
        # data).
        f_off = row * FLAG_STRIDE  # my monotone counter cell, one per row
        cur = tl.atomic_add(flag_p + f_off, 0, sem="acquire", scope="sys")
        seq = cur + 1
        slot = seq % NP
        slot_off = slot * stride_ring + row * H
        # publish cells start after the counter cells: one per (slot, row)
        pub_off = (stride_flags + slot * stride_flags + row) * FLAG_STRIDE
        for base in range(0, H, BLOCK_H):
            offs = base + tl.arange(0, BLOCK_H)
            m = offs < H
            xv = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0)
            tl.store(slot_p + slot_off + offs, xv, mask=m)
        tl.atomic_xchg(flag_p + pub_off, seq, sem="release", scope="sys")
        # spin on a peer's flag with an atomic RMW: effects-bearing, so neither
        # Triton's LICM nor LLVM may hoist it out of the loop.
        # `!= seq` (fail loud) rather than the spec's `< seq` (fail silent): a
        # peer ahead by a multiple of NP maps onto this same slot carrying a
        # different sequence, and `!=` then hangs both ranks while `<` would
        # silently read that other call's data. Hang beats silent corruption
        # here (the spec's own doctrine); the ring is what bounds the window,
        # and the three waits are issued one after the other -- the peers
        # publish concurrently, so only the first one can actually wait.
        v = tl.atomic_add(pflag0_p + pub_off, 0, sem="acquire", scope="sys")
        while v != seq:
            v = tl.atomic_add(
                pflag0_p + pub_off, 0, sem="acquire", scope="sys"
            )
        if NP > 1:
            v = tl.atomic_add(
                pflag1_p + pub_off, 0, sem="acquire", scope="sys"
            )
            while v != seq:
                v = tl.atomic_add(
                    pflag1_p + pub_off, 0, sem="acquire", scope="sys"
                )
        if NP > 2:
            v = tl.atomic_add(
                pflag2_p + pub_off, 0, sem="acquire", scope="sys"
            )
            while v != seq:
                v = tl.atomic_add(
                    pflag2_p + pub_off, 0, sem="acquire", scope="sys"
                )
        # commit my monotone counter LAST: only I read it, and the next launch
        # sees it through kernel completion, not through a fence.
        tl.store(flag_p + f_off, seq)

    # ---- phase 1: residual add (fp32, unrounded) + variance accumulator
    var_acc = 0.0
    for base in range(0, H, BLOCK_H):
        offs = base + tl.arange(0, BLOCK_H)
        m = offs < H
        xf = _ar_row(
            x_ptr,
            peer0_p,
            peer1_p,
            peer2_p,
            row,
            stride_x,
            slot_off,
            offs,
            m,
            NP,
        )
        rs = tl.load(res_ptr + row * stride_res + offs, mask=m, other=0.0)
        s = xf.to(tl.float32) + rs.to(tl.float32)
        var_acc += tl.sum(s * s)
    # H is a power of two for this model (2048 = 2^11): the division is exact,
    # only the summation order above can differ from the baseline tree.
    var = var_acc / H
    rstd = tl.math.rsqrt(var + eps)

    # ---- phase 2: weighted norm -> bf16 -> amax (order independent)
    amax = 0.0
    for base in range(0, H, BLOCK_H):
        offs = base + tl.arange(0, BLOCK_H)
        m = offs < H
        xf = _ar_row(
            x_ptr,
            peer0_p,
            peer1_p,
            peer2_p,
            row,
            stride_x,
            slot_off,
            offs,
            m,
            NP,
        )
        rs = tl.load(res_ptr + row * stride_res + offs, mask=m, other=0.0)
        s = xf.to(tl.float32) + rs.to(tl.float32)
        w = tl.load(weight_ptr + offs, mask=m, other=0.0)
        y = (s * rstd) * w.to(tl.float32)
        yb = y.to(tl.bfloat16)
        amax = tl.maximum(amax, tl.max(tl.abs(yb.to(tl.float32))))

    # ---- scale + inverse scale (exact contract of dynamic_scaled_int8_quant)
    scale_val = amax / 127.0
    tl.store(scale_ptr + row, scale_val)
    inv_s = tl.where(amax == 0.0, 0.0, 127.0 / amax)

    # ---- phase 3: quantize + write the new residual last (each element is
    # read before it is written, so res_out == res is aliasing-safe).
    for base in range(0, H, BLOCK_H):
        offs = base + tl.arange(0, BLOCK_H)
        m = offs < H
        xf = _ar_row(
            x_ptr,
            peer0_p,
            peer1_p,
            peer2_p,
            row,
            stride_x,
            slot_off,
            offs,
            m,
            NP,
        )
        rs = tl.load(res_ptr + row * stride_res + offs, mask=m, other=0.0)
        s = xf.to(tl.float32) + rs.to(tl.float32)
        w = tl.load(weight_ptr + offs, mask=m, other=0.0)
        y = (s * rstd) * w.to(tl.float32)
        yb = y.to(tl.bfloat16)
        q = _nearbyint(yb.to(tl.float32) * inv_s)
        q = tl.minimum(tl.maximum(q, -128.0), 127.0)
        tl.store(out_ptr + row * stride_out + offs, q.to(tl.int8), mask=m)
        # emit the normed value too: the chain this kernel replaces produces
        # it for OTHER consumers (a second quant of the same y at the GDN
        # sites, the shared-expert alias) -- without this store the motif
        # cannot take any site whose norm output has a second user (measured
        # 2026-10-22: 10/68 sites reachable otherwise).
        tl.store(normed_ptr + row * stride_normed + offs, yb, mask=m)
        tl.store(res_ptr + row * stride_res + offs, s.to(tl.bfloat16), mask=m)


@triton.jit
def _zero_kernel(ptr, n, BLOCK: tl.constexpr):
    p = tl.cast(ptr.to(tl.int64), tl.pointer_type(tl.int32))
    offs = tl.arange(0, BLOCK)
    for base in range(0, n, BLOCK):
        o = base + offs
        tl.store(p + o, tl.zeros([BLOCK], dtype=tl.int32), mask=o < n)


# ---------------------------------------------------------------------------
# symmetric buffer plumbing (the one non-kernel piece). Reuses vLLM's own
# custom-all-reduce IPC mechanism (``_C`` hipIpc handles through
# ``CustomAllreduce.create_shared_buffer``) -- the same registration path the
# production all-reduce uses on this cluster -- and hands the raw peer
# addresses to the kernel as int64 scalars, exactly what the Triton side needs.
# ---------------------------------------------------------------------------
def ring_geometry(rows: int, hidden: int, peers: int) -> tuple[int, int]:
    """``(data_bytes, flag_bytes)`` of a ``peers``-deep publish ring.

    Pure arithmetic, so the sizing is falsifiable with no GPU at all: the data
    buffer holds ``peers`` calls of MY OWN rows -- every peer reads the slot I
    write, and the ring is what gives a slow peer ``peers - 1`` calls of slack
    before my next write to that same slot -- and the flags are one publish
    cell per ``(slot, row)`` plus one monotone counter cell per row, each
    ``FLAG_STRIDE_BYTES`` apart so no two cells share a cache line.
    """
    if peers < 1 or peers > PEERS_MAX:
        raise ValueError(
            f"ring depth {peers} outside 1..{PEERS_MAX} (TP=2 and TP=4 are "
            f"the covered world sizes)"
        )
    return peers * rows * hidden * 2, (1 + peers) * rows * FLAG_STRIDE_BYTES


class ArNormQuantComm:
    """Own + peer symmetric buffers for the one-shot ``peers``-rank AR kernel."""

    def __init__(self, group: Any, rows: int, hidden: int) -> None:
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        self.group = group
        self.rows = rows
        self.hidden = hidden
        self.world = torch.distributed.get_world_size(group=group)
        # ring depth == number of peers: TP=2 -> 1, TP=4 -> 3
        self.peers = self.world - 1
        self.data_bytes, self.flag_bytes = ring_geometry(
            rows, hidden, self.peers
        )
        # registered BEFORE any graph capture; pointers are process-lifetime
        self.data_ptrs = CustomAllreduce.create_shared_buffer(
            self.data_bytes, group=group
        )
        self.flag_ptrs = CustomAllreduce.create_shared_buffer(
            self.flag_bytes, group=group
        )
        assert len(self.data_ptrs) == self.world, (
            f"expected {self.world} data buffers, got {len(self.data_ptrs)}"
        )
        assert len(self.flag_ptrs) == self.world, (
            f"expected {self.world} flag buffers, got {len(self.flag_ptrs)}"
        )
        rank = torch.distributed.get_rank(group=group)
        self.data_ptr = self.data_ptrs[rank]
        self.flag_ptr = self.flag_ptrs[rank]
        # every rank's buffer has the same geometry, so one stride (passed to
        # the kernel as stride_ring / stride_flags) indexes all of them
        self.peer_data_ptrs = [
            p for r, p in enumerate(self.data_ptrs) if r != rank
        ]
        self.peer_flag_ptrs = [
            f for r, f in enumerate(self.flag_ptrs) if r != rank
        ]
        self.flag_stride = FLAG_STRIDE_BYTES // 4  # int32 elements
        # flags start at 0 -> first derived sequence is 1
        _zero_flags(
            self.flag_ptr, (1 + self.peers) * rows * self.flag_stride
        )

    @property
    def peer_args(self) -> tuple[int, ...]:
        return (
            self.data_ptr,
            *self.peer_data_ptrs,
            self.flag_ptr,
            *self.peer_flag_ptrs,
        )


def _zero_flags(ptr: int, n: int) -> None:
    block = 1024
    _zero_kernel[((n + block - 1) // block,)](ptr, n, BLOCK=block)


# ---------------------------------------------------------------------------
# process-frozen runtime decision (collective, decided once)
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_decision: dict[str, Any] | None = None
_logged: set[str] = set()


def _log_once(key: str, msg: str, level: str = "info") -> None:
    if key in _logged:
        return
    _logged.add(key)
    getattr(logger, level)(msg)


def _log_capture_regime(rows: int, branch: str, why: str) -> None:
    """One-shot per capture bucket: which buckets baked the fused kernel and
    which baked the two-stage chain. Bounded (CUDA-graph capture only, never
    replay) and falsifiable -- the 128-row bucket must log ``two-stage`` and
    the 32-row bucket ``fused``. Lesson 2026-10-25: a log line that never
    executed proves nothing, so the battery asserts this one."""
    try:
        capturing = (
            torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
    except Exception:  # noqa: BLE001 - no CUDA context: not capturing
        return
    if not capturing:
        return
    _log_once(
        f"capture_regime_{branch}_{rows}",
        f"[ar3way] graph capture rows={rows} -> {branch} ({why})",
    )


def _local_readiness() -> tuple[bool, str, Any]:
    """Shape and capability of the group this kernel can serve.

    The comm is built on the TENSOR-PARALLEL group, so the TP world size --
    not the global one -- is what the kernel is sized for: TP=2 -> one peer,
    TP=4 -> three peers (one hive at 81 GB/s XGMI, no cross-hive hop). DP
    rides on top of it and never enters the barrier: at TP=4 x DP=2 the global
    world is 8 while every all-reduce this kernel touches is intra-hive. The
    old ``world_size != 2`` test was the wrong witness for that reason -- it
    refused the very layout the ring is built for.
    """
    world = torch.distributed.get_world_size(group=None)
    if world < 2:
        return False, f"world_size {world} < 2 (nothing to reduce)", None
    try:
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        if tp.world_size < 2 or tp.world_size - 1 > PEERS_MAX:
            return (
                False,
                (
                    f"tp world_size {tp.world_size} outside 2..{PEERS_MAX + 1} "
                    f"(ring covers at most {PEERS_MAX} peers)"
                ),
                None,
            )
        if world % tp.world_size != 0:
            return (
                False,
                f"world_size {world} not a multiple of tp {tp.world_size}",
                None,
            )
        cpu_group = tp.cpu_group
    except Exception as e:  # noqa: BLE001 - readiness probing must not crash
        return False, f"tp group unavailable: {e}", None
    ok, why = _c_ops_available()
    if not ok:
        return False, why, None
    return True, "ready", cpu_group


def _c_ops_available() -> tuple[bool, str]:
    """The one C++-side capability this kernel needs (IPC shared buffers).

    Split out as its own seam: it is the only part of the readiness probe a
    GPU-less test cannot fake through ``vllm._custom_ops`` (the extension is
    absent there), and the ring accounting below is testable without it.
    """
    try:
        import vllm._custom_ops as ops  # noqa: PLC0415

        if not hasattr(ops, "allocate_shared_buffer_and_handle"):
            return False, "_C shared-buffer IPC ops unavailable"
    except Exception as e:  # noqa: BLE001
        return False, f"_C ops unavailable: {e}"
    return True, ""


def _collective_and(local_yes: bool, cpu_group: Any) -> bool:
    """Collective AND over the TP group. MUST be called on every first
    decision path, even for a local 'no' (send 0): a rank that skips the
    vote leaves the peer blocked in the collective. On ANY collective
    failure both sides freeze fallback (fail loud: one-shot WARN)."""
    if cpu_group is None:
        return False
    try:
        import torch.distributed as dist  # noqa: PLC0415

        flag = torch.tensor(
            [1 if local_yes else 0], dtype=torch.int32, device="cpu"
        )
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=cpu_group)
        return bool(flag.item())
    except Exception as e:  # noqa: BLE001 - never crash on the critical path
        _log_once(
            "collective_failed",
            f"triton_ar_norm_quant collective readiness vote failed: {e} "
            f"(one-shot) -- falling back everywhere",
            "warning",
        )
        return False


def _norm_gate(rows: int) -> tuple[bool, str]:
    """Local gate for the rank-local norm+quant kernel. No collective needed:
    nothing here couples the ranks (a local fallback changes only which
    numerically-equivalent chain runs on this rank -- no spin, no hang)."""
    if rows > MAX_ROWS:
        return False, f"rows {rows} > {MAX_ROWS} (decode-only regime)"
    return True, "ready"


def _per_call_bounds_ok(
    rows: int, hidden: int, comm: ArNormQuantComm
) -> tuple[bool, str]:
    """Per-call shape/regime conditions (rank-symmetric by construction: TP
    ranks execute the same graphs with the same shapes -- the all-reduce
    itself requires it). The fused kernel is only launched inside the comm
    buffer (never out of bounds into local AND peer memory) and inside the
    MEASURED regime (``FUSE_MAX_ROWS``); above either bound the caller takes
    the two-stage chain."""
    if comm.hidden != hidden:
        return False, f"hidden {hidden} != comm hidden {comm.hidden}"
    if rows > comm.rows:
        return False, f"rows {rows} > comm rows {comm.rows}"
    if rows > FUSE_MAX_ROWS:
        return False, f"rows {rows} > {FUSE_MAX_ROWS} (measured fused regime)"
    return True, ""


def get_decision(rows: int, hidden: int) -> tuple[bool, str, Any]:
    """The COLLECTIVE activation predicate, decided exactly once.

    Both TP ranks must take the same branch at every call site: a rank running
    the fused kernel against a rank running the fallback would spin forever on
    a flag nobody writes (GPU hang in a captured graph). So the decision is
    frozen at first (eager) use and voted on collectively TWICE:

    1. a readiness vote (all-reduce MIN over the TP group), ALWAYS run, even
       for a local 'no' -- a rank that skips the vote deadlocks the peer;
    2. a second vote after the shared-buffer init, because that init can
       fail on ONE rank only -- freezing 'fused' on one side and 'fallback'
       on the other is the exact hang class spec section 3.7 forbids.

    Any collective failure freezes FALLBACK on both sides (one-shot WARN).
    A first call during graph capture is a voted fallback too.

    Per-call shape/dtype conditions are checked separately and are
    rank-symmetric by construction (TP ranks execute the same graphs with
    the same shapes -- the all-reduce itself requires it); the rows/hidden
    bound against the comm buffer is re-checked on EVERY call (never launch
    out of bounds into local and peer memory).
    """
    global _decision
    with _lock:
        if _decision is not None:
            comm = _decision["comm"]
            if comm is not None:
                ok, why = _per_call_bounds_ok(rows, hidden, comm)
                if not ok:
                    return (False, why, None)
            return _decision["enabled"], _decision["reason"], comm
        # FIRST CALL (warmup: eager, before any graph capture)
        ready, info, cpu_group = _local_readiness()
        try:
            if (
                torch.cuda.is_available()
                and torch.cuda.is_current_stream_capturing()
            ):
                ready = False
                info = "first call during graph capture"
        except Exception:  # noqa: BLE001 - no CUDA context: not capturing
            pass
        # vote 1: ALWAYS collective (send 0 when not ready)
        voted = _collective_and(ready, cpu_group)
        if ready and not voted:
            info = "peer rank not ready (collective decision)"
        comm = None
        if voted:
            try:
                comm = ArNormQuantComm(cpu_group, MAX_ROWS, hidden)
            except Exception as e:  # noqa: BLE001
                info = f"shared-buffer init failed: {e}"
                comm = None
        # vote 2: the comm-init outcome is voted too (it can fail on ONE
        # rank only -- see the docstring)
        final = _collective_and(comm is not None, cpu_group)
        if comm is not None and not final:
            # one side failed -> NOBODY runs fused
            comm = None
            info = "peer comm init failed (collective decision)"
        enabled = bool(final)
        _decision = {
            "enabled": enabled,
            "reason": info if not enabled else "ready",
            "comm": comm,
        }
        # Per-call bounds apply to the FIRST call too: the engine's first call
        # is far out of regime (the 4096-row memory-profiling forward runs
        # through the same backed-dynamic graph) while the frozen decision must
        # stay enabled for the in-regime calls that follow. Launching the fused
        # kernel with rows > comm.rows writes out of bounds in local AND peer
        # memory (measured 2026-10-22: GPU fault "Write access to a read-only
        # page" at engine warmup). Rank-symmetric like every per-call
        # condition (TP ranks execute the same shapes).
        if comm is not None:
            ok, why = _per_call_bounds_ok(rows, hidden, comm)
            if not ok:
                return (False, why, None)
        return _decision["enabled"], _decision["reason"], comm


# ---------------------------------------------------------------------------
# launchers
# ---------------------------------------------------------------------------
def _launch(
    result: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    residual: torch.Tensor,
    normed: torch.Tensor,
    epsilon: float,
    comm: ArNormQuantComm | None,
) -> None:
    rows, hidden = input.shape
    block = min(triton.next_power_of_2(hidden), 2048)
    grid = (rows,)
    assert scale.stride(0) == 1, "scale must be [rows, 1] contiguous"
    if comm is None:
        slot_ptr = 0
        peer_ptrs = [0, 0, 0]
        flag_ptr = 0
        peer_flag_ptrs = [0, 0, 0]
        stride_ring = 0
        stride_flags = 0
        flag_stride = FLAG_STRIDE_BYTES // 4
        npeers = 0
    else:
        slot_ptr = comm.data_ptr
        peer_ptrs = list(comm.peer_data_ptrs) + [0, 0, 0]
        flag_ptr = comm.flag_ptr
        peer_flag_ptrs = list(comm.peer_flag_ptrs) + [0, 0, 0]
        # the comm buffer is contiguous [slot][row][hidden]; every peer's
        # buffer has that same geometry
        stride_ring = comm.rows * comm.hidden
        stride_flags = comm.rows  # flag cells per region
        flag_stride = comm.flag_stride
        npeers = comm.peers
    _norm_quant_int8_kernel[grid](
        input,
        residual,
        weight,
        result,
        scale,
        normed,
        slot_ptr,
        peer_ptrs[0],
        peer_ptrs[1],
        peer_ptrs[2],
        flag_ptr,
        peer_flag_ptrs[0],
        peer_flag_ptrs[1],
        peer_flag_ptrs[2],
        epsilon,
        input.stride(0),
        residual.stride(0),
        result.stride(0),
        normed.stride(0),
        stride_ring,
        stride_flags,
        H=hidden,
        BLOCK_H=block,
        NP=npeers,
        FLAG_STRIDE=flag_stride,
        num_warps=_NUM_WARPS,
    )


def _fallback_norm_quant(
    result: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    residual: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """The exact chain this op replaces, executed inside the single node: the
    native fused_add_rms_norm decomposition (vllm/ir/ops/layernorm.py,
    expression for expression) + ``_C.dynamic_scaled_int8_quant`` into the
    same buffers. The caller reduces first when the site carries an
    all-reduce; ``input`` is the already-reduced value. No extra kernels over
    the unfused graph beyond the chain itself.

    Note: the expressions are identical to the baseline chain, but this
    fallback runs EAGER torch while the baseline is inductor-compiled --
    the same class-3 reduction-order caveat (~1e-7) applies between them.
    This is the PREFILL-scale answer (rows > MAX_ROWS); decode sizes take the
    two-stage kernel chain (see ``_ar_norm_quant_int8_impl``) precisely because
    the eager launches above are not free.
    """
    x_in = input
    orig_dtype = x_in.dtype
    xf = x_in.to(torch.float32)
    s = xf + residual.to(torch.float32)
    residual.copy_(s.to(residual.dtype))
    var = (s * s).mean(dim=-1, keepdim=True)
    y = s * torch.rsqrt(var + epsilon)
    y = y.to(weight.dtype) * weight
    normed_val = y.to(orig_dtype)
    torch.ops._C.dynamic_scaled_int8_quant(
        result=result, input=normed_val, scale=scale, azp=None
    )
    return normed_val


# ---------------------------------------------------------------------------
# custom ops (the standard vLLM registration mechanism:
# ``direct_register_custom_op`` with a mutating schema mirroring
# ``_C.rms_norm_dynamic_per_token_quant`` so auto_functionalization treats the
# fused node exactly like the chain it replaces).
# ---------------------------------------------------------------------------
def _contract_ok(
    result: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    residual: torch.Tensor,
) -> bool:
    return (
        result.dtype == torch.int8
        and scale.dtype == torch.float32
        and residual.dtype == input.dtype
        and input.dtype == torch.bfloat16
        and weight.dtype == torch.float32
    )


def _norm_quant_int8_impl(
    result: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
    residual: torch.Tensor,
) -> torch.Tensor:
    """Mutates result/scale/residual in place; RETURNS the normed value.

    The return is load-bearing: the chain this op replaces produces the
    normed value as a graph value with OTHER consumers (a second quant of the
    same y at the GDN sites, the shared-expert alias at the attn-out sites) --
    without emitting it the motif cannot take any site whose norm output has
    a second user (measured 2026-10-22: 10/68 sites reachable otherwise).
    """
    rows, hidden = input.shape
    use, reason = _norm_gate(rows)
    if not use or not _contract_ok(result, input, weight, scale, residual):
        if use:
            reason = "dtype contract (result/scale/residual/weight)"
        _log_once(
            "fallback_norm",
            f"triton_norm_quant_int8 falling back to the unfused chain "
            f"(one-shot): {reason}",
            "warning",
        )
        return _fallback_norm_quant(
            result, input, weight, scale, residual, epsilon
        )
    _log_once(
        "active_norm",
        f"triton_norm_quant_int8 path ACTIVE (one-shot; shape="
        f"{tuple(input.shape)})",
    )
    normed = torch.empty(
        (rows, hidden), dtype=input.dtype, device=input.device
    )
    _launch(result, input, weight, scale, residual, normed, epsilon, None)
    return normed


def _norm_quant_int8_fake(
    result: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
    residual: torch.Tensor,
) -> torch.Tensor:
    # Mutated buffers carry their metas; the normed value is returned.
    return torch.empty_like(input)


def _ar_norm_quant_int8_impl(
    result: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
    residual: torch.Tensor,
) -> torch.Tensor:
    rows, hidden = input.shape
    use, reason, comm = get_decision(rows, hidden)
    if use and comm is not None and _contract_ok(
        result, input, weight, scale, residual
    ):
        _log_once(
            "active_ar",
            f"triton_ar_norm_quant_int8 path ACTIVE (one-shot; shape="
            f"{tuple(input.shape)})",
        )
        _log_capture_regime(rows, "fused", "one-stage AR+norm+quant")
        normed = torch.empty(
            (rows, hidden), dtype=input.dtype, device=input.device
        )
        _launch(result, input, weight, scale, residual, normed, epsilon, comm)
        return normed
    # Out of the fused regime: the measured row gate (rows > FUSE_MAX_ROWS,
    # ETAPE-B3), a contract miss, or no comm. Take the TWO-STAGE chain -- the
    # all-reduce plus the rank-local norm+quant op, which owns its own bounds
    # and falls back to the exact eager chain only at prefill-scale rows. The
    # eager chain must NOT answer decode-sized calls: its ~7 extra launches
    # per site (measured cost model 2026-10-22) are themselves a regression,
    # bigger than the c128 kernel cost this gate exists to avoid.
    if use:
        reason = "dtype contract (result/scale/residual/weight)"
    if rows > FUSE_MAX_ROWS:
        # expected path for the out-of-regime buckets (c128): info, not a
        # warning -- and a distinct key so a real in-regime fallback can never
        # be masked by it.
        _log_once(
            "fallback_ar_regime",
            f"triton_ar_norm_quant_int8 two-stage chain above the fused "
            f"regime (one-shot; shape={tuple(input.shape)}): {reason}",
        )
    else:
        _log_once(
            "fallback_ar",
            f"triton_ar_norm_quant_int8 two-stage chain (one-shot; "
            f"shape={tuple(input.shape)}): {reason}",
            "warning",
        )
    _log_capture_regime(rows, "two-stage", reason)
    from vllm.distributed import tensor_model_parallel_all_reduce

    reduced = tensor_model_parallel_all_reduce(input)
    return _norm_quant_int8_impl(
        result, reduced, weight, scale, epsilon, residual
    )


def _ar_norm_quant_int8_fake(
    result: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
    residual: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(input)


direct_register_custom_op(
    op_name="triton_norm_quant_int8",
    op_func=_norm_quant_int8_impl,
    mutates_args=["result", "scale", "residual"],
    fake_impl=_norm_quant_int8_fake,
)

direct_register_custom_op(
    op_name="triton_ar_norm_quant_int8",
    op_func=_ar_norm_quant_int8_impl,
    mutates_args=["result", "scale", "residual"],
    fake_impl=_ar_norm_quant_int8_fake,
)


# ---------------------------------------------------------------------------
# reference implementation (tests only): the contract above in plain torch.
# ---------------------------------------------------------------------------
def reference_norm_quant_int8(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    peer: torch.Tensor | None = None,
    peers: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (quant int8 [M,H], scale fp32 [M,1], res_out bf16 [M,H]).

    ``peer`` is the TP=2 form (one peer); ``peers`` the TP=4 one (three). Both
    sum in fp32 and round ONCE, the order (self, then peers in list order) the
    kernel uses -- so the two can be compared bit for bit, the ONLY divergence
    against the engine being NCCL's own tree order (class-3, ~1e-7).
    """
    if peers is None:
        peers = [] if peer is None else [peer]
    if not peers:
        xf = input
    else:
        acc = input.to(torch.float32)
        for p in peers:
            acc += p.to(torch.float32)
        xf = acc.to(torch.bfloat16)
    s = xf.to(torch.float32) + residual.to(torch.float32)
    res_out = s.to(torch.bfloat16)
    var = (s * s).mean(dim=-1, keepdim=True)
    y = (s * torch.rsqrt(var + epsilon)).to(weight.dtype) * weight
    y_bf16 = y.to(torch.bfloat16)
    amax = y_bf16.to(torch.float32).abs().amax(dim=-1, keepdim=True)
    scale = amax / 127.0
    inv_s = torch.where(amax == 0, torch.zeros_like(amax), 127.0 / amax)
    q = torch.round(y_bf16.to(torch.float32) * inv_s)  # half-to-even
    q = q.clamp(-128, 127)
    return q.to(torch.int8), scale, res_out
