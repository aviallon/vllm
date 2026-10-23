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
"""

import os
import threading
from typing import Any

import torch
import triton
import triton.language as tl
from triton.runtime.jit import constexpr_function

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

MAX_ROWS = 80
"""Decode-only regime bound (matches the one-stage custom-AR limit)."""

FLAG_STRIDE_BYTES = 128
"""Padding between per-row flags (AITER Signal layout: flags must not share a
cache line -- the 2026-10-22 probe's data-then-flag anomaly tracked a
req/ack/data set sharing 16-byte allocation granularity)."""

_NUM_WARPS = 8

PIPELINE_CHUNK = tl.constexpr(512)
"""Elements per staging chunk of the pipeline variant = ONE element per
thread (512 threads). Load-bearing: with exactly one element per thread the
element-to-thread mapping is FORCED to the identity whatever Triton's
blocked layout is (review C-1 2026-10-23: the default layout of a [1024]
tensor is sizePerThread=[1] with a register basis -- thread t holds
{t, t+512} -- so a dword-granularity staging mis-pairs elements and collides
wave slabs). One chunk = one inline-asm instance per thread = one
``global_load_ushort ... lds`` per wave per array and chunk. Instantiated as
``tl.constexpr`` because Triton 3.8 only lets JIT code read globals that are
constexpr instances (smoke-tested 2026-10-23); host code reads
``PIPELINE_CHUNK.value``."""

LDS_GUARD_BYTES = tl.constexpr(256)
"""Guard at the bottom of LDS.

Two invariants live here (review M-2 2026-10-23):

1. Triton 3.8 allocates a small shared-memory object of its own in this
   kernel (measured: 32 bytes, the ``tl.sum`` reduction scratch) at offset
   0 -- the staging regions start after this guard, and the codegen test
   asserts Triton's usage never exceeds it.
2. The workgroup's LDS ALLOCATION is sized from ``metadata.shared`` (32
   bytes), NOT from the raw offsets this kernel writes. The staging is
   therefore only sound when AT MOST ONE workgroup of this kernel is
   resident per CU. That holds while grid = rows <= MAX_ROWS = 80 < 104
   CUs (MI210) AND the scheduler spreads workgroups evenly; the probe's P1
   phase runs the round trip at grid=80 to make co-residency corruption
   fail loudly. NAMED GATE: if MAX_ROWS or the launch grid is ever raised
   above the CU count, the staging must move into a properly declared
   shared allocation first."""

LDS_SLOT_BYTES = tl.constexpr(2048)
"""LDS bytes per (array, chunk) staging region: one 512-element chunk, 4
bytes per element (the DMA lands at ``M0 + 4 * lane_id`` whatever the data
size)."""



# ---------------------------------------------------------------------------
# LDS staging primitives (gfx90a direct-to-LDS DMA + DS read-back).
#
# Mechanism, confirmed on the LLVM docs + the gfx90a ISA tables + the LLVM
# codegen test for our exact target (research/ar-rms-quant-v2-lds-pipeline-
# 2026-10-23/REPORT.md section 1):
#
# * gfx90a's ``global_load_{ubyte,sbyte,ushort,sshort,dword} ... lds`` copies
#   global memory -> LDS without occupying VGPRs; the LDS destination is
#   ``M0 + 4 * lane_id`` (byte), M0 being wave-uniform and set through the
#   scalar register m0; sizes are 1/2/4 bytes per lane (the 12/16-byte forms
#   are gfx950-only). Completion is tracked by ``vmcnt`` (SIInsertWaitcnts:
#   "MUBUF and FLAT LDS DMA operations need a wait on vmcnt before LDS written
#   can be accessed") -- NOT lgkmcnt, and no asyncmark is needed on gfx90a.
# * Triton 3.8 has NO native path for any of this on gfx90a (direct-to-LDS is
#   gated to CDNA3/CDNA4; there is no shared-memory surface in the language),
#   so the copies go through ``tl.inline_asm_elementwise`` -- the documented
#   escape hatch, already proven to execute on this GPU (2026-10-22 probe A2b:
#   ``flat_load_dword`` with an i64 per-lane operand, data exact).
# * Packing contract (read from Triton's lowering, ElementwiseOpToLLVM.cpp
#   matchAndRewrite(ElementwiseInlineAsmOp) + packOperands): instances
#   process CONSECUTIVE elements of the thread's layout block, ``pack`` at a
#   time; with pack=2 on a bf16 tensor each instance carries exactly one
#   dword. Each helper call below is made on a [PIPELINE_CHUNK] tensor with
#   2 elements per thread, so there is exactly ONE instance per thread per
#   call: no two instances of the same wave can collide on the
#   ``M0 + 4*lane`` slots, and the per-call M0 comes from the ``m0_val``
#   argument (wave-uniform by construction).
# * CONSTRAINT SLOT COUNTING (a real bug found in review 2026-10-23): each
#   operand emits ``pack / min(max(32/bitWidth,1), pack)`` constraint slots
#   -- bf16 pack=2 -> 1 slot (vec<2xbf16>), i32 pack=2 -> 2 slots, i64
#   pack=2 -> 2 slots (each an i64 = one GPR64 / VGPR pair). Outputs count
#   the same way. The constraint strings below are sized to that rule; a
#   mismatch fails the LLVM inline-asm verifier loudly.
# * The LDS round trip (DMA write -> ds_read) is element-consistent by
#   construction: the ds_read instance reads the slot its own instance wrote
#   (same shape, same layout, same packing), and the probe + tests gate it
#   bit-exact on unique per-element patterns.
#
# Sharp edges (kept explicit on purpose):
# * the staging region owns raw LDS byte offsets above a 256-byte guard --
#   see the LDS_GUARD_BYTES docstring for the two invariants this rests on
#   (Triton's own 32-byte shared object at offset 0; at most one workgroup
#   of this kernel per CU);
# * ``vmcnt`` counting for the double buffer is only exact because the staged
#   region contains NO Triton-native memory op: every memory access of the
#   pipeline loop goes through these helpers (1 instruction per wave per
#   array and chunk). A plain tl.load/tl.store inside the region would break
#   the ``vmcnt(n)`` waits and silently read incomplete slots;
# * ``s_waitcnt`` lives INSIDE the consuming helper's template so the wait is
#   register-dependency ordered with the value it protects (a standalone wait
#   block could be scheduled away from the use).
# ---------------------------------------------------------------------------


@triton.jit
def _dma_chunk_to_lds(src_addr, m0_val):
    """Stage ONE bf16 element per lane into LDS (element granularity).

    ``src_addr``: [CHUNK] i64 per-element global source addresses.
    ``m0_val``: [CHUNK] i32 wave-uniform slot base of this instance
    (``readfirstlane`` inside; the hardware writes at ``m0 + 4 * lane_id``).
    Fire-and-forget: completion is waited with ``vmcnt`` at consumption.

    Constraint slots (pack=1): outputs i32 -> 1 + the readfirstlane scratch
    (an ``=s`` SGPR slot); inputs src i64 -> 1, m0 i32 -> 1.
    """
    (dummy, _scratch) = tl.inline_asm_elementwise(
        asm=(
            "v_readfirstlane_b32 $1, $3\n"
            "\ts_mov_b32 m0, $1\n"
            "\ts_nop 0\n"
            "\tglobal_load_ushort $2, off lds\n"
            "\tv_mov_b32 $0, $3"
        ),
        constraints="=&v,=&s,v,v",
        args=[src_addr, m0_val],
        dtype=[tl.int32, tl.int32],
        is_pure=False,
        pack=1,
    )
    return dummy


# The wait-0 templates are plain module globals INSTANTIATED AS CONSTEXPR --
# Triton 3.8 lets JIT code read only constexpr globals (a bare string global
# raises "Cannot access global variable"). The mid-walk waits depend on PEER
# and are computed inside the constexpr_functions below (their bodies run as
# plain Python at trace time; kernel-scope arithmetic would wrap the value in
# a tensor and visit_JoinedStr would refuse it -- measured 2026-10-23).
_LDS_READ_ZERO_ASM = tl.constexpr(
    "s_waitcnt vmcnt(0)\n"
    "\tv_readfirstlane_b32 $2, $3\n"
    "\tv_mbcnt_lo_u32_b32 $1, -1, 0\n"
    "\tv_mbcnt_hi_u32_b32 $1, -1, $1\n"
    "\tv_lshlrev_b32 $1, 2, $1\n"
    "\tv_add_u32 $1, $2, $1\n"
    "\tds_read_u16 $0, $1\n"
    "\ts_waitcnt lgkmcnt(0)"
)

_REG_LOAD_ZERO_ASM = tl.constexpr(
    "flat_load_ushort $0, $1\n\ts_waitcnt vmcnt(0)"
)


@constexpr_function
def _reg_load_asm(peer, extra):
    """Peer register-path load with its wait INSIDE the same asm block
    (review W-2: a load and its wait in different inline-asms leave a window
    where the register allocator may copy the pending VGPR before the VMEM
    write lands). ``n_ops`` = extra + peer (the vmcnt count of one staging
    wave pass).
    """
    n_ops = int(extra) + (1 if peer else 0)
    return f"flat_load_ushort $0, $1\n\ts_waitcnt vmcnt({n_ops})"


@constexpr_function
def _lds_read_asm(peer, extra):
    """Mid-walk ds_read template with its ``vmcnt(n_ops)`` wait.

    The per-lane LDS address is rebuilt exactly as the hardware wrote it:
    ``readfirstlane(m0_val) + 4 * lane_id`` (lane_id = the mbcnt_lo+mbcnt_hi
    wave64 idiom -- mbcnt_lo ALONE gives 32 to every lane >= 32), so the
    read side does not depend on the blocked layout.
    """
    n_ops = int(extra) + (1 if peer else 0)
    return (
        f"s_waitcnt vmcnt({n_ops})\n"
        "\tv_readfirstlane_b32 $2, $3\n"
        "\tv_mbcnt_lo_u32_b32 $1, -1, 0\n"
        "\tv_mbcnt_hi_u32_b32 $1, -1, $1\n"
        "\tv_lshlrev_b32 $1, 2, $1\n"
        "\tv_add_u32 $1, $2, $1\n"
        "\tds_read_u16 $0, $1\n"
        "\ts_waitcnt lgkmcnt(0)"
    )


@triton.jit
def _asm_vmcnt_drain(dummy):
    """Drain the wave's VMEM pipe (``s_waitcnt vmcnt(0)``) before the staged
    region, so the region's ``vmcnt`` counts only our own staging ops."""
    (out,) = tl.inline_asm_elementwise(
        asm="s_waitcnt vmcnt(0)\n\tv_mov_b32 $0, $1",
        constraints="=&v,v",
        args=[dummy],
        dtype=[tl.int32],
        is_pure=False,
        pack=1,
    )
    return out


@triton.jit
def _stage_chunk_dma(ptr, row, row_stride, elem_base, m0_base):
    """Fire the DMA staging of one chunk of one array into LDS region m0_base."""
    offs = elem_base + tl.arange(0, PIPELINE_CHUNK)
    addr = tl.cast(ptr + row * row_stride + offs, tl.int64)
    m0 = LDS_GUARD_BYTES + m0_base + ((tl.arange(0, PIPELINE_CHUNK) >> 6) << 8)
    _dma_chunk_to_lds(addr, m0)


@triton.jit
def _consume_chunk_lds(m0_base):
    """Read my staged chunk back from LDS (the ``vmcnt(0)`` form: no staging
    in flight). The mid-walk form with a partial wait is emitted inline in
    the kernel (see _lds_read_asm)."""
    m0 = LDS_GUARD_BYTES + m0_base + ((tl.arange(0, PIPELINE_CHUNK) >> 6) << 8)
    (v, _sv, _ss) = tl.inline_asm_elementwise(
        asm=_LDS_READ_ZERO_ASM,
        constraints="=&v,=&v,=&s,v",
        args=[m0],
        dtype=[tl.bfloat16, tl.int32, tl.int32],
        is_pure=False,
        pack=1,
    )
    return v


@triton.jit
def _norm_quant_int8_kernel(
    x_ptr,
    res_ptr,
    weight_ptr,
    out_ptr,
    scale_ptr,
    slot_ptr,
    peer_ptr,
    flag_ptr,
    peer_flag_ptr,
    eps,
    stride_x,
    stride_res,
    stride_out,
    stride_slot,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    PEER: tl.constexpr,
    FLAG_STRIDE: tl.constexpr,
):
    """One program per row; the full row is reduced inside the program.

    PEER=1 adds the publish + barrier + peer-sum phases (3-way); PEER=0 takes
    ``x`` itself as ``x_f`` (norm+quant only). Both share one numeric chain.
    """
    row = tl.program_id(0)

    # int64 scalar args -> pointers (the peer buffers arrive as raw addresses
    # opened from hipIpc handles; the 2026-10-22 probe proved this exact cast
    # form on gfx90a). All zero when PEER=0, never dereferenced there.
    # The explicit promotion to i64 is load-bearing: the Triton JIT infers a
    # Python int argument as i32 when it fits (the PEER=0 dummies are 0), and
    # tt.int_to_ptr REJECTS an i32 operand (measured 2026-10-22 on aragorn:
    # "'tt.int_to_ptr' op operand #0 must be 64-bit signless integer").
    slot_p = tl.cast(slot_ptr.to(tl.int64), tl.pointer_type(tl.bfloat16))
    peer_p = tl.cast(peer_ptr.to(tl.int64), tl.pointer_type(tl.bfloat16))
    flag_p = tl.cast(flag_ptr.to(tl.int64), tl.pointer_type(tl.int32))
    pflag_p = tl.cast(peer_flag_ptr.to(tl.int64), tl.pointer_type(tl.int32))

    # ---- phase 0 (PEER): publish my row, then release my flag, then wait
    # for the peer's flag. Order is load-bearing: data stores strictly before
    # the release xchg (release/acquire pair gives the peer the data).
    if PEER:
        for base in range(0, H, BLOCK_H):
            offs = base + tl.arange(0, BLOCK_H)
            m = offs < H
            xv = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0)
            tl.store(slot_p + row * stride_slot + offs, xv, mask=m)
        f_off = row * FLAG_STRIDE
        # sequence derived from MY persistent flag slot, in-kernel (graph-safe)
        cur = tl.atomic_add(flag_p + f_off, 0, sem="acquire", scope="sys")
        seq = cur + 1
        tl.atomic_xchg(flag_p + f_off, seq, sem="release", scope="sys")
        # spin on the PEER's flag with an atomic RMW: effects-bearing, so
        # neither Triton's LICM nor LLVM may hoist it out of the loop.
        # `!= seq` (fail loud) rather than the spec's `< seq` (fail silent):
        # if the peer were ever a full call ahead on this row's monotone
        # counter (its next-call xchg lands between my xchg and my first
        # spin read -- a microsecond-scale window needing my wave to be
        # descheduled for the peer's whole next kernel), `!=` hangs both
        # ranks while `<` would silently read the NEXT call's slot data.
        # Hang beats silent corruption here (the spec's own doctrine); the
        # window is documented in REPORT section 3 note 9.
        v = tl.atomic_add(pflag_p + f_off, 0, sem="acquire", scope="sys")
        while v != seq:
            v = tl.atomic_add(
                pflag_p + f_off, 0, sem="acquire", scope="sys"
            )

    # ---- phase 1: residual add (fp32, unrounded) + variance accumulator
    var_acc = 0.0
    for base in range(0, H, BLOCK_H):
        offs = base + tl.arange(0, BLOCK_H)
        m = offs < H
        if PEER:
            a = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0)
            b = tl.load(peer_p + row * stride_slot + offs, mask=m, other=0.0)
            xf = (a.to(tl.float32) + b.to(tl.float32)).to(tl.bfloat16)
        else:
            xf = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0)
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
        if PEER:
            a = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0)
            b = tl.load(peer_p + row * stride_slot + offs, mask=m, other=0.0)
            xf = (a.to(tl.float32) + b.to(tl.float32)).to(tl.bfloat16)
        else:
            xf = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0)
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
        if PEER:
            a = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0)
            b = tl.load(peer_p + row * stride_slot + offs, mask=m, other=0.0)
            xf = (a.to(tl.float32) + b.to(tl.float32)).to(tl.bfloat16)
        else:
            xf = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0)
        rs = tl.load(res_ptr + row * stride_res + offs, mask=m, other=0.0)
        s = xf.to(tl.float32) + rs.to(tl.float32)
        w = tl.load(weight_ptr + offs, mask=m, other=0.0)
        y = (s * rstd) * w.to(tl.float32)
        yb = y.to(tl.bfloat16)
        q = _nearbyint(yb.to(tl.float32) * inv_s)
        q = tl.minimum(tl.maximum(q, -128.0), 127.0)
        tl.store(out_ptr + row * stride_out + offs, q.to(tl.int8), mask=m)
        tl.store(res_ptr + row * stride_res + offs, s.to(tl.bfloat16), mask=m)


@triton.jit
def _norm_quant_int8_pipeline_kernel(
    x_ptr,
    res_ptr,
    weight_ptr,
    out_ptr,
    scale_ptr,
    slot_ptr,
    peer_ptr,
    flag_ptr,
    peer_flag_ptr,
    eps,
    stride_x,
    stride_res,
    stride_out,
    stride_slot,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    PEER: tl.constexpr,
    FLAG_STRIDE: tl.constexpr,
    STAGE_LDS: tl.constexpr,
    PEER_LDS: tl.constexpr,
):
    """Pipeline variant of :func:`_norm_quant_int8_kernel` (same numeric
    chain, expression for expression -- only the data movement differs).

    Structure (the operator's 2026-10-22 idea): the row is walked in
    ``PIPELINE_CHUNK`` sub-chunks; the staging DMA of chunk *i+1* is issued
    **while** the VALU work on chunk *i* runs (each chunk has its OWN LDS
    slot set, so no staleness at any chunk count), and x/res/the peer row
    are read from memory exactly ONCE: the three numeric passes re-derive
    ``xf``/``s`` from the LDS staging (cheap adds) instead of re-reading
    memory -- which also frees the registers that would otherwise hold
    ``s`` across the passes.

    ``STAGE_LDS=1``: copies go through gfx90a's direct-to-LDS DMA
    (``global_load_ushort ... lds``, one element per lane) and come back
    with ``ds_read_u16``. ``STAGE_LDS=0`` (ablation arm): same three-pass
    chunked structure, but every pass re-reads the inputs with plain loads.

    ``PEER_LDS`` partitions the peer row (question 1 of the study): 1 =
    DMA->LDS like local data (needs the XGMI question answered YES by the
    probe), 0 = register loads in the staged walk -- with the wait INSIDE
    the load's asm block (review W-2) -- and plain re-reads from memory in
    passes 2-3 (the documented cost of the partition).

    Reduction order note: ``var`` accumulates per-chunk ``tl.sum`` over
    ``PIPELINE_CHUNK`` instead of one sum over ``BLOCK_H``. The numeric
    contract (spec section 3.2) allows exactly this class-3 divergence
    (~1e-7, reduction order of ``var`` only); every other expression is
    identical, so ``res_out`` stays bit-exact and the quant path is
    bit-exact given identical ``y_bf16``.
    """
    row = tl.program_id(0)

    # int64 scalar args -> pointers (same load-bearing promotion as the base
    # kernel: the JIT infers Python ints as i32 and tt.int_to_ptr rejects it).
    slot_p = tl.cast(slot_ptr.to(tl.int64), tl.pointer_type(tl.bfloat16))
    peer_p = tl.cast(peer_ptr.to(tl.int64), tl.pointer_type(tl.bfloat16))
    flag_p = tl.cast(flag_ptr.to(tl.int64), tl.pointer_type(tl.int32))
    pflag_p = tl.cast(peer_flag_ptr.to(tl.int64), tl.pointer_type(tl.int32))

    # ---- phase 0 (PEER): publish my row, release my flag, spin on the
    # peer's. IDENTICAL to the base kernel (same order, same sequence
    # derivation, same fail-loud `!= seq` spin).
    if PEER:
        for base in range(0, H, BLOCK_H):
            offs = base + tl.arange(0, BLOCK_H)
            m = offs < H
            xv = tl.load(x_ptr + row * stride_x + offs, mask=m, other=0.0)
            tl.store(slot_p + row * stride_slot + offs, xv, mask=m)
        f_off = row * FLAG_STRIDE
        cur = tl.atomic_add(flag_p + f_off, 0, sem="acquire", scope="sys")
        seq = cur + 1
        tl.atomic_xchg(flag_p + f_off, seq, sem="release", scope="sys")
        v = tl.atomic_add(pflag_p + f_off, 0, sem="acquire", scope="sys")
        while v != seq:
            v = tl.atomic_add(
                pflag_p + f_off, 0, sem="acquire", scope="sys"
            )

    # ---- LDS map of the staging regions (see _dma_chunk_to_lds):
    #   (array a in {0:x, 1:res, 2:peer}, chunk c) lives at
    #   LDS_GUARD_BYTES + (a * n_chunks + c) * LDS_SLOT_BYTES, wave w's 64
    #   elements at +256*w. Every chunk keeps its OWN slot set, so passes
    #   2-3 can re-read any chunk at any time (no staleness).
    n_chunks = H // PIPELINE_CHUNK
    offs_c = tl.arange(0, PIPELINE_CHUNK)
    wave_off = (offs_c >> 6) << 8
    var_acc = 0.0

    # ==== PASS 1: staged walk, chunk i+1 DMA overlapping chunk i compute.
    if STAGE_LDS:
        # entry drain: the region's vmcnt must count only our staging ops
        _asm_vmcnt_drain(offs_c.to(tl.int32))
        # prologue: stage chunk 0
        _stage_chunk_dma(x_ptr, row, stride_x, 0, ((0) * n_chunks + (0)) * LDS_SLOT_BYTES)
        _stage_chunk_dma(res_ptr, row, stride_res, 0, ((1) * n_chunks + (0)) * LDS_SLOT_BYTES)
        if PEER and PEER_LDS:
            _stage_chunk_dma(peer_p, row, stride_slot, 0, ((2) * n_chunks + (0)) * LDS_SLOT_BYTES)
        for i in range(n_chunks):
            # issue chunk i+1 staging BEFORE consuming chunk i (overlap)
            if i + 1 < n_chunks:
                elem_next = (i + 1) * PIPELINE_CHUNK
                _stage_chunk_dma(
                    x_ptr, row, stride_x, elem_next, ((0) * n_chunks + (i + 1)) * LDS_SLOT_BYTES
                )
                _stage_chunk_dma(
                    res_ptr, row, stride_res, elem_next, ((1) * n_chunks + (i + 1)) * LDS_SLOT_BYTES
                )
                if PEER and PEER_LDS:
                    _stage_chunk_dma(
                        peer_p, row, stride_slot, elem_next,
                        ((2) * n_chunks + (i + 1)) * LDS_SLOT_BYTES,
                    )
            # consume chunk i: wait until only chunk i+1's ops are in flight
            # (mid-walk: vmcnt(n_ops) emitted inline; final chunk: vmcnt(0))
            if i + 1 < n_chunks:
                m0x = (LDS_GUARD_BYTES + (0) * n_chunks * LDS_SLOT_BYTES
                      + (i) * LDS_SLOT_BYTES + wave_off)
                m0r = (LDS_GUARD_BYTES + (1) * n_chunks * LDS_SLOT_BYTES
                      + (i) * LDS_SLOT_BYTES + wave_off)
                (xs, _sx1, _sx2) = tl.inline_asm_elementwise(
                    asm=_lds_read_asm(PEER, 2),
                    constraints="=&v,=&v,=&s,v",
                    args=[m0x],
                    dtype=[tl.bfloat16, tl.int32, tl.int32],
                    is_pure=False,
                    pack=1,
                )
                (rs, _sr1, _sr2) = tl.inline_asm_elementwise(
                    asm=_lds_read_asm(PEER, 2),
                    constraints="=&v,=&v,=&s,v",
                    args=[m0r],
                    dtype=[tl.bfloat16, tl.int32, tl.int32],
                    is_pure=False,
                    pack=1,
                )
                if PEER:
                    if PEER_LDS:
                        m0p = (LDS_GUARD_BYTES + (2) * n_chunks * LDS_SLOT_BYTES
                              + (i) * LDS_SLOT_BYTES + wave_off)
                        (ps, _sp1, _sp2) = tl.inline_asm_elementwise(
                            asm=_lds_read_asm(PEER, 2),
                            constraints="=&v,=&v,=&s,v",
                            args=[m0p],
                            dtype=[tl.bfloat16, tl.int32, tl.int32],
                            is_pure=False,
                            pack=1,
                        )
                    else:
                        # peer partition: register load with its wait INSIDE
                        # the same asm block (review W-2). Its vmcnt count is
                        # the same n_ops: this load joins chunk i's ops to
                        # retire before chunk i+1's may remain in flight.
                        paddr = tl.cast(
                            peer_p + row * stride_slot
                            + i * PIPELINE_CHUNK + offs_c,
                            tl.int64,
                        )
                        (ps,) = tl.inline_asm_elementwise(
                            asm=_reg_load_asm(PEER, 2),
                            constraints="=&v,v",
                            args=[paddr],
                            dtype=[tl.bfloat16],
                            is_pure=False,
                            pack=1,
                        )
            else:
                xs = _consume_chunk_lds(((0) * n_chunks + (i)) * LDS_SLOT_BYTES)
                rs = _consume_chunk_lds(((1) * n_chunks + (i)) * LDS_SLOT_BYTES)
                if PEER:
                    if PEER_LDS:
                        ps = _consume_chunk_lds(((2) * n_chunks + (i)) * LDS_SLOT_BYTES)
                    else:
                        paddr = tl.cast(
                            peer_p + row * stride_slot
                            + i * PIPELINE_CHUNK + offs_c,
                            tl.int64,
                        )
                        (ps,) = tl.inline_asm_elementwise(
                            asm=_REG_LOAD_ZERO_ASM,
                            constraints="=&v,v",
                            args=[paddr],
                            dtype=[tl.bfloat16],
                            is_pure=False,
                            pack=1,
                        )
            if PEER:
                xf = (xs.to(tl.float32) + ps.to(tl.float32)).to(tl.bfloat16)
            else:
                xf = xs
            s = xf.to(tl.float32) + rs.to(tl.float32)
            var_acc += tl.sum(s * s)
    else:
        for i in range(n_chunks):
            offs = i * PIPELINE_CHUNK + offs_c
            xs = tl.load(x_ptr + row * stride_x + offs)
            rs = tl.load(res_ptr + row * stride_res + offs)
            if PEER:
                ps = tl.load(peer_p + row * stride_slot + offs)
                xf = (xs.to(tl.float32) + ps.to(tl.float32)).to(tl.bfloat16)
            else:
                xf = xs
            s = xf.to(tl.float32) + rs.to(tl.float32)
            var_acc += tl.sum(s * s)

    var = var_acc / H
    rstd = tl.math.rsqrt(var + eps)

    # ==== PASS 2: weighted norm -> bf16 -> amax. Same expressions as the
    # base kernel's phase 2; the data comes from the staging (or memory in
    # the ablation arm), xf/s re-derived per chunk.
    amax = 0.0
    for i in range(n_chunks):
        offs = i * PIPELINE_CHUNK + offs_c
        m = offs < H
        w = tl.load(weight_ptr + offs, mask=m, other=0.0)
        if STAGE_LDS:
            xs = _consume_chunk_lds(((0) * n_chunks + (i)) * LDS_SLOT_BYTES)
            rs = _consume_chunk_lds(((1) * n_chunks + (i)) * LDS_SLOT_BYTES)
            if PEER:
                if PEER_LDS:
                    ps = _consume_chunk_lds(((2) * n_chunks + (i)) * LDS_SLOT_BYTES)
                else:
                    ps = tl.load(peer_p + row * stride_slot + offs)
        else:
            xs = tl.load(x_ptr + row * stride_x + offs)
            rs = tl.load(res_ptr + row * stride_res + offs)
            if PEER:
                ps = tl.load(peer_p + row * stride_slot + offs)
        if PEER:
            xf = (xs.to(tl.float32) + ps.to(tl.float32)).to(tl.bfloat16)
        else:
            xf = xs
        s = xf.to(tl.float32) + rs.to(tl.float32)
        y = (s * rstd) * w.to(tl.float32)
        yb = y.to(tl.bfloat16)
        amax = tl.maximum(amax, tl.max(tl.abs(yb.to(tl.float32))))

    # ---- scale + inverse scale (exact contract of dynamic_scaled_int8_quant)
    scale_val = amax / 127.0
    tl.store(scale_ptr + row, scale_val)
    inv_s = tl.where(amax == 0.0, 0.0, 127.0 / amax)

    # ==== PASS 3: quantize + write the new residual last (identical).
    for i in range(n_chunks):
        offs = i * PIPELINE_CHUNK + offs_c
        m = offs < H
        w = tl.load(weight_ptr + offs, mask=m, other=0.0)
        if STAGE_LDS:
            xs = _consume_chunk_lds(((0) * n_chunks + (i)) * LDS_SLOT_BYTES)
            rs = _consume_chunk_lds(((1) * n_chunks + (i)) * LDS_SLOT_BYTES)
            if PEER:
                if PEER_LDS:
                    ps = _consume_chunk_lds(((2) * n_chunks + (i)) * LDS_SLOT_BYTES)
                else:
                    ps = tl.load(peer_p + row * stride_slot + offs)
        else:
            xs = tl.load(x_ptr + row * stride_x + offs)
            rs = tl.load(res_ptr + row * stride_res + offs)
            if PEER:
                ps = tl.load(peer_p + row * stride_slot + offs)
        if PEER:
            xf = (xs.to(tl.float32) + ps.to(tl.float32)).to(tl.bfloat16)
        else:
            xf = xs
        s = xf.to(tl.float32) + rs.to(tl.float32)
        y = (s * rstd) * w.to(tl.float32)
        yb = y.to(tl.bfloat16)
        q = _nearbyint(yb.to(tl.float32) * inv_s)
        q = tl.minimum(tl.maximum(q, -128.0), 127.0)
        tl.store(out_ptr + row * stride_out + offs, q.to(tl.int8), mask=m)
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
class ArNormQuantComm:
    """Own + peer symmetric buffers for the one-shot 2-rank AR kernel."""

    def __init__(self, group: Any, rows: int, hidden: int) -> None:
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        self.group = group
        self.rows = rows
        self.hidden = hidden
        data_bytes = rows * hidden * 2  # bf16
        flag_bytes = rows * FLAG_STRIDE_BYTES
        # registered BEFORE any graph capture; pointers are process-lifetime
        self.data_ptrs = CustomAllreduce.create_shared_buffer(
            data_bytes, group=group
        )
        self.flag_ptrs = CustomAllreduce.create_shared_buffer(
            flag_bytes, group=group
        )
        rank = torch.distributed.get_rank(group=group)
        peer = 1 - rank
        assert len(self.data_ptrs) == 2, "TP=2 only (v2 scope)"
        self.data_ptr = self.data_ptrs[rank]
        self.peer_data_ptr = self.data_ptrs[peer]
        self.flag_ptr = self.flag_ptrs[rank]
        self.peer_flag_ptr = self.flag_ptrs[peer]
        self.flag_stride = FLAG_STRIDE_BYTES // 4  # int32 elements
        # flags start at 0 -> first derived sequence is 1
        _zero_flags(self.flag_ptr, rows * self.flag_stride)

    @property
    def peer_args(self) -> tuple[int, int, int, int]:
        return (
            self.data_ptr,
            self.peer_data_ptr,
            self.flag_ptr,
            self.peer_flag_ptr,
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


def _local_readiness() -> tuple[bool, str, Any]:
    if torch.distributed.get_world_size(group=None) != 2:
        return False, "world_size != 2", None
    try:
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        if tp.world_size != 2:
            return False, "tp world_size != 2", None
        cpu_group = tp.cpu_group
    except Exception as e:  # noqa: BLE001 - readiness probing must not crash
        return False, f"tp group unavailable: {e}", None
    try:
        import vllm._custom_ops as ops  # noqa: PLC0415

        if not hasattr(ops, "allocate_shared_buffer_and_handle"):
            return False, "_C shared-buffer IPC ops unavailable", None
    except Exception as e:  # noqa: BLE001
        return False, f"_C ops unavailable: {e}", None
    return True, "ready", cpu_group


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
                if comm.hidden != hidden:
                    return (
                        False,
                        f"hidden {hidden} != comm hidden {comm.hidden}",
                        None,
                    )
                if rows > comm.rows:
                    return (
                        False,
                        f"rows {rows} > comm rows {comm.rows}",
                        None,
                    )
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
        return _decision["enabled"], _decision["reason"], _decision["comm"]


# ---------------------------------------------------------------------------
# launchers
# ---------------------------------------------------------------------------
def _pipeline_mode() -> int:
    """0 = shipped kernel (default), 1 = pipeline + LDS staging,
    2 = pipeline structure with plain loads (ablation arm)."""
    raw = os.environ.get("VLLM_AR_NORM_QUANT_LDS_PIPELINE", "0")
    return {
        "0": 0,
        "1": 1,
        "2": 2,
        "off": 0,
        "lds": 1,
        "pipeline": 1,
        "nostage": 2,
    }.get(raw.strip().lower(), 0)


def _peer_lds_mode() -> bool:
    """Partition of the peer row in the staged pipeline: DMA->LDS (True) or
    register loads (False, the proven direction). Gated until the XGMI
    direct-to-LDS question is answered by the probe."""
    return os.environ.get("VLLM_AR_NORM_QUANT_PEER_LDS", "0").strip() in (
        "1",
        "true",
        "yes",
    )


def _launch(
    result: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    residual: torch.Tensor,
    epsilon: float,
    comm: ArNormQuantComm | None,
) -> None:
    rows, hidden = input.shape
    block = min(triton.next_power_of_2(hidden), 2048)
    grid = (rows,)
    assert scale.stride(0) == 1, "scale must be [rows, 1] contiguous"
    if comm is None:
        slot_ptr = 0
        peer_ptr = 0
        flag_ptr = 0
        peer_flag_ptr = 0
        flag_stride = FLAG_STRIDE_BYTES // 4
    else:
        slot_ptr = comm.data_ptr
        peer_ptr = comm.peer_data_ptr
        flag_ptr = comm.flag_ptr
        peer_flag_ptr = comm.peer_flag_ptr
        flag_stride = comm.flag_stride
    mode = _pipeline_mode()
    # Staging capacity: every chunk keeps its own slot set (3 arrays * 2 KiB
    # per 512-element chunk = 12 * hidden bytes) and the whole region must
    # fit under the 64 KiB LDS of a CU with the guard. Hidden must also be
    # a whole number of chunks (the staging is mask-free).
    max_hidden = (60 * 1024) // 12
    if mode and (
        hidden % PIPELINE_CHUNK.value != 0 or hidden > max_hidden
    ):
        _log_once(
            "pipeline_chunk_guard",
            f"triton_ar_norm_quant: LDS pipeline needs hidden % "
            f"{PIPELINE_CHUNK.value} == 0 and hidden <= {max_hidden} "
            f"(LDS staging capacity; got {hidden}); using the shipped "
            f"kernel",
            "warning",
        )
        mode = 0
    if mode == 0:
        _norm_quant_int8_kernel[grid](
            input,
            residual,
            weight,
            result,
            scale,
            slot_ptr,
            peer_ptr,
            flag_ptr,
            peer_flag_ptr,
            epsilon,
            input.stride(0),
            residual.stride(0),
            result.stride(0),
            hidden,  # stride_slot: the comm slot is contiguous [MAX_ROWS, hidden]
            H=hidden,
            BLOCK_H=block,
            PEER=comm is not None,
            FLAG_STRIDE=flag_stride,
            num_warps=_NUM_WARPS,
        )
        return
    _log_once(
        "pipeline_active",
        f"triton_ar_norm_quant: PIPELINE variant ACTIVE (mode={mode}, "
        f"stage_lds={mode == 1}, peer_lds={_peer_lds_mode()}, "
        f"shape={rows}x{hidden})",
    )
    _norm_quant_int8_pipeline_kernel[grid](
        input,
        residual,
        weight,
        result,
        scale,
        slot_ptr,
        peer_ptr,
        flag_ptr,
        peer_flag_ptr,
        epsilon,
        input.stride(0),
        residual.stride(0),
        result.stride(0),
        hidden,
        H=hidden,
        BLOCK_H=block,
        PEER=comm is not None,
        FLAG_STRIDE=flag_stride,
        STAGE_LDS=mode == 1,
        PEER_LDS=_peer_lds_mode(),
        num_warps=_NUM_WARPS,
    )


def _fallback_norm_quant(
    result: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    residual: torch.Tensor,
    epsilon: float,
    reduced: torch.Tensor | None = None,
) -> None:
    """The exact chain this op replaces, executed inside the single node:
    (all-reduce +) the native fused_add_rms_norm decomposition
    (vllm/ir/ops/layernorm.py, expression for expression) +
    ``_C.dynamic_scaled_int8_quant`` into the same buffers. No extra kernels
    over the unfused graph beyond the chain itself.

    Note: the expressions are identical to the baseline chain, but this
    fallback runs EAGER torch while the baseline is inductor-compiled --
    the same class-3 reduction-order caveat (~1e-7) applies between them.
    """
    x_in = input if reduced is None else reduced
    orig_dtype = x_in.dtype
    xf = x_in.to(torch.float32)
    s = xf + residual.to(torch.float32)
    residual.copy_(s.to(residual.dtype))
    var = (s * s).mean(dim=-1, keepdim=True)
    y = s * torch.rsqrt(var + epsilon)
    y = y.to(weight.dtype) * weight
    normed = y.to(orig_dtype)
    torch.ops._C.dynamic_scaled_int8_quant(
        result=result, input=normed, scale=scale, azp=None
    )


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
) -> None:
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
        _fallback_norm_quant(result, input, weight, scale, residual, epsilon)
        return
    _log_once(
        "active_norm",
        f"triton_norm_quant_int8 path ACTIVE (one-shot; shape="
        f"{tuple(input.shape)})",
    )
    _launch(result, input, weight, scale, residual, epsilon, None)


def _norm_quant_int8_fake(
    result: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
    residual: torch.Tensor,
) -> None:
    # Mutating op: the buffers carry the metas, nothing to return.
    return None


def _ar_norm_quant_int8_impl(
    result: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
    residual: torch.Tensor,
) -> None:
    rows, hidden = input.shape
    use, reason, comm = get_decision(rows, hidden)
    if not use or comm is None or not _contract_ok(
        result, input, weight, scale, residual
    ):
        if use:
            reason = "dtype contract (result/scale/residual/weight)"
        _log_once(
            "fallback_ar",
            f"triton_ar_norm_quant_int8 falling back to the unfused chain "
            f"(one-shot): {reason}",
            "warning",
        )
        from vllm.distributed import tensor_model_parallel_all_reduce

        reduced = tensor_model_parallel_all_reduce(input)
        _fallback_norm_quant(
            result, input, weight, scale, residual, epsilon, reduced=reduced
        )
        return
    _log_once(
        "active_ar",
        f"triton_ar_norm_quant_int8 path ACTIVE (one-shot; shape="
        f"{tuple(input.shape)})",
    )
    _launch(result, input, weight, scale, residual, epsilon, comm)


def _ar_norm_quant_int8_fake(
    result: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    epsilon: float,
    residual: torch.Tensor,
) -> None:
    return None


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (quant int8 [M,H], scale fp32 [M,1], res_out bf16 [M,H])."""
    if peer is None:
        xf = input
    else:
        xf = (input.to(torch.float32) + peer.to(torch.float32)).to(
            torch.bfloat16
        )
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
