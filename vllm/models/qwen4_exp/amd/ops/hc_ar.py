# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""All-reduce + HC combine + grouped Gemma RMSNorm, in one launch.

The chain it replaces, per layer at decode:

    block   = all_reduce(attn_out_partial)        # cross_device_reduce_1stage
    out, y  = hc_combine_norm(residual, block,    # _hc_combine_norm_kernel
                              injection, weight)

Two launches on the same stream, and the reduce writes ``block`` to HBM for the
combine to read it straight back. This runs both inside the launch that already
pays the cross-rank rendez-vous.

``block`` is ONE stream wide -- ``[rows, hc_dim]``, not the multi-stream state
``residual`` is (``[rows, hc_count * hc_dim]``): the reduced row is added to
every stream, each scaled by its own injection gate. So the all-reduce is over
``rows * hc_dim`` elements, and the grid is one program per ``(row, stream)``
cell -- the same shape the kernel it replaces used, which is what keeps the
RMSNorm's reduction tree identical.

The all-reduce half is NOT re-implemented: it is ``ar_norm_quant.py``'s
one-shot publish/spin/peer-load protocol and its symmetric-buffer plumbing,
reused verbatim (see that module's docstring for the gfx90a probe it comes
from -- peer *loads* rather than peer stores, integer-only atomics because
MI200 has no FP32 atomic add, and the sequence number derived IN-KERNEL from
the flag cell so a CUDA-graph replay never sails through on a stale sequence).

Numeric contract, against the two-launch chain:

* ``out`` (the combine result) is BIT-IDENTICAL: no reduction enters that
  expression, and ``x_f`` is ``bf16(fp32(self) + fp32(peer))`` -- the same sum
  the one-stage AR kernel's ``packed_reduce`` materialises for 2 ranks.
* ``y`` is within ONE bf16 ULP. The only divergence is the fp32 summation
  order of the RMSNorm's sum of squares (class-3, ~1e-7) -- the same caveat
  ``ar_norm_quant.py`` documents for its own ``var``. The test asserts the ULP
  bound and reports the exact number of elements that differ.
"""

from __future__ import annotations

import threading
from typing import Any

import torch

from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.kernels.triton import ar_norm_quant
from vllm.logger import init_logger
from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

# The fused kernel's grid is one program per row, and the program owns a whole
# row (published once, then one reduction per HC stream), so the regime bound
# is rows, not bytes. Above it the caller takes the two-launch chain: the
# epilogue is not what makes large batches expensive, and the one-shot AR's
# profitable regime is the same one ``FUSE_MAX_ROWS`` names.
FUSE_MAX_ROWS = ar_norm_quant.FUSE_MAX_ROWS

# The same num_warps as ``_hc_combine_norm_kernel``'s launch (its default). It
# is what makes the norm's sum-of-squares tree the same shape, i.e. what gives
# ``y`` a chance of being bit-identical rather than merely inside the ULP
# bound: the tile is one HC stream in both kernels.
NUM_WARPS = 4


@triton.jit
def _hc_combine_norm_ar_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    w_ptr,
    out_ptr,
    y_ptr,
    slot_ptr,
    peer0_ptr,
    peer1_ptr,
    peer2_ptr,
    flag_ptr,
    pflag0_ptr,
    pflag1_ptr,
    pflag2_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    stride_y,
    stride_ring,
    stride_flags,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    NP: tl.constexpr,
    FLAG_STRIDE: tl.constexpr,
) -> None:
    """One program per (row, HC stream): publish, wait for the peer, then sum
    the two ranks, combine and run the stream's grouped Gemma norm.

    The cell, not the row, is the unit: each program owns its own counter, its
    own publish cell and its own flag, so the four streams of a row run in
    parallel instead of one after another in a single block. The publish ring
    has ``NP`` slots per rank, ``slot = seq % NP``, and the failure mode
    (``!=`` spin, hang loudly) is ``ar_norm_quant.py``'s, unchanged.
    """
    row = tl.program_id(0)
    stream = tl.program_id(1)
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC_DIM)
    cell = row * HC + stream

    # int64 scalar args -> pointers: the peer buffers arrive as raw addresses
    # opened from hipIpc handles. The explicit i64 promotion is load-bearing --
    # Triton infers a Python int as i32 when it fits, and tt.int_to_ptr rejects
    # an i32 operand (measured 2026-10-22, see ar_norm_quant.py).
    slot_p = tl.cast(slot_ptr.to(tl.int64), tl.pointer_type(tl.bfloat16))
    flag_p = tl.cast(flag_ptr.to(tl.int64), tl.pointer_type(tl.int32))
    peer0_p = tl.cast(peer0_ptr.to(tl.int64), tl.pointer_type(tl.bfloat16))
    peer1_p = tl.cast(peer1_ptr.to(tl.int64), tl.pointer_type(tl.bfloat16))
    peer2_p = tl.cast(peer2_ptr.to(tl.int64), tl.pointer_type(tl.bfloat16))
    pflag0_p = tl.cast(pflag0_ptr.to(tl.int64), tl.pointer_type(tl.int32))
    pflag1_p = tl.cast(pflag1_ptr.to(tl.int64), tl.pointer_type(tl.int32))
    pflag2_p = tl.cast(pflag2_ptr.to(tl.int64), tl.pointer_type(tl.int32))

    offs = tl.arange(0, HC_PAD)
    m = offs < HC_DIM
    rel = stream * HC_DIM + offs
    # One tile of the block row. Every stream consumes the SAME reduced row
    # (scaled by its own gate), so each (row, stream) program publishes its own
    # copy into its own ring cell: the four copies are the same bytes, and each
    # program then owns its own flag, its own counter and its own read.
    block = tl.load(block_ptr + row * stride_block + offs, mask=m, other=0.0)

    peer_off = 0
    if NP:
        # ---- publish, release, wait. Data stores strictly before the release.
        f_off = cell * FLAG_STRIDE  # my monotone counter cell
        cur = tl.atomic_add(flag_p + f_off, 0, sem="acquire", scope="sys")
        seq = cur + 1
        slot = seq % NP
        ring_off = slot * stride_ring + cell * HC_DIM
        pub_off = (stride_flags + slot * stride_flags + cell) * FLAG_STRIDE
        tl.store(slot_p + ring_off + offs, block, mask=m)
        tl.atomic_xchg(flag_p + pub_off, seq, sem="release", scope="sys")
        # An atomic RMW spins, a plain load does not: `tl.load(volatile=True)`
        # inside the loop was measured 2026-12-13 to hang the engine at the
        # first in-regime site (the PYNCCL watchdog fired 10 min later), i.e.
        # exactly the hoist-out-of-the-loop hazard `ar_norm_quant.py` records --
        # "an atomic RMW is effects-bearing, so neither Triton's LICM nor LLVM
        # may hoist it". The RMW costs a GMI round trip per poll, and that price
        # is part of what this seam measures.
        # `!= seq` (fail loud) rather than `< seq` (fail silent): a peer ahead
        # by a multiple of NP maps onto this same slot carrying a different
        # sequence, and `!=` then hangs both ranks instead of reading another
        # call's data.
        v = tl.atomic_add(pflag0_p + pub_off, 0, sem="acquire", scope="sys")
        while v != seq:
            v = tl.atomic_add(pflag0_p + pub_off, 0, sem="acquire", scope="sys")
        if NP > 1:
            v = tl.atomic_add(pflag1_p + pub_off, 0, sem="acquire", scope="sys")
            while v != seq:
                v = tl.atomic_add(
                    pflag1_p + pub_off, 0, sem="acquire", scope="sys"
                )
        if NP > 2:
            v = tl.atomic_add(pflag2_p + pub_off, 0, sem="acquire", scope="sys")
            while v != seq:
                v = tl.atomic_add(
                    pflag2_p + pub_off, 0, sem="acquire", scope="sys"
                )
        # commit my monotone counter LAST: only I read it, and the next launch
        # sees it through kernel completion, not through a fence.
        tl.store(flag_p + f_off, seq)
        peer_off = ring_off

    # x_f: my block row and the peer's summed in fp32 and rounded ONCE to bf16
    # -- exactly the value the one-stage AR kernel materialises.
    if NP:
        acc = block.to(tl.float32)
        acc += tl.load(peer0_p + peer_off + offs, mask=m, other=0.0).to(
            tl.float32
        )
        if NP > 1:
            acc += tl.load(peer1_p + peer_off + offs, mask=m, other=0.0).to(
                tl.float32
            )
        if NP > 2:
            acc += tl.load(peer2_p + peer_off + offs, mask=m, other=0.0).to(
                tl.float32
            )
        xf = acc.to(tl.bfloat16)
    else:
        xf = block

    inj = tl.load(inj_ptr + row * stride_inj + stream).to(tl.float32)
    inj = 2.0 * tl.sigmoid(inj / HC)
    res = tl.load(res_ptr + row * stride_res + rel, mask=m, other=0.0)
    # Round the materialized combine result before normalization. This is the
    # unfused combine -> RMSNorm boundary.
    out = (res.to(tl.float32) + xf.to(tl.float32) * inj).to(
        out_ptr.dtype.element_ty
    )
    tl.store(out_ptr + row * stride_out + rel, out, mask=m)

    o32 = out.to(tl.float32)
    rrms = tl.rsqrt(tl.sum(o32 * o32) / HC_DIM + EPS)

    w = tl.load(w_ptr + (offs if W_SHARED else rel), mask=m, other=0.0)
    y = o32 * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + row * stride_y + rel, y, mask=m)


class HcCombineNormArComm:
    """Symmetric buffers for the fused kernel: ``ar_norm_quant``'s one-shot
    AR-rec comm, sized in (row, stream) CELLS -- one program owns one cell, so
    it needs its own ring slot, flag and counter."""

    def __init__(self, group: Any, rows: int, hidden: int) -> None:
        self._comm = ar_norm_quant.ArNormQuantComm(group, rows, hidden)
        self.rows = self._comm.rows
        self.hidden = self._comm.hidden

    @property
    def peers(self) -> int:
        return self._comm.peers

    def launch_args(self) -> dict[str, Any]:
        c = self._comm
        return {
            "slot_ptr": c.data_ptr,
            "peer_ptrs": list(c.peer_data_ptrs) + [0, 0, 0],
            "flag_ptr": c.flag_ptr,
            "peer_flag_ptrs": list(c.peer_flag_ptrs) + [0, 0, 0],
            # every rank's buffer has the same geometry, so one stride indexes
            # all of them
            "stride_ring": c.rows * c.hidden,
            "stride_flags": c.rows,
            "flag_stride": c.flag_stride,
            "npeers": c.peers,
        }


_lock = threading.Lock()
_decision: dict[str, Any] | None = None


def _get_decision(cells: int, hidden: int, hc: int) -> tuple[bool, str, Any]:
    """The COLLECTIVE activation predicate, frozen at the first eager call.

    Both TP ranks must take the same branch at every site: one rank spinning on
    a flag the other never writes is a GPU hang inside a captured graph. So the
    readiness vote and the shared-buffer outcome are both voted, and any
    collective failure freezes fallback on BOTH sides. The reasoning, the
    capture-time refusal and the per-call bounds check are ``ar_norm_quant``'s
    (that module's ``get_decision``), applied to this site's own comm.
    """
    global _decision
    with _lock:
        if _decision is not None:
            comm = _decision["comm"]
            if comm is not None:
                ok, why = _bounds_ok(cells, hidden, comm)
                if not ok:
                    return False, why, None
            return _decision["enabled"], _decision["reason"], comm
        ready, info, cpu_group = ar_norm_quant._local_readiness()
        try:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                ready = False
                info = "first call during graph capture"
        except Exception:  # noqa: BLE001 - no CUDA context: not capturing
            pass
        voted = ar_norm_quant._collective_and(ready, cpu_group)
        if ready and not voted:
            info = "peer rank not ready (collective decision)"
        comm = None
        if voted:
            try:
                # Sized by the FUSED regime in (row, stream) cells, not by the
                # whole decode universe: above it the op takes the two-launch
                # chain, so a buffer for 256 rows would be dead weight.
                comm = HcCombineNormArComm(cpu_group, FUSE_MAX_ROWS * hc, hidden)
            except Exception as e:  # noqa: BLE001
                info = f"shared-buffer init failed: {e}"
        final = ar_norm_quant._collective_and(comm is not None, cpu_group)
        if comm is not None and not final:
            comm = None
            info = "peer comm init failed (collective decision)"
        enabled = bool(final)
        _decision = {
            "enabled": enabled,
            "reason": info if not enabled else "ready",
            "comm": comm,
        }
        if comm is not None:
            ok, why = _bounds_ok(cells, hidden, comm)
            if not ok:
                return False, why, None
        return enabled, _decision["reason"], comm


def _bounds_ok(cells: int, hidden: int, comm: Any) -> tuple[bool, str]:
    """Rank-symmetric by construction (TP ranks run the same shapes), like
    every per-call condition here. Never launch out of bounds into local AND
    peer memory."""
    if comm.hidden != hidden:
        return False, f"hidden {hidden} != comm hidden {comm.hidden}"
    if cells > comm.rows:
        return False, f"cells {cells} > comm cells {comm.rows} (fused regime)"
    return True, ""


_logged: set[str] = set()


def _log_once(key: str, msg: str, level: str = "info") -> None:
    if key in _logged:
        return
    _logged.add(key)
    getattr(logger, level)(msg)


def _contract_ok(
    block: torch.Tensor,
    residual: torch.Tensor,
    injection: torch.Tensor,
    weight: torch.Tensor,
) -> bool:
    return (
        block.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and injection.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and block.stride(1) == 1
        and residual.stride(1) == 1
        and injection.stride(1) == 1
        and weight.is_contiguous()
    )


def _launch(
    out: torch.Tensor,
    y: torch.Tensor,
    block: torch.Tensor,
    residual: torch.Tensor,
    injection: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    hc_count: int,
    comm: Any,
) -> None:
    """Launch the fused kernel. ``comm is None`` takes the NP=0 form: the
    epilogue alone, on an already-reduced block. That is the shape the
    numerics gate drives it in, against ``hc_combine_norm`` as the oracle."""
    rows, dim = residual.shape
    hc_dim = dim // hc_count
    assert block.shape == (rows, hc_dim), (
        f"block {tuple(block.shape)} must be one {(rows, hc_dim)} stream"
    )
    if comm is None:
        slot_ptr = flag_ptr = 0
        peer_ptrs = [0, 0, 0]
        peer_flag_ptrs = [0, 0, 0]
        stride_ring = stride_flags = 0
        flag_stride = ar_norm_quant.FLAG_STRIDE_BYTES // 4
        npeers = 0
    else:
        a = comm.launch_args()
        slot_ptr, flag_ptr = a["slot_ptr"], a["flag_ptr"]
        peer_ptrs, peer_flag_ptrs = a["peer_ptrs"], a["peer_flag_ptrs"]
        stride_ring, stride_flags = a["stride_ring"], a["stride_flags"]
        flag_stride, npeers = a["flag_stride"], a["npeers"]
    _hc_combine_norm_ar_kernel[(rows, hc_count)](
        block,
        residual,
        injection,
        weight,
        out,
        y,
        slot_ptr,
        peer_ptrs[0],
        peer_ptrs[1],
        peer_ptrs[2],
        flag_ptr,
        peer_flag_ptrs[0],
        peer_flag_ptrs[1],
        peer_flag_ptrs[2],
        block.stride(0),
        residual.stride(0),
        injection.stride(0),
        out.stride(0),
        y.stride(0),
        stride_ring,
        stride_flags,
        HC_DIM=hc_dim,
        HC=hc_count,
        W_SHARED=weight.numel() == hc_dim,
        EPS=eps,
        NP=npeers,
        FLAG_STRIDE=flag_stride,
        num_warps=NUM_WARPS,
    )


def _hc_combine_norm_ar_impl(
    residual: torch.Tensor,
    block: torch.Tensor,
    injection: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, dim = residual.shape
    hc_dim = dim // hc_count
    comm = None
    if _contract_ok(block, residual, injection, weight):
        use, reason, comm = _get_decision(rows * hc_count, hc_dim, hc_count)
        if not use:
            comm = None
            if rows <= FUSE_MAX_ROWS:
                # In-regime and not fused: a real fallback, worth a warning.
                _log_once(
                    "fallback_hc_ar",
                    f"hc_combine_norm_ar unfused chain (one-shot; "
                    f"shape={tuple(block.shape)}): {reason}",
                    "warning",
                )
            else:
                # Expected: prefill-scale rows take the two-launch chain.
                _log_once(
                    "fallback_hc_ar_regime",
                    f"hc_combine_norm_ar two-launch chain above the fused "
                    f"regime (one-shot; shape={tuple(block.shape)}): {reason}",
                )
    if comm is None:
        # The exact chain, in this node: reduce, then the same combine+norm
        # kernel every other site runs.
        reduced = tensor_model_parallel_all_reduce(block)
        return hc_combine_norm(residual, reduced, injection, weight, eps, hc_count)

    _log_once(
        "active_hc_ar",
        f"hc_combine_norm_ar path ACTIVE (one-shot; shape={tuple(block.shape)})",
    )
    out = residual.new_empty(residual.shape)
    y = residual.new_empty(residual.shape)
    _launch(out, y, block, residual, injection, weight, eps, hc_count, comm)
    return out, y


def _hc_combine_norm_ar_fake(
    residual: torch.Tensor,
    block: torch.Tensor,
    injection: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del block, injection, weight, eps, hc_count
    return residual.new_empty(residual.shape), residual.new_empty(residual.shape)


direct_register_custom_op(
    op_name="qwen4_exp_hc_combine_norm_ar",
    op_func=_hc_combine_norm_ar_impl,
    fake_impl=_hc_combine_norm_ar_fake,
)


def hc_combine_norm_ar(
    residual: torch.Tensor,
    block: torch.Tensor,
    injection: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine a RANK-PARTIAL block output with the residual and normalize.

    ``block`` is what the row-parallel projection produced before its all-
    reduce; the reduce happens inside this op, fused with the combine.
    """
    return torch.ops.vllm.qwen4_exp_hc_combine_norm_ar(
        residual, block, injection, weight, eps, hc_count
    )
