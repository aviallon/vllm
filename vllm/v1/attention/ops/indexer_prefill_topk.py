# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Streaming top-k for the DeepSeek-V4.1 sparse indexer's *prefill* path.

`fp8_mqa_logits_torch` computes the indexer scores as one dense tensor
``[H, M, N]`` in fp32, reduces it over heads into ``[M, N]``, and hands that
to ``top_k_per_row_prefill``. At ``H=32, M=512, N=32768`` the dense tensor is
exactly 2 GiB, which is what makes a long prefill die with
``torch.OutOfMemoryError: 2.00 GiB requested``; the same tensor is also the
reason the fallback is slow, because it is pure memory traffic.

The selection only ever needs ``topk`` positions per row. This module computes
the same scores **tiled over N** and merges a running top-k, so the live set is
``O(H * row_block * n_block + rows * topk)`` instead of ``O(H * M * N)`` -- the
peak no longer grows with the context length. The arithmetic is unchanged
(``O(H*M*N*D)``): this buys memory and traffic, not flops.
"""

from __future__ import annotations

import torch

# Tuned for "the peak must not grow with N": with H=32 these give a ~100 MB
# transient at the shapes that OOM today (see `streaming_peak_bytes`).
DEFAULT_ROW_BLOCK = 128
DEFAULT_N_BLOCK = 4096


def streaming_peak_bytes(
    num_heads: int,
    head_dim: int,
    topk: int,
    row_block: int = DEFAULT_ROW_BLOCK,
    n_block: int = DEFAULT_N_BLOCK,
) -> int:
    """Peak transient of the streaming path, in bytes.

    Independent of the context length: the only tensors that scale with ``N``
    are the gathered ``k`` itself (``N * head_dim`` fp8 plus its bf16 copy),
    which the caller already holds.

    The dominant term is the ``[row_block, H, n_block]`` score tile. It exists
    twice for one moment: as the bf16 GEMM output (2 bytes) and as the fp32
    tile it is cast to (4 bytes).
    """
    tile = row_block * num_heads * n_block
    merge = row_block * (topk + n_block) * 4 * 2  # values + indices, fp32+int32
    return tile * (2 + 4) + merge


def dense_peak_bytes(num_heads: int, num_rows: int, num_kv: int) -> int:
    """Peak of the dense path this replaces, in bytes.

    ``einsum("mhd,nd->hmn")`` produces bf16, then ``.float()`` doubles it, then
    ``* scale``, ``.relu()`` and ``* weights`` each want an fp32 copy of the
    same ``[H, M, N]`` shape before the head reduction collapses it. Two live
    fp32 copies is the floor of what torch allocates here; the observed failure
    is a single 2 GiB request, i.e. one ``[H, M, N]`` fp32 buffer at
    ``H=32, M=512, N=32768``.
    """
    return 2 * num_heads * num_rows * num_kv * 4


def _capturing(device: torch.device) -> bool:
    """Whether the current stream is being captured into a graph."""
    if device.type != "cuda":
        return False
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:  # noqa: BLE001 - unknown backend: assume the safe answer
        return True


def _live_kv_extent(
    cu_seqlen_ks: torch.Tensor, cu_seqlen_ke: torch.Tensor, num_kv: int
) -> tuple[int, int]:
    """The columns any row can reach: a chunk's rows never look outside their
    own [ks, ke) window, and for a causal prefill that window ends at the chunk's
    last position, so scanning past it is pure waste."""
    return int(cu_seqlen_ks.min()), int(cu_seqlen_ke.max())


def _row_valid(cols: torch.Tensor, ks: torch.Tensor, ke: torch.Tensor) -> torch.Tensor:
    """``ks[:, None] <= cols[None, :] < ke[:, None]``, as the dense path masks."""
    return (cols[None, :] >= ks[:, None]) & (cols[None, :] < ke[:, None])


def topk_from_dense_logits(
    logits: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    """Torch port of ``top_k_per_row_prefill`` (csrc/libtorch_stable/sampler.cu).

    Same contract as the CUDA kernel, which is the only consumer of `logits`:
    indices are **row-local** (relative to ``cu_seqlen_ks``, which is the row's
    segment start in the gathered K buffer -- `sampler.cu` emits
    ``pos - rowStart`` and `_localize_aiter_prefill_topk` exists precisely to
    bring AITER's absolute indices to the same convention), ``-1`` where nothing
    was reachable, and the rest are ordered by descending score. The kernel's
    tie-break is its own scan order, so ties are not reproduced -- they cannot
    be, and nothing downstream reads the order (the result is a set of positions
    to gather).
    """
    num_rows, num_kv = logits.shape
    rows = torch.arange(num_rows, device=logits.device)
    cols = torch.arange(num_kv, device=logits.device)
    ks = cu_seqlen_ks[rows]
    valid = _row_valid(cols, ks, cu_seqlen_ke[rows])
    masked = logits.masked_fill(~valid, float("-inf"))

    k = min(topk, num_kv)
    picked = torch.topk(masked, k, dim=-1, sorted=True)
    idx = picked.indices.to(torch.int32)
    idx = torch.where(picked.values == float("-inf"), -1, idx)
    idx = torch.where(idx >= 0, idx - ks[:, None], idx)
    if k < topk:
        pad = torch.full(
            (num_rows, topk - k), -1, dtype=torch.int32, device=logits.device
        )
        idx = torch.cat((idx, pad), dim=-1)
    return idx


def streaming_logits_topk(
    q: torch.Tensor,
    k_fp8: torch.Tensor,
    scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    topk: int,
    *,
    row_block: int = DEFAULT_ROW_BLOCK,
    n_block: int = DEFAULT_N_BLOCK,
    n_range: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Indexer top-k for prefill without materialising the dense score tensor.

    Same inputs and same output as
    ``topk_from_dense_logits(fp8_mqa_logits_torch(...), ...)``:

    Args:
        q: ``[M, H, D]``, fp8 (as handed to `fp8_mqa_logits_torch`).
        k_fp8: ``[N, D]``, fp8.
        scale: ``[N]`` or ``[N, 1]`` fp32, per-KV-token scale.
        weights: ``[M, H]`` fp32.
        cu_seqlen_ks: ``[M]`` int32, inclusive start of each row's KV window.
        cu_seqlen_ke: ``[M]`` int32, exclusive end of each row's KV window.
        topk: how many positions to keep per row.
        row_block: query rows scored per pass; the first half of the memory knob.
        n_block: KV columns scored per pass; the second half, and the one that
            keeps the peak flat in ``N``. `streaming_peak_bytes` is monotone in
            both.
        n_range: optional ``(lo, hi)`` narrowing of the scanned columns when
            the caller already knows the live KV extent. Defaults to
            ``(min(ks), max(ke))``, which costs one device sync -- skipped
            entirely while the stream is being captured, where a sync would
            abort the capture.

    Returns:
        ``[M, topk]`` int32, indices **relative to each row's `cu_seqlen_ks`**
        (the convention `top_k_per_row_prefill` emits and the attention gather
        consumes), ``-1`` for empty slots.

    """
    num_rows, num_heads, head_dim = q.shape
    num_kv = k_fp8.shape[0]
    assert k_fp8.shape[1] == head_dim, (k_fp8.shape, head_dim)
    assert weights.shape == (num_rows, num_heads), (weights.shape, q.shape)
    device = q.device
    if num_rows == 0:
        return torch.empty((0, topk), dtype=torch.int32, device=device)

    if n_range is None:
        # Narrowing needs one device sync, and a sync inside a captured graph is
        # a hard error: skip it there rather than make the path capture-unsafe.
        # Scanning the full range is only slower, never wrong.
        n_lo, n_hi = (
            (0, num_kv)
            if _capturing(device)
            else _live_kv_extent(cu_seqlen_ks, cu_seqlen_ke, num_kv)
        )
    else:
        n_lo, n_hi = n_range
    n_lo = max(0, min(n_lo, num_kv))
    n_hi = max(n_lo, min(n_hi, num_kv))

    # `k` is re-read once per row block; hoisting the fp8 -> bf16 cast out of
    # that loop keeps the conversion cost at O(N*D) rather than O(N*D*M/row).
    k_bf16 = k_fp8[n_lo:n_hi].to(torch.bfloat16)
    scale_flat = scale.reshape(-1)[n_lo:n_hi].to(torch.float32)

    out = torch.full((num_rows, topk), -1, dtype=torch.int32, device=device)
    if n_hi == n_lo:
        return out

    k_cols = torch.arange(n_lo, n_hi, device=device)
    width = topk + min(n_block, n_hi - n_lo)
    buf_val = torch.empty((row_block, width), dtype=torch.float32, device=device)
    buf_idx = torch.empty((row_block, width), dtype=torch.int32, device=device)

    for m0 in range(0, num_rows, row_block):
        m1 = min(m0 + row_block, num_rows)
        rows = m1 - m0
        run_val = torch.full(
            (rows, topk), float("-inf"), dtype=torch.float32, device=device
        )
        run_idx = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
        ks = cu_seqlen_ks[m0:m1]
        ke = cu_seqlen_ke[m0:m1]
        w_rows = weights[m0:m1].to(torch.float32)
        q_rows = q[m0:m1].reshape(rows * num_heads, head_dim).to(torch.bfloat16)

        for c0 in range(n_lo, n_hi, n_block):
            c1 = min(c0 + n_block, n_hi)
            ncols = c1 - c0

            # [rows*H, ncols] bf16, exactly the contraction the einsum does.
            part = q_rows @ k_bf16[c0 - n_lo : c1 - n_lo].T
            part = part.view(rows, num_heads, ncols).to(torch.float32)
            # The dense path's order: scale, then relu, then weight, then sum
            # over heads. All three are in place, so only one [rows,H,ncols]
            # fp32 tile is live at a time.
            part *= scale_flat[c0 - n_lo : c1 - n_lo]
            part.relu_()
            part *= w_rows[:, :, None]
            tile = part.sum(dim=1)

            cols = k_cols[c0 - n_lo : c1 - n_lo]
            tile = tile.masked_fill(~_row_valid(cols, ks, ke), float("-inf"))

            # Merge: select the best `topk` of (running top-k + this tile).
            # This is a radix select, not a sort; the cost per tile is
            # O(rows*(topk+ncols)), so the whole merge is
            # M*N*(topk/n_block + 1) element visits.
            vbuf = buf_val[:rows, :width]
            ibuf = buf_idx[:rows, :width]
            vbuf[:, :topk] = run_val
            ibuf[:, :topk] = run_idx
            vbuf[:, topk : topk + ncols] = tile
            ibuf[:, topk : topk + ncols] = cols
            picked = torch.topk(vbuf[:, : topk + ncols], topk, dim=-1, sorted=False)
            run_val = picked.values
            run_idx = ibuf[:, : topk + ncols].gather(1, picked.indices)

        # Descending by score, as the CUDA kernel emits it.
        order = torch.argsort(run_val, dim=-1, descending=True, stable=True)
        run_val = run_val.gather(1, order)
        run_idx = run_idx.gather(1, order)
        run_idx = torch.where(run_val == float("-inf"), -1, run_idx)
        # `cu_seqlen_ks` is the row's segment start in the gathered K buffer, and
        # the buffer is what `top_k_per_row_prefill` emits: indices relative to
        # it. `_localize_aiter_prefill_topk` subtracts the same thing from
        # AITER's absolute output, so this is the stored convention, not a
        # choice.
        out[m0:m1] = torch.where(run_idx >= 0, run_idx - ks[:, None], run_idx)

    return out
