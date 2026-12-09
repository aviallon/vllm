# SPDX-License-Identifier: Apache-2.0
"""Dense-tensor reference implementation of the DeepSeek-V4.1 sparse-attention indexer.

This is the *semantic* oracle: a line-by-line port of the official reference
(`deepseek-ai/DeepSeek-V4.1-Flash-1017`, `inference/model.py::Indexer.forward` and
`select_candidate_blocks`) to plain PyTorch, with the two TileLang helpers
(`apply_rotary_emb`, `fp4_act_quant`) reimplemented in torch.

It exists for three reasons:

* it runs on any device torch runs on, so a gfx90a pod (and a CPU CI job) can produce
  top-k indices without the AITER op;
* it is the oracle the fast Triton kernel (deliverable 2) is validated against;
* it documents exactly which quantisation the reference applies, which the vLLM fork
  currently does not reproduce (it uses an fp8 index cache; the reference uses fp4
  with power-of-two E8M0 scales -- see `quantise_index_vector`).

Everything here takes DENSE tensors, in the reference's own layout
(`q: [B, S, H, D]`, `k: [B, T, D]`). Bridging the fork's paged KV cache to this layout
is the adapter's job, not this module's.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# quantisation
# ---------------------------------------------------------------------------

# The e2m1 (FP4) representable magnitudes, in increasing order.
_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FP4_MAX = 6.0


def _round_to_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round |x| to the nearest e2m1 magnitude, keeping the sign.

    Ties are broken away from zero. The reference does this with a hardware cast
    (`T.Cast(FP4, ...)`), whose tie rule is round-half-to-even; the two differ only on
    inputs landing exactly on 0.25/0.75/1.25/1.75/2.5/3.5/5.0, by one FP4 ulp. That is
    a ~0.1% perturbation of one element of a 128-long dot product, and it cannot
    reorder a top-512 out of 131072 except in a tie, so it is not worth chasing here --
    but it is why this port is "numerically equal", not "bit-identical".
    """
    mags = x.new_tensor(_E2M1_MAGNITUDES)
    a = x.abs().clamp(max=FP4_MAX)
    # index of the first magnitude >= a, then compare against the midpoint below it
    idx = torch.searchsorted(mags, a, right=False).clamp(1, len(_E2M1_MAGNITUDES) - 1)
    lo = mags[idx - 1]
    hi = mags[idx]
    pick_hi = (a - lo) >= (hi - a)  # ties (>=) go away from zero
    out = torch.where(pick_hi, hi, lo)
    return out.copysign(x)


def _pow2_ceil_scale(amax: torch.Tensor, max_value: float) -> torch.Tensor:
    """`2**ceil(log2(amax / max_value))`, exactly as the reference's
    `fast_round_scale`/`fast_pow2` pair computes it (bit manipulation, not log()).

    A zero amax is floored the way the reference floors it (`6 * 2**-126`), which keeps
    the scale a finite positive power of two.
    """
    amax = amax.clamp(min=max_value * 2.0**-126)
    ratio = amax / max_value
    # ceil(log2(r)) for r > 0, via the IEEE-754 exponent: exp-127 + (mantissa != 0)
    bits = ratio.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    man_nonzero = (bits & ((1 << 23) - 1)) != 0
    e = (exp - 127 + man_nonzero.to(torch.int32)).to(torch.int32)
    return ((e + 127) << 23).view(torch.float32)


def quantise_index_vector(
    x: torch.Tensor, fmt: str = "fp4", block_size: int = 32
) -> torch.Tensor:
    """Block-quantise-dequantise the last dimension of `x`, in place, reference-style.

    The reference calls `fp4_act_quant(x, 32, inplace=True)`, which replaces `x` with
    the *fp4-rounded but dequantised* values, cast back to `x.dtype`. So the indexer K
    cache and the indexer q hold ordinary bf16/fp32 numbers whose values merely live on
    the fp4 grid: **no fp4 arithmetic is required to reproduce the reference**, only the
    rounding. That is what makes this runnable on gfx90a, which has neither fp4 nor fp8
    arithmetic units.

    fmt="fp8" mirrors what the vLLM fork does instead (e4m3 with the same
    power-of-two scales, `quant_block_size` from the model config).
    """
    n = x.size(-1)
    assert n % block_size == 0, (n, block_size)
    xf = x.float()
    blocks = xf.unflatten(-1, (-1, block_size))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    if fmt == "fp4":
        scale = _pow2_ceil_scale(amax, FP4_MAX)
        # the reference clamps before the cast; after dividing by a scale >= amax/6
        # that clamp is a no-op, and it is kept only to be faithful
        rounded = _round_to_e2m1((blocks / scale).clamp(-FP4_MAX, FP4_MAX))
    elif fmt == "fp8":
        scale = _pow2_ceil_scale(amax, 448.0)
        rounded = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    else:  # pragma: no cover
        raise ValueError(fmt)
    out = (rounded.float() * scale).view(x.shape)
    x.copy_(out.to(x.dtype))
    return x


# ---------------------------------------------------------------------------
# rope
# ---------------------------------------------------------------------------


def partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, n_rope: int
) -> torch.Tensor:
    """Rotate the LAST `n_rope` channels of `x` in place with adjacent-pair complex
    rotation -- exactly `apply_rotary_emb` restricted to the rope slice.

    `cos`/`sin` are `[S, n_rope//2]`. The reference builds them from a complex
    `freqs_cis`; passing cos/sin explicitly keeps the fork free of the reference's
    YaRN precompute (vLLM already has its own, and it must be the same one the main
    MLA attention uses or the indexer and the attention would disagree on position).
    """
    head = x[..., -n_rope:]
    reshaped = head.float().unflatten(-1, (-1, 2))
    c = cos.view(*([1] * (x.ndim - 2)), -1, 1)
    s = sin.view(*([1] * (x.ndim - 2)), -1, 1)
    re, im = reshaped[..., 0], reshaped[..., 1]
    out = torch.stack((re * c - im * s, re * s + im * c), dim=-1).flatten(-2)
    head.copy_(out.to(head.dtype))
    return x


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------


def indexer_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    softmax_scale: float,
    query_chunk: int = 512,
) -> torch.Tensor:
    """`q [B,S,H,D]`, `k [B,T,D]`, `weights [B,S,H]` -> `[B,S,T]` fp32.

    Reference: `einsum("bshd,btd->bsht", q, k)`, then `(logits.relu() * w).sum(dim=2)`.
    The einsum materialises `B*S*H*T` elements (4 GiB for an 8k prefill at 8192
    positions); this version chunks over queries so the intermediate stays bounded, and
    the reduction over heads is what makes the accumulator only `B*S*T`.
    """
    b, s, h, d = q.shape
    scale = weights.float() * (softmax_scale * h**-0.5)
    out = q.new_empty((b, s, k.size(1)), dtype=torch.float32)
    for i in range(0, s, query_chunk):
        qc = q[:, i : i + query_chunk]  # [b, rows, h, d]
        wc = scale[:, i : i + query_chunk]
        # [b, rows*h, d] @ [b, d, t] -> [b, rows*h, t], one GEMM for all heads
        lg = torch.matmul(qc.flatten(1, 2).float(), k.transpose(1, 2).float())
        lg = lg.unflatten(1, (-1, h))  # [b, rows, h, t]
        acc = torch.einsum("brht,brh->brt", lg.relu_(), wc)
        out[:, i : i + query_chunk] = acc
    return out


def select_candidate_blocks(
    logits: torch.Tensor,
    compress_lens,  # int, or [S] tensor
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    """Level one of the two-level top-k, ported verbatim from the reference.

    Returns a bool mask shaped like `logits`; a block's score is its best position, the
    block holding the newest reachable position is pinned in (it may be partly filled),
    and `-inf` means "not reachable yet", which is what makes the `> -inf` test drop the
    padding picks.
    """
    width = logits.size(-1)
    pad = -width % block_size
    if pad:
        logits = torch.nn.functional.pad(logits, (0, pad), value=-torch.inf)
    scores = logits.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (torch.as_tensor(compress_lens, device=logits.device) - 1) // block_size
    scores = scores.masked_fill(
        torch.arange(num_blocks, device=logits.device) == last.unsqueeze(-1), torch.inf
    )
    top = torch.topk(scores, min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def topk_position_indices(
    logits: torch.Tensor,
    compress_lens,
    topk: int,
    offset: int,
    candidates: torch.Tensor | None = None,
) -> torch.Tensor:
    """Level two: the `index_topk` best compressed positions per query, in position
    order, `-1` where nothing is reachable, otherwise shifted by `offset` so the caller
    can concatenate the compressed indices after the sliding-window ones.
    """
    if candidates is not None:
        logits = logits.masked_fill(~candidates, -torch.inf)
    b, s, _ = logits.shape
    # `compress_lens` is one int per query during prefill, one int for the whole batch
    # during decode (a single token). Normalise to [b, s].
    lens = torch.as_tensor(compress_lens, device=logits.device).reshape(-1)
    lens = lens.expand(b * s) if lens.numel() == 1 else lens
    lens = lens.reshape(b, s)
    n = torch.arange(logits.size(-1), device=logits.device)
    logits = logits.masked_fill(n.view(1, 1, -1) >= lens.unsqueeze(-1), -torch.inf)
    k = min(topk, int(lens.max().item()))
    idxs = logits.topk(k, dim=-1, sorted=False).indices.sort(dim=-1).values
    return torch.where(idxs < lens.unsqueeze(-1), idxs + offset, -1).int()


def sparse_indexer_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    index_topk: int,
    offset: int,
    compress_lens,
    candidate_topk_blocks: int | None = None,
    candidate_block_size: int = 8,
    candidates: torch.Tensor | None = None,
    is_candidate_source: bool = False,
    quant_fmt: str = "fp4",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The whole indexer, in the reference's order of operations.

    `q` and `k` must already carry RoPE (see `partial_rope`); this function owns the
    quantisation, the scoring, the two-level top-k and the `offset`/`-1` encoding.

    Returns `(topk_indices, candidates_or_None)` -- `candidates` is non-None only for the
    candidate-source layer, and is what the later `Reindex` layers consume.
    """
    softmax_scale = q.size(-1) ** -0.5
    quantise_index_vector(q, quant_fmt)
    quantise_index_vector(k, quant_fmt)
    logits = indexer_logits(q, k, weights, softmax_scale)
    new_candidates = None
    if is_candidate_source:
        new_candidates = select_candidate_blocks(
            logits, compress_lens, candidate_topk_blocks, candidate_block_size
        )
    idxs = topk_position_indices(logits, compress_lens, index_topk, offset, candidates)
    return idxs, new_candidates
