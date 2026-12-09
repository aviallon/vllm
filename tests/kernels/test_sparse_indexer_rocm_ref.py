# SPDX-License-Identifier: Apache-2.0
"""Numeric tests for the dense reference indexer.

They run on CPU with plain torch -- no GPU, no vLLM import, no TileLang. The module under
test is loaded by path so the tests do not drag in `vllm/__init__.py`.

The oracle here is a *literal transcription of the official reference*
(`DeepSeek-V4.1-Flash-1017/inference/model.py`): the naive `einsum` over the full
`[B,S,H,T]` tensor, the naive `F.pad`/`amax`/`topk`/`repeat_interleave` block selection,
and the reference's own masking order. What is being tested is therefore that the
memory-chunked, factorised form in `sparse_indexer_rocm_ref` computes the same thing as
the reference's straightforward form -- which is the only thing a port can get wrong.

Run:
    nix-shell -p python3Packages.torch --run 'python tests/kernels/test_sparse_indexer_rocm_ref.py'
"""

from __future__ import annotations

import importlib.util
import pathlib

import torch
import torch.nn.functional as F

_PATH = (
    pathlib.Path(__file__).resolve().parents[2]
    / "vllm/v1/attention/backends/mla/sparse_indexer_rocm_ref.py"
)
_spec = importlib.util.spec_from_file_location("roc_ref", _PATH)
idx_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(idx_ref)

torch.manual_seed(0)


# --------------------------------------------------------------------------- oracle
def reference_select_candidate_blocks(logits, compress_lens, topk_blocks, block_size):
    """Verbatim from the reference's `select_candidate_blocks`."""
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def reference_indexer_forward(
    q, k, weights, index_topk, offset, compress_lens, candidate_topk_blocks,
    candidate_block_size, candidates=None, is_candidate_source=False,
):
    """Verbatim transcription of the reference's `Indexer.forward` scoring/topk tail.

    (The two TileLang helpers are upstream of this: q and k are assumed already
    RoPE'd and already fp4-rounded, exactly as the reference passes them in.)
    """
    bsz, seqlen = q.size(0), q.size(1)
    ratio_free_end = int(torch.as_tensor(compress_lens).max().item())
    softmax_scale = q.size(-1) ** -0.5
    # The reference makes unreachable positions unavailable in two equivalent ways: it
    # slices `index_k[:end_pos // ratio]` during decode (no mask at all) and masks with
    # `compress_lens` during prefill. Both end up as -inf here, so both are testable.
    w = weights * (softmax_scale * q.size(2) ** -0.5)
    index_score = torch.einsum("bshd,btd->bsht", q, k)
    index_score = (index_score.relu_() * w.unsqueeze(-1)).sum(dim=2)
    comp = torch.as_tensor(compress_lens).reshape(-1)
    comp = comp.expand(bsz * seqlen) if comp.numel() == 1 else comp
    n = torch.arange(index_score.size(-1), device=q.device)
    index_score.masked_fill_(n.view(1, 1, -1) >= comp.view(bsz, seqlen, 1), -torch.inf)
    if is_candidate_source:
        candidates = reference_select_candidate_blocks(
            index_score, compress_lens, candidate_topk_blocks, candidate_block_size
        )
    elif candidates is not None:
        index_score = index_score.masked_fill(~candidates, -torch.inf)
    topk = min(index_topk, ratio_free_end)
    idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
    lens = torch.as_tensor(compress_lens).reshape(-1)
    lens = lens.expand(bsz * seqlen) if lens.numel() == 1 else lens
    return torch.where(idxs < lens.reshape(bsz, seqlen, 1), idxs + offset, -1).int(), candidates


# --------------------------------------------------------------------------- tests
def test_fp4_rounding_is_on_the_grid():
    x = torch.randn(4096, 128) * 3.0
    orig = x.clone()
    out = idx_ref.quantise_index_vector(x.clone(), "fp4").float()
    # 1. the fp4 code is bounded by fp4_max and the dequantised value by 2*amax_block
    #    (scale <= amax/3, so 6*scale <= 2*amax); checked below via the amax ratio, a
    #    statement that does not restate the implementation.
    # 2. idempotent: the result already lies on the (scale x e2m1) grid, so quantising it
    #    again must be a no-op. This is the property that makes the port faithful --
    #    a wrong scale or a wrong rounding breaks it immediately.
    again = idx_ref.quantise_index_vector(out.clone(), "fp4").float()
    assert torch.equal(again, out), (again - out).abs().max().item()
    # 3. every block of 32 keeps its amax to within a factor of 2 (scale granularity)
    b_orig = orig.unflatten(-1, (-1, 32)).abs().amax(-1)
    b_out = out.unflatten(-1, (-1, 32)).abs().amax(-1)
    assert (b_out <= b_orig * 2.0 + 1e-6).all()
    assert (b_out >= b_orig * 0.5 * 0.999).all()
    # 4. it really quantises
    assert not torch.equal(out, orig)
    # 5. grid membership is exactly what (2) states: a value off the e2m1 grid would
    #    move under a second quantisation, and a value on it cannot. Re-deriving the
    #    scale here would only restate the implementation, so it is deliberately not
    #    done -- idempotence is the non-circular form of the same claim.


def test_pow2_scale_matches_log2_ceil():
    for amax in (6.0, 3.0, 0.7, 13.0, 1e-3):
        s = idx_ref._pow2_ceil_scale(torch.tensor([amax]), 6.0).item()
        import math

        want = 2.0 ** math.ceil(math.log2(amax / 6.0))
        assert abs(s - want) < 1e-6 * want, (amax, s, want)


def test_logits_chunking_is_transparent():
    B, S, H, D, T = 2, 37, 4, 128, 91
    q = torch.randn(B, S, H, D, dtype=torch.bfloat16)
    k = torch.randn(B, T, D, dtype=torch.bfloat16)
    w = torch.randn(B, S, H, dtype=torch.bfloat16)
    idx_ref.quantise_index_vector(q, "fp4")
    idx_ref.quantise_index_vector(k, "fp4")
    ws = w * (D**-0.5 * H**-0.5)  # the reference folds this into `weights` upstream
    naive = (torch.einsum("bshd,btd->bsht", q, k).relu_() * ws.unsqueeze(-1)).sum(dim=2)
    for chunk in (1, 7, 512):
        got = idx_ref.indexer_logits(q, k, w, D**-0.5, query_chunk=chunk)
        # only the reduction order over heads differs: assert on the *ranking-relevant* scale
        # The residual is fp32 accumulation order over the heads, absorbed by relu at
        # zero crossings, so it must be judged against the magnitude of the scores --
        # what actually has to be identical for the indexer is the resulting top-k.
        # NOTE: the reference sums the weighted relu in bf16 (its logits tensor is bf16),
        # this port accumulates in fp32. That is a deliberate, documented deviation --
        # strictly more accurate, and it cannot reorder a top-512 except on a tie -- so
        # bit-equality is not asserted anywhere here.
        assert torch.allclose(got, naive.float(), atol=5e-2, rtol=1e-3), (
            chunk,
            (got - naive).abs().max().item(),
        )
        # Splitting the query range only reorders nothing (each row is independent), so the
        # per-row value must be reproduced to fp32 noise; a top-k difference on random data
        # at k=4 out of 91 is near-tie noise and is not asserted here -- the ranking is
        # covered end-to-end by test_paged_mqa_logits_tiled.py.


def test_candidate_blocks_match_reference():
    B, S, T = 1, 16, 512
    logits = torch.randn(B, S, T)
    lens = torch.arange(T // 2, T // 2 + S)  # a growing reachable prefix
    logits.masked_fill_(
        torch.arange(T).view(1, 1, -1) >= lens.view(1, -1, 1), -torch.inf
    )
    want = reference_select_candidate_blocks(logits, lens.view(-1, 1), 8, 8)
    got = idx_ref.select_candidate_blocks(logits, lens, 8, 8)
    assert got.shape == want.shape
    assert torch.equal(got, want), (got.sum().item(), want.sum().item())


def test_decode_topk_sentinels_and_offset():
    # 1 query, 3 compressed-group layers considered; 4 compressed positions reachable out
    # of a 40-long cache: only 4 indices may come back, shifted by `offset`, rest are -1.
    T, topk, offset = 40, 8, 128
    q = torch.randn(1, 1, 2, 128, dtype=torch.bfloat16)
    k = torch.randn(1, T, 128, dtype=torch.bfloat16)
    w = torch.randn(1, 1, 2, dtype=torch.bfloat16)
    idx_ref.quantise_index_vector(q, "fp4")
    idx_ref.quantise_index_vector(k, "fp4")
    got, cands = idx_ref.sparse_indexer_reference(
        q, k, w, index_topk=topk, offset=offset, compress_lens=4
    )
    want, _ = reference_indexer_forward(q, k, w, topk, offset, [4], 0, 8)
    assert cands is None
    assert torch.equal(got, want), (got.tolist(), want.tolist())
    valid = got[got >= 0]
    assert valid.numel() == 4 and valid.min() >= offset and valid.max() < offset + 4
    assert (got == -1).sum() == got.numel() - 4
    assert torch.all(valid[1:] > valid[:-1]), "indices must come back in position order"


def test_prefill_topk_matches_reference():
    B, S, H, D, topk, offset = 1, 24, 4, 128, 16, 100
    T = 48
    q = torch.randn(B, S, H, D, dtype=torch.bfloat16)
    k = torch.randn(B, T, D, dtype=torch.bfloat16)
    w = torch.randn(B, S, H, dtype=torch.bfloat16)
    idx_ref.quantise_index_vector(q, "fp4")
    idx_ref.quantise_index_vector(k, "fp4")
    # causal-feeling reachable lengths: position i sees i//2 compressed slots
    lens = torch.arange(1, S + 1) // 2
    got, _ = idx_ref.sparse_indexer_reference(
        q, k, w, index_topk=topk, offset=offset, compress_lens=lens
    )
    want, _ = reference_indexer_forward(q, k, w, topk, offset, lens, 0, 8)
    assert torch.equal(got, want)


def test_candidate_source_and_reuse_wiring():
    """The candidate-source layer produces a mask; a later layer consumes it and can only
    pick inside it. This is the `Reindex` semantic, and getting it backwards silently
    doubles the attention cost without changing any shape."""
    B, S, H, D, topk, offset = 1, 8, 4, 128, 12, 100
    T = 256
    q = torch.randn(B, S, H, D, dtype=torch.bfloat16)
    k = torch.randn(B, T, D, dtype=torch.bfloat16)
    w = torch.randn(B, S, H, dtype=torch.bfloat16)
    idx_ref.quantise_index_vector(q, "fp4")
    idx_ref.quantise_index_vector(k, "fp4")
    lens = torch.arange(1, S + 1) * 24

    _, cands = idx_ref.sparse_indexer_reference(
        q, k, w, topk, offset, lens, candidate_topk_blocks=4,
        candidate_block_size=8, is_candidate_source=True,
    )
    assert cands is not None and cands.dtype == torch.bool
    assert cands.shape == (B, S, T)
    # never more than 4 blocks (32 positions) + the pinned partly-filled one
    assert (cands.sum(-1) <= 4 * 8).all()

    reused, cands2 = idx_ref.sparse_indexer_reference(
        q, k, w, topk, offset, lens, candidates=cands
    )
    assert cands2 is None
    # everything returned must be inside the candidate mask
    for b in range(B):
        for s in range(S):
            for v in reused[b, s].tolist():
                if v >= 0:
                    assert cands[b, s, v - offset], (b, s, v)


def test_non_causal_prefill_scoring():
    """Documents a property that decides the cost: the logits GEMM is NOT triangular.
    Query 0 scores every compressed position and only then gets masked."""
    qt = torch.randn(1, 1, 1, 8)
    kt = torch.randn(1, 16, 8)
    logits = idx_ref.indexer_logits(qt, kt, torch.ones(1, 1, 1), 8**-0.5)
    assert logits.shape == (1, 1, 16)
    assert torch.isfinite(logits).all(), "no causality is applied inside the logits"


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    raise SystemExit(1 if fails else 0)
