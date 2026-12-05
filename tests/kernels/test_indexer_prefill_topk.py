# SPDX-License-Identifier: Apache-2.0
"""Equivalence and memory tests for the streaming prefill indexer top-k.

The point of `streaming_logits_topk` is *memory*, so two different things are
proven here:

* it selects the same top-k as the dense path it replaces, at every shape the
  service uses (`m` 16..2048, `n` 512..32768, `head_dim` 128, `H` 32);
* its peak does not grow with `n`, and the dense path really does die at
  `m=2048, n=32768` -- measured, under an enforced address-space limit, not
  predicted. Without that control the suite would pass on a function that fixed
  nothing.

The oracle is the fork's own `fp8_mqa_logits_torch`, extracted from source by
`ast` so this runs on CPU without importing vLLM. On CPU the streaming score
tile reproduces it bit-for-bit (measured: `maxabs = 0` at three shapes), so the
only freedom left is *which* of two exactly-equal scores the cut keeps -- the
same freedom the CUDA `top_k_per_row_prefill` has, since its tie-break is its
own scan order.

Run (no GPU needed):
    nix-shell -p python3Packages.torch --run \
        'python tests/kernels/test_indexer_prefill_topk.py'
"""

from __future__ import annotations

import ast
import importlib.util
import os
import pathlib
import resource
import subprocess
import sys
import tempfile
import types

import torch

_REPO = pathlib.Path(__file__).resolve().parents[2]
_OPS = _REPO / "vllm/v1/attention/ops"
_MODULE = _OPS / "indexer_prefill_topk.py"

HEAD_DIM = 128
NUM_HEADS = 32
TOPK = 512

# The dense reference and the module globals it reads: it scores in column
# blocks now, so extracting only the function would leave those names undefined.
_DENSE_DEP = "fp8_mqa_logits_torch"
_DENSE_HELPERS = (
    "_LOGITS_BLOCK_BYTES_PER_ELEM",
    "_LOGITS_BLOCK_COL_ALIGN",
    "prefill_logits_block_budget_bytes",
    "prefill_logits_block_cols",
    "prefill_logits_block_peak_bytes",
)


def load_module(path: pathlib.Path, name: str = "indexer_prefill_topk"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


topk_mod = load_module(_MODULE)


def load_dense_logits():
    """`fp8_mqa_logits_torch` from the fork, by source -- the oracle.

    Copying it into the test would test a copy. Extracting it means the thing
    being compared against is the code that OOMs in production, and that a fix
    to it cannot silently diverge from what the test believes. Its column-
    blocking helpers and the `envs`/`logger` handles they read come along, since
    the function resolves them as module globals.

    The budget is stubbed absurdly high on purpose: the competitor this suite
    measures against must be the *monolithic* scorer, since that is the tensor
    its memory control (`test_negative_control_dense_dies_streaming_survives`)
    proves dies under a cap. The blocked scorer has its own suite in
    `test_indexer_prefill_logits_blocks.py`.
    """
    wanted = {_DENSE_DEP, *_DENSE_HELPERS}

    def defname(node: ast.stmt) -> str | None:
        if isinstance(node, ast.FunctionDef):
            return node.name
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            return node.targets[0].id
        return None

    nodes = [
        n
        for n in ast.parse((_OPS / "rocm_aiter_mla_sparse.py").read_text()).body
        if defname(n) in wanted
    ]
    assert {defname(n) for n in nodes} == wanted
    ns: dict = {
        "torch": torch,
        # A budget no shape can fit in: `prefill_logits_block_cols` then returns
        # the whole context and the scorer is the monolithic one this suite
        # measures against.
        "envs": types.SimpleNamespace(VLLM_ROCM_INDEXER_PREFILL_LOGITS_MB=10**9),
        "logger": types.SimpleNamespace(info_once=lambda *a, **k: None),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<oracle>", "exec"), ns)
    return ns[_DENSE_DEP]


dense_logits = load_dense_logits()


def make_inputs(m: int, n: int, *, seed: int = 0, causal: bool = True):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(m, NUM_HEADS, HEAD_DIM, generator=g).to(torch.float8_e4m3fn)
    k = torch.randn(n, HEAD_DIM, generator=g).to(torch.float8_e4m3fn)
    scale = torch.rand(n, generator=g, dtype=torch.float32) + 0.5
    w = torch.rand(m, NUM_HEADS, generator=g, dtype=torch.float32)
    if causal:
        # Every row sees [0, pos), pos spread over the context, the way a
        # prefill chunk looks: the first rows see almost nothing, the last
        # rows see everything.
        ke = torch.linspace(1, n, m).round().to(torch.int32)
        ks = torch.zeros(m, dtype=torch.int32)
    else:
        ks = torch.randint(0, n // 2, (m,), generator=g).to(torch.int32)
        ke = (ks + torch.randint(1, n, (m,), generator=g)).clamp(max=n).to(torch.int32)
    return q, k, scale, w, ks, ke


def oracle_topk(q, k, scale, w, ks, ke, topk):
    logits = dense_logits(q, (k, scale), w, ks, ke)
    return logits, topk_mod.topk_from_dense_logits(logits, ks, ke, topk)


def assert_valid_topk(got, logits, ks, ke, topk, label):
    """The contract that matters: the selection *is* a top-k of the row.

    Every returned index is inside the row's valid window, exactly
    `min(topk, window)` slots are filled, and no position left out scores above
    the worst one kept. This is what downstream needs; it does not depend on
    reproducing another implementation's tie-break.
    """
    num_rows, num_kv = logits.shape
    for r in range(num_rows):
        lo, hi = int(ks[r]), int(ke[r])
        row = logits[r, lo:hi]
        filled = got[r][got[r] >= 0]
        n_expect = min(topk, max(0, hi - lo))
        assert filled.numel() == n_expect, (
            f"{label}: row {r} filled {filled.numel()} slots, expected {n_expect}"
        )
        assert (got[r][n_expect:] == -1).all(), (
            f"{label}: row {r} has holes before the tail"
        )
        if n_expect == 0:
            continue
        # The returned index is relative to the row's `ks`, so the absolute
        # column it names is `ks + idx`. Reading it as absolute (which is what
        # this does if the selector forgot the subtraction) points at the wrong
        # scores and the comparisons below fail -- which is how the convention
        # gets tested rather than assumed.
        assert int(filled.max()) < hi - lo, (
            f"{label}: row {r} returned index {int(filled.max())} for a window of "
            f"{hi - lo} positions: the indices are not relative to ks={lo}"
        )
        idx = filled.to(torch.int64) + lo
        picked = logits[r].gather(0, idx)
        kth = row.topk(n_expect).values[-1]
        assert picked.min() >= kth, (
            f"{label}: row {r} kept a score {picked.min():.6f} below the cut {kth:.6f}"
        )
        # Nothing above the cut may have been dropped.
        outside = torch.ones(num_kv, dtype=torch.bool)
        outside[idx] = False
        dropped = logits[r].masked_fill(~outside, float("-inf")).max()
        assert dropped <= kth, (
            f"{label}: row {r} dropped a score {dropped:.6f} above the cut {kth:.6f}"
        )


def assert_same_selection(got, want, logits, topk, label, ks):
    """Same selection as the oracle, allowing only an exactly-tied swap.

    Both sides are row-relative, so scores are read at `ks + idx`; passing `ks`
    keeps this honest even though `got` and `want` implement the same convention.
    """
    num_rows = got.shape[0]
    for r in range(num_rows):
        lo = int(ks[r])
        a = set(int(x) + lo for x in got[r].tolist() if x >= 0)
        b = set(int(x) + lo for x in want[r].tolist() if x >= 0)
        if a == b:
            continue
        only_a, only_b = a - b, b - a
        assert len(only_a) == len(only_b), (
            f"{label}: row {r} kept {len(a)} vs {len(b)}; "
            f"only_new={sorted(only_a)[:5]} only_dense={sorted(only_b)[:5]}"
        )
        # A swap is only legitimate between two exactly equal scores.
        va = logits[r].gather(0, torch.tensor(sorted(only_a), dtype=torch.long))
        vb = logits[r].gather(0, torch.tensor(sorted(only_b), dtype=torch.long))
        assert torch.equal(va.sort().values, vb.sort().values), (
            f"{label}: row {r} swapped indices with different scores: "
            f"{va.tolist()[:4]} vs {vb.tolist()[:4]}"
        )


def test_logits_match_the_dense_path_bit_for_bit():
    """The streaming score tile must reproduce the dense logits exactly."""
    for m, n in ((16, 512), (37, 1000), (128, 4096)):
        q, k, scale, w, ks, ke = make_inputs(m, n)
        dense = dense_logits(q, (k, scale), w, ks, ke)
        qb = q.reshape(m * NUM_HEADS, HEAD_DIM).to(torch.bfloat16)
        part = (qb @ k.to(torch.bfloat16).T).view(m, NUM_HEADS, n).to(torch.float32)
        part *= scale
        part.relu_()
        part *= w[:, :, None]
        tile = part.sum(dim=1)
        fin = torch.isfinite(dense)
        assert torch.equal(tile[fin], dense[fin]), (
            f"m={m} n={n}: max |diff| {(tile[fin] - dense[fin]).abs().max():.3e}"
        )


def test_equivalence_across_shapes():
    """Same top-k as the dense path + `top_k_per_row_prefill`, at every shape."""
    shapes = [
        (16, 512),
        (16, 4096),
        (64, 512),
        (64, 8192),
        (127, 2048),
        (256, 4096),
        (256, 16384),
        (512, 8192),
        (2048, 1024),
        (512, 32768),
    ]
    for m, n in shapes:
        q, k, scale, w, ks, ke = make_inputs(m, n)
        logits, want = oracle_topk(q, k, scale, w, ks, ke, TOPK)
        got = topk_mod.streaming_logits_topk(
            q, k, scale, w, ks, ke, TOPK, row_block=128, n_block=2048
        )
        assert got.shape == (m, TOPK), (got.shape, m, TOPK)
        assert_valid_topk(got, logits, ks, ke, TOPK, f"m={m} n={n}")
        assert_same_selection(got, want, logits, TOPK, f"m={m} n={n}", ks)


def test_equivalence_with_nonzero_row_starts():
    """Packed multi-sequence prefill: `cu_seqlen_ks` is each request's segment
    start in the gathered K buffer, and the emitted indices must be relative to
    it. This is the case a single-sequence prefill (ks=0) cannot see."""
    for m, n in ((32, 4096), (128, 8192), (256, 16384)):
        q, k, scale, w, ks, ke = make_inputs(m, n, seed=n, causal=False)
        assert int(ks.max()) > 0, "this test is vacuous without a nonzero ks"
        logits, want = oracle_topk(q, k, scale, w, ks, ke, TOPK)
        got = topk_mod.streaming_logits_topk(
            q, k, scale, w, ks, ke, TOPK, row_block=32, n_block=1024
        )
        assert_valid_topk(got, logits, ks, ke, TOPK, f"ks>0 m={m} n={n}")
        assert_same_selection(got, want, logits, TOPK, f"ks>0 m={m} n={n}", ks)


def test_blocking_is_transparent():
    """Result must not depend on the memory knob, including n_block > n."""
    q, k, scale, w, ks, ke = make_inputs(96, 5000, seed=7)
    logits = dense_logits(q, (k, scale), w, ks, ke)
    base = topk_mod.streaming_logits_topk(
        q, k, scale, w, ks, ke, TOPK, row_block=96, n_block=8192
    )
    base_scores = (
        logits.gather(1, (base.clamp(min=0) + ks[:, None]).to(torch.int64))
        .sort(dim=-1)
        .values
    )
    for rb, nb in ((1, 1), (3, 7), (32, 333), (96, 4096), (200, 128)):
        other = topk_mod.streaming_logits_topk(
            q, k, scale, w, ks, ke, TOPK, row_block=rb, n_block=nb
        )
        assert_valid_topk(other, logits, ks, ke, TOPK, f"rb={rb} nb={nb}")
        scores = (
            logits.gather(1, (other.clamp(min=0) + ks[:, None]).to(torch.int64))
            .sort(dim=-1)
            .values
        )
        assert torch.equal(scores, base_scores), (
            f"rb={rb} nb={nb}: the selected score multiset moved"
        )


def test_empty_and_short_rows():
    """Degenerate rows: nothing reachable, and a window shorter than topk."""
    m, n = 8, 4096
    q, k, scale, w, ks, ke = make_inputs(m, n, causal=False)
    ks[0] = 0
    ke[0] = 0  # nothing reachable
    ks[1] = 100
    ke[1] = 105  # 5 reachable, fewer than topk
    logits, want = oracle_topk(q, k, scale, w, ks, ke, TOPK)
    got = topk_mod.streaming_logits_topk(
        q, k, scale, w, ks, ke, TOPK, row_block=4, n_block=1024
    )
    assert (got[0] == -1).all(), "an empty window must yield no index"
    assert (got[1, :5] >= 0).all() and (got[1, 5:] == -1).all()
    assert_valid_topk(got, logits, ks, ke, TOPK, "degenerate")
    assert_same_selection(got, want, logits, TOPK, "degenerate", ks)


def test_n_range_narrowing_matches_the_default():
    """The optional sync-free `n_range` must not change the answer."""
    q, k, scale, w, ks, ke = make_inputs(64, 6000, seed=3)
    a = topk_mod.streaming_logits_topk(
        q, k, scale, w, ks, ke, TOPK, row_block=32, n_block=512
    )
    b = topk_mod.streaming_logits_topk(
        q,
        k,
        scale,
        w,
        ks,
        ke,
        TOPK,
        row_block=32,
        n_block=512,
        n_range=(0, int(ke.max())),
    )
    assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# mutation: prove the tests can fail
# ---------------------------------------------------------------------------

_MUTANTS = {
    # Drop the causal/valid mask: rows then select positions outside their
    # window, which `assert_valid_topk` must catch.
    "no_mask": (
        'tile = tile.masked_fill(~_row_valid(cols, ks, ke), float("-inf"))',
        "pass",
    ),
    # Drop the running top-k: only the last N tile survives, so a row whose
    # best positions are earlier must lose them.
    "no_merge": ("vbuf[:, :topk] = run_val", "pass"),
    # Drop the per-token scale: the scores are no longer the oracle's.
    "no_scale": ("part *= scale_flat[c0 - n_lo : c1 - n_lo]", "pass"),
    # Emit absolute columns instead of the row-relative ones the stored
    # convention uses. Only visible when some row starts past 0, which is why
    # `test_equivalence_with_nonzero_row_starts` exists.
    "absolute_indices": (
        "out[m0:m1] = torch.where(run_idx >= 0, run_idx - ks[:, None], run_idx)",
        "out[m0:m1] = run_idx",
    ),
}


def load_mutant(name: str):
    """Apply one mutation to a *real file* and load it.

    Triton-free, but the same trap applies as in
    `test_paged_mqa_logits_compiles.py`: a mutant exec'd from memory keeps the
    original `__file__` and can be silently ignored. Writing it out and
    asserting the anchor is gone is what makes the mutation real.
    """
    old, new = _MUTANTS[name]
    src = _MODULE.read_text()
    assert src.count(old) == 1, (
        f"mutation anchor for {name!r} matched {src.count(old)} times"
    )
    mutated = src.replace(old, new)
    assert old not in mutated
    d = tempfile.mkdtemp(prefix="indexer-mutant-")
    path = pathlib.Path(d) / f"mutant_{name}.py"
    path.write_text(mutated)
    return load_module(path, f"mutant_{name}")


def test_mutations_are_caught():
    """Each mutation must break the equivalence test, or the test is decoration.

    `causal=False` so some rows start past 0: the `absolute_indices` mutant is
    invisible at ks=0, and a mutation suite that cannot see it would bless the
    exact bug it was written for.
    """
    m, n = 64, 4096
    q, k, scale, w, ks, ke = make_inputs(m, n, seed=5, causal=False)
    logits, want = oracle_topk(q, k, scale, w, ks, ke, TOPK)
    for name in _MUTANTS:
        mod = load_mutant(name)
        got = mod.streaming_logits_topk(
            q, k, scale, w, ks, ke, TOPK, row_block=16, n_block=512
        )
        try:
            assert_valid_topk(got, logits, ks, ke, TOPK, name)
            assert_same_selection(got, want, logits, TOPK, name, ks)
        except AssertionError:
            continue
        raise AssertionError(f"mutation {name!r} survived the equivalence test")


# ---------------------------------------------------------------------------
# memory: the whole reason this exists
# ---------------------------------------------------------------------------


def test_peak_does_not_grow_with_context():
    """Analytical peak: flat in n, and a large factor below the dense path."""
    s = topk_mod.streaming_peak_bytes(NUM_HEADS, HEAD_DIM, TOPK)
    assert s == topk_mod.streaming_peak_bytes(NUM_HEADS, HEAD_DIM, TOPK, 128, 4096)
    assert topk_mod.streaming_peak_bytes(NUM_HEADS, HEAD_DIM, TOPK, 256, 8192) > s, (
        "the peak must be monotone in the block sizes, or the knob is inert"
    )
    m, n = 2048, 32768
    d = topk_mod.dense_peak_bytes(NUM_HEADS, m, n)
    assert d == 2 * NUM_HEADS * m * n * 4
    assert d > 8 * 1024**3, f"dense peak should be >8 GiB, got {d / 1024**3:.2f}"
    assert s < 256 * 1024**2, f"streaming peak {s / 1024**2:.0f} MiB too large"
    assert d / s > 30, f"only {d / s:.1f}x better"


# The address-space cap for the negative control. Torch itself needs a few GiB
# of virtual address space to import; the dense tensor at m=2048, n=32768 needs
# 8 GiB on its own plus its bf16 precursor.
_AS_LIMIT = 10 * 1024**3
_BIG_M, _BIG_N = 2048, 32768


def _run_capped(mode: str, limit: int = _AS_LIMIT) -> subprocess.CompletedProcess:
    def cap() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    return subprocess.run(
        [sys.executable, __file__, mode],
        capture_output=True,
        text=True,
        preexec_fn=cap,
        env={**os.environ, "OMP_NUM_THREADS": "8"},
    )


def _vm_hwm() -> int:
    for line in pathlib.Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    return 0


def _child_dense() -> int:
    q, k, scale, w, ks, ke = make_inputs(_BIG_M, _BIG_N, seed=11)
    logits, _ = oracle_topk(q, k, scale, w, ks, ke, TOPK)
    print(f"dense survived: logits {tuple(logits.shape)}")
    return 0


def _child_streaming() -> int:
    q, k, scale, w, ks, ke = make_inputs(_BIG_M, _BIG_N, seed=11)
    base = _vm_hwm()
    got = topk_mod.streaming_logits_topk(
        q, k, scale, w, ks, ke, TOPK, row_block=64, n_block=4096
    )
    peak = _vm_hwm()
    # Full-context correctness at the production shape, checked against the
    # dense oracle on a slice of rows (8 rows x 32768 = 32 MB, which fits).
    head = 8
    logits = dense_logits(q[:head], (k, scale), w[:head], ks[:head], ke[:head])
    assert_valid_topk(got[:head], logits, ks[:head], ke[:head], TOPK, "big-slice")
    print(
        f"streaming survived: out {tuple(got.shape)} "
        f"maxrss_before={base / 1024**2:.0f}MiB after={peak / 1024**2:.0f}MiB "
        f"delta={(peak - base) / 1024**2:.0f}MiB"
    )
    return 0


def test_negative_control_dense_dies_streaming_survives():
    """The control: at the shape that OOMs in production, the dense path must
    FAIL under the same cap the streaming path passes.

    A passing streaming test alone proves nothing -- it would also pass if the
    dense tensor had never been the problem. This runs both in a subprocess
    with RLIMIT_AS, so the failure is a real allocation failure.
    """
    dense = _run_capped("--child-dense")
    assert dense.returncode != 0, (
        "the dense variant survived a 10 GiB address-space cap at "
        f"m={_BIG_M} n={_BIG_N}: the control cannot discriminate. stdout="
        f"{dense.stdout[-400:]}"
    )
    assert "MemoryError" in dense.stderr or "alloc" in dense.stderr.lower(), (
        "dense failed, but not on memory -- the control is not measuring what "
        f"it claims: {dense.stderr[-600:]}"
    )
    streaming = _run_capped("--child-streaming")
    assert streaming.returncode == 0, (
        "the streaming variant failed too, so nothing was fixed: "
        f"{streaming.stderr[-1200:]}"
    )
    assert "streaming survived" in streaming.stdout
    delta = int(streaming.stdout.split("delta=")[1].split("MiB")[0])
    assert delta < 512, f"streaming transient grew to {delta} MiB"


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit(
            {"--child-dense": _child_dense, "--child-streaming": _child_streaming}[
                sys.argv[1]
            ]()
        )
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
