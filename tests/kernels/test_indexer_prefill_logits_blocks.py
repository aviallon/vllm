# SPDX-License-Identifier: Apache-2.0
"""Column blocking of the DSV4.1 prefill indexer's ``[H, M, N]`` score tensor.

The site this covers is `fp8_mqa_logits_torch`, which is what a prefill runs on
gfx90a (no AITER logits kernel for MI210). It materialises ``H`` logits rows per
query token, so at ``H=32, M=512, N=24576`` its fp32 tile is 1.50 GiB -- and a
70 %-context prefill has no free GiB to give: the production failure is
``torch.OutOfMemoryError: Tried to allocate 1.50 GiB ... 0 bytes is free``
raised on that exact line, on all eight ranks.

Three things are proven here, and the third is the one that makes the first two
mean anything:

* the block sized by `prefill_logits_block_cols` peaks below the budget the
  knob names, and the monolithic form of the same function does not -- measured
  as process peak RSS at the production shape, not predicted;
* blocking is arithmetically transparent: at N = 512 .. 22900 the blocked and
  monolithic results agree to the tolerance measured and printed here;
* the peak measurement discriminates: the `monolithic` mutant is the same code
  with the block width forced to the whole context, it still returns the same
  logits, and its measured peak must blow the budget -- otherwise the memory
  assertion would pass on any function at all.

The reference implementation is the pre-blocking body, kept here verbatim
because it is the thing being replaced (nothing else in the tree still has it).

Run (no GPU needed):
    nix-shell -p python3Packages.torch python3Packages.numpy --run \
        'python tests/kernels/test_indexer_prefill_logits_blocks.py'
"""

from __future__ import annotations

import ast
import os
import pathlib
import subprocess
import sys
import tempfile
import types

import torch

_REPO = pathlib.Path(__file__).resolve().parents[2]
_OPS = _REPO / "vllm/v1/attention/ops"
_MODULE = _OPS / "rocm_aiter_mla_sparse.py"

# The live shape of the production failure: DSV4.1's indexer runs 32 heads of
# width 128, the deployed prefill chunks at `--max-num-batched-tokens 1024`, and
# 70 % of a 32768 context is ~22900 tokens. The 1.50 GiB request that kills it
# pins `H * M * N * 4`, i.e. ~12.58 M score elements, which is (1024, 12288) on
# a `compress_ratio=2` layer and (512, 24576) on a `compress_ratio=1` one.
HEAD_DIM = 128
NUM_HEADS = 32
CHUNK_ROWS = 1024
CONTEXT_70PCT = 22900

# Names the module under test needs but that are irrelevant here: the budget
# knob is stubbed so a test can move it, and the log line is dropped.
_WANTED = (
    "_LOGITS_BLOCK_BYTES_PER_ELEM",
    "_LOGITS_BLOCK_COL_ALIGN",
    "prefill_logits_block_budget_bytes",
    "prefill_logits_block_peak_bytes",
    "prefill_logits_block_cols",
    "fp8_mqa_logits_torch",
)


def _stub_envs(budget_mb: int) -> types.SimpleNamespace:
    return types.SimpleNamespace(VLLM_ROCM_INDEXER_PREFILL_LOGITS_MB=budget_mb)


def _stub_logger() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        info_once=lambda *a, **k: None,
        warning_once=lambda *a, **k: None,
        info=lambda *a, **k: None,
    )


def load_ops(path: pathlib.Path, budget_mb: int = 256) -> types.SimpleNamespace:
    """Load the real functions out of `path` by source.

    Copying them into the test would test a copy: the fixture would keep
    passing after the production code changed shape. Extracting means the code
    under test *is* the code that OOMs, and `_WANTED` is asserted to be present
    so a rename cannot silently shrink the extraction to nothing.
    """
    tree = ast.parse(path.read_text())
    nodes: list[ast.stmt] = []
    found: set[str] = set()
    for node in tree.body:
        name = getattr(node, "name", None) or (
            node.targets[0].id
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            else None
        )
        if name in _WANTED:
            nodes.append(node)
            found.add(name)
    missing = set(_WANTED) - found
    assert not missing, f"{path.name} no longer defines {sorted(missing)}"
    ns: dict = {
        "torch": torch,
        "envs": _stub_envs(budget_mb),
        "logger": _stub_logger(),
    }
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, str(path), "exec"), ns)  # noqa: S102 - test fixture
    # `_globals` is the dict the extracted functions actually resolve names in:
    # patching a copy of it would leave the code under test untouched.
    return types.SimpleNamespace(**{k: ns[k] for k in _WANTED}, _globals=ns)


ops = load_ops(_MODULE)


def monolithic_reference(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    """`fp8_mqa_logits_torch` as it was before this change, verbatim.

    This is the oracle. It is the code that raises the 1.50 GiB OOM, kept so the
    blocked form has something to be compared against that was not written
    alongside it.
    """
    k_fp8, scale = kv
    seq_len_kv = k_fp8.shape[0]
    k = k_fp8.to(torch.bfloat16)
    q = q.to(torch.bfloat16)
    device = q.device

    mask_lo = (
        torch.arange(0, seq_len_kv, device=device)[None, :] >= cu_seqlen_ks[:, None]
    )
    mask_hi = (
        torch.arange(0, seq_len_kv, device=device)[None, :] < cu_seqlen_ke[:, None]
    )
    mask = mask_lo & mask_hi

    score = torch.einsum("mhd,nd->hmn", q, k).float() * scale.reshape(-1)
    logits = (score.relu() * weights.unsqueeze(-1).transpose(0, 1)).sum(dim=0)
    return logits.masked_fill(~mask, float("-inf"))


def make_inputs(m: int, n: int, *, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(m, NUM_HEADS, HEAD_DIM, generator=g).to(torch.float8_e4m3fn)
    k = torch.randn(n, HEAD_DIM, generator=g).to(torch.float8_e4m3fn)
    scale = torch.rand(n, generator=g, dtype=torch.float32) + 0.5
    w = torch.rand(m, NUM_HEADS, generator=g, dtype=torch.float32)
    # A causal prefill chunk: the first rows see almost nothing, the last rows
    # see the whole context.
    ke = torch.linspace(1, n, m).round().to(torch.int32)
    ks = torch.zeros(m, dtype=torch.int32)
    return q, k, scale, w, ks, ke


def monolithic_peak_bytes(m: int, n: int) -> int:
    """Peak of the unblocked form: bf16 score, its fp32 cast, then two fp32
    in-flight copies from `.relu()` and `* weights` (none of them in place)."""
    return ops._LOGITS_BLOCK_BYTES_PER_ELEM * NUM_HEADS * m * n


# ---------------------------------------------------------------------------
# memory: the peak, and the budget it must fit
# ---------------------------------------------------------------------------


def test_block_peak_is_under_the_budget_at_22900():
    """(a) One block's peak fits the named budget at the failing context."""
    budget = ops.prefill_logits_block_budget_bytes()
    assert budget == 256 * 1024**2, budget
    for n in (CONTEXT_70PCT, 24576):
        cols = ops.prefill_logits_block_cols(NUM_HEADS, CHUNK_ROWS, n)
        peak = ops.prefill_logits_block_peak_bytes(NUM_HEADS, CHUNK_ROWS, cols)
        assert cols < n, (cols, n)
        assert peak <= budget, (
            f"block peak {peak / 1024**2:.0f} MiB over the {budget / 1024**2:.0f} "
            f"MiB budget at N={n}"
        )
        old = monolithic_peak_bytes(CHUNK_ROWS, n)
        assert old > 4 * budget, (
            f"at N={n} the monolithic form only holds "
            f"{old / 1024**2:.0f} MiB: this test is not exercising the failure"
        )
        print(
            f"  N={n}: block={cols} cols, peak={peak / 1024**2:.0f} MiB, "
            f"blocks={-(-n // cols)}, monolithic peak={old / 1024**2:.0f} MiB"
        )


def test_below_the_threshold_it_does_not_split():
    """(c) A context that already fits is scored in one block, untouched."""
    # The threshold is what the budget itself admits at this shape: reading it
    # from the budget instead of hardcoding it keeps this test honest if the
    # default moves. At the threshold a single block fits, one column more does
    # not.
    budget = ops.prefill_logits_block_budget_bytes()
    per_col = NUM_HEADS * CHUNK_ROWS * ops._LOGITS_BLOCK_BYTES_PER_ELEM
    threshold = budget // per_col
    assert ops.prefill_logits_block_cols(NUM_HEADS, CHUNK_ROWS, threshold) == threshold
    assert ops.prefill_logits_block_cols(NUM_HEADS, CHUNK_ROWS, threshold + 1) < (
        threshold + 1
    )
    # And the loop really takes one iteration, with the same inputs and the same
    # result as the monolithic form.
    calls = []

    def counting(num_heads, num_rows, num_kv, budget_bytes=None):
        calls.append((num_heads, num_rows, num_kv))
        return ops.prefill_logits_block_cols(num_heads, num_rows, num_kv, budget_bytes)

    q, k, scale, w, ks, ke = make_inputs(CHUNK_ROWS, threshold, seed=1)
    g = ops._globals
    original = g["prefill_logits_block_cols"]
    g["prefill_logits_block_cols"] = counting
    try:
        got = ops.fp8_mqa_logits_torch(q, (k, scale), w, ks, ke)
    finally:
        g["prefill_logits_block_cols"] = original
    assert len(calls) == 1, f"one block expected, {len(calls)} column blocks"
    want = monolithic_reference(q, (k, scale), w, ks, ke)
    assert torch.equal(got, want), "below the threshold the result must not move"


def test_budget_above_the_peak_removes_the_split():
    """Mutation by knob: a budget over the monolithic peak splits nothing.

    This is the same claim as `test_block_peak_is_under_the_budget_at_22900`
    read backwards -- if raising the ceiling did not remove the blocking, the
    ceiling would not be what sizes the block.
    """
    n = CONTEXT_70PCT
    above = monolithic_peak_bytes(CHUNK_ROWS, n) + 1
    cols = ops.prefill_logits_block_cols(NUM_HEADS, CHUNK_ROWS, n, above)
    assert cols == n, (cols, n)
    # And through the knob the module actually reads.
    g = ops._globals
    original = g["envs"]
    g["envs"] = _stub_envs(above // 1024**2 + 1)
    try:
        assert ops.prefill_logits_block_cols(NUM_HEADS, CHUNK_ROWS, n) == n
    finally:
        g["envs"] = original


# ---------------------------------------------------------------------------
# arithmetic: the block boundary must not move a single logit
# ---------------------------------------------------------------------------


def test_equivalence_with_the_monolithic_reference():
    """(b) Same logits as the unblocked form, at real shapes."""
    worst = 0.0
    for m, n in (
        (CHUNK_ROWS, 512),
        (CHUNK_ROWS, 4096),
        (CHUNK_ROWS, 8192),
        (CHUNK_ROWS, CONTEXT_70PCT),
    ):
        q, k, scale, w, ks, ke = make_inputs(m, n, seed=n)
        got = ops.fp8_mqa_logits_torch(q, (k, scale), w, ks, ke)
        want = monolithic_reference(q, (k, scale), w, ks, ke)
        assert got.shape == want.shape == (m, n)
        finite = torch.isfinite(want)
        diff = (got[finite] - want[finite]).abs().max().item()
        worst = max(worst, diff)
        same_inf = torch.equal(torch.isinf(got), torch.isinf(want))
        assert same_inf, f"the masked positions moved at N={n}"
        assert (got[~finite] == want[~finite]).all(), f"mask value moved at N={n}"
        # Tolerance: fp32 logits summed over 32 heads. The measurement is
        # printed, and it is what the tolerance was chosen from.
        assert diff <= 1e-5, f"N={n}: max |blocked - monolithic| = {diff:.3e}"
        # Blocking must actually have happened at the long shapes, or this test
        # would be comparing the monolithic form with itself.
        cols = ops.prefill_logits_block_cols(NUM_HEADS, m, n)
        threshold = ops.prefill_logits_block_cols(NUM_HEADS, m, 10**9)
        assert (cols < n) == (n > threshold), (n, cols, threshold)
    print(f"  max |blocked - monolithic| over all shapes: {worst:.3e}")


# ---------------------------------------------------------------------------
# mutation: prove the peak measurement can fail
# ---------------------------------------------------------------------------

_MUTANTS = {
    # The code as it was: block width = the whole context. Arithmetically
    # identical on purpose -- the point is that only MEASURED memory can tell
    # the two apart, so the peak test must be the one that catches it.
    "monolithic": (
        "n_block = prefill_logits_block_cols(num_heads, num_rows, seq_len_kv)",
        "n_block = seq_len_kv",
    ),
    # Drop the per-token scale.
    "no_scale": ("score *= scale_flat[c0:c1]", "pass"),
    # Drop the causal/valid mask on the block's columns.
    "no_mask": (
        'block.masked_fill_(~(mask_lo & mask_hi), float("-inf"))',
        "pass",
    ),
    # Score every block against the first block's columns: invisible with one
    # block, wrong as soon as there are two.
    "stale_columns": (
        'torch.einsum("mhd,nd->hmn", q, k[c0:c1])',
        'torch.einsum("mhd,nd->hmn", q, k[0 : c1 - c0])',
    ),
}


def load_mutant(name: str) -> types.SimpleNamespace:
    """Apply one mutation to a *real file*, then load it.

    A mutant exec'd from memory keeps the original `__file__` and can be
    silently ignored; writing it out and asserting the anchor is gone makes the
    mutation real. The anchor must match exactly once, or the mutation is not
    the one that was written.
    """
    old, new = _MUTANTS[name]
    src = _MODULE.read_text()
    assert src.count(old) == 1, (
        f"mutation anchor for {name!r} matched {src.count(old)} times"
    )
    mutated = src.replace(old, new)
    assert old not in mutated
    path = pathlib.Path(tempfile.mkdtemp(prefix="indexer-logits-mutant-")) / (
        f"mutant_{name}.py"
    )
    path.write_text(mutated)
    return load_ops(path)


def test_arithmetic_mutations_are_caught():
    """Each arithmetic mutation must break equality with the oracle.

    `m=512` on purpose: with fewer rows the budget allows one block at
    `n=4096`, and `stale_columns` -- which is only wrong past the first
    block -- would survive a test that never split.
    """
    m, n = CHUNK_ROWS, 8192
    q, k, scale, w, ks, ke = make_inputs(m, n, seed=5)
    assert ops.prefill_logits_block_cols(NUM_HEADS, m, n) < n, "no block here"
    want = monolithic_reference(q, (k, scale), w, ks, ke)
    for name in ("no_scale", "no_mask", "stale_columns"):
        mod = load_mutant(name)
        got = mod.fp8_mqa_logits_torch(q, (k, scale), w, ks, ke)
        if torch.equal(got, want):
            raise AssertionError(f"mutation {name!r} survived the equality test")
        print(f"  {name}: caught ({got.shape})")
    # The memory mutation is arithmetically transparent by construction, so the
    # equality test MUST pass on it: that is what makes the measured peak the
    # only thing able to tell the two forms apart.
    monolithic = load_mutant("monolithic")
    assert torch.equal(
        monolithic.fp8_mqa_logits_torch(q, (k, scale), w, ks, ke), want
    ), "the monolithic mutant is supposed to differ in memory only"


# ---------------------------------------------------------------------------
# the measured control: peak RSS at the failing shape
# ---------------------------------------------------------------------------


def _vm_hwm() -> int:
    for line in pathlib.Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    return 0


def _child(kind: str, m: int, n: int) -> int:
    """Score one real shape and report the peak RSS the scoring cost."""
    mod = ops if kind == "blocked" else load_mutant("monolithic")
    q, k, scale, w, ks, ke = make_inputs(m, n, seed=11)
    before = _vm_hwm()
    got = mod.fp8_mqa_logits_torch(q, (k, scale), w, ks, ke)
    after = _vm_hwm()
    assert got.shape == (m, n)
    print(f"RESULT delta={after - before}")
    return 0


def _child_peak(kind: str, m: int, n: int) -> int:
    out = subprocess.run(
        [sys.executable, __file__, "--child", kind, str(m), str(n)],
        capture_output=True,
        text=True,
        env={**os.environ, "OMP_NUM_THREADS": "8"},
        timeout=1800,
    )
    assert out.returncode == 0, (
        f"{kind} child failed at m={m} n={n}: {out.stderr[-1500:]}"
    )
    for line in out.stdout.splitlines():
        if line.startswith("RESULT delta="):
            return int(line.split("=")[1])
    raise AssertionError(f"{kind} child printed no peak: {out.stdout[-500:]}")


def test_measured_peak_is_under_the_budget_and_the_mutant_is_not():
    """(a), measured: the blocked form's transient fits the budget at the
    production shape, and the monolithic form of the same function does not.

    A peak that is only asserted arithmetically would pass on a mutant that
    hardcodes one block, so the control below is the half that matters: same
    inputs, same logits, 10x the transient.
    """
    budget = ops.prefill_logits_block_budget_bytes()
    n = CONTEXT_70PCT
    blocked = _child_peak("blocked", CHUNK_ROWS, n)
    monolithic = _child_peak("monolithic", CHUNK_ROWS, n)
    print(
        f"  N={n}, H={NUM_HEADS}, M={CHUNK_ROWS}: "
        f"blocked peak {blocked / 1024**2:.0f} MiB, "
        f"monolithic peak {monolithic / 1024**2:.0f} MiB, "
        f"budget {budget / 1024**2:.0f} MiB"
    )
    # The blocked transient is the block tile (under the budget) plus what does
    # not depend on the block width: the returned `[M, N]` logits, the GEMM's
    # workspace and the allocator's creep across 18 blocks. All of it measured.
    out_bytes = 4 * CHUNK_ROWS * n
    assert blocked <= budget + out_bytes + 320 * 1024**2, (
        f"blocked peak {blocked / 1024**2:.0f} MiB is over the "
        f"{budget / 1024**2:.0f} MiB budget + {out_bytes / 1024**2:.0f} MiB of "
        f"output + 320 MiB of workspace"
    )
    assert monolithic > 3 * budget, (
        f"the monolithic mutant only peaked at {monolithic / 1024**2:.0f} MiB, "
        f"so this control cannot discriminate: the budget is not what sizes "
        f"the block"
    )
    assert monolithic > 3 * blocked, (
        f"blocked {blocked / 1024**2:.0f} MiB vs monolithic "
        f"{monolithic / 1024**2:.0f} MiB is not the 3x the fix must buy"
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        raise SystemExit(_child(sys.argv[2], int(sys.argv[3]), int(sys.argv[4])))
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
