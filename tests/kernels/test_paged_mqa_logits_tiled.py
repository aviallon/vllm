# SPDX-License-Identifier: Apache-2.0
"""Layout + numerics tests for the tiled variant of the paged MQA-logits kernel.

The Triton kernel needs a GPU, so what is tested here is the part that a kernel run
would only confirm or refute opaquely: the **byte addressing**.

Three independent statements are checked against each other, in torch, on CPU:

  W  the writer's formula, transcribed from
     `vllm/models/deepseek_v41/common/ops/indexer_k_store.py`
     (`_indexer_k_norm_rope_quant_store_kernel`, SHUFFLE branch);
  G  the existing production reader's formula, transcribed from
     `_cp_gather_indexer_quant_cache_kernel` (the `LAYOUT == "SHUFFLE"` branch) --
     this one is already exercised on gfx942/gfx950, so it is the authority;
  K  the new kernel's formula, i.e. the 4-D offset expression plus the
     `reshape/trans/reshape` un-permutation in `_fp8_paged_mqa_logits_decode_kernel`
     with `TILED=True`.

W and G must agree byte-for-byte; K must reproduce G's values. Then the logits
produced from a tiled cache must equal `fp8_paged_mqa_logits_torch` run on a
block-flat cache holding the same logical keys -- i.e. the layout change is invisible
to the arithmetic.

Run (no GPU needed):
    nix-shell -p python3Packages.torch --run 'python tests/kernels/test_paged_mqa_logits_tiled.py'
"""

from __future__ import annotations

import torch

BLOCK_TILE = 16
HEAD_TILE = 16
HEAD_DIM = 128


def writer_offsets(block_size: int) -> torch.Tensor:
    """Byte offset of every (pos, d) inside one page's value region, writer formula.

    indexer_k_store.py:
        val_ptr = base + (pos // 16) * 16 * TOKEN_STRIDE + (pos % 16) * HEAD_TILE
        tiled   =        (d // 16) * 16 * 16 + (d % 16)
        store at val_ptr + tiled
    """
    pos = torch.arange(block_size)
    d = torch.arange(HEAD_DIM)
    val = (pos // BLOCK_TILE) * BLOCK_TILE * HEAD_DIM + (pos % BLOCK_TILE) * HEAD_TILE
    tiled = (d // HEAD_TILE) * HEAD_TILE * BLOCK_TILE + (d % HEAD_TILE)
    return val[:, None] + tiled[None, :]


def gather_reader_offsets(block_size: int) -> torch.Tensor:
    """Same, transcribed from _cp_gather_indexer_quant_cache_kernel (SHUFFLE branch)."""
    pos = torch.arange(block_size)
    d = torch.arange(HEAD_DIM)
    src = (pos // BLOCK_TILE) * HEAD_DIM * BLOCK_TILE + (pos % BLOCK_TILE) * HEAD_TILE
    tiled = (d // HEAD_TILE) * HEAD_TILE * BLOCK_TILE + (d % HEAD_TILE)
    return src[:, None] + tiled[None, :]


def kernel_reader_offsets(block_size: int) -> torch.Tensor:
    """The new kernel's 4-D offset expression, flattened to [pos, d] order."""
    pt = torch.arange(block_size // BLOCK_TILE)
    pi = torch.arange(BLOCK_TILE)
    dt = torch.arange(HEAD_DIM // BLOCK_TILE)
    di = torch.arange(BLOCK_TILE)
    off = (
        pt[:, None, None, None] * (BLOCK_TILE * HEAD_DIM)
        + dt[None, None, :, None] * (HEAD_TILE * BLOCK_TILE)
        + pi[None, :, None, None] * HEAD_TILE
        + di[None, None, None, :]
    )
    return off.reshape(block_size // BLOCK_TILE, HEAD_TILE, -1, HEAD_TILE)


def kernel_read(page: torch.Tensor, block_size: int, permute=None) -> torch.Tensor:
    """What the kernel actually does: gather the page with its own 4-D offsets, then
    reshape to [block_size, HEAD_SIZE].

    This is the point where an emulation can quietly diverge from the kernel and stop
    testing it. The kernel does NOT start from a flat page and permute it -- it does the
    opposite: the offset expression is already in the writer's axis order `(pt, pi, dt,
    di)` = (position, dim), so the load returns the logical tile directly and the only
    remaining step is a reshape. Emulating "flat page + permute" is a different kernel,
    and it validated a double-permutation that cost a GPU session (kernel rel 1.07-1.45
    against the fork's oracle, while the de-permuted mutant measured 6e-8).

    `permute` exists only so a test can show that inserting one is wrong.
    """
    nt = block_size // BLOCK_TILE
    off = page[kernel_reader_offsets(block_size)]  # (pt, pi, dt, di)
    if permute is not None:
        off = off.permute(*permute)
    return off.reshape(block_size, HEAD_DIM)


def tiled_branch_source() -> str:
    """The text of the kernel's `if TILED:` branch, from the fork's real file."""
    import pathlib

    path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "vllm/v1/attention/ops/rocm_aiter_mla_sparse.py"
    )
    text = path.read_text()
    start = text.index("        if TILED:")
    end = text.index("        else:", start)
    return text[start:end]


def kernel_permutation(branch: str | None = None):
    """The permutation the kernel applies to the loaded tile, read FROM ITS SOURCE.

    Hard-coding "no permutation" here would make these tests an emulation of what the
    author believes the kernel does -- they would keep passing after someone inserted a
    `tl.trans`, which is precisely how a double-permutation shipped: the arithmetic was
    checked against a hand-written model of the kernel, not against the kernel's own
    axis order. Reading it back means the model cannot drift: a `tl.trans` in the branch
    becomes a permutation here, the gathered tile stops matching the writer's bytes, and
    the test fails numerically.

    Returns None for a plain `reshape`, the tuple for a `trans`, and raises when neither
    is found -- so the harness reports its own blindness instead of silently passing.
    """
    import re

    branch = tiled_branch_source() if branch is None else branch
    m = re.search(r"tl\.trans\(\s*kv4\s*,\s*\(([^)]*)\)\s*\)", branch)
    if m:
        return tuple(int(x) for x in m.group(1).replace(" ", "").split(",") if x)
    assert re.search(r"tl\.reshape\(\s*kv4\s*,", branch), (
        "kv4 is neither transposed nor plainly reshaped in the tiled branch: this "
        "harness can no longer see the kernel, fix it before trusting a result"
    )
    return None


def load_torch_reference():
    """Extract `fp8_paged_mqa_logits_torch` from the fork *by source*, so the test runs
    without importing the whole vllm package (which needs a GPU stack) and still tests
    the real function rather than a copy of it."""
    import ast
    import pathlib
    import sys
    import types

    src_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "vllm/v1/attention/ops/rocm_aiter_mla_sparse.py"
    )
    tree = ast.parse(src_path.read_text())
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "fp8_paged_mqa_logits_torch"
    )
    code = compile(ast.Module(body=[node], type_ignores=[]), str(src_path), "exec")

    def cdiv(a, b):
        return -(-a // b)

    # the function body does `from vllm.utils.math_utils import cdiv`
    for name in ("vllm", "vllm.utils", "vllm.utils.math_utils"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["vllm.utils.math_utils"].cdiv = cdiv

    # module globals the extracted function closes over
    ns: dict = {
        "torch": torch,
        "F": torch.nn.functional,
        "FP8_DTYPE": torch.float8_e4m3fn,
    }
    exec(code, ns)  # noqa: S102 - source of the fork's own reference kernel
    return ns["fp8_paged_mqa_logits_torch"]


# --------------------------------------------------------------------------- tests
def test_three_formulas_agree():
    for block_size in (16, 32, 64, 128, 256):
        w = writer_offsets(block_size)
        g = gather_reader_offsets(block_size)
        k = kernel_reader_offsets(block_size)
        assert torch.equal(w, g), f"writer vs gather reader differ at bs={block_size}"
        assert torch.equal(w, k.reshape(block_size, HEAD_DIM)), (
            f"kernel offsets differ at bs={block_size}"
        )
        # a permutation of the page's value region: bijective, no holes, no aliasing
        assert torch.equal(
            w.flatten().sort().values, torch.arange(block_size * HEAD_DIM)
        ), f"not a permutation at bs={block_size}"


def test_kernel_read_inverts_the_writer():
    """Numerical end-to-end of the tile addressing, with the kernel's OWN permutation.

    Starts from a *tiled page*, never from a flat one: gathering that page with the
    kernel's offsets must give the writer's bytes back, and applying whatever the kernel
    applies afterwards must not disturb them. On the shipped-double-permutation version
    this fails with a mismatched tile -- which is the failure the CPU suite lacked.
    """
    permute = kernel_permutation()
    for block_size in (16, 64, 128):
        logical = torch.randint(0, 256, (block_size, HEAD_DIM), dtype=torch.uint8)
        page = torch.zeros(block_size * HEAD_DIM, dtype=torch.uint8)
        page[writer_offsets(block_size)] = logical
        got = kernel_read(page, block_size, permute=permute)
        assert torch.equal(got, logical), (
            f"bs={block_size} permute={permute}: {int((got != logical).sum())} of "
            f"{logical.numel()} bytes wrong"
        )


def test_permuting_after_the_load_double_permutes():
    """The defect the GPU bench found, pinned.

    The load already returns (position, dim) order, so ANY further permutation of the
    tile is a second one. This test states that as an assertion instead of a comment: it
    fails the moment someone decides the tile "looks transposed" and adds one -- and if
    that day comes with reason, this test is where the argument has to be made.
    """
    block_size = 64
    logical = torch.randint(0, 256, (block_size, HEAD_DIM), dtype=torch.uint8)
    page = torch.zeros(block_size * HEAD_DIM, dtype=torch.uint8)
    page[writer_offsets(block_size)] = logical
    assert not torch.equal(kernel_read(page, block_size, permute=(0, 2, 1, 3)), logical)


def test_tiled_branch_does_not_permute_after_the_load():
    """Source-level guard, because the arithmetic tests above emulate the kernel rather
    than running it: a mutation that inserts a `tl.trans` there compiles fine and is
    invisible to them. The branch is read from the fork's file, so a reintroduction
    fails here instead of on the card."""
    branch = tiled_branch_source()
    assert "tiled_off" in branch, "the branch was not found; this guard went blind"
    assert "tl.trans" not in branch, (
        "the tiled load's offsets are already in (pt, pi, dt, di) = (position, dim) "
        "order, so a transposition here double-permutes the tile. See "
        "test_permuting_after_the_load_double_permutes."
    )


def test_tiled_and_blockflat_logits_agree():
    """The layout change must be invisible to the arithmetic: logits from a tiled page
    must equal `fp8_paged_mqa_logits_torch` reading an equivalent block-flat page."""
    torch.manual_seed(7)
    block_size, num_pages, batch, next_n, heads = 64, 3, 2, 1, 32
    seq_lens = torch.tensor([100, 150])

    # logical keys: [total_positions, 128] fp8 + one fp32 scale per position
    total = num_pages * block_size
    k_fp8 = (torch.randn(total, HEAD_DIM) * 8).to(torch.float8_e4m3fn)
    k_scale = torch.rand(total) + 0.5
    q = (torch.randn(batch, next_n, heads, HEAD_DIM) * 4).to(torch.float8_e4m3fn)
    w = torch.randn(batch * next_n, heads)

    def make_cache(tiled: bool) -> torch.Tensor:
        # uint8 buffer [num_pages, block_size, 1, HEAD_DIM + 4], values then scale
        buf = torch.zeros(num_pages, block_size, 1, HEAD_DIM + 4, dtype=torch.uint8)
        flat = buf.view(num_pages, -1)
        for pg in range(num_pages):
            sl = slice(pg * block_size, (pg + 1) * block_size)
            logical = k_fp8[sl].view(torch.uint8)
            if tiled:
                flat[pg, : block_size * HEAD_DIM][writer_offsets(block_size).flatten()] = (
                    logical.flatten()
                )
                # mirror the kernel exactly: gather with its offsets, then whatever
                # permutation the kernel's source says it applies
                assert torch.equal(
                    kernel_read(
                        flat[pg, : block_size * HEAD_DIM], block_size,
                        permute=kernel_permutation(),
                    ),
                    k_fp8[sl].view(torch.uint8),
                )
            else:
                flat[pg, : block_size * HEAD_DIM] = logical.flatten()
            flat[pg, block_size * HEAD_DIM :] = k_scale[sl].view(torch.uint8).view(-1)[
                : block_size * 4
            ]
        return buf

    block_tables = torch.arange(num_pages).unsqueeze(0).repeat(batch, 1).int()
    max_model_len = num_pages * block_size

    ref = load_torch_reference()
    want = ref(
        q, make_cache(False), w, seq_lens, block_tables, max_model_len
    )
    # Same arithmetic, same bytes, tiled storage: the only difference is where the
    # bytes sit, and the kernel's un-permutation puts them back.
    got = ref(
        q, make_cache(True), w, seq_lens, block_tables, max_model_len
    )
    # reading the tiled buffer as if it were block-flat must differ -- otherwise this
    # test would pass for a kernel that ignores the layout entirely
    assert not torch.equal(got, want)
    tiled_cache = make_cache(True)
    flat = tiled_cache.view(num_pages, -1)
    permute = kernel_permutation()
    for pg in range(num_pages):
        flat[pg, : block_size * HEAD_DIM] = kernel_read(
            flat[pg, : block_size * HEAD_DIM], block_size, permute=permute
        ).flatten()
    fixed = ref(
        q, tiled_cache, w, seq_lens, block_tables, max_model_len
    )
    assert torch.allclose(fixed, want, equal_nan=True), (
        (fixed - want).abs().max().item()
    )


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
