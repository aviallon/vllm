# SPDX-License-Identifier: Apache-2.0
"""Compile and mutation tests for the tiled paged MQA-logits kernel.

No GPU is needed: Triton compiles for an AMD target from the host. These tests are the
half that the address-arithmetic tests in ``test_paged_mqa_logits_tiled.py`` cannot see
-- a formula can be right while the kernel does not compile at all, which is exactly
what happened to this kernel before these tests existed (inverted mask axes and an
``other=0`` int literal against an fp8 pointer; both compile errors, both invisible to
torch-only tests).

The mutation half exists because a compile test that cannot fail is decoration: it
re-introduces each fixed defect and requires the build to break again.

Run:
    python -m pytest tests/kernels/test_paged_mqa_logits_compiles.py -q
"""

from __future__ import annotations

import ast
import pathlib
import re

import pytest

triton = pytest.importorskip("triton")
tl = pytest.importorskip("triton.language")

KERNEL = "_fp8_paged_mqa_logits_decode_kernel"
KERNEL_FILE = (
    pathlib.Path(__file__).resolve().parents[2]
    / "vllm/v1/attention/ops/rocm_aiter_mla_sparse.py"
)
BLOCK_SIZES = (16, 32, 64, 128, 256)

RUNTIME = [
    "q_ptr", "kv_val_ptr", "kv_scale_ptr", "weights_ptr", "ctx_lens_ptr",
    "block_tables_ptr", "logits_ptr",
    "stride_q_b", "stride_q_n", "stride_q_h", "stride_w_row",
    "stride_kvblk_fp8", "stride_kvblk_f32", "scale_region_off", "stride_bt_b",
    "stride_logits_row", "max_blocks", "max_model_len",
]
# Must stay in sync with the kernel's parameter list; the loader asserts the order so a
# signature change is a loud failure here rather than a silently wrong signature.
CONSTEXPR = [
    "NUM_HEADS", "HEAD_SIZE", "BLOCK_SIZE", "BLOCK_KV", "N_SPLITS", "NEXT_N",
    "CTX_PER_ROW", "TILED", "DOT_F16",
]
SIGNATURE = {name: "i32" for name in RUNTIME} | {
    "q_ptr": "*fp8e4nv",
    "kv_val_ptr": "*fp8e4nv",
    "kv_scale_ptr": "*fp32",
    "weights_ptr": "*fp32",
    "ctx_lens_ptr": "*i32",
    "block_tables_ptr": "*i32",
    "logits_ptr": "*fp32",
}


def _gpupartarget():
    from triton.backends.compiler import GPUTarget

    return GPUTarget("hip", "gfx90a", 32)


def load_kernel(path: pathlib.Path):
    """Extract the kernel from a real file and exec it as a `JITFunction`.

    The path argument is load-bearing, not cosmetic: see `test_in_memory_exec_*`. Triton
    indexes its compile cache on `fn.src`, which `inspect.getsource` re-reads from the
    file named by the code object. A function compiled from memory but carrying the
    original filename therefore reports the *original* source, and Triton compiles that.
    """
    tree = ast.parse(path.read_text())
    node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == KERNEL
    )
    params = [a.arg for a in node.args.args]
    assert params == RUNTIME + CONSTEXPR, f"kernel signature changed: {params}"
    code = compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec")
    ns: dict = {"triton": triton, "tl": tl}
    exec(code, ns)  # noqa: S102 - the kernel under test
    return ns[KERNEL]


def compile_kernel(fn, block_size: int, tiled: bool):
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    constexprs = {
        "NUM_HEADS": 32,
        "HEAD_SIZE": 128,
        "BLOCK_SIZE": block_size,
        "BLOCK_KV": block_size if tiled else 64,
        "N_SPLITS": 8,
        "NEXT_N": 1,
        "CTX_PER_ROW": True,
        "TILED": tiled,
        # what gfx90a selects: CDNA2 has no fp8 MFMA
        "DOT_F16": tiled,
    }
    return triton_compile(
        ASTSource(fn=fn, signature=SIGNATURE, constexprs=constexprs),
        target=_gpupartarget(),
        options={"num_warps": 4, "num_stages": 2},
    )


def load_mutant(tmp_path: pathlib.Path, anchor: str, replacement: str):
    """Load the kernel with one occurrence of `anchor` replaced, THROUGH A FILE.

    Writing the mutant to a real file is the whole point: it is the only route on which
    `inspect.getsource` (and therefore `fn.src`, and therefore what Triton compiles)
    reflects the mutation. The assertion below is the guard -- if it ever stops holding,
    every mutation test in this file silently degrades into compiling the unmutated
    kernel and asserting that identical code compiles, i.e. to nothing.
    """
    text = KERNEL_FILE.read_text()
    assert text.count(anchor) == 1, f"anchor must be unique, found {text.count(anchor)}"
    mutant = tmp_path / "mutant_kernel.py"
    mutant.write_text(text.replace(anchor, replacement))
    fn = load_kernel(mutant)
    assert anchor not in fn.src, (
        "the mutation did not reach Triton's view of the kernel: it would compile the "
        "ORIGINAL source and the mutation test would prove nothing"
    )
    assert replacement in fn.src
    return fn


# --------------------------------------------------------------------------- compile
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
def test_tiled_kernel_compiles_for_gfx90a(block_size):
    c = compile_kernel(load_kernel(KERNEL_FILE), block_size, tiled=True)
    asm = c.asm["amdgcn"]
    # bf16 MFMA is the reason DOT_F16 exists: CDNA2 has no fp8 MFMA, and an fp8 dot
    # here would either fail or fall back to a scalar path that is not worth running.
    assert re.search(r"v_mfma_f32_\w+_1k", asm), sorted(
        set(re.findall(r"v_mfma_[a-z0-9_]+", asm))
    )
    assert "gb_load_lds" not in asm, "gfx90a has no 16-byte global_load_lds"


@pytest.mark.parametrize("block_size", (64, 128))
def test_block_flat_kernel_still_compiles(block_size):
    c = compile_kernel(load_kernel(KERNEL_FILE), block_size, tiled=False)
    assert c.asm["amdgcn"], "block-flat variant (C4A) regressed"


def test_vgpr_budget_stays_under_the_cdna2_ceiling():
    """512 VGPR/SIMD on gfx90a, so occupancy is floor(512/ceil4(vgpr)) waves.

    A regression here is a silent throughput loss, not an error: report the wired
    occupancy for the page sizes that matter and refuse to let it collapse to 1 wave.
    """
    from math import ceil

    for block_size in (64, 128):
        asm = compile_kernel(load_kernel(KERNEL_FILE), block_size, tiled=True).asm["amdgcn"]
        vgpr = int(re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", asm).group(1))
        waves = min(10, 512 // (ceil(vgpr / 4) * 4))
        assert waves >= 2, f"bs={block_size}: {vgpr} VGPR -> {waves} wave(s) per SIMD"


# --------------------------------------------------------------------------- mutation
def test_masked_tile_axes_regression_is_caught(tmp_path):
    """The defect that shipped once: the position axis of the [BLOCK_KV] mask is (pt, pi)
    -- axes 0 and 1 of `tiled_off` -- not 0 and 2."""
    fn = load_mutant(
        tmp_path, "tile_mask[:, :, None, None]", "tile_mask[:, None, :, None]"
    )
    with pytest.raises(Exception, match=r"(?i)shape|dimension"):
        compile_kernel(fn, 64, tiled=True)


def test_fp8_other_literal_regression_is_caught(tmp_path):
    """`other=0` on an fp8 pointer is not castable; only a float literal is."""
    fn = load_mutant(
        tmp_path,
        "mask=tile_mask[:, :, None, None] & blk_ok,\n                other=0.0,",
        "mask=tile_mask[:, :, None, None] & blk_ok,\n                other=0,",
    )
    with pytest.raises(Exception):
        compile_kernel(fn, 64, tiled=True)


def test_in_memory_exec_would_hide_the_mutation():
    """Pins the trap, so the file route above cannot be "simplified" away.

    A mutant exec'd from memory while carrying the original file name reports the
    ORIGINAL `src` to Triton. This test asserts that divergence directly: if a future
    refactor made the in-memory route faithful, this test fails and the harness can be
    simplified with evidence -- and until then, nobody can mistake a mutation test run
    that way for a passing one.
    """
    text = KERNEL_FILE.read_text()
    anchor, mutant = "tile_mask[:, :, None, None]", "tile_mask[:, None, :, None]"
    tree = ast.parse(text.replace(anchor, mutant))
    node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == KERNEL
    )
    # filename deliberately left pointing at the real file -- that is the trap
    code = compile(ast.Module(body=[node], type_ignores=[]), str(KERNEL_FILE), "exec")
    ns: dict = {"triton": triton, "tl": tl}
    exec(code, ns)  # noqa: S102
    fn = ns[KERNEL]
    assert anchor in fn.src, (
        "the in-memory route now reflects the mutation; the file route in load_mutant "
        "is no longer load-bearing and this guard should be removed deliberately"
    )
    assert mutant not in fn.src
