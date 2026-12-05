# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the grouped INT8 ``wo_a`` bmm kernel body without a GPU.

Triton's interpreter mode executes a kernel's Python semantics on CPU, so this
covers what a device-free dispatch test cannot: the group selection from
``pid_n``, the K tiling, the per-(token, group) scale lookup and the int32
accumulation. Those are exactly the parts a new shape or a swapped axis
perturbs.

It runs in a subprocess because ``TRITON_INTERPRET`` is read when Triton is
imported, and it loads the kernel module from its file so that the request never
touches the vLLM package (which needs the compiled extensions, and whose ops
package resolves the GPU platform on import). Nothing below imports ``vllm``;
that is why the kernel lives in a module of its own.

What this does NOT prove: codegen, register pressure, memory transactions or
speed on gfx90a. Only the on-device test does that.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("triton")

_KERNEL_MODULE = (
    Path(__file__).resolve().parents[2] / "vllm/v1/attention/ops/dsv41_int8_wo_a_bmm.py"
)

# The shapes the decode profile measures for DeepSeek-V4.1 at TP=4: ``wo_a`` is
# [G * R, K] = [2 * 1024, 4096] per rank, at a batch of 1 and of 8 tokens.
_REAL_SHAPES = [(1, 2, 1024, 4096), (8, 2, 1024, 4096)]

_HEADER = f"""
import importlib.util

import torch

spec = importlib.util.spec_from_file_location("_int8_wo_a_bmm", {str(_KERNEL_MODULE)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
"""


def _run(body: str) -> str:
    script = _HEADER + textwrap.dedent(body)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert proc.returncode == 0, (
        f"the interpreted kernel run failed:\n{proc.stdout}\n{proc.stderr}"
    )
    return proc.stdout


def _operands(num_tokens: int, n_groups: int, rank: int, group_dim: int) -> str:
    """int8 operands whose groups are separable by construction.

    Group ``g``'s weight rows are divided by ``4**g`` and its activation rows by
    ``16**g``, so a group permutation, or one activation scale serving two
    groups, moves the result far outside the output's rounding bound.
    """
    return f"""
    torch.manual_seed({num_tokens} * 31 + {n_groups})
    weight = torch.randint(
        -120, 121, ({n_groups} * {rank}, {group_dim}), dtype=torch.int8
    )
    a = torch.randint(
        -120, 121, ({num_tokens} * {n_groups}, {group_dim}), dtype=torch.int8
    )
    for g in range({n_groups}):
        rows = slice(g * {rank}, (g + 1) * {rank})
        weight[rows] = weight[rows] // (4**g)
        a[g::{n_groups}] = a[g::{n_groups}] // (16**g)
    w_scale = (weight.abs().amax(dim=1).float() / 127.0).clamp_min(1e-6)
    a_scale = (a.abs().amax(dim=1).float() / 127.0).clamp_min(1e-6)
    """


def test_int8_wo_a_bmm_matches_the_reference_per_group() -> None:
    """Each group matches a bf16 GEMM of *that* group's rows, on real shapes.

    The reference is built per group from the untransposed weight, so a kernel
    that read the weight as [K, N] cannot match, and one that mixed two groups
    cannot either.
    """
    body = ""
    for num_tokens, n_groups, rank, group_dim in _REAL_SHAPES:
        body += _operands(num_tokens, n_groups, rank, group_dim)
        body += f"""
    out = module.int8_wo_a_bmm(
        a.view({num_tokens}, {n_groups} * {group_dim}),
        a_scale.reshape({num_tokens}, {n_groups}),
        weight.t(),  # the layout the consumer passes: [K, N] over row-major [N, K]
        w_scale.view(-1, 1),
        {n_groups},
        {rank},
    )
    assert out.shape == ({num_tokens}, {n_groups} * {rank}), out.shape
    assert out.dtype is torch.bfloat16
    worst_abs = 0.0
    worst_rel = 0.0
    for g in range({n_groups}):
        rows = slice(g * {rank}, (g + 1) * {rank})
        ref = (a[g::{n_groups}].float() * a_scale[g::{n_groups}, None]) @ (
            weight[rows].float() * w_scale[rows, None]
        ).T
        got = out[:, rows].float()
        diff = (got - ref).abs()
        # Elementwise bound, one bf16 ulp of the value: Triton's interpreter
        # truncates the bf16 store where the device rounds to nearest (measured:
        # -17149.83 landed on -17024, i.e. toward zero), so one ulp of
        # truncation has to be tolerated on CPU. A bound scaled to the largest
        # output instead would swallow the mutants below.
        bound = ref.abs() * 2**-7 + 1e-3
        worst_abs = max(worst_abs, diff.max().item())
        worst_rel = max(worst_rel, (diff / ref.abs().clamp_min(1e-6)).max().item())
        assert (diff <= bound).all(), (
            f"group {{g}} mismatch at T={num_tokens}: "
            f"{{(diff / bound).max().item():.3f}} x the rounding bound"
        )
    print(f"T={num_tokens} WORST_ABS", worst_abs, "WORST_REL", worst_rel)
    """
    out = _run(body)
    assert out.count("WORST_ABS") == len(_REAL_SHAPES), out


def test_int8_wo_a_bmm_can_fail() -> None:
    """Negative controls: the comparison above must be able to reject a mutant.

    Two mutations of the truth, both mistakes this layout invites: the two
    groups' weight rows swapped (an axis swap), and one activation scale per
    token instead of per (token, group).
    """
    body = (
        _operands(8, 2, 64, 1024)
        + """
    out = module.int8_wo_a_bmm(
        a.view(8, 2 * 1024), a_scale.reshape(8, 2), weight.t(), w_scale.view(-1, 1),
        2, 64,
    ).float()

    def reference(w2d, per_group_scale):
        ref = torch.empty_like(out)
        for g in range(2):
            rows = slice(g * 64, (g + 1) * 64)
            if per_group_scale:
                scale_a = a_scale[g::2, None]
            else:
                scale_a = a_scale.reshape(8, 2).max(dim=1, keepdim=True).values
            ref[:, rows] = (a[g::2].float() * scale_a) @ (
                w2d[rows].float() * w_scale[rows, None]
            ).T
        return ref

    def matches(candidate):
        bound = candidate.abs() * 2**-7 + 1e-3
        return bool(((out - candidate).abs() <= bound).all())

    assert matches(reference(weight, True)), "the kernel does not match the truth"

    swapped = torch.cat([weight[64:], weight[:64]], dim=0)
    assert not matches(reference(swapped, True)), (
        "a permuted group order still matched: this test cannot see an axis swap"
    )

    assert not matches(reference(weight, False)), (
        "a per-token activation scale matched a per-(token, group) one: the two "
        "schemes are indistinguishable here"
    )
    print("NEGATIVE CONTROLS DIFFER")
    """
    )
    assert "NEGATIVE CONTROLS DIFFER" in _run(body)


def test_int8_wo_a_bmm_config_keeps_tiles_inside_a_group() -> None:
    """BLOCK_N must divide o_lora_rank and BLOCK_K the group dim, at every tier."""
    body = """
    rank, group_dim = 1024, 4096
    tiers = 0
    for num_tokens in (1, 2, 8, 16, 64, 256, 1024, 4096, 8192):
        for n_groups in (2, 4, 8):
            block_m, block_n, block_k, num_warps, num_stages = (
                module.int8_wo_a_bmm_config(num_tokens, n_groups)
            )
            assert rank % block_n == 0, (num_tokens, n_groups, block_n)
            assert group_dim % block_k == 0, (num_tokens, n_groups, block_k)
            assert block_m > 0 and num_warps > 0 and num_stages >= 1
            tiers += 1
    print("CONFIG OK", tiers)
    """
    assert "CONFIG OK 27" in _run(body)
