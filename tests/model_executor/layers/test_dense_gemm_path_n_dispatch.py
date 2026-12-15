# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Path-N dense bf16 GEMM routing: the decision table, on CPU.

`VLLM_ROCM_DENSE_GEMM_PATH_N` sends the n = 6..8 dense bf16 linears whose
(M, K) the campaign measured to the vendored gfx90a MFMA kernel. The kernel
itself needs a gfx90a device, but the *route* does not: which shapes are
allowed, which token counts, and what the route leaves untouched are decided
in `rocm_unquantized_gemm_impl` and are what a port can silently break.

The device predicates are shadowed (`vllm.platforms.rocm` cannot even be
imported without a ROCm build), and the two custom ops are replaced by spies,
so every case below runs on CPU with no compiled extension.
"""

import sys
import types

import pytest
import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.model_executor.layers import utils as utils

pytestmark = pytest.mark.skipif(
    torch.cuda.is_available(),
    reason="the device predicates are shadowed; a real device would bypass them",
)

#: Shapes the measured table routes: every one of them wins at n = 6, 7, 8.
#: The token-count boundary is asserted separately, so only one shape is used
#: here.
ROUTED_SHAPE = (256, 2048)
#: lm_head's shard is deliberately NOT in the table: path N is 1.04x slower
#: there, 19 % of the step's bytes.
EXCLUDED_SHAPE = (124160, 2048)


@pytest.fixture(autouse=True)
def rocm_platform(monkeypatch):
    """Shadow `vllm.platforms.rocm` so the host-side predicates resolve.

    The module is imported lazily inside every dispatcher, so shadowing it in
    `sys.modules` covers both this route and the fall-throughs it has to reach
    (which ask about other arches by name). Every `on_*` predicate answers
    False except `on_gfx90a`, which is the device this feature is written for.
    """
    stub = types.ModuleType("vllm.platforms.rocm")
    stub.__getattr__ = lambda name: (
        (lambda: name == "on_gfx90a")
        if name.startswith("on_")
        else (_ for _ in ()).throw(AttributeError(name))
    )
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", stub)
    # The route is keyed on the env flag and on nothing else that is global.
    monkeypatch.setattr(envs, "VLLM_ROCM_DENSE_GEMM_PATH_N", True)
    # A shape warmed by another test must not hide the prewarm, and vice versa.
    monkeypatch.setattr(utils, "_PATH_N_WARMED", set())


@pytest.fixture
def spies(monkeypatch):
    """Count the path-N launches and prewarms, without a device."""
    calls = {"gemm": [], "prewarm": []}

    def gemm(x, weight):
        calls["gemm"].append((x, weight))
        return x.new_empty((x.size(0), weight.size(0)))

    def prewarm(weight, n):
        calls["prewarm"].append((tuple(weight.shape), n))
        return [1024, 1]

    monkeypatch.setattr(ops, "dense_gemm_bf16_gfx90a", gemm)
    monkeypatch.setattr(ops, "dense_gemm_bf16_gfx90a_prewarm", prewarm)
    return calls


def _gemm(n, shape=ROUTED_SHAPE, dtype=torch.bfloat16, bias=None, x=None):
    """Call the dispatcher with an activation of n rows against `shape`."""
    weight = torch.zeros(shape, dtype=dtype)
    if x is None:
        x = torch.zeros((n, shape[1]), dtype=dtype)
    return utils.rocm_unquantized_gemm_impl(x, weight, bias)


@pytest.mark.parametrize("n", [6, 7, 8])
def test_the_measured_band_takes_path_n(n, spies):
    """The measured band is n = 6..8 on a routed shape, and only that."""
    _gemm(n)
    assert len(spies["gemm"]) == 1, (
        f"n={n} on {ROUTED_SHAPE} did not reach path N; the band is the route's "
        "whole reason to exist"
    )
    assert spies["prewarm"] == [], "an in-band call must not need the prewarm"


@pytest.mark.parametrize("n", [5, 9, 1, 32])
def test_outside_the_band_falls_through(n, spies):
    """The band is 6..8 inclusive: one row either side keeps the stock path."""
    _gemm(n)
    assert spies["gemm"] == [], f"n={n} left the measured band but took path N"


def test_an_unlisted_shape_falls_through(spies):
    """The table is the rule: an unmeasured shape keeps the stock dispatcher."""
    _gemm(7, shape=(300, 2048))  # deliberately not one of the 11 families
    assert spies["gemm"] == [], "an unlisted shape took path N"


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_only_bf16_is_routed(dtype, spies):
    """The vendored kernel is bf16 in and out; fp16/fp32 keep the stock path."""
    _gemm(7, dtype=dtype)
    assert spies["gemm"] == [], f"{dtype} was routed; the kernel only takes bf16"


def test_a_bias_falls_through(spies):
    """The vendored kernel is bias-free, so a biased GEMM keeps the stock path."""
    _gemm(7, bias=torch.zeros(ROUTED_SHAPE[0], dtype=torch.bfloat16))
    assert spies["gemm"] == [], "a biased GEMM was routed"


def test_a_non_contiguous_weight_falls_through(spies):
    """The kernel reads the weight as a contiguous [M, K]; a transposed view of
    the same table shape must not be routed."""
    m, k = ROUTED_SHAPE
    weight = torch.zeros((k, m), dtype=torch.bfloat16).t()
    assert weight.shape == ROUTED_SHAPE and not weight.is_contiguous()
    out = utils.rocm_unquantized_gemm_impl(
        torch.zeros((7, k), dtype=torch.bfloat16), weight, None
    )
    assert spies["gemm"] == [], "a non-contiguous weight was routed"
    assert out.shape == (7, m)


def test_the_output_keeps_the_activation_shape(spies):
    """A 3-D activation comes back 3-D, with M as the last axis."""
    x = torch.zeros((2, 3, ROUTED_SHAPE[1]), dtype=torch.bfloat16)  # n = 6
    out = _gemm(6, x=x)
    assert out.shape == (2, 3, ROUTED_SHAPE[0])


def test_the_workspace_is_sized_once_per_shape_outside_the_band(spies):
    """The split-K pool is sized on a prefill-shaped call, once per shape.

    hipMalloc is illegal inside a graph capture, so the sizing has to happen
    before one -- and never again after it.
    """
    _gemm(128)  # prefill-sized: outside the band, so it only sizes the pool
    _gemm(128)
    _gemm(256, shape=(512, 2048))
    assert [shape for shape, _ in spies["prewarm"]] == [
        ROUTED_SHAPE,
        (512, 2048),
    ], spies["prewarm"]
    assert spies["gemm"] == []


def test_the_flag_is_the_only_switch(monkeypatch, spies):
    """With the flag off nothing is routed and nothing is sized."""
    monkeypatch.setattr(envs, "VLLM_ROCM_DENSE_GEMM_PATH_N", False)
    _gemm(7)
    assert spies["gemm"] == [] and spies["prewarm"] == []
