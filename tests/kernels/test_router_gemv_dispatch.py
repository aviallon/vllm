# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-free tests for tier 4b, the ROCm low-M fp32 router GEMV.

Tier 4b exists for one router shape: DSV4.1-Flash-1017's, hidden 5120 with 384
experts, bf16 weight, fp32 logits, M in 1..8. Nothing claimed that shape on
gfx90a, so every decode step paid the hipBLASLt GEMM of tier 5 for it.

What a CPU-less box can still decide, and what these tests decide: the
shape/dtype/arch eligibility, that the fp32 weight copy is built once at load
time and is the tensor the kernel receives, that every bypass hands back to the
fused mm, and that the launch config tiles K exactly.

What they do NOT decide: the kernel's arithmetic. It is substituted below, so
`tests/kernels/test_rocm_fp32_router_gemm.py` (on device) and
`test_router_gemv_kernel_interpreted.py` (Triton interpreter) carry that claim.
"""

import inspect

import pytest
import torch
import torch.nn.functional as F

import vllm.model_executor.layers.fused_moe.router.gate_linear as gate_linear_mod
from vllm.model_executor.layers.fused_moe.router import (
    rocm_fp32_router_gemm as kernel_mod,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import (
    GateLinear,
    rocm_fp32_gemv_router_dispatch_impl,
)

# The shipping case: hidden 5120, 384 routed experts, top-6.
DSV41_HIDDEN = 5120
DSV41_EXPERTS = 384
DSV41_SHAPE = (DSV41_HIDDEN, DSV41_EXPERTS)


def _mock_platform(
    monkeypatch,
    *,
    is_rocm: bool = True,
    gfx90a: bool = True,
    gfx950: bool = False,
) -> None:
    """Make every platform predicate report the ROCm runtime we model."""
    for target in (
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.parameter",
    ):
        monkeypatch.setattr(f"{target}.get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(f"{target}.get_tensor_model_parallel_world_size", lambda: 1)

    platform = gate_linear_mod.current_platform
    monkeypatch.setattr(platform, "is_cuda", lambda: False)
    monkeypatch.setattr(platform, "is_rocm", lambda: is_rocm)
    # False because the base UnquantizedLinearMethod deletes the weight on a
    # real CPU platform, which the ROCm runtime these tests model never does.
    monkeypatch.setattr(platform, "is_cpu", lambda: False)
    monkeypatch.setattr(platform, "is_xpu", lambda: False)
    monkeypatch.setattr(platform, "is_device_capability", lambda *a, **k: False)
    monkeypatch.setattr(platform, "is_device_capability_family", lambda *a, **k: False)

    # platform_supported() imports these lazily, so patching the module is
    # enough; nothing has to be reloaded.
    import vllm.platforms.rocm as rocm_platform

    monkeypatch.setattr(rocm_platform, "on_gfx90a", lambda: gfx90a)
    monkeypatch.setattr(rocm_platform, "on_gfx950", lambda: gfx950)


def _make_gate(
    monkeypatch,
    *,
    params_dtype: torch.dtype = torch.bfloat16,
    out_dtype: torch.dtype | None = torch.float32,
    bias: bool = False,
    input_size: int = DSV41_HIDDEN,
    output_size: int = DSV41_EXPERTS,
    **platform_kwargs,
) -> GateLinear:
    """Build a GateLinear with every platform predicate mocked."""
    _mock_platform(monkeypatch, **platform_kwargs)
    return GateLinear(
        input_size=input_size,
        output_size=output_size,
        bias=bias,
        out_dtype=out_dtype,
        params_dtype=params_dtype,
    )


def _load_weights(gate: GateLinear) -> None:
    """Run the post-load hook the model loader calls.

    Weights are filled first: ``create_weights`` uses ``torch.empty``, and the
    leftover bytes can be NaN, which no comparison survives.
    """
    gate.weight.data.copy_(torch.randn_like(gate.weight))
    gate.quant_method.process_weights_after_loading(gate)


def _reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """What tier 5 computes: bf16 in, fp32 logits, one GEMM."""
    return F.linear(x.float(), weight.float())


# ---------------------------------------------------------------------------
# Shape gate and launch config
# ---------------------------------------------------------------------------
def test_dsv41_shape_is_supported() -> None:
    assert DSV41_SHAPE in kernel_mod.ROCM_FP32_ROUTER_GEMM_SUPPORTED_SHAPES
    # A neighbouring shape must not be rounded in: the kernel is tuned per
    # (hidden_size, num_experts).
    assert (5120, 383) not in kernel_mod.ROCM_FP32_ROUTER_GEMM_SUPPORTED_SHAPES
    assert (5120, 385) not in kernel_mod.ROCM_FP32_ROUTER_GEMM_SUPPORTED_SHAPES


@pytest.mark.parametrize("num_tokens", range(33))
@pytest.mark.parametrize(
    ("hidden_size", "num_experts"),
    sorted(kernel_mod.ROCM_FP32_ROUTER_GEMM_SUPPORTED_SHAPES),
)
def test_launch_config_tiles_k_exactly(
    hidden_size: int, num_experts: int, num_tokens: int
) -> None:
    """The kernel's weight load is unmasked, so K must be a multiple of Block_K.

    5120 is not a multiple of 2048, and the fall-through launch config handed
    that shape BLOCK_K=2048 for num_tokens > 16: the kernel would have read
    1024 floats past every weight row.
    """
    _, block_k, _ = kernel_mod._launch_config(hidden_size, num_experts, num_tokens)
    assert hidden_size % block_k == 0, f"BLOCK_K={block_k} does not tile {hidden_size}"


@pytest.mark.parametrize("num_tokens", range(1, 9))
def test_dsv41_weight_is_read_once_per_step(num_tokens: int) -> None:
    """One m-block per step, so the weight row is read once at every M<=8.

    This is why the tier is capped there: past 8 tokens the weight is re-read
    cdiv(M, BLOCK_M) times while tier 5's GEMM still reads it once.
    """
    block_m, _, _ = kernel_mod._launch_config(DSV41_HIDDEN, DSV41_EXPERTS, num_tokens)
    assert block_m == 8
    assert -(-num_tokens // block_m) == 1


def test_launch_config_rejects_a_k_it_cannot_tile(monkeypatch) -> None:
    """The guard itself, on a shape that would otherwise fall through."""
    monkeypatch.setattr(
        kernel_mod,
        "_pick_launch_config",
        lambda *args: (4, 2048, 8),
    )
    with pytest.raises(ValueError, match="does not tile"):
        kernel_mod._launch_config(DSV41_HIDDEN, DSV41_EXPERTS, 32)


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------
def test_dsv41_gate_selects_the_gemv(monkeypatch) -> None:
    gate = _make_gate(monkeypatch)
    assert gate.allow_rocm_fp32_gemv_router_gemm
    assert gate._rocm_fp32_gemv_weight_eligible
    # Tier 5 stays eligible: it is the fallback, not the exclusive owner.
    assert gate.allow_cublas_router_gemm


def test_gfx950_also_selects_the_gemv(monkeypatch) -> None:
    gate = _make_gate(monkeypatch, gfx90a=False, gfx950=True)
    assert gate.allow_rocm_fp32_gemv_router_gemm


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        pytest.param({"input_size": 5120, "output_size": 385}, "shape", id="shape"),
        pytest.param({"gfx90a": False, "gfx950": False}, "arch", id="gfx942"),
        pytest.param({"is_rocm": False}, "not-rocm", id="cuda"),
        pytest.param({"bias": True}, "bias", id="bias"),
        pytest.param({"params_dtype": torch.float32}, "fp32-weight", id="fp32-weight"),
        pytest.param({"out_dtype": torch.bfloat16}, "out-dtype", id="out-dtype-bf16"),
    ],
)
def test_gemv_rejects_unsupported_configs(monkeypatch, kwargs, reason) -> None:
    gate = _make_gate(monkeypatch, **kwargs)
    assert not gate.allow_rocm_fp32_gemv_router_gemm, reason


def test_set_out_dtype_enables_the_gemv(monkeypatch) -> None:
    gate = _make_gate(monkeypatch, out_dtype=None)
    assert not gate.allow_rocm_fp32_gemv_router_gemm
    gate.set_out_dtype(torch.float32)
    assert gate.allow_rocm_fp32_gemv_router_gemm


def test_tier_4b_is_checked_before_tier_5(monkeypatch) -> None:
    """Tier 5 returns unconditionally, so it must stay below tier 4b."""
    gate = _make_gate(monkeypatch)
    source = inspect.getsource(type(gate).forward)
    assert source.index("allow_rocm_fp32_gemv_router_gemm") < source.index(
        "allow_cublas_router_gemm"
    )


# ---------------------------------------------------------------------------
# The fp32 weight copy: built at load time, exact, reused
# ---------------------------------------------------------------------------
def test_weight_copy_is_built_by_the_load_hook(monkeypatch) -> None:
    gate = _make_gate(monkeypatch)
    # Registered up front but still None, so named_buffers() skips it.
    assert gate._rocm_fp32_gemm_weight is None
    assert "_rocm_fp32_gemm_weight" in gate._buffers

    _load_weights(gate)

    assert gate._rocm_fp32_gemm_weight is not None
    assert gate._rocm_fp32_gemm_weight.dtype == torch.float32
    # The checkpoint weight keeps its dtype: the copy is what the kernel reads,
    # and every other tier still sees bf16.
    assert gate.weight.dtype == torch.bfloat16
    # bf16 -> fp32 is exact, so the upcast changes no logit value.
    assert torch.equal(gate._rocm_fp32_gemm_weight, gate.weight.data.float())


def test_no_weight_copy_when_the_tier_is_off(monkeypatch) -> None:
    """An ineligible tier must not allocate a copy nobody reads."""
    gate = _make_gate(monkeypatch, out_dtype=torch.bfloat16)
    _load_weights(gate)
    assert gate._rocm_fp32_gemm_weight is None


# ---------------------------------------------------------------------------
# Dispatch: the kernel when it applies, the fused mm otherwise
# ---------------------------------------------------------------------------
def _install_kernel_stub(monkeypatch, *, can_use: bool = True):
    """Replace the kernel with a recorded fp32 GEMM, and record calls."""
    calls: list[dict] = []

    def _stub(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        calls.append({"m": x.shape[0], "weight": weight})
        return F.linear(x.float(), weight)

    monkeypatch.setattr(kernel_mod, "rocm_fp32_router_gemm", _stub)
    monkeypatch.setattr(
        kernel_mod, "can_use_rocm_fp32_router_gemm", lambda x, w: can_use
    )
    return calls


def _install_fallback(monkeypatch) -> list[int]:
    """Replace tier 5's fused mm with something a CPU can run."""
    calls: list[int] = []

    def _fallback(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        calls.append(x.shape[0])
        return _reference(x, weight)

    monkeypatch.setattr(gate_linear_mod, "_bf16_mm_fp32", _fallback)
    return calls


@pytest.mark.parametrize("num_tokens", [1, 8])
def test_forward_takes_the_gemv_at_the_real_shapes(monkeypatch, num_tokens) -> None:
    gate = _make_gate(monkeypatch)
    calls = _install_kernel_stub(monkeypatch)
    fallback = _install_fallback(monkeypatch)
    _load_weights(gate)

    x = torch.randn(num_tokens, DSV41_HIDDEN, dtype=torch.bfloat16)
    output, bias = gate(x)

    assert bias is None
    assert output.shape == (num_tokens, DSV41_EXPERTS)
    assert output.dtype == torch.float32
    assert not fallback, "tier 5 must not be reached for a covered shape"
    assert len(calls) == 1
    # The tensor the kernel receives is the load-time copy, not a fresh cast.
    assert calls[0]["weight"] is gate._rocm_fp32_gemm_weight
    torch.testing.assert_close(output, _reference(x, gate.weight), atol=0.0, rtol=0.0)


def test_forward_reuses_one_copy_for_every_step(monkeypatch) -> None:
    """No per-step conversion: the same buffer object reaches the kernel."""
    gate = _make_gate(monkeypatch)
    calls = _install_kernel_stub(monkeypatch)
    _load_weights(gate)

    seen = []
    for _ in range(3):
        gate(torch.randn(4, DSV41_HIDDEN, dtype=torch.bfloat16))
        seen.append(id(calls[-1]["weight"]))
    assert len(set(seen)) == 1
    assert seen[0] == id(gate._rocm_fp32_gemm_weight)


def test_forward_falls_back_for_an_uncovered_shape(monkeypatch) -> None:
    """A shape outside the tuned list must go to tier 5, not to the kernel."""
    gate = _make_gate(monkeypatch, input_size=5120, output_size=385)
    calls = _install_kernel_stub(monkeypatch)
    fallback = _install_fallback(monkeypatch)
    _load_weights(gate)

    assert not gate.allow_rocm_fp32_gemv_router_gemm
    x = torch.randn(2, 5120, dtype=torch.bfloat16)
    output, _ = gate(x)

    assert fallback == [2]
    assert not calls
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, _reference(x, gate.weight), atol=0.0, rtol=0.0)


def test_dispatch_falls_back_past_the_token_cap(monkeypatch) -> None:
    """Tier 4b stops at 8 tokens even though the kernel accepts 32."""
    calls = _install_kernel_stub(monkeypatch)
    fallback = _install_fallback(monkeypatch)

    x = torch.randn(9, DSV41_HIDDEN, dtype=torch.bfloat16)
    w = torch.randn(DSV41_EXPERTS, DSV41_HIDDEN, dtype=torch.bfloat16)
    out = rocm_fp32_gemv_router_dispatch_impl(x, w, w.float())

    assert fallback == [9]
    assert not calls
    assert out.dtype == torch.float32


def test_dispatch_falls_back_when_the_kernel_rejects(monkeypatch) -> None:
    """The real guard, unpatched: a CPU tensor is not a kernel input."""
    _mock_platform(monkeypatch)
    kernel_calls: list[int] = []
    monkeypatch.setattr(
        kernel_mod,
        "rocm_fp32_router_gemm",
        lambda x, w: kernel_calls.append(x.shape[0]) or F.linear(x.float(), w),
    )
    fallback = _install_fallback(monkeypatch)

    x = torch.randn(1, DSV41_HIDDEN, dtype=torch.bfloat16)
    w = torch.randn(DSV41_EXPERTS, DSV41_HIDDEN, dtype=torch.bfloat16)
    out = rocm_fp32_gemv_router_dispatch_impl(x, w, w.float())

    assert fallback == [1]
    assert not kernel_calls
    assert out.shape == (1, DSV41_EXPERTS)
    assert out.dtype == torch.float32


def test_dispatch_op_is_registered() -> None:
    assert hasattr(torch.ops.vllm, "rocm_fp32_gemv_router_dispatch")
    x = torch.zeros(4, DSV41_HIDDEN, dtype=torch.bfloat16, device="meta")
    w = torch.zeros(DSV41_EXPERTS, DSV41_HIDDEN, dtype=torch.bfloat16, device="meta")
    out = torch.ops.vllm.rocm_fp32_gemv_router_dispatch(x, w, w.float())
    assert out.shape == (4, DSV41_EXPERTS)
    assert out.dtype == torch.float32
