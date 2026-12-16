# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-side tests: the W4A8-Int8 weight contract lives on the experts class.

`CompressedTensorsW4A8Int8MoEMethod` used to derive everything the weights must
look like (scale dtype, group size, bias support, whether the kernel reads the
scales on their own, which byte layout the packing produces) from the *platform
backend member* it probed, so only the in-tree gfx90a class could impose a
contract and an out-of-tree kernel registered through
`register_oot_moe_backend` could not.

The method now reads `weight_contract` (and, for the layout, the optional
`pack_w4a8_weights`) off the experts class it selects. These tests pin that,
with classes that are NOT the gfx90a one:

1. a registered class with a different contract really drives the weights the
   method creates, packs and hands to the quant config;
2. the same class yields the SAME weights on a "cpu" platform and on a
   "rocm/gfx90a" one — a method that still branched on the platform member
   would diverge (and, for a non-128 group, raise) between the two;
3. the contract is what validates group size and bias, and a class that
   declares no contract keeps the method's historical defaults;
4. the in-tree gfx90a class declares exactly the limits the method used to
   hardcode, so the tree's behaviour is unchanged.

No GPU: everything is on CPU with a mocked platform, as in
`test_w4a8_int8_gfx90a_seam.py`.
"""

from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.w4a8_hip_gfx90a_moe import (
    Gfx90aW4A8Int8Experts,
)
from vllm.model_executor.layers.fused_moe.oracle import w4a8_int8
from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
    _get_priority_backends,
    probe_w4a8_int8_experts_cls,
)
from vllm.model_executor.layers.fused_moe.weight_contract import (
    MoEExpertsWeightContract,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
    compressed_tensors_moe_w4a8_int8 as ct_mod,
)
from vllm.model_executor.utils import get_live_param
from vllm.platforms.interface import _oot_moe_backends, register_oot_moe_backend

HIDDEN = 2048
INTERMEDIATE = 512
NUM_EXPERTS = 2


# ---------------------------------------------------------------------------
# Harness: a registered experts class, a mocked platform, a CT method.
# ---------------------------------------------------------------------------


def _moe_config(has_bias=False, is_lora_enabled=False) -> FusedMoEConfig:
    par = FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=1,
        ep_size=1,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=1,
        use_ep=False,
        all2all_backend="none",
        enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=NUM_EXPERTS,
        experts_per_token=2,
        hidden_dim=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_local_experts=NUM_EXPERTS,
        num_logical_experts=NUM_EXPERTS,
        activation=MoEActivation.SILU,
        device=torch.device("cpu"),
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=par,
        in_dtype=torch.bfloat16,
        has_bias=has_bias,
        is_lora_enabled=is_lora_enabled,
    )


def _quant_args(group_size: int) -> tuple[QuantizationArgs, QuantizationArgs]:
    weight_quant = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.GROUP,
        group_size=group_size,
        symmetric=True,
        dynamic=False,
    )
    input_quant = QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        strategy=QuantizationStrategy.TOKEN,
        dynamic=True,
        symmetric=True,
    )
    return weight_quant, input_quant


def _mock_platform(stack: ExitStack, is_cpu: bool) -> None:
    """The two platform answers the CT method used to distinguish."""
    stack.enter_context(
        patch.object(w4a8_int8.current_platform, "is_cpu", return_value=is_cpu)
    )
    stack.enter_context(
        patch.object(w4a8_int8.current_platform, "is_rocm", return_value=not is_cpu)
    )
    stack.enter_context(patch("vllm.platforms.rocm.on_gfx90a", return_value=not is_cpu))


class _Registered:
    """A class published through the plugin hook, removed afterwards."""

    def __init__(self, name: str, cls: type):
        self.name = name
        self.cls = cls

    def __enter__(self) -> type:
        register_oot_moe_backend(self.name, self.cls)
        return self.cls

    def __exit__(self, *exc_info) -> None:
        assert _oot_moe_backends.pop(self.name, None) is self.cls


class _PermissiveExperts(mk.FusedMoEExperts):
    """Selection accepts it on any device: only the contract is under test."""

    @staticmethod
    def is_supported_config(cls, moe_config, weight_key, activation_key, fmt):
        return True, None

    @staticmethod
    def activation_format():
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def is_monolithic():
        return False


class _NoContractExperts(_PermissiveExperts):
    """Declares nothing: the method's own defaults must apply."""


class _Bf16Group64WithBiasExperts(_PermissiveExperts):
    """A contract no in-tree backend has: group 64, bf16 scales, biases, and
    its own packing."""

    weight_contract = MoEExpertsWeightContract(
        weight_dtype=torch.int8,
        group_size=64,
        scale_dtype=torch.bfloat16,
        supports_bias=True,
        separate_weight_scales=True,
    )
    packed_group_size: int | None = None

    @staticmethod
    def pack_w4a8_weights(
        w13_weight,
        w2_weight,
        w13_weight_scale,
        w2_weight_scale,
        group_size,
        w13_bias=None,
        w2_bias=None,
    ):
        _Bf16Group64WithBiasExperts.packed_group_size = group_size
        scales = torch.full((3,), 7.0)
        return (
            torch.full((4,), 11, dtype=torch.uint8),
            torch.full((5,), 22, dtype=torch.uint8),
            scales,
            scales.clone(),
            None,
            None,
        )


class _Group128NoBiasExperts(_PermissiveExperts):
    weight_contract = MoEExpertsWeightContract(
        weight_dtype=torch.int8,
        group_size=128,
        scale_dtype=torch.float32,
        supports_bias=False,
        separate_weight_scales=True,
    )


def _build_method(group_size: int, has_bias: bool = False):
    weight_quant, input_quant = _quant_args(group_size)
    return ct_mod.CompressedTensorsW4A8Int8MoEMethod(
        weight_quant, input_quant, _moe_config(has_bias=has_bias)
    )


# ---------------------------------------------------------------------------
# 1. A registered class's contract drives the weights the method builds.
# ---------------------------------------------------------------------------


def test_registered_class_contract_drives_the_quant_method():
    """Group 64 + bf16 scales + biases + own packing: all four come from the
    class, none of them from the platform."""
    cls = _Bf16Group64WithBiasExperts
    with exit_stack_platform(is_cpu=True), _Registered("contract_fake", cls):
        method = _build_method(group_size=64, has_bias=True)
        assert method.backend is w4a8_int8.W4A8Int8MoeBackend.OOT
        assert method.experts_cls is cls

        layer = torch.nn.Module()
        layer._expert_routing_tables = lambda: None
        method.create_weights(
            layer,
            num_experts=NUM_EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTERMEDIATE,
            params_dtype=torch.bfloat16,
        )
        # The scale dtype is the contract's, not the method's bf16 groupwise
        # default and not gfx90a's fp32.
        assert layer.w13_weight_scale.dtype == torch.bfloat16
        assert layer.w2_weight_scale.dtype == torch.bfloat16
        # group 64 -> HIDDEN/64 and INTERMEDIATE/64 columns.
        assert layer.w13_weight_scale.shape == (
            NUM_EXPERTS,
            2 * INTERMEDIATE,
            HIDDEN // 64,
        )
        # supports_bias=True: the bias parameters exist.
        assert layer.w13_bias.shape == (NUM_EXPERTS, 2 * INTERMEDIATE)
        assert layer.w2_bias.shape == (NUM_EXPERTS, HIDDEN)

        _finish_loading(method, layer)

    # The class's packer ran, with the group size the method resolved.
    assert cls.packed_group_size == 64
    assert layer.w13_weight_packed.shape == (4,)
    assert torch.equal(layer.w13_weight_packed, torch.full((4,), 11, dtype=torch.uint8))
    # separate_weight_scales: the scales the packing produced are LIVE kernel
    # parameters (not retired, not folded into the weights) and the quant
    # config hands exactly those to the experts.
    assert get_live_param(layer, "w13_weight_scale") is not None
    assert get_live_param(layer, "w2_weight_scale") is not None
    quant_config = method.get_fused_moe_quant_config(layer)
    assert quant_config.w1_scale is layer.w13_weight_scale
    assert quant_config.w2_scale is layer.w2_weight_scale
    assert quant_config.block_shape == [0, 64]


def _finish_loading(method, layer) -> None:
    """process_weights_after_loading, minus kernel assembly (a GPU concern)."""
    with patch.object(ct_mod, "make_w4a8_int8_moe_kernel", return_value=None):
        method.process_weights_after_loading(layer)


def exit_stack_platform(is_cpu: bool):
    stack = ExitStack()
    _mock_platform(stack, is_cpu=is_cpu)
    return stack


# ---------------------------------------------------------------------------
# 2. The same class, two platforms, the same weights.
# ---------------------------------------------------------------------------


def test_the_contract_does_not_come_from_the_platform_member():
    """A method that still keyed the contract on the gfx90a backend member
    would either raise here (group 64 vs its hardcoded 128) on the ROCm arm,
    or return fp32 scales instead of the contract's bf16. Both arms must
    agree, and agree with the class."""
    cls = _Bf16Group64WithBiasExperts

    def fingerprint(is_cpu: bool):
        with exit_stack_platform(is_cpu=is_cpu), _Registered("contract_fake", cls):
            method = _build_method(group_size=64, has_bias=True)
            layer = torch.nn.Module()
            layer._expert_routing_tables = lambda: None
            method.create_weights(
                layer,
                num_experts=NUM_EXPERTS,
                hidden_size=HIDDEN,
                intermediate_size_per_partition=INTERMEDIATE,
                params_dtype=torch.bfloat16,
            )
            scale_dtype = layer.w13_weight_scale.dtype
            has_bias_params = hasattr(layer, "w13_bias")
            _finish_loading(method, layer)
            return (
                method.experts_cls,
                scale_dtype,
                has_bias_params,
                tuple(layer.w13_weight_packed.tolist()),
                get_live_param(layer, "w13_weight_scale") is not None,
            )

    on_cpu = fingerprint(is_cpu=True)
    on_gfx90a = fingerprint(is_cpu=False)
    assert on_cpu == on_gfx90a
    assert on_gfx90a == (cls, torch.bfloat16, True, (11, 11, 11, 11), True)


def test_probe_prefers_the_registered_class_over_the_platform_backend():
    """The probe that feeds the contract has the same precedence as selection:
    a plugin registration answers before the platform's own backends."""
    with exit_stack_platform(is_cpu=False):
        assert _get_priority_backends(None) == [w4a8_int8.W4A8Int8MoeBackend.GFX90A_HIP]
        assert probe_w4a8_int8_experts_cls(_moe_config()) is Gfx90aW4A8Int8Experts
        with _Registered("contract_fake", _Bf16Group64WithBiasExperts):
            assert (
                probe_w4a8_int8_experts_cls(_moe_config())
                is _Bf16Group64WithBiasExperts
            )


def test_packing_stays_with_the_class_the_contract_came_from():
    """Selection may substitute a class that never reads the buffers (the
    requantization-source placeholder). The contract and the packing still
    belong to the class they came from, so the method does not silently swap
    a kernel's layout for its own default."""
    cls = _Bf16Group64WithBiasExperts
    cls.packed_group_size = None
    with (
        exit_stack_platform(is_cpu=True),
        _Registered("contract_fake", cls),
        patch.object(
            ct_mod,
            "select_w4a8_int8_moe_backend",
            return_value=(w4a8_int8.W4A8Int8MoeBackend.OOT, _NoContractExperts),
        ),
    ):
        method = _build_method(group_size=64, has_bias=True)
        assert method.experts_cls is _NoContractExperts  # the contract is NOT this
        layer = torch.nn.Module()
        layer._expert_routing_tables = lambda: None
        method.create_weights(
            layer,
            num_experts=NUM_EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTERMEDIATE,
            params_dtype=torch.bfloat16,
        )
        _finish_loading(method, layer)

    assert cls.packed_group_size == 64
    assert tuple(layer.w13_weight_packed.tolist()) == (11, 11, 11, 11)
    assert get_live_param(layer, "w13_weight_scale") is not None


# ---------------------------------------------------------------------------
# 3. The contract validates the deployment; no contract keeps the defaults.
# ---------------------------------------------------------------------------


def test_group_size_is_validated_by_the_contract():
    cls = _Group128NoBiasExperts
    with exit_stack_platform(is_cpu=True), _Registered("contract_128", cls):
        _build_method(group_size=128)  # accepted
        with pytest.raises(ValueError, match=r"requires group_size=128"):
            _build_method(group_size=32)


def test_bias_is_validated_by_the_contract():
    cls = _Group128NoBiasExperts
    with exit_stack_platform(is_cpu=True), _Registered("contract_128", cls):
        _build_method(group_size=128, has_bias=False)  # accepted
        with pytest.raises(ValueError, match=r"does not support expert biases"):
            _build_method(group_size=128, has_bias=True)


def test_no_contract_keeps_the_methods_own_defaults():
    """A class that declares nothing gets bf16 groupwise scales, biases are
    allowed, the method does its own packing and the scales are not installed
    as kernel parameters (they are folded in)."""
    cls = _NoContractExperts
    packed = (
        torch.full((6,), 33, dtype=torch.uint8),
        torch.full((7,), 44, dtype=torch.uint8),
        torch.empty(0),
        torch.empty(0),
        torch.empty(0),
        torch.empty(0),
    )
    with (
        exit_stack_platform(is_cpu=True),
        _Registered("contract_none", cls),
        patch.object(ct_mod, "convert_to_w4a8_int8_moe_format", return_value=packed),
    ):
        method = _build_method(group_size=64, has_bias=True)
        assert method.experts_cls is cls
        layer = torch.nn.Module()
        layer._expert_routing_tables = lambda: None
        method.create_weights(
            layer,
            num_experts=NUM_EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTERMEDIATE,
            params_dtype=torch.bfloat16,
        )
        assert layer.w13_weight_scale.dtype == torch.bfloat16
        assert hasattr(layer, "w13_bias")
        _finish_loading(method, layer)

    assert torch.equal(layer.w13_weight_packed, torch.full((6,), 33, dtype=torch.uint8))
    # Folded in, not installed: retired parameters are not live.
    assert get_live_param(layer, "w13_weight_scale") is None
    assert get_live_param(layer, "w2_weight_scale") is None
    # The config describes the checkpoint's grouping and carries no scales:
    # this path folds them into the packed weights.
    quant_config = method.get_fused_moe_quant_config(layer)
    assert quant_config.block_shape == [1, 64]
    assert quant_config.w1_scale is None


# ---------------------------------------------------------------------------
# 4. The in-tree gfx90a class declares what the method used to hardcode.
# ---------------------------------------------------------------------------


def test_in_tree_class_declares_the_historical_gfx90a_contract():
    contract = Gfx90aW4A8Int8Experts.weight_contract
    assert contract == MoEExpertsWeightContract(
        weight_dtype=torch.int8,
        group_size=128,
        scale_dtype=torch.float32,
        supports_bias=False,
        separate_weight_scales=True,
    )
    with exit_stack_platform(is_cpu=False):
        method = _build_method(group_size=128)
        assert method.backend is w4a8_int8.W4A8Int8MoeBackend.GFX90A_HIP
        layer = torch.nn.Module()
        layer._expert_routing_tables = lambda: None
        method.create_weights(
            layer,
            num_experts=NUM_EXPERTS,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=INTERMEDIATE,
            params_dtype=torch.bfloat16,
        )
        # fp32 scales, group-128 columns: the behaviour the hardcoded branch had.
        assert layer.w13_weight_scale.dtype == torch.float32
        assert layer.w13_weight_scale.shape == (
            NUM_EXPERTS,
            2 * INTERMEDIATE,
            HIDDEN // 128,
        )
        # ...and the two limits it enforced.
        with pytest.raises(ValueError, match=r"requires group_size=128"):
            _build_method(group_size=64)
        with pytest.raises(ValueError, match=r"does not support expert biases"):
            _build_method(group_size=128, has_bias=True)


# ---------------------------------------------------------------------------
# 5. The in-tree gfx90a kernel serves down_proj LoRA, and the gate accepts it.
# ---------------------------------------------------------------------------


def _gfx90a_weight_key():
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        GroupShape,
        QuantKey,
        ScaleDesc,
    )

    return QuantKey(
        torch.int8,
        ScaleDesc(torch.float32, True, GroupShape(1, 128)),
        symmetric=True,
    )


def test_in_tree_class_serves_down_proj_lora_and_the_gate_accepts_it():
    """The class must say yes to LoRA, and the gate must accept a LoRA
    deployment.

    `apply()` consumes the context: it exports h (the activation the down GEMM
    consumes) and adds `(h . A_e^T) . B_e^T` through the framework's Punica w2
    kernel, so the routed experts' down_proj delta is applied instead of being
    dropped. That is what the GPU tests in
    tests/kernels/moe/test_moe_w4a8_gfx90a_lora.py establish numerically.

    The seam carries the down_proj (w2) factor only: gemm1's output never
    leaves the kernel, so a non-zero gate_up factor is refused loudly at the
    first forward that sees it (same file), which is why accepting LoRA here
    does not reintroduce the silent partial adapter.
    """
    assert Gfx90aW4A8Int8Experts.supports_lora() is True

    key = _gfx90a_weight_key()
    fmt = mk.FusedMoEActivationFormat.Standard
    with exit_stack_platform(is_cpu=False):
        # Control arm: the same deployment without LoRA stays accepted, so the
        # acceptance below is the LoRA decision and not a blanket True.
        ok, reason = Gfx90aW4A8Int8Experts.is_supported_config(
            Gfx90aW4A8Int8Experts, _moe_config(), key, None, fmt
        )
        assert ok, reason

        ok, reason = Gfx90aW4A8Int8Experts.is_supported_config(
            Gfx90aW4A8Int8Experts, _moe_config(is_lora_enabled=True), key, None, fmt
        )
        assert ok, reason
