# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the load-time MXFP4 -> INT4 W4A16 requantization.

Two things are checked, and they are different claims:

* the produced tensors are *the layout the INT4 kernels read* — proved by
  feeding them to the real kernel predicates and, for the weight packing, by
  comparing them byte-for-byte with what the Quark int4 checkpoint loader
  produces from the same values;
* a deliberately wrong layout is *rejected or visibly wrong* — otherwise none of
  the above proves anything.

The requantized values themselves are checked against an independent LUT-based
dequantizer written here, so the bit-level e2m1 decoder in the implementation is
not its own oracle.

Set ``VLLM_MXFP4_SAMPLE_DIR`` to a directory holding real checkpoint tensors
(``src/manifest.json`` + ``src/<tensor>.bin``) to additionally check the
fidelity and the packing on real MXFP4 bytes; those tests skip otherwise.
"""

import importlib
import json
import os
import sys
import types
from pathlib import Path

import pytest
import torch


# --------------------------------------------------------------------------
# Platform stub, installed before the first vLLM import: the fork's quant
# modules import `vllm.platforms.rocm`, which calls
# `torch.cuda.get_device_properties` at import time and cannot be imported on a
# CPU-only machine. Only the `on_gfx*` predicates and the arch string are
# provided — this is a platform stub, not a stub of the code under test.
# --------------------------------------------------------------------------
def _install_rocm_platform_stub() -> None:
    try:
        importlib.import_module("vllm.platforms.rocm")
        return
    except Exception:
        pass
    stub = types.ModuleType("vllm.platforms.rocm")
    for arch in ("gfx90a", "gfx1x", "gfx942", "gfx950", "gfx1100", "gfx1250"):
        setattr(stub, f"on_{arch}", lambda: False)
    for name in ("_ON_GFX90A", "_ON_GFX942", "_ON_GFX950", "_ON_GFX1100", "_ON_GFX1X"):
        setattr(stub, name, False)
    stub._GCN_ARCH = "gfx90a"
    stub.RocmPlatform = type("RocmPlatform", (), {})
    sys.modules["vllm.platforms.rocm"] = stub


_install_rocm_platform_stub()

from vllm.config.quantization import QuantizationConfigArgs  # noqa: E402
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (  # noqa: E402
    MPLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16 import (  # noqa: E402
    TritonW4A16LinearKernel,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts  # noqa: E402
from vllm.model_executor.layers.fused_moe.activation import MoEActivation  # noqa: E402
from vllm.model_executor.layers.fused_moe.config import (  # noqa: E402
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,  # noqa: E402
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (  # noqa: E402
    TritonWNA16Experts,
)
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (  # noqa: E402
    WNA16MoEBackend,
    select_wna16_moe_backend,
)
from vllm.model_executor.layers.quantization import (  # noqa: E402
    mxfp4_int4_requant as requant,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (  # noqa: E402
    kInt4Static,
    kInt4Static32,
    kInt4Static64,
    kInt4Static128,
)
from vllm.scalar_type import scalar_types  # noqa: E402

pytestmark = pytest.mark.cpu_test

HIDDEN = 5120
INTERMEDIATE = 2304
SAMPLE_DIR = os.environ.get("VLLM_MXFP4_SAMPLE_DIR")

_E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _force_rocm_platform(monkeypatch) -> None:
    """Pretend the running platform is ROCm/gfx90a for kernel selection.

    `select_wna16_moe_backend` refuses the Triton backend on a CPU platform, so
    the *device predicates* are overridden. No kernel is executed.
    """
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True, raising=False)
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True, raising=False)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False, raising=False)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False, raising=False)
    monkeypatch.setattr(current_platform, "is_xpu", lambda: False, raising=False)


# ---------------------------------------------------------------- references
def reference_dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Independent LUT dequantizer: one e8m0 scale per row per 32 columns."""
    rows, packed_cols = packed.shape
    cols = packed_cols * 2
    values = torch.empty(rows, cols, dtype=torch.float64)
    lut = torch.tensor(
        list(_E2M1_TABLE) + [-v for v in _E2M1_TABLE], dtype=torch.float64
    )
    values[:, 0::2] = lut[(packed & 0x0F).long()]
    values[:, 1::2] = lut[((packed >> 4) & 0x0F).long()]
    scales = torch.ldexp(
        torch.ones_like(scale, dtype=torch.float64),
        scale.to(torch.int64) - 127,
    )
    return (
        (values.view(rows, cols // 32, 32) * scales[:, :, None])
        .reshape(rows, cols)
        .to(torch.float32)
    )


def kernel_dequant(
    packed: torch.Tensor, scale: torch.Tensor, group_size: int
) -> torch.Tensor:
    """What the WNA16 kernel does: (nibble - 8) * scale[k // group]."""
    rows, packed_cols = packed.shape
    cols = packed_cols * 2
    nibbles = torch.empty(rows, cols, dtype=torch.int32)
    nibbles[:, 0::2] = (packed & 0x0F).to(torch.int32)
    nibbles[:, 1::2] = ((packed >> 4) & 0x0F).to(torch.int32)
    signed = (nibbles - 8).to(torch.float32)
    return (
        signed.view(rows, cols // group_size, group_size) * scale[:, :, None]
    ).reshape(rows, cols)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a64 = a.flatten().double()
    b64 = b.flatten().double()
    return float(a64.dot(b64) / (a64.norm() * b64.norm()))


def quark_checkpoint_loader_packing(quantized: torch.Tensor) -> torch.Tensor:
    """Byte layout produced by the Quark int4 MoE checkpoint loader.

    The real loader is executed, not re-implemented: it is the code path that
    the published `SAMPLE-W4A16.md` proved bit-exact against the kernel. The
    Quark checkpoint packs 8 output channels per int32 word, so the int4 values
    are first packed that way, exactly like the checkpoint would.
    """
    from vllm.model_executor.layers.quantization.quark.quark_moe import (
        QuarkW4A16Int4MoEMethod,
    )

    rows, cols = quantized.shape
    assert rows % 8 == 0
    words = torch.zeros(cols, rows // 8, dtype=torch.int32)
    nibbles = (quantized.to(torch.int32) & 0xF).T  # [K, N]
    for slot in range(8):
        words |= (nibbles[:, slot::8] & 0xF) << (4 * slot)

    seen: dict[str, torch.Tensor] = {}

    def recorder(
        param,
        loaded_weight,
        weight_name,
        shard_id,
        expert_id,
        return_success: bool = False,
    ):
        seen[weight_name.rsplit(".", 1)[-1]] = loaded_weight
        return True

    class _Self:
        pack_reorder = False
        is_symmetric = True

    class _MoeCfg:
        tp_size = 1
        tp_rank = 0

    class _Layer:
        intermediate_size_per_partition = rows
        group_size_div_factor = 1
        moe_config = _MoeCfg()

    loader = QuarkW4A16Int4MoEMethod.get_weight_loader(_Self(), _Layer(), recorder)
    loader(torch.empty(0, dtype=torch.uint8), words, "x.w1_weight", "w1", 0)
    return seen["w1_weight"]


def synthetic_mxfp4(
    rows: int, cols: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plausible MXFP4 block: e2m1 codes with one e8m0 scale per 32 columns."""
    gen = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (rows, cols), generator=gen, dtype=torch.int16)
    values = torch.tensor(
        list(_E2M1_TABLE) + [-v for v in _E2M1_TABLE], dtype=torch.float32
    )[codes.long()]
    block_amax = values.view(rows, cols // 32, 32).abs().amax(dim=-1)
    exponent = torch.ceil(torch.log2(torch.clamp(block_amax / 6.0, min=1e-30))) + 127
    scales = exponent.clamp(1, 254).to(torch.uint8)
    packed = torch.zeros(rows, cols // 2, dtype=torch.uint8)
    packed |= (codes[:, 0::2].to(torch.int32) & 0xF).to(torch.uint8)
    packed |= ((codes[:, 1::2].to(torch.int32) & 0xF) << 4).to(torch.uint8)
    return packed, scales


def moe_config(num_experts: int = 2) -> FusedMoEConfig:
    return FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=2,
        hidden_dim=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device="cuda",
        routing_method=RoutingMethodType.DeepSeekV3,
        in_dtype=torch.bfloat16,
        moe_parallel_config=FusedMoEParallelConfig(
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
            all2all_backend="allgather_reducescatter",
            enable_eplb=False,
        ),
        swiglu_limit=10.0,
    )


# -------------------------------------------------------------------- codec
def test_e2m1_codes_to_bf16_matches_the_value_table():
    codes = torch.arange(16, dtype=torch.int16)
    got = requant.e2m1_codes_to_bf16(codes).to(torch.float32)
    expected = torch.tensor(
        list(_E2M1_TABLE) + [-v for v in _E2M1_TABLE], dtype=torch.float32
    )
    assert torch.equal(got, expected), (got.tolist(), expected.tolist())


def test_dequantize_mxfp4_matches_independent_lut_reference():
    packed, scales = synthetic_mxfp4(64, 256, seed=1)
    got = requant.dequantize_mxfp4(packed, scales)
    expected = reference_dequant_mxfp4(packed, scales)
    assert torch.equal(got, expected)


def test_dequantize_rejects_a_32x32_scale_layout():
    """The 32x32 block layout does not exist in these checkpoints (paid for once)."""
    packed, scales = synthetic_mxfp4(64, 256)
    bad = scales.view(2, 32, 8).amax(dim=1)  # [rows / 32, cols / 32]
    assert bad.shape == (2, 8)
    with pytest.raises(ValueError, match="one e8m0 scale per row per 32-element block"):
        requant.dequantize_mxfp4(packed, bad.contiguous())


def test_decode_e8m0_rejects_nan_codes():
    scale = torch.full((2, 3), 127, dtype=torch.uint8)
    assert torch.equal(requant.decode_e8m0(scale), torch.ones(2, 3))
    scale[1, 2] = 0xFF
    with pytest.raises(ValueError, match="0xFF"):
        requant.decode_e8m0(scale)


# ------------------------------------------------------------------ requant
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_requantize_int4_symmetric_is_round_to_nearest(group_size):
    packed, scales = synthetic_mxfp4(32, 512, seed=2)
    dense = requant.dequantize_mxfp4(packed, scales)
    quantized, scale = requant.requantize_int4_symmetric(dense, group_size)

    assert quantized.dtype == torch.int8
    assert int(quantized.min()) >= -8 and int(quantized.max()) <= 7
    assert scale.shape == (32, 512 // group_size)

    grouped = dense.view(32, 512 // group_size, group_size)
    expected_scale = grouped.abs().amax(dim=-1) / 7.0
    assert torch.allclose(scale, expected_scale, atol=1e-6)

    reconstructed = quantized.to(torch.float32) * scale.repeat_interleave(
        group_size, dim=1
    )
    error = (dense - reconstructed).abs()
    # RTN error is bounded by half a step, i.e. scale / 2 (plus the clamping).
    half_step = scale.repeat_interleave(group_size, dim=1) / 2
    assert bool((error <= half_step * 1.0001).all())


def test_pack_int4_pairs_layout():
    quantized = torch.tensor([[-8, -1, 0, 7, 3, -3]], dtype=torch.int8)
    packed = requant.pack_int4_pairs(quantized)
    # low nibble = even k, stored as q + 8
    assert packed.tolist() == [[(0) | (7 << 4), (8) | (15 << 4), (11) | (5 << 4)]]
    back = kernel_dequant(packed, torch.ones(1, 3) * 1.0, 2)
    assert torch.equal(back, quantized.to(torch.float32))


def test_pack_int4_pairs_refuses_out_of_range_values():
    with pytest.raises(ValueError, match="outside"):
        requant.pack_int4_pairs(torch.tensor([[8, 0]], dtype=torch.int8))


def test_packing_matches_the_quark_checkpoint_loader_byte_for_byte():
    """The layout claim, proved against the loader the sample study validated."""
    packed, scales = synthetic_mxfp4(64, 256, seed=3)
    dense = requant.dequantize_mxfp4(packed, scales)
    quantized, _ = requant.requantize_int4_symmetric(dense, 128)

    ours = requant.pack_int4_pairs(quantized)
    theirs = quark_checkpoint_loader_packing(quantized)
    assert ours.shape == theirs.shape
    assert torch.equal(ours.view(torch.uint8), theirs.view(torch.uint8))


# ------------------------------------------------------- kernel acceptance
@pytest.mark.parametrize(
    "group_size,key",
    [(32, kInt4Static32), (64, kInt4Static64), (128, kInt4Static128)],
)
def test_each_group_size_is_nameable_from_the_command_line(group_size, key):
    """`--quantization-config.moe.weight int4_per_group_<g>` resolves to <g>."""
    from vllm.config.quantization import QUANT_KEY_NAMES

    assert QUANT_KEY_NAMES[f"int4_per_group_{group_size}"] == key
    assert requant.MXFP4_INT4_REQUANT_GROUPS[key] == group_size


@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_three_group_sizes_are_accepted_by_the_wna16_moe_backend(
    monkeypatch, group_size
):
    _force_rocm_platform(monkeypatch)
    backend, experts_cls = select_wna16_moe_backend(
        config=moe_config(),
        weight_key=kInt4Static,
        quant_config=None,
        may_have_zp=False,
        may_have_bias=False,
    )
    assert backend is WNA16MoEBackend.TRITON
    assert experts_cls is TritonWNA16Experts
    assert experts_cls._supports_quant_scheme(kInt4Static, None)

    # ... and the parameters the method creates carry the group size the kernel
    # reads its scales with.
    method = requant.Mxfp4ToInt4W4A16MoEMethod(moe_config(), group_size)
    layer = torch.nn.Module()
    method.create_weights(
        layer,
        num_experts=2,
        hidden_size=HIDDEN,
        intermediate_size_per_partition=INTERMEDIATE,
        params_dtype=torch.bfloat16,
        weight_loader=lambda *a, **k: None,
    )
    assert layer.group_size == group_size
    # Loading still happens in the checkpoint layout (one e8m0 scale per 32
    # columns); the group-sized scale appears at requantization time.
    assert layer.w13_weight.shape == (2, 2 * INTERMEDIATE, HIDDEN // 2)
    assert layer.w13_weight_scale.shape == (2, 2 * INTERMEDIATE, HIDDEN // 32)


@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_linear_wna16_kernel_accepts_the_produced_group_sizes(monkeypatch, group_size):
    _force_rocm_platform(monkeypatch)
    ok, why = TritonW4A16LinearKernel.can_implement(
        MPLinearLayerConfig(
            full_weight_shape=(HIDDEN, INTERMEDIATE),
            partition_weight_shape=(HIDDEN, INTERMEDIATE),
            weight_type=scalar_types.uint4b8,
            act_type=torch.bfloat16,
            group_size=group_size,
            zero_points=False,
        )
    )
    assert ok, why


def test_linear_wna16_kernel_refuses_an_unsupported_group_size(monkeypatch):
    _force_rocm_platform(monkeypatch)
    ok, why = TritonW4A16LinearKernel.can_implement(
        MPLinearLayerConfig(
            full_weight_shape=(HIDDEN, INTERMEDIATE),
            partition_weight_shape=(HIDDEN, INTERMEDIATE),
            weight_type=scalar_types.uint4b8,
            act_type=torch.bfloat16,
            group_size=96,
            zero_points=False,
        )
    )
    assert not ok and "not supported" in str(why)


def test_requant_method_refuses_an_unsupported_group_size(monkeypatch):
    _force_rocm_platform(monkeypatch)
    with pytest.raises(ValueError, match="not one of the supported"):
        requant.Mxfp4ToInt4W4A16MoEMethod(moe_config(), 96)


def test_requant_refuses_a_group_that_does_not_divide_the_shapes(monkeypatch):
    _force_rocm_platform(monkeypatch)
    method = requant.Mxfp4ToInt4W4A16MoEMethod(moe_config(), 128)
    layer = torch.nn.Module()
    with pytest.raises(ValueError, match="multiple of it"):
        method.create_weights(
            layer,
            num_experts=2,
            hidden_size=HIDDEN,
            intermediate_size_per_partition=96,
            params_dtype=torch.bfloat16,
            weight_loader=lambda *a, **k: None,
        )


# ------------------------------------------------------------------ wiring
class _FakeLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def _expert_routing_tables(self):
        return None


def test_process_weights_after_loading_requantizes_in_place(monkeypatch):
    """The method keeps the checkpoint layout for loading, then rewrites it."""
    _force_rocm_platform(monkeypatch)
    built: dict[str, object] = {}

    def fake_make_kernel(**kwargs):
        built.update(kwargs)
        return types.SimpleNamespace(apply=lambda **_: None)

    monkeypatch.setattr(requant, "make_wna16_moe_kernel", fake_make_kernel)

    group_size = 64
    method = requant.Mxfp4ToInt4W4A16MoEMethod(moe_config(), group_size)
    layer = _FakeLayer()
    # The clamp is read from the layer, exactly like Mxfp4MoEMethod does, so
    # both arms of an MXFP4-vs-INT4 comparison clamp identically.
    layer.swiglu_limit = 10.0
    method.create_weights(
        layer,
        num_experts=2,
        hidden_size=HIDDEN,
        intermediate_size_per_partition=INTERMEDIATE,
        params_dtype=torch.bfloat16,
        weight_loader=lambda *a, **k: None,
    )
    assert layer.w13_weight.shape == (2, 2 * INTERMEDIATE, HIDDEN // 2)
    assert layer.w13_weight.dtype == torch.uint8
    assert layer.w13_weight_scale.shape == (2, 2 * INTERMEDIATE, HIDDEN // 32)

    # Fill the parameters with a synthetic MXFP4 expert stack, in place.
    dense_ref = {}
    for name, rows, cols in (
        ("w13", 2 * INTERMEDIATE, HIDDEN),
        ("w2", HIDDEN, INTERMEDIATE),
    ):
        for expert in range(2):
            packed, scales = synthetic_mxfp4(rows, cols, seed=expert + 1)
            getattr(layer, f"{name}_weight").data[expert] = packed
            getattr(layer, f"{name}_weight_scale").data[expert] = scales
            dense_ref[(name, expert)] = requant.dequantize_mxfp4(packed, scales)

    weight_ptr = layer.w13_weight.data_ptr()
    method.process_weights_after_loading(layer)

    # Same storage: the packed int4 output overwrote the packed MXFP4 input.
    assert layer.w13_weight.data_ptr() == weight_ptr
    assert layer.w13_weight.shape == (2, 2 * INTERMEDIATE, HIDDEN // 2)
    assert layer.w13_weight_scale.shape == (2, 2 * INTERMEDIATE, HIDDEN // group_size)
    assert layer.w13_weight_scale.dtype == torch.bfloat16
    assert layer.w2_weight_scale.shape == (2, HIDDEN, INTERMEDIATE // group_size)

    # The bytes now decode as int4, close to the MXFP4 source (cos ~0.99).
    for name, rows, cols in (
        ("w13", 2 * INTERMEDIATE, HIDDEN),
        ("w2", HIDDEN, INTERMEDIATE),
    ):
        scale = getattr(layer, f"{name}_weight_scale").float()
        for expert in range(2):
            got = kernel_dequant(
                getattr(layer, f"{name}_weight").data[expert], scale[expert], group_size
            )
            assert cosine(got, dense_ref[(name, expert)]) > 0.99

    quant_config = built["moe_quant_config"]
    assert quant_config.block_shape == [0, group_size]
    assert float(quant_config.gemm1_clamp_limit) == 10.0
    assert quant_config.w1_scale.shape == (2, 2 * INTERMEDIATE, HIDDEN // group_size)
    assert built["backend"] is WNA16MoEBackend.TRITON


# ------------------------------------------------------------ user dispatch
def _checkpoint_config_args(moe_weight: str | None):
    return QuantizationConfigArgs(
        moe=None if moe_weight is None else {"weight": moe_weight}
    )


def _fake_vllm_config(moe_weight: str | None, expert_dtype: str = "fp4"):
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            quantization_config=_checkpoint_config_args(moe_weight),
            hf_config=types.SimpleNamespace(expert_dtype=expert_dtype),
            hf_text_config=types.SimpleNamespace(num_hidden_layers=61),
        )
    )


@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_checkpoint_config_dispatches_the_requant_method(monkeypatch, group_size):
    """The claim that matters: `--quantization-config.moe.weight` reaches the method."""
    _force_rocm_platform(monkeypatch)
    from unittest.mock import Mock

    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config

    fake = _fake_vllm_config(f"int4_per_group_{group_size}")
    monkeypatch.setattr(
        "vllm.models.deepseek_v41.quant_config.get_current_vllm_config", lambda: fake
    )
    monkeypatch.setattr(requant, "get_current_vllm_config", lambda: fake)

    # The checkpoint's own schema: Quark, MXFP4 experts, as in /srv/models.
    qcfg = DeepseekV4FP8Config.from_config(
        {
            "quant_method": "quark",
            "global_quant_config": {
                "weight": {
                    "dtype": "fp4",
                    "qscheme": "per_group",
                    "group_size": 32,
                }
            },
            "exclude": [],
        }
    )
    layer = Mock(spec=RoutedExperts)
    layer.moe_config = moe_config()
    method = qcfg.get_quant_method(layer, "model.layers.0.ffn.experts")
    assert isinstance(method, requant.Mxfp4ToInt4W4A16MoEMethod)
    assert method.group_size == group_size
    assert type(method) is not Mxfp4MoEMethod


@pytest.mark.parametrize("moe_weight", [None, "mxfp4"])
def test_no_int4_request_leaves_the_checkpoint_method_alone(monkeypatch, moe_weight):
    fake = _fake_vllm_config(moe_weight)
    monkeypatch.setattr(requant, "get_current_vllm_config", lambda: fake)
    assert requant.requested_int4_requant_group() is None
    assert requant.build_mxfp4_int4_requant_moe_method(moe_config()) is None


def test_int4_request_on_fp8_experts_is_refused(monkeypatch):
    """The requantizer needs MXFP4 source bytes; saying otherwise must not pass."""
    monkeypatch.setattr(
        requant,
        "get_current_vllm_config",
        lambda: _fake_vllm_config("int4_per_group_128", expert_dtype="fp8"),
    )
    monkeypatch.setattr(
        "vllm.models.deepseek_v41.quant_config.get_current_vllm_config",
        lambda: _fake_vllm_config("int4_per_group_128", expert_dtype="fp8"),
    )
    from unittest.mock import Mock

    from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config

    qcfg = DeepseekV4FP8Config.from_config(
        {"quant_method": "fp8", "activation_scheme": "dynamic", "fmt": "e4m3"}
    )
    layer = Mock(spec=RoutedExperts)
    layer.moe_config = moe_config()
    with pytest.raises(ValueError, match="MXFP4 experts"):
        qcfg.get_quant_method(layer, "model.layers.0.ffn.experts")


def test_mxfp4_checkpoint_fails_loud_on_an_int4_request_it_cannot_honor(
    monkeypatch,
):
    """A plain MXFP4 checkpoint must not silently keep serving MXFP4."""
    _force_rocm_platform(monkeypatch)
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

    fake = _fake_vllm_config("int4_per_group_128")
    monkeypatch.setattr(requant, "get_current_vllm_config", lambda: fake)
    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: fake)
    with pytest.raises(ValueError, match="not supported by this checkpoint"):
        Mxfp4MoEMethod(moe_config())


# --------------------------------------------------------- negative controls
def _negative_control_fixture():
    packed, scales = synthetic_mxfp4(32, 256, seed=7)
    dense = requant.dequantize_mxfp4(packed, scales)
    quantized, scale = requant.requantize_int4_symmetric(dense, 32)
    good = requant.pack_int4_pairs(quantized)
    return dense, quantized, scale, good


def test_negative_control_witness_is_high():
    """The witness every control is compared against: the nominal layout decodes
    back to the MXFP4 source at the expected fidelity."""
    dense, _, scale, good = _negative_control_fixture()
    assert cosine(kernel_dequant(good, scale, 32), dense) > 0.995


def test_negative_control_unbiased_nibbles_are_detected():
    """Two's-complement nibbles without the +8 bias the kernel undoes."""
    dense, quantized, scale, good = _negative_control_fixture()
    nomininal = cosine(kernel_dequant(good, scale, 32), dense)
    unbiased = (quantized.to(torch.int16) & 0xF).to(torch.uint8)
    packed = (unbiased[..., 0::2] | (unbiased[..., 1::2] << 4)).contiguous()
    assert cosine(kernel_dequant(packed, scale, 32), dense) < nomininal - 0.5


def test_negative_control_swapped_nibbles_are_detected():
    dense, _, scale, good = _negative_control_fixture()
    nomininal = cosine(kernel_dequant(good, scale, 32), dense)
    swapped = ((good & 0x0F) << 4) | (good >> 4)
    assert cosine(kernel_dequant(swapped, scale, 32), dense) < nomininal - 0.5


def test_negative_control_transposed_scales_are_rejected():
    packed, scales = synthetic_mxfp4(64, 256, seed=8)
    with pytest.raises(ValueError, match="e8m0 scale per row"):
        requant.dequantize_mxfp4(packed, scales.T.contiguous())


def test_negative_control_wrong_group_scales_are_rejected():
    """Scales built for g64 but read as g128: refused, never silently broadcast."""
    packed, scales = synthetic_mxfp4(32, 256, seed=9)
    dense = requant.dequantize_mxfp4(packed, scales)
    quantized, scale64 = requant.requantize_int4_symmetric(dense, 64)
    packed_int4 = requant.pack_int4_pairs(quantized)
    assert scale64.shape == (32, 4)
    with pytest.raises((ValueError, RuntimeError)):
        kernel_dequant(packed_int4, scale64, 128)
    # ... and a group that does not divide K is refused outright
    with pytest.raises(ValueError, match="group_size"):
        requant.requantize_int4_symmetric(dense, 96)


def test_negative_control_dropped_sign_bit_is_detected():
    """Magnitudes alone must not decode as the signed value: the sign bit of the
    e2m1 code is load-bearing, and losing it is visible."""
    packed, scales = synthetic_mxfp4(32, 256, seed=10)
    reference = requant.dequantize_mxfp4(packed, scales)
    codes_lo = (packed & 0x0F).to(torch.int16) & 0x7  # sign bit stripped
    codes_hi = ((packed >> 4) & 0x0F).to(torch.int16) & 0x7
    values = torch.empty(32, 256, dtype=torch.bfloat16)
    values[:, 0::2] = requant.e2m1_codes_to_bf16(codes_lo)
    values[:, 1::2] = requant.e2m1_codes_to_bf16(codes_hi)
    unsigned = (
        values.view(32, 8, 32).float() * requant.decode_e8m0(scales)[:, :, None]
    ).reshape(32, 256)
    assert cosine(unsigned, reference) < 0.9


# -------------------------------------------------- real checkpoint tensors
def _load_sample_tensors():
    if SAMPLE_DIR is None:
        pytest.skip("VLLM_MXFP4_SAMPLE_DIR is not set")
    src = Path(SAMPLE_DIR)
    manifest = json.loads((src / "src" / "manifest.json").read_text())
    tensors = {}
    for name, meta in manifest["tensors"].items():
        if not name.endswith(".weight"):
            continue
        base = name[: -len(".weight")]
        rows, packed_cols = meta["shape"]
        weight = torch.frombuffer(
            bytearray((src / "src" / f"{base}.weight.bin").read_bytes()),
            dtype=torch.uint8,
        ).reshape(rows, packed_cols)
        scale_meta = manifest["tensors"][base + ".scale"]
        scale = torch.frombuffer(
            bytearray((src / "src" / f"{base}.scale.bin").read_bytes()),
            dtype=torch.uint8,
        ).reshape(*scale_meta["shape"])
        tensors[base] = (weight, scale)
    return tensors


@pytest.mark.parametrize("group_size,min_cos", [(32, 0.9950), (128, 0.9925)])
def test_real_expert_bytes_requantize_with_the_published_fidelity(group_size, min_cos):
    tensors = _load_sample_tensors()
    for base, (packed, scales) in tensors.items():
        dense = requant.dequantize_mxfp4(packed, scales)
        quantized, scale = requant.requantize_int4_symmetric(dense, group_size)
        packed_int4 = requant.pack_int4_pairs(quantized)
        got = kernel_dequant(packed_int4, scale, group_size)
        value = cosine(got, dense)
        assert value >= min_cos, f"{base} g{group_size}: cos {value:.6f} < {min_cos}"

        # and the packing is the loader's layout on real values too
        theirs = quark_checkpoint_loader_packing(quantized)
        assert torch.equal(packed_int4, theirs.view(torch.uint8))


def test_real_expert_bytes_reject_the_wrong_nibble_order():
    tensors = _load_sample_tensors()
    base, (packed, scales) = next(iter(tensors.items()))
    dense = requant.dequantize_mxfp4(packed, scales)
    quantized, scale = requant.requantize_int4_symmetric(dense, 128)
    good = requant.pack_int4_pairs(quantized)
    swapped = ((good & 0x0F) << 4) | (good >> 4)
    assert cosine(kernel_dequant(good, scale, 128), dense) >= 0.99
    assert cosine(kernel_dequant(swapped, scale, 128), dense) < 0.5
