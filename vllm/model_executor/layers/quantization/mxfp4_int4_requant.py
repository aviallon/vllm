# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load-time MXFP4 -> INT4 (W4A16 RTN) requantization of routed experts.

Some checkpoints ship their routed experts in MXFP4 (``e2m1`` values, one
``e8m0`` scale per 32-element block) and everything else in FP8. Such a
checkpoint cannot be requantized offline without rewriting hundreds of GB of
weights, so an experiment on the INT4 quantization scheme (group size, and later
the kernel that consumes it) must be a *load-time* decision instead: read the
packed MXFP4 bytes, requantize in HBM, and hand the result to the existing INT4
W4A16 kernels.

Selected with the ordinary online-quantization CLI surface::

    --quantization-config.moe.weight int4_per_group_128

which ``DeepseekV4FP8Config`` resolves to :class:`Mxfp4ToInt4W4A16MoEMethod`
for the routed-expert layers. Nothing is written to disk; the requantized
tensors live for the lifetime of the process.

Where it runs: ``process_weights_after_loading``, i.e. after the loader has
filled the packed MXFP4 parameters. ``model_loader.utils`` wraps that call in
``device_loading_context``, so the parameters are on the target device there —
the conversion is HBM-resident and costs one pass over the expert weights.

The output layout is the one the WNA16 kernels read (and the one the Quark
int4 checkpoint loader produces): weights ``uint8 [E, N, K/2]`` with the low
nibble holding the even-index ``k`` in ``q + 8`` (two's complement int4 biased
by 8, which the kernel undoes with ``b_zp_num = 8``), scales
``[E, N, K/group]`` in ``params_dtype``. The packed output is the same size as
the packed MXFP4 input, so the weights are rewritten in place.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch.nn import Module

from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import (
    make_wna16_moe_kernel,
    make_wna16_moe_quant_config,
    select_wna16_moe_backend,
)
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt4Static,
    kInt4Static32,
    kInt4Static64,
    kInt4Static128,
)
from vllm.model_executor.utils import replace_parameter

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import SharedExperts

logger = init_logger(__name__)

#: MXFP4 block: one ``e8m0`` scale per this many elements along the
#: contraction dimension.
MXFP4_BLOCK_SIZE = 32

#: Group sizes this requantizer can produce, keyed by the ``QuantKey`` a user
#: names on the command line. The kernels take the group size as a runtime
#: argument; the key is only how the request is spelled.
MXFP4_INT4_REQUANT_GROUPS: dict[QuantKey, int] = {
    kInt4Static32: 32,
    kInt4Static64: 64,
    kInt4Static128: 128,
}

INT4_MAX = 7
INT4_MIN = -8

#: e2m1 values by 3-bit magnitude; the top bit of a 4-bit code is the sign.
_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E8M0_NAN = 0xFF
#: bfloat16 sign bit as a signed int16 (0x8000 does not fit in int16).
_BF16_SIGN_BIT = -32768
_BF16_HALF = 0x3F00  # 0.5, the only non-zero subnormal e2m1 value.


def e2m1_codes_to_bf16(codes: torch.Tensor) -> torch.Tensor:
    """4-bit e2m1 codes -> ``bfloat16`` values (every e2m1 value is a bf16).

    Built by bit arithmetic rather than a gather: indexing with a ``uint8``
    tensor is a *mask* in PyTorch, so a lookup table would force an ``int64``
    index tensor (8 bytes per element) through the whole weight pass, and the
    ``float4_e2m1fn_x2`` -> float casts are not implemented on CPU. This is
    exact and portable — asserted over all 16 codes in the unit test.

    For magnitude ``m >= 2`` the code is a normal e2m1 with exponent field
    ``126 + (m >> 1)`` and mantissa ``(m & 1) << 6``; ``m == 1`` is the
    subnormal 0.5 and ``m == 0`` is zero.
    """
    codes = codes.to(torch.int16)
    magnitude = codes & 0x7
    bits = ((126 + (magnitude >> 1)) << 7) | ((magnitude & 1) << 6)
    bits = torch.where(magnitude == 1, torch.full_like(bits, _BF16_HALF), bits)
    bits = torch.where(magnitude == 0, torch.zeros_like(bits), bits)
    sign = torch.where(
        (codes & 0x8) != 0,
        torch.full_like(bits, _BF16_SIGN_BIT),
        torch.zeros_like(bits),
    )
    return (bits | sign).to(torch.uint16).view(torch.bfloat16)


def decode_e8m0(scale: torch.Tensor) -> torch.Tensor:
    """``uint8`` e8m0 exponent bytes -> ``float32`` powers of two."""
    if scale.numel() > 0:
        n_bad = int((scale == _E8M0_NAN).sum().item())
        if n_bad:
            raise ValueError(
                f"{n_bad} MXFP4 e8m0 scale bytes are 0xFF (NaN/undefined); the "
                "checkpoint is corrupt and cannot be requantized."
            )
    exponent = scale.to(torch.int32) - 127
    return torch.ldexp(torch.ones_like(exponent, dtype=torch.float32), exponent)


def dequantize_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``uint8 [..., N, K/2]`` + ``uint8 [..., N, K/32]`` -> ``float32 [.., N, K]``.

    The low nibble of a byte is the even-index ``k``, matching the checkpoint
    (``experts.<e>.w1.weight``) and the MXFP4 parameter layout vLLM creates.
    """
    if packed.ndim < 2 or scale.ndim != packed.ndim:
        raise ValueError(
            f"packed {tuple(packed.shape)} and scale {tuple(scale.shape)} must "
            "share rank >= 2"
        )
    cols = packed.shape[-1] * 2
    if cols % MXFP4_BLOCK_SIZE:
        raise ValueError(
            f"{cols} contracted elements is not a multiple of the MXFP4 block "
            f"size {MXFP4_BLOCK_SIZE}"
        )
    expected_scale_shape = (*packed.shape[:-1], cols // MXFP4_BLOCK_SIZE)
    if tuple(scale.shape) != expected_scale_shape:
        raise ValueError(
            f"MXFP4 scales {tuple(scale.shape)} != {expected_scale_shape}: the "
            "checkpoint carries one e8m0 scale per row per 32-element block "
            "(not one per 32x32 block)."
        )

    values = torch.empty(
        (*packed.shape[:-1], cols), dtype=torch.bfloat16, device=packed.device
    )
    values[..., 0::2] = e2m1_codes_to_bf16(packed & 0x0F)
    values[..., 1::2] = e2m1_codes_to_bf16((packed >> 4) & 0x0F)
    values = values.view(
        *packed.shape[:-1], cols // MXFP4_BLOCK_SIZE, MXFP4_BLOCK_SIZE
    ).to(torch.float32)
    values = values * decode_e8m0(scale)[..., None]
    return values.reshape(*packed.shape[:-1], cols)


def pack_int4_pairs(quantized: torch.Tensor) -> torch.Tensor:
    """``int4`` values in ``[-8, 7]``, ``[..., N, K]`` -> ``uint8 [..., N, K/2]``.

    Nibble convention of the WNA16 kernels: low nibble = even ``k``, stored as
    ``q + 8`` (``b_zp_num = 8`` means no zero-point tensor is needed).
    """
    if quantized.shape[-1] % 2:
        raise ValueError(f"last dim {quantized.shape[-1]} is not even")
    if quantized.numel() and (
        int(quantized.min().item()) < INT4_MIN or int(quantized.max().item()) > INT4_MAX
    ):
        raise ValueError("int4 values outside [-8, 7]; symmetric int4 overflowed")
    biased = (quantized.to(torch.int16) + 8).to(torch.uint8)
    return (biased[..., 0::2] | (biased[..., 1::2] << 4)).contiguous()


def requantize_int4_symmetric(
    weight: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """RTN symmetric int4: ``amax/7`` per ``(row, group)``, clamp ``[-8, 7]``.

    Returns ``(int4 values [..., N, K], float32 scales [..., N, K/group])``.
    """
    cols = weight.shape[-1]
    if cols % group_size:
        raise ValueError(f"K={cols} is not divisible by group_size={group_size}")
    grouped = weight.view(*weight.shape[:-1], cols // group_size, group_size)
    amax = grouped.abs().amax(dim=-1)
    scale = torch.where(amax > 0, amax / INT4_MAX, torch.ones_like(amax)).to(
        torch.float32
    )
    quantized = torch.clamp(
        torch.round(grouped / scale[..., None]),
        INT4_MIN,
        INT4_MAX,
    )
    return quantized.reshape(*weight.shape[:-1], cols).to(torch.int8), scale


def requantize_mxfp4_experts_inplace(
    weight: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    scale_dtype: torch.dtype,
) -> torch.Tensor:
    """Rewrite packed MXFP4 expert weights as packed int4, one expert at a time.

    ``weight`` is ``uint8 [E, N, K/2]`` and is overwritten in place (the int4
    packing has exactly the same byte footprint). ``scale`` is ``uint8
    [E, N, K/32]`` and is *not* modified; the returned tensor is the new
    ``scale_dtype`` scale in the WNA16 layout ``[E, N, K/group_size]``.

    One expert at a time bounds the transient to a single expert's dense
    equivalent (e.g. 94 MiB in float32 for a 4608x5120 projection) instead of
    the whole expert stack.
    """
    if weight.dtype != torch.uint8:
        raise ValueError(f"expected packed uint8 weights, got {weight.dtype}")
    num_experts, rows, packed_cols = weight.shape
    contracted = packed_cols * 2
    if contracted % group_size:
        raise ValueError(f"K={contracted} is not divisible by group_size={group_size}")
    out_scale = torch.empty(
        num_experts,
        rows,
        contracted // group_size,
        dtype=scale_dtype,
        device=weight.device,
    )
    for expert in range(num_experts):
        dense = dequantize_mxfp4(weight[expert], scale[expert])
        quantized, expert_scale = requantize_int4_symmetric(dense, group_size)
        weight[expert] = pack_int4_pairs(quantized)
        out_scale[expert] = expert_scale.to(scale_dtype)
        del dense, quantized
    return out_scale


def requested_int4_requant_group() -> int | None:
    """Group size asked for by ``--quantization-config.moe.weight``, if any.

    Returns ``None`` when the user did not request a load-time int4 requant. The
    request is refused when it also sets an activation quant, because this
    requantizer only produces W4A16.
    """
    try:
        vllm_config = get_current_vllm_config()
    except AssertionError:
        # The accessor raises AssertionError when no vllm_config is set yet
        # (config construction, unit tests). Nothing else is swallowed: a real
        # failure here must not silently turn an int4 request into MXFP4.
        return None
    args = getattr(vllm_config.model_config, "quantization_config", None)
    spec = getattr(args, "moe", None)
    weight_key = getattr(spec, "weight", None)
    if weight_key not in MXFP4_INT4_REQUANT_GROUPS:
        return None
    if getattr(spec, "activation", None) is not None:
        raise ValueError(
            "quantization_config.moe.activation must be unset for "
            f"{weight_key}: the MXFP4-to-int4 requantizer produces W4A16 "
            "(16-bit activations) only."
        )
    return MXFP4_INT4_REQUANT_GROUPS[weight_key]


class Mxfp4ToInt4W4A16MoEMethod(FusedMoEMethodBase):
    """Serve an MXFP4 MoE checkpoint as INT4 W4A16, requantized at load.

    The parameters are created and loaded in the *checkpoint* layout (that part
    is delegated to ``Mxfp4MoEMethod``, which owns the MXFP4 parameter shapes
    and the e8m0 scale loader); only ``process_weights_after_loading`` differs:
    it requantizes them in place and installs the WNA16 kernel.

    Note what is deliberately *not* reused: ``Mxfp4MoEMethod.__init__`` selects
    an MXFP4 serving backend, and this method never runs one.
    """

    #: The stored weights are rewritten, so a pre-processed weight cache must
    #: not be fed to this method.
    supports_pre_processed_weights = False

    def __init__(self, moe: FusedMoEConfig, group_size: int):
        super().__init__(moe)
        self.group_size = group_size
        # kInt4Static would also work (the kernels read the group size from the
        # tensor shape), but the explicit key keeps the requested group visible
        # in logs and in the backend-selection diagnostics.
        if group_size not in MXFP4_INT4_REQUANT_GROUPS.values():
            raise ValueError(
                f"group_size={group_size} is not one of the supported int4 "
                f"requantization groups {sorted(MXFP4_INT4_REQUANT_GROUPS.values())}"
            )
        # The kernels take the group size from the tensor shape, so the key
        # handed to them is the free-group int4 one for every group; the
        # group-specific keys only exist to name a request on the CLI.
        self.weight_quant_key: QuantKey = kInt4Static
        self.wna16_backend, self.experts_cls = select_wna16_moe_backend(
            config=moe,
            weight_key=self.weight_quant_key,
            quant_config=None,
            may_have_zp=False,
            may_have_bias=False,
        )

    @property
    def supports_eplb(self) -> bool:
        return False

    def create_weights(  # type: ignore[override]
        self,
        layer: Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        for name, size in (
            ("hidden_size", hidden_size),
            ("intermediate_size_per_partition", intermediate_size_per_partition),
        ):
            if size % self.group_size:
                raise ValueError(
                    f"MXFP4->int4 requantization with group_size={self.group_size} "
                    f"needs {name}={size} to be a multiple of it."
                )
        # Unbound call on purpose: the MXFP4 MoE method *is* the loader for this
        # checkpoint format, so its parameter layout and scale encoding are
        # reused verbatim rather than duplicated here.
        Mxfp4MoEMethod.create_weights(
            cast(Mxfp4MoEMethod, self),  # unbound reuse of the MXFP4 loader
            cast("RoutedExperts", layer),
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )
        # Read back by the WNA16 quant config and by the repacking helpers.
        experts = cast("RoutedExperts", layer)
        experts.group_size = self.group_size  # type: ignore[assignment]
        experts.group_size_div_factor = 1  # type: ignore[assignment]

    def process_weights_after_loading(self, layer: Module) -> None:
        experts = cast("RoutedExperts", layer)
        params_dtype = cast(torch.dtype, experts.params_dtype)
        for name in ("w13", "w2"):
            weight = cast(torch.Tensor, getattr(experts, f"{name}_weight"))
            scale = cast(torch.Tensor, getattr(experts, f"{name}_weight_scale"))
            new_scale = requantize_mxfp4_experts_inplace(
                weight.data,
                scale.data.view(torch.uint8)
                if scale.dtype != torch.uint8
                else scale.data,
                self.group_size,
                params_dtype,
            )
            replace_parameter(experts, f"{name}_weight_scale", new_scale)

        self.moe_quant_config = self.get_fused_moe_quant_config(experts)
        assert self.moe_quant_config is not None
        assert self.experts_cls is not None
        self.moe_kernel = make_wna16_moe_kernel(
            moe_quant_config=self.moe_quant_config,
            moe_config=self.moe,
            experts_cls=self.experts_cls,
            backend=self.wna16_backend,
            routing_tables=experts._expert_routing_tables(),
        )

    def apply(  # type: ignore[override]
        self,
        layer: Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        assert self.moe_kernel is not None
        experts = cast("RoutedExperts", layer)
        # The Triton WNA16 experts return a plain tensor; the union in the
        # modular-kernel signature also covers monolithic implementations.
        return cast(
            torch.Tensor,
            self.moe_kernel.apply(
                hidden_states=x,
                w1=cast(torch.Tensor, experts.w13_weight),
                w2=cast(torch.Tensor, experts.w2_weight),
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=experts.activation,
                global_num_experts=experts.global_num_experts,
                apply_router_weight_on_input=experts.apply_router_weight_on_input,
                expert_map=experts.expert_map,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            ),
        )

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        return make_wna16_moe_quant_config(
            w1_scale=cast(torch.Tensor, layer.w13_weight_scale),
            w2_scale=cast(torch.Tensor, layer.w2_weight_scale),
            group_size=cast(int, layer.group_size),
            num_bits=4,
            # Same expression as Mxfp4MoEMethod's own config, so the MXFP4 and
            # INT4 arms cannot end up with different SwiGLU clamping — the A/B
            # must measure quantization only. A clamp makes the Triton WNA16
            # kernel take its unfused path (triton_moe.py:527).
            gemm1_clamp_limit=getattr(layer, "swiglu_limit", None),
        )


def build_mxfp4_int4_requant_moe_method(
    moe: FusedMoEConfig, group_size: int | None = None
) -> Mxfp4ToInt4W4A16MoEMethod | None:
    """The requant method when the user asked for one, else ``None``.

    Called by a checkpoint config that owns the expert dispatch (e.g.
    ``DeepseekV4FP8Config``), which keeps the rest of the checkpoint — FP8
    attention, Engram, shared expert — on its own quant method.
    """
    resolved = requested_int4_requant_group() if group_size is None else group_size
    if resolved is None:
        return None
    logger.warning_once(
        "Requantizing MXFP4 routed experts to INT4 W4A16 (group_size=%d) at "
        "load time. The conversion is lossy, happens in memory, and is "
        "selected by --quantization-config.moe.weight int4_per_group_%d.",
        resolved,
        resolved,
    )
    return Mxfp4ToInt4W4A16MoEMethod(moe, resolved)


__all__ = [
    "MXFP4_INT4_REQUANT_GROUPS",
    "MXFP4_BLOCK_SIZE",
    "Mxfp4ToInt4W4A16MoEMethod",
    "build_mxfp4_int4_requant_moe_method",
    "decode_e8m0",
    "dequantize_mxfp4",
    "e2m1_codes_to_bf16",
    "pack_int4_pairs",
    "requested_int4_requant_group",
    "requantize_int4_symmetric",
    "requantize_mxfp4_experts_inplace",
]
