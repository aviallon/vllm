# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import logging

import torch

from vllm import _custom_ops as ops
from vllm import envs
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
)
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (  # noqa: E501
    has_triton_scaled_mm_fused_quant_op,
    triton_scaled_mm,
    triton_scaled_mm_fused_quant,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt8DynamicTokenSym,
)
from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
    prepare_int8_scaled_mm_weights,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .base import (
    Int8LinearKernel,
    Int8LinearLayerConfig,
)

logger = logging.getLogger(__name__)


def fused_quant_eligible(
    symmetric: bool,
    i_s: torch.Tensor | None,
    x: object,
    w_q: torch.Tensor,
    i_zp: torch.Tensor | None = None,
) -> bool:
    """Decision table for the fused-quant path (megakernel campaign, pair (a)).

    Everything the fused kernel does not cover keeps the shipped two-kernel
    chain verbatim: pre-quantized input (`as_quantized_activation`), static
    input scale, asymmetric quantization (azp), non-float or non-int8 dtypes.
    """
    return (
        envs.VLLM_SCALED_MM_FUSED_QUANT
        and has_triton_scaled_mm_fused_quant_op()
        and symmetric
        and i_s is None
        and i_zp is None
        and isinstance(x, torch.Tensor)
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and w_q.dtype == torch.int8
    )


class TritonInt8LinearKernel(Int8LinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if current_platform.is_cuda_alike() or current_platform.is_xpu():
            return True, None
        return False, "requires ROCm, CUDA or XPU."

    @classmethod
    def can_implement(cls, c: Int8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def input_quant_key(self) -> QuantKey | None:
        # Same contract as the CUTLASS int8 kernel: dynamic symmetric
        # per-token activations may arrive pre-quantized from a fused producer.
        if self.config.is_static_input_scheme or not self.config.input_symmetric:
            return None
        return kInt8DynamicTokenSym

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        prepare_int8_scaled_mm_weights(layer, self.config, self.layer_param_names)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_q, w_s, i_s, i_zp, azp_adj = self._get_layer_params(layer)

        symmetric = azp_adj is None
        qa = as_quantized_activation(x, self.input_quant_key())
        # Pair (a) of the megakernel campaign: fold the dynamic per-token int8
        # quantization of the activation into the GEMM prologue (bit-exact, see
        # scaled_mm_fused_quant_kernel).  Gated OFF by default; every case the
        # fused path does not cover (pre-quantized input, static scale,
        # asymmetric quant) keeps the shipped two-kernel chain verbatim.
        if qa is None and fused_quant_eligible(symmetric, i_s, x, w_q, i_zp):
            assert isinstance(x, torch.Tensor)
            out, _x_s = triton_scaled_mm_fused_quant(
                x.contiguous(), w_q, scale_b=w_s, out_dtype=x.dtype, bias=bias
            )
            return out

        if qa is not None:
            x_q, x_s, x_zp = qa.data, qa.scale, None
            orig_dtype = qa.orig_dtype
        else:
            assert isinstance(x, torch.Tensor)
            x_q, x_s, x_zp = ops.scaled_int8_quant(
                x.contiguous(), i_s, i_zp, symmetric=symmetric
            )
            orig_dtype = x.dtype

        # A static per-tensor azp is already folded into azp_adj.
        azp = x_zp if i_zp is None else None
        return torch.ops.vllm.int8_scaled_mm_func(
            x_q, w_q, x_s, w_s, orig_dtype, bias, azp_adj, azp
        )


def _int8_scaled_mm_func(
    qx: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
    azp_adj: torch.Tensor | None = None,
    azp: torch.Tensor | None = None,
) -> torch.Tensor:
    return triton_scaled_mm(
        qx,
        weight,
        scale_a=x_scale,
        scale_b=weight_scale,
        out_dtype=output_dtype,
        bias=bias,
        azp_adj=azp_adj,
        azp=azp,
    )


def _int8_scaled_mm_fake(
    qx: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    output_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
    azp_adj: torch.Tensor | None = None,
    azp: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty(
        (qx.size(0), weight.size(1)), dtype=output_dtype, device=qx.device
    )


direct_register_custom_op(
    "int8_scaled_mm_func",
    _int8_scaled_mm_func,
    fake_impl=_int8_scaled_mm_fake,
)
