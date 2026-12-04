# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
from torch.nn.parameter import Parameter

import vllm._custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.linear import (
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)


@PluggableLayer.register("gate_linear")
class GateLinear(ReplicatedLinear):
    """MoE gate linear layer with multi-tier GEMM dispatch:

    1. cuteDSL ll_bf16_gemm (SM90+, M<=16, bf16 in, fp32 out,
       K divisible by 8)
    2. fp32 specialized kernel (SM90+ or gfx950, bf16/fp32 in, fp32 out,
       M<=32, model-specific shapes)
    3. bf16x3 CuteDSL kernel (SM100, bf16 in, fp32 weight)
    4. ROCm bf16x3 router GEMM (gfx950, bf16 in, fp32 weight, fp32 out,
       M>=2048)
    4b. ROCm low-M fp32 router GEMV (gfx90a/gfx950, bf16 in, fp32 weight copy
       built at load time, fp32 out, M<=8, tuned shapes)
    5. cuBLAS bf16×bf16→fp32 (SM90+ + bf16 weight + fp32 out_dtype)
    6. F.linear via ReplicatedLinear (ultimate fallback)

    The ``out_dtype`` attribute is mutable and can be set after init
    (e.g. when the required dtype depends on the expert quantization
    method which is only known later).

    A ``quant_config`` that actually quantizes the gate disables every
    specialized tier, leaving plain ``ReplicatedLinear`` behavior.
    """

    # (hidden_size, num_experts) pairs with an instantiated fp32 kernel:
    #   (3072, 256) -> MiniMax-M2/M2.5,  (6144, 128) -> MiniMax-M3
    FP32_SUPPORTED_SHAPES = {(3072, 256), (6144, 128)}
    FP32_MAX_TOKENS = 32
    # Largest batch for which tier 1 beats the cuBLAS epilogue. Subclasses
    # whose router shape stays ahead further up the range may raise it.
    LL_BF16_MAX_TOKENS = 16
    # Tier 4b is the decode regime only. Each program of the GEMV reads one
    # whole weight row, so past 8 tokens the weight is re-read cdiv(M, 8)
    # times while tier 5's GEMM still reads it once.
    ROCM_FP32_GEMV_MAX_TOKENS = 8

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        out_dtype: torch.dtype | None = None,
        params_dtype: torch.dtype | None = None,
        force_fp32_compute: bool = False,
        skip_bias_add: bool = False,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        return_bias: bool = True,
    ):
        is_hopper = current_platform.is_device_capability((9, 0))
        is_blackwell = current_platform.is_device_capability_family(100)
        is_gfx950 = False
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx950

            is_gfx950 = on_gfx950()
        is_rocm_fp32_shape = False
        if is_gfx950:
            from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (  # noqa: E501
                ROCM_FP32_ROUTER_GEMM_SUPPORTED_SHAPES,
            )

            is_rocm_fp32_shape = (
                input_size,
                output_size,
            ) in ROCM_FP32_ROUTER_GEMM_SUPPORTED_SHAPES
        can_use_specialized_kernels = (
            current_platform.is_cuda() and (is_hopper or is_blackwell) and not bias
        )

        # If fp32 compute is required and no specialized kernel is available,
        # store weights in fp32 so the fallback linear path computes in fp32.
        if force_fp32_compute and not can_use_specialized_kernels:
            params_dtype = torch.float32

        super().__init__(
            input_size,
            output_size,
            bias=bias,
            skip_bias_add=skip_bias_add,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
            return_bias=return_bias,
        )
        self.out_dtype = out_dtype

        # A quantized gate exposes no plain ``weight``, so every specialized
        # tier below is disabled and forward falls back to ReplicatedLinear.
        self.is_unquantized = isinstance(self.quant_method, UnquantizedLinearMethod)
        can_use_specialized_kernels &= self.is_unquantized

        self.allow_specialized_router_gemm = can_use_specialized_kernels

        # fp32 specialized kernel eligibility (exact dims, fp32 weight)
        self.allow_fp32_router_gemm = (
            self.is_unquantized
            and not bias
            and self.weight.dtype == torch.float32
            and (
                (
                    current_platform.is_cuda()
                    and (is_hopper or is_blackwell)
                    and (input_size, output_size) in self.FP32_SUPPORTED_SHAPES
                )
                or (is_gfx950 and is_rocm_fp32_shape)
            )
        )
        self.allow_bf16x3_router_gemm = (
            self.is_unquantized
            and not bias
            and self.weight.dtype == torch.float32
            and current_platform.is_cuda()
            and is_blackwell
            and input_size % 8 == 0
        )

        # Fused bf16 x bf16 -> fp32 GEMM eligibility. torch.mm's out_dtype
        # epilogue folds the fp32 cast into the GEMM, removing the standalone
        # bf16->fp32 copy kernel that otherwise runs before grouped_topk. This is
        # the plain cuBLAS (CUDA) / hipBLASLt (ROCm) out_dtype epilogue, so it
        # applies on any CUDA-alike device (no bias, since torch.mm has no bias
        # term). The specialized-kernel gate above excludes family-120 Blackwell
        # (GB10 / DGX Spark), which this tier still covers. See #49921.
        self._router_gemm_no_bias = self.is_unquantized and not bias
        self._router_gemm_cublas_capable = (
            current_platform.is_cuda() or current_platform.is_rocm()
        ) and self._router_gemm_no_bias
        self.allow_cublas_router_gemm = (
            self._router_gemm_cublas_capable
            and self.weight.dtype == torch.bfloat16
            and self.out_dtype == torch.float32
        )

        # Tier 4b: ROCm low-M fp32 router GEMV for a bf16 router weight. The
        # kernel takes an fp32 weight and no CDNA4 primitive is involved, so
        # what gates it is the arch and the tuned shape list, not the algebra.
        from vllm.model_executor.layers.fused_moe.router import (
            rocm_fp32_router_gemm,
        )

        self._rocm_fp32_gemv_weight_eligible = (
            self._router_gemm_no_bias
            and self.weight.dtype == torch.bfloat16
            and (input_size, output_size)
            in rocm_fp32_router_gemm.ROCM_FP32_ROUTER_GEMM_SUPPORTED_SHAPES
            and rocm_fp32_router_gemm.platform_supported()
        )
        self.allow_rocm_fp32_gemv_router_gemm = (
            self._rocm_fp32_gemv_weight_eligible and self.out_dtype == torch.float32
        )
        # Built by process_weights_after_loading, not lazily in forward().
        self.register_buffer("_rocm_fp32_gemm_weight", None, persistent=False)
        if self._rocm_fp32_gemv_weight_eligible:
            logger.info_once("Enabled ROCm FP32 router GEMV for bf16 router weights.")

        # ROCm bf16x3 router GEMM eligibility. out_dtype may still be None here
        # and is folded in by set_out_dtype; the split itself is only built
        # once the tier is known to be on (see _GateLinearMethod).
        from vllm.model_executor.layers.fused_moe.router import (
            bf16x3_router_gemm_rocm,
        )

        self._rocm_bf16x3_weight_eligible = (
            self._router_gemm_no_bias
            and self.weight.dtype == torch.float32
            and bf16x3_router_gemm_rocm.platform_supported()
        )
        self.allow_rocm_bf16x3_router_gemm = (
            self._rocm_bf16x3_weight_eligible and self.out_dtype == torch.float32
        )
        # Filled in by process_weights_after_loading. Not persistent: it is
        # derived from `weight` rather than loaded from a checkpoint.
        self.register_buffer("_bf16x3_weight", None, persistent=False)
        if self._rocm_bf16x3_weight_eligible or self._rocm_fp32_gemv_weight_eligible:
            # Safe to swap after create_weights() because
            # UnquantizedLinearMethod holds no per-layer state. Asserted
            # because the swap would silently drop quantization if a
            # quant_config were ever plumbed into this layer.
            assert isinstance(self.quant_method, UnquantizedLinearMethod)
            self.quant_method = _GateLinearMethod()
        if self._rocm_bf16x3_weight_eligible:
            logger.info_once("Enabled ROCm BF16x3 router GEMM.")

        # cuteDSL ll_bf16_gemm eligibility. Any dims supported, but SM90+ required bc:
        # 1. PDL support. Both dot-product and split-K kernels.
        # 2. Thread Block Clusters. Split-K kernel for cross-CTA reduction.
        self.allow_ll_bf16_gemm = False
        if can_use_specialized_kernels:
            from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
                is_available,
            )

            self.allow_ll_bf16_gemm = (
                self.weight.dtype == torch.bfloat16
                and self.out_dtype == torch.float32
                and is_available()
            )

    def set_out_dtype(self, out_dtype: torch.dtype) -> None:
        """Set output dtype for the router logits after init.

        Useful when the required dtype depends on the expert quantization
        method which is only known after the gate is constructed.
        """
        if self.out_dtype is not None:
            raise ValueError("out_dtype has already been set")
        self.out_dtype = out_dtype

        if (
            not self.allow_cublas_router_gemm
            and self._router_gemm_cublas_capable
            and out_dtype == torch.float32
        ):
            self.allow_cublas_router_gemm = self.weight.dtype == torch.bfloat16

        # out_dtype may start as None -> recompute eligibility here
        self.allow_rocm_bf16x3_router_gemm = (
            self._rocm_bf16x3_weight_eligible and out_dtype == torch.float32
        )
        self.allow_rocm_fp32_gemv_router_gemm = (
            self._rocm_fp32_gemv_weight_eligible and out_dtype == torch.float32
        )

        if self.allow_specialized_router_gemm:
            from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
                is_available,
            )

            self.allow_ll_bf16_gemm = (
                self.weight.dtype == torch.bfloat16
                and out_dtype == torch.float32
                and is_available()
            )

    def _return(
        self, output: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        return output if not self.return_bias else (output, None)

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        # Tier 1: cuteDSL ll_bf16_gemm (SM90+, any dims)
        if (
            self.allow_ll_bf16_gemm
            and x.shape[0] <= self.LL_BF16_MAX_TOKENS
            and x.dtype == torch.bfloat16
        ):
            from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
                ll_bf16_gemm,
            )

            output = ll_bf16_gemm(x, self.weight)
            return self._return(output)

        # Tier 4: ROCm bf16x3 router GEMM. Checked before tier 2 because both
        # tiers claim the same gfx950 shapes and tier 2 returns
        # unconditionally; the custom op below picks between them on the
        # runtime num_tokens.
        if self.allow_rocm_bf16x3_router_gemm and x.dtype == torch.bfloat16:
            if self._bf16x3_weight is None:
                logger.warning_once(
                    "ROCm BF16x3 router GEMM is enabled for %s but its weight "
                    "split is missing; falling back to fp32.",
                    self.prefix,
                )
            else:
                output = torch.ops.vllm.rocm_bf16x3_router_gemm_dispatch(
                    x, self.weight, self._bf16x3_weight
                )
                return self._return(output)

        # Tier 2: fp32 specialized kernel (model-specific shapes, M<=32)
        # Dispatch is wrapped in a custom op so that torch.compile/CUDA-graph
        # capture does not freeze the runtime num_tokens branch.
        if self.allow_fp32_router_gemm and x.dtype in (
            torch.float32,
            torch.bfloat16,
        ):
            output = torch.ops.vllm.fp32_router_gemm_dispatch(
                x, self.weight, self.allow_bf16x3_router_gemm
            )
            return self._return(output)

        # Tier 3: bf16x3 CuteDSL kernel for fp32 router weights
        if self.allow_bf16x3_router_gemm and x.dtype == torch.bfloat16:
            from vllm.model_executor.layers.fused_moe.router.bf16x3_router_gemm_cutedsl import (  # noqa: E501
                bf16x3_router_gemm,
            )

            output = bf16x3_router_gemm(x, self.weight)
            return self._return(output)

        # Tier 4b: ROCm low-M fp32 router GEMV. Ahead of tier 5 because tier 5
        # returns unconditionally, and its hipBLASLt GEMM is what a decode step
        # pays for. The runtime num_tokens branch lives in a custom op so
        # torch.compile cannot freeze it.
        if self.allow_rocm_fp32_gemv_router_gemm and x.dtype == torch.bfloat16:
            if self._rocm_fp32_gemm_weight is None:
                logger.warning_once(
                    "ROCm FP32 router GEMV is enabled for %s but its fp32 "
                    "weight copy is missing; falling back to the fused mm.",
                    self.prefix,
                )
            else:
                output = torch.ops.vllm.rocm_fp32_gemv_router_dispatch(
                    x, self.weight, self._rocm_fp32_gemm_weight
                )
                return self._return(output)

        # Tier 5: cuBLAS bf16→fp32
        if self.allow_cublas_router_gemm and x.dtype == torch.bfloat16:
            output = _bf16_mm_fp32(x, self.weight)
            return self._return(output)

        # Tier 6: F.linear (ReplicatedLinear)
        if (
            self.out_dtype is not None
            and self.is_unquantized
            and x.dtype != self.weight.dtype
        ):
            x = x.to(self.weight.dtype)
        base_output = super().forward(x)
        output_bias: Parameter | None = None
        if isinstance(base_output, tuple):
            output, output_bias = base_output
        else:
            output = base_output
        if self.out_dtype is not None and output.dtype != self.out_dtype:
            output = output.to(self.out_dtype)
        return output if not self.return_bias else (output, output_bias)


class _GateLinearMethod(UnquantizedLinearMethod):
    """UnquantizedLinearMethod plus the ROCm bf16x3 weight split.

    Building the split here rather than lazily in forward() charges it to the
    weights memory pool ahead of KV cache profiling, and rebuilds it on weight
    reload. The latter matters because an in-place ``param.data.copy_()``
    leaves both ``data_ptr()`` and ``_version`` untouched, so a stale split
    cannot be detected from inside forward().

    ``allow_rocm_bf16x3_router_gemm`` is final by the time this runs: the only
    caller of ``set_out_dtype`` does so during model construction.
    """

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # The base CPU branch may delete layer.weight, so it must run first;
        # nothing breaks today only because platform_supported() is False on
        # CPU.
        super().process_weights_after_loading(layer)
        if layer.allow_rocm_bf16x3_router_gemm:
            try:
                from vllm.model_executor.layers.fused_moe.router import (
                    bf16x3_router_gemm_rocm,
                )

                layer._bf16x3_weight = bf16x3_router_gemm_rocm.split_bf16x3(
                    layer.weight
                )
            except ValueError as exc:
                layer.allow_rocm_bf16x3_router_gemm = False
                logger.warning_once(
                    "Disabling ROCm BF16x3 router GEMM for %s: %s",
                    layer.prefix,
                    exc,
                )

        # Tier 4b's kernel accumulates in fp32 and its weight load converts
        # nothing, so the bf16 router weight is upcast here, once, instead of
        # per step. bf16 -> fp32 is exact, so no value changes. Cost: twice the
        # router weight per layer, replicated on every rank.
        if layer.allow_rocm_fp32_gemv_router_gemm:
            layer._rocm_fp32_gemm_weight = (
                layer.weight.detach().to(torch.float32).contiguous()
            )


_FP32_ROUTER_GEMM_MAX_TOKENS = GateLinear.FP32_MAX_TOKENS


def _bf16_mm_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """bf16 x bf16 -> fp32 in one GEMM, the epilogue tier 5 relies on.

    CUDA/HIP only: ``aten::mm.dtype`` has no CPU kernel.
    """
    return torch.mm(x, weight.T, out_dtype=torch.float32)


def rocm_fp32_gemv_router_dispatch_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    gemm_weight: torch.Tensor,
) -> torch.Tensor:
    """Run the low-M fp32 router GEMV, or hand back to the fused mm.

    ``gemm_weight`` is the fp32 copy of ``weight`` built at load time. This has
    to be a custom op because our torch.compile integration drops all Dynamo
    guards, so a plain Python branch on num_tokens would be frozen at first
    trace and a grown batch would keep the kernel past its 32-token cap.
    """
    from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (  # noqa: E501
        can_use_rocm_fp32_router_gemm,
        rocm_fp32_router_gemm,
    )

    x = x.contiguous()
    if x.shape[0] <= GateLinear.ROCM_FP32_GEMV_MAX_TOKENS and (
        can_use_rocm_fp32_router_gemm(x, gemm_weight)
    ):
        return rocm_fp32_router_gemm(x, gemm_weight)
    return _bf16_mm_fp32(x, weight)


def rocm_fp32_gemv_router_dispatch_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    gemm_weight: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)


direct_register_custom_op(
    op_name="rocm_fp32_gemv_router_dispatch",
    op_func=rocm_fp32_gemv_router_dispatch_impl,
    fake_impl=rocm_fp32_gemv_router_dispatch_fake,
)


def rocm_bf16x3_router_gemm_dispatch_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_split: torch.Tensor,
) -> torch.Tensor:
    """Run the ROCm bf16x3 router GEMM, or fall back for small batches.

    This must be a custom op because our torch.compile integration does not
    support runtime dispatching on num_tokens: models carrying fp32 router
    weights (MiniMax-M2, HunYuan-V3) call the gate from
    ``@support_torch_compile`` model code and vLLM drops all Dynamo guards, so
    a plain Python branch on ``x.shape[0]`` would be frozen at first trace.
    """
    from vllm.model_executor.layers.fused_moe.router import (
        bf16x3_router_gemm_rocm,
    )

    if bf16x3_router_gemm_rocm.is_supported(x, weight):
        return bf16x3_router_gemm_rocm.bf16x3_router_gemm(x, weight_split)
    # Below MIN_TOKENS, hand back to the low-M gfx950 kernel this tier is
    # checked ahead of.
    if x.shape[0] <= _FP32_ROUTER_GEMM_MAX_TOKENS:
        from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (  # noqa: E501
            can_use_rocm_fp32_router_gemm,
            rocm_fp32_router_gemm,
        )

        x = x.contiguous()
        if can_use_rocm_fp32_router_gemm(x, weight):
            return rocm_fp32_router_gemm(x, weight)
    return torch.nn.functional.linear(x.float(), weight)


def rocm_bf16x3_router_gemm_dispatch_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_split: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)


direct_register_custom_op(
    op_name="rocm_bf16x3_router_gemm_dispatch",
    op_func=rocm_bf16x3_router_gemm_dispatch_impl,
    fake_impl=rocm_bf16x3_router_gemm_dispatch_fake,
)


def fp32_router_gemm_dispatch_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    allow_bf16x3_router_gemm: bool,
) -> torch.Tensor:
    """Dynamically run fp32 specialized gemm if num_tokens <= FP32_MAX_TOKENS,
    otherwise optionally run the experimental BF16x3 kernel for medium/large
    SM100 router batches, then fall back to F.linear.
    This must be wrapped in a custom op because our torch.compile integration
    does not support runtime dispatching on num_tokens.
    """
    if x.shape[0] <= _FP32_ROUTER_GEMM_MAX_TOKENS:
        if current_platform.is_rocm():
            from vllm.model_executor.layers.fused_moe.router.rocm_fp32_router_gemm import (  # noqa: E501
                can_use_rocm_fp32_router_gemm,
                rocm_fp32_router_gemm,
            )

            x = x.contiguous()
            if can_use_rocm_fp32_router_gemm(x, weight):
                return rocm_fp32_router_gemm(x, weight)
            return torch.nn.functional.linear(x.float(), weight)
        return ops.fp32_router_gemm(x, weight)

    if allow_bf16x3_router_gemm and x.dtype == torch.bfloat16:
        from vllm.model_executor.layers.fused_moe.router.bf16x3_router_gemm_cutedsl import (  # noqa: E501
            _bf16x3_router_gemm,
        )

        return _bf16x3_router_gemm(x, weight)

    return torch.nn.functional.linear(x.float(), weight)


def fp32_router_gemm_dispatch_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    allow_bf16x3_router_gemm: bool,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)


direct_register_custom_op(
    op_name="fp32_router_gemm_dispatch",
    op_func=fp32_router_gemm_dispatch_impl,
    fake_impl=fp32_router_gemm_dispatch_fake,
)
