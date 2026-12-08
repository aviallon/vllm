# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from enum import Enum

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config.kernel import MoEBackend
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
    FusedMoEQuantDesc,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)


class W4A8Int8MoeBackend(Enum):
    CPU_INT4 = "CPU_INT4"
    GFX90A_HIP = "GFX90A_HIP"


def _get_priority_backends(
    moe_config: FusedMoEConfig,
) -> list[W4A8Int8MoeBackend]:
    """Get available backends in priority order based on platform and config.

    CPU INT4 (KleidiAI) on Arm CPUs; the hardware-verified standalone HIP
    kernel (w4a8-moe-gfx90a campaign) on gfx90a/MI210. The HIP backend serves
    M <= 8 tokens; larger batches are routed to the Triton W4A16 path inside
    the experts class (same packed checkpoint).
    """
    if current_platform.is_cpu():
        return [W4A8Int8MoeBackend.CPU_INT4]
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx90a

        if on_gfx90a():
            return [W4A8Int8MoeBackend.GFX90A_HIP]
    return []


def probe_w4a8_int8_backend() -> W4A8Int8MoeBackend | None:
    """Platform-only probe: the first backend this platform offers, or None.

    Used by the CT method to decide the weight-scale dtype BEFORE building
    the QuantKey that the real selection consumes (the gfx90a kernel contract
    is fp32 group scales; the Kleidi path uses bf16 groupwise).
    """
    available = _get_priority_backends(None)
    return available[0] if available else None


def backend_to_kernel_cls(
    backend: W4A8Int8MoeBackend,
) -> list[type[mk.FusedMoEExperts]]:
    """Map W4A8Int8MoeBackend to kernel class."""
    if backend == W4A8Int8MoeBackend.CPU_INT4:
        from vllm.model_executor.layers.fused_moe.experts.cpu_int4_moe import (
            CPUExpertsInt4,
        )

        return [CPUExpertsInt4]
    elif backend == W4A8Int8MoeBackend.GFX90A_HIP:
        from vllm.model_executor.layers.fused_moe.experts.w4a8_hip_gfx90a_moe import (
            Gfx90aW4A8Int8Experts,
        )

        return [Gfx90aW4A8Int8Experts]

    else:
        raise ValueError(f"Unknown W4A8 Int8 MoE backend: {backend.value}")


def map_w4a8_int8_backend(runner_backend: MoEBackend) -> W4A8Int8MoeBackend:
    """Map user's MoEBackend to W4A8Int8MoeBackend."""
    mapping = {
        "cpu": W4A8Int8MoeBackend.CPU_INT4,
    }
    if backend := mapping.get(runner_backend):
        return backend
    raise ValueError(
        f"moe_backend='{runner_backend}' is not supported for W4A8 Int8 MoE. "
        f"Expected one of {list(mapping.keys())}."
    )


def select_w4a8_int8_moe_backend(
    config: FusedMoEConfig,
    weight_key: QuantKey | None,
    activation_key: QuantKey | None,
) -> tuple[W4A8Int8MoeBackend, type[mk.FusedMoEExperts]]:
    """Select the primary W4A8 Int8 MoE backend.

    Args:
        config: MoE configuration
        weight_key: Weight quantization key (should be one of kInt4W4A8Static*)
        activation_key: Activation quantization key (currently unused for W4A8)

    Returns:
        Tuple of (backend, kernel_class)

    """
    AVAILABLE_BACKENDS = _get_priority_backends(config)

    if not AVAILABLE_BACKENDS:
        raise NotImplementedError(
            "W4A8 Int8 MoE is only supported on CPU (KleidiAI) and "
            "gfx90a/MI210 (standalone HIP kernel) platforms"
        )

    activation_format = (
        mk.FusedMoEActivationFormat.BatchedExperts
        if config.moe_parallel_config.use_batched_activation_format
        else mk.FusedMoEActivationFormat.Standard
    )

    def _make_log_backend(backend: W4A8Int8MoeBackend) -> str:
        available_backend_strs = [b.value for b in AVAILABLE_BACKENDS]
        return (
            f"Using {backend.value} W4A8 Int8 MoE backend out "
            f"of potential backends: {available_backend_strs}."
        )

    def _make_log_unsupported(backend: W4A8Int8MoeBackend, reason: str | None) -> str:
        if reason:
            return (
                f"W4A8 Int8 MoE backend {backend.value} does not support the "
                f"deployment configuration since {reason}."
            )
        else:
            return (
                f"W4A8 Int8 MoE backend '{backend.value}' does not support the "
                "deployment configuration."
            )

    def _return_or_raise(
        backend: W4A8Int8MoeBackend,
    ) -> tuple[W4A8Int8MoeBackend, type[mk.FusedMoEExperts]]:
        reason = None
        for k_cls in backend_to_kernel_cls(backend):
            supported, reason = k_cls.is_supported_config(
                k_cls, config, weight_key, activation_key, activation_format
            )
            if supported:
                logger.info_once(_make_log_backend(backend))
                return backend, k_cls
        raise ValueError(_make_log_unsupported(backend, reason))

    # Handle explicit moe_backend from user.
    runner_backend = config.moe_backend
    if runner_backend != "auto":
        requested_backend = map_w4a8_int8_backend(runner_backend)
        return _return_or_raise(requested_backend)

    # Select kernels in order of backend.
    for backend in AVAILABLE_BACKENDS:
        for k_cls in backend_to_kernel_cls(backend):
            supported, reason = k_cls.is_supported_config(
                k_cls,
                config,
                weight_key,
                activation_key,
                activation_format,
            )
            if supported:
                logger.info_once(_make_log_backend(backend))
                return backend, k_cls
            else:
                logger.debug_once(_make_log_unsupported(backend, reason))

    raise NotImplementedError(
        "No W4A8 Int8 MoE backend supports the deployment configuration."
    )


def make_w4a8_int8_moe_quant_config(
    block_shape: tuple[int, int] | None = None,
) -> FusedMoEQuantConfig:
    """Create FusedMoEQuantConfig for W4A8 Int8 MoE.

    Args:
        block_shape: Quantization block shape (row, col).
                    For channel-wise: (-1, 1) or None
                    For group-wise: (1, group_size)

    Returns:
        FusedMoEQuantConfig with appropriate settings for W4A8 Int8

    """
    # W4A8 Int8 uses static weight quantization, dynamic activation quantization
    # Weights are 4-bit (stored as int8, packed to uint8),
    # activations are dynamically quantized to 8-bit in kernel

    group_shape = GroupShape(*block_shape) if block_shape is not None else None

    return FusedMoEQuantConfig(
        # Activations: unquantized (FP/BF16), dynamically quantized in kernel
        _a1=FusedMoEQuantDesc(shape=group_shape),
        _a2=FusedMoEQuantDesc(shape=group_shape),
        # Weights: INT8 (4-bit values), pre-packed with scales
        # dtype=None means already quantized/packed
        _w1=FusedMoEQuantDesc(dtype=None, shape=group_shape),
        _w2=FusedMoEQuantDesc(dtype=None, shape=group_shape),
    )


def pack_int4_weights_for_kleidi(
    int4_as_int8: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None,
    in_features: int,
    out_features: int,
    group_size: int,
) -> torch.Tensor:
    """Pack INT4 weights (stored as int8 in [-8,7]) to KleidiAI format.

    Args:
        int4_as_int8: [out, in] int8 tensor with values in [-8, 7]
        scales: [out, in//group_size] or [out, 1] for channel-wise
        bias: [out] optional bias
        in_features: Input dimension
        out_features: Output dimension
        group_size: Quantization group size (-1 for channel-wise)

    Returns:
        Packed weight tensor in KleidiAI format

    """
    # Shift to unsigned nibble [0, 15]
    tmp = int4_as_int8.add(8)
    # Pack pairs along input dimension
    uint8_nibbles = ((tmp[:, 1::2] << 4) | tmp[:, ::2]).to(torch.uint8)

    # Determine scale dtype based on group_size
    # KleidiAI groupwise kernels accept bfloat16 scales
    # KleidiAI channelwise kernels accept float32 scales
    scale_dtype = torch.float32 if group_size == -1 else torch.bfloat16
    scales_typed = scales.to(scale_dtype)
    bias_typed = None if bias is None else bias.to(torch.float32)

    # Pack using KleidiAI op
    actual_group_size = in_features if group_size == -1 else group_size
    return torch.ops.aten._dyn_quant_pack_4bit_weight(
        uint8_nibbles,
        scales_typed,
        bias_typed,
        actual_group_size,
        in_features,
        out_features,
    )


def convert_to_w4a8_int8_moe_format(
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    group_size: int,
    w13_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Pack INT4 MoE weights to KleidiAI format.

    This function packs the INT4 weights (stored as int8 values) into
    the format expected by the KleidiAI dynamic_4bit_int_moe kernel.

    Args:
        w13_weight: [E, 2*IN, H] int8 tensor (int4 values in [-8,7])
        w2_weight: [E, H, IN] int8 tensor (int4 values in [-8,7])
        w13_weight_scale: [E, 2*IN, H/g or 1] scale tensor
        w2_weight_scale: [E, H, IN/g or 1] scale tensor
        group_size: Quantization group size (-1 for channel-wise)
        w13_bias: Optional [E, 2*IN] bias tensor
        w2_bias: Optional [E, H] bias tensor

    Returns:
        Tuple of (w13_packed, w2_packed) tensors

    """
    # Derive dimensions from tensor shapes
    E = w13_weight.shape[0]  # num_experts
    w13_out_features = w13_weight.shape[1]  # 2 * intermediate_size
    H = w13_weight.shape[2]  # w13_in_features (hidden_size)
    IN = w2_weight.shape[2]  # w2_in_features (intermediate_size)
    w2_out_features = w2_weight.shape[1]  # Should equal H

    # Pack per expert
    w13_packed_list = []
    w2_packed_list = []

    for e in range(E):
        w13_packed_list.append(
            pack_int4_weights_for_kleidi(
                w13_weight[e],  # [2I, H]
                w13_weight_scale[e],  # [2I, H/g or 1]
                w13_bias[e] if w13_bias is not None else None,  # [2I]
                H,
                w13_out_features,
                group_size,
            )
        )
        w2_packed_list.append(
            pack_int4_weights_for_kleidi(
                w2_weight[e],  # [H, IN]
                w2_weight_scale[e],  # [H, IN/g or 1]
                w2_bias[e] if w2_bias is not None else None,  # [H]
                IN,
                w2_out_features,  # in_features=IN, out_features=H
                group_size,
            )
        )

    # Stack all experts
    w13_packed = torch.stack(w13_packed_list, dim=0)
    w2_packed = torch.stack(w2_packed_list, dim=0)
    empty = torch.empty(0)

    return w13_packed, w2_packed, empty, empty, empty, empty


# The two int4 nibble conventions in play, and why they are NOT interchangeable.
# Both pack two codes per byte ALONG K (low nibble = even k, byte =
# code(k) | code(k+1) << 4); they differ ONLY in the nibble value for a code:
#
#   "w4a16_offset" (Triton W4A16 / GPTQ):  nibble = code + 8,
#       decoded by the W4A16 kernel as (nib - 8)  (fused_moe.py:274, b_zp_num=8).
#   "kernel" (the campaign HIP kernel, vendored moe_w4a8.hip @ bdc00f0):
#       nibble = code if code >= 0 else code + 16   (quant_weight_row,
#       moe_w4a8.hip:1934; the ±7 clamp at :1932 keeps -8 out of the nibble
#       space), decoded by moe_dq4 as (nib ^ 8) - 8   (moe_w4a8.hip:179).
#
# The two nibble values are XOR-8 apart (kernel_nib == w4a16_nib ^ 8 for every
# code), so ONE packed buffer cannot serve both decode logics: a byte that
# (nib - 8) reads as code c, (nib ^ 8) - 8 reads as something else (e.g. the
# W4A16 bytes for code 0 are read by the kernel as -8). The HIP path MUST be
# given the "kernel" convention; the Triton W4A16 path the "w4a16_offset" one.
# Ground truth is the vendored source text, not a mirror of either convention
# (see tests/quantization/test_w4a8_int8_gfx90a_seam.py).
W4A16_OFFSET_CONVENTION = "w4a16_offset"
KERNEL_CONVENTION = "kernel"


def _pack_int4_rows_to_uint8(
    rows: torch.Tensor, convention: str = W4A16_OFFSET_CONVENTION
) -> torch.Tensor:
    """Pack int4 values (int8 tensor, [-8, 7]) two-per-byte ALONG K.

    Args:
        rows: [R, K] int8 with int4 values in [-8, 7].
        convention: which consumer's nibble convention to emit —
            "w4a16_offset" (nibble = code + 8; the Triton W4A16 path) or
            "kernel" (nibble = code if code >= 0 else code + 16; the campaign
            HIP kernel, moe_w4a8.hip:1934). See the module comment above for
            why the two are not interchangeable.

    Returns:
        [R, K // 2] uint8, low nibble = even k.

    """
    assert rows.shape[1] % 2 == 0
    v = rows.to(torch.int32)
    if convention == W4A16_OFFSET_CONVENTION:
        nib = v + 8
    elif convention == KERNEL_CONVENTION:
        nib = torch.where(v >= 0, v, v + 16)
    else:
        raise ValueError(f"unknown int4 packing convention: {convention!r}")
    return ((nib[:, 1::2] << 4) | nib[:, 0::2]).to(torch.uint8)


def _w13_interleave_index(i: int, device: torch.device) -> torch.Tensor:
    """Row indices that turn vLLM-convention logical w13 rows (n < I = gate n,
    n >= I = up n-I) into the kernel's INTERNAL interleaved physical order
    (gate j at row 2j, up j at row 2j+1 — w13_phys_row in the vendored
    kernel). physical_row p reads logical row idx[p].
    """
    return torch.stack(
        [torch.arange(i, device=device), torch.arange(i, 2 * i, device=device)],
        dim=1,
    ).flatten()


def convert_to_w4a8_int8_moe_format_gfx90a(
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack the CT W4A8-Int8 checkpoint weights for the gfx90a HIP kernel.

    Returns (w13_packed, w2_packed, w13_scale, w2_scale):

    * w13_packed [E, 2I, H/2] uint8 — the kernel's OWN nibble convention
      (KERNEL_CONVENTION: nibble = code if code >= 0 else code + 16, decoded
      by moe_dq4 (nib^8)-8 — NOT the W4A16 offset convention; see the module
      comment on _pack_int4_rows_to_uint8) with rows PERMUTED to the kernel's
      internal interleaved order; the kernel header instructs the checkpoint
      loader to apply exactly this permutation (per-row bytes and scales
      unchanged);
    * w13_scale [E, 2I, H/group_size] fp32 — same row permutation;
    * w2_packed / w2_scale — packed (kernel convention), NOT permuted (the
      kernel does not permute w2).

    Operator decision B (2026-12-08): the vendored HIP kernel serves ALL M,
    so these buffers are the single source for the routed experts — there is
    no second (W4A16) path consuming them.
    """
    assert group_size == 128, (
        f"gfx90a W4A8 kernel is group-128 only, got group_size={group_size}"
    )
    e, n1, h = w13_weight.shape
    i = w2_weight.shape[2]
    assert n1 == 2 * i, f"w13 rows {n1} != 2 * intermediate {i}"
    assert h % group_size == 0 and i % group_size == 0

    # KERNEL_CONVENTION — the vendored kernel decodes (nib^8)-8 over codes
    # packed code>=0?code:code+16 (moe_w4a8.hip:1934/179). The W4A16 offset
    # convention (code+8) is XOR-8 apart and the kernel misreads it (the
    # 1460% deviation root cause, INTEGRATION-REPORT.md §6d).
    w13_packed = _pack_int4_rows_to_uint8(
        w13_weight.reshape(e * n1, h), KERNEL_CONVENTION
    ).reshape(e, n1, h // 2)
    w2_packed = _pack_int4_rows_to_uint8(
        w2_weight.reshape(e * h, i), KERNEL_CONVENTION
    ).reshape(e, h, i // 2)

    idx = _w13_interleave_index(i, w13_weight.device)
    w13_packed = w13_packed[:, idx, :].contiguous()
    w13_scale = w13_weight_scale[:, idx, :].contiguous()
    # fp32 scales are the kernel contract; the CT method registers them fp32
    # for this backend, so this is a no-op cast guard, not a conversion.
    w13_scale = w13_scale.to(torch.float32)
    w2_scale = w2_weight_scale.to(torch.float32)
    return w13_packed, w2_packed, w13_scale, w2_scale


def make_w4a8_int8_moe_kernel(
    moe_quant_config: FusedMoEQuantConfig,
    moe_config: FusedMoEConfig,
    experts_cls: type[mk.FusedMoEExperts],
    routing_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> mk.FusedMoEKernel:
    """Create FusedMoEKernel for W4A8 Int8 MoE.

    Args:
        moe_quant_config: Quantization configuration
        moe_config: MoE configuration
        experts_cls: Expert kernel class (CPUExpertsInt4 monolithic, or
            Gfx90aW4A8Int8Experts modular)
        routing_tables: Optional routing tables for expert parallelism

    Returns:
        Configured FusedMoEKernel instance

    """
    # Create Prepare/Finalize.
    prepare_finalize = maybe_make_prepare_finalize(
        moe=moe_config,
        quant_config=moe_quant_config,
        routing_tables=routing_tables,
        allow_new_interface=True,
        use_monolithic=issubclass(experts_cls, mk.FusedMoEExpertsMonolithic),
    )
    assert prepare_finalize is not None

    logger.info_once("Using %s", prepare_finalize.__class__.__name__)

    # Create Experts. The CPU backend is monolithic (it routes internally);
    # the gfx90a backend is modular and consumes the router's
    # topk_ids/topk_weights produced by vLLM's fused_topk path.
    if not issubclass(experts_cls, mk.FusedMoEExpertsMonolithic):
        if (
            prepare_finalize.activation_format
            == mk.FusedMoEActivationFormat.BatchedExperts
        ):
            max_num_tokens = prepare_finalize.max_num_tokens_per_rank()
            assert max_num_tokens is not None
            experts = experts_cls(
                moe_config=moe_config,
                quant_config=moe_quant_config,
                max_num_tokens=max_num_tokens,
                num_dispatchers=prepare_finalize.num_dispatchers(),
            )
        else:
            experts = experts_cls(
                moe_config=moe_config,
                quant_config=moe_quant_config,
            )
    else:
        experts = experts_cls(
            moe_config=moe_config,
            quant_config=moe_quant_config,
        )

    kernel = mk.FusedMoEKernel(
        prepare_finalize,
        experts,
    )

    return kernel
