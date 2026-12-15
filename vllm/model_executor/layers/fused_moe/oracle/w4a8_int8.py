# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
import os
from enum import Enum

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config.kernel import MoEBackend
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
    FusedMoEQuantDesc,
)
from vllm.model_executor.layers.fused_moe.oracle.base import (
    MoEKernelOracle,
    make_moe_kernel,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)


# The gfx90a kernel reads one of THREE packed-weight layouts of the SAME codes
# (FORMAT-V2.md §8: the checkpoint never carried the kernel's byte order — the
# layout is a load-time buffer arrangement, so switching it changes no
# checkpoint):
#   v1  row-major [E, N, K/2], one output row contiguous along K (waves <= 7);
#   v2  tile-transposed [E, N/RB, nkt*RB*KBB], RB=64 rows x KBB=32 bytes;
#   v5  v2 plus `pad` bytes per (expert, row-block) region — a hole that moves
#       each region's start off the DRAM channel lattice (FORMAT-V5.md §2).
# The id is the vendored kernel's own --wlayout argument, so loader and kernel
# cannot disagree without the op refusing the buffer size.
_W4A8_LAYOUT_IDS = {"v1": 0, "v2": 1, "v5": 4}
_W4A8_LAYOUT_DEFAULT = "v5"  # the shipped campaign default (FORMAT-V5.md)
_W4A8_WPAD_DEFAULT = 512  # W_V5_PAD in the vendored kernel
_W4A8_V2_RB = 64  # W_V2_RB
_W4A8_V2_KBB = 32  # W_V2_KB / 2 (bytes per contiguous block)


@functools.lru_cache(maxsize=1)
def w4a8_weight_layout() -> tuple[str, int, int]:
    """(layout name, kernel --wlayout id, pad bytes) for the gfx90a kernel.

    VLLM_W4A8_WEIGHT_LAYOUT selects the packed-buffer arrangement and
    VLLM_W4A8_WPAD the v5 hole (a multiple of 128 B, 0 reproduces v2). Both
    the loader (which materialises the buffer) and the experts class (which
    passes the id to the op) read THIS function, so the two sides cannot
    drift; the op then validates the buffer's numel against the layout.
    """
    name = os.environ.get("VLLM_W4A8_WEIGHT_LAYOUT", _W4A8_LAYOUT_DEFAULT)
    name = name.strip().lower()
    if name not in _W4A8_LAYOUT_IDS:
        raise ValueError(
            f"VLLM_W4A8_WEIGHT_LAYOUT={name!r} is not one of "
            f"{sorted(_W4A8_LAYOUT_IDS)} (the gfx90a kernel's packed-weight "
            "layouts; see FORMAT-V2.md / FORMAT-V5.md)"
        )
    pad = 0
    if name == "v5":
        raw = os.environ.get("VLLM_W4A8_WPAD", str(_W4A8_WPAD_DEFAULT))
        pad = int(raw)
        if pad < 0 or pad % 128:
            raise ValueError(
                f"VLLM_W4A8_WPAD={raw!r} must be a non-negative multiple of "
                "128 B (the v5 region hole)"
            )
    return name, _W4A8_LAYOUT_IDS[name], pad


class W4A8Int8MoeBackend(Enum):
    CPU_INT4 = "CPU_INT4"
    GFX90A_HIP = "GFX90A_HIP"
    # No compute backend: requantization sources only dequantize weights.
    NONE = "NONE"
    # Experts a plugin registered through `register_oot_moe_backend`.
    OOT = "OOT"


def _get_priority_backends(
    moe_config: FusedMoEConfig | None,
) -> list[W4A8Int8MoeBackend]:
    """Get available backends in priority order based on platform and config.

    CPU INT4 (KleidiAI) on Arm CPUs; the hardware-verified standalone HIP
    kernel (w4a8-moe-gfx90a campaign) on gfx90a/MI210. The HIP backend serves
    every M through that one kernel (operator decision B).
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

    The W4A8-Int8 CT method does NOT use this any more: it reads the weight
    contract off the experts class itself (`probe_w4a8_int8_experts_cls`), so a
    registered out-of-tree kernel can impose one. Kept for the seam tests and
    the campaign tooling, which ask "which backend does this platform offer".
    """
    available = _get_priority_backends(None)
    return available[0] if available else None


def probe_w4a8_int8_experts_cls(
    moe_config: FusedMoEConfig | None = None,
) -> type[mk.FusedMoEExperts] | None:
    """The experts class this deployment would select, WITHOUT a QuantKey.

    Selection consumes the weight `QuantKey`, and the key is built from the
    class's `weight_contract` (see `MoEExpertsWeightContract`), so a
    quantization method has to ask who the kernel is before it can build the
    key. The answer is a CLASS, not a backend enum: `register_oot_moe_backend`
    registers one, and its platform may offer no in-tree backend at all. The
    order therefore mirrors `select_w4a8_int8_moe_backend`: registrations
    first, then the platform's own backends.
    """
    requested = "auto" if moe_config is None else moe_config.moe_backend
    registrations = W4A8Int8MoEKernelOracle.get_oot_backends()
    if requested != "auto":
        return registrations.get(requested)
    if registrations:
        return next(iter(registrations.values()))
    backends = _get_priority_backends(moe_config)
    return backend_to_kernel_cls(backends[0])[0] if backends else None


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


class W4A8Int8MoEKernelOracle(MoEKernelOracle[W4A8Int8MoeBackend]):
    """W4A8 INT8 MoE backend selection for one deployment configuration."""

    name = "W4A8 Int8"
    placeholder_backend = W4A8Int8MoeBackend.NONE
    oot_backend = W4A8Int8MoeBackend.OOT

    def backend_to_kernel_cls(
        self, backend: W4A8Int8MoeBackend
    ) -> list[type[mk.FusedMoEExperts]]:
        return backend_to_kernel_cls(backend)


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
        Tuple of (backend, kernel_class); `NONE` and a placeholder experts class
        for requantization sources, which have no kernel.

    """
    # TODO: migrate to oracle base method.
    source = W4A8Int8MoEKernelOracle.maybe_skip_for_requantization_source()
    if source is not None:
        return source

    AVAILABLE_BACKENDS = _get_priority_backends(config)

    oracle = W4A8Int8MoEKernelOracle(config, weight_key, activation_key)

    # Ahead of the in-tree list, and ahead of its emptiness: a registered
    # backend is the one thing that can serve a device no in-tree backend
    # claims, so its absence must not be what turns the request down.
    if (oot_selection := oracle.select_oot_backend()) is not None:
        return oot_selection

    if not AVAILABLE_BACKENDS:
        raise NotImplementedError(
            "W4A8 Int8 MoE is only supported on CPU (KleidiAI) and "
            "gfx90a/MI210 (standalone HIP kernel) platforms"
        )

    # Handle explicit moe_backend from user.
    runner_backend = config.moe_backend
    if runner_backend != "auto":
        requested_backend = map_w4a8_int8_backend(runner_backend)
        return oracle.return_or_raise(requested_backend, AVAILABLE_BACKENDS)

    # Select kernels in order of backend.
    for backend in AVAILABLE_BACKENDS:
        kernel_cls, _ = oracle.try_backend(backend)
        if kernel_cls is not None:
            logger.debug_once(oracle.make_log_backend(backend, AVAILABLE_BACKENDS))
            return backend, kernel_cls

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
#   "kernel" (the campaign HIP kernel, vendored moe_w4a8.hip @ 6ba26ce1):
#       nibble = code if code >= 0 else code + 16   (quant_weight_row,
#       moe_w4a8.hip:3685; the ±7 clamp at :3683 keeps -8 out of the nibble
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
            HIP kernel, moe_w4a8.hip:3001). See the module comment above for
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


def _to_w4a8_tiled(packed: torch.Tensor, n: int, k: int, pad: int) -> torch.Tensor:
    """V1 -> the tiled (V2, or V5 when pad > 0) byte arrangement.

    A pure permutation of the packed buffer: the nibbles, the w13 row
    interleave and the scales are untouched, only where the bytes live moves
    (FORMAT-V2.md §3). `[E][n][kb]` becomes `[E][n/RB][kb/KBB][n%RB][kb%KBB]`,
    flattened to one contiguous block per (expert, row-block) region; `pad`
    appends never-read bytes to every region (V5, FORMAT-V5.md §1).
    """
    rb, kbb = _W4A8_V2_RB, _W4A8_V2_KBB
    assert n % rb == 0 and (k // 2) % kbb == 0, (
        f"layout v2/v5 needs N % {rb} == 0 and K % {2 * kbb} == 0, got N={n}, K={k}"
    )
    e, nrb, nkt = packed.shape[0], n // rb, (k // 2) // kbb
    region = nkt * rb * kbb
    blocks = (
        packed.contiguous()
        .view(e, nrb, rb, nkt, kbb)  # [e][row-block][row][k-block][byte]
        .permute(0, 1, 3, 2, 4)  # -> [e][row-block][k-block][row][byte]
        .reshape(e, nrb, region)
    )
    if pad == 0:
        return blocks
    out = torch.zeros((e, nrb, region + pad), dtype=packed.dtype, device=packed.device)
    out[:, :, :region] = blocks
    return out


def convert_to_w4a8_int8_moe_format_gfx90a(
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_weight_scale: torch.Tensor,
    w2_weight_scale: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack the CT W4A8-Int8 checkpoint weights for the gfx90a HIP kernel.

    Returns (w13_packed, w2_packed, w13_scale, w2_scale) in the layout
    VLLM_W4A8_WEIGHT_LAYOUT selects (default v5, the campaign's shipped one):
    V1 keeps the row-major shapes below, the tiled layouts return
    [E, N/RB, region] (plus the v5 pad) — same byte count order, same codes.

    * w13_packed [E, 2I, H/2] uint8 (V1) — the kernel's OWN nibble convention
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
    # packed code>=0?code:code+16 (moe_w4a8.hip:3001/179). The W4A16 offset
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

    # Packed-buffer layout (see w4a8_weight_layout). A pure permutation of the
    # bytes above: same codes, same row order, same scales.
    layout, _, pad = w4a8_weight_layout()
    if layout != "v1":
        w13_packed = _to_w4a8_tiled(w13_packed, n1, h, pad)
        w2_packed = _to_w4a8_tiled(w2_packed, h, i, pad)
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
    # Create Experts. The CPU backend is monolithic (it routes internally);
    # the gfx90a backend is modular and consumes the router's
    # topk_ids/topk_weights produced by vLLM's fused_topk path.
    return make_moe_kernel(moe_quant_config, moe_config, experts_cls, routing_tables)
