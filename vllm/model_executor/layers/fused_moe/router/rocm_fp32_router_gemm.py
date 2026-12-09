# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Low-token FP32 router GEMM for gfx90a and gfx950; aiter GEMM on gfx1250.

The FP32 in the name is the ACCUMULATION AND OUTPUT domain, not the weight's: the
weight may be bf16 or fp32, and a bf16 weight is widened to fp32 in the kernel, on
the tile it loads (``tl.load(...).to(tl.float32)``). Widening per tile rather than
once at load time is what keeps the router weight from being duplicated: an fp32
copy of the (5120, 384) gate costs 7.5 MiB per layer per rank, 300 MiB per rank over
40 layers, which is activation headroom the prefill cannot spare.

bf16 is exact in fp32 (same exponent field), so widening changes no logit bit; a
bf16 weight and its fp32 copy give bit-identical products here. fp16 would not: its
denormal floor (~6e-8) and its 65 504 ceiling would round logits that separate
experts at 1e-4.

gfx90a runs the campaign-tuned shapes below; gfx950 runs the MI355-swept launch
configs with the MACs / token-expert ceilings; gfx1250 routes BF16 weights of any
token count through aiter's tuned GEMM.
"""

import torch

from vllm.platforms import current_platform
from vllm.platforms.rocm import get_cdna_version
from vllm.triton_utils import tl, triton

_MAX_TOKENS = 32
# From this many multiply-adds on, F.linear wins on MI355.
_MAX_MACS = 1 << 27
# Above this num_tokens * num_experts, hipBLASLt wins for BF16 weights.
_MAX_BF16_TOKEN_EXPERTS = 8192
# The shapes the gfx90a launch configs were measured on (MI210).
ROCM_FP32_ROUTER_GEMM_SUPPORTED_SHAPES = frozenset(
    {
        (3072, 256),
        (4096, 8),
        (4096, 192),
        (5120, 384),
        (6144, 128),
        (6144, 256),
    }
)


@triton.jit
def _rocm_fp32_router_gemm_kernel(
    hidden_states_ptr,
    router_weight_ptr,
    output_ptr,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_m = pid // N
    pid_n = pid - pid_m * N
    offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_k = tl.arange(0, BLOCK_K)
    partials = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_K):
        offsets_k_block = k_start + offsets_k
        # The weight is widened here, per tile, so the layer never has to hold
        # an fp32 copy of it. A no-op when the weight already is fp32.
        if EVEN_K:
            hidden_states = tl.load(
                hidden_states_ptr + offsets_m[:, None] * K + offsets_k_block[None, :],
                mask=offsets_m[:, None] < M,
                other=0.0,
            ).to(tl.float32)
            router_weight = tl.load(router_weight_ptr + pid_n * K + offsets_k_block).to(
                tl.float32
            )
        else:
            k_mask = offsets_k_block < K
            hidden_states = tl.load(
                hidden_states_ptr + offsets_m[:, None] * K + offsets_k_block[None, :],
                mask=(offsets_m[:, None] < M) & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            router_weight = tl.load(
                router_weight_ptr + pid_n * K + offsets_k_block,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
        partials += hidden_states * router_weight[None, :]

    accumulator = tl.sum(partials, axis=1)
    tl.store(
        output_ptr + offsets_m * N + pid_n,
        accumulator,
        mask=offsets_m < M,
    )


def _launch_config(
    num_experts: int, num_tokens: int, bf16_weight: bool
) -> tuple[int, int, int]:
    """Return (BLOCK_M, BLOCK_K, num_warps), swept on MI355 for M<=32.

    One program computes BLOCK_M tokens for one expert, so narrow routers keep
    BLOCK_M=1 to fill the GPU and wide routers grow BLOCK_M to reuse weights.
    """
    if bf16_weight:
        return (1 if num_tokens <= 4 else 2), 1024, 2
    if num_experts < 64:
        return 1, 1024, 4
    wide = num_experts > 256
    if num_tokens <= 2:
        return 1, 512, 2
    if num_tokens <= 4:
        return (2, 1024, 2) if wide else (2, 2048, 4)
    if num_tokens <= 8:
        return (4, 512, 2) if wide else (4, 1024, 4)
    if num_tokens <= 16:
        return (8, 512, 2) if wide else (4, 1024, 4)
    if num_experts >= 768:
        return 16, 256, 2
    return (8, 256, 2) if wide else (4, 512, 2)


def _pick_launch_config(
    hidden_size: int,
    num_experts: int,
    num_tokens: int,
) -> tuple[int, int, int]:
    """The gfx90a (MI210) tuned launch configs, per measured shape."""
    if (hidden_size, num_experts) == (4096, 8):
        return 1, 1024, 4

    if (hidden_size, num_experts) == (5120, 384):
        # One m-block covers a whole decode step, so each program reads its
        # weight row once: the traffic stays flat from M=1 to M=8 instead of
        # paying cdiv(M, BLOCK_M) passes over the weight.
        return 8, 1024, 8

    if num_tokens <= 4:
        return 1, 1024, 8
    if num_tokens <= 16:
        block_m = 8 if (hidden_size, num_experts) == (6144, 256) else 4
        return block_m, 1024, 8
    if (hidden_size, num_experts) == (3072, 256):
        return 8, 1024, 8
    return 4, 2048, 8


def platform_supported() -> bool:
    """Whether the native kernel has a launch config for the running GPU.

    gfx90a is CDNA2 and the kernel is a plain fp32 FMA loop over K with no
    tensor-core or CDNA4 primitive in it, so the same program-per-expert shape
    applies as on gfx950. gfx942 is left out: its fp32 pipe is not the same and
    nothing measured this shape there. gfx1250 is served by aiter tgemm, not
    this kernel (see _validate_inputs).
    """
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx90a, on_gfx950

    return on_gfx90a() or on_gfx950()


def can_use_rocm_fp32_router_gemm(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
) -> bool:
    """Return whether the tensors match the tuned gfx90a/gfx950 fast path or
    the gfx1250 aiter path."""
    try:
        _validate_inputs(hidden_states, router_weight)
    except (RuntimeError, ValueError):
        return False
    return True


def _validate_inputs(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
) -> None:
    if not (platform_supported() or get_cdna_version() >= 5):
        raise RuntimeError(
            "rocm_fp32_router_gemm requires ROCm gfx90a, gfx950 or gfx1250"
        )
    if get_cdna_version() >= 5:
        # gfx1250 runs aiter tgemm, so it needs aiter; without it the caller
        # falls back to torch.mm.
        from vllm._aiter_ops import is_aiter_found_and_supported

        if not is_aiter_found_and_supported():
            raise RuntimeError("the gfx1250 router GEMM needs aiter")
    if hidden_states.dim() != 2 or router_weight.dim() != 2:
        raise ValueError("hidden_states and router_weight must be 2D tensors")
    if hidden_states.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("hidden_states must have dtype bfloat16 or float32")
    # bf16 is the checkpoint dtype of this router; fp32 is what gfx950's tier 2 and
    # the bf16x3 path hand over. Both are accepted because the kernel widens the
    # tile it loads either way.
    if router_weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("router_weight must have dtype bfloat16 or float32")
    if hidden_states.device.type != "cuda" or router_weight.device.type != "cuda":
        raise ValueError("hidden_states and router_weight must be GPU tensors")
    if hidden_states.device != router_weight.device:
        raise ValueError("hidden_states and router_weight must be on the same device")
    if not hidden_states.is_contiguous() or not router_weight.is_contiguous():
        raise ValueError("hidden_states and router_weight must be contiguous")
    if router_weight.shape[1] != hidden_states.shape[1]:
        raise ValueError("router_weight and hidden_states hidden sizes differ")
    if get_cdna_version() >= 5:
        # aiter tgemm has no token limit; its Gluon a16w16 path needs BF16.
        if (
            hidden_states.dtype != torch.bfloat16
            or router_weight.dtype != torch.bfloat16
        ):
            raise ValueError("gfx1250 router GEMM needs BF16 inputs and weights")
        return
    if not 0 <= hidden_states.shape[0] <= _MAX_TOKENS:
        raise ValueError(f"num_tokens must be in [0, {_MAX_TOKENS}]")
    if get_cdna_version() == 2:
        # gfx90a: only the shapes the launch configs were measured on.
        shape = (hidden_states.shape[1], router_weight.shape[0])
        if shape not in ROCM_FP32_ROUTER_GEMM_SUPPORTED_SHAPES:
            raise ValueError(
                "supported (hidden_size, num_experts) shape pairs are "
                + ", ".join(
                    f"({hidden_size}, {num_experts})"
                    for hidden_size, num_experts in sorted(
                        ROCM_FP32_ROUTER_GEMM_SUPPORTED_SHAPES
                    )
                )
            )
        return
    if hidden_states.shape[0] * router_weight.numel() >= _MAX_MACS:
        raise ValueError(
            f"num_tokens * num_experts * hidden_size must be < {_MAX_MACS}"
        )
    if (
        router_weight.dtype == torch.bfloat16
        and hidden_states.shape[0] * router_weight.shape[0] > _MAX_BF16_TOKEN_EXPERTS
    ):
        raise ValueError(
            f"num_tokens * num_experts must be <= {_MAX_BF16_TOKEN_EXPERTS} "
            "for bfloat16 weights"
        )


def rocm_fp32_router_gemm(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
) -> torch.Tensor:
    """Compute ``hidden_states @ router_weight.T`` with FP32 accumulation.

    ``router_weight`` may be bf16 (used as-is, widened to fp32 in the kernel) or
    fp32. The output is always fp32, whatever the input dtypes.
    """
    _validate_inputs(hidden_states, router_weight)
    if get_cdna_version() >= 5:
        if hidden_states.shape[0] == 0:
            return hidden_states.new_empty(
                (0, router_weight.shape[0]), dtype=torch.float32
            )
        # Untuned shapes run aiter's Gluon a16w16 kernel, which beats both
        # hipBLASLt and the native kernel below on gfx1250. Needs aiter
        # v0.1.26 or newer: older releases route gfx12 to a torch fallback
        # that rounds the logits through BF16 before the FP32 upcast.
        from aiter.tuned_gemm import tgemm

        return tgemm.mm(hidden_states, router_weight, otype=torch.float32)
    num_tokens = hidden_states.shape[0]
    hidden_size = hidden_states.shape[1]
    num_experts = router_weight.shape[0]
    output = hidden_states.new_empty((num_tokens, num_experts), dtype=torch.float32)
    if num_tokens == 0:
        return output

    if get_cdna_version() == 2:
        block_m, block_k, num_warps = _pick_launch_config(
            hidden_size, num_experts, num_tokens
        )
    else:
        block_m, block_k, num_warps = _launch_config(
            num_experts, num_tokens, router_weight.dtype == torch.bfloat16
        )
    block_k = min(block_k, triton.next_power_of_2(hidden_size))
    grid = (triton.cdiv(num_tokens, block_m) * num_experts,)
    _rocm_fp32_router_gemm_kernel[grid](
        hidden_states,
        router_weight,
        output,
        M=num_tokens,
        K=hidden_size,
        N=num_experts,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        EVEN_K=hidden_size % block_k == 0,
        num_warps=num_warps,
        num_stages=1,
    )
    return output