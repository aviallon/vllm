# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""gfx90a/MI210 W4A8-Int8 MoE experts: hardware-verified HIP kernel for the
decode band, Triton W4A16 for everything above it.

The CT W4A8-Int8 checkpoint (int4 group-128 symmetric weights + dynamic
per-token int8 activations) resolves to this class on gfx90a through
`select_w4a8_int8_moe_backend`. One packed weight buffer serves both paths:

* M <= 8 (`W4A8_GFX90A_MAX_M`): the vendored campaign kernel
  (`csrc/rocm/moe_w4a8_gfx90a.cu` wrapping w4a8-moe-gfx90a @ bdc00f0
  `kernel/moe_w4a8.hip`). This is its verified winning region — 2.62x at
  M=1 and 1.47x at M=8 vs vLLM's tuned W8A8 Triton path
  (PERF-P2B-REPORT.md §8.1). Activations are quantized to int8 inside the
  kernel (per-token, scale = max|x|/127 — the same math as the W4A8 scheme).
* M > 8: the stock Triton W4A16 path (`TritonWNA16Experts.apply` — the same
  int4 checkpoint, byte-identical public weight packing), with bf16
  activations. The two paths differ numerically at the batch gate (int8 vs
  bf16 activations); see INTEGRATION-REPORT.md for the tolerance derivation.

The single buffer works because the kernel's w13 rows are stored INTERLEAVED
(gate j at row 2j, up j at row 2j+1 — `w13_phys_row` in the vendored kernel,
applied by the seam's packing branch at load time). The W4A16 GEMMs compute
row n from packed row n, so their gemm1 output columns come out interleaved
too; `activation()` below pairs adjacent columns (silu(gate)*up) instead of
the stock half-split `silu_and_mul`, which is the same math over the same
values. w2 is not permuted.
"""

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonWNA16Experts,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    ScaleDesc,
)

logger = init_logger(__name__)

# The kernel's verified winning region (M=1 2.62x, M=8 1.47x vs tuned W8A8;
# at M>=32 it loses to tuned Triton, PERF-P2B-REPORT.md §8.1). Locked design:
# the batch gate sits at 8. Do not move it without new measurements.
W4A8_GFX90A_MAX_M = 8

# Kernel geometry constants (vendored kernel: BLOCK_N=64, GROUP_K=128).
_W4A8_GFX90A_BLOCK_N = 64
_W4A8_GFX90A_GROUP_K = 128


def use_hip_path(
    m: int,
    expert_map,
    apply_router_weight_on_input: bool,
    activation: MoEActivation,
    expert_tokens_meta,
) -> bool:
    """The batch gate: the vendored kernel serves M <= 8 with silu, no EP,
    no router-weight-on-input (the W4A16 path handles those cases)."""
    return (
        m <= W4A8_GFX90A_MAX_M
        and expert_map is None
        and not apply_router_weight_on_input
        and activation == MoEActivation.SILU
        and expert_tokens_meta is None
    )


class Gfx90aW4A8Int8Experts(TritonWNA16Experts):
    """W4A8-Int8 MoE experts for gfx90a: HIP kernel at M <= 8, Triton W4A16
    above, sharing one packed weight buffer."""

    @staticmethod
    def _supports_current_device() -> bool:
        from vllm.platforms import current_platform

        return current_platform.is_rocm()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        # The HIP path fuses silu-mul into gemm1's epilogue; it cannot serve
        # a no-act-and-mul MLP.
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key,
        activation_key,
    ) -> bool:
        # The seam's weight key: int4 values carried as int8 [-8,7] at load,
        # fp32 group-128 scales, symmetric. Accept exactly that (the CT method
        # builds it in CompressedTensorsW4A8Int8MoEMethod.__init__).
        expected = QuantKey(
            torch.int8,
            ScaleDesc(torch.float32, True, GroupShape(1, _W4A8_GFX90A_GROUP_K)),
            symmetric=True,
        )
        return weight_key == expected

    @staticmethod
    def _supports_parallel_config(moe_parallel_config) -> bool:
        # The vendored kernel routes over local experts only (no expert_map).
        return moe_parallel_config.ep_size == 1

    @staticmethod
    def _supports_shape(hidden_size: int) -> bool:
        return (
            hidden_size % _W4A8_GFX90A_GROUP_K == 0
            and hidden_size % _W4A8_GFX90A_BLOCK_N == 0
        )

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    def activation(self, activation, output, input, **kwargs):
        """Interleave-aware gated activation for the W4A16 fallback path.

        The packed w13 rows are in the kernel's interleaved physical order,
        so gemm1's output columns are (gate0, up0, gate1, up1, ...). Pair
        adjacent columns with plain silu instead of the stock half-split
        silu_and_mul — same values, same math, different column access.
        """
        if activation == MoEActivation.SILU:
            clamp_limit = self.activation_config.clamp_limit
            if clamp_limit is None:
                # silu(gate) * up over adjacent (interleaved) columns.
                gate = input[:, 0::2]
                up = input[:, 1::2]
                torch.mul(torch.nn.functional.silu(gate), up, out=output)
                return
            raise NotImplementedError(
                "Gfx90aW4A8Int8Experts: gemm1_clamp_limit is not supported "
                "with the interleaved w13 layout"
            )
        super().activation(activation, output, input, **kwargs)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta,
        apply_router_weight_on_input: bool,
    ):
        m = hidden_states.size(0)
        if use_hip_path(
            m, expert_map, apply_router_weight_on_input, activation, expert_tokens_meta
        ):
            ops.moe_w4a8_moe_gfx90a(
                output,
                hidden_states,
                topk_ids,
                topk_weights,
                w1,
                self.w1_scale,
                w2,
                self.w2_scale,
                topk_ids.size(1),
            )
            return
        super().apply(
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        )
