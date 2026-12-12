# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities for the AMD model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This AMD variant
delays each HC combine to the following HC mix boundary. HC glue kernels,
including fused combine+RMSNorm, live in `ops/hc.py`; projections remain
standard vLLM Linear modules.

Hidden states between layers have shape `[..., HC*HS]` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

import os

import torch
from torch import nn

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.utils import (
    _PATH_N_MAX_TOKENS,
    _PATH_N_MIN_TOKENS,
    _PATH_N_SHAPES,
    rocm_unquantized_gemm_impl,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.utils.torch_utils import direct_register_custom_op

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from .ops.hc import (
    _hc_combine_norm,
    _hc_gate_mix,
    _hc_silu,
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)

logger = init_logger(__name__)

# The down+inject projection writes silu() into path N's store instead of
# leaving it to a second launch over the projection's output. One call site,
# one arm switch, so one image can measure both.
_FUSED_INJECT = os.getenv("VLLM_QWEN4_HC_FUSED_INJECT", "1") != "0"

# What the fused projection's predicate has already reported, so a served decode
# pays one set lookup per call instead of building a probe string it will drop.
_HC_LOGGED: set[str] = set()


def _hc_probe(module: "GatedResidual", xn: torch.Tensor) -> str:
    """Everything the fused-projection predicate reads, for the once-only log."""
    down = getattr(module, "input_mix_weight_down_block_inject", None)
    weight = getattr(down, "weight", None)
    w = (
        f"{tuple(weight.shape)} {weight.dtype} contig={weight.is_contiguous()}"
        if isinstance(weight, torch.Tensor)
        else type(weight).__name__
    )
    return (
        f"xn={tuple(xn.shape)} {xn.dtype} contig={xn.is_contiguous()} | w={w} | "
        f"use_combine={module.use_combine} | down={type(down).__name__} "
        f"up={type(getattr(module, 'input_mix_weight_up', None)).__name__}"
    )


def _hc_two_stage_combine_and_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_down_inject_folded: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # The graph is compiled for a symbolic token count, so the choice between
    # the skinny decode kernels and the Triton chain has to be made here.
    if 1 <= residual.shape[0] <= max_tokens:
        return rocm_aiter_ops.hc_two_stage_combine_and_mix(
            residual=residual,
            block_output=block_output,
            injection=injection,
            norm_weight=norm_weight,
            w_down_inject_folded=w_down_inject_folded,
            w_up=w_up,
            hc_count=hc_count,
            hc_lowrank=hc_lowrank,
            eps=eps,
        )

    out, xn = _hc_combine_norm(
        residual, block_output, injection, norm_weight, eps, hc_count
    )
    down = rocm_unquantized_gemm_impl(xn, w_down_inject)
    lowrank = _hc_silu(down[:, :hc_lowrank], hc_count)
    gate = rocm_unquantized_gemm_impl(lowrank, w_up)
    block_input = _hc_gate_mix(xn, gate, hc_count)
    return out, block_input, down[:, hc_lowrank : hc_lowrank + hc_count]


def _hc_two_stage_combine_and_mix_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_down_inject_folded: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Both paths return the injection as a column slice of the down output,
    # and Inductor checks the real strides against these.
    n, dim = residual.shape
    down = residual.new_empty((n, w_down_inject.shape[0]))
    return (
        residual.new_empty(residual.shape),
        residual.new_empty((n, dim // hc_count)),
        down[:, hc_lowrank : hc_lowrank + hc_count],
    )


direct_register_custom_op(
    op_name="qwen4_exp_hc_two_stage_combine_and_mix",
    op_func=_hc_two_stage_combine_and_mix,
    fake_impl=_hc_two_stage_combine_and_mix_fake,
)


# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------
class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    `combine_and_mix()` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output and an injection,
    it fuses their residual combine with the RMSNorm. Final mixers use
    `use_combine=False` and do not produce a new injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules (merged replicated linear for down+inject), so
    GEMM dispatch (e.g. the low-latency skinny GEMM) applies through the
    standard quant_method mechanism.
    """

    w_down_inject_folded: torch.Tensor

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hc_lowrank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is physically padded to 16 rows for
        # alignment and efficient backend dispatch.
        self.pad_size = (-(self.hc_lowrank + self.hc_count)) % 16 if use_combine else 0
        if use_combine:
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                [self.hc_lowrank, self.hc_count],
                padding_size=self.pad_size,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                return_bias=False,
                disable_tp=True,
            )
        else:
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                self.hc_lowrank,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        self.input_mix_weight_up = ReplicatedLinear(
            self.hc_lowrank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )

        # The two-stage skinny decode kernels need the norm affine folded into
        # the down+inject weight; process_weights_after_loading fills it.
        # Under VLLM_BATCH_INVARIANT this stays off, because the token-count
        # dispatch in the op would make outputs depend on batch size. The
        # kernels take only bf16 weights and activations.
        model_config = get_current_vllm_config().model_config
        act_dtype = config.params_dtype if model_config is None else model_config.dtype
        self.hc_two_stage_max_tokens = 0
        if (
            use_combine
            and not envs.VLLM_BATCH_INVARIANT
            and config.params_dtype == act_dtype == torch.bfloat16
            and rocm_aiter_ops.is_hc_two_stage_enabled()
        ):
            down_rows = self.hc_lowrank + self.hc_count + self.pad_size
            self.hc_two_stage_max_tokens = rocm_aiter_ops.hc_two_stage_max_tokens(
                self.hyper_hidden_size, down_rows, self.hc_count, self.hc_lowrank
            )
            if self.hc_two_stage_max_tokens:
                self.register_buffer(
                    "w_down_inject_folded",
                    torch.empty(
                        down_rows, self.hyper_hidden_size, dtype=config.params_dtype
                    ),
                    persistent=False,
                )
                logger.info_once(
                    "Using AITER FlyDSL two-stage HC combine_and_mix for <= %d tokens.",
                    self.hc_two_stage_max_tokens,
                )
            else:
                logger.warning_once(
                    "AITER FlyDSL two-stage HC combine_and_mix does not support "
                    "hidden size %d with hc_count %d and hc_lowrank %d; using "
                    "the Triton kernels.",
                    self.hyper_hidden_size,
                    self.hc_count,
                    self.hc_lowrank,
                )

    # hc_norm.weight requires grad, so outside no_grad the fold would keep its
    # fp32 intermediates alive through the buffer's autograd graph.
    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        if self.hc_two_stage_max_tokens:
            w_down_inject = self.input_mix_weight_down_block_inject.weight
            assert isinstance(w_down_inject, torch.Tensor)
            self.w_down_inject_folded.copy_(
                rocm_aiter_ops.hc_fold_norm_weight(
                    w_down_inject, self.hc_norm.weight, self.hc_count
                )
            )
        elif self.use_combine and _FUSED_INJECT:
            # The fused projection runs outside the dispatcher that sizes path
            # N's split-K pool on first use, and hipMalloc is illegal inside a
            # graph capture: size it here, with every other path-N shape, so a
            # decode launch never demotes to no-split-K.
            w_down_inject = self.input_mix_weight_down_block_inject.weight
            if isinstance(w_down_inject, torch.Tensor):
                ops.dense_gemm_bf16_gfx90a_prewarm(w_down_inject, _PATH_N_MAX_TOKENS)

    # Not traced: the choice below is made from the LIVE token count, and a
    # predicate the compiler evaluates with the dummy profile batch bakes the
    # "declined" branch into the graph — measured, the fused projection then
    # never runs at decode and the c=8 census sees `_hc_silu_kernel` unchanged.
    @torch.compiler.disable
    def _down_and_activate(
        self, xn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The low-rank projection, activated, plus the injection logits.

        `use_combine` merges the two into one projection, and path N can emit
        the activation in its own store: one launch instead of the projection
        plus a pass over its output. Everything else (LoRA, a quantised
        projection, a shape path N does not serve) keeps the two-launch chain.
        """
        if not self.use_combine:
            return hc_silu(self.input_mix_weight_down(xn), self.hc_count), None
        reason, in_band = self._fused_inject_decline(xn)
        if reason is None:
            if "accept" not in _HC_LOGGED:
                _HC_LOGGED.add("accept")
                logger.info("HC fused inject ACCEPTED %s", _hc_probe(self, xn))
            weight = self.input_mix_weight_down_block_inject.weight
            assert isinstance(weight, torch.Tensor)
            out, lowrank = ops.dense_gemm_bf16_gfx90a_hc_silu(
                xn, weight, self.hc_lowrank, self.hc_count
            )
            return lowrank, out[:, self.hc_lowrank : self.hc_lowrank + self.hc_count]
        if "decline" not in _HC_LOGGED:
            _HC_LOGGED.add("decline")
            logger.info("HC fused inject declined: %s | %s", reason, _hc_probe(self, xn))
        elif in_band and "in-band" not in _HC_LOGGED:
            _HC_LOGGED.add("in-band")
            logger.info(
                "HC fused inject declined ON AN IN-BAND CALL: %s | %s",
                reason,
                _hc_probe(self, xn),
            )
        split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
        down_and_injection = self.input_mix_weight_down_block_inject(xn)
        lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        return hc_silu(lowrank, self.hc_count), injection

    def _fused_inject_decline(
        self, xn: torch.Tensor
    ) -> tuple[str | None, bool]:
        """Why this call is not one the fused path-N projection serves.

        Returns `(reason, in_band)`, reason None when it serves. The
        projection it replaces is the merged down+inject weight, so the fused
        store has to write exactly the rows path N would, at exactly the token
        counts path N serves; a LoRA wrapper or a quantised weight owns the
        projection and reads its own parameters, which the fused call would
        bypass. `in_band` separates the legitimate prefill refusal (thousands of
        tokens) from a decode refusal, which is the one that means the branch is
        dead at the operating point.
        """
        weight = self.input_mix_weight_down_block_inject.weight
        in_band = _PATH_N_MIN_TOKENS <= xn.shape[0] <= _PATH_N_MAX_TOKENS
        if not _FUSED_INJECT:
            return "switch off", in_band
        if not self.use_combine:
            return "use_combine false", in_band
        if not (
            isinstance(self.input_mix_weight_down_block_inject, MergedColumnParallelLinear)
            and isinstance(self.input_mix_weight_up, ReplicatedLinear)
        ):
            return (
                "not the plain merged/replicated pair (LoRA or a quantised linear)",
                in_band,
            )
        if not isinstance(weight, torch.Tensor):
            return "weight is not a Tensor", in_band
        if weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            return "weight dtype/contiguity", in_band
        if xn.dtype != torch.bfloat16 or not xn.is_contiguous():
            return "token dtype/contiguity", in_band
        if not in_band:
            return "tokens outside the path-N band", in_band
        if (weight.shape[0], weight.shape[1]) not in _PATH_N_SHAPES:
            return "weight shape not in the path-N table", in_band
        return None, in_band

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lowrank, injection = self._down_and_activate(xn)
        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        `hidden_states` is the multi-stream state from before the pending
        block's mix. Its combine with `block_output` is fused with this
        module's input RMSNorm.
        """
        if (
            self.hc_two_stage_max_tokens
            # LoRA wraps the projections after __init__, and the op reads their
            # weights directly, which would skip the adapter's delta.
            and isinstance(self.input_mix_weight_up, ReplicatedLinear)
            and isinstance(
                self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
            )
        ):
            return torch.ops.vllm.qwen4_exp_hc_two_stage_combine_and_mix(
                hidden_states,
                prev_block_output,
                prev_injection,
                self.hc_norm.weight,
                self.input_mix_weight_down_block_inject.weight,
                self.w_down_inject_folded,
                self.input_mix_weight_up.weight,
                self.config.rms_norm_eps,
                self.hc_count,
                self.hc_lowrank,
                self.hc_two_stage_max_tokens,
            )

        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lowrank, injection = self._down_and_activate(xn)
        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
