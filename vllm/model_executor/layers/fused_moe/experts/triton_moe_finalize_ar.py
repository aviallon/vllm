# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A16 Triton experts whose finalize is the fused collective.

Same expert kernels as :class:`TritonWNA16Experts` — this class adds a call
path, it does not change the GEMM. ``TritonWNA16Experts`` itself is untouched,
so ``--moe-backend triton`` still runs exactly what it ran before and an A/B
between the two is single-variable.
"""

from __future__ import annotations

import torch

from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonWNA16Experts
from vllm.model_executor.layers.fused_moe.moe_finalize_ar import (
    moe_finalize_ar,
    register_moe_finalize_ar,
)


class TritonWNA16ExpertsFinalizeAR(TritonWNA16Experts):
    """TRITON expert kernels + ``MoE + all-reduce + residual + RMSNorm``."""

    #: Read by the layer: the routed result must be left unreduced so the two
    #: RowParallel partials reach one collective instead of two.
    fuse_finalize_into_ar: bool = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        register_moe_finalize_ar()

    def finalize_with_ar(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The collective: ``(normed, residual_out)``.

        ``routed`` and ``shared`` are this rank's *partial* sums. Adding them
        before the reduce is what makes one collective instead of two: both are
        only ever summed over ranks.
        """
        return moe_finalize_ar(routed, shared, residual, weight, eps)
