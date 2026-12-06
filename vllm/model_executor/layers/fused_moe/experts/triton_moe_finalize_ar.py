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

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonWNA16Experts
from vllm.model_executor.layers.fused_moe.moe_finalize_ar import (
    combine_partials,
    moe_all_reduce,
    moe_finalize_ar,
    register_moe_finalize_ar,
)

logger = init_logger(__name__)


def _in_routed_dtype(total: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Undo the fp32 accumulation of the two-partial combine.

    The collective sums in fp32, which is where the precision is worth keeping,
    but the caller of this node is a MoE layer that expects the dtype it handed
    in. A no-op on the single-partial path, where nothing was widened.
    """
    return total if total.dtype == dtype else total.to(dtype)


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
        shared: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        weight: torch.Tensor | None = None,
        eps: float = 0.0,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """The node: ``(normed, residual_out)``.

        ``routed`` and ``shared`` are this rank's *partial* sums. Adding them
        before the reduce is what makes one collective instead of two: both are
        only ever summed over ranks.

        ``residual`` is optional because the seam that calls this does not
        always hold a plain residual stream. The MoE layer's late all-reduce is
        exactly where the two partials meet, and the residual it would add into
        is mHC's four-stream mix, owned by the layer's seam kernels — so it asks
        for the collective alone and gets ``normed=None``. A caller that does
        hold a plain residual gets the whole chain.
        """
        if residual is None:
            from vllm.distributed.parallel_state import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
                get_tp_group,
            )

            # Nothing is narrowed to fp32 here: `moe_all_reduce` accumulates in
            # fp32 itself and `_in_routed_dtype` puts the caller's dtype back,
            # which is what stops a fused MoE layer from silently emitting fp32.
            partial = routed if shared is None else combine_partials(routed, shared)
            logger.info_once(
                "MoE finalize as a peer collective: %d partial(s), one reduce "
                "per layer.",
                1 if shared is None else 2,
            )
            return None, _in_routed_dtype(
                moe_all_reduce(
                    partial,
                    tp_rank=get_tensor_model_parallel_rank(),
                    tp_size=get_tensor_model_parallel_world_size(),
                    process_group=get_tp_group().cpu_group,
                ),
                routed.dtype,
            )

        return moe_finalize_ar(routed, shared, residual, weight, eps)
