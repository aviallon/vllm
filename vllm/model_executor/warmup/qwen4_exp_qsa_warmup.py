# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Connect loaded Qwen4Exp QSA modules to their kernel-owned warmup."""

import sys
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

# The QSA implementation is platform-specific, and so is the warmup: a module
# name hardcoded to one platform skips the warmup entirely on the other.
_QSA_MODULES = (
    ("vllm.models.qwen4_exp.amd.qsa_indexer", "vllm.models.qwen4_exp.amd.qsa"),
    ("vllm.models.qwen4_exp.nvidia.qsa_indexer", "vllm.models.qwen4_exp.nvidia.qsa"),
)


def qsa_module_owners() -> tuple[str, str]:
    """The (indexer, attention) modules whose warmup this platform needs."""
    return _QSA_MODULES[0] if current_platform.is_rocm() else _QSA_MODULES[1]


def qwen4_exp_qsa_triton_warmup(worker: "Worker") -> None:
    """Warm every reachable QSA specialization of this platform.

    Both known oversights show up as `Triton kernel JIT compilation during
    inference` on a real prefill: a warmup bound to the other platform's module
    names, and kernels whose compile key carries a batch-dependent bound.
    """
    indexer_name, attention_name = qsa_module_owners()
    indexer_module = sys.modules.get(indexer_name)
    attn_module = sys.modules.get(attention_name)
    if indexer_module is None or attn_module is None:
        return
    indexer = None
    # First owner per KV dtype: `--kv-cache-dtype-skip-layers` can mix them.
    owners: dict[bool, torch.nn.Module] = {}
    for layer in worker.get_model().modules():
        if indexer is None and isinstance(layer, indexer_module.QSAIndexer):
            indexer = layer
        elif isinstance(layer, attn_module.Qwen4ExpQSAAttention):
            # An nvfp4 attention has its own decode kernel; the AMD impl has no
            # such attribute and always takes the Triton one.
            is_nvfp4 = getattr(layer.impl, "is_nvfp4", False)
            owners.setdefault(is_nvfp4, layer)
    if indexer is None:
        return

    runner = worker.model_runner

    def block_table_for(prefix: str) -> torch.Tensor:
        group_id = next(
            i
            for i, group in enumerate(runner.kv_cache_config.kv_cache_groups)
            if prefix in group.layer_names
        )
        return runner.block_tables.input_block_tables[group_id]

    if current_platform.is_rocm():
        _warm_amd(worker, indexer, owners.get(False), block_table_for)
    else:
        _warm_nvidia(worker, indexer, owners, block_table_for)


def _warm_amd(
    worker: "Worker",
    indexer: Any,
    owner: Any,
    block_table_for: Any,
) -> None:
    from vllm.models.qwen4_exp.amd.ops.qsa import (
        qsa_mqa_uses_aiter,
        warmup_qsa_select_paged_tokens,
        warmup_qsa_sparse_paged_attention,
    )

    k_cache = indexer.compressed_key_cache.kv_cache
    assert k_cache.numel()
    page_table = block_table_for(indexer.compressed_key_cache.prefix)
    if qsa_mqa_uses_aiter(k_cache, page_table):
        logger.info("Qwen4Exp QSA scoring is AITER's on this cache; not warmed.")
    else:
        logger.info(
            "Warmed up Qwen4Exp QSA selection kernels: %s.",
            warmup_qsa_select_paged_tokens(
                k_cache,
                page_table,
                num_heads=indexer.index_n_heads,
                head_dim=indexer.index_head_dim,
                compress_ratio=indexer.compress_ratio,
                token_topk=indexer.token_topk,
            ),
        )

    # An Octave cache runs the native HIP decode path instead of the Triton
    # attention, which the impl selects on the cache format.
    if owner is None or getattr(owner.impl, "octave_fmt", None) is not None:
        return
    kv_cache = owner.kv_cache
    assert kv_cache.numel()
    profiles = warmup_qsa_sparse_paged_attention(
        kv_cache,
        block_table_for(owner.layer_name),
        num_query_heads=owner.num_heads,
        selection_width=indexer.output_width,
        max_num_rows=worker.model_runner.max_num_tokens,
    )
    logger.info("Warmed up Qwen4Exp QSA sparse attention kernels: %s.", profiles)


def _warm_nvidia(
    worker: "Worker",
    indexer: Any,
    owners: dict[bool, torch.nn.Module],
    block_table_for: Any,
) -> None:
    runner = worker.model_runner

    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
        qsa_prefill_logits_width,
        use_gvr2_topk,
        warmup_gvr2_topk,
        warmup_qsa_mqa_paged_decode,
    )

    k_cache = indexer.compressed_key_cache.kv_cache
    assert k_cache.numel()
    profiles = warmup_qsa_mqa_paged_decode(
        k_cache,
        block_table_for(indexer.compressed_key_cache.prefix),
        num_heads=indexer.index_n_heads,
        head_dim=indexer.index_head_dim,
        max_decode_query_len=runner.decode_query_len,
        max_num_reqs=runner.max_num_reqs,
        max_num_batched_tokens=runner.max_num_tokens,
    )
    logger.info("Warmed up Qwen4Exp QSA decode kernels: %s.", profiles)

    # Pre-compile gvr_2 so neither CUDA-graph capture nor serving compiles it.
    block_topk = indexer.block_topk
    decode_width = (
        block_table_for(indexer.compressed_key_cache.prefix).shape[1] * k_cache.shape[1]
    )
    prefill_width = qsa_prefill_logits_width(
        worker.vllm_config.model_config.max_model_len,
        indexer.compress_ratio,
        decode_width,
    )
    # prefill_width is float4-aligned, so this only checks platform and k.
    if use_gvr2_topk(indexer.topk_backend, block_topk, prefill_width):
        warmup_gvr2_topk(
            indexer.topk_backend,
            block_topk,
            decode_width=decode_width,
            max_decode_rows=runner.max_num_reqs * runner.decode_query_len,
            prefill_width=prefill_width,
        )
        logger.info(
            "Warmed up Qwen4Exp QSA gvr_2 top-k (k=%d, decode width %d, "
            "prefill width %d).",
            block_topk,
            decode_width,
            prefill_width,
        )

    nvfp4_owner = owners.get(True)
    if nvfp4_owner is not None and current_platform.has_device_capability(110):
        from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton import (
            warmup_qsa_nvfp4_triton,
        )

        assert nvfp4_owner.kv_cache.numel()
        nvfp4_profiles = warmup_qsa_nvfp4_triton(
            nvfp4_owner.kv_cache,
            block_table_for(nvfp4_owner.layer_name),
            num_query_heads=nvfp4_owner.num_heads,
            block_topk=indexer.block_topk,
            compress_ratio=indexer.compress_ratio,
        )
        logger.info("Warmed up Qwen4Exp QSA NVFP4 kernels: %s.", nvfp4_profiles)

    owner = owners.get(False)
    if owner is None:
        return

    from vllm.models.qwen4_exp.nvidia.ops.qsa import (
        warmup_qsa_sparse_paged_attention,
    )

    kv_cache = owner.kv_cache
    assert kv_cache.numel()
    attention_profiles = warmup_qsa_sparse_paged_attention(
        kv_cache,
        block_table_for(owner.layer_name),
        num_query_heads=owner.num_heads,
        block_topk=indexer.block_topk,
        compress_ratio=indexer.compress_ratio,
    )
    logger.info(
        "Warmed up Qwen4Exp QSA sparse attention kernels: %s.",
        attention_profiles,
    )
    if owner.index_group is not None:
        hot_profiles = warmup_qsa_sparse_paged_attention(
            owner.impl.kv_view(owner.index_group.physical_kv_cache(0)),
            block_table_for(owner.layer_name),
            num_query_heads=owner.num_heads,
            block_topk=indexer.block_topk,
            compress_ratio=indexer.compress_ratio,
            physical_indices=True,
        )
        logger.info("Warmed up Qwen4Exp QSA HiSparse decode kernels: %s.", hot_profiles)
