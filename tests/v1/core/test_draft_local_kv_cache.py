# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The drafter's own KV cache: grouping split + private pool (is_draft_group).

A DFlash/EAGLE drafter's layers used to join the target's grouping and
page-size unification, which degenerated the target's grouping to one
group per layer and inflated every page to the drafter's per-token KV.
These tests pin the split: the target groups as if the drafter were
absent, the drafter's groups carry is_draft_group and draw from their own
budget-bounded block-id space, and nothing changes without a drafter.
"""
from types import SimpleNamespace

import torch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    get_kv_cache_capacity,
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import get_manager_for_kv_cache_spec
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheGroupRole,
    MambaSpec,
    SlidingWindowSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout


def _full_spec(block_size=16, num_kv_heads=2, head_size=64):
    return FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.bfloat16,
    )


def _swa_spec(block_size=16, num_kv_heads=2, head_size=64, sliding_window=64):
    return SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.bfloat16,
        sliding_window=sliding_window,
    )


def _mamba_spec(block_size=16, num_speculative_blocks=0):
    return MambaSpec(
        shapes=((8, 4), (2, 4, 4)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=block_size,
        mamba_cache_mode="align",
        num_speculative_blocks=num_speculative_blocks,
    )


def _grouping_config(target_layers, draft_layers, *, with_drafter=True):
    """A grouping config shaped like qwen3.6-35b-a3b + DFlash, in miniature."""
    spec_config = None
    if with_drafter:
        spec_config = SimpleNamespace(
            method="dflash",
            use_eagle=lambda: True,
            use_eagle_block_drop=lambda: True,
            draft_model_config=SimpleNamespace(
                get_total_num_hidden_layers=lambda: draft_layers
            ),
            num_speculative_tokens=4,
            num_speculative_tokens_per_batch_size=None,
        )
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=False, max_num_seqs=256
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
            prefix_cache_retention_interval=0,
            mamba_cache_mode="align",
            use_replayssm=False,
            num_gpu_blocks_override=None,
        ),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen3_5_moe"),
            get_total_num_hidden_layers=lambda: target_layers,
            max_model_len=1024,
        ),
        speculative_config=spec_config,
        num_speculative_tokens=spec_config.num_speculative_tokens if spec_config else 0,
        max_in_flight_tokens=64,
    )


def _hybrid_specs(target_layers, draft_layers):
    """3 GDN + 1 full per target pattern piece, then the drafter's 5 SWA + 1 full.

    ``target_layers`` target layers alternating GDN/full like the real
    3:1 hybrid, and ``draft_layers`` drafter layers (5 sliding + 1 full).
    """
    specs = {}
    for i in range(target_layers):
        name = f"model.layers.{i}.self_attn"
        specs[name] = _mamba_spec() if i % 4 else _full_spec()
    for i in range(draft_layers):
        name = f"draft.model.layers.{i}.self_attn"
        specs[name] = _swa_spec() if i < draft_layers - 1 else _full_spec(
            num_kv_heads=8
        )
    return specs


def test_drafter_split_restores_target_grouping():
    # Target: 8 layers (6 GDN + 2 full) would group into 2 groups of 4 on
    # its own; with the drafter's 2 layers (bucket sizes 1) in the same
    # grouping the min bucket forces group_size=1 and every layer becomes
    # its own group. The split must keep the target's grouping intact and
    # park the drafter's layers in their own is_draft_group groups.
    config = _grouping_config(target_layers=8, draft_layers=2)
    specs = _hybrid_specs(target_layers=8, draft_layers=2)

    groups = get_kv_cache_groups(config, specs)

    target_groups = [g for g in groups if not g.is_draft_group]
    draft_groups = [g for g in groups if g.is_draft_group]
    assert draft_groups, "the drafter's layers must land in draft groups"
    draft_names = {n for g in draft_groups for n in g.layer_names}
    assert draft_names == {"draft.model.layers.0.self_attn",
                           "draft.model.layers.1.self_attn"}
    # The target's layers are grouped together, not one group per layer.
    target_names = {n for g in target_groups for n in g.layer_names}
    assert len(target_names) == 8
    assert max(len(g.layer_names) for g in target_groups) > 1
    # And no group mixes target and drafter layers.
    for group in groups:
        names = set(group.layer_names)
        assert names <= target_names or names <= draft_names


def test_drafter_pool_is_separate_and_budgeted():
    config = _grouping_config(target_layers=8, draft_layers=2)
    specs = _hybrid_specs(target_layers=8, draft_layers=2)
    groups = get_kv_cache_groups(config, specs)

    available_memory = 512 * 1024 * 1024
    cfg = get_kv_cache_config_from_groups(config, groups, available_memory)

    assert cfg.draft_num_blocks is not None and cfg.draft_num_blocks > 0
    draft_tensors = [t for t in cfg.kv_cache_tensors if t.draft_resident]
    shared_tensors = [t for t in cfg.kv_cache_tensors if not t.draft_resident]
    assert draft_tensors and shared_tensors
    # The drafter's tensors live in their own region of the single backing
    # allocation (one allocation: transfer connectors register one region).
    assert all(t.size == cfg.kv_cache_tensors[0].size for t in cfg.kv_cache_tensors)
    target_region_end = max(
        t.offset + t.layer_stride * len(t.layers) for t in shared_tensors
    )
    assert all(t.offset >= target_region_end for t in draft_tensors)
    # Block-id spaces are disjoint: the drafter's ids index its own region.
    for tensor in draft_tensors:
        assert cfg.num_blocks_of(tensor) == cfg.draft_num_blocks
    for tensor in shared_tensors:
        assert cfg.num_blocks_of(tensor) == cfg.num_blocks
    # The concurrency metric counts only the shared pool: the drafter's
    # budget-bounded pool never blocks admission.
    _, max_concurrency = get_kv_cache_capacity(config, cfg)
    assert max_concurrency > 0


def test_split_is_noop_without_spec_decode():
    config = _grouping_config(
        target_layers=8, draft_layers=2, with_drafter=False
    )
    specs = _hybrid_specs(target_layers=8, draft_layers=2)

    groups = get_kv_cache_groups(config, specs)

    assert not any(g.is_draft_group for g in groups)
    cfg = get_kv_cache_config_from_groups(
        config, groups, 512 * 1024 * 1024
    )
    assert cfg.draft_num_blocks is None
    assert not any(t.draft_resident for t in cfg.kv_cache_tensors)


def test_mamba_scratch_width_follows_the_planned_hint():
    spec = _mamba_spec(num_speculative_blocks=8)
    pool = BlockPool(
        num_gpu_blocks=64,
        enable_caching=False,
        hash_block_size=16,
        enable_kv_cache_events=False,
        metrics_collector=None,
    )
    manager = get_manager_for_kv_cache_spec(
        kv_cache_spec=spec,
        max_in_flight_tokens=64,
        max_model_len=1024,
        block_pool=pool,
        role=KVCacheGroupRole.DEFAULT,
        enable_caching=False,
        kv_cache_group_id=0,
        dcp_world_size=1,
        pcp_world_size=1,
        scheduler_block_size=16,
        needs_kv_cache_zeroing=True,
    )
    # A step that plans no speculation reserves no scratch at all...
    manager.set_spec_scratch_hint(0)
    assert manager._plan_scratch_width("r1") == (0, 0)
    # ...probes (get_num_blocks_to_allocate) must NOT adopt the width, or a
    # request whose allocation is deferred would carry a phantom width...
    assert manager.held_spec_scratch_width("r1") == 0
    # ...a later drafting step grows the row (append-only), once, on the REAL
    # allocation...
    manager.set_spec_scratch_hint(8)
    assert manager._plan_scratch_width("r1") == (8, 8)
    assert manager.held_spec_scratch_width("r1") == 0
    assert manager._adopt_scratch_width("r1") == (8, 8)
    assert manager.held_spec_scratch_width("r1") == 8
    # ...and the width never shrinks below what the row carries.
    manager.set_spec_scratch_hint(0)
    assert manager._adopt_scratch_width("r1") == (8, 0)
