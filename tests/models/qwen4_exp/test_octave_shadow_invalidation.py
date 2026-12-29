# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Octave shadow tables must forget externally overwritten KV blocks."""

from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
    MooncakeConnectorMetadata,
)
from vllm.v1.attention.ops.rocm_octave import invalidate_shadow_blocks


@pytest.mark.cpu_test
def test_invalidate_shadow_blocks_clears_only_target_blocks():
    entries = 512
    sink_entries = 128
    block_size = 64
    wtags = torch.zeros(entries, dtype=torch.int32)
    stags = torch.zeros(sink_entries, dtype=torch.int32)

    invalidate_shadow_blocks(wtags, stags, [1, 3], block_size)

    cleared_window = torch.zeros(entries, dtype=torch.bool)
    cleared_window[64:128] = True
    cleared_window[192:256] = True
    assert torch.equal(wtags == -1, cleared_window)
    assert (wtags[~cleared_window] == 0).all()

    cleared_sink = torch.zeros(sink_entries, dtype=torch.bool)
    for block_id in (1, 3):
        start = block_id * block_size
        for slot in range(start, start + block_size):
            cleared_sink[slot & (sink_entries - 1)] = True
    assert torch.equal(stags == -1, cleared_sink)


@pytest.mark.cpu_test
def test_invalidation_breaks_stale_slot_match_after_block_reuse():
    entries = 64
    sink_entries = 16
    block_size = 16
    reused_slot = 3 * block_size + 5
    wtags = torch.full((entries,), -1, dtype=torch.int32)
    stags = torch.full((sink_entries,), -1, dtype=torch.int32)
    # The old local token in this slot left its shadow tag matching the slot.
    wtags[reused_slot & (entries - 1)] = reused_slot
    stags[reused_slot & (sink_entries - 1)] = reused_slot
    assert int(wtags[reused_slot & (entries - 1)]) == reused_slot

    invalidate_shadow_blocks(wtags, stags, [3], block_size)

    assert int(wtags[reused_slot & (entries - 1)]) != reused_slot
    assert int(stags[reused_slot & (sink_entries - 1)]) != reused_slot


@pytest.mark.cpu_test
def test_qsa_attention_delegates_invalidation_with_kv_cache_block_size():
    try:
        from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAAttention
    except ImportError as exc:
        pytest.skip(f"Qwen4 QSA dependencies unavailable: {exc}")

    seen: list[tuple[list[int], int]] = []

    class Impl:
        octave_fmt = object()

        def invalidate_octave_shadow_blocks(
            self, block_ids: list[int], block_size: int
        ) -> None:
            seen.append((list(block_ids), block_size))

    layer = SimpleNamespace(
        impl=Impl(),
        kv_cache=torch.empty((8, 1, 2112, 248), dtype=torch.uint8),
    )
    Qwen4ExpQSAAttention.invalidate_kv_cache_shadow(layer, [2, 7])
    assert seen == [([2, 7], 2112)]


@pytest.mark.cpu_test
def test_mooncake_load_invalidates_received_blocks_for_their_layers():
    calls: dict[str, list[int]] = {"g0": [], "g1": [], "other": []}

    def make_layer(tag: str):
        return SimpleNamespace(
            invalidate_kv_cache_shadow=lambda block_ids: calls[tag].extend(block_ids)
        )

    forward_context = SimpleNamespace(
        no_compile_layers={
            "model.layers.0.attn": make_layer("g0"),
            "model.layers.1.attn": make_layer("g1"),
            "model.layers.2.attn": make_layer("other"),
        }
    )
    kv_cache_config = SimpleNamespace(
        transfer_groups=(0, 1),
        transfer_group_index_by_layer={
            "model.layers.0.attn": 0,
            "model.layers.1.attn": 1,
        },
    )
    metadata = MooncakeConnectorMetadata()
    metadata.reqs_to_recv["remote-engine"]["req-a"] = SimpleNamespace(
        local_block_ids=[[3, 4], [9]]
    )
    metadata.reqs_to_recv["remote-engine"]["req-b"] = SimpleNamespace(
        local_block_ids=[[4], [10]]
    )
    worker_loads = []

    class Worker:
        def start_load_kv(self, meta):
            worker_loads.append(meta)

    connector = object.__new__(MooncakeConnector)
    connector.connector_worker = Worker()
    connector._connector_metadata = metadata
    connector._kv_cache_config = kv_cache_config
    connector.start_load_kv(forward_context)

    assert calls == {"g0": [3, 4], "g1": [9, 10], "other": []}
    assert worker_loads == [metadata]
