# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Octave shadow tables must forget externally overwritten KV blocks/slots."""

from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector import utils as kv_utils
from vllm.distributed.kv_transfer.kv_connector.utils import (
    copy_kv_blocks,
    invalidate_kv_cache_shadow_blocks_for_layers,
    invalidate_kv_cache_shadow_slots,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
    MooncakeConnectorMetadata,
)
from vllm.v1.attention.ops.rocm_octave import (
    invalidate_shadow_blocks,
    invalidate_shadow_slots,
    shadow_block_size,
)
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.kv_offload.base import GPULoadStoreSpec
from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace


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
    wtags[reused_slot & (entries - 1)] = reused_slot
    stags[reused_slot & (sink_entries - 1)] = reused_slot
    assert int(wtags[reused_slot & (entries - 1)]) == reused_slot

    invalidate_shadow_blocks(wtags, stags, [3], block_size)

    assert int(wtags[reused_slot & (entries - 1)]) != reused_slot
    assert int(stags[reused_slot & (sink_entries - 1)]) != reused_slot


@pytest.mark.cpu_test
def test_invalidate_shadow_blocks_rejects_invalid_tables_and_ratio():
    wtags = torch.zeros(3, dtype=torch.int32)
    stags = torch.zeros(4, dtype=torch.int32)
    with pytest.raises(ValueError, match="power-of-two"):
        invalidate_shadow_blocks(wtags, stags, [0], 2)
    with pytest.raises(ValueError, match="block_size"):
        invalidate_shadow_blocks(torch.zeros(4, dtype=torch.int32), stags, [0], 0)
    with pytest.raises(ValueError, match="kernel_blocks_per_logical"):
        invalidate_shadow_blocks(
            torch.zeros(4, dtype=torch.int32), stags, [0], 2, 0
        )
    with pytest.raises(ValueError, match="non-negative"):
        invalidate_shadow_blocks(
            torch.zeros(4, dtype=torch.int32), stags, [-1], 2
        )


@pytest.mark.cpu_test
def test_invalidate_shadow_blocks_expands_logical_to_kernel_blocks():
    entries = 512
    sink_entries = 512
    block_size = 8
    wtags = torch.zeros(entries, dtype=torch.int32)
    stags = torch.zeros(sink_entries, dtype=torch.int32)
    # Logical block 2 with ratio 3 covers kernel blocks 6, 7, 8.
    invalidate_shadow_blocks(
        wtags, stags, [2], block_size, kernel_blocks_per_logical=3
    )
    expected = torch.zeros(entries, dtype=torch.bool)
    expected[6 * block_size : 9 * block_size] = True
    assert torch.equal(wtags == -1, expected)
    assert torch.equal(stags == -1, expected)


@pytest.mark.cpu_test
def test_invalidate_shadow_slots_clears_only_mapped_slots():
    wtags = torch.full((64,), 7, dtype=torch.int32)
    stags = torch.full((16,), 7, dtype=torch.int32)
    slot_mapping = torch.tensor([53, -1, 197], dtype=torch.int64)
    invalidate_shadow_slots(wtags, stags, slot_mapping)
    assert wtags[53 & 63] == -1
    assert wtags[197 & 63] == -1
    assert stags[53 & 15] == -1
    assert stags[197 & 15] == -1
    assert wtags[0] == 7 and stags[0] == 7


@pytest.mark.cpu_test
def test_shadow_block_size_contract_uses_kernel_block_dim():
    kv_cache = torch.empty((8, 1, 2112, 248), dtype=torch.uint8)
    assert shadow_block_size(kv_cache) == 2112
    with pytest.raises(ValueError, match="at least 3 dims"):
        shadow_block_size(torch.empty((4, 8), dtype=torch.uint8))
    with pytest.raises(ValueError, match="positive"):
        shadow_block_size(torch.empty((4, 1, 0, 8), dtype=torch.uint8))


@pytest.mark.cpu_test
def test_qsa_attention_delegates_invalidation_with_kv_cache_block_size():
    try:
        from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAAttention
    except ImportError as exc:
        pytest.skip(f"Qwen4 QSA test needs torchvision in this CPU venv: {exc}")

    seen: list[tuple[list[int], int, int]] = []

    class Impl:
        octave_fmt = object()

        def invalidate_octave_shadow_blocks(
            self,
            block_ids: list[int],
            block_size: int,
            *,
            kernel_blocks_per_logical: int = 1,
        ) -> None:
            seen.append((list(block_ids), block_size, kernel_blocks_per_logical))

    layer = SimpleNamespace(
        impl=Impl(),
        kv_cache=torch.empty((8, 1, 2112, 248), dtype=torch.uint8),
    )
    Qwen4ExpQSAAttention.invalidate_kv_cache_shadow(
        layer, [2, 7], kernel_blocks_per_logical=2
    )
    assert seen == [([2, 7], 2112, 2)]


@pytest.mark.cpu_test
def test_mooncake_load_invalidates_received_blocks_before_worker_load():
    events: list[tuple[str, object]] = []
    calls: dict[str, list[int]] = {"g0": [], "g1": [], "other": []}

    def make_layer(tag: str):
        def invalidate(block_ids: list[int], **kwargs):
            assert kwargs.get("kernel_blocks_per_logical", 1) == 1
            events.append(("invalidate", tag))
            calls[tag].extend(block_ids)

        return SimpleNamespace(invalidate_kv_cache_shadow=invalidate)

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
        _physical_blocks_per_logical_kv_block = 1

        def start_load_kv(self, meta):
            events.append(("start_load_kv", meta))
            worker_loads.append(meta)

    connector = object.__new__(MooncakeConnector)
    connector.connector_worker = Worker()
    connector._connector_metadata = metadata
    connector._kv_cache_config = kv_cache_config
    connector.start_load_kv(forward_context)

    assert calls == {"g0": [3, 4], "g1": [9, 10], "other": []}
    assert worker_loads == [metadata]
    assert events == [
        ("invalidate", "g0"),
        ("invalidate", "g1"),
        ("start_load_kv", metadata),
    ]


@pytest.mark.cpu_test
def test_mooncake_load_rejects_out_of_range_block_group_and_ratio():
    class Layer:
        def invalidate_kv_cache_shadow(self, block_ids, *, kernel_blocks_per_logical):
            raise AssertionError("must not invalidate on rejected metadata")

    forward_context = SimpleNamespace(
        no_compile_layers={"model.layers.0.attn": Layer()}
    )
    kv_cache_config = SimpleNamespace(
        transfer_groups=(0,),
        transfer_group_index_by_layer={"model.layers.0.attn": 0},
    )
    metadata = MooncakeConnectorMetadata()
    metadata.reqs_to_recv["remote"]["req"] = SimpleNamespace(
        local_block_ids=[[1], [2]]
    )
    worker_started = []

    class Worker:
        _physical_blocks_per_logical_kv_block = 1

        def start_load_kv(self, meta):
            worker_started.append(meta)

    connector = object.__new__(MooncakeConnector)
    connector.connector_worker = Worker()
    connector._connector_metadata = metadata
    connector._kv_cache_config = kv_cache_config
    with pytest.raises(ValueError, match="block group 1"):
        connector.start_load_kv(forward_context)
    assert worker_started == []

    metadata.reqs_to_recv["remote"]["req"] = SimpleNamespace(local_block_ids=[[1]])
    connector.connector_worker._physical_blocks_per_logical_kv_block = 2
    with pytest.raises(AssertionError, match="1:1"):
        connector.start_load_kv(forward_context)
    assert worker_started == []


@pytest.mark.cpu_test
def test_kv_layer_helpers_dispatch_and_skip_default_noop():
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

    class NoopLayer(AttentionLayerBase):
        def get_attn_backend(self):
            raise NotImplementedError

        def get_kv_cache_config(self, vllm_config):
            raise NotImplementedError

    calls = []
    def record(ids, *, kernel_blocks_per_logical):
        calls.append((list(ids), kernel_blocks_per_logical))

    fake = SimpleNamespace(
        kv_cache=torch.empty((8, 1, 16, 8), dtype=torch.uint8),
        invalidate_kv_cache_shadow=record,
    )
    layers = [NoopLayer(), fake]
    invalidate_kv_cache_shadow_blocks_for_layers(
        layers, [4, 5], kernel_blocks_per_logical=2
    )
    assert calls == [([4, 5], 2)]

    slots = torch.tensor([3, 7], dtype=torch.int64)
    slot_calls = []
    fake_slots = SimpleNamespace(
        invalidate_kv_cache_shadow_slots=lambda mapping: slot_calls.append(mapping)
    )
    invalidate_kv_cache_shadow_slots(
        SimpleNamespace(no_compile_layers={"layer": fake_slots}), slots
    )
    assert slot_calls == [slots]


@pytest.mark.cpu_test
def test_copy_kv_cache_blocks_inplace_invalidates_dst_blocks(monkeypatch):
    import vllm.v1.worker.utils as worker_utils

    monkeypatch.setattr(
        worker_utils,
        "async_tensor_h2d",
        lambda data, device=None: torch.as_tensor(data, device=device),
    )
    cache = torch.zeros((4, 1, 16, 8), dtype=torch.uint8)
    cache[0].fill_(7)
    cache[2].fill_(1)
    invalidated: list[list[int]] = []
    copy_kv_cache_blocks_inplace(
        [cache],
        4,
        [KVCacheBlockCopy(0, 2)],
        invalidate_shadow_blocks=lambda block_ids: invalidated.append(block_ids),
    )
    assert invalidated == [[2]]
    assert torch.equal(cache[2], cache[0])


@pytest.mark.cpu_test
def test_copy_kv_blocks_invalidates_dst_only_on_h2d(monkeypatch):
    copied: list[str] = []

    class FakePlatform:
        @staticmethod
        def insert_blocks_to_device(src, dst, src_idx, dst_idx):
            copied.append("h2d")
            dst[dst_idx] = src[src_idx]

        @staticmethod
        def swap_out_blocks_to_host(src, dst, src_idx, dst_idx):
            copied.append("d2h")
            dst[dst_idx] = src[src_idx]

    monkeypatch.setattr(kv_utils, "current_platform", FakePlatform())
    src_edge = torch.zeros((4, 1, 2, 4), dtype=torch.uint8)
    src_host = torch.zeros_like(src_edge)
    src_edge[1].fill_(5)
    invalidated: list[list[int]] = []
    callback = lambda block_ids: invalidated.append(block_ids)  # noqa: E731
    copy_kv_blocks(
        {"layer": src_host},
        {"layer": src_edge},
        [0],
        [3],
        "h2d",
        invalidate_dst=callback,
    )
    assert copied == ["h2d"]
    assert invalidated == [[3]]
    assert torch.equal(src_edge[3], src_host[0])

    copy_kv_blocks(
        {"layer": src_edge},
        {"layer": src_host},
        [1],
        [2],
        "d2h",
        invalidate_dst=callback,
    )
    assert copied == ["h2d", "d2h"]
    assert invalidated == [[3]]


@pytest.mark.cpu_test
def test_offloading_load_invalidates_dst_blocks_by_group():
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        _invalidate_offloading_load_shadows,
    )

    calls = []

    class Layer:
        def invalidate_kv_cache_shadow(
            self, block_ids, *, kernel_blocks_per_logical=1
        ):
            calls.append((list(block_ids), kernel_blocks_per_logical))

    fake_layer = Layer()
    forward_context = SimpleNamespace(
        no_compile_layers={"model.layers.0.attn": fake_layer}
    )
    kv_cache_config = SimpleNamespace(
        num_blocks=4,
        transfer_groups=(0, 1),
        transfer_group_ids=(0, 1),
        transfer_group_index_by_layer={"model.layers.0.attn": 0},
        prefix_cacheable_group_ids=(0, 1),
        prefix_cacheable_groups=(),
        hisparse_host_num_blocks=None,
    )
    fake_layer.kv_cache = torch.empty((4, 1, 16, 8), dtype=torch.uint8)
    dst_spec = GPULoadStoreSpec(
        block_ids=[3, 2, 5], group_sizes=[2, 1], block_indices=[0, 0]
    )
    jobs = {0: SimpleNamespace(dst_spec=dst_spec)}
    _invalidate_offloading_load_shadows(forward_context, kv_cache_config, jobs)
    assert calls == [([3, 2], 1)]
    # Mismatched group count is refused rather than silently skipped.
    bad_spec = GPULoadStoreSpec(
        block_ids=[3], group_sizes=[1], block_indices=[0]
    )
    with pytest.raises(ValueError, match="group sizes"):
        _invalidate_offloading_load_shadows(
            forward_context, kv_cache_config, {0: SimpleNamespace(dst_spec=bad_spec)}
        )


@pytest.mark.cpu_test
def test_nixl_received_blocks_map_to_kernel_blocks_and_invalidate():
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
            NixlBaseConnector,
        )
    except ImportError as exc:
        pytest.skip(f"NIXL connector dependencies unavailable: {exc}")

    calls = []

    class Layer:
        def invalidate_kv_cache_shadow(self, block_ids, **kwargs):
            assert kwargs.get("kernel_blocks_per_logical", 1) == 1
            calls.append(list(block_ids))

    metadata = SimpleNamespace(
        reqs_to_recv={
            "req": SimpleNamespace(local_block_ids=[[4], [7]]),
        }
    )
    worker = SimpleNamespace(
        _physical_blocks_per_logical_kv_block=2,
        _logical_to_kernel_block_ids=lambda ids, ratio: [
            [int(b) * ratio + j for b in group for j in range(ratio)]
            if i == 0
            else list(group)
            for i, group in enumerate(ids)
        ],
    )
    connector = SimpleNamespace(
        connector_worker=worker,
        _kv_cache_config=SimpleNamespace(
            transfer_groups=(0, 1),
            transfer_group_index_by_layer={"model.layers.0.attn": 0},
        ),
    )
    forward_context = SimpleNamespace(
        no_compile_layers={"model.layers.0.attn": Layer()}
    )
    NixlBaseConnector._invalidate_received_shadow_blocks(
        connector, forward_context, metadata
    )
    assert calls == [[8, 9]]
