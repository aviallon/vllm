# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Null-block handling in QSA compressed-key slot mapping."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.qwen4_exp.common import qsa_indexer as qsa_common
from vllm.models.qwen4_exp.common.qsa_indexer import compressed_qsa_slot_mapping
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.backends.utils import PAD_SLOT_ID

requires_qsa_metadata_kernels = pytest.mark.skipif(
    not current_platform.is_cuda_alike() or not HAS_TRITON,
    reason="QSA metadata kernel requires CUDA or ROCm and Triton",
)


@pytest.mark.cpu_test
def test_compressed_slot_mapping_skips_null_block() -> None:
    block_table = torch.zeros((1, 1), dtype=torch.int32)
    token_to_req = torch.zeros(2, dtype=torch.int32)
    logical_positions = torch.tensor([3, 7], dtype=torch.int32)
    slots = compressed_qsa_slot_mapping(
        block_table, token_to_req, logical_positions, 4, 4
    )
    assert torch.equal(slots, torch.full_like(slots, PAD_SLOT_ID))


@pytest.mark.cpu_test
def test_compressed_slot_mapping_keeps_real_blocks_and_drops_padding() -> None:
    block_table = torch.tensor([[2], [0], [-1], [3]], dtype=torch.int32)
    token_to_req = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    logical_positions = torch.tensor([3, 3, 3, 7], dtype=torch.int32)
    slots = compressed_qsa_slot_mapping(
        block_table, token_to_req, logical_positions, 4, 4
    )
    assert slots.tolist() == [8, PAD_SLOT_ID, PAD_SLOT_ID, 13]


@pytest.mark.cpu_test
def test_build_qsa_metadata_torch_skips_null_block() -> None:
    num_tokens = 8
    query_start_loc = torch.tensor([0, num_tokens], dtype=torch.int32)
    common = SimpleNamespace(
        num_actual_tokens=num_tokens,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
        block_table_tensor=torch.zeros((1, 1), dtype=torch.int32),
        slot_mapping=torch.zeros(num_tokens, dtype=torch.int64),
        token_to_req_indices=lambda buffer: buffer.zero_(),
    )
    buffers = (
        torch.empty(num_tokens, dtype=torch.int32),
        torch.empty(num_tokens, dtype=torch.int64),
        torch.empty(num_tokens, dtype=torch.int32),
        torch.empty(num_tokens, dtype=torch.int64),
    )
    _, _, _, slot_mapping = qsa_common._build_qsa_metadata_torch(
        common, *buffers, storage_block_size=4, compress_ratio=4
    )
    expected = torch.full((num_tokens,), PAD_SLOT_ID, dtype=torch.int64)
    assert torch.equal(slot_mapping, expected)


@requires_qsa_metadata_kernels
def test_build_qsa_metadata_triton_skips_null_block() -> None:
    device = torch.device("cuda")
    num_tokens = 8
    query_start_loc = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
    common = SimpleNamespace(
        num_actual_tokens=num_tokens,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=torch.tensor([num_tokens], dtype=torch.int32, device=device),
        block_table_tensor=torch.zeros((1, 1), dtype=torch.int32, device=device),
        slot_mapping=torch.zeros(num_tokens, dtype=torch.int64, device=device),
        token_to_req_indices=lambda buffer: buffer.zero_(),
    )
    buffers = (
        torch.empty(num_tokens, dtype=torch.int32, device=device),
        torch.empty(num_tokens, dtype=torch.int64, device=device),
        torch.empty(num_tokens, dtype=torch.int32, device=device),
        torch.empty(num_tokens, dtype=torch.int64, device=device),
    )
    _, _, _, slot_mapping = qsa_common.build_qsa_metadata_triton(
        common, *buffers, storage_block_size=4, compress_ratio=4
    )
    expected = torch.full((num_tokens,), PAD_SLOT_ID, dtype=torch.int64, device=device)
    assert torch.equal(slot_mapping, expected)
