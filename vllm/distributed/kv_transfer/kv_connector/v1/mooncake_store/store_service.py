# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import queue
import time
from collections.abc import Callable
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import ReqMeta
from vllm.logger import init_logger

logger = init_logger(__name__)


# A single store RPC is bounded: the 0.3.14 ROCm build answers a 1088-key
# `batch_is_exist` with zeros (measured on aragorn: 136 keys -> 136/136 found,
# 1088 keys -> 0/1088), which makes the save dedup skip real writes and the
# lookup report a prefix the load then cannot read. Every call is therefore
# chunked, and the per-key results are concatenated in order.
_SYNC_DEBUG = os.getenv("VLLM_MOONCAKE_STORE_SYNC_DEBUG", "").strip() == "1"

MAX_KEYS_PER_RPC = 128


def _chunked(values: list, size: int) -> list[list]:
    return [values[i : i + size] for i in range(0, len(values), size)]


class MooncakeStoreService:
    """Own cache I/O queues; transfer threads retain CUDA buffer ownership."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self.save_queue: queue.Queue[ReqMeta | None] = queue.Queue()
        self.load_queue: queue.Queue[ReqMeta] = queue.Queue()

    @staticmethod
    def _validate_results(results: list[int], count: int) -> bool:
        if len(results) == count:
            return True
        logger.warning("Mooncake returned %d results for %d keys", len(results), count)
        return False

    def check_save_exists(self, keys: list[str]) -> list[int]:
        out: list[int] = []
        for chunk in _chunked(keys, MAX_KEYS_PER_RPC):
            results = self.store.batch_is_exist(chunk)
            if not self._validate_results(results, len(chunk)):
                return [-1] * len(keys)
            out.extend(results)
        return out

    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        replicate_config: Any,
    ) -> list[int]:
        out: list[int] = []
        for chunk_keys, chunk_addrs, chunk_sizes in zip(
            _chunked(keys, MAX_KEYS_PER_RPC),
            _chunked(addrs, MAX_KEYS_PER_RPC),
            _chunked(sizes, MAX_KEYS_PER_RPC),
            strict=True,
        ):
            results = self.store.batch_put_from_multi_buffers(
                chunk_keys, chunk_addrs, chunk_sizes, replicate_config
            )
            if not self._validate_results(results, len(chunk_keys)):
                return [-1] * len(keys)
            out.extend(results)
        return out

    def get(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]
    ) -> list[int]:
        out: list[int] = []
        for chunk_index, (chunk_keys, chunk_addrs, chunk_sizes) in enumerate(
            zip(
                _chunked(keys, MAX_KEYS_PER_RPC),
                _chunked(addrs, MAX_KEYS_PER_RPC),
                _chunked(sizes, MAX_KEYS_PER_RPC),
                strict=True,
            )
        ):
            chunk_start = time.perf_counter()
            results = self.store.batch_get_into_multi_buffers(
                chunk_keys, chunk_addrs, chunk_sizes
            )
            if _SYNC_DEBUG:
                logger.info(
                    "Mooncake get chunk %d: keys=%d bytes=%d took=%.3fs",
                    chunk_index,
                    len(chunk_keys),
                    sum(sum(size) for size in chunk_sizes),
                    time.perf_counter() - chunk_start,
                )
            if not self._validate_results(results, len(chunk_keys)):
                return [-1] * len(keys)
            out.extend(results)
        return out

    def lookup_exists(
        self, keys: list[str], exists_fn: Callable[[list[str]], list[int]]
    ) -> list[int]:
        out: list[int] = []
        for chunk in _chunked(keys, MAX_KEYS_PER_RPC):
            results = exists_fn(chunk)
            if not self._validate_results(results, len(chunk)):
                return [-1] * len(keys)
            out.extend(results)
        return out
