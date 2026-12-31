# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Base class for attention-like layers."""

from abc import ABC, abstractmethod

import torch

from vllm.config import VllmConfig
from vllm.v1.attention.backend import AttentionBackend, AttentionImpl
from vllm.v1.kv_cache_interface import KVCacheLayerConfig


class AttentionLayerBase(ABC):
    """Base class for attention-like layers (Attention, Mamba, etc.)
    that support the v1 engine.

    This provides a common interface for getting attention backends
    from different layer types.
    """

    impl: "AttentionImpl"
    supports_dcp: bool = True
    # Set by the speculator on its draft model's layers.
    is_draft_layer: bool = False
    # Name of the layer whose KV cache this layer reads instead of owning one.
    kv_sharing_target_layer_name: str | None = None

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        """Bind the allocated KV cache tensor to this layer.

        The default stores the cache view as-is; subclasses (e.g. Mamba)
        override this to unpack the raw buffer into per-state views.
        """
        self.kv_cache = kv_cache

    def invalidate_kv_cache_shadow(
        self, block_ids: list[int], *, kernel_blocks_per_logical: int = 1
    ) -> None:
        """Drop derived metadata for KV blocks overwritten by a KV connector."""
        return

    def invalidate_kv_cache_shadow_slots(self, slot_mapping: torch.Tensor) -> None:
        """Drop derived metadata for token slots written by a KV connector."""
        return

    @abstractmethod
    def get_attn_backend(self) -> type[AttentionBackend]:
        """Get the attention backend class for this layer."""
        pass

    @abstractmethod
    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig | None:
        """Get the KV cache config for this layer.
        May be None if the layer does not need KV cache.
        """
        pass
