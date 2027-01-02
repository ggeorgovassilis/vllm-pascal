# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Base class for attention-like layers."""

from abc import ABC, abstractmethod
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.v1.attention.backend import AttentionBackend, AttentionImpl
from vllm.v1.kv_cache_interface import KVCacheSpec


class AttentionLayerBase(ABC):
    """Base class for attention-like layers (Attention, Mamba, etc.)
    that support the v1 engine.

    This provides a common interface for getting attention backends
    from different layer types.
    """

    impl: "AttentionImpl"
    supports_dcp: bool = True
    # Upstream types this as `ParallelGroup | None`, but the fork does not have
    # `vllm.config.parallel.ParallelGroup` yet (it arrives with the deferred
    # M9/M10 KV-cache interface work). Keep the attribute permissive for now.
    parallel_group: Any = None
    # Set by the speculator on its draft model's layers.
    is_draft_layer: bool = False
    # Name of the layer whose KV cache this layer reads instead of owning one.
    kv_sharing_target_layer_name: str | None = None

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        """Bind the allocated KV cache tensor to this layer.

        The default stores the cache view as-is. Note that on this fork the
        worker's module-level `bind_kv_cache` helper
        (`vllm/v1/worker/utils.py`) binds the already-reshaped per-state tuple
        for Mamba-style layers; this method is only a default for layers that
        bind a single tensor.
        """
        self.kv_cache = kv_cache

    @abstractmethod
    def get_attn_backend(self) -> type[AttentionBackend]:
        """Get the attention backend class for this layer."""
        pass

    @abstractmethod
    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        """Get the KV cache spec for this layer.
        May be None if the layer does not need KV cache.

        Note: upstream renamed this to
        ``get_kv_cache_config(...) -> KVCacheLayerConfig``. That rewrite
        depends on the M9/M10 ``KVCacheLayerConfig`` / ``ManagerConfig``
        KV-cache interface changes, which are not part of this fork yet, so
        the fork keeps the ``KVCacheSpec | None`` contract until they land.
        """
        pass
