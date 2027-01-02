# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import abstractmethod
from collections.abc import Iterable
from math import lcm

import torch

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.registry import (
    MAMBA_TYPE_TO_BACKEND_MAP,
    MambaAttentionBackendEnum,
)
from vllm.v1.attention.selector import get_mamba_attn_backend
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

# `MambaSpec.mamba_type` and the worker/model per-type hooks
# (`IsHybrid.get_mamba_state_copy_funcs`, `MambaStateCopyFuncsByType`) use the
# legacy string mamba types as their canonical key. Map backend enum members
# back to those strings so layers may return either representation.
_LEGACY_MAMBA_TYPE_BY_BACKEND = {
    MambaAttentionBackendEnum[backend_name]: mamba_type
    for mamba_type, backend_name in MAMBA_TYPE_TO_BACKEND_MAP.items()
}


def _mamba_type_to_str(mamba_type: MambaAttentionBackendEnum | str) -> str:
    """Normalize a mamba type to the legacy string used by specs and hooks."""
    if isinstance(mamba_type, str):
        return mamba_type
    try:
        return _LEGACY_MAMBA_TYPE_BY_BACKEND[mamba_type]
    except KeyError:
        raise ValueError(
            f"Unsupported mamba attention backend type: {mamba_type!r}. Valid "
            f"backends are: {list(_LEGACY_MAMBA_TYPE_BY_BACKEND)}"
        ) from None


class MambaBase(AttentionLayerBase):
    """
    Base class for Mamba-like layers which support the v1 engine.
    Inherit from this class if you implement a custom layer.
    """

    # Contains the KV cache (mamba state) for the layer
    # in the shape specified by `self.get_state_shape`.
    kv_cache: tuple[torch.Tensor, ...]

    @abstractmethod
    def get_state_shape(self) -> Iterable[tuple[int, ...]]:
        """
        Defines the shape of the state.
        For mamba layers this is usually a (conv_state, ssm_state) tuple.
        In this case, returns (conv_state_shape, ssm_state_shape).
        """
        pass

    @property
    @abstractmethod
    def mamba_type(self) -> MambaAttentionBackendEnum | str:
        pass

    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        """Whether every TP rank holds the full mamba state.

        Defaults to False (state sharded across TP ranks, e.g. GDN). Layers
        whose state is replicated on every rank (e.g. the PLE short-conv
        state) override this to return True.
        """
        return False

    @abstractmethod
    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        pass

    def get_cache_checkpoint_alignment(self) -> int | None:
        """Token alignment of the prefill checkpoint offsets this layer can
        export from inside a single forward pass, or ``None`` if it cannot.

        Used by `get_kv_cache_checkpoint_alignment` and the Mamba prefill
        checkpoint metadata builder.
        """
        return None

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        mamba_block_size = vllm_config.cache_config.mamba_block_size
        page_size_padded = vllm_config.cache_config.mamba_page_size_padded
        return MambaSpec(
            shapes=self.get_state_shape(),
            dtypes=self.get_state_dtype(),
            block_size=mamba_block_size,
            page_size_padded=page_size_padded,
            # Keep spec.mamba_type a legacy string so string-keyed worker and
            # model hooks stay compatible even when a layer returns an enum.
            mamba_type=_mamba_type_to_str(self.mamba_type),
            mamba_cache_mode=vllm_config.cache_config.mamba_cache_mode,
            num_speculative_blocks=(
                vllm_config.speculative_config.num_speculative_tokens
                if vllm_config.speculative_config
                else 0
            ),
            tp_replicated=self.is_kv_cache_tp_replicated,
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        """Get the attention backend class for this Mamba layer."""
        return get_mamba_attn_backend(self.mamba_type)


def _get_mamba_layers(vllm_config: VllmConfig) -> dict[str, MambaBase]:
    """Registered Mamba layers, tolerating partial configs in unit tests."""
    compilation_config = getattr(vllm_config, "compilation_config", None)
    if getattr(compilation_config, "static_forward_context", None) is None:
        return {}
    return get_layers_from_vllm_config(
        vllm_config,
        MambaBase,  # type: ignore[type-abstract]
    )


def get_kv_cache_checkpoint_alignment(vllm_config: VllmConfig) -> int | None:
    """Model-wide prefill checkpoint alignment shared by Mamba metadata
    builders, or ``None`` if prefix caching is disabled, no Mamba layers are
    registered, or any Mamba layer cannot export internal prefill checkpoints.
    """
    cache_config = getattr(vllm_config, "cache_config", None)
    if not getattr(cache_config, "enable_prefix_caching", False):
        return None
    layers = _get_mamba_layers(vllm_config).values()
    if not layers:
        return None
    alignment = 1
    for layer in layers:
        layer_alignment = layer.get_cache_checkpoint_alignment()
        if layer_alignment is None:
            return None
        alignment = lcm(alignment, layer_alignment)
    return alignment
