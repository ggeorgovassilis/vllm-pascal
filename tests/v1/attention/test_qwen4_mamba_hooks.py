# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the Qwen4 Mamba hooks (M15/M16 of #54).

Covers enum/string ``mamba_type`` acceptance in the selector and ``MambaBase``,
``MambaSpec.mamba_type`` normalization, ``tp_replicated`` pass-through,
``get_cache_checkpoint_alignment`` + the module-level alignment helper, the
``short_conv_state_shape(num_spec=...)`` change and the short-conv state copy
function.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.mamba.abstract import (
    MambaBase,
    get_kv_cache_checkpoint_alignment,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaCopySpec,
    MambaStateCopyFuncCalculator,
    MambaStateCopyFuncsByType,
    MambaStateShapeCalculator,
    get_conv_copy_spec,
)
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
from vllm.v1.attention.backends.linear_attn import LinearAttentionBackend
from vllm.v1.attention.backends.mamba1_attn import Mamba1AttentionBackend
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionBackend
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionBackend
from vllm.v1.attention.selector import get_mamba_attn_backend
from vllm.v1.kv_cache_interface import MambaSpec

# ---------------------------------------------------------------------------
# Selector: enum and legacy string acceptance (M15)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "legacy_type,backend_enum,expected_backend",
    [
        ("mamba1", MambaAttentionBackendEnum.MAMBA1, Mamba1AttentionBackend),
        ("mamba2", MambaAttentionBackendEnum.MAMBA2, Mamba2AttentionBackend),
        (
            "short_conv",
            MambaAttentionBackendEnum.SHORT_CONV,
            ShortConvAttentionBackend,
        ),
        (
            "linear_attention",
            MambaAttentionBackendEnum.LINEAR,
            LinearAttentionBackend,
        ),
        ("gdn_attention", MambaAttentionBackendEnum.GDN_ATTN, GDNAttentionBackend),
    ],
)
def test_get_mamba_attn_backend_accepts_string_and_enum(
    legacy_type, backend_enum, expected_backend
):
    assert get_mamba_attn_backend(legacy_type) is expected_backend
    assert get_mamba_attn_backend(backend_enum) is expected_backend


def test_get_mamba_attn_backend_rejects_unknown_string():
    with pytest.raises(ValueError, match="no_such_mamba"):
        get_mamba_attn_backend("no_such_mamba")


# ---------------------------------------------------------------------------
# MambaBase enum/string handling, tp_replicated and checkpoint alignment (M15)
# ---------------------------------------------------------------------------


class _FakeMambaLayer(MambaBase):
    def __init__(
        self,
        mamba_type: MambaAttentionBackendEnum | str = "short_conv",
        *,
        alignment: int | None = None,
        tp_replicated: bool = False,
    ):
        self._mamba_type = mamba_type
        self._alignment = alignment
        self._tp_replicated = tp_replicated

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum | str:
        return self._mamba_type

    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        return self._tp_replicated

    def get_state_shape(self):
        return ((5, 16),)

    def get_state_dtype(self):
        return (torch.float16,)

    def get_cache_checkpoint_alignment(self) -> int | None:
        return self._alignment


def _spec_config() -> SimpleNamespace:
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            mamba_block_size=128,
            mamba_page_size_padded=None,
            mamba_cache_mode="align",
        ),
        speculative_config=None,
    )


def test_mamba_base_accepts_enum_and_string_mamba_type():
    string_layer = _FakeMambaLayer("short_conv")
    enum_layer = _FakeMambaLayer(MambaAttentionBackendEnum.SHORT_CONV)

    assert string_layer.get_attn_backend() is ShortConvAttentionBackend
    assert enum_layer.get_attn_backend() is ShortConvAttentionBackend

    for layer in (string_layer, enum_layer):
        spec = layer.get_kv_cache_spec(_spec_config())
        assert isinstance(spec, MambaSpec)
        # Specs keep the legacy string representation for string-keyed hooks.
        assert spec.mamba_type == "short_conv"
        assert isinstance(spec.mamba_type, str)


def test_mamba_base_tp_replicated_and_alignment_defaults():
    layer = _FakeMambaLayer(MambaAttentionBackendEnum.SHORT_CONV, tp_replicated=True)
    spec = layer.get_kv_cache_spec(_spec_config())
    assert spec.tp_replicated is True
    assert spec.mamba_type == "short_conv"

    default_layer = _FakeMambaLayer()
    assert default_layer.is_kv_cache_tp_replicated is False
    assert default_layer.get_cache_checkpoint_alignment() is None


def test_get_cache_checkpoint_alignment_default_is_none():
    assert _FakeMambaLayer().get_cache_checkpoint_alignment() is None


def _alignment_config(
    layers: dict[str, object],
    *,
    enable_prefix_caching: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=enable_prefix_caching),
        compilation_config=SimpleNamespace(static_forward_context=layers),
    )


def test_checkpoint_alignment_helper_lcm_of_layers():
    layers = {
        "layer.0": _FakeMambaLayer(alignment=4),
        "layer.1": _FakeMambaLayer(MambaAttentionBackendEnum.SHORT_CONV, alignment=6),
        # Non-Mamba layers are ignored by get_layers_from_vllm_config filtering.
        "other": SimpleNamespace(),
    }
    config = _alignment_config(layers)
    assert get_kv_cache_checkpoint_alignment(config) == 12


def test_checkpoint_alignment_helper_none_if_prefix_caching_disabled():
    layers = {"layer.0": _FakeMambaLayer(alignment=4)}
    config = _alignment_config(layers, enable_prefix_caching=False)
    assert get_kv_cache_checkpoint_alignment(config) is None


def test_checkpoint_alignment_helper_none_if_no_mamba_layers():
    config = _alignment_config({"other": SimpleNamespace()})
    assert get_kv_cache_checkpoint_alignment(config) is None


def test_checkpoint_alignment_helper_none_if_any_layer_cannot_export():
    layers = {
        "layer.0": _FakeMambaLayer(alignment=4),
        "layer.1": _FakeMambaLayer(alignment=None),
    }
    config = _alignment_config(layers)
    assert get_kv_cache_checkpoint_alignment(config) is None


def test_checkpoint_alignment_helper_tolerates_partial_configs():
    # No cache_config / enable_prefix_caching attribute.
    assert get_kv_cache_checkpoint_alignment(SimpleNamespace()) is None
    assert (
        get_kv_cache_checkpoint_alignment(
            SimpleNamespace(cache_config=SimpleNamespace())
        )
        is None
    )
    # Prefix caching enabled but no compilation_config/static_forward_context.
    assert (
        get_kv_cache_checkpoint_alignment(
            SimpleNamespace(
                cache_config=SimpleNamespace(enable_prefix_caching=True)
            )
        )
        is None
    )


# ---------------------------------------------------------------------------
# short_conv_state_shape(num_spec=...) and copy funcs (M16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tp_world_size,intermediate_size,conv_kernel,num_spec,expected",
    [
        (1, 32, 4, 0, ((3, 32),)),
        (1, 32, 4, 2, ((5, 32),)),
        (2, 32, 4, 1, ((4, 16),)),
        (1, 64, 2, 0, ((1, 64),)),
    ],
)
def test_short_conv_state_shape_num_spec(
    tp_world_size, intermediate_size, conv_kernel, num_spec, expected
):
    assert MambaStateShapeCalculator.short_conv_state_shape(
        tp_world_size=tp_world_size,
        intermediate_size=intermediate_size,
        conv_kernel=conv_kernel,
        num_spec=num_spec,
    ) == expected


def test_short_conv_state_copy_func():
    copy_funcs = MambaStateCopyFuncCalculator.short_conv_state_copy_func()
    assert copy_funcs == (get_conv_copy_spec,)

    # Mapping keys stay legacy strings for the worker/model per-type plumbing.
    mapping: MambaStateCopyFuncsByType = {"short_conv": copy_funcs}
    assert mapping["short_conv"] == (get_conv_copy_spec,)

    num_blocks = 12
    state = torch.arange(
        num_blocks * 5 * 2, dtype=torch.float16
    ).reshape(num_blocks, 5, 2)
    copy_spec = copy_funcs[0](state, [10, 11], 0, 2)
    expected_slice = state[10, 1:]
    assert isinstance(copy_spec, MambaCopySpec)
    assert copy_spec.start_addr == expected_slice.data_ptr()
    assert copy_spec.num_elements == expected_slice.numel()

    # Closing the accepted-token offset yields the full block window.
    full_spec = copy_funcs[0](state, [10, 11], 1, 1)
    assert full_spec.start_addr == state[11].data_ptr()
    assert full_spec.num_elements == state[11].numel()
