# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the Qwen4 support-infrastructure hooks.

Covers env vars, platform PDL capability, shared helpers, the N2/N4/N9
modules and the mamba-specs platform hook added for the Qwen4 model port.
"""

from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.platforms.cuda import CudaPlatformBase
from vllm.platforms.interface import DeviceCapability, Platform
from vllm.utils.math_utils import cdiv


def test_new_env_defaults(monkeypatch):
    for name in (
        "VLLM_BATCH_INVARIANT",
        "VLLM_MOE_SKIP_PADDING",
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB",
    ):
        monkeypatch.delenv(name, raising=False)
    envs.disable_envs_cache()
    assert envs.VLLM_BATCH_INVARIANT is False
    assert envs.VLLM_MOE_SKIP_PADDING is True
    assert envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB == 512


def test_new_env_overrides(monkeypatch):
    envs.disable_envs_cache()
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "0")
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "123")
    assert envs.VLLM_BATCH_INVARIANT is True
    assert envs.VLLM_MOE_SKIP_PADDING is False
    assert envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB == 123


def test_platform_default_pdl_disabled():
    assert Platform.is_arch_support_pdl() is False


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        ((6, 1), False),  # Pascal
        ((8, 9), False),  # Ada
        ((9, 0), True),  # Hopper
    ],
)
def test_cuda_platform_pdl(monkeypatch, capability, expected):
    def fake_get_device_capability(cls, device_id: int = 0):
        return DeviceCapability(*capability)

    monkeypatch.setattr(
        CudaPlatformBase,
        "get_device_capability",
        classmethod(fake_get_device_capability),
    )
    cached = CudaPlatformBase.__dict__["is_arch_support_pdl"].__func__
    cached.cache_clear()
    try:
        assert CudaPlatformBase.is_arch_support_pdl() is expected
    finally:
        cached.cache_clear()


def test_null_block_id():
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

    assert NULL_BLOCK_ID == 0
    assert PAD_SLOT_ID == -1


def test_copy_weight_plain_and_byte_container_preserves_bytes():
    from vllm.model_executor.utils import _BYTE_CONTAINERS, copy_weight_

    assert {
        torch.uint8,
        torch.int8,
        torch.float8_e8m0fnu,
        torch.float4_e2m1fn_x2,
    } <= _BYTE_CONTAINERS

    dst = torch.zeros(4, dtype=torch.float16)
    src = torch.arange(4, dtype=torch.float16)
    assert copy_weight_(dst, src) is dst
    assert torch.equal(dst, src)

    raw = torch.tensor([0, 1, 127, 128, 254, 255], dtype=torch.uint8)
    scales = raw.view(torch.float8_e8m0fnu)
    dst_bytes = torch.zeros_like(raw)
    assert copy_weight_(dst_bytes, scales) is dst_bytes
    assert torch.equal(dst_bytes, raw)


def test_weights_already_processed_context():
    from vllm.model_executor.utils import (
        is_weights_pre_processed,
        weights_already_processed,
    )

    assert is_weights_pre_processed() is False
    with weights_already_processed():
        assert is_weights_pre_processed() is True
        with weights_already_processed():
            assert is_weights_pre_processed() is True
        assert is_weights_pre_processed() is True
    assert is_weights_pre_processed() is False


def test_quantize_method_base_new_attributes():
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

    class _Method(QuantizeMethodBase):
        def create_weights(self, layer, *args, **kwargs):
            return None

        def apply(self, layer, *args, **kwargs):
            return torch.empty(0)

    method = _Method()
    assert method.requires_device_loading is True
    assert method.uses_meta_device is False
    assert method.supports_pre_processed_weights is False


def test_flashinfer_topk_gvr2_stub():
    from vllm.utils.flashinfer import has_flashinfer_topk_varlen_gvr2

    assert has_flashinfer_topk_varlen_gvr2() is False


def test_sequence_parallel_shims(monkeypatch):
    from vllm.models.common.ops import sequence_parallel as sp

    assert sp.is_sequence_parallel_active(False, 8) is False

    monkeypatch.setattr(sp, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(sp, "get_tensor_model_parallel_rank", lambda: 1)
    sp.is_sequence_parallel_active.cache_clear()
    assert sp.is_sequence_parallel_active(True, 4) is True
    assert sp.is_sequence_parallel_active(True, 1) is False

    x = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    assert torch.equal(
        sp.sp_shard(x),
        torch.tensor([[6.0, 7.0], [8.0, 9.0], [0.0, 0.0]]),
    )
    assert sp.sp_padding_mask(None, x).tolist() == [False, False, True]
    sp.is_sequence_parallel_active.cache_clear()


def test_align_mamba_prefill_checkpoints():
    from vllm.model_executor.layers.mamba.checkpoint import (
        align_mamba_prefill_checkpoints,
    )

    assert align_mamba_prefill_checkpoints(None, ["a"]) is None
    assert align_mamba_prefill_checkpoints({}, ["a"]) is None
    checkpoints = {
        0: {"req-a": (3, 10), "req-b": (4, 11)},
        1: {"req-z": (1, 2)},
    }
    assert align_mamba_prefill_checkpoints(
        checkpoints, ["req-b", "req-x", "req-a"]
    ) == {0: {0: (4, 11), 2: (3, 10)}}
    assert align_mamba_prefill_checkpoints({0: {"req-z": (1, 2)}}, ["req-a"]) is None


def test_checkpoint_metadata_and_exporter_constructible():
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointExporter,
        MambaPrefillCheckpointMetadata,
    )

    metadata = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.zeros(2, dtype=torch.int32),
        state_indices=torch.zeros(2, dtype=torch.int32),
    )
    assert metadata.offsets is None
    assert metadata.query_lens is None
    assert MambaPrefillCheckpointExporter().state_len is None
    assert MambaPrefillCheckpointExporter(state_len=4).state_len == 4


def test_common_attention_metadata_mamba_checkpoints_field():
    from vllm.v1.attention.backend import CommonAttentionMetadata

    metadata = CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([1], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=1,
        block_table_tensor=torch.zeros((1, 1), dtype=torch.int32),
        slot_mapping=torch.zeros(1, dtype=torch.int64),
    )
    assert metadata.mamba_prefill_checkpoints is None
    updated = metadata.replace(mamba_prefill_checkpoints={0: (3, 4)})
    assert updated.mamba_prefill_checkpoints == {0: (3, 4)}


def test_mamba_prefill_checkpoint_builder_build():
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointBuilder,
    )
    from vllm.v1.attention.backend import CommonAttentionMetadata

    metadata = CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2, 5], dtype=torch.int32),
        seq_lens=torch.tensor([2, 3], dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=5,
        max_query_len=3,
        max_seq_len=3,
        block_table_tensor=torch.zeros((2, 1), dtype=torch.int32),
        slot_mapping=torch.zeros(5, dtype=torch.int64),
        mamba_prefill_checkpoints={1: (4, 7)},
    )
    builder = MambaPrefillCheckpointBuilder(
        SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=True)),
        4,
    )
    result = builder.build(metadata, [0, 1])
    assert result is not None
    assert result.offsets == [0, 4]
    assert result.query_lens == [2, 3]
    assert result.checkpoint_offsets.tolist() == [0, 4]
    assert result.state_indices.tolist() == [0, 7]
    assert builder.build(metadata, [0]) is None
    assert (
        builder.build(metadata.replace(mamba_prefill_checkpoints=None), [0, 1])
        is None
    )


def test_breakable_cudagraph_stub():
    from vllm.compilation.breakable_cudagraph import (
        eager_break_during_capture,
        is_breakable_cudagraph_enabled,
    )

    @eager_break_during_capture
    def add(a, b=1):
        return a + b

    assert add(2, b=3) == 5
    assert add.__name__ == "add"
    assert is_breakable_cudagraph_enabled() is False
    assert is_breakable_cudagraph_enabled(None) is False


def test_gpu_sync_debug_stub():
    from vllm.utils.gpu_sync_debug import enable_gpu_sync_check, gpu_sync_allowed

    assert enable_gpu_sync_check() is None
    with gpu_sync_allowed():
        pass
    with gpu_sync_allowed(first_only=True):
        pass


def test_triton_warmup_tensor(monkeypatch):
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        TritonWarmupTensor,
    )

    tensor = TritonWarmupTensor(torch.int32)
    assert tensor.dtype is torch.int32
    assert tensor.aligned is True
    assert tensor.shape == (1,)
    assert tensor.strides is None
    assert tensor.init == 0
    assert tensor.ptr_range_bytes == 0
    assert tensor.data_ptr() == 0
    assert tensor.ptr_range() == 0
    assert tensor.stride() == (1,)
    assert tensor.stride(0) == 1

    tensor = TritonWarmupTensor(
        torch.int32,
        aligned=False,
        shape=(2, 3),
        init=5,
        ptr_range_bytes=10,
    )
    assert tensor.data_ptr() == 1
    assert tensor.ptr_range() == 10
    assert tensor.stride() == (3, 1)
    assert tensor.stride(1) == 1

    tensor = TritonWarmupTensor(torch.int32, shape=(2, 3), strides=(4, 2))
    assert tensor.stride() == (4, 2)
    assert tensor.stride(0) == 4

    monkeypatch.setattr(
        "vllm.platforms._current_platform",
        SimpleNamespace(device_type="cuda"),
    )
    assert tensor.device == torch.device("cuda")


def _run_hybrid_config(monkeypatch, model_cls):
    import vllm.model_executor.models.config as models_config

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            use_mla=False,
            dtype=torch.float16,
            get_num_kv_heads=lambda parallel_config: 4,
            get_head_size=lambda: 128,
            architecture="Qwen4ExpForCausalLM",
        ),
        parallel_config=SimpleNamespace(),
        attention_config=SimpleNamespace(backend=None),
        cache_config=SimpleNamespace(
            cache_dtype="auto",
            mamba_cache_mode="none",
            block_size=None,
            mamba_page_size_padded=None,
            mamba_block_size=None,
        ),
    )
    monkeypatch.setattr(
        models_config.MambaModelConfig,
        "verify_and_update_config",
        lambda vllm_config: None,
    )
    monkeypatch.setattr(
        models_config,
        "current_platform",
        SimpleNamespace(is_device_capability_family=lambda capability: False),
    )
    monkeypatch.setattr(
        models_config,
        "ModelRegistry",
        SimpleNamespace(
            resolve_model_cls=lambda architecture, model_config=None: (
                model_cls,
                None,
            )
        ),
    )
    models_config.HybridAttentionMambaModelConfig.verify_and_update_config(config)
    return config


def test_mamba_specs_from_config_hook(monkeypatch):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    calls = {"specs": 0, "state": 0}

    class ModelCls:
        @classmethod
        def get_mamba_specs_from_config(cls, vllm_config):
            calls["specs"] += 1
            return [
                MambaSpec(
                    shapes=((2, 8),), dtypes=(torch.float16,), block_size=-1
                ),
                MambaSpec(
                    shapes=((4, 16),), dtypes=(torch.float16,), block_size=-1
                ),
            ]

        @classmethod
        def get_mamba_state_shape_from_config(cls, vllm_config):
            calls["state"] += 1
            raise AssertionError("state shape hook should not be used")

        @classmethod
        def get_mamba_state_dtype_from_config(cls, vllm_config):
            calls["state"] += 1
            raise AssertionError("state dtype hook should not be used")

    config = _run_hybrid_config(monkeypatch, ModelCls)
    assert calls == {"specs": 1, "state": 0}

    attn_page_size_1_token = FullAttentionSpec(
        block_size=1,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.float16,
    ).page_size_bytes
    mamba_page_size = 4 * 16 * 2
    expected_block_size = 16 * cdiv(mamba_page_size, 16 * attn_page_size_1_token)
    assert config.cache_config.block_size == expected_block_size
    assert (
        config.cache_config.mamba_page_size_padded
        == expected_block_size * attn_page_size_1_token
    )


def test_mamba_page_size_fallback_without_hook(monkeypatch):
    calls = {"state": 0}

    class ModelCls:
        @classmethod
        def get_mamba_state_shape_from_config(cls, vllm_config):
            calls["state"] += 1
            return ((2, 8),)

        @classmethod
        def get_mamba_state_dtype_from_config(cls, vllm_config):
            calls["state"] += 1
            return (torch.float16,)

    config = _run_hybrid_config(monkeypatch, ModelCls)
    assert calls["state"] == 2
    assert config.cache_config.block_size is not None
    assert config.cache_config.mamba_page_size_padded is not None
