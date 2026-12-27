# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for ticket #11: Pascal/sm_61 guard bypasses.

These tests simulate an sm_61 device via monkeypatched platform capability
checks so they run without Pascal hardware (and without launching Triton
kernels). The shared-memory bound values come from offline sm_61 Triton 3.6
compile probes.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.config.cache import CacheConfig
from vllm.platforms.cuda import CudaPlatform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends import cuda_paged_attn, triton_attn
from vllm.v1.attention.backends.cuda_paged_attn import (
    CudaPagedAttentionBackend,
    CudaPagedAttentionImpl,
)
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
)
from vllm.v1.attention.ops import chunked_prefill_paged_decode as chunked
from vllm.v1.attention.ops import prefix_prefill
from vllm.v1.attention.ops import triton_prefill_attention as prefill_attention
from vllm.v1.attention.ops import triton_reshape_and_cache_flash as reshape
from vllm.v1.attention.ops import triton_unified_attention as unified


class FakeCudaPlatform:
    def __init__(self, capability: tuple[int, int] = (6, 1)):
        self._capability = DeviceCapability(*capability)

    def is_cuda(self) -> bool:
        return True

    def is_cuda_alike(self) -> bool:
        return True

    def is_rocm(self) -> bool:
        return False

    def get_device_capability(self, device_id: int = 0) -> DeviceCapability:
        return self._capability

    def has_device_capability(self, capability, device_id: int = 0) -> bool:
        if isinstance(capability, tuple):
            capability = DeviceCapability(*capability)
        elif isinstance(capability, int):
            capability = DeviceCapability(capability // 10, capability % 10)
        return self._capability >= capability

    def fp8_dtype(self) -> torch.dtype:
        return torch.float8_e4m3fn

    def supports_fp8(self) -> bool:
        return self._capability >= DeviceCapability(8, 9)


def _patch_cuda_capability(monkeypatch, capability: tuple[int, int]) -> None:
    monkeypatch.setattr(
        CudaPlatform,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(*capability)),
    )

    def fake_has_device_capability(cls, cap, device_id: int = 0) -> bool:
        if isinstance(cap, tuple):
            cap = DeviceCapability(*cap)
        elif isinstance(cap, int):
            cap = DeviceCapability(cap // 10, cap % 10)
        return DeviceCapability(*capability) >= cap

    monkeypatch.setattr(
        CudaPlatform, "has_device_capability", classmethod(fake_has_device_capability)
    )


@pytest.mark.parametrize(
    "head_padded,q_padded,block_size,element_size,expected",
    [
        # fp16 cases measured on sm_61 (all fit at or below 49,152 B).
        (128, 64, 32, 2, 49152),
        (128, 128, 32, 2, 81920),
        (256, 16, 32, 2, 49152),
        (256, 32, 32, 2, 65536),
        (128, 64, 16, 2, 40960),
        (128, 64, 64, 2, 65536),
        # fp32 cases (H=128, Q=32 exactly fits 49,152 B).
        (128, 32, 32, 4, 49152),
        (128, 64, 32, 4, 65536),
        (256, 16, 32, 4, 81920),
        (64, 128, 32, 4, 57856),
    ],
)
def test_paged_attention_shared_memory_bound(
    head_padded, q_padded, block_size, element_size, expected
):
    assert (
        chunked._paged_attention_2d_shared_memory_bytes(
            head_size_padded=head_padded,
            num_queries_per_kv_padded=q_padded,
            block_size=block_size,
            element_size=element_size,
        )
        == expected
    )


def test_fp8_kv_cache_config_rejected_before_sm89(monkeypatch):
    _patch_cuda_capability(monkeypatch, (6, 1))
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(worker_cls="auto"),
        model_config=None,
        cache_config=CacheConfig(cache_dtype="fp8_e5m2"),
        scheduler_config=SimpleNamespace(),
    )
    with pytest.raises(ValueError, match="8.9"):
        CudaPlatform.check_and_update_config(cfg)

    _patch_cuda_capability(monkeypatch, (8, 9))
    cfg.cache_config = CacheConfig(cache_dtype="fp8_e5m2")
    CudaPlatform.check_and_update_config(cfg)


@pytest.mark.parametrize(
    "capability,should_reject",
    [((6, 1), True), ((8, 0), True), ((8, 9), False)],
)
def test_fp8_kv_cache_backend_combination(monkeypatch, capability, should_reject):
    monkeypatch.setattr(cuda_paged_attn, "current_platform", FakeCudaPlatform())
    monkeypatch.setattr(triton_attn, "current_platform", FakeCudaPlatform())
    cc = DeviceCapability(*capability)
    for backend in (CudaPagedAttentionBackend, TritonAttentionBackend):
        reason = backend.supports_combination(
            head_size=128,
            dtype=torch.float16,
            kv_cache_dtype="fp8_e4m3",
            block_size=16,
            use_mla=False,
            has_sink=False,
            use_sparse=False,
            device_capability=cc,
        )
        if should_reject:
            assert reason is not None and "8.9" in reason
        else:
            assert reason is None


def test_prefix_prefill_rejects_pascal_fp8_and_block_ptr(monkeypatch):
    monkeypatch.setattr(prefix_prefill, "current_platform", FakeCudaPlatform())

    def call(**kwargs):
        args = dict(
            kv_cache_dtype="auto",
            alibi_slopes=None,
            fp8_out_scale=None,
            is_block_table_ptr=False,
        )
        args.update(kwargs)
        return prefix_prefill.context_attention_fwd(
            None,
            None,
            None,
            None,
            args["kv_cache_dtype"],
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            alibi_slopes=args["alibi_slopes"],
            fp8_out_scale=args["fp8_out_scale"],
            is_block_table_ptr=args["is_block_table_ptr"],
        )

    with pytest.raises(NotImplementedError, match="FP8 KV cache"):
        call(kv_cache_dtype="fp8")
    with pytest.raises(NotImplementedError, match="fp8_out_scale"):
        call(fp8_out_scale=torch.tensor(0.5))
    with pytest.raises(NotImplementedError, match="is_block_table_ptr"):
        call(is_block_table_ptr=True)
    with pytest.raises(NotImplementedError, match="FP8 KV cache"):
        call(
            kv_cache_dtype="fp8_e4m3",
            alibi_slopes=torch.tensor([0.5, 0.25]),
        )


def test_chunked_decode_rejects_pascal_fp8_output_and_block_ptr(monkeypatch):
    monkeypatch.setattr(chunked, "current_platform", FakeCudaPlatform())

    def call(**kwargs):
        args = dict(kv_cache_dtype="auto", output_scale=None, is_block_table_ptr=False)
        args.update(kwargs)
        return chunked.chunked_prefill_paged_decode(
            query=None,
            key=None,
            value=None,
            output=None,
            kv_cache_dtype=args["kv_cache_dtype"],
            key_cache=None,
            value_cache=None,
            block_table=None,
            query_start_loc=None,
            seq_lens=None,
            max_seq_len=1,
            max_query_len=1,
            k_scale=None,
            v_scale=None,
            output_scale=args["output_scale"],
            is_block_table_ptr=args["is_block_table_ptr"],
        )

    with pytest.raises(NotImplementedError, match="FP8 KV cache"):
        call(kv_cache_dtype="fp8")
    with pytest.raises(NotImplementedError, match="output_scale"):
        call(output_scale=torch.tensor(0.5))
    with pytest.raises(NotImplementedError, match="is_block_table_ptr"):
        call(is_block_table_ptr=True)


def _make_chunked_inputs(head, num_heads, num_kv_heads, dtype=torch.float16):
    block_size = 32
    x = 16 // torch.empty((), dtype=dtype).element_size()
    k_cache = torch.zeros(4, num_kv_heads, head // x, block_size, x, dtype=dtype)
    v_cache = torch.zeros(4, num_kv_heads, head, block_size, dtype=dtype)
    q = torch.zeros(1, num_heads, head, dtype=dtype)
    k = torch.zeros(1, num_kv_heads, head, dtype=dtype)
    return dict(
        query=q,
        key=k,
        value=torch.zeros_like(k),
        output=torch.zeros_like(q),
        key_cache=k_cache,
        value_cache=v_cache,
        block_table=torch.tensor([[0, 1, 2]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([33], dtype=torch.int32),
        max_seq_len=33,
        max_query_len=1,
        k_scale=torch.ones(1),
        v_scale=torch.ones(1),
    )


def test_chunked_decode_shape_guard_and_fitting_shapes(monkeypatch):
    monkeypatch.setattr(chunked, "current_platform", FakeCudaPlatform())
    launched, fell_back = [], []

    class SpyKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launched.append(kwargs or args)

            return launch

    monkeypatch.setattr(chunked, "kernel_paged_attention_2d", SpyKernel())
    monkeypatch.setattr(
        chunked, "_run_torch_paged_decode_fallback", lambda *a, **k: fell_back.append(k)
    )
    monkeypatch.setattr(
        chunked, "context_attention_fwd", lambda *a, **k: fell_back.append(k)
    )

    def run(head, num_heads, num_kv_heads, dtype=torch.float16, **over):
        inputs = _make_chunked_inputs(head, num_heads, num_kv_heads, dtype)
        chunked.chunked_prefill_paged_decode(**inputs, kv_cache_dtype="auto", **over)

    # H=128, GQA ratio 128 -> 81,920 B > 49,152 B: sinks cannot be represented
    # by the torch fallback, so a clear error is raised.
    with pytest.raises(NotImplementedError, match="head_size=128.*49152"):
        run(128, 128, 1, sinks=torch.zeros(128))
    assert not launched

    # H=160 (padded 256), fp32 -> > 49,152 B.
    with pytest.raises(NotImplementedError, match="head_size=160.*float32.*49152"):
        run(160, 1, 1, dtype=torch.float32, sinks=torch.zeros(1))
    assert not launched

    # Shapes at/below the limit still launch normally.
    run(128, 128, 2, sinks=torch.zeros(128))  # Q=64 -> 49,152 B
    run(256, 16, 1, sinks=torch.zeros(16))  # Q=16 -> 49,152 B
    run(128, 32, 1, dtype=torch.float32, sinks=torch.zeros(32))  # 49,152 B
    assert len(launched) == 3


def test_other_triton_attn_ops_reject_pascal_fp8(monkeypatch):
    monkeypatch.setattr(unified, "current_platform", FakeCudaPlatform())
    monkeypatch.setattr(reshape, "current_platform", FakeCudaPlatform())
    monkeypatch.setattr(cuda_paged_attn, "current_platform", FakeCudaPlatform())
    monkeypatch.setattr(triton_attn, "current_platform", FakeCudaPlatform())

    fp8 = torch.empty(1, dtype=torch.float8_e4m3fn)
    with pytest.raises(NotImplementedError, match="unified_attention"):
        unified.unified_attention(
            q=fp8,
            k=fp8,
            v=fp8,
            out=fp8,
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
            max_seqlen_q=1,
            seqused_k=torch.tensor([1], dtype=torch.int32),
            max_seqlen_k=1,
            softmax_scale=0.125,
            causal=True,
            window_size=(-1, -1),
            block_table=torch.zeros((1, 1), dtype=torch.int32),
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
        )

    q = torch.zeros(1, 4, 64, dtype=torch.float16)
    k = torch.zeros(1, 16, 2, 64, dtype=torch.float16)
    with pytest.raises(NotImplementedError, match="output_scale"):
        unified.unified_attention(
            q=q,
            k=k,
            v=k,
            out=torch.zeros_like(q),
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
            max_seqlen_q=1,
            seqused_k=torch.tensor([1], dtype=torch.int32),
            max_seqlen_k=1,
            softmax_scale=0.125,
            causal=True,
            window_size=(-1, -1),
            block_table=torch.zeros((1, 1), dtype=torch.int32),
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            output_scale=torch.tensor(0.5),
        )

    key = torch.zeros(2, 2, 64, dtype=torch.float16)
    value = torch.zeros_like(key)
    kc = torch.zeros(4, 16, 2, 64, dtype=torch.uint8)
    vc = torch.zeros_like(kc)
    slot = torch.zeros(2, dtype=torch.int64)
    scale = torch.ones(1)
    with pytest.raises(NotImplementedError, match="reshape_and_cache_flash"):
        reshape.triton_reshape_and_cache_flash(
            key, value, kc, vc, slot, "fp8", scale, scale
        )

    with pytest.raises(NotImplementedError, match="CudaPagedAttentionImpl"):
        CudaPagedAttentionImpl(
            num_heads=2,
            head_size=64,
            scale=0.125,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="fp8",
        )
    with pytest.raises(NotImplementedError, match="TritonAttentionImpl"):
        TritonAttentionImpl(
            num_heads=2,
            head_size=64,
            scale=0.125,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="fp8",
        )


@pytest.mark.parametrize("fp8_arg", ["q", "k", "v", "out"])
def test_encoder_prefill_attention_rejects_pascal_fp8(monkeypatch, fp8_arg):
    monkeypatch.setattr(prefill_attention, "current_platform", FakeCudaPlatform())
    fp16 = torch.zeros(1, 2, 64, dtype=torch.float16)
    tensors = {"q": fp16, "k": fp16, "v": fp16, "out": fp16}
    tensors[fp8_arg] = torch.empty(1, 2, 64, dtype=torch.float8_e4m3fn)
    with pytest.raises(NotImplementedError, match=f"fp8 tensor\\(s\\): {fp8_arg}"):
        prefill_attention.context_attention_fwd(
            q=tensors["q"],
            k=tensors["k"],
            v=tensors["v"],
            o=tensors["out"],
            b_start_loc=torch.tensor([0], dtype=torch.int32),
            b_seq_len=torch.tensor([1], dtype=torch.int32),
            max_input_len=1,
        )


def test_pascal_guards_inactive_on_sm89(monkeypatch):
    monkeypatch.setattr(cuda_paged_attn, "current_platform", FakeCudaPlatform((8, 9)))
    monkeypatch.setattr(triton_attn, "current_platform", FakeCudaPlatform((8, 9)))
    # Direct impl construction with fp8 is allowed on CC >= 8.9.
    TritonAttentionImpl(
        num_heads=2,
        head_size=64,
        scale=0.125,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8",
    )
    CudaPagedAttentionImpl(
        num_heads=2,
        head_size=64,
        scale=0.125,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8",
    )
    monkeypatch.setattr(prefill_attention, "current_platform", FakeCudaPlatform((8, 9)))
    launched = []

    class SpyKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launched.append(kwargs)

            return launch

    monkeypatch.setattr(prefill_attention, "_fwd_kernel", SpyKernel())
    fp8 = torch.empty(1, 2, 64, dtype=torch.float8_e4m3fn)
    prefill_attention.context_attention_fwd(
        q=fp8,
        k=fp8,
        v=fp8,
        o=fp8,
        b_start_loc=torch.tensor([0], dtype=torch.int32),
        b_seq_len=torch.tensor([1], dtype=torch.int32),
        max_input_len=1,
    )
    assert launched
