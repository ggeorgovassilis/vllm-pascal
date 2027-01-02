# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for ticket #16: hybrid attention/Mamba KV-cache writes.

Hybrid models (e.g. Qwen3.5-family GDN models) flip the attention KV cache to
a block-major layout ``[num_blocks][2][block_size][kv_heads][head_size]`` via
``GPUModelRunner._update_hybrid_attention_mamba_layout``. ``split_kv_cache``
then returns views whose block stride is 2x the packed block size. The paged
attention decode kernels honour those strides, while the legacy
``ops.reshape_and_cache`` write path ignores them and writes to the wrong
blocks. These tests build both layouts, run the real
``CudaPagedAttentionImpl.do_kv_cache_update`` write path, read the cache back
through ``PagedAttention.split_kv_cache`` and decode with
``ops.paged_attention_v1`` against a float32 torch reference.

The GPU round-trip test is skipped when CUDA is unavailable. The layout test
is pure CPU and runs in non-GPU CI.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.backends.cuda_paged_attn import (
    CudaPagedAttentionImpl,
)
from vllm.v1.attention.ops.paged_attn import PagedAttention

NUM_HEADS = 8
NUM_KV_HEADS = 2
HEAD_SIZE = 256
BLOCK_SIZE = 32
NUM_BLOCKS = 12
SEQ_LEN = 40
X = 16 // 2  # fp16 element size
PACKED_BLOCK_STRIDE = NUM_KV_HEADS * (HEAD_SIZE // X) * BLOCK_SIZE * X

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="runs the CUDA paged-attention kernels; requires a CUDA GPU",
)


def _hybrid_block_major_cache(
    dtype: torch.dtype = torch.float16, device: str = "cpu"
) -> torch.Tensor:
    """Build a (2, num_blocks, ...) cache flipped to block-major strides.

    Mirrors ``GPUModelRunner._update_hybrid_attention_mamba_layout``.
    """
    base = torch.zeros(
        2, NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE,
        dtype=dtype, device=device,
    )
    hidden_size = base.shape[2:].numel()
    return base.as_strided(
        size=base.shape,
        stride=(hidden_size, 2 * hidden_size, *base.stride()[2:]),
    )


def _canonical_cache(
    dtype: torch.dtype = torch.float16, device: str = "cpu"
) -> torch.Tensor:
    return torch.zeros(
        2, NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE,
        dtype=dtype, device=device,
    )


def _build_inputs(device: str) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Random K/V for ``SEQ_LEN`` tokens, kernel block table and slots.

    The block table uses distinct non-zero kernel block ids (``[2, 5, 7]``) and
    a sequence longer than one kernel block so the write/read block-stride
    mismatch of the old ``ops.reshape_and_cache`` path is exposed.
    """
    torch.manual_seed(0)
    key = torch.randn(
        SEQ_LEN, NUM_KV_HEADS, HEAD_SIZE, dtype=torch.float16, device=device
    )
    value = torch.randn(
        SEQ_LEN, NUM_KV_HEADS, HEAD_SIZE, dtype=torch.float16, device=device
    )
    block_table = torch.tensor([[2, 5, 7]], dtype=torch.int32, device=device)
    slots = torch.tensor(
        [
            int(block_table[0, i // BLOCK_SIZE]) * BLOCK_SIZE
            + (i % BLOCK_SIZE)
            for i in range(SEQ_LEN)
        ],
        dtype=torch.int64,
        device=device,
    )
    seq_lens = torch.tensor([SEQ_LEN], dtype=torch.int32, device=device)
    return key, value, block_table, slots, seq_lens


def _make_impl() -> CudaPagedAttentionImpl:
    return CudaPagedAttentionImpl(
        num_heads=NUM_HEADS,
        head_size=HEAD_SIZE,
        scale=1.0 / (HEAD_SIZE**0.5),
        num_kv_heads=NUM_KV_HEADS,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )


def _fake_layer(device: str) -> SimpleNamespace:
    return SimpleNamespace(
        _k_scale=torch.tensor(1.0, dtype=torch.float32, device=device),
        _v_scale=torch.tensor(1.0, dtype=torch.float32, device=device),
        _q_scale_float=1.0,
    )


@pytest.mark.parametrize("layout", ["canonical", "hybrid"])
def test_split_kv_cache_block_stride(layout):
    """The hybrid block-major layout doubles the split-view block stride."""
    kv_cache = (
        _canonical_cache() if layout == "canonical" else _hybrid_block_major_cache()
    )
    key_cache, value_cache = PagedAttention.split_kv_cache(
        kv_cache, NUM_KV_HEADS, HEAD_SIZE
    )
    expected = PACKED_BLOCK_STRIDE if layout == "canonical" else 2 * PACKED_BLOCK_STRIDE
    assert key_cache.shape == (
        NUM_BLOCKS,
        NUM_KV_HEADS,
        HEAD_SIZE // X,
        BLOCK_SIZE,
        X,
    )
    assert value_cache.shape == (
        NUM_BLOCKS,
        NUM_KV_HEADS,
        HEAD_SIZE,
        BLOCK_SIZE,
    )
    assert key_cache.stride(0) == expected
    assert value_cache.stride(0) == expected


@requires_cuda
@pytest.mark.parametrize("layout", ["canonical", "hybrid"])
def test_hybrid_kv_cache_write_read_and_decode_roundtrip(layout):
    """``do_kv_cache_update`` must write the cache the decode kernels read.

    Regression for the hybrid attention/Mamba layout: the old
    ``ops.reshape_and_cache`` write used the packed block stride instead of the
    view's (2x) block stride, so decode read the wrong blocks. Fails on the old
    write path for ``layout="hybrid"`` (key/value readback max abs error ~4.2 /
    4.8 and decode error ~0.9) and passes for both layouts with the
    stride-aware Triton write.
    """
    from vllm import _custom_ops as ops

    device = "cuda"
    key, value, block_table, slots, seq_lens = _build_inputs(device)
    kv_cache = (
        _canonical_cache(device=device)
        if layout == "canonical"
        else _hybrid_block_major_cache(device=device)
    )
    impl = _make_impl()
    layer = _fake_layer(device)

    impl.do_kv_cache_update(layer, key, value, kv_cache, slots)

    key_cache, value_cache = PagedAttention.split_kv_cache(
        kv_cache, NUM_KV_HEADS, HEAD_SIZE
    )
    got_key = torch.stack(
        [
            key_cache[int(s // BLOCK_SIZE), :, :, int(s % BLOCK_SIZE), :].reshape(
                NUM_KV_HEADS, HEAD_SIZE
            )
            for s in slots
        ]
    )
    got_value = torch.stack(
        [
            value_cache[int(s // BLOCK_SIZE), :, :, int(s % BLOCK_SIZE)]
            for s in slots
        ]
    )
    torch.testing.assert_close(
        got_key.float(), key.float(), atol=1e-3, rtol=0
    )
    torch.testing.assert_close(
        got_value.float(), value.float(), atol=1e-3, rtol=0
    )

    torch.manual_seed(123)
    query = torch.randn(
        1, NUM_HEADS, HEAD_SIZE, dtype=torch.float16, device=device
    )
    output = torch.empty_like(query)
    ops.paged_attention_v1(
        output,
        query,
        key_cache,
        value_cache,
        NUM_KV_HEADS,
        impl.scale,
        block_table,
        seq_lens,
        int(value_cache.shape[3]),
        SEQ_LEN,
        None,
        "auto",
        layer._k_scale,
        layer._v_scale,
    )

    ratio = NUM_HEADS // NUM_KV_HEADS
    key_ref = key.float().repeat_interleave(ratio, dim=1)
    value_ref = value.float().repeat_interleave(ratio, dim=1)
    scores = torch.einsum("qhd,khd->qhk", query.float(), key_ref) * impl.scale
    weights = torch.softmax(scores, dim=-1)
    expected = torch.einsum("qhk,khd->qhd", weights, value_ref)
    torch.testing.assert_close(output.float(), expected, atol=2e-2, rtol=0)
