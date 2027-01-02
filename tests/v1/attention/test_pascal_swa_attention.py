# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for ticket #16: sliding-window attention in
``CUDA_PAGED_ATTN`` on Pascal/sm_61.

The implementation must:
- route SWA layers deterministically to the bounded prefix-prefill /
  paged-decode paths (never to the custom CUDA paged-attention kernels, which
  have no sliding-window masking, and never to a dense O(seq_len^2) mask);
- pass the window *size* (``window_left + 1``) to the kernels that mask with
  ``q - k < SLIDING_WINDOW``, matching the ``q - k < w`` reference semantics
  of the other vLLM backends;
- keep non-SWA fast paths and the sm_61 guards unchanged.

These tests simulate an sm_61 device via monkeypatched platform capability
checks, so they run without Pascal hardware. The bounded torch fallbacks are
exercised on CPU; the Triton kernels are replaced by spies.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends import cuda_paged_attn
from vllm.v1.attention.backends.cuda_paged_attn import (
    CudaPagedAttentionImpl,
    CudaPagedAttentionMetadata,
)
from vllm.v1.attention.ops import chunked_prefill_paged_decode as chunked
from vllm.v1.attention.ops import prefix_prefill
from vllm.v1.attention.ops import triton_prefill_attention as prefill_attention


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


@pytest.fixture
def pascal_platform(monkeypatch):
    """Make every attention module believe it runs on Pascal sm_61."""
    platform = FakeCudaPlatform((6, 1))
    for module in (
        cuda_paged_attn,
        prefix_prefill,
        chunked,
        prefill_attention,
    ):
        monkeypatch.setattr(module, "current_platform", platform)
    return platform


class SpyKernel:
    def __init__(self):
        self.launches: list[dict] = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append({"grid": grid, "args": args, "kwargs": kwargs})

        return launch


@dataclass
class _Batch:
    q: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    kv_cache: torch.Tensor
    key_cache: torch.Tensor
    value_cache: torch.Tensor
    metadata: CudaPagedAttentionMetadata
    q_lens: list[int]
    s_lens: list[int]
    full_keys: list[torch.Tensor]
    full_values: list[torch.Tensor]


def _make_batch(
    cases: list[tuple[int, int]],
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    dtype: torch.dtype,
    block_size: int = 16,
    seed: int = 0,
) -> _Batch:
    """Build paged-cache inputs and the per-request full K/V for a reference.

    ``cases`` holds ``(query_len, prefix_len)`` pairs. Like the V1 runtime,
    the K/V of decode tokens (``query_len == 1``) is written into the paged
    cache at position ``seq_len - 1`` before attention runs.
    """
    torch.manual_seed(seed)
    q_lens = [q for q, _p in cases]
    prefix_lens = [p for _q, p in cases]
    s_lens = [q + p for q, p in cases]
    total_q = sum(q_lens)
    max_s = max(s_lens)
    max_blocks = max(1, (max_s + block_size - 1) // block_size)
    num_blocks = len(cases) * max_blocks + 2
    x = 16 // torch.empty((), dtype=dtype).element_size()

    q = torch.randn(total_q, num_heads, head_size, dtype=dtype) * 0.2
    key = torch.randn(total_q, num_kv_heads, head_size, dtype=dtype) * 0.2
    value = torch.randn(total_q, num_kv_heads, head_size, dtype=dtype) * 0.2
    key_cache = (
        torch.randn(
            num_blocks,
            num_kv_heads,
            head_size // x,
            block_size,
            x,
            dtype=dtype,
        )
        * 0.2
    )
    value_cache = (
        torch.randn(
            num_blocks,
            num_kv_heads,
            head_size,
            block_size,
            dtype=dtype,
        )
        * 0.2
    )

    block_table = torch.zeros(len(cases), max_blocks, dtype=torch.int32)
    cursor = 0
    for i, s_len in enumerate(s_lens):
        num_req_blocks = max(1, (s_len + block_size - 1) // block_size)
        block_table[i, :num_req_blocks] = torch.arange(
            cursor, cursor + num_req_blocks, dtype=torch.int32
        )
        cursor += num_req_blocks

    full_keys: list[torch.Tensor] = []
    full_values: list[torch.Tensor] = []
    token_offset = 0
    for i, (q_len, prefix_len, s_len) in enumerate(
        zip(q_lens, prefix_lens, s_lens)
    ):
        k_full = torch.empty(s_len, num_kv_heads, head_size, dtype=dtype)
        v_full = torch.empty_like(k_full)
        for pos in range(prefix_len):
            blk = int(block_table[i, pos // block_size])
            off = pos % block_size
            k_full[pos] = key_cache[blk, :, :, off, :].reshape(
                num_kv_heads, head_size
            )
            v_full[pos] = value_cache[blk, :, :, off]
        k_full[prefix_len:] = key[token_offset : token_offset + q_len]
        v_full[prefix_len:] = value[token_offset : token_offset + q_len]
        if q_len == 1:
            pos = s_len - 1
            blk = int(block_table[i, pos // block_size])
            off = pos % block_size
            key_cache[blk, :, :, off, :] = key[token_offset].reshape(
                num_kv_heads, head_size // x, x
            )
            value_cache[blk, :, :, off] = value[token_offset]
        full_keys.append(k_full)
        full_values.append(v_full)
        token_offset += q_len

    # Build the [2, num_blocks, block_size, num_kv_heads, head_size] cache
    # that ``PagedAttention.split_kv_cache`` views back into key/value_cache.
    kv_cache = torch.empty(
        2, num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
    )
    kv_cache[0].copy_(
        key_cache.reshape(num_blocks, block_size, num_kv_heads, head_size)
    )
    kv_cache[1].copy_(
        value_cache.reshape(num_blocks, block_size, num_kv_heads, head_size)
    )

    metadata = CudaPagedAttentionMetadata(
        num_actual_tokens=total_q,
        max_query_len=max(q_lens),
        query_start_loc=torch.tensor(
            [0]
            + torch.tensor(q_lens, dtype=torch.int64).cumsum(0).tolist(),
            dtype=torch.int32,
        ),
        max_seq_len=max_s,
        seq_lens=torch.tensor(s_lens, dtype=torch.int32),
        block_table=block_table,
        slot_mapping=torch.zeros(total_q, dtype=torch.int64),
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
    )
    return _Batch(
        q=q,
        key=key,
        value=value,
        kv_cache=kv_cache,
        key_cache=key_cache,
        value_cache=value_cache,
        metadata=metadata,
        q_lens=q_lens,
        s_lens=s_lens,
        full_keys=full_keys,
        full_values=full_values,
    )


def _reference(
    batch: _Batch,
    scale: float,
    window: int | None = None,
    bidi: bool = False,
) -> torch.Tensor:
    """Dense fp32 reference: causal (or bidirectional) + optional window.

    ``window`` is the model-level window size ``w``; allowed keys satisfy
    ``q_pos - k_pos < w`` (decoder) or ``abs(q_pos - k_pos) < w`` (encoder).
    """
    q = batch.q.to(torch.float32)
    out = torch.zeros_like(q)
    num_heads = q.shape[1]
    num_kv_heads = batch.key_cache.shape[1]
    ratio = num_heads // num_kv_heads
    token_offset = 0
    for i, q_len in enumerate(batch.q_lens):
        s_len = batch.s_lens[i]
        prefix_len = s_len - q_len
        q_pos = torch.arange(prefix_len, s_len, dtype=torch.float32)
        k_pos = torch.arange(0, s_len, dtype=torch.float32)
        k_full = batch.full_keys[i].to(torch.float32)
        v_full = batch.full_values[i].to(torch.float32)
        if ratio > 1:
            k_full = k_full.repeat_interleave(ratio, dim=1)
            v_full = v_full.repeat_interleave(ratio, dim=1)
        qh = q[token_offset : token_offset + q_len].transpose(0, 1)
        kh = k_full.transpose(0, 1)
        vh = v_full.transpose(0, 1)
        scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale
        if bidi:
            allowed = torch.ones(q_len, s_len, dtype=torch.bool)
        else:
            allowed = q_pos[:, None] >= k_pos[None, :]
        if window is not None:
            if bidi:
                allowed &= (
                    torch.abs(q_pos[:, None] - k_pos[None, :]) < window
                )
            else:
                allowed &= (q_pos[:, None] - k_pos[None, :]) < window
        scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out[token_offset : token_offset + q_len] = torch.matmul(
            weights, vh
        ).transpose(0, 1)
        token_offset += q_len
    return out


def _fake_layer(device: str = "cpu") -> SimpleNamespace:
    return SimpleNamespace(
        _k_scale=torch.tensor(1.0, device=device),
        _v_scale=torch.tensor(1.0, device=device),
        _q_scale_float=1.0,
    )


def _make_impl(
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    sliding_window: int | None,
    dtype: torch.dtype = torch.float32,
    attn_type: str = AttentionType.DECODER,
    sinks: torch.Tensor | None = None,
) -> CudaPagedAttentionImpl:
    return CudaPagedAttentionImpl(
        num_heads=num_heads,
        head_size=head_size,
        scale=1.0 / (head_size**0.5),
        num_kv_heads=num_kv_heads,
        alibi_slopes=None,
        sliding_window=sliding_window,
        kv_cache_dtype="auto",
        attn_type=attn_type,
        sinks=sinks,
    )


def _run_forward(
    impl: CudaPagedAttentionImpl,
    batch: _Batch,
    kv_cache: torch.Tensor | None = None,
    layer: SimpleNamespace | None = None,
) -> torch.Tensor:
    out = torch.zeros_like(batch.q)
    impl.forward(
        layer=_fake_layer() if layer is None else layer,
        query=batch.q,
        key=batch.key,
        value=batch.value,
        kv_cache=batch.kv_cache if kv_cache is None else kv_cache,
        attn_metadata=batch.metadata,
        output=out,
    )
    return out


def _to_cuda(batch: _Batch, device: str = "cuda") -> _Batch:
    md = batch.metadata
    cuda_md = CudaPagedAttentionMetadata(
        num_actual_tokens=md.num_actual_tokens,
        max_query_len=md.max_query_len,
        query_start_loc=md.query_start_loc.to(device),
        max_seq_len=md.max_seq_len,
        seq_lens=md.seq_lens.to(device),
        block_table=md.block_table.to(device),
        slot_mapping=md.slot_mapping.to(device),
        use_cascade=md.use_cascade,
        common_prefix_len=md.common_prefix_len,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
    )
    return _Batch(
        q=batch.q.to(device),
        key=batch.key.to(device),
        value=batch.value.to(device),
        kv_cache=batch.kv_cache.to(device),
        key_cache=batch.key_cache,
        value_cache=batch.value_cache,
        metadata=cuda_md,
        q_lens=batch.q_lens,
        s_lens=batch.s_lens,
        full_keys=batch.full_keys,
        full_values=batch.full_values,
    )


def _is_real_sm61_gpu() -> bool:
    if not torch.cuda.is_available():
        return False
    return tuple(torch.cuda.get_device_capability()) == (6, 1)


requires_sm61 = pytest.mark.skipif(
    not _is_real_sm61_gpu(),
    reason="runs the real Triton SWA kernels; requires a Pascal sm_61 GPU",
)


@pytest.mark.parametrize(
    "sliding_window,expected",
    [(None, 0), (1, 1), (4, 4), (2048, 2048)],
)
def test_paged_sliding_window_size(pascal_platform, sliding_window, expected):
    """Kernels mask with ``q - k < SLIDING_WINDOW``; pass the window size."""
    impl = _make_impl(
        4, 1, 128, sliding_window=sliding_window, dtype=torch.float16
    )
    assert impl._paged_sliding_window() == expected


def test_swa_prefill_routes_to_tiled_context_kernel_with_window_size(
    monkeypatch, pascal_platform
):
    window = 8
    impl = _make_impl(4, 1, 128, sliding_window=window, dtype=torch.float16)
    assert impl.sliding_window == (window - 1, 0)
    # The dead O(N^2)-mask helper is gone.
    assert not hasattr(impl, "_run_sdpa_sliding_window_prefill")
    assert impl._paged_sliding_window() == window

    kernel = SpyKernel()
    decode_kernel = SpyKernel()
    monkeypatch.setattr(prefix_prefill, "_fwd_kernel", kernel)
    monkeypatch.setattr(chunked, "kernel_paged_attention_2d", decode_kernel)
    cuda_decode_calls = []

    def fake_cuda_decode(*args, **kwargs):
        cuda_decode_calls.append(kwargs)
        return True

    monkeypatch.setattr(impl, "_run_cuda_decode_attention", fake_cuda_decode)

    batch = _make_batch([(16, 0)], 4, 1, 128, torch.float16)
    _run_forward(impl, batch)

    # SWA must never use the custom CUDA paged-attention decode path.
    assert not cuda_decode_calls
    # Prefill is reachable and goes to the sm_61-tiled prefix-prefill kernel
    # with the corrected window size (w, not w - 1).
    assert len(kernel.launches) == 1
    kwargs = kernel.launches[0]["kwargs"]
    assert kwargs["SLIDING_WINDOW"] == window
    assert kwargs["SKIP_DECODE"] is True
    assert kwargs["BLOCK_M"] == 64
    assert kwargs["BLOCK_N"] == 32
    assert kwargs["num_warps"] == 8
    # Pure prefill: the 2D decode kernel is launched but filter_by_query_len
    # makes it a no-op, and it also carries the window size.
    assert len(decode_kernel.launches) == 1
    assert decode_kernel.launches[0]["kwargs"]["SLIDING_WINDOW"] == window


def test_swa_prefill_matches_reference_through_bounded_fallback(pascal_platform):
    window = 8
    head_size = 512  # > 256: sm_61 Triton tiles cannot fit -> torch fallback.
    impl = _make_impl(2, 1, head_size, sliding_window=window)
    batch = _make_batch([(64, 0)], 2, 1, head_size, torch.float32, seed=1)
    out = _run_forward(impl, batch)
    expected = _reference(batch, scale=impl.scale, window=window)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0)


def test_swa_prefill_memory_is_bounded(monkeypatch, pascal_platform):
    monkeypatch.setattr(prefix_prefill, "_TORCH_FALLBACK_QUERY_TILE", 8)
    monkeypatch.setattr(prefix_prefill, "_TORCH_FALLBACK_MIN_KEY_TILE", 8)
    monkeypatch.setattr(prefix_prefill, "_TORCH_FALLBACK_MAX_KEY_TILE", 16)
    monkeypatch.setattr(prefix_prefill, "_TORCH_FALLBACK_LOGITS_BUDGET_BYTES", 1024)
    assert prefix_prefill._torch_fallback_key_tile(2) == 16

    window = 8
    head_size = 512
    seq_len = 64
    impl = _make_impl(2, 1, head_size, sliding_window=window)
    batch = _make_batch([(seq_len, 0)], 2, 1, head_size, torch.float32, seed=2)

    # Compute the reference first so its dense matmuls are not tracked.
    expected = _reference(batch, scale=impl.scale, window=window)

    matmul_shapes = []
    real_matmul = torch.matmul

    def tracked_matmul(a, b, *args, **kwargs):
        matmul_shapes.append((tuple(a.shape), tuple(b.shape)))
        return real_matmul(a, b, *args, **kwargs)

    dense_allocations = []
    real_zeros = torch.zeros
    real_full = torch.full

    def tracked_zeros(*args, **kwargs):
        t = real_zeros(*args, **kwargs)
        dense_allocations.append(tuple(t.shape))
        return t

    def tracked_full(*args, **kwargs):
        t = real_full(*args, **kwargs)
        dense_allocations.append(tuple(t.shape))
        return t

    monkeypatch.setattr(torch, "matmul", tracked_matmul)
    monkeypatch.setattr(torch, "zeros", tracked_zeros)
    monkeypatch.setattr(torch, "full", tracked_full)

    out = _run_forward(impl, batch)

    assert matmul_shapes
    for i in range(0, len(matmul_shapes), 2):
        qk_a, qk_b = matmul_shapes[i]
        pv_a, pv_b = matmul_shapes[i + 1]
        # Query and key tiles are bounded independently of seq_len.
        assert qk_a[1] <= 8 and qk_b[-1] <= 16
        assert pv_a[1] <= 8 and pv_a[-1] <= 16
    # No O(seq_len^2) dense mask (or any other two-dimensional seq_len x
    # seq_len allocation) is created.
    for shape in dense_allocations:
        assert not (len(shape) >= 2 and shape[-1] >= seq_len and shape[-2] >= seq_len)

    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0)


def test_swa_decode_routes_to_triton_paged_kernel_with_window_size(
    monkeypatch, pascal_platform
):
    window = 8
    impl = _make_impl(4, 1, 128, sliding_window=window, dtype=torch.float16)
    decode_kernel = SpyKernel()
    fallback_calls = []
    monkeypatch.setattr(chunked, "kernel_paged_attention_2d", decode_kernel)
    monkeypatch.setattr(
        chunked,
        "_run_torch_paged_decode_fallback",
        lambda *a, **k: fallback_calls.append(k),
    )
    monkeypatch.setattr(
        chunked,
        "context_attention_fwd",
        lambda *a, **k: fallback_calls.append(("context", k)),
    )
    cuda_decode_calls = []

    def fake_cuda_decode(*args, **kwargs):
        cuda_decode_calls.append(kwargs)
        return True

    monkeypatch.setattr(impl, "_run_cuda_decode_attention", fake_cuda_decode)

    batch = _make_batch([(1, 47)], 4, 1, 128, torch.float16)
    _run_forward(impl, batch)

    assert not cuda_decode_calls
    assert not fallback_calls
    assert len(decode_kernel.launches) == 1
    kwargs = decode_kernel.launches[0]["kwargs"]
    assert kwargs["SLIDING_WINDOW"] == window
    assert kwargs["filter_by_query_len"] is True
    # sm_61 cannot use the evict_last hint.
    assert kwargs["USE_EVICT_LAST"] is False


def test_swa_decode_matches_reference_through_bounded_fallback(
    monkeypatch, pascal_platform
):
    window = 8
    # GQA ratio 128 makes the 2D kernel exceed the 48 KiB sm_61 limit, so
    # decode lands on the bounded torch fallback.
    head_size = 128
    impl = _make_impl(
        128, 1, head_size, sliding_window=window, dtype=torch.float16
    )
    decode_kernel = SpyKernel()
    monkeypatch.setattr(chunked, "kernel_paged_attention_2d", decode_kernel)
    fallback_kwargs = []
    real_fallback = chunked._run_torch_paged_decode_fallback

    def tracking_fallback(*args, **kwargs):
        fallback_kwargs.append(kwargs)
        return real_fallback(*args, **kwargs)

    monkeypatch.setattr(
        chunked, "_run_torch_paged_decode_fallback", tracking_fallback
    )

    batch = _make_batch([(1, 19)], 128, 1, head_size, torch.float16, seed=3)
    out = _run_forward(impl, batch)

    assert not decode_kernel.launches
    assert len(fallback_kwargs) == 1
    assert fallback_kwargs[0]["sliding_window"] == window
    expected = _reference(batch, scale=impl.scale, window=window)
    torch.testing.assert_close(
        out.to(torch.float32), expected, atol=2e-2, rtol=0
    )


def test_swa_mixed_prefill_and_decode_matches_reference(
    monkeypatch, pascal_platform
):
    window = 8
    head_size = 512  # forces the bounded torch fallbacks on both sides
    impl = _make_impl(2, 1, head_size, sliding_window=window)
    prefill_calls = []
    decode_calls = []
    real_prefill = prefix_prefill._run_torch_sdpa_prefix_prefill
    real_decode = chunked._run_torch_paged_decode_fallback

    def tracking_prefill(*args, **kwargs):
        prefill_calls.append(kwargs)
        return real_prefill(*args, **kwargs)

    def tracking_decode(*args, **kwargs):
        decode_calls.append(kwargs)
        return real_decode(*args, **kwargs)

    monkeypatch.setattr(
        prefix_prefill, "_run_torch_sdpa_prefix_prefill", tracking_prefill
    )
    monkeypatch.setattr(
        chunked, "_run_torch_paged_decode_fallback", tracking_decode
    )

    batch = _make_batch(
        [(12, 0), (1, 19)], 2, 1, head_size, torch.float32, seed=4
    )
    out = _run_forward(impl, batch)

    assert len(prefill_calls) == 1
    assert prefill_calls[0]["sliding_window"] == window
    assert len(decode_calls) == 1
    assert decode_calls[0]["sliding_window"] == window
    expected = _reference(batch, scale=impl.scale, window=window)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0)


def test_non_swa_prefill_fast_path_unchanged(monkeypatch, pascal_platform):
    impl = _make_impl(2, 1, 32, sliding_window=None)
    assert impl.sliding_window == (-1, -1)
    assert impl._paged_sliding_window() == 0

    chunked_calls = []
    monkeypatch.setattr(
        cuda_paged_attn,
        "chunked_prefill_paged_decode",
        lambda *a, **k: chunked_calls.append(k),
    )
    batch = _make_batch([(12, 0)], 2, 1, 32, torch.float32, seed=5)
    out = _run_forward(impl, batch)

    assert not chunked_calls
    expected = _reference(batch, scale=impl.scale, window=None)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0)


def test_non_swa_decode_fast_path_unchanged(monkeypatch, pascal_platform):
    impl = _make_impl(4, 1, 128, sliding_window=None, dtype=torch.float16)
    chunked_calls = []
    paged_calls = []
    monkeypatch.setattr(
        cuda_paged_attn,
        "chunked_prefill_paged_decode",
        lambda *a, **k: chunked_calls.append(k),
    )
    monkeypatch.setattr(
        chunked.ops,
        "paged_attention_v1",
        lambda *a, **k: paged_calls.append(a),
    )
    batch = _make_batch([(1, 19)], 4, 1, 128, torch.float16, seed=6)
    _run_forward(impl, batch)

    # Non-SWA decode still takes the custom CUDA paged-attention fast path.
    assert len(paged_calls) == 1
    assert not chunked_calls


def test_forward_passes_correct_window_to_paged_backend(
    monkeypatch, pascal_platform
):
    chunked_calls = []
    monkeypatch.setattr(
        cuda_paged_attn,
        "chunked_prefill_paged_decode",
        lambda *a, **k: chunked_calls.append(k),
    )

    # Non-SWA prefix extend -> no sliding window (0).
    impl = _make_impl(2, 1, 32, sliding_window=None)
    batch = _make_batch([(12, 4)], 2, 1, 32, torch.float32, seed=7)
    _run_forward(impl, batch)
    assert len(chunked_calls) == 1
    assert chunked_calls[0]["sliding_window"] == 0

    # SWA prefix extend -> window size w (window_left + 1), not w - 1.
    window = 6
    chunked_calls.clear()
    swa_impl = _make_impl(2, 1, 32, sliding_window=window)
    swa_batch = _make_batch([(12, 4)], 2, 1, 32, torch.float32, seed=8)
    _run_forward(swa_impl, swa_batch)
    assert len(chunked_calls) == 1
    assert chunked_calls[0]["sliding_window"] == window


def test_swa_decode_preserves_sm61_guards(monkeypatch, pascal_platform):
    window = 8
    # Guard 1: the 48 KiB shape guard still raises for SWA when the bounded
    # torch fallback cannot represent the request (attention sinks).
    sinks = torch.zeros(128)
    impl = _make_impl(
        128,
        1,
        128,
        sliding_window=window,
        dtype=torch.float16,
        sinks=sinks,
    )
    decode_kernel = SpyKernel()
    monkeypatch.setattr(chunked, "kernel_paged_attention_2d", decode_kernel)
    batch = _make_batch([(1, 19)], 128, 1, 128, torch.float16, seed=9)
    with pytest.raises(NotImplementedError, match="49152"):
        _run_forward(impl, batch)
    assert not decode_kernel.launches

    # Guard 2: fp8 KV cache is still rejected at impl construction.
    with pytest.raises(NotImplementedError, match="FP8 KV cache"):
        CudaPagedAttentionImpl(
            num_heads=4,
            head_size=128,
            scale=0.125,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=window,
            kv_cache_dtype="fp8",
        )


def test_encoder_swa_uses_bidirectional_window(monkeypatch, pascal_platform):
    window = 4
    impl = _make_impl(
        2,
        1,
        64,
        sliding_window=window,
        dtype=torch.float16,
        attn_type=AttentionType.ENCODER_ONLY,
    )
    assert impl.sliding_window == (window - 1, window - 1)

    calls = []
    monkeypatch.setattr(
        cuda_paged_attn,
        "context_attention_fwd",
        lambda *a, **k: calls.append(k),
    )
    batch = _make_batch([(8, 0)], 2, 1, 64, torch.float16, seed=10)
    out = torch.zeros_like(batch.q)
    impl.forward(
        layer=_fake_layer(),
        query=batch.q,
        key=batch.key,
        value=batch.value,
        kv_cache=None,
        attn_metadata=batch.metadata,
        output=out,
    )
    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["is_causal"] is False
    assert kwargs["sliding_window_q"] == window - 1
    assert kwargs["sliding_window_k"] == window - 1


def test_encoder_swa_bidirectional_window_matches_reference(pascal_platform):
    window = 4
    head_size = 512  # > 256: forces the bounded torch fallback.
    impl = _make_impl(
        2,
        1,
        head_size,
        sliding_window=window,
        attn_type=AttentionType.ENCODER_ONLY,
    )
    batch = _make_batch([(16, 0)], 2, 1, head_size, torch.float32, seed=11)
    out = _run_forward(impl, batch, kv_cache=None)
    expected = _reference(batch, scale=impl.scale, window=window, bidi=True)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    "name,cases",
    [
        ("prefill", [(64, 0)]),
        ("extend", [(8, 24)]),
        ("decode", [(1, 47)]),
        ("mixed", [(12, 0), (1, 19)]),
    ],
)
@requires_sm61
def test_swa_real_sm61_triton_kernels_match_reference(name, cases):
    """Run the real Triton SWA kernels on sm_61 and compare to the reference.

    Skipped on non-Pascal devices: the fork only treats real sm_61 kernel
    output as validation, never native Ada kernels.
    """
    window = 8
    num_heads, num_kv_heads, head_size = 4, 1, 128
    dtype = torch.float16
    impl = _make_impl(
        num_heads,
        num_kv_heads,
        head_size,
        sliding_window=window,
        dtype=dtype,
    )
    batch = _make_batch(
        cases, num_heads, num_kv_heads, head_size, dtype, seed=12
    )
    expected = _reference(batch, scale=impl.scale, window=window)
    cuda_batch = _to_cuda(batch)
    out = _run_forward(impl, cuda_batch, layer=_fake_layer("cuda"))
    torch.testing.assert_close(
        out.to(torch.float32).cpu(), expected, atol=2e-2, rtol=0
    )
