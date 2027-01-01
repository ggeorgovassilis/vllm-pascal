# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.ops import triton_unified_attention as attention
from vllm.v1.attention.ops.triton_unified_attention import (
    reduce_segments,
    unified_attention,
)

NUM_HEADS = [(4, 4), (8, 2), (5, 1)]
HEAD_SIZES = [128, 256]
BLOCK_SIZES = [16]

DTYPES = [torch.bfloat16]
QDTYPES = (
    [None, torch.float8_e4m3fn]
    if not current_platform.is_rocm()
    else [None, torch.float8_e4m3fnuz]
)
FP8_DTYPE = current_platform.fp8_dtype()

# one value large enough to test overflow in index calculation.
# one value small enough to test the schema op check
NUM_BLOCKS = [32768, 2048]

# 0: use 2D kernel for decode
# 8: use 3D kernel for decode
SEQ_THRESHOLD_3D_VALUES = [0, 8]


def _scratch(rows):
    shapes = [(rows, 8, 16, 128), (rows, 8, 16), (rows, 8, 16)]
    return [torch.empty(shape, dtype=torch.float32, device="cpu") for shape in shapes]


def _launch_kwargs(
    monkeypatch,
    query_len,
    scratch,
    *,
    threshold=8,
    mm_prefix=None,
    num_seqs=2,
    window_size=(-1, -1),
    window_aware_segments=True,
    numpy_max_query_len=False,
):
    """Run the launcher with both unified kernels and the reducer mocked.

    Returns ``(kernel_kwargs, reduce_kwargs, is_3d)`` where ``kernel_kwargs``
    are the launch kwargs of whichever unified kernel ran and ``reduce_kwargs``
    is None when the 2D kernel ran.
    """
    query = torch.empty(
        (num_seqs * query_len, 8, 128), dtype=torch.bfloat16, device="cpu"
    )
    cache = torch.empty((1, 128, 1, 128), dtype=torch.bfloat16, device="cpu")
    kernel_2d = MagicMock()
    kernel_3d = MagicMock()
    reduce = MagicMock()
    monkeypatch.setattr(attention, "kernel_unified_attention_2d", kernel_2d)
    monkeypatch.setattr(attention, "kernel_unified_attention_3d", kernel_3d)
    monkeypatch.setattr(attention, "reduce_segments", reduce)
    max_query_len = np.int32(query_len) if numpy_max_query_len else query_len
    unified_attention(
        query,
        cache,
        cache,
        torch.empty_like(query),
        torch.arange(num_seqs + 1, dtype=torch.int32, device="cpu") * query_len,
        max_query_len,
        torch.full((num_seqs,), 128, dtype=torch.int32, device="cpu"),
        128,
        128**-0.5,
        True,
        window_size,
        torch.zeros((num_seqs, 1), dtype=torch.int32, device="cpu"),
        0.0,
        None,
        None,
        None,
        seq_threshold_3D=threshold,
        num_par_softmax_segments=16,
        softmax_segm_output=scratch[0],
        softmax_segm_max=scratch[1],
        softmax_segm_expsum=scratch[2],
        mm_prefix_range=mm_prefix,
        window_aware_segments=window_aware_segments,
    )
    reduce_call = reduce.__getitem__.return_value.call_args
    if kernel_3d.__getitem__.return_value.call_args is not None:
        return (
            kernel_3d.__getitem__.return_value.call_args.kwargs,
            None if reduce_call is None else reduce_call.kwargs,
            True,
        )
    return kernel_2d.__getitem__.return_value.call_args.kwargs, None, False


def _uses_splitk(monkeypatch, query_len, scratch, **options):
    return _launch_kwargs(monkeypatch, query_len, scratch, **options)[2]


def ref_paged_attn(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_lens: list[int],
    kv_lens: list[int],
    block_tables: torch.Tensor,
    scale: float,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
) -> torch.Tensor:
    num_seqs = len(query_lens)
    block_tables = block_tables.cpu().numpy()
    _, block_size, num_kv_heads, head_size = key_cache.shape

    outputs: list[torch.Tensor] = []
    start_idx = 0
    for i in range(num_seqs):
        query_len = query_lens[i]
        kv_len = kv_lens[i]
        q = query[start_idx : start_idx + query_len]
        q *= scale

        num_kv_blocks = (kv_len + block_size - 1) // block_size
        block_indices = block_tables[i, :num_kv_blocks]

        k = key_cache[block_indices].view(-1, num_kv_heads, head_size)
        k = k[:kv_len]
        v = value_cache[block_indices].view(-1, num_kv_heads, head_size)
        v = v[:kv_len]

        if q.shape[1] != k.shape[1]:
            k = torch.repeat_interleave(k, q.shape[1] // k.shape[1], dim=1)
            v = torch.repeat_interleave(v, q.shape[1] // v.shape[1], dim=1)
        attn = torch.einsum("qhd,khd->hqk", q, k).float()
        empty_mask = torch.ones(query_len, kv_len)
        mask = torch.triu(empty_mask, diagonal=kv_len - query_len + 1).bool()
        if sliding_window is not None:
            sliding_window_mask = (
                torch.triu(
                    empty_mask, diagonal=kv_len - (query_len + sliding_window) + 1
                )
                .bool()
                .logical_not()
            )
            mask |= sliding_window_mask
        if soft_cap is not None and soft_cap > 0:
            attn = soft_cap * torch.tanh(attn / soft_cap)
        attn.masked_fill_(mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1).to(v.dtype)
        out = torch.einsum("hqk,khd->qhd", attn, v)

        outputs.append(out)
        start_idx += query_len

    return torch.cat(outputs, dim=0)


@pytest.mark.parametrize(
    "seq_lens", [[(1, 1328), (5, 18), (129, 463)], [(1, 523), (1, 37), (1, 2011)]]
)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("sliding_window", [None, 64, 128, 256])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("soft_cap", [None, 50.0])
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("q_dtype", QDTYPES)
@pytest.mark.parametrize("seq_threshold_3D", SEQ_THRESHOLD_3D_VALUES)
@torch.inference_mode()
def test_triton_unified_attn(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    sliding_window: int | None,
    dtype: torch.dtype,
    block_size: int,
    soft_cap: float | None,
    num_blocks: int,
    q_dtype: torch.dtype | None,
    seq_threshold_3D: int,
) -> None:
    torch.set_default_device("cuda")

    set_random_seed(0)
    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    window_size = (sliding_window - 1, 0) if sliding_window is not None else (-1, -1)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
    )
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )
    kv_lens = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (num_seqs, max_num_blocks_per_seq), dtype=torch.int32
    )

    output = torch.empty_like(query)

    maybe_quantized_query = query
    maybe_quantized_key_cache = key_cache
    maybe_quantized_value_cache = value_cache
    q_descale = None
    k_descale = None
    v_descale = None
    if q_dtype is not None:
        # QKV are drawn from N(0, 1): no need for a fp8 scaling factor
        maybe_quantized_query = query.to(q_dtype)
        maybe_quantized_key_cache = key_cache.to(q_dtype)
        maybe_quantized_value_cache = value_cache.to(q_dtype)

        scale_shape = (num_seqs, num_kv_heads)
        q_descale = None  # Not yet supported
        k_descale = torch.rand(scale_shape, dtype=torch.float32)
        v_descale = torch.rand(scale_shape, dtype=torch.float32)

    num_par_softmax_segments = 16
    head_size_padded = next_power_of_2(head_size)
    softmax_segm_output = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments, head_size_padded),
        dtype=torch.float32,
    )
    softmax_segm_max = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )
    softmax_segm_expsum = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )

    unified_attention(
        q=maybe_quantized_query,
        k=maybe_quantized_key_cache,
        v=maybe_quantized_value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=soft_cap if soft_cap is not None else 0,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        seq_threshold_3D=seq_threshold_3D,
        num_par_softmax_segments=num_par_softmax_segments,
        softmax_segm_output=softmax_segm_output,
        softmax_segm_max=softmax_segm_max,
        softmax_segm_expsum=softmax_segm_expsum,
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
    )
    atol, rtol = 1.5e-2, 1e-2
    if q_dtype is not None:
        atol, rtol = 1.5e-1, 1.5e-1
    (
        torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol),
        f"{torch.max(torch.abs(output - ref_output))}",
    )


@pytest.mark.parametrize(
    "seq_lens",
    [
        [(1, 1328), (5, 18), (129, 463)],
        [(1, 523), (1, 37), (1, 2011)],
        [(1, 1)] * 533,
        [(533, 533)] * 533,
    ],
)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("sliding_window", [None, 64, 128, 256])
@pytest.mark.parametrize("soft_cap", [None, 50.0])
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("seq_threshold_3D", SEQ_THRESHOLD_3D_VALUES)
@torch.inference_mode()
def test_triton_unified_attn_fp16_input_fp8_output(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    sliding_window: int | None,
    block_size: int,
    soft_cap: float | None,
    num_blocks: int,
    seq_threshold_3D: int,
) -> None:
    """Test with fp16 input and fp8 output using output_scale."""
    torch.set_default_device("cuda")

    set_random_seed(0)
    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    window_size = (sliding_window - 1, 0) if sliding_window is not None else (-1, -1)
    scale = head_size**-0.5

    dtype = torch.float16
    query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
    )
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )
    kv_lens_tensor = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (num_seqs, max_num_blocks_per_seq), dtype=torch.int32
    )

    output = torch.empty(sum(query_lens), num_query_heads, head_size, dtype=FP8_DTYPE)

    output_scale = torch.tensor(0.5, dtype=torch.float32)

    num_par_softmax_segments = 16
    head_size_padded = next_power_of_2(head_size)
    softmax_segm_output = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments, head_size_padded),
        dtype=torch.float32,
    )
    softmax_segm_max = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )
    softmax_segm_expsum = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )

    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens_tensor,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=soft_cap if soft_cap is not None else 0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        output_scale=output_scale,
        seq_threshold_3D=seq_threshold_3D,
        num_par_softmax_segments=num_par_softmax_segments,
        softmax_segm_output=softmax_segm_output,
        softmax_segm_max=softmax_segm_max,
        softmax_segm_expsum=softmax_segm_expsum,
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
    )

    output_fp16 = output.to(torch.float32) * output_scale.item()
    output_fp16 = output_fp16.to(torch.float16)

    atol, rtol = 2e-1, 2e-1
    (
        torch.testing.assert_close(output_fp16, ref_output, atol=atol, rtol=rtol),
        f"{torch.max(torch.abs(output_fp16 - ref_output))}",
    )


@pytest.mark.parametrize(
    "query_len,options,expected",
    [
        (1, {}, True),
        (1, {"threshold": 1}, False),
        (1, {"num_seqs": 4, "threshold": 4}, True),
        (1, {"num_seqs": 5, "threshold": 4}, False),
        (1, {"batch_invariant": True}, False),
        (1, {"mm_prefix": True}, True),
        (1, {"scratch_rows": 1}, False),
        (1, {"scratch_rows": 2}, True),
        # Multi-query split-K is deferred in this fork: batches whose
        # max_query_len > 1 stay on the 2D kernel.
        (2, {"num_seqs": 1}, False),
        (5, {}, False),
        (5, {"num_seqs": 1}, False),
    ],
)
def test_splitk_admission_preserves_decode_and_bounds_verification(
    monkeypatch, query_len, options, expected
):
    options = options.copy()
    monkeypatch.setattr(
        attention, "is_batch_invariant", options.pop("batch_invariant", False)
    )
    num_seqs = options.setdefault("num_seqs", 2)
    if options.get("mm_prefix"):
        options["mm_prefix"] = torch.zeros(
            (num_seqs, 1, 2), dtype=torch.int32, device="cpu"
        )
    scratch = _scratch(options.pop("scratch_rows", num_seqs * query_len))
    assert _uses_splitk(monkeypatch, query_len, scratch, **options) is expected


@pytest.mark.parametrize(
    "query_len,options,expect_3d,expect_window_segments",
    [
        (1, {}, True, True),
        (1, {"window_size": (-1, -1)}, True, False),
        (1, {"window_aware_segments": False}, True, False),
        # Multi-query split-K is deferred in this fork.
        (5, {}, False, False),
        (1, {"threshold": 1}, False, False),
        (1, {"mm_prefix": True}, True, False),
    ],
)
def test_window_aware_segments_gate(
    monkeypatch, query_len, options, expect_3d, expect_window_segments
):
    """Only plain causal sliding-window decode splits the window's tiles into
    the split-K segments, and both kernels get the same segment layout."""
    num_seqs = 2
    options = {"window_size": (1023, 0), **options}
    if options.get("mm_prefix"):
        options["mm_prefix"] = torch.zeros(
            (num_seqs, 1, 2), dtype=torch.int32, device="cpu"
        )
    kernel, reduce, is_3d = _launch_kwargs(
        monkeypatch,
        query_len,
        _scratch(num_seqs * query_len),
        num_seqs=num_seqs,
        **options,
    )
    assert is_3d is expect_3d
    if expect_3d:
        assert kernel["WINDOW_SEGMENTS"] is expect_window_segments
        assert reduce["WINDOW_SEGMENTS"] is expect_window_segments
        assert reduce["SLIDING_WINDOW"] == (1024 if expect_window_segments else 0)
    else:
        assert reduce is None


def test_window_segments_flag_is_native_bool(monkeypatch):
    """A numpy max_query_len must still produce a native bool constexpr."""
    kernel, reduce, is_3d = _launch_kwargs(
        monkeypatch,
        1,
        _scratch(2),
        num_seqs=2,
        window_size=(1023, 0),
        numpy_max_query_len=True,
    )
    assert is_3d
    assert type(kernel["WINDOW_SEGMENTS"]) is bool
    assert kernel["WINDOW_SEGMENTS"] is True
    assert type(reduce["WINDOW_SEGMENTS"]) is bool
    assert reduce["WINDOW_SEGMENTS"] is True
    assert reduce["SLIDING_WINDOW"] == 1024


@pytest.mark.parametrize("empty_state", ["masked", "unvisited", "all_empty"])
def test_reduce_segments_ignores_empty_softmax_states(empty_state: str) -> None:
    """Empty segments must not suppress strongly negative, nonempty segments."""
    device = "cuda"
    output = torch.full((1, 1, 32), float("nan"), device=device)
    partial = torch.zeros((1, 1, 16, 32), device=device)
    maxima = torch.full((1, 1, 16), -float("inf"), device=device)
    masses = torch.ones_like(maxima)
    if empty_state != "all_empty":
        partial[:, :, 0] = 3.0
        maxima[:, :, 0] = -1000.0
    if empty_state in ("masked", "all_empty"):
        maxima[:, :, 1:] = 0.0
        masses[:, :, 1:] = 0.0
    reduce_segments[(1, 1)](
        output,
        partial,
        maxima,
        masses,
        torch.tensor([32], dtype=torch.int32, device=device),
        1,
        1,
        1.0,
        output.stride(0),
        output.stride(1),
        1,
        16,
        32,
        32,
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        16,
        16,
        False,
    )
    torch.testing.assert_close(
        output, torch.full_like(output, 0.0 if empty_state == "all_empty" else 3.0)
    )


@triton.jit
def _softmax_after_empty_tile(output_ptr):
    """The kernels' online-softmax update sequence (inlined; this fork has no
    shared ``softmax_step`` helper)."""
    maximum = tl.full((1,), float("-inf"), tl.float32)
    mass = tl.full((1,), 1.0, tl.float32)
    empty_scores = tl.full((1, 16), float("-inf"), tl.float32)
    m_j = tl.maximum(maximum, tl.max(empty_scores, axis=1))
    safe_m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
    l_j = tl.sum(tl.exp(empty_scores - safe_m_j[:, None]), axis=1)
    mass = mass * tl.exp(maximum - safe_m_j) + l_j
    maximum = m_j
    scores = tl.full((1, 16), -1000.0, tl.float32)
    m_j = tl.maximum(maximum, tl.max(scores, axis=1))
    safe_m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
    probabilities = tl.exp(scores - safe_m_j[:, None])
    l_j = tl.sum(probabilities, axis=1)
    mass = mass * tl.exp(maximum - safe_m_j) + l_j
    tl.store(output_ptr + tl.arange(0, 16), tl.sum(probabilities, axis=0) / mass)


def test_splitk_softmax_recovers_after_fully_masked_tile() -> None:
    """A masked first tile must not suppress later, strongly negative logits."""
    probabilities = torch.empty(16, device="cuda")
    _softmax_after_empty_tile[(1,)](probabilities)
    torch.testing.assert_close(probabilities, torch.full_like(probabilities, 1 / 16))


@pytest.mark.parametrize(
    "query_lens,seq_lens", [([5, 0], [5, 0]), ([0], [0]), ([5], [0]), ([5], [5])]
)
def test_reduce_segments_leaves_graph_padding_untouched(query_lens, seq_lens) -> None:
    """A padded reducer row must return before reading sequence or scratch data."""
    device = "cuda"
    output = torch.full((10, 1, 32), 123.0, device=device)
    partial = torch.zeros((10, 1, 16, 32), device=device)
    maxima = torch.zeros((10, 1, 16), device=device)
    masses = torch.ones_like(maxima)
    query_starts = torch.tensor(
        [0] + query_lens, dtype=torch.int32, device=device
    ).cumsum(0, dtype=torch.int32)
    reduce_segments[(10, 1)](
        output,
        partial,
        maxima,
        masses,
        torch.tensor(seq_lens, dtype=torch.int32, device=device),
        len(seq_lens),
        1,
        1.0,
        output.stride(0),
        output.stride(1),
        1,
        16,
        32,
        32,
        query_starts,
        16,
        16,
        False,
    )
    active_rows = sum(q for q, kv in zip(query_lens, seq_lens) if kv > 0)
    torch.testing.assert_close(
        output[:active_rows], torch.zeros_like(output[:active_rows])
    )
    torch.testing.assert_close(
        output[active_rows:], torch.full_like(output[active_rows:], 123.0)
    )


def _run_window_segment_decode(num_heads, sliding_window, kv_lens_list, use_sinks):
    """Build a 3D-decode case and return ``(run, ref_args)`` where
    ``run(window_aware_segments)`` launches ``unified_attention``."""
    torch.set_default_device("cuda")
    set_random_seed(0)
    num_query_heads, num_kv_heads = num_heads
    head_size, block_size = 128, 16
    dtype = torch.bfloat16
    num_par_softmax_segments = 16
    num_seqs = len(kv_lens_list)
    max_kv_len = max(kv_lens_list)
    # Enough distinct physical blocks for the longest sequence.
    num_blocks = max(2048, 2 * ((max_kv_len + block_size - 1) // block_size))
    scale = head_size**-0.5

    query = torch.randn(num_seqs, num_query_heads, head_size, dtype=dtype)
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
    )
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.arange(num_seqs + 1, dtype=torch.int32)
    kv_lens = torch.tensor(kv_lens_list, dtype=torch.int32)
    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (num_seqs, max_num_blocks_per_seq), dtype=torch.int32
    )
    sinks = torch.randn(num_query_heads, dtype=torch.float32) if use_sinks else None

    def run(window_aware_segments: bool) -> torch.Tensor:
        output = torch.empty_like(query)
        segm_shape = (num_seqs, num_query_heads, num_par_softmax_segments)
        unified_attention(
            q=query,
            k=key_cache,
            v=value_cache,
            out=output,
            cu_seqlens_q=cu_query_lens,
            seqused_k=kv_lens,
            max_seqlen_q=1,
            max_seqlen_k=max_kv_len,
            softmax_scale=scale,
            causal=True,
            window_size=(sliding_window - 1, 0),
            block_table=block_tables,
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            # num_seqs <= threshold: decode runs on the 3D (segmented) path.
            seq_threshold_3D=num_seqs,
            num_par_softmax_segments=num_par_softmax_segments,
            # Finite stale values (not NaN, which reduce_segments filters), so
            # a kernel/reduce disagreement on the active segments shows up.
            softmax_segm_output=torch.full(
                (*segm_shape, next_power_of_2(head_size)), 1e3, dtype=torch.float32
            ),
            softmax_segm_max=torch.zeros(segm_shape, dtype=torch.float32),
            softmax_segm_expsum=torch.ones(segm_shape, dtype=torch.float32),
            sinks=sinks,
            window_aware_segments=window_aware_segments,
        )
        return output

    ref_args = (
        query,
        key_cache,
        value_cache,
        [1] * num_seqs,
        kv_lens_list,
        block_tables,
        scale,
    )
    return run, ref_args


@pytest.mark.parametrize("num_heads", [(8, 1), (5, 1)])
# 17: not a multiple of the tile; 300 and 2048: several tiles per segment.
@pytest.mark.parametrize("sliding_window", [17, 300, 2048])
@pytest.mark.parametrize("use_sinks", [False, True])
@torch.inference_mode()
def test_triton_unified_attn_window_aware_segments(
    num_heads: tuple[int, int],
    sliding_window: int,
    use_sinks: bool,
) -> None:
    """Decode on the 3D path with contexts far beyond the sliding window.

    Splitting only the window's tiles into segments must give the same result
    as splitting the whole sequence. Covers sinks (applied by segment 0 only)
    and windows that are not a multiple of the tile size.
    """
    # Decode only: one query token per sequence, contexts below, at and far
    # beyond the window.
    kv_lens_list = [1, sliding_window - 1, sliding_window, sliding_window + 1]
    kv_lens_list += [1000, 4103]
    run, ref_args = _run_window_segment_decode(
        num_heads, sliding_window, kv_lens_list, use_sinks
    )
    output = run(window_aware_segments=True)
    torch.testing.assert_close(
        output, run(window_aware_segments=False), atol=1.5e-2, rtol=1e-2
    )
    if not use_sinks:
        query, key_cache, value_cache, query_lens, kv_lens, block_tables, scale = (
            ref_args
        )
        ref_output = ref_paged_attn(
            query=query.clone(),
            key_cache=key_cache,
            value_cache=value_cache,
            query_lens=query_lens,
            kv_lens=kv_lens,
            block_tables=block_tables,
            scale=scale,
            sliding_window=sliding_window,
        )
        torch.testing.assert_close(output, ref_output, atol=1.5e-2, rtol=1e-2)


@pytest.mark.parametrize("num_heads", [(8, 1), (5, 1)])
@pytest.mark.parametrize("sliding_window", [256, 2048])
@torch.inference_mode()
def test_triton_unified_attn_long_context_window_aware_segments(
    num_heads: tuple[int, int], sliding_window: int
) -> None:
    """A long context far beyond the sliding window: only the window's tiles
    are split into segments, and the result still matches the reference."""
    kv_lens_list = [1, sliding_window, 8192, 33000]
    run, ref_args = _run_window_segment_decode(
        num_heads, sliding_window, kv_lens_list, use_sinks=False
    )
    output = run(window_aware_segments=True)
    torch.testing.assert_close(
        output, run(window_aware_segments=False), atol=1.5e-2, rtol=1e-2
    )
    query, key_cache, value_cache, query_lens, kv_lens, block_tables, scale = ref_args
    ref_output = ref_paged_attn(
        query=query.clone(),
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        sliding_window=sliding_window,
    )
    torch.testing.assert_close(output, ref_output, atol=1.5e-2, rtol=1e-2)
