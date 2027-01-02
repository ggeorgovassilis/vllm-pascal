# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for ticket #2: bounded-memory Pascal long-context attention.

Covers:
- Pascal ``context_attention_fwd`` routes to the sm_61-tiled Triton kernel when
  the 48 KiB shared-memory tile fit can be satisfied, and to the bounded-memory
  torch fallback only for shapes that cannot fit (head > 256 / alibi).
- The torch prefix-prefill and paged-decode fallbacks tile queries and keys
  (bounded logits memory independent of seq_len) and match a dense reference.
- Pascal ``chunked_prefill_paged_decode`` uses the Triton paged-attention 2D
  kernel / custom CUDA paged-attention kernels when they fit, and the bounded
  torch decode fallback otherwise.
- The #11 fp8 / block-table-pointer guards still reject those inputs.
"""

import pytest
import torch

from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.ops import chunked_prefill_paged_decode as chunked
from vllm.v1.attention.ops import prefix_prefill


class FakeCudaPlatform:
    def __init__(self, capability=(6, 1)):
        self._capability = DeviceCapability(*capability)

    def is_cuda(self):
        return True

    def is_cuda_alike(self):
        return True

    def is_rocm(self):
        return False

    def get_device_capability(self, device_id: int = 0):
        return self._capability

    def has_device_capability(self, capability, device_id: int = 0):
        if isinstance(capability, tuple):
            capability = DeviceCapability(*capability)
        elif isinstance(capability, int):
            capability = DeviceCapability(capability // 10, capability % 10)
        return self._capability >= capability

    def fp8_dtype(self):
        return torch.float8_e4m3fn


class SpyKernel:
    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append({"grid": grid, "args": args, "kwargs": kwargs})

        return launch


def _base_inputs(
    cases, num_heads, num_kv_heads, head_size, dtype=torch.float32, block_size=16, x=8
):
    """Build paged-cache inputs without filling the dense reference data."""
    q_lens = [c[0] for c in cases]
    p_lens = [c[1] for c in cases]
    s_lens = [q + p for q, p in cases]
    total_q = sum(q_lens)
    max_blocks = max(1, (max(s_lens) + block_size - 1) // block_size)
    num_blocks = max(4, len(cases) * max_blocks + 2)
    block_table = torch.arange(len(cases) * max_blocks, dtype=torch.int32).view(
        len(cases), max_blocks
    )
    return dict(
        q=torch.zeros(total_q, num_heads, head_size, dtype=dtype),
        k=torch.zeros(total_q, num_kv_heads, head_size, dtype=dtype),
        v=torch.zeros(total_q, num_kv_heads, head_size, dtype=dtype),
        k_cache=torch.zeros(
            num_blocks, num_kv_heads, head_size // x, block_size, x, dtype=dtype
        ),
        v_cache=torch.zeros(
            num_blocks, num_kv_heads, head_size, block_size, dtype=dtype
        ),
        block_table=block_table,
        b_start=torch.tensor(
            [0] + list(torch.tensor(q_lens).cumsum(0).tolist()), dtype=torch.int32
        ),
        b_seq=torch.tensor(s_lens, dtype=torch.int32),
        q_lens=q_lens,
        p_lens=p_lens,
        s_lens=s_lens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
    )


def _make_case(
    cases,
    num_heads,
    num_kv_heads,
    head_size,
    dtype=torch.float32,
    block_size=16,
    x=8,
    seed=0,
):
    torch.manual_seed(seed)
    case = _base_inputs(cases, num_heads, num_kv_heads, head_size, dtype, block_size, x)
    q_lens, p_lens, s_lens = case["q_lens"], case["p_lens"], case["s_lens"]
    num_blocks = case["k_cache"].shape[0]
    perm = torch.randperm(num_blocks, dtype=torch.int32)
    table = torch.zeros_like(case["block_table"])
    cursor = 0
    for i, s in enumerate(s_lens):
        nb = max(1, (s + block_size - 1) // block_size)
        table[i, :nb] = perm[cursor : cursor + nb]
        cursor += nb
    case["block_table"] = table
    case["k_cache"] = torch.randn_like(case["k_cache"]) * 0.2
    case["v_cache"] = torch.randn_like(case["v_cache"]) * 0.2
    total_q = sum(q_lens)
    case["q"] = torch.randn(total_q, num_heads, head_size, dtype=dtype) * 0.2
    case["k"] = torch.randn(total_q, num_kv_heads, head_size, dtype=dtype) * 0.2
    case["v"] = torch.randn(total_q, num_kv_heads, head_size, dtype=dtype) * 0.2
    full_keys, full_values = [], []
    for i, (q_len, p_len, s_len) in enumerate(zip(q_lens, p_lens, s_lens)):
        k_full = torch.empty(s_len, num_kv_heads, head_size, dtype=dtype)
        v_full = torch.empty(s_len, num_kv_heads, head_size, dtype=dtype)
        for pos in range(p_len):
            blk = int(table[i, pos // block_size])
            off = pos % block_size
            k_full[pos] = case["k_cache"][blk, :, :, off, :].reshape(
                num_kv_heads, head_size
            )
            v_full[pos] = case["v_cache"][blk, :, :, off]
        qs = sum(q_lens[:i])
        k_full[p_len:] = case["k"][qs : qs + q_len]
        v_full[p_len:] = case["v"][qs : qs + q_len]
        if q_len == 1:
            # vLLM writes the decode token's K/V into the paged cache before
            # paged-decode attention runs; mirror that runtime contract.
            blk = int(table[i, p_len // block_size])
            off = p_len % block_size
            case["k_cache"][blk, :, :, off, :] = case["k"][qs].reshape(
                num_kv_heads, head_size // x, x
            )
            case["v_cache"][blk, :, :, off] = case["v"][qs]
        full_keys.append(k_full)
        full_values.append(v_full)
    case["full_keys"] = full_keys
    case["full_values"] = full_values
    return case


def _reference(case, sliding_window=0, alibi_slopes=None, skip_decode=False):
    q = case["q"].to(torch.float32)
    scaling = 1.0 / (case["head_size"] ** 0.5)
    out = torch.zeros_like(q)
    num_heads = case["num_heads"]
    num_kv_heads = case["num_kv_heads"]
    for i, (q_len, p_len, s_len) in enumerate(
        zip(case["q_lens"], case["p_lens"], case["s_lens"])
    ):
        if skip_decode and q_len == 1:
            continue
        qs = sum(case["q_lens"][:i])
        qpos = torch.arange(p_len, s_len, dtype=torch.float32)
        kpos = torch.arange(0, s_len, dtype=torch.float32)
        k_full = case["full_keys"][i].to(torch.float32)
        v_full = case["full_values"][i].to(torch.float32)
        if num_heads > num_kv_heads:
            ratio = num_heads // num_kv_heads
            k_full = k_full.repeat_interleave(ratio, dim=1)
            v_full = v_full.repeat_interleave(ratio, dim=1)
        qh = q[qs : qs + q_len].transpose(0, 1)
        kh = k_full.transpose(0, 1)
        vh = v_full.transpose(0, 1)
        scores = torch.matmul(qh, kh.transpose(-1, -2)) * scaling
        allowed = qpos[:, None] >= kpos[None, :]
        if sliding_window > 0:
            allowed &= (qpos[:, None] - kpos[None, :]) < sliding_window
        if alibi_slopes is not None:
            slopes = alibi_slopes.to(torch.float32)
            rel = kpos[None, :] - qpos[:, None]
            scores = scores + slopes[:, None, None] * rel[None, :, :]
        scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out[qs : qs + q_len] = torch.matmul(weights, vh).transpose(0, 1)
    return out


def _context_kwargs(case, **extra):
    kwargs = dict(
        kv_cache_dtype="auto",
        k_cache=case["k_cache"],
        v_cache=case["v_cache"],
        b_loc=case["block_table"],
        b_start_loc=case["b_start"],
        b_seq_len=case["b_seq"],
        max_seq_len=max(case["s_lens"]),
        max_input_len=max(case["q_lens"]),
        k_scale=torch.tensor(1.0),
        v_scale=torch.tensor(1.0),
    )
    kwargs.update(extra)
    return kwargs


def _call_context(case, **extra):
    out = torch.zeros_like(case["q"])
    prefix_prefill.context_attention_fwd(
        case["q"], case["k"], case["v"], out, **_context_kwargs(case, **extra)
    )
    return out


def _make_cached_case(
    cases,
    num_heads,
    num_kv_heads,
    head_size,
    dtype=torch.float32,
    block_size=16,
    x=8,
    seed=0,
):
    """Like _make_case, but the whole sequence (context + current chunk) is
    written into the paged caches, as required by the cached-KV path."""
    case = _make_case(
        cases, num_heads, num_kv_heads, head_size, dtype, block_size, x, seed
    )
    for i, s_len in enumerate(case["s_lens"]):
        for pos in range(s_len):
            blk = int(case["block_table"][i, pos // block_size])
            off = pos % block_size
            case["k_cache"][blk, :, :, off, :] = case["full_keys"][i][pos].reshape(
                num_kv_heads, head_size // x, x
            )
            case["v_cache"][blk, :, :, off] = case["full_values"][i][pos]
    return case


def test_prefix_prefill_routes_pascal_to_tiled_triton(monkeypatch):
    monkeypatch.setattr(prefix_prefill, "current_platform", FakeCudaPlatform((6, 1)))
    kernel = SpyKernel()
    fallback = []
    monkeypatch.setattr(prefix_prefill, "_fwd_kernel", kernel)
    monkeypatch.setattr(
        prefix_prefill,
        "_run_torch_sdpa_prefix_prefill",
        lambda *a, **k: fallback.append(k),
    )
    case = _base_inputs([(8, 16)], 4, 1, 128, torch.float16)
    _call_context(case)
    assert not fallback
    assert len(kernel.launches) == 1
    kwargs = kernel.launches[0]["kwargs"]
    assert kwargs["BLOCK_M"] == 64
    assert kwargs["BLOCK_N"] == 32
    assert kwargs["BLOCK_SIZE"] == 32
    assert kwargs["BLOCK_DMODEL"] == 128
    assert kwargs["num_queries_per_kv"] == 4
    # 8 warps avoids sm_61 register spills/stack (see prefix_prefill.py).
    assert kwargs["num_warps"] == 8


def test_prefix_prefill_routes_sm89_to_default_triton_tiles(monkeypatch):
    monkeypatch.setattr(prefix_prefill, "current_platform", FakeCudaPlatform((8, 9)))
    kernel = SpyKernel()
    fallback = []
    monkeypatch.setattr(prefix_prefill, "_fwd_kernel", kernel)
    monkeypatch.setattr(
        prefix_prefill,
        "_run_torch_sdpa_prefix_prefill",
        lambda *a, **k: fallback.append(k),
    )
    case = _base_inputs([(8, 16)], 4, 1, 128, torch.float16)
    _call_context(case)
    assert not fallback
    assert len(kernel.launches) == 1
    kwargs = kernel.launches[0]["kwargs"]
    assert kwargs["BLOCK_M"] == 128
    assert kwargs["BLOCK_N"] == 64
    assert kwargs["num_warps"] == 4


def test_prefix_prefill_large_head_routes_pascal_to_bounded_torch(monkeypatch):
    monkeypatch.setattr(prefix_prefill, "current_platform", FakeCudaPlatform((6, 1)))
    kernel = SpyKernel()
    fallback = []
    monkeypatch.setattr(prefix_prefill, "_fwd_kernel", kernel)
    monkeypatch.setattr(
        prefix_prefill,
        "_run_torch_sdpa_prefix_prefill",
        lambda *a, **k: fallback.append(k),
    )
    case = _base_inputs([(8, 16)], 4, 1, 512, torch.float16)
    _call_context(case, sliding_window=32)
    assert len(kernel.launches) == 0
    assert len(fallback) == 1
    assert fallback[0]["sliding_window"] == 32
    assert fallback[0]["skip_decode"] is False


def test_prefix_prefill_alibi_routes_on_pascal(monkeypatch):
    monkeypatch.setattr(prefix_prefill, "current_platform", FakeCudaPlatform((6, 1)))
    alibi_kernel = SpyKernel()
    fallback = []
    monkeypatch.setattr(prefix_prefill, "_fwd_kernel_alibi", alibi_kernel)
    monkeypatch.setattr(
        prefix_prefill,
        "_run_torch_sdpa_prefix_prefill",
        lambda *a, **k: fallback.append(k),
    )
    slopes = torch.tensor([0.5, 0.25, 0.125, 0.0625], dtype=torch.float32)
    case = _base_inputs([(8, 16)], 4, 1, 128, torch.float16)
    _call_context(case, alibi_slopes=slopes)
    assert not fallback
    assert len(alibi_kernel.launches) == 1
    kwargs = alibi_kernel.launches[0]["kwargs"]
    assert kwargs["BLOCK_M"] == 32
    assert kwargs["BLOCK_N"] == 32

    alibi_kernel.launches.clear()
    case512 = _base_inputs([(8, 16)], 4, 1, 512, torch.float16)
    _call_context(case512, alibi_slopes=slopes)
    assert len(alibi_kernel.launches) == 0
    assert len(fallback) == 1
    assert fallback[0]["alibi_slopes"] is slopes


def test_chunked_decode_routes_fitting_shape_to_triton_on_pascal(monkeypatch):
    monkeypatch.setattr(chunked, "current_platform", FakeCudaPlatform((6, 1)))
    context_calls = []
    kernel = SpyKernel()
    fallback = []
    monkeypatch.setattr(
        chunked, "context_attention_fwd", lambda *a, **k: context_calls.append(k)
    )
    monkeypatch.setattr(chunked, "kernel_paged_attention_2d", kernel)
    monkeypatch.setattr(
        chunked, "_run_torch_paged_decode_fallback", lambda *a, **k: fallback.append(k)
    )
    # prefill request first, decode request second -> avoids custom CUDA fast path
    case = _base_inputs([(2, 8), (1, 32)], 4, 1, 128, torch.float16)
    out = torch.zeros_like(case["q"])
    chunked.chunked_prefill_paged_decode(
        query=case["q"],
        key=case["k"],
        value=case["v"],
        output=out,
        kv_cache_dtype="auto",
        key_cache=case["k_cache"],
        value_cache=case["v_cache"],
        block_table=case["block_table"],
        query_start_loc=case["b_start"],
        seq_lens=case["b_seq"],
        max_seq_len=max(case["s_lens"]),
        max_query_len=max(case["q_lens"]),
        k_scale=torch.tensor(1.0),
        v_scale=torch.tensor(1.0),
    )
    assert len(context_calls) == 1
    assert not fallback
    assert len(kernel.launches) == 1


def test_chunked_decode_routes_non_fitting_shape_to_bounded_torch(monkeypatch):
    monkeypatch.setattr(chunked, "current_platform", FakeCudaPlatform((6, 1)))
    context_calls = []
    kernel = SpyKernel()
    fallback = []
    monkeypatch.setattr(
        chunked, "context_attention_fwd", lambda *a, **k: context_calls.append(k)
    )
    monkeypatch.setattr(chunked, "kernel_paged_attention_2d", kernel)
    monkeypatch.setattr(
        chunked, "_run_torch_paged_decode_fallback", lambda *a, **k: fallback.append(k)
    )
    case = _base_inputs([(2, 8), (1, 32)], 128, 1, 128, torch.float16)
    out = torch.zeros_like(case["q"])
    chunked.chunked_prefill_paged_decode(
        query=case["q"],
        key=case["k"],
        value=case["v"],
        output=out,
        kv_cache_dtype="auto",
        key_cache=case["k_cache"],
        value_cache=case["v_cache"],
        block_table=case["block_table"],
        query_start_loc=case["b_start"],
        seq_lens=case["b_seq"],
        max_seq_len=max(case["s_lens"]),
        max_query_len=max(case["q_lens"]),
        k_scale=torch.tensor(1.0),
        v_scale=torch.tensor(1.0),
    )
    assert len(context_calls) == 1
    assert len(kernel.launches) == 0
    assert len(fallback) == 1


@pytest.mark.parametrize(
    "seq_len,fn_name", [(64, "paged_attention_v1"), (9000, "paged_attention_v2")]
)
def test_chunked_decode_uses_custom_cuda_paged_attention_on_pascal(
    monkeypatch, seq_len, fn_name
):
    monkeypatch.setattr(chunked, "current_platform", FakeCudaPlatform((6, 1)))
    calls = []
    monkeypatch.setattr(
        chunked.ops, "paged_attention_v1", lambda *a, **k: calls.append("v1")
    )
    monkeypatch.setattr(
        chunked.ops, "paged_attention_v2", lambda *a, **k: calls.append("v2")
    )
    monkeypatch.setattr(
        chunked, "context_attention_fwd", lambda *a, **k: calls.append("context")
    )
    monkeypatch.setattr(chunked, "kernel_paged_attention_2d", SpyKernel())
    monkeypatch.setattr(
        chunked,
        "_run_torch_paged_decode_fallback",
        lambda *a, **k: calls.append("torch_fallback"),
    )
    case = _base_inputs([(1, seq_len)], 4, 1, 128, torch.float16)
    out = torch.zeros_like(case["q"])
    chunked.chunked_prefill_paged_decode(
        query=case["q"],
        key=case["k"],
        value=case["v"],
        output=out,
        kv_cache_dtype="auto",
        key_cache=case["k_cache"],
        value_cache=case["v_cache"],
        block_table=case["block_table"],
        query_start_loc=case["b_start"],
        seq_lens=case["b_seq"],
        max_seq_len=max(case["s_lens"]),
        max_query_len=1,
        k_scale=torch.tensor(1.0),
        v_scale=torch.tensor(1.0),
    )
    assert calls == (["v1"] if fn_name.endswith("v1") else ["v2"])


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.float16, 2e-2)])
def test_bounded_torch_prefix_fallback_matches_reference(dtype, tol):
    case = _make_case([(20, 50), (7, 10)], 2, 1, 32, dtype=dtype, seed=1)
    out = torch.zeros_like(case["q"])
    prefix_prefill._run_torch_sdpa_prefix_prefill(
        case["q"],
        case["k"],
        case["v"],
        out,
        case["k_cache"],
        case["v_cache"],
        case["block_table"],
        case["b_start"],
        case["b_seq"],
        sm_scale=1.0 / (32**0.5),
        sliding_window=0,
        skip_decode=False,
    )
    expected = _reference(case)
    torch.testing.assert_close(out.to(torch.float32), expected, atol=tol, rtol=0)


@pytest.mark.parametrize("sliding_window", [0, 16])
def test_bounded_torch_prefix_fallback_sliding_and_alibi(sliding_window):
    case = _make_case([(20, 50)], 2, 1, 32, dtype=torch.float32, seed=2)
    slopes = torch.tensor([0.5, 0.25], dtype=torch.float32)
    out = torch.zeros_like(case["q"])
    prefix_prefill._run_torch_sdpa_prefix_prefill(
        case["q"],
        case["k"],
        case["v"],
        out,
        case["k_cache"],
        case["v_cache"],
        case["block_table"],
        case["b_start"],
        case["b_seq"],
        sm_scale=1.0 / (32**0.5),
        sliding_window=sliding_window,
        skip_decode=False,
        alibi_slopes=slopes,
    )
    expected = _reference(case, sliding_window=sliding_window, alibi_slopes=slopes)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0)


def test_bounded_torch_prefix_fallback_skips_decode_when_requested():
    case = _make_case([(1, 5), (20, 50)], 2, 1, 32, dtype=torch.float32, seed=3)
    out = torch.zeros_like(case["q"])
    prefix_prefill._run_torch_sdpa_prefix_prefill(
        case["q"],
        case["k"],
        case["v"],
        out,
        case["k_cache"],
        case["v_cache"],
        case["block_table"],
        case["b_start"],
        case["b_seq"],
        sm_scale=1.0 / (32**0.5),
        sliding_window=0,
        skip_decode=True,
    )
    expected = _reference(case, skip_decode=True)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0)
    assert torch.count_nonzero(out[:1]) == 0


def test_bounded_torch_prefix_fallback_tiles_queries_and_keys(monkeypatch):
    monkeypatch.setattr(prefix_prefill, "_TORCH_FALLBACK_QUERY_TILE", 8)
    monkeypatch.setattr(prefix_prefill, "_TORCH_FALLBACK_MIN_KEY_TILE", 8)
    monkeypatch.setattr(prefix_prefill, "_TORCH_FALLBACK_MAX_KEY_TILE", 16)
    # 4 bytes * Hq(2) * query_tile(8) * key_tile(16) = 1024 byte budget
    monkeypatch.setattr(prefix_prefill, "_TORCH_FALLBACK_LOGITS_BUDGET_BYTES", 1024)
    assert prefix_prefill._torch_fallback_key_tile(2) == 16

    shapes = []
    real_matmul = torch.matmul

    def tracked_matmul(a, b, *args, **kwargs):
        shapes.append((tuple(a.shape), tuple(b.shape)))
        return real_matmul(a, b, *args, **kwargs)

    monkeypatch.setattr(torch, "matmul", tracked_matmul)
    monkeypatch.setattr(
        prefix_prefill, "_torch_fallback_key_tile", lambda num_heads: 16
    )
    case = _make_case([(20, 50)], 2, 1, 16, dtype=torch.float32, seed=4)
    out = torch.zeros_like(case["q"])
    prefix_prefill._run_torch_sdpa_prefix_prefill(
        case["q"],
        case["k"],
        case["v"],
        out,
        case["k_cache"],
        case["v_cache"],
        case["block_table"],
        case["b_start"],
        case["b_seq"],
        sm_scale=1.0 / (16**0.5),
        sliding_window=0,
        skip_decode=False,
    )
    assert len(shapes) >= 4
    for i in range(0, len(shapes), 2):
        qk_a, qk_b = shapes[i]
        pv_a, pv_b = shapes[i + 1]
        assert qk_a[1] <= 8 and qk_b[-1] <= 16  # query tile / key tile
        assert pv_a[1] <= 8 and pv_a[-1] <= 16
    expected = _reference(case)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0)


def test_bounded_torch_decode_fallback_matches_reference_and_tiles(monkeypatch):
    monkeypatch.setattr(chunked, "_TORCH_DECODE_KEY_TILE", 16)
    shapes = []
    real_matmul = torch.matmul

    def tracked_matmul(a, b, *args, **kwargs):
        shapes.append((tuple(a.shape), tuple(b.shape)))
        return real_matmul(a, b, *args, **kwargs)

    monkeypatch.setattr(torch, "matmul", tracked_matmul)
    case = _make_case([(1, 70)], 2, 1, 32, dtype=torch.float32, seed=5)
    out = torch.zeros_like(case["q"])
    chunked._run_torch_paged_decode_fallback(
        query=case["q"],
        output=out,
        key_cache=case["k_cache"],
        value_cache=case["v_cache"],
        block_table=case["block_table"],
        query_start_loc=case["b_start"],
        seq_lens=case["b_seq"],
        sliding_window=24,
        sm_scale=1.0 / (32**0.5),
    )
    fallback_shapes = list(shapes)
    expected = _reference(case, sliding_window=24)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0)
    assert len(fallback_shapes) >= 4
    for i in range(0, len(fallback_shapes), 2):
        assert fallback_shapes[i][0][1] == 1  # query tile is the single decode token
        assert fallback_shapes[i][1][-1] <= 16  # key tile bound
        assert fallback_shapes[i + 1][0][-1] <= 16


def test_pascal_guards_still_reject_fp8_and_block_ptr(monkeypatch):
    monkeypatch.setattr(prefix_prefill, "current_platform", FakeCudaPlatform((6, 1)))
    monkeypatch.setattr(chunked, "current_platform", FakeCudaPlatform((6, 1)))
    with pytest.raises(NotImplementedError, match="FP8 KV cache"):
        prefix_prefill.context_attention_fwd(
            None,
            None,
            None,
            None,
            "fp8",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    with pytest.raises(NotImplementedError, match="fp8_out_scale"):
        prefix_prefill.context_attention_fwd(
            None,
            None,
            None,
            None,
            "auto",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            fp8_out_scale=torch.tensor(0.5),
        )
    with pytest.raises(NotImplementedError, match="is_block_table_ptr"):
        prefix_prefill.context_attention_fwd(
            None,
            None,
            None,
            None,
            "auto",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            is_block_table_ptr=True,
        )
    with pytest.raises(NotImplementedError, match="FP8 KV cache"):
        chunked.chunked_prefill_paged_decode(
            query=None,
            key=None,
            value=None,
            output=None,
            kv_cache_dtype="fp8",
            key_cache=None,
            value_cache=None,
            block_table=None,
            query_start_loc=None,
            seq_lens=None,
            max_seq_len=1,
            max_query_len=1,
            k_scale=None,
            v_scale=None,
        )
    with pytest.raises(NotImplementedError, match="output_scale"):
        chunked.chunked_prefill_paged_decode(
            query=None,
            key=None,
            value=None,
            output=None,
            kv_cache_dtype="auto",
            key_cache=None,
            value_cache=None,
            block_table=None,
            query_start_loc=None,
            seq_lens=None,
            max_seq_len=1,
            max_query_len=1,
            k_scale=None,
            v_scale=None,
            output_scale=torch.tensor(0.5),
        )
    with pytest.raises(NotImplementedError, match="is_block_table_ptr"):
        chunked.chunked_prefill_paged_decode(
            query=None,
            key=None,
            value=None,
            output=None,
            kv_cache_dtype="auto",
            key_cache=None,
            value_cache=None,
            block_table=None,
            query_start_loc=None,
            seq_lens=None,
            max_seq_len=1,
            max_query_len=1,
            k_scale=None,
            v_scale=None,
            is_block_table_ptr=True,
        )


@pytest.mark.parametrize(
    "capability,block_size,expected_tile,num_warps",
    [
        ((6, 1), 16, (64, 32), 8),
        ((6, 1), 272, (64, 32), 8),
        ((6, 1), 544, (64, 32), 8),
        ((8, 9), 16, (128, 64), 4),
        ((8, 9), 272, (128, 64), 4),
        ((8, 9), 544, (128, 64), 4),
    ],
)
def test_prefix_prefill_nonstandard_block_size_tiles(
    monkeypatch, capability, block_size, expected_tile, num_warps
):
    """#54194: prefix-prefill tiling is independent of the KV page size.

    Non-power-of-2 pages (272/544 for Mamba-aligned hybrid models) use the
    same starting tile as power-of-2 pages; on sm_61 the 48 KiB guard shrinks
    it to the same tile used for power-of-2 pages.
    """
    monkeypatch.setattr(
        prefix_prefill, "current_platform", FakeCudaPlatform(capability)
    )
    kernel = SpyKernel()
    fallback = []
    monkeypatch.setattr(prefix_prefill, "_fwd_kernel", kernel)
    monkeypatch.setattr(
        prefix_prefill,
        "_run_torch_sdpa_prefix_prefill",
        lambda *a, **k: fallback.append(k),
    )
    case = _base_inputs([(8, 16)], 4, 1, 128, torch.float16, block_size=block_size)
    _call_context(case, sliding_window=32)
    assert not fallback
    assert len(kernel.launches) == 1
    kwargs = kernel.launches[0]["kwargs"]
    assert (kwargs["BLOCK_M"], kwargs["BLOCK_N"]) == expected_tile
    assert kwargs["BLOCK_SIZE"] == 32
    assert kwargs["BLOCK_DMODEL"] == 128
    assert kwargs["PHYSICAL_BLOCK_SIZE"] == block_size
    assert kwargs["num_warps"] == num_warps


@pytest.mark.parametrize(
    "block_size,expected_align",
    [(16, 32), (32, 32), (48, 96), (272, 544), (544, 544)],
)
def test_prefix_prefill_swa_ctx_skip_align(monkeypatch, block_size, expected_align):
    """#63867: CTX_SKIP_ALIGN is lcm(TRITON_BLOCK_SIZE, page size)."""
    monkeypatch.setattr(prefix_prefill, "current_platform", FakeCudaPlatform((6, 1)))
    kernel = SpyKernel()
    fallback = []
    monkeypatch.setattr(prefix_prefill, "_fwd_kernel", kernel)
    monkeypatch.setattr(
        prefix_prefill,
        "_run_torch_sdpa_prefix_prefill",
        lambda *a, **k: fallback.append(k),
    )
    case = _base_inputs([(8, 16)], 4, 1, 128, torch.float16, block_size=block_size)
    _call_context(case, sliding_window=32)
    assert not fallback
    assert len(kernel.launches) == 1
    kwargs = kernel.launches[0]["kwargs"]
    assert kwargs["CTX_SKIP_ALIGN"] == expected_align
    assert kwargs["SLIDING_WINDOW"] == 32
    assert kwargs["PHYSICAL_BLOCK_SIZE"] == block_size


def test_prefix_prefill_cached_kv_routes_kv_from_cache(monkeypatch):
    """#48257: context_attention_fwd(q, None, None, ...) reads K/V from cache."""
    monkeypatch.setattr(prefix_prefill, "current_platform", FakeCudaPlatform((6, 1)))
    kernel = SpyKernel()
    fallback = []
    monkeypatch.setattr(prefix_prefill, "_fwd_kernel", kernel)
    monkeypatch.setattr(
        prefix_prefill,
        "_run_torch_sdpa_prefix_prefill",
        lambda *a, **k: fallback.append(k),
    )
    case = _base_inputs([(8, 16)], 4, 1, 128, torch.float16)
    out = torch.zeros_like(case["q"])
    prefix_prefill.context_attention_fwd(
        case["q"], None, None, out, **_context_kwargs(case)
    )
    assert not fallback
    assert len(kernel.launches) == 1
    kwargs = kernel.launches[0]["kwargs"]
    assert kwargs["KV_FROM_CACHE"] is True
    assert kwargs["BLOCK_M"] == 64
    assert kwargs["BLOCK_N"] == 32
    assert kwargs["BLOCK_DMODEL"] == 128
    # num_kv_heads comes from the k_cache (1), not the dense k input.
    assert kwargs["num_queries_per_kv"] == 4
    assert kwargs["num_warps"] == 8
    # Mixed None/tensor K/V is rejected up front.
    with pytest.raises(AssertionError):
        prefix_prefill.context_attention_fwd(
            case["q"], None, case["v"], out, **_context_kwargs(case)
        )


def test_prefix_prefill_cached_kv_large_head_routes_to_torch(monkeypatch):
    """#48257: the sm_61 torch fallback also learns the cached-KV case."""
    monkeypatch.setattr(prefix_prefill, "current_platform", FakeCudaPlatform((6, 1)))
    kernel = SpyKernel()
    fallback = []
    monkeypatch.setattr(prefix_prefill, "_fwd_kernel", kernel)
    monkeypatch.setattr(
        prefix_prefill,
        "_run_torch_sdpa_prefix_prefill",
        lambda *a, **k: fallback.append(k),
    )
    case = _base_inputs([(8, 16)], 4, 1, 512, torch.float16)
    out = torch.zeros_like(case["q"])
    prefix_prefill.context_attention_fwd(
        case["q"], None, None, out, **_context_kwargs(case)
    )
    assert len(kernel.launches) == 0
    assert len(fallback) == 1
    assert fallback[0]["kv_from_cache"] is True


@pytest.mark.parametrize("sliding_window", [0, 8])
def test_bounded_torch_prefix_fallback_cached_kv_matches_reference(sliding_window):
    case = _make_cached_case([(20, 50), (7, 10)], 2, 1, 32, dtype=torch.float32, seed=6)
    out = torch.zeros_like(case["q"])
    prefix_prefill._run_torch_sdpa_prefix_prefill(
        case["q"],
        case["q"],  # placeholder for the unused dense K arg
        case["q"],  # placeholder for the unused dense V arg
        out,
        case["k_cache"],
        case["v_cache"],
        case["block_table"],
        case["b_start"],
        case["b_seq"],
        sm_scale=1.0 / (32**0.5),
        sliding_window=sliding_window,
        skip_decode=False,
        kv_from_cache=True,
    )
    expected = _reference(case, sliding_window=sliding_window)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0)
