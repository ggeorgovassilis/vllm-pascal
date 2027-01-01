# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# The kernels in this file are adapted from LightLLM's context_attention_fwd:
# https://github.com/ModelTC/lightllm/blob/main/lightllm/models/llama/triton_kernel/context_flashattention_nopad.py

import math

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

# Static kernels parameters
BASE_BLOCK = 128 if current_platform.has_device_capability(80) else 64
NUM_WARPS = 4 if current_platform.is_rocm() else 8

# To check compatibility
IS_TURING = current_platform.get_device_capability() == (7, 5)
float8_info = torch.finfo(current_platform.fp8_dtype())


# Bounded-memory torch fallback tiling. The torch fallback is only used when
# the tiled Triton kernels cannot fit the Pascal 48 KiB shared-memory limit
# (or for ALiBi with large head sizes). Instead of materialising
# [heads, query_len, seq_len] attention logits (quadratic in sequence length),
# it tiles both queries and keys and accumulates attention with an online
# softmax in fp32. The fp32 logits tile is capped at
# _TORCH_FALLBACK_LOGITS_BUDGET_BYTES regardless of seq_len.
_TORCH_FALLBACK_QUERY_TILE = 64
_TORCH_FALLBACK_LOGITS_BUDGET_BYTES = 64 * 1024 * 1024
_TORCH_FALLBACK_MIN_KEY_TILE = 256
_TORCH_FALLBACK_MAX_KEY_TILE = 4096


def _torch_fallback_key_tile(num_query_heads: int) -> int:
    per_key = 4 * max(1, num_query_heads) * _TORCH_FALLBACK_QUERY_TILE
    tile = _TORCH_FALLBACK_LOGITS_BUDGET_BYTES // per_key
    tile = max(_TORCH_FALLBACK_MIN_KEY_TILE, min(_TORCH_FALLBACK_MAX_KEY_TILE, tile))
    return 1 << (tile.bit_length() - 1)


def _gather_paged_kv_range(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    start: int,
    end: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Gather K/V rows for logical positions [start, end) from paged caches.

    Only the touched physical blocks are copied (O(tile) memory); the full
    paged cache is never flattened/transposed.
    key_cache: [num_blocks, num_kv_heads, head_chunks, block_size, x]
    value_cache: [num_blocks, num_kv_heads, head_size, block_size]
    Returns ([n, num_kv_heads, head_size], [n, num_kv_heads, head_size]).
    """
    if end <= start:
        return None
    block_size = value_cache.shape[3]
    first_block = start // block_size
    last_block = (end - 1) // block_size
    physical_blocks = block_table_row[first_block : last_block + 1].to(torch.long)
    num_blocks = physical_blocks.numel()
    k_blocks = key_cache.index_select(0, physical_blocks)
    k_flat = k_blocks.permute(0, 3, 1, 2, 4).reshape(
        num_blocks * block_size,
        k_blocks.shape[1],
        key_cache.shape[2] * key_cache.shape[4],
    )
    v_blocks = value_cache.index_select(0, physical_blocks)
    v_flat = v_blocks.permute(0, 3, 1, 2).reshape(
        num_blocks * block_size, v_blocks.shape[1], v_blocks.shape[2]
    )
    local_start = start - first_block * block_size
    local_end = end - first_block * block_size
    return k_flat[local_start:local_end], v_flat[local_start:local_end]


def _run_torch_sdpa_prefix_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    b_loc: torch.Tensor,
    b_start_loc: torch.Tensor,
    b_seq_len: torch.Tensor,
    *,
    sm_scale: float,
    sliding_window: int,
    skip_decode: bool,
    alibi_slopes: torch.Tensor | None = None,
    kv_from_cache: bool = False,
) -> None:
    """Bounded-memory torch SDPA fallback for prefix prefill/extend.

    Queries are processed in tiles of _TORCH_FALLBACK_QUERY_TILE and keys in
    tiles bounded by _TORCH_FALLBACK_LOGITS_BUDGET_BYTES, with an online
    softmax accumulated in fp32. Peak logits memory is
    O(heads * query_tile * key_tile) and independent of seq_len; only the
    touched KV-cache blocks are gathered per key tile.

    With ``kv_from_cache`` the current chunk K/V are not passed as dense
    tensors (``k``/``v`` are unused placeholders); the whole sequence
    including the current chunk is read back from the paged KV cache.
    """
    num_query_heads = q.shape[1]
    # On the cached-KV path k/v are placeholders; the KV-head count comes
    # from the cache.
    num_kv_heads = k_cache.shape[1] if kv_from_cache else k.shape[1]
    enable_gqa = num_query_heads > num_kv_heads
    queries_per_kv = num_query_heads // num_kv_heads if enable_gqa else 1
    neg_inf = float("-inf")
    key_tile = _torch_fallback_key_tile(num_query_heads)
    query_tile = _TORCH_FALLBACK_QUERY_TILE
    num_reqs = b_seq_len.shape[0]

    for req_idx in range(num_reqs):
        start = int(b_start_loc[req_idx].item())
        end = int(b_start_loc[req_idx + 1].item())
        query_len = end - start

        if query_len <= 0:
            continue
        if skip_decode and query_len == 1:
            continue

        seq_len = int(b_seq_len[req_idx].item())
        prefix_len = seq_len - query_len
        # Cached K/V: the current chunk is read back from the paged cache too,
        # so the whole sequence [0, seq_len) lives there.
        cache_len = seq_len if kv_from_cache else prefix_len
        block_row = b_loc[req_idx]
        head_size = q.shape[-1]

        slopes = None
        if alibi_slopes is not None:
            slopes = alibi_slopes.to(device=q.device, dtype=torch.float32)

        for q_offset in range(0, query_len, query_tile):
            q_offset_end = min(q_offset + query_tile, query_len)
            q_block_len = q_offset_end - q_offset
            q_pos_long = prefix_len + torch.arange(
                q_offset, q_offset_end, device=q.device, dtype=torch.long
            )
            q_pos_f = q_pos_long.to(torch.float32)
            q_block = (
                q[start + q_offset : start + q_offset_end]
                .movedim(0, 1)
                .to(torch.float32)
            )

            key_end = min(seq_len, int(q_pos_long[-1].item()) + 1)
            key_start = 0
            if sliding_window > 0:
                key_start = max(0, int(q_pos_long[0].item()) - sliding_window + 1)

            m_i = torch.full(
                (num_query_heads, q_block_len),
                neg_inf,
                dtype=torch.float32,
                device=q.device,
            )
            l_i = torch.zeros_like(m_i)
            acc = torch.zeros(
                (num_query_heads, q_block_len, head_size),
                dtype=torch.float32,
                device=q.device,
            )

            for k_start in range(key_start, key_end, key_tile):
                k_end = min(k_start + key_tile, key_end)
                parts_k: list[torch.Tensor] = []
                parts_v: list[torch.Tensor] = []
                cache_end = min(k_end, cache_len)
                if k_start < cache_end:
                    gathered = _gather_paged_kv_range(
                        k_cache, v_cache, block_row, k_start, cache_end
                    )
                    if gathered is not None:
                        parts_k.append(gathered[0])
                        parts_v.append(gathered[1])
                new_start = max(k_start, cache_len)
                if new_start < k_end:
                    new_lo = start + (new_start - prefix_len)
                    new_hi = start + (k_end - prefix_len)
                    parts_k.append(k[new_lo:new_hi])
                    parts_v.append(v[new_lo:new_hi])
                if len(parts_k) == 1:
                    k_tile, v_tile = parts_k[0], parts_v[0]
                else:
                    k_tile = torch.cat(parts_k, dim=0)
                    v_tile = torch.cat(parts_v, dim=0)

                k_f = k_tile.movedim(0, 1).to(torch.float32)
                v_f = v_tile.movedim(0, 1).to(torch.float32)
                if enable_gqa:
                    k_f = k_f.repeat_interleave(queries_per_kv, dim=0)
                    v_f = v_f.repeat_interleave(queries_per_kv, dim=0)

                k_pos_long = torch.arange(k_start, k_end, device=q.device)
                k_pos_f = k_pos_long.to(torch.float32)
                scores = torch.matmul(q_block, k_f.transpose(-1, -2)) * sm_scale

                allowed = q_pos_long[:, None] >= k_pos_long[None, :]
                if sliding_window > 0:
                    allowed &= (q_pos_long[:, None] - k_pos_long[None, :]) < (
                        sliding_window
                    )
                if slopes is not None:
                    rel_pos = k_pos_f[None, :] - q_pos_f[:, None]
                    scores = scores + slopes[:, None, None] * rel_pos[None, :, :]
                scores = scores.masked_fill(~allowed.unsqueeze(0), neg_inf)

                m_ij = scores.max(dim=-1).values
                m_new = torch.maximum(m_i, m_ij)
                finite = torch.isfinite(m_new)
                m_safe = torch.where(finite, m_new, torch.zeros_like(m_new))
                p = torch.exp(scores - m_safe.unsqueeze(-1))
                alpha = torch.where(
                    torch.isfinite(m_i),
                    torch.exp(m_i - m_safe),
                    torch.zeros_like(m_i),
                )
                acc = acc * alpha.unsqueeze(-1) + torch.matmul(p, v_f)
                l_i = l_i * alpha + p.sum(dim=-1)
                m_i = torch.where(finite, m_new, m_i)

            out = acc / l_i.unsqueeze(-1).clamp_min(1e-30)
            o[start + q_offset : start + q_offset_end].copy_(
                out.movedim(0, 1).to(o.dtype)
            )


# Here's an example autotuner config for this kernel. This config does provide
# a performance improvement, but dramatically increases first call latency in
# triton 3.2. Because of this tradeoff, it's currently commented out.
# @triton.autotune(
#     configs=[
#         triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64, \
#                         "num_unroll_cache": 4, \
#                         "num_unroll_request": 1 } | \
#                         ({"kpack": 2, "waves_per_eu": 2} \
#                             if current_platform.is_rocm() else {}), \
#                         num_warps=4, \
#                         num_stages=1)
#     ],
#     key=["BLOCK_SIZE", "MAX_Q_LEN", "MAX_CTX_LEN"]
# )
@triton.jit
def _fwd_kernel(
    Q,
    K,
    V,
    K_cache,
    V_cache,
    sink_ptr,
    B_Loc,
    sm_scale,
    k_scale,
    v_scale,
    out_scale_inv,
    B_Start_Loc,
    B_Seqlen,
    x: tl.constexpr,
    Out,
    stride_b_loc_b,
    stride_b_loc_s,
    stride_qbs,
    stride_qh,
    stride_qd,
    stride_kbs,
    stride_kh,
    stride_kd,
    stride_vbs,
    stride_vh,
    stride_vd,
    stride_obs,
    stride_oh,
    stride_od,
    stride_k_cache_bs,
    stride_k_cache_h,
    stride_k_cache_d,
    stride_k_cache_bl: tl.constexpr,
    stride_k_cache_x,
    stride_v_cache_bs,
    stride_v_cache_h,
    stride_v_cache_d,
    stride_v_cache_bl,
    num_queries_per_kv: tl.constexpr,
    IN_PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DMODEL_PADDED: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    PHYSICAL_BLOCK_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    CTX_SKIP_ALIGN: tl.constexpr,
    num_unroll_cache: tl.constexpr,
    num_unroll_request: tl.constexpr,
    SKIP_DECODE: tl.constexpr,
    USE_SINKS: tl.constexpr,
    USE_FP8: tl.constexpr,
    MAX_Q_LEN: tl.constexpr = 0,
    MAX_CTX_LEN: tl.constexpr = 0,
    FP8_MIN: tl.constexpr = float8_info.min,
    FP8_MAX: tl.constexpr = float8_info.max,
    # When True, the current-chunk K/V are not provided as dense tensors
    # (`K`/`V` are unused placeholders); instead they are read back from the
    # paged KV cache. This supports layers that re-attend an already-cached
    # sequence with query only (e.g. IQuest LoopCoder's `attn(q, None, None)`).
    KV_FROM_CACHE: tl.constexpr = False,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    start_m = tl.program_id(2)

    cur_kv_head = cur_head // num_queries_per_kv

    cur_batch_seq_len = tl.load(B_Seqlen + cur_batch)
    cur_batch_in_all_start_index = tl.load(B_Start_Loc + cur_batch)
    cur_batch_in_all_stop_index = tl.load(B_Start_Loc + cur_batch + 1)
    cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index
    cur_batch_ctx_len = cur_batch_seq_len - cur_batch_query_len

    if SKIP_DECODE and cur_batch_query_len == 1:
        return

    # start position inside of the query
    # generally, N goes over kv, while M goes over query_len
    block_start_loc = BLOCK_M * start_m

    # initialize offsets
    # [BLOCK_SIZE]; starts at 0
    offs_bs_n = tl.arange(0, BLOCK_SIZE)
    # [N]; starts at 0
    offs_n = tl.arange(0, BLOCK_N)
    # [D]; starts at 0
    offs_d = tl.arange(0, BLOCK_DMODEL_PADDED)
    # [M]; starts at current position in query
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    # [M,D]
    off_q = (
        (cur_batch_in_all_start_index + offs_m[:, None]) * stride_qbs
        + cur_head * stride_qh
        + offs_d[None, :] * stride_qd
    )

    dim_mask = tl.where(tl.arange(0, BLOCK_DMODEL_PADDED) < BLOCK_DMODEL, 1, 0).to(
        tl.int1
    )  # [D]

    q = tl.load(
        Q + off_q,
        mask=dim_mask[None, :] & (offs_m[:, None] < cur_batch_query_len),
        other=0.0,
    )  # [M,D]

    # initialize pointer to m and l
    if not USE_SINKS:
        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    else:
        m_i = tl.load(
            sink_ptr + tl.full([BLOCK_M], cur_head, dtype=tl.int64),
            mask=(offs_m < cur_batch_query_len),
            other=float("-inf"),
        ).to(dtype=tl.float32)
        l_i = tl.where(m_i > float("-inf"), 1.0, 0.0)

    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL_PADDED], dtype=tl.float32)  # [M,D]

    ctx_loop_start = 0
    if SLIDING_WINDOW > 0:
        # Oldest key the first query row in this program can see.
        ctx_loop_start = tl.maximum(
            0, cur_batch_ctx_len + block_start_loc - SLIDING_WINDOW + 1
        )
        ctx_loop_start = tl.minimum(ctx_loop_start, cur_batch_ctx_len)
        # Round down to a tile so no in-window key is dropped.
        ctx_loop_start = (ctx_loop_start // CTX_SKIP_ALIGN) * CTX_SKIP_ALIGN

    # compute query against context (no causal mask here)
    # Ignore [0, ctx_loop_start): masked for every query row in this program.
    # Counting from 0 keeps V-cache loads vectorized for caches over 2 GB.
    B_Loc_ctx = B_Loc + (ctx_loop_start // PHYSICAL_BLOCK_SIZE) * stride_b_loc_s
    for rel_start_n in tl.range(0, cur_batch_ctx_len - ctx_loop_start, BLOCK_SIZE):
        start_n = ctx_loop_start + rel_start_n
        # Under a block size of 544 (Qwen/Qwen3-Next-80B-A3B-Thinking),
        # replace one physical block every 17 32-Tile blocks
        # Calculate the logical block index of each of the 32 tokens
        # in the current Tile (handling cross-block cases).
        token_indices = start_n + offs_bs_n
        # Cache offsets count from B_Loc_ctx's first block, not the sequence start.
        cache_indices = rel_start_n + offs_bs_n
        bn_logical_indices = cache_indices // PHYSICAL_BLOCK_SIZE

        # 2. Vectorized loading of physical block IDs from B_Loc
        bn = tl.load(
            B_Loc_ctx + cur_batch * stride_b_loc_b + bn_logical_indices * stride_b_loc_s
        ).to(tl.int64)

        # 3. Calculate the exact offset of
        # each token within its physical block.
        internal_offsets = cache_indices % PHYSICAL_BLOCK_SIZE

        # Addressing of K (5D)
        off_k = (
            bn[None, :] * stride_k_cache_bs
            + cur_kv_head * stride_k_cache_h
            + (offs_d[:, None] // x) * stride_k_cache_d
            + internal_offsets[None, :] * stride_k_cache_bl
            + (offs_d[:, None] % x) * stride_k_cache_x
        )

        # Addressing of V (4D)
        off_v = (
            bn[:, None] * stride_v_cache_bs
            + cur_kv_head * stride_v_cache_h
            + offs_d[None, :] * stride_v_cache_d
            + internal_offsets[:, None] * stride_v_cache_bl
        )

        if (
            start_n + BLOCK_SIZE > cur_batch_ctx_len
            or BLOCK_DMODEL != BLOCK_DMODEL_PADDED
        ):
            k_load = tl.load(
                K_cache + off_k,
                mask=dim_mask[:, None] & (token_indices[None, :] < cur_batch_ctx_len),
                other=0.0,
            )  # [D,N]
        else:
            k_load = tl.load(K_cache + off_k)

        if k_load.dtype.is_fp8():
            k = (k_load.to(tl.float32) * tl.load(k_scale)).to(q.dtype)
        else:
            k = k_load

        # qk = tl.zeros([BLOCK_M, BLOCK_SIZE], dtype=tl.float32)  # [M,N]
        qk = sm_scale * tl.dot(q, k, input_precision=IN_PRECISION)
        qk = tl.where(
            (start_n + offs_bs_n[None, :]) < cur_batch_ctx_len, qk, float("-inf")
        )
        # qk *= sm_scale
        if SLIDING_WINDOW > 0:
            # (cur_batch_ctx_len + offs_m[:, None]) are the positions of
            # Q entries in sequence
            # (start_n + offs_bs_n[None, :]) are the positions of
            # KV entries in sequence
            # So the condition makes sure each entry in Q only attends
            # to KV entries not more than SLIDING_WINDOW away.
            #
            # We can't use -inf here, because the
            # sliding window may lead to the entire row being masked.
            # This then makes m_ij contain -inf, which causes NaNs in
            # exp().
            qk = tl.where(
                (cur_batch_ctx_len + offs_m[:, None]) - (start_n + offs_bs_n[None, :])
                < SLIDING_WINDOW,
                qk,
                float("-inf"),
            )

        # compute running maximum
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        p = tl.where(m_ij[:, None] == float("-inf"), 0.0, p)
        l_ij = tl.sum(p, axis=1)
        alpha = tl.exp(m_i - m_ij)
        alpha = tl.where(m_i == float("-inf"), 0.0, alpha)
        acc = acc * alpha[:, None]

        # update acc
        if (
            start_n + BLOCK_SIZE > cur_batch_ctx_len
            or BLOCK_DMODEL != BLOCK_DMODEL_PADDED
        ):
            v_load = tl.load(
                V_cache + off_v,
                mask=dim_mask[None, :]
                & ((start_n + offs_bs_n[:, None]) < cur_batch_ctx_len),
                other=0.0,
            )  # [N,D]
        else:
            v_load = tl.load(V_cache + off_v)

        if v_load.dtype.is_fp8():
            v = (v_load.to(tl.float32) * tl.load(v_scale)).to(q.dtype)
        else:
            v = v_load
        p = p.to(v.dtype)

        acc = tl.dot(p, v, acc=acc, input_precision=IN_PRECISION)
        # # update m_i and l_i
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    off_k = (
        offs_n[None, :] * stride_kbs
        + cur_kv_head * stride_kh
        + offs_d[:, None] * stride_kd
    )
    off_v = (
        offs_n[:, None] * stride_vbs
        + cur_kv_head * stride_vh
        + offs_d[None, :] * stride_vd
    )
    k_ptrs = K + off_k
    v_ptrs = V + off_v

    # block_mask is 0 when we're already past the current query length
    block_mask = tl.where(block_start_loc < cur_batch_query_len, 1, 0)

    # compute query against itself (with causal mask)
    for start_n in tl.range(0, block_mask * (start_m + 1) * BLOCK_M, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        # -- compute qk ----
        if KV_FROM_CACHE:
            # Current-chunk K/V are not passed densely; read them from the paged
            # cache at their absolute positions [ctx_len, ctx_len + query_len),
            # reusing the same addressing as the context loop above.
            cache_token_idx = cur_batch_ctx_len + start_n + offs_n
            # Padded lanes of the last tile can index past the sequence end;
            # mask the block-table load so they don't read past this batch's
            # row (they are dropped by the K/V load mask below anyway).
            cache_token_valid = (start_n + offs_n) < cur_batch_query_len
            bn_logical_cur = cache_token_idx // PHYSICAL_BLOCK_SIZE
            bn_cur = tl.load(
                B_Loc + cur_batch * stride_b_loc_b + bn_logical_cur * stride_b_loc_s,
                mask=cache_token_valid,
                other=0,
            ).to(tl.int64)
            internal_cur = cache_token_idx % PHYSICAL_BLOCK_SIZE
            off_k_cur = (
                bn_cur[None, :] * stride_k_cache_bs
                + cur_kv_head * stride_k_cache_h
                + (offs_d[:, None] // x) * stride_k_cache_d
                + internal_cur[None, :] * stride_k_cache_bl
                + (offs_d[:, None] % x) * stride_k_cache_x
            )
            off_v_cur = (
                bn_cur[:, None] * stride_v_cache_bs
                + cur_kv_head * stride_v_cache_h
                + offs_d[None, :] * stride_v_cache_d
                + internal_cur[:, None] * stride_v_cache_bl
            )
            k_cur_load = tl.load(
                K_cache + off_k_cur,
                mask=dim_mask[:, None]
                & ((start_n + offs_n[None, :]) < cur_batch_query_len),
                other=0.0,
            )
            if k_cur_load.dtype.is_fp8():
                k = (k_cur_load.to(tl.float32) * tl.load(k_scale)).to(q.dtype)
            else:
                k = k_cur_load
        else:
            k = tl.load(
                k_ptrs + (cur_batch_in_all_start_index + start_n) * stride_kbs,
                mask=dim_mask[:, None]
                & ((start_n + offs_n[None, :]) < cur_batch_query_len),
                other=0.0,
            )

        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        qk = tl.dot(q, k, acc=qk, input_precision=IN_PRECISION)
        qk *= sm_scale
        # apply causal mask
        qk = tl.where(offs_m[:, None] >= (start_n + offs_n[None, :]), qk, float("-inf"))
        if SLIDING_WINDOW > 0:
            qk = tl.where(
                offs_m[:, None] - (start_n + offs_n[None, :]) < SLIDING_WINDOW,
                qk,
                float("-inf"),
            )

        # compute running maximum
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        p = tl.where(m_ij[:, None] == float("-inf"), 0.0, p)
        l_ij = tl.sum(p, axis=1)
        alpha = tl.exp(m_i - m_ij)
        # To prevent NaN from appearing in the first round
        alpha = tl.where(m_i == float("-inf"), 0.0, alpha)
        acc = acc * alpha[:, None]

        # update acc
        if KV_FROM_CACHE:
            # off_v_cur was computed together with off_k_cur above.
            v_cur_load = tl.load(
                V_cache + off_v_cur,
                mask=dim_mask[None, :]
                & ((start_n + offs_n[:, None]) < cur_batch_query_len),
                other=0.0,
            )
            if v_cur_load.dtype.is_fp8():
                v = (v_cur_load.to(tl.float32) * tl.load(v_scale)).to(q.dtype)
            else:
                v = v_cur_load
        else:
            v = tl.load(
                v_ptrs + (cur_batch_in_all_start_index + start_n) * stride_vbs,
                mask=dim_mask[None, :]
                & ((start_n + offs_n[:, None]) < cur_batch_query_len),
                other=0.0,
            )
        p = p.to(v.dtype)

        acc = tl.dot(p, v, acc=acc, input_precision=IN_PRECISION)
        # update m_i and l_i
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    acc = acc / (l_i[:, None] + 1e-10)

    # initialize pointers to output
    off_o = (
        (cur_batch_in_all_start_index + offs_m[:, None]) * stride_obs
        + cur_head * stride_oh
        + offs_d[None, :] * stride_od
    )
    out_ptrs = Out + off_o
    if USE_FP8:
        acc = acc * tl.load(out_scale_inv)
        acc = tl.clamp(acc, FP8_MIN, FP8_MAX)
    tl.store(
        out_ptrs, acc, mask=dim_mask[None, :] & (offs_m[:, None] < cur_batch_query_len)
    )
    return


@triton.jit
def _fwd_kernel_alibi(
    Q,
    K,
    V,
    K_cache,
    V_cache,
    B_Loc,
    sm_scale,
    k_scale,
    v_scale,
    B_Start_Loc,
    B_Seqlen,
    Alibi_slopes,
    block_size,
    x,
    Out,
    stride_b_loc_b,
    stride_b_loc_s,
    stride_qbs,
    stride_qh,
    stride_qd,
    stride_kbs,
    stride_kh,
    stride_kd,
    stride_vbs,
    stride_vh,
    stride_vd,
    stride_obs,
    stride_oh,
    stride_od,
    stride_k_cache_bs,
    stride_k_cache_h,
    stride_k_cache_d,
    stride_k_cache_bl,
    stride_k_cache_x,
    stride_v_cache_bs,
    stride_v_cache_h,
    stride_v_cache_d,
    stride_v_cache_bl,
    num_queries_per_kv: int,
    IN_PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,  # head size
    BLOCK_DMODEL_PADDED: tl.constexpr,  # head size padded to a power of 2
    BLOCK_N: tl.constexpr,
    SKIP_DECODE: tl.constexpr,
):
    # attn_bias[]
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    start_m = tl.program_id(2)

    cur_kv_head = cur_head // num_queries_per_kv

    # cur_batch_seq_len: the length of prompts
    # cur_batch_ctx_len: the length of prefix
    # cur_batch_in_all_start_index: the start id of the dim=0
    cur_batch_seq_len = tl.load(B_Seqlen + cur_batch)
    cur_batch_in_all_start_index = tl.load(B_Start_Loc + cur_batch)
    cur_batch_in_all_stop_index = tl.load(B_Start_Loc + cur_batch + 1)
    cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index
    cur_batch_ctx_len = cur_batch_seq_len - cur_batch_query_len

    if SKIP_DECODE and cur_batch_query_len == 1:
        return

    block_start_loc = BLOCK_M * start_m

    # initialize offsets
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL_PADDED)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    off_q = (
        (cur_batch_in_all_start_index + offs_m[:, None]) * stride_qbs
        + cur_head * stride_qh
        + offs_d[None, :] * stride_qd
    )

    dim_mask = tl.where(tl.arange(0, BLOCK_DMODEL_PADDED) < BLOCK_DMODEL, 1, 0).to(
        tl.int1
    )

    q = tl.load(
        Q + off_q,
        mask=dim_mask[None, :]
        & (offs_m[:, None] < cur_batch_seq_len - cur_batch_ctx_len),
        other=0.0,
    )

    # # initialize pointer to m and l
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL_PADDED], dtype=tl.float32)

    alibi_slope = tl.load(Alibi_slopes + cur_head)
    alibi_start_q = tl.arange(0, BLOCK_M) + block_start_loc + cur_batch_ctx_len
    alibi_start_k = 0
    for start_n in range(0, cur_batch_ctx_len, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        # -- compute qk ----
        bn = tl.load(
            B_Loc
            + cur_batch * stride_b_loc_b
            + ((start_n + offs_n) // block_size) * stride_b_loc_s,
            mask=(start_n + offs_n) < cur_batch_ctx_len,
            other=0,
        ).to(tl.int64)
        off_k = (
            bn[None, :] * stride_k_cache_bs
            + cur_kv_head * stride_k_cache_h
            + (offs_d[:, None] // x) * stride_k_cache_d
            + ((start_n + offs_n[None, :]) % block_size) * stride_k_cache_bl
            + (offs_d[:, None] % x) * stride_k_cache_x
        )
        off_v = (
            bn[:, None] * stride_v_cache_bs
            + cur_kv_head * stride_v_cache_h
            + offs_d[None, :] * stride_v_cache_d
            + (start_n + offs_n[:, None]) % block_size * stride_v_cache_bl
        )
        k_load = tl.load(
            K_cache + off_k,
            mask=dim_mask[:, None] & ((start_n + offs_n[None, :]) < cur_batch_ctx_len),
            other=0.0,
        )  # [D,N]

        if k_load.dtype.is_fp8():
            k = (k_load.to(tl.float32) * tl.load(k_scale)).to(q.dtype)
        else:
            k = k_load

        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        qk = tl.dot(q, k, acc=qk, input_precision=IN_PRECISION)
        qk = tl.where(
            (start_n + offs_n[None, :]) < cur_batch_ctx_len, qk, float("-inf")
        )
        qk *= sm_scale

        # load alibi
        alibi = (
            tl.arange(0, BLOCK_N)[None, :] + alibi_start_k - alibi_start_q[:, None]
        ) * alibi_slope
        alibi = tl.where(
            (alibi <= 0) & (alibi_start_q[:, None] < cur_batch_seq_len),
            alibi,
            float("-inf"),
        )
        qk += alibi
        alibi_start_k += BLOCK_N

        # -- compute m_ij, p, l_ij
        m_ij = tl.max(qk, 1)
        m_i_new = tl.maximum(m_i, m_ij)
        p = tl.math.exp(qk - m_i_new[:, None])
        l_ij = tl.sum(p, 1)
        # -- update m_i and l_i

        alpha = tl.math.exp(m_i - m_i_new)
        l_i_new = alpha * l_i + l_ij
        # -- update output accumulator --
        # scale p
        # scale acc
        acc_scale = alpha
        # acc_scale = l_i / l_i_new * alpha
        acc = acc * acc_scale[:, None]
        # update acc
        v_load = tl.load(
            V_cache + off_v,
            mask=dim_mask[None, :] & ((start_n + offs_n[:, None]) < cur_batch_ctx_len),
            other=0.0,
        )
        if v_load.dtype.is_fp8():
            v = (v_load.to(tl.float32) * tl.load(v_scale)).to(q.dtype)
        else:
            v = v_load
        p = p.to(v.dtype)

        acc = tl.dot(p, v, acc=acc, input_precision="ieee")
        # update m_i and l_i
        l_i = l_i_new
        m_i = m_i_new

    off_k = (
        offs_n[None, :] * stride_kbs
        + cur_kv_head * stride_kh
        + offs_d[:, None] * stride_kd
    )
    off_v = (
        offs_n[:, None] * stride_vbs
        + cur_kv_head * stride_vh
        + offs_d[None, :] * stride_vd
    )
    k_ptrs = K + off_k
    v_ptrs = V + off_v

    block_mask = tl.where(block_start_loc < cur_batch_seq_len - cur_batch_ctx_len, 1, 0)

    # init alibi
    alibi_slope = tl.load(Alibi_slopes + cur_head)
    alibi_start_q = tl.arange(0, BLOCK_M) + block_start_loc + cur_batch_ctx_len
    alibi_start_k = cur_batch_ctx_len
    # # init debugger
    # offset_db_q = tl.arange(0, BLOCK_M) + block_start_loc
    # offset_db_k = tl.arange(0, BLOCK_N)
    # calc q[BLOCK_M, BLOCK_MODEL] mul k[prefix_len: , BLOCK_DMODEL]
    for start_n in range(0, block_mask * (start_m + 1) * BLOCK_M, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        # -- compute qk ----
        k = tl.load(
            k_ptrs + (cur_batch_in_all_start_index + start_n) * stride_kbs,
            mask=dim_mask[:, None]
            & ((start_n + offs_n[None, :]) < cur_batch_seq_len - cur_batch_ctx_len),
            other=0.0,
        )

        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        qk = tl.dot(q, k, acc=qk, input_precision="ieee")
        qk *= sm_scale
        qk = tl.where(offs_m[:, None] >= (start_n + offs_n[None, :]), qk, float("-inf"))

        # load alibi
        alibi = (
            tl.arange(0, BLOCK_N)[None, :] + alibi_start_k - alibi_start_q[:, None]
        ) * alibi_slope
        alibi = tl.where(
            (alibi <= 0) & (alibi_start_q[:, None] < cur_batch_seq_len),
            alibi,
            float("-inf"),
        )
        qk += alibi
        alibi_start_k += BLOCK_N

        # -- compute m_ij, p, l_ij
        m_ij = tl.max(qk, 1)
        m_i_new = tl.maximum(m_i, m_ij)
        p = tl.math.exp(qk - m_i_new[:, None])
        l_ij = tl.sum(p, 1)
        # -- update m_i and l_i

        alpha = tl.math.exp(m_i - m_i_new)
        l_i_new = alpha * l_i + l_ij
        # -- update output accumulator --
        # scale p
        # scale acc
        acc_scale = alpha
        # acc_scale = l_i / l_i_new * alpha
        acc = acc * acc_scale[:, None]
        # update acc
        v = tl.load(
            v_ptrs + (cur_batch_in_all_start_index + start_n) * stride_vbs,
            mask=dim_mask[None, :]
            & ((start_n + offs_n[:, None]) < cur_batch_seq_len - cur_batch_ctx_len),
            other=0.0,
        )
        p = p.to(v.dtype)

        acc = tl.dot(p, v, acc=acc, input_precision="ieee")
        # update m_i and l_i
        l_i = l_i_new
        m_i = m_i_new

    acc = acc / l_i[:, None]

    # initialize pointers to output
    off_o = (
        (cur_batch_in_all_start_index + offs_m[:, None]) * stride_obs
        + cur_head * stride_oh
        + offs_d[None, :] * stride_od
    )
    out_ptrs = Out + off_o
    tl.store(
        out_ptrs,
        acc,
        mask=dim_mask[None, :]
        & (offs_m[:, None] < cur_batch_seq_len - cur_batch_ctx_len),
    )
    return


@torch.inference_mode()
def context_attention_fwd(
    q,
    k,
    v,
    o,
    kv_cache_dtype: str,
    k_cache,
    v_cache,
    b_loc,
    b_start_loc,
    b_seq_len,
    max_seq_len,
    max_input_len,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    alibi_slopes=None,
    sliding_window=None,
    sm_scale=None,
    skip_decode=False,
    fp8_out_scale=None,
    sinks=None,
    is_block_table_ptr: bool = False,
):
    # Pascal/pre-Ampere CUDA devices have a 48 KiB (49,152 B) shared-memory
    # limit and no native FP8 support. Reject combinations that would bypass
    # the torch SDPA fallback and route to the Triton kernels below, where
    # fp8e4nv fails to compile (requires sm_89+) or the launch exceeds the
    # shared-memory limit.
    if (
        current_platform.is_cuda()
        and current_platform.has_device_capability(60)
        and not current_platform.has_device_capability(80)
    ):
        if "fp8" in kv_cache_dtype:
            raise NotImplementedError(
                "FP8 KV cache "
                f"(kv_cache_dtype={kv_cache_dtype!r}) is not supported for "
                "prefix prefill on Pascal/pre-Ampere CUDA devices (compute "
                "capability 6.x/7.x): FP8 requires compute capability >= 8.9 "
                "and the Triton kernel exceeds the 48 KiB shared-memory "
                "limit. Use a non-fp8 KV cache dtype such as 'auto'."
            )
        if fp8_out_scale is not None:
            raise NotImplementedError(
                "FP8 attention output quantization (fp8_out_scale) is not "
                "supported for prefix prefill on Pascal/pre-Ampere CUDA "
                "devices (compute capability 6.x/7.x): fp8e4nv output storage "
                "requires compute capability >= 8.9 and exceeds the 48 KiB "
                "shared-memory limit. Use a non-quantized attention output."
            )
        if is_block_table_ptr:
            raise NotImplementedError(
                "is_block_table_ptr=True is not supported for prefix prefill "
                "on Pascal/pre-Ampere CUDA devices (compute capability 6.x/7.x): "
                "block-table pointer tables bypass the torch SDPA fallback and "
                "route to Triton kernels limited to 48 KiB shared memory. Pass "
                "physical block indices in the block table instead."
            )
    q_dtype_is_f32 = q.dtype is torch.float32

    # Turing does have tensor core for float32 multiplication
    # use ieee as fallback for triton kernels work. There is also
    # warning on vllm/config.py to inform users this fallback
    # implementation
    IN_PRECISION = "ieee" if IS_TURING and q_dtype_is_f32 else None

    # Conversion of FP8 Tensor from uint8 storage to
    # appropriate torch.dtype for interpretation by Triton
    if "fp8" in kv_cache_dtype:
        assert k_cache.dtype in [torch.uint8, current_platform.fp8_dtype()]
        assert v_cache.dtype in [torch.uint8, current_platform.fp8_dtype()]

        if kv_cache_dtype in ("fp8", "fp8_e4m3"):
            target_dtype = current_platform.fp8_dtype()
        elif kv_cache_dtype == "fp8_e5m2":
            target_dtype = torch.float8_e5m2
        else:
            raise ValueError("Unsupported FP8 dtype:", kv_cache_dtype)

        k_cache = k_cache.view(target_dtype)
        v_cache = v_cache.view(target_dtype)

    if (
        k_cache.dtype == torch.uint8
        or v_cache.dtype == torch.uint8
        and kv_cache_dtype == "auto"
    ):
        raise ValueError(
            "kv_cache_dtype='auto' unsupported for\
            FP8 KV Cache prefill kernel"
        )

    assert (k is None) == (v is None), (
        "k and v must both be None (cached-K/V path) or both be tensors"
    )
    kv_from_cache = k is None
    if kv_from_cache:
        if alibi_slopes is not None:
            raise NotImplementedError(
                "context_attention_fwd with cached K/V (key=None) is not "
                "supported together with ALiBi slopes."
            )
        # k_cache: [num_blocks, num_kv_heads, head_size // x, block_size, x]
        num_kv_heads = k_cache.shape[1]
        Lq = Lk = Lv = q.shape[-1]
        # q is a never-dereferenced placeholder for the dense K/V pointer args.
        k = q
        v = q
    else:
        num_kv_heads = k.shape[1]
        Lq, Lk, Lv = q.shape[-1], k.shape[-1], v.shape[-1]

    # shape constraints
    assert Lq == Lk and Lk == Lv
    # round up Lk to a power of 2 - this is required for Triton block size
    Lk_padded = triton.next_power_of_2(Lk)

    if sm_scale is None:
        sm_scale = 1.0 / (Lq**0.5)
    batch, head = b_seq_len.shape[0], q.shape[1]
    num_queries_per_kv = q.shape[1] // num_kv_heads

    assert batch + 1 == len(b_start_loc)

    # 0 means "disable"
    if sliding_window is None or sliding_window <= 0:
        sliding_window = 0

    if is_block_table_ptr:
        kv_element_size = k_cache.element_size()
        block_byte_stride = k_cache.stride(0) * kv_element_size
        # The physical starting point of the obtained KV Cache Pool
        base_addr = k_cache.data_ptr()

        mask = b_loc > 0
        processed_b_loc = torch.where(
            mask, (b_loc - base_addr) // block_byte_stride, b_loc
        ).to(torch.int32)
    else:
        processed_b_loc = b_loc.to(torch.int32)

    if alibi_slopes is not None:
        assert sinks is None, "Sinks arg is not supported with alibi"
        assert fp8_out_scale is None, "FP8 output not supported with alibi"
        # need to reduce num. blocks when using fp32
        # due to increased use of GPU shared memory
        # if q.dtype is torch.float32:
        BLOCK = BASE_BLOCK // 2 if q_dtype_is_f32 else BASE_BLOCK
        # Pascal (CC 6.x) has a 48 KiB (49,152 B) shared-memory limit per
        # block. The alibi kernel's default tile overflows it for head sizes
        # >= 128 (sm_61, BLOCK=64, head_size=128 fp16 -> 65,536 B), so shrink
        # BLOCK_M/BLOCK_N to fit. Measured sm_61 shared memory:
        #   BLOCK=64, head_size<=64 fp16: 24-32 KiB
        #   BLOCK=32, head_size<=128    : 32 KiB (fp16), 36 KiB (fp32)
        #   BLOCK=16, head_size<=256    : 32 KiB (fp16), 33 KiB (fp32)
        is_pascal_cuda = (
            current_platform.is_cuda()
            and current_platform.has_device_capability(60)
            and not current_platform.has_device_capability(80)
        )
        if is_pascal_cuda:
            if Lk_padded > 256:
                # Even BLOCK=16 exceeds the limit for head sizes > 256.
                if "fp8" not in kv_cache_dtype:
                    _run_torch_sdpa_prefix_prefill(
                        q,
                        k,
                        v,
                        o,
                        k_cache,
                        v_cache,
                        b_loc,
                        b_start_loc,
                        b_seq_len,
                        sm_scale=sm_scale,
                        # the alibi Triton kernel ignores sliding_window
                        sliding_window=0,
                        skip_decode=skip_decode,
                        alibi_slopes=alibi_slopes,
                    )
                    return
                raise ValueError(
                    f"ALiBi with head_size {Lk} and fp8 KV cache is not "
                    "supported on Pascal (CC < 8.0): the Triton alibi kernel "
                    "exceeds the 48 KiB shared-memory limit and the torch SDPA "
                    "fallback does not support fp8 KV cache."
                )
            if Lk_padded > 128:
                BLOCK = 16
            elif Lk_padded > 64 or q_dtype_is_f32:
                BLOCK = 32
            else:
                BLOCK = 64
        # batch, head,
        grid = (batch, head, triton.cdiv(max_input_len, BLOCK))
        _fwd_kernel_alibi[grid](
            q,
            k,
            v,
            k_cache,
            v_cache,
            b_loc,
            sm_scale,
            k_scale,
            v_scale,
            b_start_loc,
            b_seq_len,
            alibi_slopes,
            v_cache.shape[3],
            k_cache.shape[4],
            o,
            b_loc.stride(0),
            b_loc.stride(1),
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            k_cache.stride(4),  # [num_blocks, num_kv_heads, head_size/x, block_size, x]
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            v_cache.stride(3),  # [num_blocks, num_kv_heads, head_size, block_size]
            num_queries_per_kv=num_queries_per_kv,
            IN_PRECISION=IN_PRECISION,
            BLOCK_M=BLOCK,
            BLOCK_DMODEL=Lk,
            BLOCK_DMODEL_PADDED=Lk_padded,
            BLOCK_N=BLOCK,
            SKIP_DECODE=skip_decode,
            num_warps=NUM_WARPS,
            num_stages=1,
        )
        return

    max_seq_len = 0 if max_seq_len is None else max_seq_len
    extra_kargs = {}
    if current_platform.is_rocm():
        extra_kargs = {}

    real_block_size = v_cache.shape[3]
    # The kernel resolves each context token against PHYSICAL_BLOCK_SIZE
    # individually (token_indices // PHYSICAL_BLOCK_SIZE + B_Loc load), so
    # tiles need not divide the page size. (vllm-project/vllm#54194)
    BLOCK_M = 128
    BLOCK_N = 64
    TRITON_BLOCK_SIZE = 32

    # Pascal (CC 6.x) has a 48 KiB (49,152 B) shared-memory limit per block.
    # On sm_61 the non-alibi kernel's shared memory (with
    # N = max(BLOCK_N, BLOCK_SIZE) and D = BLOCK_DMODEL_PADDED) is:
    #   fp16/bf16: 4 * (BLOCK_M * D + N * max(D, BLOCK_M)) bytes
    #   fp32:      4 * ((BLOCK_M + N) * D + BLOCK_M * N) bytes
    # It is independent of num_warps, USE_SINKS, SLIDING_WINDOW, USE_FP8 and
    # SKIP_DECODE. The default (128, 64) tiles overflow for fp32 at all head
    # sizes and for fp16/bf16 at head_size >= 64, so shrink tiles until they
    # fit. Resulting sm_61 footprints (BLOCK_SIZE=32):
    #   fp16/bf16: D<=32 (128,64)=49,152; D=64 (128,32)=49,152;
    #              D=128 (64,32)=49,152; D=256 (16,32)=49,152
    #   fp32:      D<=32 (128,32)=36,864; D=64 (64,32)=32,768;
    #              D=128 (32,32)=36,864; D=256 (8,32)=41,984
    # D > 256 cannot fit at any tile size with BLOCK_SIZE=32.
    is_pascal_cuda = (
        current_platform.is_cuda()
        and current_platform.has_device_capability(60)
        and not current_platform.has_device_capability(80)
    )
    # 8 warps keeps the sm_61-tiled Triton kernel's per-thread
    # register/stack pressure low. With 4 warps on the 64x32 sm_61 tiles the
    # compiled kernel spilled to a 9,808 B per-thread stack (32 regs), which
    # made the CUDA driver reserve ~256 MiB of local memory for the launch and
    # OOM at runtime under KV-cache memory pressure on 8 GB P104s (measured on
    # sm_61: 8 warps -> 255 regs, 512 B stack, ~34 MiB total launch footprint,
    # ~9x faster). Non-Pascal keeps the original 4-warp launch.
    num_warps = 8 if is_pascal_cuda else 4
    if is_pascal_cuda:

        def _sm61_shared_bytes(block_m: int, block_n: int) -> int:
            n = max(block_n, TRITON_BLOCK_SIZE)
            if q_dtype_is_f32:
                return 4 * ((block_m + n) * Lk_padded + block_m * n)
            return 4 * (block_m * Lk_padded + n * max(Lk_padded, block_m))

        if _sm61_shared_bytes(BLOCK_M, BLOCK_N) > 49152:
            # Shrink BLOCK_N to the context tile first so BLOCK_M (query reuse)
            # stays as large as the shared-memory budget permits.
            BLOCK_N = min(BLOCK_N, TRITON_BLOCK_SIZE)
            while BLOCK_M > 1 and _sm61_shared_bytes(BLOCK_M, BLOCK_N) > 49152:
                BLOCK_M //= 2
            if _sm61_shared_bytes(BLOCK_M, BLOCK_N) > 49152:
                if sinks is None:
                    # Head sizes that cannot fit the Triton tiles even at
                    # BLOCK_M=1 still have the bounded-memory torch fallback.
                    _run_torch_sdpa_prefix_prefill(
                        q,
                        k,
                        v,
                        o,
                        k_cache,
                        v_cache,
                        b_loc,
                        b_start_loc,
                        b_seq_len,
                        sm_scale=sm_scale,
                        sliding_window=sliding_window,
                        skip_decode=skip_decode,
                        kv_from_cache=kv_from_cache,
                    )
                    return
                raise ValueError(
                    f"prefix prefill with head_size {Lk} is not supported on "
                    "Pascal (CC < 8.0): the Triton kernel exceeds the 48 KiB "
                    f"shared-memory limit even with BLOCK_M=1 "
                    f"(padded head_size={Lk_padded})."
                )

    grid_fn = lambda META: (batch, head, triton.cdiv(max_input_len, META["BLOCK_M"]))
    _fwd_kernel[grid_fn](
        q,
        k,
        v,
        k_cache,
        v_cache,
        sinks,
        processed_b_loc,
        sm_scale,
        k_scale,
        v_scale,
        1.0 / fp8_out_scale if fp8_out_scale is not None else 1.0,
        b_start_loc,
        b_seq_len,
        k_cache.shape[4],
        o,
        processed_b_loc.stride(0),
        processed_b_loc.stride(1),
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        stride_k_cache_bs=k_cache.stride(0),
        stride_k_cache_h=k_cache.stride(1),
        stride_k_cache_d=k_cache.stride(2),
        stride_k_cache_bl=k_cache.stride(3),
        stride_k_cache_x=k_cache.stride(4),
        stride_v_cache_bs=v_cache.stride(0),
        stride_v_cache_h=v_cache.stride(1),
        stride_v_cache_d=v_cache.stride(2),
        stride_v_cache_bl=v_cache.stride(3),
        BLOCK_SIZE=TRITON_BLOCK_SIZE,
        PHYSICAL_BLOCK_SIZE=real_block_size,
        num_queries_per_kv=num_queries_per_kv,
        IN_PRECISION=IN_PRECISION,
        BLOCK_DMODEL=Lk,
        BLOCK_DMODEL_PADDED=Lk_padded,
        SLIDING_WINDOW=sliding_window,
        CTX_SKIP_ALIGN=math.lcm(TRITON_BLOCK_SIZE, real_block_size),
        SKIP_DECODE=skip_decode,
        USE_FP8=fp8_out_scale is not None,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_unroll_cache=4,
        num_unroll_request=1,
        num_warps=num_warps,
        num_stages=1,
        USE_SINKS=sinks is not None,
        KV_FROM_CACHE=kv_from_cache,
        **extra_kargs,
    )
    return
