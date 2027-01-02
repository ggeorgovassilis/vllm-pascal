# Pascal (sm_61) attention, SWA and verified upstream backports (#16)

Implementation and validation report for ticket #16. The changes were merged
into `main` at merge commit `34e79bd7f` ("Merge Pascal sm_61 attention/SWA
fixes, hybrid KV write-stride fix and verified backports (#16)"), on top of
`a4b07edb2`. All `path:line` references are to the
`16-pascal-attention-swa-backports` branch content as merged (worktree
`.worktrees/16-pascal-attention-swa-backports` was used for the branch work).
Branch commits: `aeb58aae7` (SWA fix in `CUDA_PAGED_ATTN`), `0467eeb31`
(hybrid attention/Mamba KV write-stride fix), `819f21204` (`#75084` int32 block
IDs), `bd8ae9939` (prefix_prefill backports), `16af91202` (MoE backports),
`6918984dc` (TRITON_ATTN backports), merges `54805dd74`, `c67e40da7`,
`05b8d7e74`, `1c8b32bc7`, report/docs `90c568150`, `b7a4b0888`, `49ab1ab56`
(tip). The code/test diff base is `a4b07edb2` (the `main` tip before #16).
Upstream PR facts were captured on 2027-01-01 with `gh pr view` / `gh pr diff`
against `vllm-project/vllm`.

Hardware results are from **real frankenrig sm_61** (8× NVIDIA Tesla P104-100,
CC 6.1), image `vllm-pascal:16-sm61-test`
(`sha256:306cfbc402298887273d1cad1777c0d4571b638a073a00888a753f201639ae8b`,
installed vllm `0.1.dev14662+g1c8b32bc7`, torch `2.10.0+cu126`). The csrc
change on the branch is the one-line `TORCH_CHECK(topk_ids.is_contiguous(),
"topk_ids must be contiguous")` for `#57167`
(`csrc/moe/moe_align_sum_kernels.cu:482`), which rebuilt the native extension
under key `sha256-3368ad19104ebada` (base key `sha256-39ad81479a7374f5`).

**Post-merge (2027-01-02):** canonical frankenrig images were rebuilt from
merged `main` at `34e79bd7f` (native key unchanged
`sha256-3368ad19104ebada`, base `sha256-39ad81479a7374f5`):

- `vllm-pascal:5-sm61` → image `2f4c9d849386`
  (`sha256:2f4c9d849386505fe5441cbe61251ff52846e3d34aecb369d92e9e1beb721786`),
  vllm `0.1.dev14666+g34e79bd7f.d20270102`, torch `2.10.0+cu126`; runtime
  build 60.25 s; source parity verified for the #16 files; GPU smoke OK on
  P104 (CC 6.1).
- `vllm-pascal:5-sm61-test` → image `fda8b33ad9ee`
  (`sha256:fda8b33ad9ee9b2be96d926f297ba835ef7a2dc17df9b80ec430d7375a7d7260`),
  same vllm version; 21 passed in 14.60 s
  (`test_moe_align_block_size_rejects_noncontiguous_topk_ids` +
  `test_pascal_swa_attention.py`).
- The branch validation image `vllm-pascal:16-sm61-test` (`306cfbc4...`) is
  kept as-is; branch `16-pascal-attention-swa-backports` still exists (tip
  `49ab1ab56`, pushed), and the 4 helper port worktrees/branches were pruned.

Everything below is **verified (local)** (read from this tree at the cited
`path:line`), **verified (sm_61)** (executed/measured on real frankenrig
P104-100), or **(unverified)** as labelled; no claim is made for an unlabelled
measurement.

## 1. Scope and method

- Fix the unreachable `CUDA_PAGED_ATTN` sliding-window fast path and its
  O(N²) dense mask, and make sliding-window layers memory-bounded and
  window-correct on sm_61.
- Isolate and fix the pre-existing `CUDA_PAGED_ATTN` hybrid attention/Mamba
  (GDN) decode defect diagnosed in `#17`
  ([docs/pascal-fla-gdn-feasibility.md](pascal-fla-gdn-feasibility.md) §6).
- Audit `reshape_and_cache_kernel` against upstream
  `vllm-project/vllm#74134` and decide whether a change is warranted.
- Port verified upstream attention/MoE/V1 bugfix and perf PRs that are
  reachable on Pascal, skipping PRs whose target code is absent, dead, or
  hardware-specific.
- Validate on `hiphop` (Ada dev host, sm_61 target) and real sm_61 on
  `frankenrig`, including Qwen3.6-35B-A3B TP=8 with the default backend.

Method: read-only upstream applicability maps for the attention PRs
(`.worktrees/16-notes/backport-map-attn.md`) and the V1/MoE PRs
(`.worktrees/16-notes/backport-map-v1.md`), a dedicated
`reshape_and_cache` audit (`.worktrees/16-notes/reshape-and-cache-audit.md`),
the hybrid-GDN root-cause diagnosis (`.worktrees/16-notes/gdn-decode-diagnosis.md`),
targeted code/tests on topic branches merged into
`16-pascal-attention-swa-backports`, and Docker test/E2E runs on
`vllm-pascal:16-sm61-test`.

## 2. Sliding-window attention in `CUDA_PAGED_ATTN` (commit `aeb58aae7`)

### 2.1 Bug (verified (local))

- `CudaPagedAttentionImpl.forward` carried an unreachable
  `_run_sdpa_sliding_window_prefill` fast path and its dead `elif`. The path
  allocated a dense `(seq_len, seq_len)` attention mask — O(N²) memory — and
  could never execute because the preceding SDPA/custom-CUDA conditions made
  it unreachable.
- **Window-size off-by-one**: `self.sliding_window` stores inclusive
  left/right distances (`(w - 1, 0)` for a window-`w` decoder layer), while
  the prefix-prefill and paged-decode kernels used here mask with
  `q - k < SLIDING_WINDOW`. Passing `window_left` directly meant a window of
  1 became 0 (unmasked).

### 2.2 Fix (verified (local))

- Removed `_run_sdpa_sliding_window_prefill` and the dead `elif`. Sliding-window
  layers now deterministically route through `chunked_prefill_paged_decode`
  (`vllm/v1/attention/backends/cuda_paged_attn.py:548-581`):
    - **prefill/extend** → `prefix_prefill.context_attention_fwd`
      (`vllm/v1/attention/ops/prefix_prefill.py:918`): the sm_61-tiled Triton
      `_fwd_kernel` when it fits the 48 KiB shared-memory limit, otherwise its
      bounded tiled online-softmax torch fallback
      (`_run_torch_sdpa_prefix_prefill`, `prefix_prefill.py:80`);
    - **decode** → the Triton 2D paged-attention kernel with `SLIDING_WINDOW`
      (`vllm/v1/attention/ops/triton_unified_attention.py:91`, mask at `:288`),
      or, above the 48 KiB limit, the bounded key-tiled torch decode fallback.
- The custom CUDA paged-attention kernels have no sliding-window masking and
  stay disabled for SWA layers (`cuda_paged_attn.py:355-356`).
- `CudaPagedAttentionImpl._paged_sliding_window()` (`cuda_paged_attn.py:439-453`)
  now returns `window_left + 1` (the window size `w`), passed at `:576`,
  matching `triton_unified_attention`'s `1 + window_size[0]` convention.
- 48 KiB guard coverage in `prefix_prefill`/`triton_unified_attention` is
  preserved; no new kernel or shared-memory footprint was introduced.

### 2.3 Residual / pre-existing limitations

- `vllm/v1/attention/backends/rocm_attn.py` has the same inherited
  sliding-window off-by-one and may share a latent stride issue for
  power-of-two blocks on ROCm; out of scope for #16 and untestable on this
  hardware.
- ALiBi + SWA prefill on Pascal remains a pre-existing limitation:
  `_fwd_kernel_alibi` (`prefix_prefill.py:638`) ignores `sliding_window`, and
  the Pascal ALiBi torch fallback passes `sliding_window=0`
  (`prefix_prefill.py:1093`).

### 2.4 Validation (verified (sm_61))

- Behavioral/unit coverage in `tests/v1/attention/test_pascal_swa_attention.py`
  (and the extended `test_pascal_long_context_attention.py` /
  `test_chunked_local_attention.py`): fast suite **84 passed** (§7).
- E2E SWA path: `Qwen/Qwen2.5-0.5B-Instruct` does not natively exercise SWA
  (the HF config has `use_sliding_window: false`, so transformers resolves
  `sliding_window=None`). With `hf_overrides={"sliding_window": 512,
  "use_sliding_window": true}`, a 1000-token prompt and chunked prefill, the
  run showed all 1,032 `chunked_prefill_paged_decode` calls and 192
  `context_attention_fwd` calls receiving `sliding_window=512`, the Triton 2D
  decode kernel with `SLIDING_WINDOW=512`, **0** torch decode fallbacks,
  coherent deterministic outputs, and identical token ids vs `TRITON_ATTN` on
  all 4 prompts.

## 3. Hybrid attention/Mamba KV-cache write-stride fix (commit `0467eeb31`)

### 3.1 Root cause of the #17 `CUDA_PAGED_ATTN` hybrid-GDN defect (verified (local))

1. `GPUModelRunner._update_hybrid_attention_mamba_layout`
   (`vllm/v1/worker/gpu_model_runner.py:6310`, flip at `:6332`) flips the
   attention KV cache of hybrid attention+Mamba models from
   `(2, num_blocks, ...)` to block-major
   `[num_blocks][2][block_size][kv_heads][head_size]`, so a block id maps to
   one contiguous page. This is required for hybrid KV-cache groups, which
   share raw tensors per layer.
2. `PagedAttention.split_kv_cache` (`vllm/v1/attention/ops/paged_attn.py:17-29`)
   returns key/value views whose block stride is **2×** the packed block size.
3. Read paths honour tensor strides: `paged_attention_v1/v2` use
   `key_cache.stride(0)/(1)`, and the Triton decode path passes every cache
   stride explicitly.
4. The write path did not: `CudaPagedAttentionImpl.do_kv_cache_update` called
   `PagedAttention.write_to_paged_cache` (`paged_attn.py:32`) →
   `ops.reshape_and_cache` → `csrc/cache_kernels.cu:142`
   `reshape_and_cache_kernel`, whose block offset is hardcoded to the packed
   block stride (`csrc/cache_kernels.cu:176-183`; the wrapper at `:581` passes
   no strides). Decode therefore read block `b` from the data written for
   block `2b` (block 0 was the only correct one).
5. Prefill logits came from SDPA over the incoming q/k/v tensors, so
   **first-token logprobs were correct**; the defect first appeared at the
   first decode step reading the paged KV cache.

### 3.2 Fix (verified (local))

`CudaPagedAttentionImpl.do_kv_cache_update` (`cuda_paged_attn.py:583`) now
writes via the stride-aware `triton_reshape_and_cache_flash`
(`cuda_paged_attn.py:608`, imported at `:34` from
`vllm.v1.attention.ops.triton_reshape_and_cache_flash`), with the same fp8
`.view(self.fp8_dtype)` handling as `TritonAttentionImpl`. Pure Python; no
native rebuild. A native stride-aware `reshape_and_cache` (passing
`key_cache.stride(0)/(1)` and `value_cache.stride(0)/(1)` into
`csrc/cache_kernels.cu`) is documented as a perf follow-up only (§8).

### 3.3 Validation (verified (sm_61))

- New opt-in E2E test `tests/models/language/generation/test_pascal_hybrid_gdn_decode.py`
  (requires a real sm_61 GPU and env
  `VLLM_TEST_PASCAL_HYBRID_GDN_MODEL=/data/models/qwen3.5-0.8b`):
  **1 passed in 195.72 s**, CUDA_PAGED_ATTN vs TRITON_ATTN tokens/logprobs
  match. Pre-fix the hybrid round-trip key error was **4.23** and the
  second-token logprob diff vs TRITON was **0.21–1.65**; fixed **≤0.0005**.
- New unit tests in `tests/v1/attention/test_pascal_hybrid_kv_cache.py`.
- Default `CUDA_PAGED_ATTN` E2E on Qwen3.6-35B-A3B TP=8 and
  Qwen3.5-0.8B confirms the #17 caveat is resolved; see §7.
- `rocm_attn.py` may share a latent stride issue for power-of-two blocks on
  ROCm (out of scope, untestable here).

## 4. `reshape_and_cache_kernel` audit — no-op verdict (verified (local, sm_61))

**Verdict: no change to `csrc/cache_kernels.cu` for #16.**

- Upstream `vllm-project/vllm#74134` optimizes
  `reshape_and_cache_flash_kernel` (`csrc/cache_kernels.cu:202`), which is
  **dead code on Pascal**: before #16 `CUDA_PAGED_ATTN` called
  `ops.reshape_and_cache` and `TRITON_ATTN` called
  `triton_reshape_and_cache_flash`; after #16 both write via
  `triton_reshape_and_cache_flash`. The ticket's dead-code finding is
  confirmed (with nuance: `#74134` also adds an empty-batch early return in
  the live legacy `reshape_and_cache()` host function, `:581`).
- The live Pascal kernel (`csrc/cache_kernels.cu:142`) already uses one thread
  per 16-byte vector (`block = min(num_heads * head_div_x, 512)`), a
  vectorized 16-byte key store, and an inherently strided value store; it has
  no shared/local memory and no FP8/per-head-scale path below CC 8.9.
- Measured on real sm_61:
    - decode-sized calls (`T=1/8`, fp16, `Hkv=2/8`, `D=128/256`):
      **2.3–4.0 µs of GPU time** per call, **~32–36 µs of host dispatch** in
      eager mode (generic PyTorch/Python dispatch — a 1-element `add_` costs
      33.6 µs on the same host);
    - prefill `T=4096, Hkv=8, D=128, B=16`: **374.7 µs/call** (0.03–0.09 % of a
      documented 4K prefill on 8× P104-100).
- The real open upstream analogue is `vllm-project/vllm#61417` (coalesce
  `reshape_and_cache` stores per KV block): unmerged, AMD-measured,
  prefill-only, no decode change, bounded at ~1.3 % E2E even there — not worth
  a backport in #16.
- Optional defensive note only: the live legacy launcher lacks
  `if (num_tokens == 0) return;`; V1's validated paths do not launch an empty
  `slot_mapping`, so no change was made.

## 5. Backport decision table

All PRs below are merged upstream; none of their merge commits is in the fork
ancestry (fork base `5d6aae457`, 2026-03-07). PRs are
`vllm-project/vllm#<N>`.

| PR | Area | Decision | What changed / reason |
|---|---|---|---|
| [#54194](https://github.com/vllm-project/vllm/pull/54194) | prefix_prefill | **Ported** | Page-size-independent tiling: removed the host `is_pow2` `BLOCK_M`/`BLOCK_N` branch; non-power-of-two pages 272/544 shrink through the sm_61 guard to the same 49,152 B `(64, 32)` tile. |
| [#63867](https://github.com/vllm-project/vllm/pull/63867) | prefix_prefill | **Ported** | SWA context-tile skip: `CTX_SKIP_ALIGN` constexpr (`prefix_prefill.py:301`), `ctx_loop_start` (`:376-384`), shifted context loop / `B_Loc_ctx` (`:389-403`), host `math.lcm(TRITON_BLOCK_SIZE, real_block_size)` (`:1292`). |
| [#48257](https://github.com/vllm-project/vllm/pull/48257) | prefix_prefill | **Ported** | Cached K/V (`key=None == value=None`): `KV_FROM_CACHE` kernel path (`:315`, `:523`, `:593`), host handling (`:1013`), fork-local bounded torch fallback learns it; reachable via IQuest LoopCoder `global_attn(q, None, None)`; ALiBi + cached-KV rejected (`:1015-1020`). |
| [#73874](https://github.com/vllm-project/vllm/pull/73874) | TRITON_ATTN | **Ported** | `make_local_attention_virtual_batches` `max_query_len=int(...)` (`vllm/v1/attention/backends/utils.py:352`); paired with the `bool(window_segments)` wrap (`triton_unified_attention.py:1112`). |
| [#56148](https://github.com/vllm-project/vllm/pull/56148) | TRITON_ATTN | **Hardening subset ported; multi-query split-K deferred** | Empty-segment/padding hardening in `reduce_segments` (`triton_unified_attention.py:771`, guards `:801`), no-clamp softmax in both kernels, scratch-row guard (`:1092-1104`). Multi-query split-K enablement deferred: needs token-indexed scratch in `triton_attn.py` and its own sm_61 validation. |
| [#61646](https://github.com/vllm-project/vllm/pull/61646) | TRITON_ATTN | **Ported** | Window-aware split-K decode segments: `WINDOW_SEGMENTS`/`SLIDING_WINDOW` in the 3D kernel (`:457`, `:486-488`) and `reduce_segments` (`:791-815`); adapted inline (fork has a separate 3D kernel, no upstream helper module); no shared-memory change. |
| [#67413](https://github.com/vllm-project/vllm/pull/67413) | MoE / quantization | **Ported** | Checkpoint-excluded routed experts stay unquantized under `moe_wna16`: helpers `match_dynamic_override`/`is_moe_layer_gptq_quantized`/`flatten_list` in `gptq_utils.py:73,154,95`; `moe_wna16.py:216-223` returns `UnquantizedFusedMoEMethod` for excluded layers. |
| [#57167](https://github.com/vllm-project/vllm/pull/57167) | MoE | **Ported** | Reject non-contiguous routing tensors: `ValueError` in `BaseRouter.select_experts` (`base_router.py:250-251`) and fused_moe launchers (`fused_moe.py:751-752`, `:864-865`); 1-line `TORCH_CHECK(topk_ids.is_contiguous())` in `csrc/moe/moe_align_sum_kernels.cu:482` — changes the native key. |
| [#78579](https://github.com/vllm-project/vllm/pull/78579) | MoE | **Ported** | Skip `num_tokens_post_padded` allocation on naive fused_moe decode: kernel prologue loads it only for the sorted path (`fused_moe.py:415-421`); `None` annotation and `num_tokens_post_padded = None` in the naive branch (`:1862-1867`); #18 host-resident sorted path preserved. |
| [#75084](https://github.com/vllm-project/vllm/pull/75084) | V1 core | **Ported** | New requests' block IDs sent as int32 arrays: `NewRequestData.packed_block_ids` + read-only `.block_ids` list view + `__getstate__` (`vllm/v1/core/sched/output.py:39`, `:68`, `:76`); `KVCacheBlocks.get_block_ids(packed=True)` (`kv_cache_manager.py:82`), scheduler (`scheduler.py:867`, `:875`), MRV2/warmup adapters (`gpu/model_runner.py:566`, `gpu/block_table.py:90`, `gpu/warmup.py:81`); MRV1 keeps consuming the read-only `.block_ids` view unchanged. |
| [#69321](https://github.com/vllm-project/vllm/pull/69321) | prefix_prefill | **Skipped** | ROCm/RDNA-only (`on_rdna`/`get_cdna_version` absent); always inert on CUDA/sm_61. |
| [#68521](https://github.com/vllm-project/vllm/pull/68521) | TRITON_ATTN | **Skipped** | No TMA/tensor-descriptor path in the fork (`use_td`/`TensorDescriptor` absent). |
| [#69170](https://github.com/vllm-project/vllm/pull/69170) | TRITON_ATTN | **Skipped** | No per-token-head KV quantization in the fork. |
| [#74134](https://github.com/vllm-project/vllm/pull/74134) | csrc/cache | **Skipped** | Dead code on Pascal (`reshape_and_cache_flash_kernel` unused); see §4. |
| [#75415](https://github.com/vllm-project/vllm/pull/75415) | V1 warmup | **Skipped** | MRV2-only warmup; the fork validates MRV1. |
| [#76220](https://github.com/vllm-project/vllm/pull/76220) | V1 core | **Skipped** | `deferred_frees` feature absent in the fork scheduler. |
| [#66274](https://github.com/vllm-project/vllm/pull/66274) | MoE | **Skipped** | Needs `#64760` scalar block scales (absent); block-quant path dead on sm_61. |
| [#74693](https://github.com/vllm-project/vllm/pull/74693) | multimodal | **Skipped** | Multimodal encoder-cache payload-stripping stack absent. |

## 6. Fork-added and extended tests

New test files:

- `tests/v1/attention/test_pascal_swa_attention.py` — SWA routing, window
  semantics, and bounded fallbacks in `CUDA_PAGED_ATTN`.
- `tests/v1/attention/test_pascal_hybrid_kv_cache.py` — hybrid block-major KV
  write-stride fix (`do_kv_cache_update` via `triton_reshape_and_cache_flash`).
- `tests/models/language/generation/test_pascal_hybrid_gdn_decode.py` —
  opt-in (skipped unless real sm_61 GPU and
  `VLLM_TEST_PASCAL_HYBRID_GDN_MODEL=/data/models/qwen3.5-0.8b`).
- `tests/quantization/test_moe_wna16.py` — `#67413` checkpoint-exclusion
  coverage.

Extensions to existing tests:

- `tests/v1/attention/test_pascal_long_context_attention.py`
- `tests/kernels/attention/test_prefix_prefill.py` (`#54194`/`#63867`/`#48257`)
- `tests/kernels/attention/test_triton_unified_attention.py`
  (`#73874`/`#56148` hardening/`#61646`)
- `tests/kernels/moe/test_moe.py` (`#78579`, `#57167` launcher rejection),
  `tests/kernels/moe/test_moe_align_block_size.py` (`#57167` C++ check),
  `tests/kernels/moe/test_routing.py` (`#57167` router rejection)
- `tests/v1/attention/test_chunked_local_attention.py` (`#73874`)
- `tests/v1/core/test_output.py`, `tests/v1/core/test_scheduler.py` (`#75084`)
- `tests/v1/worker/test_gpu_model_runner.py` (`#75084` adapter)

## 7. Validation evidence

Image `vllm-pascal:16-sm61-test` (`sha256:306cfbc4...`, vllm
`0.1.dev14662+g1c8b32bc7`, torch `2.10.0+cu126`, native key
`sha256-3368ad19104ebada`).

### 7.1 `hiphop` (Ada dev host, sm_61 target)

- Merged fast suite: **125 passed, 4 skipped**.

### 7.2 Real sm_61 — attention and kernels

- Fast/behavioral attention suite (`test_pascal_swa_attention`,
  `test_pascal_hybrid_kv_cache`, `test_pascal_sm61_guards`,
  `test_pascal_long_context_attention`, `test_chunked_local_attention`):
  **84 passed**.
- `tests/kernels/attention/test_prefix_prefill.py` full file, sharded across
  GPUs: **89 passed, 128 skipped, 0 failed** (skips pre-existing: fp8 on
  arch < 89 and optional-marked tests). New/impacted prefix_prefill subsets:
  **25 passed**.
- `tests/kernels/attention/test_triton_unified_attention.py`: **384 non-fp8
  cases passed** plus **42 new passed**. The fp8-query/fp8-output cases fail
  with the fork's explicit sm_61 guard `NotImplementedError` (expected, by
  design).

### 7.3 Real sm_61 — MoE and V1

- `#57167` `test_moe_align_block_size_rejects_noncontiguous_topk_ids`:
  **1 passed** (rebuilt extension).
- MoE tests **9 passed**; routing rejection **1 passed**.
- `test_moe_wna16.py` + `test_pascal_quantization_gating.py`: **47 passed**.
- `test_output.py`: **4 passed**.
- `test_scheduler.py`: **92 passed / 1 skipped** (pre-existing skip; the PP=2
  test needs 2 visible GPUs and passed with 2).
- Prefix-caching subset: **49 passed**.
- `test_gpu_model_runner.py`: **22 passed, 2 failed** pre-existing/environmental
  (tests hardcode `AttentionBackendEnum.FLASHINFER`, rejected on sm_61; fail
  identically on base).

### 7.4 Real sm_61 — E2E

- Hybrid GDN: opt-in test `test_pascal_hybrid_gdn_decode.py` (Qwen3.5-0.8B):
  **1 passed in 195.72 s**; CUDA_PAGED_ATTN vs TRITON_ATTN tokens/logprobs
  match (§3.3).
- SWA path: Qwen2.5-0.5B-Instruct with `hf_overrides` window 512 (§2.4):
  all 1,032 `chunked_prefill_paged_decode` and 192 `context_attention_fwd`
  calls received `sliding_window=512`; Triton 2D decode with
  `SLIDING_WINDOW=512`; 0 torch decode fallbacks; identical token ids vs
  `TRITON_ATTN` on all 4 prompts.
- **Qwen3.6-35B-A3B GPTQ-Int4 TP=8 with the default `CUDA_PAGED_ATTN`
  backend** (no `--attention-backend` flag; server log `Using CUDA_PAGED_ATTN
  attention backend out of potential backends: ['CUDA_PAGED_ATTN',
  'TRITON_ATTN']`):

  | Metric | Result |
  |---|---|
  | Health from container start | **396 s** |
  | Model load | **185.08 s** (weights 168.5 s) |
  | KV cache | 0.87 GiB / 22,848 tokens, block size 272 |
  | Peak GPU memory | **6,911 MiB** of 8,192 MiB per GPU |
  | Coherence | Hello / sky / France / raw France / Germany all coherent |
  | Needle (1,715 / 3,393 / 4,872 tokens) | **7641** greedy and sampled |
  | Tool calls (`qwen3_coder`) | parse (`finish_reason=tool_calls`, `get_weather {"city":"Paris"}`) greedy and sampled, thinking off; sampled thinking also parsed |
  | Prefix cache hit, 3,393 tokens run 2 | `cached_tokens=3264`, TTFT 2.842 s → `7641` |
  | Prefix cache hit, 4,872 tokens run 2 | `cached_tokens=4624` → `7641` |
  | Tool repeat | `cached_tokens=272`, parsed |
  | Warm sky request (~62 tokens, no thinking) | TTFT **1.392 s**, decode **1.528 tok/s**, wall **41.98 s** (vs #17 `TRITON_ATTN` 1.333 s / 1.625 tok/s / 36.99 s, 58 tokens; the #16 run had prefix caching ON) |

  Caveat: the greedy thinking-mode tool call hit `max_tokens=400` (the
  thinking trace was cut mid-tool-call at 264.9 s; #17's greedy thinking run
  finished in ~105 s). This is a budget/length anomaly, not a correctness
  failure; the sampled thinking tool call worked.

  This confirms the #17 caveat is resolved: `--attention-backend TRITON_ATTN`
  is **no longer required** for Qwen3.6-35B-A3B hybrid GDN on sm_61 (it
  remains a working alternative).

### 7.5 Build and test-run notes

- `frankenrig` has 4 logical CPUs: TP=8 model load saturates CPU (~185 s) and
  health is ~396 s; expected.
- For test workers on `frankenrig`, pin each worker to one GPU
  (`docker run --gpus '"device=N"'`), run one worker per GPU across 0–7 with
  `OMP_NUM_THREADS=1`, and share the persistent Triton cache. Because the host
  has only 4 logical CPUs, cap total concurrent workers (e.g. 4–8) and
  coordinate GPU slices when several agents run at once.

## 8. Residual risks and open items

- **Merge status**: #16 is merged into `main` at merge commit `34e79bd7f`; the
  default `CUDA_PAGED_ATTN` hybrid-GDN and SWA fixes are on `main` (pre-#16
  trees still need `--attention-backend TRITON_ATTN`).
- **`rocm_attn.py`**: inherited sliding-window off-by-one and possible latent
  stride issue for power-of-two blocks on ROCm; untested/out of scope.
- **ALiBi + SWA prefill on Pascal**: pre-existing limitation
  (`_fwd_kernel_alibi` ignores `sliding_window`; the Pascal ALiBi fallback
  passes `sliding_window=0`).
- **`#56148` multi-query split-K** enablement is deferred (hardening subset
  only).
- **`#48257` LoopCoder E2E not run**: cached-K/V (`global_attn(q, None, None)`)
  is covered by unit tests only.
- **Pre-existing test failures**: the fp8-query/fp8-output cases in
  `test_triton_unified_attention.py` fail with the explicit sm_61 guard
  `NotImplementedError` (expected); two `test_gpu_model_runner.py` tests fail
  because they hardcode `FLASHINFER` (fail identically on base).
- **Qwen2.5 SWA config caveat**: the HF config has `use_sliding_window: false`
  → `sliding_window=None`; SWA was exercised only via `hf_overrides`.
- **Greedy-thinking 400-token cap** on the #16 default-backend Qwen3.6 run
  (length anomaly, not a correctness failure).
- **4-CPU timing** on `frankenrig` (model load/health numbers above).
- **Optional perf follow-ups**: native stride-aware `reshape_and_cache`
  (passing cache strides into `csrc/cache_kernels.cu`), the empty-batch
  `num_tokens == 0` guard in the legacy launcher, and a `#61417`-style grouped
  prefill kernel only if profiling ever shows the KV-write kernel share above
  ~1 %.
- **Not validated here**: `#48257` E2E on a LoopCoder model, Qwen3-Next TP>1
  (unchanged from #17), and the unimplemented/absent upstream stacks listed in
  §5.

## 9. Evidence index

| Topic | Where |
|---|---|
| #16 branch | `16-pascal-attention-swa-backports`: code `aeb58aae7`, `0467eeb31`, `819f21204`, `bd8ae9939`, `16af91202`, `6918984dc`; merges `54805dd74`, `c67e40da7`, `05b8d7e74`, `1c8b32bc7`; docs `90c568150`, `b7a4b0888`, `49ab1ab56` (tip). Merged into `main` at merge commit `34e79bd7f`. |
| Post-merge canonical images | `vllm-pascal:5-sm61` `2f4c9d849386` (`sha256:2f4c9d849386...`, vllm `0.1.dev14666+g34e79bd7f.d20270102`); `vllm-pascal:5-sm61-test` `fda8b33ad9ee` (`sha256:fda8b33ad9ee...`), 21 passed smoke; native key `sha256-3368ad19104ebada` |
| Diff base | `a4b07edb2` (`main` before #16); `git diff a4b07edb2..HEAD` |
| Working notes (not committed) | `.worktrees/16-notes/backport-map-attn.md`, `backport-map-v1.md`, `reshape-and-cache-audit.md`, `gdn-decode-diagnosis.md` |
| SWA fix | §2; `vllm/v1/attention/backends/cuda_paged_attn.py:355`, `:439`, `:548`, `:576`; `vllm/v1/attention/ops/prefix_prefill.py:80`, `:638`, `:918`, `:1093`; `vllm/v1/attention/ops/triton_unified_attention.py:91`, `:288` |
| Hybrid KV fix | §3; `cuda_paged_attn.py:583`, `:608`; `vllm/v1/worker/gpu_model_runner.py:6310`, `:6332`; `vllm/v1/attention/ops/paged_attn.py:17`, `:32` |
| `reshape_and_cache` audit | §4; `csrc/cache_kernels.cu:142`, `:202`, `:581`, `:176-183` |
| Backports | §5; `prefix_prefill.py:301`, `:376`, `:389`, `:1013`, `:1292`; `triton_unified_attention.py:457`, `:771`, `:791`, `:1112`; `gptq_utils.py:73`, `:154`; `moe_wna16.py:216-223`; `base_router.py:250`; `fused_moe.py:751`, `:864`, `:1862-1867`; `sched/output.py:39`, `:68`, `:76`; `kv_cache_manager.py:82`; `sched/scheduler.py:867`; `gpu/model_runner.py:566`; `csrc/moe/moe_align_sum_kernels.cu:482` |
| Tests | §6; list of new and extended files |
| Validation | §7; image `vllm-pascal:16-sm61-test`, vllm `0.1.dev14662+g1c8b32bc7`, torch `2.10.0+cu126`, native key `sha256-3368ad19104ebada` (base `sha256-39ad81479a7374f5`) |
| Related | [docs/pascal-fla-gdn-feasibility.md](pascal-fla-gdn-feasibility.md) (#17); [docs/pascal-quantization-feasibility.md](pascal-quantization-feasibility.md) (#15); [docs/pascal-offload-feasibility.md](pascal-offload-feasibility.md) (#18) |
