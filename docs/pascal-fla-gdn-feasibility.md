# Pascal (sm_61) FLA/GDN and Qwen3.6-35B-A3B feasibility (#17)

Spike and validation report for ticket #17. The static analysis in this report
uses fork `main` at `6a4f2cbbf` (and `9d40e935e` after the `main` merge) plus
the #17 code commits `37afbfc76` and `368c453aa` on branch `17-pascal-fla-gdn`.
Upstream PR facts were captured on 2027-01-01 with `gh pr view` / `gh pr diff`
against `vllm-project/vllm` and recorded in the Phase 1c backport map. All
hardware results are from **real frankenrig sm_61** (8× NVIDIA Tesla P104-100,
CC 6.1) on 2027-01-01. The #17 branch is merged into `main` at merge commit
`a220b20cf` (branch commits `37afbfc76`..`19a7114c7`, including report/docs
`1c6e47953` and test nit-fix `19a7114c7`).

**Update (#16):** the `CUDA_PAGED_ATTN` hybrid-GDN decode defect diagnosed in
§6 was isolated and fixed in ticket #16 (branch
`16-pascal-attention-swa-backports`, merged into `main` at merge commit
`34e79bd7f`): the hybrid attention/Mamba block-major KV cache made
`ops.reshape_and_cache` write at the packed block stride while decode read at
the 2× block stride. `CudaPagedAttentionImpl.do_kv_cache_update` now writes
via the stride-aware `triton_reshape_and_cache_flash`. The default
`CUDA_PAGED_ATTN` backend was re-validated on real sm_61 for Qwen3.6-35B-A3B
TP=8 (health 396 s, model load 185.08 s, KV 0.87 GiB / 22,848 tokens, peak
6,911 MiB, warm sky TTFT 1.392 s / decode 1.528 tok/s, needle `7641` at
1,715/3,393/4,872 tokens, tool calls parse, prefix-cache hits correct) and
Qwen3.5-0.8B; `--attention-backend TRITON_ATTN` is **no longer required** and
remains a working alternative. See
[docs/pascal-attention-swa-backports.md](pascal-attention-swa-backports.md).

Everything in this report is either **verified (local)**, **verified
(upstream)**, **verified (sm_61)**, or **(unverified)** as labelled below; no
claim is made for an unlabelled measurement.

## 1. Scope, method and verification base

### 1.1 What this report covers

- The offline sm_61 FLA/GDN Triton compile sweep and the 48 KiB shared-memory
  guards added in `37afbfc76`.
- The upstream GDN/Qwen3.5 backport decisions and code changes in `368c453aa`
  (`#36242`, `#78248`, `#74616`; skipped/deferred PRs; extra findings).
- The Qwen3.6-35B-A3B checkpoint and quantization-format analysis.
- The baseline on the canonical `main` image before #17 and the end-to-end
  serving validation of Qwen3.6-35B-A3B on the branch image, including the
  final validated recipe with `--attention-backend TRITON_ATTN`.
- The root-cause diagnosis of the pre-existing `CUDA_PAGED_ATTN` decode failure
  for Qwen3.5-family hybrid GDN models on sm_61.

### 1.2 Verified facts and unverified items

| Label | Meaning |
|---|---|
| **verified (local)** | Read from this tree at the cited `path:line` |
| **verified (upstream)** | `gh pr view` / `gh pr diff` / `gh api` result for `vllm-project/vllm` on 2027-01-01 |
| **verified (sm_61, offline)** | Offline Triton 3.6 compile on CPU with `GPUTarget("cuda", 61, 32)`, PTX `.target sm_61`; no GPU execution |
| **verified (sm_61)** | Executed/measured on real frankenrig P104-100 (CC 6.1) on 2027-01-01 |
| **(unverified)** | Not tested or not isolated; listed in §7 |

### 1.3 Verification base and commands

```bash
# branch (worktree .worktrees/17-pascal-fla-gdn)
git rev-parse HEAD                       # 368c453aa is the code commit; HEAD is the docs commit on top of merge 001d1b67f
git log --oneline 9d40e935e..HEAD
git diff 6a4f2cbbf..368c453aa            # #17 code/tests

# ticket record and Phase 1c map
gh issue view 17 --comments

# test image and test runs on frankenrig (see §5.1, §5.2)
docker run --rm --gpus all ... vllm-pascal:17-sm61-test pytest -q \
  tests/kernels/test_pascal_fla_sm61_guards.py ...
```

Validation source is `/home/george/v17-src` on frankenrig (branch
`17-pascal-fla-gdn`, HEAD `368c453aa`, clean, tree hash `1cd6a2b4552c`);
validation artifacts are under `/home/george/v17-validation/` and the
checkpoint is at `/data/models/qwen3.6-35b-a3b-gptq-int4` (not committed).
The branch was built into `vllm-pascal:17-sm61-test`
(`sha256:128323db99dc...`, created 2027-01-01T17:18:30Z, installed vllm
`0.1.dev14646+g368c453aa`, torch `2.10.0+cu126`, native key
`sha256-c2b96af3f3190fed`). The branch was subsequently merged into `main` at
merge commit `a220b20cf` (branch commits `37afbfc76`..`19a7114c7`: code
`37afbfc76`, `368c453aa`, merge of `main` `001d1b67f`, report/docs `1c6e47953`,
test nit-fix `19a7114c7`).

## 2. FLA/GDN sm_61 48 KiB shared-memory audit (#17, commit `37afbfc76`)

### 2.1 Method

Offline Triton 3.6 compile sweep of `vllm/model_executor/layers/fla/ops/`
using a CPU-only `GPUTarget("cuda", 61, 32)` (compiled PTX `.target sm_61`).
Each row compiled a shape/config combination and reported the kernel's
`metadata.shared` (and register/stack information). The sweep covered
**2,532 shape/config rows**:

- Qwen3.6-35B GDN shapes: `Hg=16/H=32`, `K=128`, `V=128`.
- Qwen3.5-0.8B GDN shapes: `Hg=16/H=16`.
- Synthetic variants: `Hg=4/H=8` with `K=128`, `Hg=8/H=16` with `K=64`.
- KDA: `Hg=H=32`.
- Both fp16 and fp32 operand modes.

All 2,532 rows compiled with `metadata.arch == sm61`.

### 2.2 Sweep results (verified (sm_61, offline))

| Kernel | Max shared memory seen | 48 KiB status |
|---|---:|---|
| `chunk_scaled_dot_kkt` (BK=128, fp32 GDN mode) | **65,536 B** | **OVER LIMIT**; BK=64 fp32 32,768 B; BK=128 fp16 32,768 B |
| `chunk_o` | 49,152 B | at limit |
| KDA `chunk_gla_fwd_kernel_o` | 49,152 B | at limit |
| `chunk_delta_h` | 32,768 B | fits |
| `wy_fast` | 32,768 B | fits |
| `solve_tril` | ≤10,240 B | fits |
| `cumsum` | 24,576 B | fits |
| `fused_recurrent` | 256 B | fits |
| l2norm/layernorm | ≤128 B | fits |
| KDA sub-kernels | ≤33,024 B | fits |

The only over-limit kernel was `chunk_scaled_dot_kkt` at BK=128 in fp32 GDN
mode (shared memory = `2 * BT * BK * element_size`, BT=64 fixed by the GDN
chunk size). The `chunk_o` and KDA `chunk_gla_fwd_kernel_o` configs sit exactly
at 49,152 B, which is still within the sm_61 limit.

### 2.3 Guards implemented (verified (local))

- `vllm/model_executor/layers/fla/ops/utils.py:34`:
  `PRE_AMPERE_MAX_SHARED_MEMORY_BYTES = 49152` and
  `is_pre_ampere_cuda()` (`utils.py:37`), which returns true for CUDA compute
  capability `>= 60` and `< 80` (evaluated at kernel launch/autotune time, not
  at import time).
- `vllm/model_executor/layers/fla/ops/chunk_scaled_dot_kkt.py:20`:
  `_pre_ampere_config_prune` drops autotune configs whose bound
  `2 * 64 * BK * 4` exceeds 49,152 B on pre-Ampere CUDA. This keeps BK=32/64
  (post-cap sweep: 180 rows, max **32,768 B**) and leaves CC >= 8.0 unchanged.
- The prune hook is wired via
  `prune_configs_by={"early_config_prune": _pre_ampere_config_prune}` at
  `chunk_scaled_dot_kkt.py:54`.

### 2.4 Tests

- New `tests/kernels/test_pascal_fla_sm61_guards.py` (**12 tests**):
  capability matrix, BK=128 pre-Ampere pruning on a monkeypatched platform,
  the `2 * 64 * BK * 4` bound, and the audited kernel shared-memory table.
  Docker test run: **12 passed** (5.5 s).
- Existing `tests/v1/attention/test_pascal_sm61_guards.py`: 23 passed.
- Combined with `tests/kernels/test_fla_layernorm_guard.py`: **1,588 passed,
  0 failed** in the Docker run reported in Phase 1a.
- On real sm_61 (Phase 3a, image `vllm-pascal:17-sm61-test`), the fast suite
  (including this file) passed: **89 passed** in 57.87 s (§5.2).

### 2.5 Residual risks (offline sweep; hardware impact unverified)

- Low-warp configs spill to local memory on sm_61 even when shared memory fits
  (`chunk_o` BK64/BV64 `num_warps=2` ~23 KB stack, `chunk_delta_h` BV64
  `num_warps=2` ~15 KB, `wy_fast` `num_warps=2` ~10 KB). The shared-memory
  guard does not address spills; `#74616`'s pruning removes some of these
  configs from autotune (§3.2).
- The fork-local fp32 cast in `qwen3_next.py` still conflicts with `chunk.py`'s
  fp32 assertion; Qwen3.5/3.6 stay on fp16 (see §3.3).

## 3. Upstream GDN/Qwen3.5 backport decisions (#17, commit `368c453aa`)

### 3.1 Phase 1c map (verified (upstream))

All eight PRs are merged upstream; none of their merge commits is in the fork
ancestry (fork base `5d6aae457` is 2026-03-07). Full detail in the Phase 1c
backport map.

| PR | Status at `6a4f2cbbf` | Decision |
|---|---|---|
| `#36242` `in_proj_ba` sharding with TP > 1 | missing | **Port, adapted** (Python-only): `create_ba_proj` in `qwen3_next.py` + `qwen3_5.py` override |
| `#37448` Qwen3.5 GDN quantized `AttributeError` | target absent (`gdn_in_proj` from `#36795` not in fork) | Skip |
| `#64999` restore `in_proj_ba` overlap on CUDA | prerequisites (`#64425`/`#62956`, `mamba/gdn/`) absent | Skip |
| `#78248` Triton GDN prefill `gridDim.y` limit | missing | **Port, adapted**: 3D grid in `chunk_delta_h.py` |
| `#74616` skip spilling GDN autotune configs | missing | **Port, adapted**: `_prune_configs` in `chunk_delta_h.py`/`chunk_o.py` |
| `#74099` do not initialize CUDA importing Qwen3.5 | upstream path absent; symptom exists via FLA import-time CUDA init (`#66263` not in fork) | Skip; optional follow-up |
| `#65186` export Triton prefill checkpoints | blocked on absent GDN checkpoint infra (`#60050`/`#36647`/`#37975`) | Defer |
| `#37975` extract shared `GatedDeltaNetAttention` layer | ~2k-line refactor over missing upstream stack and fork Pascal edits | Defer (take minimal `#36242`) |

### 3.2 What was ported (verified (local))

- **`#36242`** (upstream merge `4e95ec11...`): `Qwen3NextGatedDeltaNet`
  creates `in_proj_ba` via the new `create_ba_proj` factory
  (`qwen3_next.py:417`, `:499`) with a single output shard
  `output_sizes=[num_v_heads * 2]`, preserving the fused GQA-interleaved
  `[b_g0, a_g0, b_g1, a_g1, ...]` layout across TP ranks;
  `Qwen3_5GatedDeltaNet` overrides it (`qwen3_5.py:150`) with
  `output_sizes=[num_v_heads] * 2` because Qwen3.5 checkpoints have separate
  `in_proj_b`/`in_proj_a` weights loaded into shards 0/1. Qwen3.6-35B-A3B uses
  the Qwen3.5 layout, so the override keeps its math unchanged; the fix
  corrects the fork's Qwen3-Next TP>1 path.
- **`#78248`** (upstream merge `1801a066...`): the state kernel in
  `chunk_delta_h.py` uses a 3D grid `(cdiv(V, BV), H, N)` (`:334`) and
  `i_v, i_h, i_n = tl.program_id(0..2); i_nh = i_n*H + i_h` (`:80`), removing
  the `N*H > 65536` `gridDim.y` limit on GDN prefill.
- **`#74616`** (upstream merge `ce92dca8...`): CUDA autotune pruning wired via
  `prune_configs_by`:
    - `chunk_delta_h.py:23` drops `BV=64, num_warps=2` for `K > 64` (12 → 9
      configs; all remaining configs fit 48 KiB per §2.2);
    - `chunk_o.py:26` drops `BK=BV=128, num_warps=2` (a no-op on sm_61, where
      `BKV_LIST=[32, 64]` at `chunk_o.py:22`).

### 3.3 Extra findings from the Phase 1c audit (verified (local), unfixed)

- **FLA import-time CUDA init**: `fla/ops/utils.py` calls
  `torch.cuda.get_device_name(0)` / `get_device_capability()` and `_check_platform()`
  at import, and `chunk_o.py`/`cumsum.py` call `check_shared_mem()` at import.
  Upstream fixed the FLA part in `#66263` (merged 2026-11-08, not in this
  fork); the import-time `check_shared_mem()` calls would still need making
  lazy. Not changed in #17.
- **Inconsistent fork-local fp32 GDN workaround**: `qwen3_next.py` forces
  fp32 GDN inputs below CC 7.0 (uaysk commit `148ea5381`), but `qwen3_5.py`
  has no equivalent, and the forced fp32 cast conflicts with
  `chunk.py:182-185`'s fp32 prefill assertion. With `--dtype half`, Qwen3.5/
  Qwen3.6 feed fp16 into FLA, so Qwen3.6 is unaffected by that conflict.
- **Decode `gridDim.z` limit**: `fused_recurrent.py` launches
  `grid=(NK, NV, N*HV)` and would hit the same 65,535 `gridDim.z` limit at
  `N*HV >= 65536`; upstream `#59414` is still open. Not covered by `#78248`.

### 3.4 Tests and results

- `tests/model_executor/test_qwen3_gdn_ba_proj_sharding.py` (3 tests):
  single output shard for Qwen3-Next, separate `[V, V]` shards for Qwen3.5,
  and factory construction in `Qwen3NextGatedDeltaNet`.
- `tests/kernels/fla/test_gdn_autotune_prune.py` (2 tests): `chunk_delta_h`
  prunes `BV=64, num_warps=2` for `K>64`; `chunk_o` prunes
  `BK=BV=128, num_warps=2` on CUDA.
- `tests/kernels/fla/test_chunk_gated_delta_rule.py` (1 test, adapted
  upstream `#78248` many-sequences 3D-grid test, float32 inputs unmodified).
- Docker results reported in Phase 2: fast suite (new backport/guard tests and
  Pascal guards) **47 passed**; `test_chunk_gated_delta_rule.py` **1 passed on
  GPU**; a negative check reverting the grid hunk fails with
  `Triton Error [CUDA]: invalid argument`.
- Real sm_61 results (Phase 3a, image `vllm-pascal:17-sm61-test`): fast suite
  including these files **89 passed** (57.87 s);
  `tests/kernels/fla/test_chunk_gated_delta_rule.py` **1 passed** (82.03 s,
  kernel launched, warm Triton cache).

## 4. Qwen3.6-35B-A3B checkpoint and format analysis (#17)

### 4.1 Checkpoint chosen (static check)

- **`palmfuture/Qwen3.6-35B-A3B-GPTQ-Int4`**, revision
  `00a66983516f8f8057741221277eed4141c9e431`, 24.42 GB, on frankenrig at
  `/data/models/qwen3.6-35b-a3b-gptq-int4`.
- GPTQ int4 group 128 symmetric. The `dynamic` rule ignores
  attention/shared_expert/mtp/visual/gate/lm_head/embeddings, so **only routed
  MoE experts are int4**; everything else is BF16 and is loaded as fp16 via
  `--dtype half`.
- Static weight/config check: all **124,611 weight keys** covered, **0
  missing / 0 unexpected**. GDN mapping `in_proj_qkv` + `in_proj_z` →
  `in_proj_qkvz` and `in_proj_b` + `in_proj_a` → `in_proj_ba`; `mtp.*` skipped.
  MoE selects `MoeWNA16Method`, non-Marlin Triton path
  (`should_moe_wna16_use_cuda=False` on CC 6.1). The TP=8 group-size downshift
  (`64 < 128`) is handled by `MoeWNA16Method`. Qwen3.6's separate
  `in_proj_b`/`in_proj_a` sharding is correct at TP=8 (the `#36242` bug is
  Qwen3-Next-specific).

### 4.2 Why the other formats were not used (static / real-image check)

| Format / candidate | Outcome on sm_61 / TP=8 |
|---|---|
| AWQ-MoE | Rejected below CC 75 by the #15 gates (`AWQConfig`/`MoeWNA16Config`); not usable |
| compressed-tensors W4A16 MoE (e.g. `amd/Qwen3.6-35B-A3B-w4a16-llmcompressor`) | `CompressedTensorsWNA16MoEMethod` computes `num_groups_w2 = 64 // 128 = 0` at TP=8 (each rank's w2 input slice is 64, group size 128). Only viable at TP <= 4 or with expert parallelism; not tried |
| GGUF | Unsupported by the vLLM engine path in this fork |
| Full BF16 / FP16 | ~72 GB, exceeds frankenrig disk/VRAM; the RAM-expert-offload path was not tested |

The AWQ-MoE rejection, the W4A16 zero-group arithmetic and the static GPTQ
check were done on the real images/configs; no E2E run exists for the rejected
formats.

### 4.3 Canonical `main` baseline before #17 (verified (sm_61))

Image `vllm-pascal:5-sm61` (`8c268d3f0fb6`, built from merged `main` at
`5cd0561c4`, i.e. before the #17 commits), TP=8, `--dtype half
--enforce-eager --max-model-len 512 --gpu-memory-utilization 0.75
--language-model-only`, real sm_61:

| Metric | Measured |
|---|---:|
| Model load | **381 s** (weights 166 s; model load 183 s; engine init 57 s) |
| KV cache | 0.85 GiB / 22,032 tokens / 65.4x |
| Peak GPU memory | 7,187–7,199 MiB of 8,192 MiB per GPU (~1 GiB headroom) |
| Cold first prefill | ~21 min of `ptxas` on 4 CPUs; needed `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=2400` + persistent `TRITON_CACHE_DIR` |
| Warm generation | 16 greedy tokens in 35.38 s |
| Raw prompt `The capital of France is` | `" Paris"` then repeated token id 0 (`!`) in all runs |

No quantization rejection, OOM or shared-memory crash occurred on the
canonical image. Chat-templated France and raw Germany were coherent, so the
raw-prompt degeneration was an open observation at this stage (later traced to
the `CUDA_PAGED_ATTN` decode defect; see §6). Artifacts:
`/home/george/v17-validation/baseline-gptq-int4*.log`.

## 5. E2E serving validation (verified (sm_61))

### 5.1 Image

`vllm-pascal:17-sm61-test`, ID `sha256:128323db99dc...`, created
2027-01-01T17:18:30Z, installed vllm `0.1.dev14646+g368c453aa`, torch
`2.10.0+cu126`, built from branch HEAD `368c453aa` at `/home/george/v17-src`
(native key `sha256-c2b96af3f3190fed`, precompiled extension path).

### 5.2 Tests on real sm_61

- Fast suite (`test_pascal_fla_sm61_guards`,
  `fla/test_gdn_autotune_prune`, `test_qwen3_gdn_ba_proj_sharding`,
  `test_pascal_sm61_guards`, `test_pascal_compile_backend`,
  `test_pascal_quantization_gating`): **89 passed** in 57.87 s.
- `tests/kernels/fla/test_chunk_gated_delta_rule.py`: **1 passed** in 82.03 s
  (warm cache; kernel launched on real sm_61).

### 5.3 Final validated serving recipe

The recipe below was validated on 2027-01-01 with `--attention-backend
TRITON_ATTN` and prefix caching enabled. It is the canonical Qwen3.6-35B-A3B
recipe for 8× P104-100. Drop `--enable-prefix-caching --mamba-cache-mode align`
for the no-prefix baseline. (**Update (#16)**: `--attention-backend
TRITON_ATTN` is no longer required; the default `CUDA_PAGED_ATTN` backend was
re-validated on real sm_61 with the same recipe minus that flag, see §6.6 and
[docs/pascal-attention-swa-backports.md](pascal-attention-swa-backports.md).)

```bash
docker run -d --name recipe-baseline --gpus all --shm-size 4g \
  -p 127.0.0.1:8023:8023 \
  -v /data/models:/models:ro \
  -v /home/george/v17-validation/triton-cache:/triton-cache \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=2400 \
  -e TRITON_CACHE_DIR=/triton-cache \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e OMP_NUM_THREADS=1 \
  vllm-pascal:17-sm61-test \
  vllm serve /models/qwen3.6-35b-a3b-gptq-int4 \
    --host 0.0.0.0 --port 8023 --served-model-name qwen3.6-35b-a3b \
    --tensor-parallel-size 8 --dtype half --enforce-eager \
    --max-model-len 8192 --gpu-memory-utilization 0.75 \
    --language-model-only \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --attention-backend TRITON_ATTN \
    --enable-prefix-caching --mamba-cache-mode align \
    --enable-prompt-tokens-details
```

The server log confirmed `attention_backend='TRITON_ATTN'`,
`enable_prefix_caching=True`, `mamba_cache_mode='align'`, block size 272, and
`max_num_batched_tokens=2048`. `--mamba-cache-mode all` is rejected for
Qwen3.5-family models (`NotImplementedError` at `qwen3_5.py:580`), so `align`
is required when prefix caching is on.

### 5.4 Startup, KV cache and memory

| Metric | Measured |
|---|---|
| Health from container start | **395 s** |
| Model loading | **186.2 s** no-prefix (2.74 GiB weights/GPU); 187.2 s prefix |
| Init engine | 23.5 s |
| Available KV cache | **0.87 GiB / 22,848 tokens** (both runs) |
| Attention block size | 272 |
| Max concurrency @ 8192 | 9.88x no-prefix / 9.08x prefix (accounting only) |
| Peak GPU memory (2 s sampling) | **6,909 MiB** max of 8,192 MiB (others 6,901–6,907 MiB) |

Peak memory leaves ~1.2 GiB headroom per GPU. These are for 2.74 GiB model
weights per GPU plus the 0.87 GiB KV pool; concurrency figures are
memory-accounting only and were not stress-tested.

### 5.5 Performance and long-context measurements

Warm request: "Explain in two sentences why the sky is blue.", temp 0,
`enable_thinking=false`, 58 tokens, `TRITON_ATTN`:

| Metric | Value |
|---|---:|
| Wall | **36.990 s** |
| TTFT | **1.333 s** |
| Decode (57 tokens / 35.079 s) | **1.625 tok/s** |
| First warm-up request (same content) | TTFT 5.806 s, wall 42.956 s |

Needle-answer runs (expected `7641`; all answers correct):

| Prompt tokens | Greedy TTFT / wall | Sampled TTFT / wall | Answer |
|---:|---:|---:|---|
| 1,715 | 7.56 s / 9.70 s | 7.99 s / 10.17 s | `7641` |
| 3,393 | 15.02 s / 17.20 s | 14.95 s / 17.18 s | `7641` |
| 4,872 | 21.29 s / 23.58 s | 21.17 s / 23.44 s | `7641` |

### 5.6 Reasoning, tool calling and coherence

- **Reasoning (`qwen3` parser)**: temp 0.7, top_p 0.9, top_k 20, seed 42,
  max 400, thinking on → 335 tokens, `stop`, wall **215.058 s**; `reasoning`
  and `content` are separated and the content ends "The answer is 4.". In this
  fork the response fields are `message.reasoning` / `message.content`
  (stream: `delta.reasoning`); thinking is enabled via
  `chat_template_kwargs: {"enable_thinking": true}` (default true).
- **Tool calling (`qwen3_coder` parser)**:
    - no-thinking greedy: **23.274 s**, `finish_reason=tool_calls`,
      `get_weather {"city":"Paris"}`;
    - no-thinking sampled: **19.005 s**, same parsed call;
    - thinking greedy: **105.456 s**, same parsed call;
    - sampled thinking hit `max_tokens` while still in reasoning (verbose, not
      corrupted; no tool call emitted in that run).
- **Coherence**: chat "Hello" ×3 → "Hello! How can I help you today?"; raw
  `The capital of France is` → `" Paris. Paris is a major European city..."`;
  raw `The capital of Germany is` → `" Berlin. Berlin is a city-state..."`.

### 5.7 Prefix caching under `TRITON_ATTN` (recommended ON)

| Request | `cached_tokens` | TTFT | Wall | Output |
|---|---:|---:|---:|---|
| 3,393 tok run 1 (miss) | null | 30.206 s | 33.036 s | `7641` |
| 3,393 tok run 2 (hit) | **3,264** | **2.635 s** | **4.803 s** | `7641` |
| 4,872 tok run 1 (partial hit) | **3,264** | 8.898 s | 11.072 s | `7641` |
| 4,872 tok run 2 (hit) | **4,624** | **3.064 s** | **5.273 s** | `7641` |
| 314 tok tool run 1 | null | — | 20.153 s | tool_calls `get_weather {"city":"Paris"}` |
| 314 tok tool run 2 (hit) | **272** | — | 17.468 s | same tool call, no `!` loops |

Both miss and cached-reuse outputs were correct, and cache granularity is 272
tokens. The Mamba `align` "experimental" warning is still logged. Prefix
caching was **reliable** under `TRITON_ATTN`; the corrupted cached-prefix
outputs seen in Phase 3b were the `CUDA_PAGED_ATTN` decode bug (§6).
(**Update (#16)**: prefix caching also works with the default
`CUDA_PAGED_ATTN` backend after the hybrid KV write-stride fix; see §6.6.)

### 5.8 First-request warm-up anomaly (unverified cause)

There is a latency-only anomaly on the first request after startup: chat
"Hello" took 18.1 s first versus 7.3 s and 7.0 s on repeats with identical
content; the sky request showed TTFT 5.806 s first versus 1.333 s later. No
correctness anomaly was observed under `TRITON_ATTN`. The cause was not
investigated.

## 6. Root-cause diagnosis: `CUDA_PAGED_ATTN` hybrid decode on sm_61

### 6.1 Symptom (verified (sm_61), Phase 3b)

Under the default `CUDA_PAGED_ATTN` backend on the branch image, Qwen3.6-35B
A3B produced tool calls that did not parse, wrong needle answers, token-0 (`!`)
loops, and corrupted outputs on reused prefix-cache entries. Prefill executed
and memory was flat, so the failure was output quality, not a crash.

### 6.2 Controls (verified (sm_61))

| Control | Result |
|---|---|
| **llama.cpp** `server-cuda` + `Qwen3.5-0.8B-Q8_0.gguf` on the same P104-100 | coherent Hello/sky; needle **`7641`** greedy and sampled; `get_weather` parsed as a tool call → model and GPU are fine |
| **Qwen2.5-0.5B-Instruct** (non-GDN) on the branch image, TP=1 | coherent/deterministic (`2+2=4`, France→Paris, sky explanation) → general fp16/serving/sampler path fine |
| Qwen3.5-0.8B on branch image, TP=1, no MoE/GPTQ, no prefix caching, default backend | incoherent; needle wrong; malformed tool-call output |
| Qwen3.5-0.8B on **canonical `main` image** (`vllm-pascal:5-sm61`) | **18/18 shared cases byte-identical** to the branch → degradation pre-exists on `main`; #17 introduced none of it |
| Qwen3.5-0.8B on branch image with `--attention-backend TRITON_ATTN` | everything correct: coherent Hello/sky/France/Germany; needle 1,715 = `7641` greedy and sampled; all 4 `get_weather` tool combinations parse (`finish_reason=tool_calls`); deterministic repeats |
| Qwen3.6-35B GPTQ with `--no-enable-prefix-caching`, default `CUDA_PAGED_ATTN`, TP=8 | loops/wrong answers **persist** → prefix caching / chunked prefill is an amplifier, not the root cause |
| Qwen3.6-35B GPTQ with `--attention-backend TRITON_ATTN`, TP=8 | sky/hello/raw France coherent; needle 1,715 and 3,393 = `7641` greedy and sampled; tool calls parse → workaround validated on the ticket model |

### 6.3 First-decode-step evidence (verified (sm_61))

Identical greedy requests on Qwen3.5-0.8B with logprobs show that the
**first-token distributions match across backends**, while the **second token
diverges**:

- "Hello": first token `-0.026` on both; second token TRITON `!` (`-0.125`,
  then `" How"`) vs `CUDA_PAGED_ATTN` `,` (`-0.991`).
- "Explain why the sky is blue": first token `The` (`-1.201`) both.
- raw "The capital of France is": first token `" Paris"` (`-2.048`, same top-3)
  both; second token TRITON `.` (`-0.632`) vs `CUDA_PAGED_ATTN` `,` (`-0.844`).

Prefill (attention/GDN/rotary/KV write) is correct in `CUDA_PAGED_ATTN`; the
**first decode step over the paged KV cache** is wrong. The defect is in the
composed `CUDA_PAGED_ATTN` decode path for hybrid GDN models on sm_61
(framework attention block size 544/272 with virtual kernel-block splitting).

### 6.4 Isolated kernel numeric checks (verified (sm_61))

| Op | Result vs pure-torch reference |
|---|---|
| MoE WNA16 int4 fused experts (gs 64/128) | rel **7.4e-4 / 5.8e-4**, no NaN/Inf |
| GDN prefill `chunk_gated_delta_rule` (T=6/128, Hg=16, Hv=16/32, with/without state) | rel **6.6e-4–9.7e-4** |
| GDN decode `fused_recurrent_gated_delta_rule` T=1 | out rel **3.1e-4**, state diff 0 |
| `causal_conv1d_fn`/`_update`, `fused_gdn_gating`, FLA `rmsnorm_fn`, MRoPE Triton, torch SDPA prefill | correct (no failure) |
| `reshape_and_cache` + decode, `chunked_prefill_paged_decode` (block 32/272/544) | rel ~2.6e-4–7.9e-4, no NaN |
| `paged_attention_v1` op (kernel block sizes 16/32, head dims 64/128/256) | rel ~6e-4 |

`paged_attention_v1` raises `Unsupported block size` for framework block sizes
272/544 (the hybrid mamba page alignment); in `CUDA_PAGED_ATTN` the engine
virtually splits those to kernel block sizes 32/16. A T=2 GDN decode diagnostic
row was **invalid** (bad `ssm_state_indices` shape) and is not evidence; only
T=1 decode was validated.

### 6.5 Conclusion

The output-quality failures are **pre-existing on `main`** and caused by the
default `CUDA_PAGED_ATTN` decode path on sm_61 for Qwen3.5-family hybrid GDN
models, not by #17 (`37afbfc76`/`368c453aa`), GPTQ/MoE, TP=8, prefix caching,
chunked prefill or the checkpoint. Exonerations:

- **#17 changes**: canonical `main` and branch images are byte-identical on
  18/18 shared controls.
- **GPTQ/MoE**: `moe_wna16` is numerically correct (rel 5.8–7.4e-4); dense
  Qwen3.5-0.8B fails identically without MoE/GPTQ.
- **TP=8**: TP=1 fails the same way.
- **Prefix caching / chunked prefill**: failures persist with prefix caching
  disabled.
- **Checkpoint**: llama.cpp Qwen3.5-0.8B-Q8_0 is coherent and needle-correct
  on the same GPU.
- **General sm_61 infrastructure**: Qwen2.5-0.5B is coherent.

`--attention-backend TRITON_ATTN` fixes the issue and was therefore mandatory
in the validated Qwen3.6 recipe at the time. The exact line-level defect was
**not isolated** in #17; the candidates were the `CUDA_PAGED_ATTN` hybrid
block-splitting / decode kernel composition on sm_61. (It was isolated and
fixed in #16; see §6.6.)

### 6.6 Update (#16): root cause isolated and fixed

The isolated defect from §6 is the **hybrid attention/Mamba KV-cache write
stride**. For hybrid attention+Mamba models,
`GPUModelRunner._update_hybrid_attention_mamba_layout`
(`vllm/v1/worker/gpu_model_runner.py:6310`, flip at `:6332`) flips the
`(2, num_blocks, ...)` attention KV cache to block-major
`[num_blocks][2][block_size][kv_heads][head_size]`; `PagedAttention.split_kv_cache`
then returns key/value views with a 2× block stride. The read paths
(`paged_attention_v1/v2` and the Triton decode path) honour tensor strides,
but `CudaPagedAttentionImpl.do_kv_cache_update` called
`PagedAttention.write_to_paged_cache` → `ops.reshape_and_cache` →
`csrc/cache_kernels.cu:142`, which hardcodes the packed block stride
(`:176-183`), so decode read block `b` from data written for block `2b`.
Prefill logits came from SDPA over q/k/v, so first-token distributions matched
(§6.3).

Fix (branch `16-pascal-attention-swa-backports`, commit `0467eeb31`, merged
into `main` at merge commit `34e79bd7f`): `do_kv_cache_update`
(`vllm/v1/attention/backends/cuda_paged_attn.py:583`) now writes via the
stride-aware `triton_reshape_and_cache_flash` (`:608`), with the same fp8
`.view(self.fp8_dtype)` handling as `TritonAttentionImpl`. Pure Python; no
native rebuild. This makes the default `CUDA_PAGED_ATTN` correct for
Qwen3.5-family hybrid GDN models on sm_61; `--attention-backend TRITON_ATTN`
is no longer required (it remains a working alternative).

Validation (real sm_61, image `vllm-pascal:16-sm61-test`,
`0.1.dev14662+g1c8b32bc7`, torch `2.10.0+cu126`, rebuilt native key
`sha256-3368ad19104ebada`):

- Opt-in hybrid-GDN E2E test
  `tests/models/language/generation/test_pascal_hybrid_gdn_decode.py`
  (Qwen3.5-0.8B): 1 passed in 195.72 s; CUDA_PAGED_ATTN vs TRITON_ATTN
  tokens/logprobs match; the pre-fix hybrid round-trip key error 4.23 and
  second-token logprob diff 0.21–1.65 dropped to ≤0.0005.
- Qwen3.6-35B-A3B GPTQ-Int4 TP=8 with the default `CUDA_PAGED_ATTN` backend
  (no `--attention-backend` flag; server log `Using CUDA_PAGED_ATTN attention
  backend out of potential backends: ['CUDA_PAGED_ATTN', 'TRITON_ATTN']`):
  health 396 s, model load 185.08 s (weights 168.5 s), KV 0.87 GiB / 22,848
  tokens, block 272, peak 6,911 MiB of 8,192 MiB per GPU; coherent
  Hello/sky/France/raw France/Germany; needle `7641` at 1,715 / 3,393 / 4,872
  tokens greedy and sampled; tool calls parse (`finish_reason=tool_calls`,
  `get_weather {"city":"Paris"}`, greedy and sampled thinking off; sampled
  thinking also parsed); prefix caching: 3,393-token run 2
  `cached_tokens=3264`, TTFT 2.842 s → `7641`; 4,872-token run 2
  `cached_tokens=4624` → `7641`; tool repeat `cached_tokens=272`, parsed;
  warm sky request (~62 tokens, no thinking) TTFT 1.392 s, decode
  1.528 tok/s, wall 41.98 s (vs #17 `TRITON_ATTN` 1.333 s / 1.625 tok/s /
  36.99 s, 58 tokens; the #16 run had prefix caching ON). Caveat: the greedy
  thinking-mode tool call hit `max_tokens=400` (thinking trace cut
  mid-tool-call at 264.9 s; #17's greedy thinking run finished in ~105 s) — a
  budget/length anomaly, not a correctness failure; the sampled thinking tool
  call worked.
- Qwen3.5-0.8B hybrid GDN is covered by the opt-in test above and by the
  default-backend validation; no new defect was observed.

## 7. Limitations and open items

All items below are **(unverified)** or follow-ups unless noted.

- **Exact `CUDA_PAGED_ATTN` hybrid-decode defect not isolated** — *resolved
  in #16*: the root cause was the hybrid attention/Mamba block-major KV-cache
  write stride (`ops.reshape_and_cache` ignored strides while decode read at
  the 2× block stride); `CudaPagedAttentionImpl.do_kv_cache_update` now writes
  via the stride-aware `triton_reshape_and_cache_flash` on branch
  `16-pascal-attention-swa-backports`, merged into `main` at merge commit
  `34e79bd7f`. The default backend was re-validated on real sm_61 on
  Qwen3.6-35B-A3B TP=8 and Qwen3.5-0.8B; see §6.6 and
  [docs/pascal-attention-swa-backports.md](pascal-attention-swa-backports.md).
- **Prefix caching requires `TRITON_ATTN`** — *resolved in #16*: prefix
  caching works reliably with the default `CUDA_PAGED_ATTN` after the fix
  (validated on Qwen3.6-35B-A3B TP=8: `cached_tokens=3264` at 3,393 tokens
  and `cached_tokens=4624` at 4,872 tokens, both answering `7641`, tool
  repeat `cached_tokens=272` parsed). `--mamba-cache-mode align` still logs an
  "experimental" support warning and `all` is rejected for Qwen3.5-family
  models.
- **#16 follow-ups** (open): `rocm_attn.py` inherits the same sliding-window
  off-by-one and may share a latent stride issue for power-of-two blocks on
  ROCm (out of scope); ALiBi + SWA prefill on Pascal remains a pre-existing
  limitation; an optional native stride-aware `reshape_and_cache` perf
  follow-up is documented in the #16 report.
- **First-request warm-up overhead** (latency only, content identical) was
  observed but not investigated.
- **Vision tower**: `--language-model-only` zeroes modality limits, but the
  vision tower is still built, loaded and sharded (with `TORCH_SDPA` on
  CC < 7); it was not exercised.
- **Full BF16/FP16 checkpoint and RAM expert offload** were not tested (the
  checkpoint does not fit disk/VRAM).
- **`#74616` cold-cache KV-cache boot measurement** (clear `TRITON_CACHE_DIR`
  and compare `Available KV cache memory` / `GPU KV cache size` before and
  after) was not done.
- **No Qwen3-Next TP>1 real model load**: `#36242` is covered by unit tests
  only; the real E2E model is Qwen3.6-35B-A3B (Qwen3.5 layout).
- **Deferred upstream work**: `#65186` (Triton prefill checkpoints) and
  `#37975` (shared GDN layer) remain deferred; `#74099`/FLA import-time CUDA
  init remains unfixed; the decode `gridDim.z` limit (`#59414`, open upstream)
  remains.
- **MoE WNA16 E2E**: the GPTQ-backed non-Marlin Triton MoE path was exercised
  E2E by Qwen3.6-35B-A3B with `TRITON_ATTN`; the compressed-tensors WNA16 MoE
  E2E gap from #15 is still open.
- **Residual kernel risk**: low-warp FLA configs spill to local memory (§2.5);
  full 8K-max concurrency was not stress-tested (accounting only).
- **T=2 GDN decode diagnostic row invalid**; only T=1 was validated.

## 8. Evidence index

| Topic | Where |
|---|---|
| #17 branch | `17-pascal-fla-gdn`: code `37afbfc76` (FLA audit/guards), `368c453aa` (backports/tests), merge of `main` `001d1b67f`, report/docs `1c6e47953`, test nit-fix `19a7114c7` (range `37afbfc76`..`19a7114c7`); merged into `main` at merge commit `a220b20cf` |
| Base / main | fork base `5d6aae457`; `main` at `6a4f2cbbf` before #17, `9d40e935e` merged in `001d1b67f` |
| Audit result | §2; `vllm/model_executor/layers/fla/ops/utils.py:34`, `:37`; `chunk_scaled_dot_kkt.py:20`, `:54`; `tests/kernels/test_pascal_fla_sm61_guards.py` (12 tests); Phase 1a sweep 2,532 rows (§2.1) |
| Backports | §3; `chunk_delta_h.py:23`, `:50`, `:80`, `:334`; `chunk_o.py:22`, `:26`, `:55`; `qwen3_next.py:417`, `:499`; `qwen3_5.py:150`; Phase 1c map (`.worktrees/17-notes/backport-map.md`, not committed) |
| #17 tests | `tests/model_executor/test_qwen3_gdn_ba_proj_sharding.py`; `tests/kernels/fla/test_gdn_autotune_prune.py`; `tests/kernels/fla/test_chunk_gated_delta_rule.py`; `tests/kernels/test_pascal_fla_sm61_guards.py` |
| Checkpoint | `palmfuture/Qwen3.6-35B-A3B-GPTQ-Int4` rev `00a66983516f8f8057741221277eed4141c9e431`, 24.42 GB, `/data/models/qwen3.6-35b-a3b-gptq-int4` on frankenrig; static check 124,611 keys |
| Baseline image | canonical `vllm-pascal:5-sm61` (`8c268d3f0fb6`, from `main` at `5cd0561c4`), §4.3; logs `/home/george/v17-validation/baseline-gptq-int4*.log` |
| Branch image | `vllm-pascal:17-sm61-test` `sha256:128323db99dc...`, vllm `0.1.dev14646+g368c453aa`, torch `2.10.0+cu126`, native key `sha256-c2b96af3f3190fed`, source `/home/george/v17-src` |
| Tests on real sm_61 | §5.2; logs `/home/george/v17-validation/branch-*.log` |
| Serving recipe | §5.3; Phase 3d logs `/home/george/v17-validation/recipe-*`, scripts `recipe-*.sh` / `recipe-work/` |
| Diagnosis | §6; logs `/home/george/v17-validation/diag-*`, scripts `diag-work/`; control model `/data/models/qwen3.5-0.8b` |
| #16 fix and re-validation | §6.6; branch `16-pascal-attention-swa-backports` (merged into `main` at merge commit `34e79bd7f`); report [docs/pascal-attention-swa-backports.md](pascal-attention-swa-backports.md); image `vllm-pascal:16-sm61-test` (`0.1.dev14662+g1c8b32bc7`, native key `sha256-3368ad19104ebada`) |
| Validation artifacts (frankenrig, not committed) | `/home/george/v17-validation/` (`baseline-*`, `branch-*`, `e2e-*`, `diag-*`, `recipe-*`, `triton-cache/`); source `/home/george/v17-src`; checkpoint `/data/models/qwen3.6-35b-a3b-gptq-int4` |
| Prior reports | [docs/pascal-quantization-feasibility.md](pascal-quantization-feasibility.md) (#15); [docs/pascal-offload-feasibility.md](pascal-offload-feasibility.md) (#18); [docs/pascal-attention-swa-backports.md](pascal-attention-swa-backports.md) (#16) |
