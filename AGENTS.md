# AGENTS.md — vLLM Pascal fork onboarding map

Quick onboarding map for agents: what this fork is, where code lives, what the
fork changed, which docs to read, and how to build/run on Pascal-generation
(sm_61 / compute capability 6.x) GPUs.

## 1. Identity and provenance

Fork-of-a-fork adding Pascal-generation (sm_61 / CC 6.x) support to vLLM. Not
merged upstream.

| Item | Value |
|---|---|
| `origin` | <https://github.com/ggeorgovassilis/vllm-pascal> |
| GitHub parent | <https://github.com/uaysk/vllm-pascal> |
| Upstream | <https://github.com/vllm-project/vllm> |
| Fork base | `5d6aae457` — upstream vLLM through ~March 2026 |
| HEAD (`main`) | `34e79bd7f` "Merge Pascal sm_61 attention/SWA fixes, hybrid KV write-stride fix and verified backports (#16)" (on top of `a4b07edb2` "docs: mark #17 FLA/GDN branch merged into main", which is on top of the #17 merge `a220b20cf` "Merge Pascal sm_61 FLA/GDN audit, backports and Qwen3.6-35B-A3B validation (#17)"; includes `16-pascal-attention-swa-backports` commits `aeb58aae7`..`49ab1ab56`; the #17 merge includes `5cd0561c4` merge of #15, `e104c7d2e` "agent", #15 commits `3f3087d1e`..`ed0235847`, `451df200d` (#18) and `6a4f2cbbf` (#15) docs recording the `vllm-pascal:5-sm61` rebuild from merged main, and #17 commits `37afbfc76`..`19a7114c7`) |
| `#2` branch | `2-sm61-256k-context` (code commits `176e0d040`, `736ba6f39`, `553ffa3f0` + docs commits starting at `45a70869f`); merged into `main` (code+docs range `176e0d040`..`45a70869f`; main tip `69c820bee`) |
| `#18` branch | `18-pascal-offload-feasibility` (commits `9ec9e8798`..`39dd57346`, incl. Batch 1 offloader backports, adapted `#62054`, `torch_utils.py` fixes, `tools/pascal_offload_bench/`); merged into `main` (merge commit `a51c34443`) |
| `#15` branch | `15-pascal-quantization` (commits `3f3087d1e`..`ed0235847`: code `3f3087d1e`, report `cbfb4d9b0`, docs `ed0235847`); merged into `main` (merge commit `5cd0561c4`) |
| `#17` branch | `17-pascal-fla-gdn` (commits `37afbfc76`..`19a7114c7`: code `37afbfc76`, `368c453aa`; merge of `main` `9d40e935e` at `001d1b67f`; report/docs `1c6e47953`; test nit-fix `19a7114c7`); merged into `main` (merge commit `a220b20cf`) |
| `#16` branch | `16-pascal-attention-swa-backports` (commits `aeb58aae7`..`49ab1ab56`: SWA fix `aeb58aae7`, hybrid KV write-stride fix `0467eeb31`, `#75084` `819f21204`, prefix_prefill backports `bd8ae9939`, MoE backports `16af91202`, TRITON_ATTN backports `6918984dc`; merges `54805dd74`, `c67e40da7`, `05b8d7e74`, `1c8b32bc7`; report/docs `90c568150`, `b7a4b0888`, `49ab1ab56`); merged into `main` (merge commit `34e79bd7f`) |
| Tags | none in this clone yet (`git describe --tags` fails); release tags are annotated SemVer `vX.Y.Z` / `vX.Y.Z-rc.N` created on merged `main` commits via [`.github/workflows/release.yml`](.github/workflows/release.yml) (see [docker/README.md](docker/README.md#release-tagging-procedure)) |

Five commits by `uaysk` sit on `5d6aae457`, ending at `36e14f2c1`: `148ea5381`
(Tesla sm_61 + Qwen3 ASR runtime fixes), `e82f25c05` (Voxtral Mini 4B Realtime
for Pascal), `6d723fbad` (bf16 packing for CUDA 12.2), `42f8df7f9` (realtime
docs), `36e14f2c1` (MinerU support + docs).

```bash
git log --oneline --author=uaysk
git log --oneline 5d6aae457..HEAD
git diff --stat 5d6aae457..HEAD
```

## 2. Development platforms

| Host | Hardware | Build/run target | Notes |
|---|---|---|---|
| `hiphop` (this laptop) | NVIDIA RTX 4060 (mobile), Ada CC 8.9 | sm_6.1 (Pascal) | |
| `frankenrig` | 8x NVIDIA Tesla P104-100, Pascal CC 6.1 | sm_6.1 (Pascal) | real sm_61 validation target; 120W `nvidia-smi` power-cap baseline |

Both hosts target Pascal sm_6.1: even on `hiphop` (whose GPU is Ada), build
**and** run against `sm_6.1` (e.g. `TORCH_CUDA_ARCH_LIST="6.1"`) so the fork's
Pascal code paths are what get compiled and exercised. No cheating by building
or running on the native Ada (8.9) target.

**`frankenrig` GPU power-cap baseline:** the 8x P104-100 GPUs on `frankenrig`
may have been power-capped with `nvidia-smi`. The agreed power-cap baseline for
the P104-100 GPUs is **120W**. Always verify the power limit before running
benchmarks (e.g. `nvidia-smi --query-gpu=index,power.limit --format=csv`) and
ensure the 120W cap is applied (`sudo nvidia-smi -pl 120`) so benchmark results
remain comparable across runs.

## 3. Repository map

Top level:

| Path | Purpose |
|---|---|
| `vllm/` | Python package: engine, models, entrypoints, platforms, config, attention, sampling |
| `csrc/` | C++/CUDA kernels and bindings (attention, moe, quantization, mamba, cpu, sparse, rocm) |
| `CMakeLists.txt`, `cmake/` | Native-extension build; external projects (FlashMLA, QuTLASS, vllm-flash-attn — skipped on Pascal) |
| `setup.py`, `pyproject.toml`, `requirements/` | Packaging and dependencies (CUDA/build/test requirements; ROCm/CPU/TPU/XPU removed) |
| `tests/` | pytest suite by area |
| `tools/`, `scripts/` | `check_repo.sh`, `pre_commit/` helpers, utility scripts |
| `docker/`, `.github/` | Dockerfiles and GitHub Actions workflows |

The MkDocs documentation tree (`mkdocs.yaml`, `examples/`, `benchmarks/`,
`.buildkite/`, `.gemini/`) was removed from this fork as non-runtime paths;
`docs/` retains the README logo assets, the #18 offload feasibility report
(`docs/pascal-offload-feasibility.md`), the #15 quantization feasibility
report (`docs/pascal-quantization-feasibility.md`), the #17 FLA/GDN report
(`docs/pascal-fla-gdn-feasibility.md`) and the #16 attention/SWA/backports
report (`docs/pascal-attention-swa-backports.md`), plus the #19 target-model
feasibility report (`docs/pascal-target-model-feasibility.md`).

Inside `vllm/`:

| Path | Purpose |
|---|---|
| `entrypoints/` | `LLM`, CLI (`vllm serve`, `bench`, …), OpenAI API server (incl. realtime, speech-to-text) |
| `v1/` | V1 engine: engine, worker, attention backends/ops, sampling, KV cache, scheduler |
| `model_executor/` | `models/`, `layers/` (attention, quantization, fused_moe, rotary), `model_loader/`, `kernels/` |
| `platforms/` | Hardware abstraction; CUDA backend priorities and dtype checks in `cuda.py` |
| `config/` | Config classes (model, cache, scheduler, attention, parallel, compilation) |
| `distributed/`, `multimodal/`, `compilation/` | Parallel state/comm; audio/image/video; `torch.compile` and CUDA graphs |
| `transformers_utils/`, `lora/`, `plugins/`, `tool_parsers/`, `reasoning/`, `utils/` | HF loading, LoRA, plugins, parsers, shared utilities |

## 4. What the fork changed

All changes are in `5d6aae457..36e14f2c1` (44 files, +2846/−149):

- **Build system**: add `6.0;6.1;6.2` archs; skip FlashMLA/QuTLASS/vllm-flash-attn and FA2/FA3/FA4; `_targets_pascal_cuda()` in `CMakeLists.txt`/`setup.py`.
- **Attention selection**: on CC < 8.0 prefer `CUDA_PAGED_ATTN` → `TRITON_ATTN` (non-MLA) or `TRITON_MLA` (MLA); new `CudaPagedAttentionBackend` supports CC >= 6.0.
- **Attention ops**: SDPA fallbacks on CC 6.x; Triton loops drop `loop_unroll_factor` to cut shared memory; fp16 uses float32 accumulation/output below 8.0.
- **Sampling**: skip Triton top-k/top-p on CC < 8.0 (torch sort); register `NoRepeatNGramLogitsProcessor` (alias `MinerULogitsProcessor`).
- **Quantization compat**: lazy per-method imports; lower min capability to 60 for bitsandbytes/GPTQ/WNA16; MoE WNA16 fast path needs CC >= 7.0 (extended by the #15 additions below).
- **Torch/runtime shims**: `torch.accelerator` shim, custom-op schema fallback, rotary/RMSNorm native fallbacks, POSIX-fd memory handle.
- **Models**: Qwen3, Qwen3-Next, Qwen3.5, Qwen3-ASR-realtime, Whisper-causal adaptations; register `Qwen3_5ForCausalLM`/`Qwen3_5MoeForCausalLM`.
- **Realtime/speech, bf16 packing, docs**: cumulative re-decode and isolated-chunk paths; `__halves2bfloat162` bf16 packing for CUDA 12.2; README/docs/demo/tests.

Follow-up Pascal work merged into `main` after `36e14f2c1` is in
`36e14f2c1..f639b496e` (#6–#12: sm_61 shared-memory guards, cu126 torch stack,
Docker recipe). The `main` tip after #2 was `69c820bee`, which includes the #2 branch
`2-sm61-256k-context` (code commits `176e0d040`, `736ba6f39`, `553ffa3f0` +
docs `45a70869f`, `8b74299f5`, `69c820bee`); the #2 changes add:

- **Long-context attention routing and bounded fallbacks**: Pascal
  `context_attention_fwd` runs the sm_61-tiled Triton `_fwd_kernel` when the
  48 KiB shared-memory tile fits; remaining torch prefix-prefill/decode
  fallbacks tile queries/keys with online softmax and gather only touched KV
  blocks; decode uses custom CUDA paged attention or Triton 2D when it fits;
  #11 guards preserved.
- **sm_61 tiled kernel warps**: the Pascal non-alibi `_fwd_kernel` launch uses
  `num_warps=8` (4 elsewhere) to avoid register spills and local-memory OOM.
- **Pre-Volta eager compile backend**: `CudaPlatformBase` returns `eager`
  instead of `inductor` for CC < 7.0 (`simple_compile_backend` and
  `get_compile_backend()`), fixing `GPUTooOldForTriton` on TP > 1 startup.

New public entry points:

- `AttentionBackendEnum.CUDA_PAGED_ATTN` (backend name `CUDA_PAGED_ATTN`).
- `NoRepeatNGramLogitsProcessor` / `MinerULogitsProcessor` builtin logits processor.

The #18 spike branch `18-pascal-offload-feasibility` (merged into `main` at
merge commit `a51c34443`) adds the Batch 1 offloader backports (`#37699`,
`#37178`, `#40432`, `#54975`),
an adapted `#62054` host-resident sorted MoE path, two `torch_utils.py`
custom-op annotation fixes (`-> None` and fixed-length tuple returns), and the
`tools/pascal_offload_bench/` benchmark harness; see
[docs/pascal-offload-feasibility.md](docs/pascal-offload-feasibility.md).

The #15 branch `15-pascal-quantization` (merged into `main` at merge commit
`5cd0561c4`; commits `3f3087d1e`..`ed0235847`: code `3f3087d1e`, report
`cbfb4d9b0`, docs `ed0235847`) adds:

- **AWQ on sm_61**: `AWQConfig` floor 75 → 60; `AWQLinearMethod.apply` routes
  CC < 7.5 (and unknown capability) decode batches through
  `ops.awq_dequantize + torch.matmul`, keeping `ops.awq_gemm` for CC >= 7.5
  small batches; `csrc/quantization/awq` adapts the `dequantize_s4_to_fp16x2`
  guard to `__CUDA_ARCH__ < 530` (`lop3.b32` sm_50+, `f16x2` arithmetic sm_53+)
  and backports the 16-byte `uint4` output store from
  `vllm-project/vllm#63590` (AWQ kernel part only); the Turing+ GEMM kernel
  keeps its `< 750` guard. AWQ-backed MoE is explicitly rejected below CC 75
  in `AWQConfig` and `MoeWNA16Config` so lowering the dense floor does not
  enable Marlin-only/unverified MoE paths; GPTQ-backed `moe_wna16` remains 60.
- **compressed-tensors on sm_61**: config floor 70 → 60 with per-scheme minima
  enforced on dense `get_scheme()` and every `CompressedTensorsMoEMethod`
  selection (WNA16 60, non-Marlin `CompressedTensorsWNA16MoEMethod` on sm_61;
  Marlin WNA16 75; W4A4 MXFP4 80; W4A4 NVFP4 75; W8A8 FP8 89; W8A8 INT8 75;
  W4A8 FP8 90 exact); FP8 KV-cache schemes gated at 89 in
  `CompressedTensorsKVCacheMethod.validate_kv_cache_scheme`; dense W4A8-FP8
  raises an explicit exact-90 error off sm_90.
- **Validation**: built and validated on real frankenrig sm_61 on 2027-01-01
  (AWQ dense and compressed-tensors WNA16 dense e2e; MoE WNA16 selection only,
  E2E unverified); see
  [docs/pascal-quantization-feasibility.md](docs/pascal-quantization-feasibility.md).

The #17 branch `17-pascal-fla-gdn` (merged into `main` at merge commit
`a220b20cf`; commits `37afbfc76`..`19a7114c7`: code `37afbfc76`, `368c453aa`,
merge of `main` at `001d1b67f`, report/docs `1c6e47953`, test nit-fix
`19a7114c7`) adds:

- **FLA/GDN sm_61 audit and guards**: offline Triton 3.6 sm_61 compile sweep
  of `vllm/model_executor/layers/fla/ops/` (2,532 shape/config rows across
  Qwen3.6-35B, Qwen3.5-0.8B, synthetic and KDA GDN shapes, fp16 + fp32).
  Only `chunk_scaled_dot_kkt` BK=128 in fp32 mode exceeded the 48 KiB limit
  (65,536 B); `PRE_AMPERE_MAX_SHARED_MEMORY_BYTES = 49152` and
  `is_pre_ampere_cuda()` in `fla/ops/utils.py` feed a pre-Ampere
  `early_config_prune` in `chunk_scaled_dot_kkt.py` that keeps BK=32/64
  (post-cap max 32,768 B, CC >= 8.0 unchanged).
  `tests/kernels/test_pascal_fla_sm61_guards.py` covers the guards.
- **Upstream backports**: adapted `#36242` (`create_ba_proj` factory in
  `qwen3_next.py` + `Qwen3_5GatedDeltaNet` override, fixing Qwen3-Next TP>1
  `in_proj_ba` sharding), `#78248` (3D grid in `chunk_delta_h.py`, removing
  the `N*H` `gridDim.y` limit) and `#74616` (`_prune_configs` in
  `chunk_delta_h.py`/`chunk_o.py`). `#37448`/`#64999`/`#74099` are not
  applicable in this fork; `#65186`/`#37975` are deferred (blocked).
- **Qwen3.6-35B-A3B on sm_61, validated on real frankenrig** (2027-01-01):
  GPTQ-Int4 `palmfuture/Qwen3.6-35B-A3B-GPTQ-Int4` (only routed MoE experts
  int4, everything else fp16 via `--dtype half`) at TP=8 with the recipe in
  the README; tool calling, reasoning, 4.8K-token needle answers and prefix
  caching verified. **`--attention-backend TRITON_ATTN` was required at the
  time** (resolved by #16 below): the default `CUDA_PAGED_ATTN` decode path
  was broken on sm_61 for Qwen3.5-family hybrid GDN models (pre-existing on
  `main`, exonerated #17 changes, GPTQ/MoE, TP=8, prefix caching and the
  checkpoint; root cause later isolated and fixed in #16: hybrid block-major
  KV write stride). See [docs/pascal-fla-gdn-feasibility.md](docs/pascal-fla-gdn-feasibility.md)
  and the README's
  [Qwen3.6 recipe](README.md#run-qwen36-35b-a3b).

The #16 branch `16-pascal-attention-swa-backports` (merged into `main` at merge
commit `34e79bd7f`; commits `aeb58aae7`..`49ab1ab56`: SWA fix `aeb58aae7`,
hybrid KV write-stride fix `0467eeb31`, `819f21204` (`#75084`), `bd8ae9939`
(prefix_prefill backports), `16af91202` (MoE backports), `6918984dc`
(TRITON_ATTN backports), merges `54805dd74`, `c67e40da7`, `05b8d7e74`,
`1c8b32bc7`, report/docs `90c568150`, `b7a4b0888`, `49ab1ab56`) adds:

- **SWA fix in `CUDA_PAGED_ATTN`** (`vllm/v1/attention/backends/cuda_paged_attn.py`):
  removed the unreachable `_run_sdpa_sliding_window_prefill` fast path and its
  dead `elif` (it allocated a dense `(seq_len, seq_len)` O(N²) mask).
  Sliding-window layers now route deterministically through
  `chunked_prefill_paged_decode`: prefill/extend → `prefix_prefill.context_attention_fwd`
  (sm_61-tiled Triton kernel when it fits 48 KiB, else its bounded tiled
  online-softmax torch fallback); decode → Triton 2D paged-attention kernel
  with `SLIDING_WINDOW` (or, above 48 KiB, the bounded key-tiled torch decode
  fallback). The custom CUDA paged-attention kernels have no SWA masking and
  stay disabled for SWA. Window off-by-one fixed: `_paged_sliding_window()`
  passes `window_left + 1` (the window size `w`), matching the kernels'
  `q - k < SLIDING_WINDOW`; previously `window=1` became 0 (unmasked).
- **Hybrid attention/Mamba KV-cache write-stride fix** (`cuda_paged_attn.py:583`):
  hybrid models flip the attention KV cache to block-major (2× block stride);
  `ops.reshape_and_cache` ignored tensor strides and wrote at the packed block
  stride, so `CUDA_PAGED_ATTN` decode read wrong blocks (root cause of the #17
  Qwen3.5-family hybrid-GDN caveat). `do_kv_cache_update` now writes via the
  stride-aware `triton_reshape_and_cache_flash` (with the same fp8
  `.view(self.fp8_dtype)` handling as `TritonAttentionImpl`); pure Python, no
  native rebuild. A native stride-aware `reshape_and_cache` is a perf
  follow-up. Both default `CUDA_PAGED_ATTN` and `TRITON_ATTN` work now;
  validated with the default backend on Qwen3.6-35B-A3B TP=8 and
  Qwen3.5-0.8B.
- **Verified upstream backports** (all merged upstream, 48 KiB guard coverage
  preserved): prefix_prefill `#54194` (page-size-independent tiling), `#63867`
  (SWA context-tile skip), `#48257` (cached K/V `key=None == value=None`, with
  the fork-local bounded torch fallback); TRITON_ATTN `#73874`
  (`max_query_len=int`), `#56148` hardening subset (empty-segment/padding
  hardening, no-clamp softmax, scratch-row guard; multi-query split-K
  deferred), `#61646` (window-aware split-K decode segments); MoE/V1 `#67413`
  (checkpoint-excluded routed experts unquantized under `moe_wna16`), `#57167`
  (reject non-contiguous routing tensors; 1-line `TORCH_CHECK` in
  `csrc/moe/moe_align_sum_kernels.cu:482`, changing the native key), `#78579`
  (skip `num_tokens_post_padded` on naive fused_moe decode), `#75084`
  (new-request block IDs as int32 arrays: `NewRequestData.packed_block_ids` +
  read-only `.block_ids` list view + `__getstate__`).
- **Skipped/deferred** (with reasons): `#69321` (ROCm/RDNA only), `#68521` (no
  TMA/tensor-descriptor path), `#69170` (no per-token-head KV quant), `#74134`
  (dead code on Pascal), `#75415` (MRV2-only warmup), `#76220`
  (`deferred_frees` absent), `#66274` (needs `#64760` scalar block scales),
  `#74693` (multimodal encoder-cache stack absent); `#56148` multi-query
  split-K deferred.
- **`reshape_and_cache_kernel` audit — no-op verdict**: the live Pascal kernel
  (`csrc/cache_kernels.cu:142`) already uses one thread per 16-byte vector with
  a vectorized key store; measured on real sm_61: decode calls 2.3–4.0 µs GPU
  time (~32–36 µs host dispatch = generic torch overhead), prefill `T=4096`
  374.7 µs/call (0.03–0.09 % of a 4K prefill). `#74134` targets
  `reshape_and_cache_flash_kernel` (`csrc/cache_kernels.cu:202`), unused on
  Pascal; the real open upstream analogue is `#61417`.
- **Validation**: real sm_61 image `vllm-pascal:16-sm61-test`
  (`sha256:306cfbc4...`, vllm `0.1.dev14662+g1c8b32bc7`, torch
  `2.10.0+cu126`), rebuilt native key `sha256-3368ad19104ebada` (base
  `sha256-39ad81479a7374f5`); hiphop merged fast suite 125 passed / 4 skipped;
  real sm_61 attention 84 passed, `test_prefix_prefill.py` full file 89 passed
  / 128 skipped / 0 failed, `test_triton_unified_attention.py` 384 non-fp8 +
  42 new passed (fp8 cases fail with the explicit sm_61 guard as designed);
  MoE/V1 tests as listed in the report; Qwen3.6-35B-A3B TP=8 with the default
  `CUDA_PAGED_ATTN` backend (health 396 s, load 185.08 s, KV 0.87 GiB / 22,848
  tokens, peak 6,911 MiB, needle 7641 at 1,715/3,393/4,872 tokens, tool calls
  parse, prefix-cache hits correct, warm sky TTFT 1.392 s / decode 1.528
  tok/s). See
  [docs/pascal-attention-swa-backports.md](docs/pascal-attention-swa-backports.md).

## 5. Documentation index

The MkDocs documentation tree (`mkdocs.yaml`) has been removed from this fork;
`docs/` keeps the README logo assets and the #18, #15, #17, #16 and #19
reports. The remaining in-repo documentation is:

| Path | Covers |
|---|---|
| [README.md](README.md) | Overview; published GHCR release image quickstart and validated Qwen3.6-35B-A3B serving recipe, optional local build from source, Pascal notes |
| [docker/README.md](docker/README.md) | Supported Pascal Docker build recipe and release management: published GHCR release images and tag scheme, GHCR package visibility policy, licensing/third-party notices, release tagging procedure, release workflow (jobs, dry-run/draft, GitHub-hosted `ubuntu-24.04` runner, release-note labels/AI config), pinned base images, precompiled extension artifact, build/publish workflow, caching/parallelism timings, optional slim test target, smoke-run notes, #2 256K long-context QA note |
| [docs/pascal-offload-feasibility.md](docs/pascal-offload-feasibility.md) | #18 spike report: measured frankenrig baseline (PCIe Gen1 ×4 ~0.8 GB/s/GPU, UVA on sm_61, SATA storage), offloader audit and backports, resident-vs-UVA-vs-prefetch benchmark matrix and failures, storage-streaming no-go, go/no-go envelopes for #13/#19, known gaps |
| [docs/pascal-quantization-feasibility.md](docs/pascal-quantization-feasibility.md) | #15 report: capability gates and per-scheme floors, 8 upstream software-dequant/online-requant PRs (all inert on current sm_61 paths), Qwen4 FP8 / NemoChonk MXFP4 envelopes, prototype P1–P3, #15 implementation and real sm_61 validation (§2.6) |
| [docs/pascal-fla-gdn-feasibility.md](docs/pascal-fla-gdn-feasibility.md) | #17 report: FLA/GDN 48 KiB compile audit and guards, `#36242`/`#78248`/`#74616` backports, Qwen3.6-35B-A3B checkpoint/format analysis, canonical baseline, validated `TRITON_ATTN` serving recipe, `CUDA_PAGED_ATTN` hybrid-decode root-cause diagnosis (root cause fixed in #16), open items |
| [docs/pascal-attention-swa-backports.md](docs/pascal-attention-swa-backports.md) | #16 report: SWA fix in `CUDA_PAGED_ATTN` (routing, window semantics, bounded fallbacks), hybrid attention/Mamba KV write-stride fix, `reshape_and_cache` audit no-op verdict, ported/skipped/deferred upstream backport table, fork-added tests, real sm_61 validation (image `vllm-pascal:16-sm61-test`, default-backend Qwen3.6-35B-A3B TP=8) and residual risks |
| [docs/pascal-target-model-feasibility.md](docs/pascal-target-model-feasibility.md) | #19 spike report: static/offline feasibility for Qwen4-35B-A3B, NemoChonk-Nano-95B-A7B and Muse-Glimmer-1.5-30B — decision table, porting surface/dependencies, offline sm_61 kernel audits, footprint and projected throughput, recommended target order and blockers |

## 6. Build, test, lint and workflow

**Docker-first:** everything happens in Docker — build the project, run tests,
and run the vLLM engine inside containers. Do not install dependencies on the
host (no `venv`, no `pip`, no system libraries). The lint/test commands below
run inside the container; the Docker build commands run on the host.

**Docker build/test** (see [docker/README.md](docker/README.md) for defaults,
caching and smoke-run notes):

```bash
python3 docker/scripts/base_images.py build          # once / after pin or requirements change; local hash-tagged bases
python3 docker/scripts/precompiled_wheel.py build    # optional: keyed precompiled extension artifact (fast cold path)
docker/scripts/build_pascal.sh                       # auto: precompiled if built, else source compile
docker buildx bake -f docker/docker-bake.hcl pascal  # source compile via bake
docker build -f docker/Dockerfile.pascal -t vllm-pascal:5-sm61 .
docker build -f docker/Dockerfile.pascal --target test -t vllm-pascal:5-sm61-test .  # slim test image
```

- The recipe builds Pascal `sm_61` only (`TORCH_CUDA_ARCH_LIST=6.1+PTX`);
  `docker/Dockerfile` is a symlink to `Dockerfile.pascal`.
- The Docker recipe installs the PyTorch stack (`torch==2.10.0+cu126`,
  `torchvision==0.25.0`, `torchaudio==2.10.0`) from the cu126 wheel index while
  keeping the CUDA 12.9.1 toolkit for the `6.1+PTX` extension build. Use cu126
  wheels for Pascal: the `2.10.0+cu129` wheel only ships `sm_70+` kernels and
  fails on `sm_61` with `CUDA error: no kernel image is available for execution
  on the device`.
- Slow dependency layers live in pinned, hash-tagged base images built from
  `docker/Dockerfile.pascal-base` (`docker/scripts/base_images.py`); the
  application `Dockerfile.pascal` defaults `FROM` them (ghcr refs) and a local
  build of the bases is the offline fallback. The two base packages are private
  (the release image and the extension artifact are public); local builders
  pulling them need `docker login ghcr.io`. `wheel-precompiled` /
  `runtime-precompiled` inherit `RUNTIME_BASE_IMAGE` only and install a minimal
  Python build frontend, so Python-only releases never pull
  `BUILD_BASE_IMAGE`; that base is only used by the source-compile stages. The
  final runtime image no longer copies the multi-GB `/opt/venv` layer.
- The precompiled native-extension artifact is keyed by native inputs
  (`csrc/`, `cmake/`, `CMakeLists.txt`, `setup.py`, `6.1+PTX`, base tag);
  `docker/scripts/precompiled_wheel.py build|verify|publish` manages it under
  `docker/precompiled/<key>/` and as
  `ghcr.io/ggeorgovassilis/vllm-pascal-extension:<key>`. Source compile
  remains the fallback when no artifact exists. Publish helpers support
  ghcr pushes, but local workflow tests do not push to any external registry.
- The default image has no pytest; the optional `--target test` image is a slim
  target that adds only a pinned pytest subset.
- Smoke runs on the Ada test host must pass `attention_backend="TRITON_ATTN"`
  explicitly; on Pascal the default priority (`CUDA_PAGED_ATTN` →
  `TRITON_ATTN`) applies.

**Releases / GHCR** (details in
[docker/README.md](docker/README.md#published-release-images-ghcr) and
[docker/README.md](docker/README.md#release-workflow)):

- **Tag convention:** annotated SemVer 2.0 tags that are PEP 440-compatible,
  created on commits already merged into `main` and validated on real `sm_61`:
  stable `vMAJOR.MINOR.PATCH` (e.g. `v0.1.0`) and pre-release
  `vMAJOR.MINOR.PATCH-rc.N` (e.g. `v0.1.0-rc.1` → `vllm.__version__`
  `0.1.0rc1`). Pushing the tag does not trigger any workflow; after pushing it,
  start the release workflow manually. Never re-tag or force-push an existing
  stable tag; avoid non-PEP-440 suffixes such as `-pascal.1`.
- **Workflow:** `.github/workflows/release.yml` is manual-only via
  `workflow_dispatch` (`tag`, `dry_run`, `draft`); tag pushes do not trigger
  it. Run it with
  `gh workflow run release.yml --ref main -f tag=vX.Y.Z` (or in the Actions UI
  under **Release -> Run workflow**), optionally with `-f dry_run=true` or
  `-f draft=true`. Jobs: `validate`, `ensure-bases`, `ensure-extension`,
  `build-and-push-release` and `create-release`. `dry_run=true` validates,
  builds locally, smoke-checks `vllm.__version__` and third-party notices, and
  prints notes without pushing/creating a release, so the hash-keyed
  base/extension cache images must already exist in GHCR; `draft=true`
  creates/updates a draft Release. `build-and-push-release` does not pass
  `BUILD_BASE_IMAGE`; `runtime-precompiled` inherits `RUNTIME_BASE_IMAGE` and
  a minimal Python build frontend. The release image and extension packages
  are public while the two base packages are private (GitHub Actions accesses
  them with `GITHUB_TOKEN`).
- **GHCR release image:** `ghcr.io/ggeorgovassilis/vllm-pascal` (target
  `runtime-precompiled`, `linux/amd64`, `6.1+PTX`, `torch==2.10.0+cu126`, CUDA
  12.9.1, OCI labels, BuildKit provenance/SBOM). Stable releases publish
  `vX.Y.Z`, `vX.Y.Z-sm61`, floating `vX.Y`, `latest`, `sm61` and `sha-<short>`;
  pre-releases publish only `vX.Y.Z-rc.N`, `vX.Y.Z-rc.N-sm61` and `sha-<short>`
  and never move `latest`, `sm61` or the floating minor tag. The immutable
  digest is recorded in the GitHub Release.
- **Version stamping:** `SETUPTOOLS_SCM_PRETEND_VERSION` is set from the release
  tag for the release build so `vllm.__version__` matches the tag; the GPU-free
  smoke check fails the workflow on mismatch.
- **Build runner:** all jobs (`validate`, `ensure-bases`, `ensure-extension`,
  `build-and-push-release`, `create-release`) run on the stock `ubuntu-24.04`
  GitHub-hosted runner; `ensure-bases`/`ensure-extension`/`build-and-push-release`
  run a disk-reclaim step. The hash-keyed base images (`BASE_TAG`) and extension
  image (`NATIVE_KEY`) are large, published on first use and reused by
  Python-only releases; pre-seeding them is optional if the first build is too
  large for the standard runner: `base_images.py build --push` and
  `precompiled_wheel.py build --pull-bases` + `publish`. The stock runner caps
  the extension compile at `MAX_JOBS=2`, `NVCC_THREADS=1` because the
  Dockerfile default `MAX_JOBS=16` can exhaust 16 GB RAM.
- **Release notes:** `.github/scripts/generate_release_notes.py` combines a
  best-effort AI summary (placeholder fallback; optional `AI_SUMMARY_MODEL`
  default `openai/gpt-4o-mini`, `AI_SUMMARY_ENDPOINT`, `AI_SUMMARY_TOKEN`
  fallback `GITHUB_TOKEN` with `models: read`) with a deterministic changelog
  (GitHub-generated notes, merged PRs, closed issues, upstream backport refs,
  commits, `Artifact & Verification` block). `.github/release.yml` categories:
  `attention`/`kernels`, `quantization`/`offloading`, `models`/`recipes`,
  `bug`, `docker`/`build`/`ci`, `documentation`; unlabelled items fall to Other
  Changes and `ignore-for-release` is excluded.

**CI & build pipeline:**

- **Active GitHub Actions workflows** (cleaned up in #29; all inherited
  upstream-only bots and macOS/CPU workflows were removed):
    - `.github/workflows/pre-commit.yml`: manual-only via `workflow_dispatch`
      (no automatic `pull_request` or `push` triggers). Run it manually before
      tagging/releasing with `gh workflow run pre-commit.yml --ref main` (or
      locally `pre-commit run --all-files --hook-stage manual`). It runs
      `pre-commit run --all-files --hook-stage manual` on `ubuntu-latest` /
      Python 3.12 (`ruff` check/format, `typos`, `markdownlint`, `actionlint`,
      `shellcheck`, `mypy-3.12`, SPDX headers, forbidden imports, config/Docker
      checks).
    - `.github/workflows/release.yml`: manual-only via `workflow_dispatch`
      (`tag`, `dry_run`, `draft`) on `ubuntu-24.04` (`validate` →
      `ensure-bases` → `ensure-extension` → `build-and-push-release` →
      `create-release`).
- **Keep an eye on build failures:**
    - There is no automatic CI on branch pushes or PRs: `pre-commit.yml` and
      `release.yml` run only when dispatched manually. Check recent workflow
      runs (`gh run list --limit 10`) after triggering a manual pre-commit or
      release run, and inspect any failure immediately
      (`gh run view <run-id> --log-failed`).
    - Run the relevant local lint/format checks (`pre-commit`, `ruff`,
      `markdownlint`, `actionlint`, `mypy-3.12`) before pushing so the manual
      `pre-commit.yml` run stays green.
    - Never ignore red workflow checks or leave broken builds on `main`: fix
      failures introduced by your changes, and flag any unrelated CI regression
      to the maintainer.

**Lint/format**:

```bash
pre-commit install
pre-commit run -a
pre-commit run --all-files --hook-stage manual
pre-commit run --hook-stage manual markdownlint
pre-commit run --hook-stage manual mypy-3.12
```

**Tests**:

```bash
pytest tests/
pytest -s -v tests/test_logger.py
```

Fork-added tests:

- `tests/v1/logits_processors/test_no_repeat_ngram.py`
- `tests/v1/attention/test_pascal_sm61_guards.py` (48 KiB guards)
- `tests/v1/attention/test_pascal_long_context_attention.py` (#2 long-context routing/fallbacks)
- `tests/platforms/test_pascal_compile_backend.py` (#2 pre-Volta eager compile backend)
- `tests/model_executor/offloader/test_base.py`, `tests/model_executor/offloader/test_prefetch.py` (#18 offloader backports)
- `tests/utils_/test_torch_utils.py` (#18 custom-op annotation fixes)
- `tests/kernels/moe/test_moe.py::test_host_resident_weights_take_sorted_path` (#18 host-resident MoE sorted path)
- `tests/model_executor/test_pascal_quantization_gating.py` (#15 AWQ/compressed-tensors capability, routing and MoE gating)
- `tests/kernels/quantization/test_awq.py` (#15 additions: `#63590` dequantize parity test and sm_61 decode routing test)
- `tests/kernels/test_pascal_fla_sm61_guards.py` (#17 FLA/GDN sm_61 shared-memory guards)
- `tests/kernels/fla/test_gdn_autotune_prune.py` (#17 `#74616` autotune pruning)
- `tests/kernels/fla/test_chunk_gated_delta_rule.py` (#17 adapted `#78248` 3D-grid test)
- `tests/model_executor/test_qwen3_gdn_ba_proj_sharding.py` (#17 `#36242` `in_proj_ba` sharding)
- `tests/v1/attention/test_pascal_swa_attention.py` (#16 SWA routing, window semantics and bounded fallbacks)
- `tests/v1/attention/test_pascal_hybrid_kv_cache.py` (#16 hybrid block-major KV write-stride fix)
- `tests/models/language/generation/test_pascal_hybrid_gdn_decode.py` (#16 opt-in hybrid-GDN decode E2E; requires a real sm_61 GPU and env `VLLM_TEST_PASCAL_HYBRID_GDN_MODEL=/data/models/qwen3.5-0.8b`)
- `tests/quantization/test_moe_wna16.py` (#16 `#67413` checkpoint-excluded routed experts)

\#16 also extends: `tests/v1/attention/test_pascal_long_context_attention.py`,
`tests/kernels/attention/test_prefix_prefill.py`,
`tests/kernels/attention/test_triton_unified_attention.py`,
`tests/kernels/moe/{test_moe,test_moe_align_block_size,test_routing}.py`,
`tests/v1/attention/test_chunked_local_attention.py`,
`tests/v1/core/{test_output,test_scheduler}.py`,
`tests/v1/worker/test_gpu_model_runner.py`.

**Test-run tips (Docker test image):**

- The test image `vllm-pascal:5-sm61-test` exists on hiphop and frankenrig;
  build and run it as described in
  [docker/README.md](docker/README.md#optional-test-image) ("Optional test
  image").
- Kernel tests spend most of their wall time in Triton JIT compilation, and
  `docker run --rm` discards the container's Triton cache on exit. Mount a
  persistent cache, e.g.
  `-v "$HOME/.cache/triton:/triton-cache" -e TRITON_CACHE_DIR=/triton-cache`.
- The slim test image pins only `pytest==8.3.5` and `tblib==3.1.0` (no
  `pytest-xdist`). For large parametrized runs, shard pytest node IDs across
  parallel `docker run` workers (e.g. 4-8 shards, `OMP_NUM_THREADS=1` each,
  sharing the Triton cache); a single pytest process otherwise uses one core
  (~15 min for the ~1,000-case `tests/kernels/test_fla_layernorm_guard.py` on
  hiphop's 16 cores).
- Do not rerun the full `tests/kernels/test_fla_layernorm_guard.py` matrix after
  every edit; use it as a one-off sanity pass or a targeted `-k` subset. The
  fork Pascal guard tests (`tests/v1/attention/test_pascal_sm61_guards.py`,
  `tests/platforms/test_pascal_compile_backend.py`) are fast, pure Python and
  belong in the inner loop.
- Offline Triton compile sweeps are CPU-bound: fan out shape/config
  combinations across processes (process pool) and reuse the persistent Triton
  cache directory.
- Running test workers on `frankenrig`: pin each worker to one GPU
  (`docker run --gpus '"device=N"'`), run one worker per GPU across 0–7 with
  `OMP_NUM_THREADS=1`, and share the persistent Triton cache. The host has
  only 4 logical CPUs, so cap total concurrent workers (e.g. 4–8) and
  coordinate GPU slices when several agents run at once.
- Host routing: run fast static/guard tests and generic Triton kernel tests on
  `hiphop` (Ada RTX 4060; not real Pascal validation); run real sm_61 kernel
  correctness and E2E validation on `frankenrig` via SSH (see the frankenrig
  facts in §2 and the validated README/Docker recipes).

**Benchmark**: `vllm bench serve --backend vllm --model <model> --dataset-name
sharegpt --dataset-path <path> ...` (subcommands: latency, serve, throughput,
sweep, startup, mm-processor). Before running benchmarks on `frankenrig`, verify
that the agreed **120W** `nvidia-smi` power-cap baseline is active on the
P104-100 GPUs (see §2).

**Editing rules**:

- Python-only changes are reflected immediately by the editable install.
- C++/CUDA changes (`csrc/`, `CMakeLists.txt`, `setup.py`) need a rebuild or the
  incremental CMake workflow.
- setuptools-scm generates `vllm/_version.py` (gitignored); falls back to `"dev"`.
- Pascal changes need validation on real sm_61 hardware (state model + flags).

**Cleanup & housekeeping:**

- Clean up after yourself on both `hiphop` and `frankenrig` before finishing a
  task:
    - Remove temporary directories, scratch files, one-off repro/helper
      scripts, logs, and ad-hoc test artifacts both inside the repo and under
      `/tmp` or host scratch paths.
    - Stop and remove temporary Docker containers (`docker rm -f`), and delete
      dev, throwaway, or ticket-scoped Docker images (`docker rmi`) once
      validation is complete. Keep canonical shared images
      (`vllm-pascal:5-sm61`, `vllm-pascal:5-sm61-test`, pinned
      `build-base`/`runtime-base`) and persistent caches (`$HOME/.cache/triton`,
      BuildKit cache) intact unless explicitly asked to prune them.
    - Remove temporary git worktrees (`git worktree remove`) and delete merged
      local/remote ticket branches per `.github/copilot-instructions.md`.
    - Verify `git status` is clean before pushing or handing off a branch.

## 7. Pascal notes

The validated worked examples are the README's Docker recipes:
[Quickstart](README.md#quickstart),
[Build from source (optional)](README.md#build-from-source-optional),
and [Run Qwen3.6-35B-A3B on 8x P104-100](README.md#run-qwen36-35b-a3b).
The P40 is one documented Pascal GPU — check the actual GPU in the live
environment rather than assuming a P40.

**Hardware constraints:**

- 48 KiB shared-memory-per-block limit for Triton kernels.
- No tensor cores, no native BF16 — use `--dtype half` for BF16 checkpoints.
- No FP8 (needs CC >= 8.9).
- No FlashAttention/FlashInfer/FlashMLA/QuTLASS/vllm-flash-attn fast paths.
- V1 attention fallback on CC < 8.0: `CUDA_PAGED_ATTN` → `TRITON_ATTN` (non-MLA), `TRITON_MLA` (MLA).

**Long-context and compile backend (#2):**

- Pre-Volta CUDA uses the torch `eager` compile backend
  (`CudaPlatformBase._supports_inductor()`); `--enforce-eager` remains part of
  the validated recipes, and TP > 1 starts on sm_61 with the #2 fix.
- Long-context attention is memory-bounded: the default `CUDA_PAGED_ATTN` path
  uses the 8-warp sm_61-tiled Triton prefix-prefill kernel (head 128 fp16:
  `BLOCK_M=64`, `BLOCK_N=32`, 49,152 B shared) with bounded tiled
  online-softmax torch fallbacks. Chunked prefill and prefix caching stay
  enabled by default in V1; 256K serves with flat GPU memory.
- Prefill on 8x P104-100 is slow: 4K ~34 s, 16K ~75 s, 128K ~19 min, 261K
  ~66 min; speed tuning is separate work.

**RAM offloading (#18):**

- On 8x P104-100 the measured link is PCIe Gen1 ×4: ~0.8 GB/s per GPU pinned
  (~5 GB/s aggregate across 8 GPUs; pageable much lower). RAM offload is a
  capacity feature, not a speed feature: decode costs ≈1.1–1.2 s per GiB of
  offloaded read per token at TP=1 (~0.15–0.25 s per GiB of total traffic at
  TP=8 pinned).
- UVA works on sm_61 (`UnifiedAddressing=1`); selective UVA expert offload is
  the only tolerable MoE path (3.7× faster than prefetching all experts in the
  #18 granite run), while prefetch is the better dense prefill path but still
  PCIe-bound. Prefetch roughly doubles pinned host memory (~2×) and its
  `StaticBufferPool` is not reflected in `Available KV cache memory`; keep
  pinned offload ≤~25 GB on the 62 GiB host and lower util/`--max-num-seqs`
  when tight.
- Storage streaming is a no-go on the SATA-only frankenrig (~0.52 GB/s
  sequential, 18–29 MB/s random 4K QD1, no NVMe) for both general
  `mode="disk"` and upstream PLE `disk_offload`; revisit on NVMe + a model that
  exceeds RAM.
- Images built before the #2 merge (e.g. `bf7289df1`) predate the #2
  eager-compile fixes; rebuild `vllm-pascal:5-sm61` from `main` before use
  (the frankenrig `vllm-pascal:5-sm61` tag was rebuilt from merged `main` at
  `34e79bd7f` on 2027-01-02: image `2f4c9d849386`, vllm
  `0.1.dev14666+g34e79bd7f.d20270102`, native key
  `sha256-3368ad19104ebada`).
- Measured tables, model-by-model go/no-go envelopes (#13/#19) and gaps:
  [docs/pascal-offload-feasibility.md](docs/pascal-offload-feasibility.md).

**Quantization (#15):**

- On `main` (merged at `5cd0561c4`), AWQ dense
  (config floor 60) works on sm_61 via `ops.awq_dequantize + torch.matmul` for
  CC < 7.5 decode batches; the CUDA part is the `#63590` 16-byte `uint4` store
  plus a `dequantize.cuh` guard lowered to `__CUDA_ARCH__ < 530` (the Turing+
  GEMM kernel keeps its `< 750` guard). Compressed-tensors WNA16 dense runs via
  `ExllamaLinearKernel` (config floor 60 with per-scheme minima on dense and
  MoE). `--dtype half` is required for both.
- Validated on real frankenrig sm_61 (2027-01-01): AWQ dense
  `Qwen/Qwen2.5-0.5B-Instruct-AWQ` and compressed-tensors WNA16 dense
  `nm-testing/tinyllama-oneshot-w4a16-group128-v2` e2e at TP=1 with
  `--dtype half --enforce-eager --max-model-len 512
  --gpu-memory-utilization 0.75`. AWQ load 37.86 s, generate 0.68 s for 8
  greedy tokens; WNA16 load 179.58 s (Exllama warmup alone 143.86 s), generate
  5.30 s for 8 greedy tokens. Exllama WNA16 warmup is slow on P104-100 but
  functional.
- AWQ-backed MoE is explicitly rejected below CC 75 with a clear `ValueError`;
  GPTQ-backed `moe_wna16` remains 60. Compressed-tensors WNA16 MoE selection
  picks the non-Marlin `CompressedTensorsWNA16MoEMethod` on sm_61, but its E2E
  path is **unverified** (no small compressed-tensors W4A16 MoE checkpoint fits
  one 8 GB P104-100; candidates are 8.3–16.7 GB and need TP >= 2).
  FP8/NVFP4/INT8-W8A8/W4A8-FP8 compressed-tensors schemes remain gated.
- Hardware limits are unchanged: no FP8/FP4 tensor cores, no native BF16,
  48 KiB shared-memory limit per block. Detailed report and validation
  evidence: [docs/pascal-quantization-feasibility.md](docs/pascal-quantization-feasibility.md).

**FLA/GDN and Qwen3.6-35B-A3B (#17):**

- The FLA/GDN sm_61 compile audit (2,532 rows) found one 48 KiB violation:
  `chunk_scaled_dot_kkt` BK=128 in fp32 mode (65,536 B). The #17 commits add
  `PRE_AMPERE_MAX_SHARED_MEMORY_BYTES = 49152` + `is_pre_ampere_cuda()` in
  `fla/ops/utils.py` and a pre-Ampere `early_config_prune` keeping BK=32/64
  (post-cap max 32,768 B; CC >= 8.0 unchanged). All other audited FLA kernels
  fit (`chunk_o`/KDA `chunk_gla_fwd_kernel_o` at the 49,152 B limit;
  `chunk_delta_h`/`wy_fast` 32,768 B; `solve_tril` ≤10,240 B; `cumsum`
  24,576 B; `fused_recurrent` 256 B). Low-warp configs still spill to local
  memory.
- Merged into `main` at merge commit `a220b20cf` (branch `17-pascal-fla-gdn`,
  commits `37afbfc76`..`19a7114c7`: code `37afbfc76`, `368c453aa`, merge of
  `main` at `001d1b67f`, report/docs `1c6e47953`, test nit-fix `19a7114c7`).
  The branch backports adapted `#36242` (Qwen3-Next `in_proj_ba` sharding;
  Qwen3.5 override), `#78248` (`chunk_delta_h` 3D grid) and `#74616`
  (`chunk_delta_h`/`chunk_o` autotune pruning), and adds the four #17 tests
  listed in §6.
- **Qwen3.6-35B-A3B recipe** (real sm_61, 8× P104-100, 2027-01-01): GPTQ-Int4
  `palmfuture/Qwen3.6-35B-A3B-GPTQ-Int4` (only routed MoE experts int4;
  everything else BF16 loaded fp16), TP=8, `--dtype half --enforce-eager
  --max-model-len 8192 --gpu-memory-utilization 0.75 --language-model-only`,
  tool parser `qwen3_coder`, reasoning parser `qwen3`, and prefix caching
  `--enable-prefix-caching --mamba-cache-mode align` (the default
  `CUDA_PAGED_ATTN` backend works as of the #16 fix below; the #17
  measurements used `--attention-backend TRITON_ATTN`, which remains a valid
  alternative). Exact command and
  measurements: [README](README.md#run-qwen36-35b-a3b) and
  [docs/pascal-fla-gdn-feasibility.md](docs/pascal-fla-gdn-feasibility.md).
    - Measured on the branch test image `vllm-pascal:17-sm61-test`
      (`0.1.dev14646+g368c453aa`): health 395 s, model load 186.2 s, KV 0.87 GiB
      / 22,848 tokens, block 272, peak 6,909 MiB of 8,192 MiB per GPU, warm
      sky TTFT 1.333 s / decode 1.625 tok/s, needle 1,715/3,393/4,872 tokens
      all `7641`, tool calls parse (`finish_reason=tool_calls`), reasoning
      separated (`message.reasoning`/`message.content`), prefix-cache hits
      return correct answers.
    - **Caveat (pre-existing on `main`, fixed in #16)**: the default
      `CUDA_PAGED_ATTN` decode path on sm_61 was wrong for Qwen3.5-family hybrid
      GDN models (tool calls not parsed, wrong needle answers, token-0 loops,
      corrupt cached-prefix reuse); exonerated #17 changes (canonical and branch
      images byte-identical on 18/18 controls), GPTQ/MoE, TP=8, prefix
      caching/chunked prefill and the checkpoint. Root cause isolated and fixed
      in #16 (hybrid block-major KV write stride). Re-validated on real sm_61
      with the default `CUDA_PAGED_ATTN` backend: Qwen3.6-35B-A3B TP=8 (health
      396 s, load 185.08 s, KV 0.87 GiB / 22,848 tokens, peak 6,911 MiB,
      needle 7641 at 1,715/3,393/4,872 tokens, tool calls parse, prefix-cache
      hits correct, warm sky TTFT 1.392 s / decode 1.528 tok/s) and
      Qwen3.5-0.8B; `TRITON_ATTN` remains a working alternative.
    - Only GPTQ-Int4 is viable on sm_61/TP=8: AWQ-MoE is rejected below CC 75
      (#15), compressed-tensors W4A16 MoE computes 0 w2 groups at TP=8
      (`64 // 128 = 0`), GGUF is unsupported, and full BF16/FP16 (~72 GB) does
      not fit disk/VRAM (RAM expert offload untested).
    - Cold Triton compile is slow: set `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=2400`
      and mount a persistent `TRITON_CACHE_DIR` (first warm-up request ~450 s);
      `--mamba-cache-mode all` is rejected (use `align`, which logs an
      "experimental" warning).

**Attention, SWA and verified backports (#16):**

- Merged into `main` at merge commit `34e79bd7f` (branch
  `16-pascal-attention-swa-backports`, commits `aeb58aae7`..`49ab1ab56`); see
  [docs/pascal-attention-swa-backports.md](docs/pascal-attention-swa-backports.md).
- **SWA routing and window semantics**: sliding-window layers on
  `CUDA_PAGED_ATTN` are memory-bounded and window-correct. The unreachable
  `_run_sdpa_sliding_window_prefill` path (dense `(seq_len, seq_len)` O(N²)
  mask) and its dead `elif` are removed; SWA layers route through
  `chunked_prefill_paged_decode` — prefill/extend uses
  `prefix_prefill.context_attention_fwd` (sm_61-tiled Triton kernel within
  48 KiB, else the bounded tiled online-softmax torch fallback), decode uses
  the Triton 2D paged-attention kernel with `SLIDING_WINDOW` (or the bounded
  key-tiled torch fallback above 48 KiB); the custom CUDA paged-attention
  kernels have no SWA masking and stay disabled for SWA.
  `_paged_sliding_window()` passes `window_left + 1` (window size `w`), fixing
  the `window=1` → 0 (unmasked) off-by-one.
- **Hybrid attention/Mamba KV write stride**: hybrid models flip the attention
  KV cache block-major (2× block stride); `ops.reshape_and_cache` ignored
  tensor strides, causing the #17 hybrid-GDN decode defect.
  `do_kv_cache_update` now writes via the stride-aware
  `triton_reshape_and_cache_flash` (same fp8 view handling as
  `TritonAttentionImpl`), fixing the default `CUDA_PAGED_ATTN` for
  Qwen3.5-family hybrid GDN models on sm_61. A native stride-aware
  `reshape_and_cache` is a perf follow-up.
- **Backports**: ported `#54194`/`#63867`/`#48257` (prefix_prefill),
  `#73874`/`#56148` hardening subset/`#61646` (TRITON_ATTN),
  `#67413`/`#57167`/`#78579`/`#75084` (MoE/V1); skipped `#69321`, `#68521`,
  `#69170`, `#74134`, `#75415`, `#76220`, `#66274`, `#74693`; `#56148`
  multi-query split-K deferred. 48 KiB guard coverage preserved.
- **`reshape_and_cache` audit**: no-op verdict — live kernel
  (`csrc/cache_kernels.cu:142`) already uses one thread per 16-byte vector with
  a vectorized key store; measured 2.3–4.0 µs GPU (~32–36 µs host dispatch)
  per decode call and 374.7 µs/call at prefill `T=4096`; `#74134` targets the
  dead `reshape_and_cache_flash_kernel` (`:202`), the real open analogue is
  `#61417`.
- **Validation**: real sm_61 image `vllm-pascal:16-sm61-test`
  (`sha256:306cfbc4...`, vllm `0.1.dev14662+g1c8b32bc7`, torch
  `2.10.0+cu126`), rebuilt native key `sha256-3368ad19104ebada` (csrc 1-line
  `TORCH_CHECK` for `#57167`; base `sha256-39ad81479a7374f5`); hiphop fast
  suite 125 passed / 4 skipped; real sm_61 attention 84 passed,
  `test_prefix_prefill.py` 89 passed / 128 skipped / 0 failed,
  `test_triton_unified_attention.py` 384 non-fp8 + 42 new passed (fp8 cases
  fail with the explicit sm_61 guard as designed); MoE/V1
  `test_moe_align_block_size_rejects_noncontiguous_topk_ids` 1 passed (rebuilt
  extension), moe 9 passed, routing reject 1 passed, `test_moe_wna16.py` +
  gating 47 passed, `test_output.py` 4 passed, `test_scheduler.py` 92 passed /
  1 skipped (PP=2 needs 2 GPUs; passed with 2), prefix-caching subset
  49 passed, `test_gpu_model_runner.py` 22 passed / 2 failed pre-existing
  FlashInfer-hardcoded (fail identically on base); hybrid GDN opt-in E2E
  1 passed in 195.72 s (fixed logprob error ≤0.0005 vs pre-fix 4.23 and
  0.21–1.65); Qwen3.6-35B-A3B TP=8 with the default `CUDA_PAGED_ATTN` backend
  (health 396 s, load 185.08 s, KV 0.87 GiB / 22,848 tokens, peak 6,911 MiB,
  needle 7641, tool calls parse, prefix-cache hits correct, warm sky
  TTFT 1.392 s / decode 1.528 tok/s).
- **Canonical images rebuilt from merged `main`** (2027-01-02; native key
  unchanged `sha256-3368ad19104ebada`, base `sha256-39ad81479a7374f5`):
  `vllm-pascal:5-sm61` → image `2f4c9d849386`
  (`sha256:2f4c9d849386505fe5441cbe61251ff52846e3d34aecb369d92e9e1beb721786`),
  vllm `0.1.dev14666+g34e79bd7f.d20270102`, torch `2.10.0+cu126`, runtime
  build 60.25 s, source parity verified for the #16 files, GPU smoke OK on
  P104 (CC 6.1); `vllm-pascal:5-sm61-test` → image `fda8b33ad9ee`
  (`sha256:fda8b33ad9ee9b2be96d926f297ba835ef7a2dc17df9b80ec430d7375a7d7260`),
  same vllm version, 21 passed in 14.60 s
  (`test_moe_align_block_size_rejects_noncontiguous_topk_ids` +
  `test_pascal_swa_attention.py`). The branch validation image
  `vllm-pascal:16-sm61-test` (`306cfbc4...`) is kept as-is; branch
  `16-pascal-attention-swa-backports` still exists (tip `49ab1ab56`, pushed)
  and the 4 helper port worktrees/branches were pruned.
- **Qwen2.5 SWA caveat**: `Qwen/Qwen2.5-0.5B-Instruct`'s HF config has
  `use_sliding_window: false` (so `sliding_window=None`); the SWA path was
  exercised E2E via `hf_overrides={"sliding_window": 512, "use_sliding_window":
  true}` (all 1,032 `chunked_prefill_paged_decode` and 192
  `context_attention_fwd` calls got `sliding_window=512`, Triton 2D decode
  `SLIDING_WINDOW=512`, 0 torch decode fallbacks, token ids identical to
  `TRITON_ATTN` on all 4 prompts).
- **Residuals**: `rocm_attn.py` inherits the same sliding-window off-by-one
  and may share a latent stride issue for pow2 blocks on ROCm (out of scope);
  ALiBi+SWA prefill on Pascal remains a pre-existing limitation
  (`_fwd_kernel_alibi` ignores `sliding_window`; the Pascal ALiBi fallback
  passes 0); `#56148` multi-query split-K deferred; `#48257` LoopCoder E2E not
  run; greedy thinking-mode Qwen3.6 tool call hit `max_tokens=400` (length
  anomaly, not correctness); optional native stride-aware
  `reshape_and_cache` perf follow-up.

**Target model feasibility (#19):**

- Report: [docs/pascal-target-model-feasibility.md](docs/pascal-target-model-feasibility.md).
  Static/offline evidence only (no model ported and no new hardware runs;
  measured constants come from #18/#17/#16); upstream snapshots are late-2026
  against the fork's frozen ~March-2026 base.
- **None of the three targets is ready to port today.** Recommended order:
  **Muse-Glimmer-1.5-30B** first (smallest port ~3.0–3.1k LOC, no new kernels,
  SWA path already fixed in #16; needs a transformers vendor-vs-lift decision
  and a W4A16 TP=8 measurement), **Qwen4-35B-A3B** second (gated on #15 P1
  block-FP8→FP16, QSA FP16 adaptation and the PLE runner/model-state path),
  **NemoChonk-Nano-95B-A7B** last (three decoupled spikes first; narrow 8–12 GB
  UVA expert offload, projected ≤~0.5 tok/s). Qwen3.6-35B-A3B (measured
  1.528 tok/s TP=8) remains the validated baseline.
- Key blockers: `transformers` pin `<5` vs Qwen4 ≥5.16.1/≥5.18 and
  Muse-Glimmer ≥5.15; no FP8 on sm_61 (Qwen4 QSA hard-BF16, NemoChonk FP8
  `e4m3fn` kernels, DeepGEMM-only DSA indexer, `amd-quark` MXFP4 dequant);
  Qwen4 QSA prefill tile 98,304 B > 48 KiB and PLE 20.48 GB pinned host;
  NemoChonk 63.28 GB checkpoint needing 8–12 GB narrow offload.

**Build/run gotchas:**

- gcc-12 required — Ubuntu 24.04's GCC 13 is rejected by nvcc 12.2; set `CC`/`CXX`/`CMAKE_ARGS`.
- Two CUDA versions — the README manual P40 path uses torch runtime 12.1 vs build toolkit 12.2 (keep `CUDA_HOME` on 12.2); the Docker recipe uses `torch 2.10.0+cu126` wheels with the CUDA 12.9.1 toolkit.
- `TORCH_CUDA_ARCH_LIST="6.1"` triggers the Pascal build path (skips vllm-flash-attn and FA2/FA3/FA4).
- Torch pin mismatch — `pyproject.toml` pins `torch==2.10.0`; the Docker recipe provides `2.10.0+cu126` (Pascal-capable), while the README manual P40 path validates `2.5.1+cu121`; install torch first with `--no-build-isolation`.
- PyTorch wheel index on sm_61 — do not use `.../whl/cu129` wheels (torch 2.10.0+cu129 ships `sm_70+` only; `torch.ones(8, device="cuda")` fails with `no kernel image is available`). The cu126 wheel's arch list includes `sm_60`/`sm_61`; `docker/Dockerfile.pascal-base` pins the cu126 index for both base images.
- No upstream Pascal prebuilt wheels (upstream requires CC 7.0+); this fork
  builds its own precompiled extension artifact via
  `docker/scripts/precompiled_wheel.py` (local/registry, keyed to native
  inputs).
- No release tags exist in a fresh clone until tagged; until a release tag
  exists `tools/check_repo.sh` fails (`git describe --tags`). Fetch tags
  (`git fetch --tags`) or set `VLLM_VERSION_OVERRIDE` /
  `SETUPTOOLS_SCM_PRETEND_VERSION`. Release tags are annotated SemVer
  `vX.Y.Z` / `vX.Y.Z-rc.N` (see
  [docker/README.md](docker/README.md#release-tagging-procedure)).
- Two dev hosts (see §2 Development platforms): `hiphop` (RTX 4060, targets sm_6.1) and `frankenrig` (8x P104-100, Pascal, real sm_61 validation target). Verify which host you're on before assuming GPU/Pascal.

**Known issues** (filed 2026-12-26, label `bug`):

- [#1](https://github.com/ggeorgovassilis/vllm-pascal/issues/1) sm_61: Triton
  prefix-prefill kernel exceeds 48 KiB shared memory, crashing prefix caching and
  chunked prefill — **closed/Done**; fixed on `main` (guards covered by
  `tests/v1/attention/test_pascal_sm61_guards.py`).
- [#2](https://github.com/ggeorgovassilis/vllm-pascal/issues/2) sm_61: 256K
  context (`max_model_len=262144`) cannot start on 8x P104-100 — V0 profile_run
  OOM with chunked prefill disabled — **closed/Done**; fixed on `main` (code
  `553ffa3f0`, docs from `45a70869f`). Startup, 297,008-token KV cache
  (1.13x concurrency),
  261K-token serving, prefix caching/chunked prefill and `TRITON_ATTN`
  regressions all validated on real sm_61; see the #2 note in
  [docker/README.md](docker/README.md).

Both were originally filed against the old `ghcr.io/sasha0552/vllm:v0.9.0` image
(V0 engine + XFormers), **not** the V1-only tree at `main`. #1 is resolved in
`main`; #2 was re-validated against V1 and is now resolved/merged in `main`.
