# AGENTS.md — vLLM Pascal fork onboarding map

Onboarding map for agents starting fresh on this repository: what this fork
is, how to build/run it on Pascal, where code lives, what the fork changed, and
which docs to read. Verified against HEAD `36e14f2c1`.

## 1. Identity and provenance

| Item | Value |
|---|---|
| Checkout | `/home/george/workspace/vllm-pascal`, branch `main` |
| `origin` | <https://github.com/ggeorgovassilis/vllm-pascal> |
| Parent fork | <https://github.com/uaysk/vllm-pascal> |
| Upstream | <https://github.com/vllm-project/vllm> |
| HEAD | `36e14f2c1` "Add MinerU P40 support and docs" |
| Fork base | `5d6aae457` (2026-03-07), upstream vLLM through March 2026 |
| Tags | none in this clone (`git describe --tags` fails) |

Fork-of-a-fork: five commits by `uaysk` sit on upstream `5d6aae457`:

| Commit | Date | Subject |
|---|---|---|
| `148ea5381` | 2026-03-08 | Add Tesla P40 support and Qwen3 ASR runtime fixes |
| `e82f25c05` | 2026-03-10 | Add Voxtral Mini 4B Realtime support for Pascal/P40 |
| `6d723fbad` | 2026-03-10 | Fix bf16 packing for CUDA 12.2 builds |
| `42f8df7f9` | 2026-03-10 | Document Voxtral realtime support on P40 |
| `36e14f2c1` | 2026-03-13 | Add MinerU P40 support and docs |

```bash
git log --oneline --author=uaysk
git log --oneline 5d6aae457..HEAD
git diff --stat 5d6aae457..HEAD
```

README's P40 section says to clone `uaysk/vllm-pascal.git`, while `origin` here
is `ggeorgovassilis/vllm-pascal` (GitHub parent: `uaysk/vllm-pascal`). Same
lineage; use the remote matching where you push.

Open issues on this repo (label `bug`, created 2026-12-26):

| Issue | Title | State |
|---|---|---|
| [#1](https://github.com/ggeorgovassilis/vllm-pascal/issues/1) | sm_61: Triton prefix-prefill kernel exceeds 48 KiB shared memory, crashing prefix caching and chunked prefill | OPEN |
| [#2](https://github.com/ggeorgovassilis/vllm-pascal/issues/2) | sm_61: 256K context (max_model_len=262144) cannot start on 8x P104-100: V0 profile_run OOM with chunked prefill disabled | OPEN |

**Both issues were filed against the old `ghcr.io/sasha0552/vllm:v0.9.0` image**
(vLLM 0.9.0, torch 2.7.0+cu126, **V0 engine + XFormers**, host `frankenrig`,
8x P104-100 8 GB) — not this HEAD. This tree ships only the V1 engine
(`vllm/engine/llm_engine.py` aliases `vllm.v1.engine.llm_engine.LLMEngine`;
`vllm/engine/async_llm_engine.py` aliases `vllm.v1.engine.async_llm.AsyncLLM`)
with Pascal V1 attention fallbacks. Old-image V0/XFormers behavior and its
"V1 unavailable below CC 8.0" message do not describe HEAD; don't assume the
issues are fixed here without sm_61 testing.

## 2. Quick start on Pascal (Tesla P40 / sm_61)

Validated environment (full steps in
[README](README.md#tesla-p40-build-and-run)): Ubuntu 24.04 x86_64, Tesla P40
`sm_61`, Python 3.12.3, venv `.venv-p40`, torch `2.5.1+cu121`, CUDA 12.2 build
toolkit at `/usr/local/cuda-12.2`, `gcc-12`/`g++-12`. Validated models:
`Qwen/Qwen3-ASR-1.7B`, `mistralai/Voxtral-Mini-4B-Realtime-2602`,
`opendatalab/MinerU2.5-2509-1.2B`.

### Build and install

```bash
sudo apt install -y python3.12-venv gcc-12 g++-12 cmake ninja-build
python3.12 -m venv .venv-p40 && source .venv-p40/bin/activate
python -m pip install --upgrade pip
python -m pip install "setuptools>=77,<81" wheel packaging cmake ninja \
  jinja2 regex protobuf
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
export CUDA_HOME=/usr/local/cuda-12.2
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CC=/usr/bin/gcc-12
export CXX=/usr/bin/g++-12
export CMAKE_ARGS="-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12"
export VLLM_TARGET_DEVICE=cuda
export TORCH_CUDA_ARCH_LIST="6.1"
export MAX_JOBS=1   # optional; reduces parallel build pressure
python -m pip install -e . --no-build-isolation
python -m pip install librosa soundfile pillow "mineru-vl-utils[vllm]"
```

Check capability `(6, 1)`:
`python -c "import torch; print(torch.cuda.get_device_capability(0))"`.

### Serve on P40 (validated flag sets; full commands in README §§9-11)

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
vllm serve Qwen/Qwen3-ASR-1.7B --host 0.0.0.0 --port 8010 \
  --served-model-name qwen3-asr-rt \
  --hf-overrides '{"architectures":["Qwen3ASRRealtimeGeneration"]}' \
  --max-model-len 4096 --max-num-seqs 1 --gpu-memory-utilization 0.85 \
  --limit-mm-per-prompt '{"audio":1}' --enforce-eager --disable-log-stats \
  --no-enable-prefix-caching --no-enable-chunked-prefill --no-async-scheduling
vllm serve opendatalab/MinerU2.5-2509-1.2B --host 0.0.0.0 --port 8011 \
  --served-model-name mineru25-p40 --dtype half --max-model-len 4096 \
  --limit-mm-per-prompt '{"image":1}' --gpu-memory-utilization 0.85 \
  --enforce-eager --max-num-seqs 1 --disable-log-stats \
  --no-enable-prefix-caching --no-enable-chunked-prefill --no-async-scheduling
vllm serve mistralai/Voxtral-Mini-4B-Realtime-2602 --host 0.0.0.0 --port 8012 \
  --served-model-name voxtral-mini-rt --enforce-eager \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --max-model-len 4096 --max-num-seqs 1 --gpu-memory-utilization 0.85 \
  --disable-log-stats --no-enable-prefix-caching --no-enable-chunked-prefill \
  --no-async-scheduling
```

Smoke test: `curl` `/health` and `/v1/models` on ports 8010, 8011, 8012.

### Gotchas

- **gcc-12 required:** nvcc 12.2 rejects Ubuntu 24.04's GCC 13
  (`unsupported GNU version`); set `CC`, `CXX`, and `CMAKE_ARGS` accordingly.
- **Two CUDA versions:** torch runtime is 12.1, build toolkit is 12.2; keep
  `CUDA_HOME` on the 12.2 toolkit for builds.
- **Torch pin mismatch (unresolved):** `pyproject.toml` and
  `requirements/build.txt` pin `torch == 2.10.0`, while README validates
  `torch 2.5.1+cu121`. `--no-build-isolation` keeps the installed torch, which
  is why README installs it first. The fork has torch-compat shims (section 4),
  but which torch versions are supported is not documented. Follow README and
  re-validate before changing torch.
- **Arch selection:** `TORCH_CUDA_ARCH_LIST="6.1"` triggers
  `_targets_pascal_cuda()` in `setup.py` (also checks `CMAKE_ARGS` and detected
  CC major 6), skipping `vllm-flash-attn` and FA2/FA3/FA4 extensions.
  `CMakeLists.txt` adds `6.0;6.1;6.2` and skips FlashMLA/QuTLASS/
  vllm-flash-attn external projects for Pascal archs.
- **No Pascal prebuilt-wheel path:** upstream
  [gpu.cuda.inc.md](docs/getting_started/installation/gpu.cuda.inc.md) says
  prebuilt binaries require CC 7.0+ and compile with CUDA 12.8/12.9. P40 uses
  the README source-build path.
- **No git tags:** `tools/check_repo.sh` requires a clean tree **and**
  `git describe --tags`; this clone fails the tag check. Versioning is via
  setuptools-scm (`vllm/_version.py`, gitignored); `VLLM_VERSION_OVERRIDE`
  overrides it at build time (`setup.py:get_vllm_version`).
- **Workspace check:** at time of writing this container has no GPU
  (`nvidia-smi` missing) and Python 3.13.5, while README validation used Python
  3.12.3 on a P40. Verify the live environment before assuming GPU/Python.

## 3. Repository map

Top level:

| Path | Purpose |
|---|---|
| `vllm/` | Python package (engine, models, entrypoints, platforms, config, attention, sampling) |
| `csrc/` | C++/CUDA kernels and bindings: `attention/` (paged attention v1/v2, dtype headers), `moe/`, `quantization/`, `mamba/`, `cpu/`, `sparse/`, `rocm/`, `cumem_allocator.cpp`, `type_convert.cuh`, `cuda_vec_utils.cuh`, `torch_bindings.cpp` |
| `CMakeLists.txt`, `cmake/` | Native-extension build; `cmake/external_projects/` for FlashMLA, QuTLASS, vllm-flash-attn (skipped on Pascal) |
| `setup.py`, `pyproject.toml`, `requirements/` | Packaging and dependency files (`common.txt`, `cuda.txt`, `build.txt`, `test.in`/`test.txt`, …) |
| `tests/` | pytest suite by area (`tests/v1/`, `tests/kernels/`, `tests/models/`, `tests/entrypoints/`, …) |
| `benchmarks/` | Standalone benchmark scripts; `vllm bench` CLI is in `vllm/entrypoints/cli/benchmark/` |
| `examples/` | `offline_inference/`, `online_serving/` (incl. realtime clients), `pooling/`, `others/`, chat templates |
| `docs/` | MkDocs sources (`mkdocs.yaml` at root) |
| `tools/` | `check_repo.sh`, `pre_commit/` helpers, `generate_cmake_presets.py`, profiler |
| `scripts/` | Utility scripts (`autotune_helion_kernels.py`) |
| `docker/` | Dockerfiles, `versions.json` |
| `.github/`, `.buildkite/` | CI configuration |
| `.pre-commit-config.yaml`, `.markdownlint.yaml`, `.clang-format` | Lint/format config |

Inside `vllm/`:

| Path | Purpose |
|---|---|
| `entrypoints/` | `llm.py` (`LLM`), `cli/` (`vllm serve`, `bench`, `run-batch`, `launch`, `collect-env`, `chat`, `complete`), `openai/` (API server incl. `realtime/`, `speech_to_text/`, chat/completions/responses), `serve/` (feature routers) |
| `v1/` | V1 engine: `engine/`, `worker/` (`gpu_model_runner.py`), `attention/` (`backend.py`, `selector.py`, `backends/`, `ops/`), `sample/` (`logits_processor/`, `ops/`), `core/` (KV cache, scheduler), `executor/`, `spec_decode/`, `structured_output/`, `metrics/` |
| `model_executor/` | `models/` (one module per architecture; `registry.py` maps HF architectures), `layers/` (attention, `quantization/`, `fused_moe/`, `rotary_embedding/`, layernorm, linear, `logits_processor.py`), `model_loader/`, `kernels/`, `warmup/` |
| `platforms/` | Hardware abstraction (`cuda.py`, `rocm.py`, `cpu.py`, `xpu.py`, `tpu.py`, `interface.py`); CUDA backend priorities/dtype checks in `cuda.py` |
| `config/` | Config classes (`model.py`, `cache.py`, `scheduler.py`, `attention.py`, `parallel.py`, `compilation.py`, `vllm.py`, …) |
| `distributed/` | Parallel state, comm ops, KV/weight transfer, device communicators |
| `multimodal/` | Audio/image/video input processing and caching |
| `compilation/` | `torch.compile` integration, CUDA graphs, inductor passes |
| `transformers_utils/` | HF config/tokenizer loading, chat templates |
| `lora/`, `plugins/`, `tool_parsers/`, `reasoning/`, `utils/` | LoRA, plugins, tool-call/reasoning parsers, shared utilities (`utils/torch_utils.py` has custom-op helpers) |
| `envs.py`, `logger.py`, `sampling_params.py` | Environment variables, logging, sampling parameters |
| `vllm_flash_attn/` | vllm-flash-attn interfaces (not built on Pascal targets) |

## 4. Fork-specific changes map

All fork changes are in `5d6aae457..HEAD` (44 files changed, 2846 insertions(+), 149 deletions(-)):

| Concern | Files | Change / why |
|---|---|---|
| Build system | `CMakeLists.txt`, `setup.py` | Add `6.0;6.1;6.2` archs; skip FlashMLA/QuTLASS/vllm-flash-attn external projects; skip `moe_wna16.cu` and define `VLLM_DISABLE_MOE_WNA16_CUDA` on Pascal; `_targets_pascal_cuda()` skips the `vllm-flash-attn` requirement and FA2/FA3/FA4 extension modules |
| Attention selection | `vllm/platforms/cuda.py`, `vllm/v1/attention/backends/registry.py`, `vllm/v1/attention/backends/cuda_paged_attn.py` (new), `fa_utils.py` | CC < 8.0: prefer `CUDA_PAGED_ATTN` then `TRITON_ATTN` (non-MLA) or `TRITON_MLA` (MLA); ViT uses `TORCH_SDPA` < 7.0 and `TRITON_ATTN`/`TORCH_SDPA` < 8.0; new `CudaPagedAttentionBackend` avoids Triton unified decode kernels and supports CC >= 6.0; flash-attn imports guarded |
| Attention ops | `vllm/v1/attention/ops/chunked_prefill_paged_decode.py`, `prefix_prefill.py`, `triton_unified_attention.py` | CC 6.0-7.x: decode uses CUDA paged-attention kernels or torch SDPA fallback; prefix prefill uses torch SDPA fallback and Triton loops drop `loop_unroll_factor` (reduces shared memory); unified attention uses float32 accumulation/output for fp16 on < 8.0 and drops fragile type annotations |
| Sampling | `vllm/v1/sample/ops/topk_topp_sampler.py`, `vllm/v1/sample/logits_processor/no_repeat_ngram.py` (new), `logits_processor/__init__.py` | Skip Triton top-k/top-p sampler on CUDA < 8.0 (use torch sort); register `NoRepeatNGramLogitsProcessor` builtin with `MinerULogitsProcessor` alias, opting in via `extra_args={"no_repeat_ngram_size": N}` |
| Quantization compat | `layers/quantization/__init__.py`, `bitsandbytes.py`, `moe_wna16.py`, `compressed_tensors/schemes/compressed_tensors_wNa16.py`, `layers/fused_moe/fused_moe.py`, `config/model.py` | Lazy per-method quantization imports; probe only an explicitly requested backend; lower min capability to 60 for bitsandbytes, GPTQ-backed `moe_wna16`, symmetric compressed-tensors WNA16 (with fallbacks); CUDA MoE WNA16 fast path requires CC >= 7.0 |
| Torch/runtime shims | `vllm/__init__.py`, `utils/torch_utils.py`, `compilation/passes/inductor_pass.py`, `distributed/parallel_state.py`, `layers/rotary_embedding/common.py`, `layers/layernorm.py`, `layers/fused_moe/fused_moe.py`, `csrc/cumem_allocator.cpp` | `torch.accelerator` shim; annotation normalization and graceful skip on custom-op schema failure; `CustomGraphPass` import shim; Python 3.10 typing; rotary embedding native fallback when `vllm_flash_attn` is absent; Gemma RMSNorm native fallback below CC 7.0; POSIX-fd memory handle fallback |
| Models | `models/qwen3.py`, `qwen3_next.py`, `qwen3_5.py`, `qwen3_asr_realtime.py`, `whisper_causal.py`, `registry.py`, `config.py` | Disable Qwen3 `torch.compile` below CC 7.0; Qwen3-Next gated-delta-net in float32 below CC 7.0; Qwen3.5 MRoPE/weight mapping and Mamba state helpers; Qwen3-ASR realtime cumulative/isolated-chunk modes; Whisper-causal (Voxtral) prefers `CudaPagedAttentionBackend` on Pascal; register `Qwen3_5ForCausalLM`/`Qwen3_5MoeForCausalLM` |
| Realtime/speech | `entrypoints/openai/realtime/connection.py`, `serving.py`, `api_router.py`, `speech_to_text/speech_to_text.py` | Cumulative re-decode and isolated-chunk fallback paths; speech-to-text exposes `prepare_realtime_chunk` and shared array-based preparation |
| bf16 packing | `csrc/attention/dtype_bfloat16.cuh`, `csrc/cuda_vec_utils.cuh`, `csrc/moe/moe_wna16_utils.h`, `csrc/type_convert.cuh` | Replace `__float22bfloat162_rn` with `__halves2bfloat162(__float2bfloat16(...), ...)` for CUDA 12.2 builds |
| MoE bindings | `csrc/moe/torch_bindings.cpp` | Gate `moe_wna16_gemm` behind `VLLM_DISABLE_MOE_WNA16_CUDA` |
| Docs/examples/tests | `README.md`, `examples/online_serving/openai_realtime_upload_web_demo.py` (new), `tests/v1/logits_processors/test_no_repeat_ngram.py` (new) | P40 docs, realtime upload demo, no-repeat-ngram tests |

New public entry points:

- `AttentionBackendEnum.CUDA_PAGED_ATTN` (`vllm/v1/attention/backends/registry.py`; backend name `CUDA_PAGED_ATTN`).
- `NoRepeatNGramLogitsProcessor` / `MinerULogitsProcessor` builtin logits processor.
- Realtime WebSocket helpers plus the demo
  `examples/online_serving/openai_realtime_upload_web_demo.py` (existing
  clients: `openai_realtime_client.py`, `openai_realtime_microphone_client.py`).

## 5. Pascal constraints and known issues

- **48 KiB shared memory per block:** Triton kernels must fit; the issue #1
  prefix-prefill kernel needed 64-96 KiB on sm_61.
- **No tensor cores, no native BF16:** the CUDA platform rejects `bfloat16`
  below CC 8.0 and suggests `--dtype=half`
  (`vllm/platforms/cuda.py:check_if_supports_dtype`). Use `--dtype half` for
  BF16 checkpoints like MinerU2.5.
- **No FP8:** `CudaPlatformBase.supports_fp8()` requires CC >= 8.9.
- **No FlashAttention/FlashInfer/FlashMLA/QuTLASS/vllm-flash-attn fast paths:**
  skipped at build time, excluded from backend priorities, imports guarded.
- **V1 fallbacks on CC < 8.0:** non-MLA `CUDA_PAGED_ATTN` → `TRITON_ATTN`; MLA
  `TRITON_MLA`; ViT `TORCH_SDPA` < 7.0, `TRITON_ATTN`/`TORCH_SDPA` < 8.0.
  `CudaPagedAttentionBackend` supports fp16/fp32 input and CC >= 6.0.
- **Validated serving stays conservative:** `--enforce-eager --max-num-seqs 1
  --no-enable-prefix-caching --no-enable-chunked-prefill --no-async-scheduling
  --gpu-memory-utilization 0.85` plus `VLLM_WORKER_MULTIPROC_METHOD=spawn`.
  README still disables prefix caching/chunked prefill on P40; don't assume
  they work on HEAD without hardware validation.

Open issues [#1](https://github.com/ggeorgovassilis/vllm-pascal/issues/1) and
[#2](https://github.com/ggeorgovassilis/vllm-pascal/issues/2) are described in
section 1; neither was validated against HEAD.

## 6. Documentation index

| Path | Covers |
|---|---|
| [README.md](README.md) | Overview; **P40 build/run section** (lines ~22-310) is the authoritative validated fork path |
| [docs/README.md](docs/README.md) | Docs landing page |
| [gpu.md](docs/getting_started/installation/gpu.md), [gpu.cuda.inc.md](docs/getting_started/installation/gpu.cuda.inc.md) | Upstream source build, prebuilt wheels, CC 7.0+ requirement, `VLLM_USE_PRECOMPILED` |
| [arch_overview.md](docs/design/arch_overview.md), [attention_backends.md](docs/design/attention_backends.md), [paged_attention.md](docs/design/paged_attention.md), [prefix_caching.md](docs/design/prefix_caching.md) | Architecture; attention backend matrix (auto-generated — regenerate with `python tools/pre_commit/generate_attention_backend_docs.py`); PagedAttention; prefix caching |
| [cuda_graphs.md](docs/design/cuda_graphs.md), [torch_compile.md](docs/design/torch_compile.md), [debug_vllm_compile.md](docs/design/debug_vllm_compile.md), [model_runner_v2.md](docs/design/model_runner_v2.md) | CUDA graphs; `torch.compile` and debugging; V1 model runner |
| [logits_processors.md](docs/design/logits_processors.md) | Logits processor engine model/API (relevant to `no_repeat_ngram`) |
| [docs/contributing/README.md](docs/contributing/README.md), [incremental_build.md](docs/contributing/incremental_build.md) | Dev setup, pre-commit, pytest, PR rules; incremental CMake kernel rebuilds |
| [model/README.md](docs/contributing/model/README.md) | Model guide index: [basic.md](docs/contributing/model/basic.md), [registration.md](docs/contributing/model/registration.md), [tests.md](docs/contributing/model/tests.md), [multimodal.md](docs/contributing/model/multimodal.md), [transcription.md](docs/contributing/model/transcription.md) |
| [env_vars.md](docs/configuration/env_vars.md), [engine_args.md](docs/configuration/engine_args.md), [optimization.md](docs/configuration/optimization.md) | `VLLM_*` env vars (generated); engine args (generated); chunked prefill/etc. |
| [benchmarking/README.md](docs/benchmarking/README.md), [cli.md](docs/benchmarking/cli.md) | Benchmark suites; `vllm bench` CLI and datasets |
| [openai_compatible_server.md](docs/serving/openai_compatible_server.md), [offline_inference.md](docs/serving/offline_inference.md) | Server APIs; offline inference |
| [features/README.md](docs/features/README.md), [custom_logitsprocs.md](docs/features/custom_logitsprocs.md) | Feature compatibility matrix; writing custom logits processors |
| [docs/cli/README.md](docs/cli/README.md), [docs/models/supported_models.md](docs/models/supported_models.md) | CLI overview; supported models |

## 7. Tooling, tests and workflow

**Lint/format** (`pre-commit`; see
[docs/contributing/README.md](docs/contributing/README.md#linting)):

```bash
uv pip install pre-commit
pre-commit install
pre-commit run -a
pre-commit run --hook-stage manual markdownlint
pre-commit run --hook-stage manual mypy-3.10
```

Hooks: ruff (check + format), typos, clang-format (C++/CUDA), markdownlint
(manual/CI), mypy, shellcheck, SPDX headers, DCO sign-off, and
`tools/pre_commit/` checks. `.markdownlint.yaml` disables MD013 (line length)
and sets MD007 indent to 4 with `list_items: false` for MD031.

`tools/check_repo.sh` requires a clean tree **and** git tags; this tagless clone
fails it unless tags are fetched (`git fetch --unshallow --tags`) or
`VLLM_VERSION_OVERRIDE` is used.

**Tests** (`pytest`):

```bash
uv pip install pytest pytest-asyncio
pytest tests/
pytest -s -v tests/test_logger.py
```

Relevant files:

| Test | Notes |
|---|---|
| `tests/v1/logits_processors/test_no_repeat_ngram.py` | Fork-added; processor, validation, `MinerULogitsProcessor` alias |
| `tests/kernels/attention/test_prefix_prefill.py` | Exercises `chunked_prefill_paged_decode` and `context_attention_fwd` (CUDA) |
| `tests/v1/attention/test_attention_backends.py` | V1 attention backends without GPUModelRunner |
| `tests/v1/attention/test_attention_backends_selection.py` | Despite the name, tests mamba/linear-attention selectors, not Pascal CUDA selection |

Tests are hardware-dependent; the fork's Pascal behavior needs sm_61 hardware.

**Benchmarks:** `vllm bench` subcommands (`vllm/entrypoints/cli/benchmark/`):
`latency`, `serve`, `throughput`, `sweep`, `startup`, `mm-processor`; scripts
and datasets in `benchmarks/` (see [benchmarks/README.md](benchmarks/README.md)).
Example: `vllm bench serve --backend vllm --model <model> --dataset-name
sharegpt --dataset-path <path> ...`.

**Examples:** `examples/offline_inference/` (`LLM` API),
`examples/online_serving/` (API and realtime clients, incl. fork-added
`openai_realtime_upload_web_demo.py`), `examples/pooling/`,
`examples/others/`.

**Editing rules:**

- Python-only changes are reflected immediately by the editable install.
- C++/CUDA changes (`csrc/`, `CMakeLists.txt`, `setup.py`) require a rebuild
  (`python -m pip install -e . --no-build-isolation`) or the incremental CMake
  workflow in [incremental_build.md](docs/contributing/incremental_build.md).
- Versioning: setuptools-scm generates `vllm/_version.py` (gitignored);
  `vllm/version.py` falls back to `"dev"` when it is missing.
- Verify Pascal changes on real sm_61 hardware and state model/flags tested;
  this container has no GPU.
