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
| HEAD | `996bfb470` "Add AGENTS.md onboarding guide for agents" |
| Tags | none in this clone (`git describe --tags` fails) |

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
| `frankenrig` | 8x NVIDIA Tesla P104-100, Pascal CC 6.1 | sm_6.1 (Pascal) | real sm_61 validation target |

Both hosts target Pascal sm_6.1: even on `hiphop` (whose GPU is Ada), build
**and** run against `sm_6.1` (e.g. `TORCH_CUDA_ARCH_LIST="6.1"`) so the fork's
Pascal code paths are what get compiled and exercised. No cheating by building
or running on the native Ada (8.9) target.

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

`docs/`, `mkdocs.yaml`, `examples/`, `benchmarks/`, `.buildkite/` and `.gemini/`
were removed from this fork as non-runtime paths.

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
- **Quantization compat**: lazy per-method imports; lower min capability to 60 for bitsandbytes/GPTQ/WNA16; MoE WNA16 fast path needs CC >= 7.0.
- **Torch/runtime shims**: `torch.accelerator` shim, custom-op schema fallback, rotary/RMSNorm native fallbacks, POSIX-fd memory handle.
- **Models**: Qwen3, Qwen3-Next, Qwen3.5, Qwen3-ASR-realtime, Whisper-causal adaptations; register `Qwen3_5ForCausalLM`/`Qwen3_5MoeForCausalLM`.
- **Realtime/speech, bf16 packing, docs**: cumulative re-decode and isolated-chunk paths; `__halves2bfloat162` bf16 packing for CUDA 12.2; README/docs/demo/tests.

New public entry points:

- `AttentionBackendEnum.CUDA_PAGED_ATTN` (backend name `CUDA_PAGED_ATTN`).
- `NoRepeatNGramLogitsProcessor` / `MinerULogitsProcessor` builtin logits processor.

## 5. Documentation index

The MkDocs documentation (`docs/` and `mkdocs.yaml`) has been removed from this
fork. The remaining in-repo documentation is:

| Path | Covers |
|---|---|
| [README.md](README.md) | Overview; authoritative validated build/run path (see Pascal notes) |
| [docker/README.md](docker/README.md) | Supported Pascal Docker build recipe: pinned base images, precompiled extension artifact, build/publish workflow, caching/parallelism timings, optional slim test target, smoke-run notes |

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
  build of the bases is the offline fallback. The final runtime image no
  longer copies the multi-GB `/opt/venv` layer.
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

**Lint/format**:

```bash
pre-commit install
pre-commit run -a
pre-commit run --hook-stage manual markdownlint
pre-commit run --hook-stage manual mypy-3.10
```

**Tests**:

```bash
pytest tests/
pytest -s -v tests/test_logger.py
```

Fork-added test: `tests/v1/logits_processors/test_no_repeat_ngram.py`.

**Benchmark**: `vllm bench serve --backend vllm --model <model> --dataset-name
sharegpt --dataset-path <path> ...` (subcommands: latency, serve, throughput,
sweep, startup, mm-processor).

**Editing rules**:

- Python-only changes are reflected immediately by the editable install.
- C++/CUDA changes (`csrc/`, `CMakeLists.txt`, `setup.py`) need a rebuild or the
  incremental CMake workflow.
- setuptools-scm generates `vllm/_version.py` (gitignored); falls back to `"dev"`.
- Pascal changes need validation on real sm_61 hardware (state model + flags).

## 7. Pascal notes

The validated worked example is the README's **Tesla P40 Build And Run** section
(anchor [`README.md#tesla-p40-build-and-run`](README.md#tesla-p40-build-and-run),
README lines ~22–310; serve commands in subsections 9–11). The P40 is one
documented Pascal GPU — check the actual GPU in the live environment rather than
assuming a P40.

**Hardware constraints:**

- 48 KiB shared-memory-per-block limit for Triton kernels.
- No tensor cores, no native BF16 — use `--dtype half` for BF16 checkpoints (e.g. MinerU2.5).
- No FP8 (needs CC >= 8.9).
- No FlashAttention/FlashInfer/FlashMLA/QuTLASS/vllm-flash-attn fast paths.
- V1 attention fallback on CC < 8.0: `CUDA_PAGED_ATTN` → `TRITON_ATTN` (non-MLA), `TRITON_MLA` (MLA).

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
- No git tags breaks `tools/check_repo.sh` (fetch tags or `VLLM_VERSION_OVERRIDE`).
- Two dev hosts (see §2 Development platforms): `hiphop` (RTX 4060, targets sm_6.1) and `frankenrig` (8x P104-100, Pascal, real sm_61 validation target). Verify which host you're on before assuming GPU/Pascal.

**Known issues** (filed 2026-12-26, label `bug`):

- [#1](https://github.com/ggeorgovassilis/vllm-pascal/issues/1) sm_61: Triton
  prefix-prefill kernel exceeds 48 KiB shared memory, crashing prefix caching and
  chunked prefill.
- [#2](https://github.com/ggeorgovassilis/vllm-pascal/issues/2) sm_61: 256K
  context (`max_model_len=262144`) cannot start on 8x P104-100 — V0 profile_run
  OOM with chunked prefill disabled.

Both were filed against the old `ghcr.io/sasha0552/vllm:v0.9.0` image (V0 engine
+ XFormers), **not** this HEAD (which ships only the V1 engine). Neither was
validated against HEAD.
