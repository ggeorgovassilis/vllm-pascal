# Forks all the way down

> This repository is a fork of a fork.

The fork chain is exactly three nodes:

1. [vllm-project/vllm](https://github.com/vllm-project/vllm) — upstream
2. [uaysk/vllm-pascal](https://github.com/uaysk/vllm-pascal) — first Pascal fork
3. [ggeorgovassilis/vllm-pascal](https://github.com/ggeorgovassilis/vllm-pascal) — this repository (revives the effort, started late 2026)

Upstream vLLM was forked by [uaysk/vllm-pascal](https://github.com/uaysk/vllm-pascal) to add Pascal (`sm_61`) support. This repository is a late-2026 revival of that effort.

![vLLM](docs/assets/logos/vllm-logo-text-light.png)

<h3 align="center">Easy, fast, and cheap LLM serving for everyone</h3>

[Documentation](https://docs.vllm.ai) · [Blog](https://blog.vllm.ai/) · [Paper](https://arxiv.org/abs/2309.06180) · [Twitter/X](https://x.com/vllm_project) · [User Forum](https://discuss.vllm.ai) · [Developer Slack](https://slack.vllm.ai)

---

## Fork progress since creation

This fork revives the uaysk Pascal effort from upstream vLLM at `5d6aae457` (~March 2026). Since then, `main` has delivered:

- **Models**: Qwen3-ASR-1.7B (speech-to-text and realtime), Voxtral Mini 4B Realtime, MinerU2.5 (Qwen2-VL) document parsing, Qwen3/Qwen3-Next/Qwen3.5 support, 256K-context serving for Qwen3-4B-Instruct-2507, and Qwen3.6-35B-A3B support.
- **Operational features**: Docker-first Pascal (`sm_61`) build with pinned `torch==2.10.0+cu126` base images, precompiled-extension artefact and slim test image ([docker/README.md](docker/README.md)); 256K-context serving with chunked prefill and prefix caching; pre-Volta `eager` compile backend for tensor-parallel startup; sm_61 quantisation for AWQ and compressed-tensors WNA16 dense models ([quantisation report](docs/pascal-quantization-feasibility.md)); RAM/MoE offloading backports with capacity guidance ([offload feasibility report](docs/pascal-offload-feasibility.md)).
- **Important fixes**: Pascal 48 KiB shared-memory guards across Triton attention and FLA kernels; memory-bounded long-context and sliding-window attention; sliding-window window-size off-by-one; hybrid attention/Mamba KV-cache write stride (default `CUDA_PAGED_ATTN` for Qwen3.5-family hybrid GDN models); bf16 packing for CUDA 12.2; Pascal-safe sampling and attention fallbacks.
- **Upstream vLLM backports**: attention (`prefix_prefill`, `TRITON_ATTN`), MoE/V1 scheduling and KV handling, FLA/GDN kernels (including Qwen3-Next/Qwen3.5 tensor-parallel sharding) and offloader fixes. The fork keeps a frozen base and backports selectively instead of rebasing; details in the [attention/SWA backports report](docs/pascal-attention-swa-backports.md) and [FLA/GDN report](docs/pascal-fla-gdn-feasibility.md).

## Run with Docker

This fork is patched to run vLLM on Pascal (`sm_61`) GPUs and has been validated with the models listed below. Published release images are pushed to GitHub Container Registry (GHCR) by the release workflow; the commands below pull or build, and run, this fork entirely inside Docker.

Validated models on this fork:

- `Qwen/Qwen3-ASR-1.7B`
- `mistralai/Voxtral-Mini-4B-Realtime-2602`
- `opendatalab/MinerU2.5-2509-1.2B`
- `Qwen/Qwen3-4B-Instruct-2507` (256K context)
- `palmfuture/Qwen3.6-35B-A3B-GPTQ-Int4` (Qwen3.6-35B-A3B)

### Quickstart

Pull the floating release image:

```bash
docker pull ghcr.io/ggeorgovassilis/vllm-pascal:latest
```

> **GHCR access:** a newly published GHCR package may be private until its
> visibility is changed to public in the GitHub package settings. If
> `docker pull ghcr.io/ggeorgovassilis/vllm-pascal:...` fails with an
> authorisation error, authenticate with `docker login ghcr.io` (or make the
> package public).

Release images are built and published by the [release workflow](docker/README.md#release-workflow); see [GitHub Releases](https://github.com/ggeorgovassilis/vllm-pascal/releases) for the tags that already exist. For reproducible deployments, pin an immutable release tag such as `ghcr.io/ggeorgovassilis/vllm-pascal:vX.Y.Z` (for example `:v0.1.0` once that release exists) or the `@sha256:...` digest recorded in the release notes. Release candidates use `vX.Y.Z-rc.N` and never move `latest`; see [Published release images (GHCR)](docker/README.md#published-release-images-ghcr) for the full tag scheme (`vX.Y.Z-sm61`, floating `vX.Y`, `sm61`, `sha-<short>`).

Check the image version:

```bash
docker run --rm ghcr.io/ggeorgovassilis/vllm-pascal:latest \
  /opt/venv/bin/python -c 'import vllm; print(vllm.__version__)'
```

The serving recipes below use `ghcr.io/ggeorgovassilis/vllm-pascal:latest`; substitute a pinned release tag or digest in production.

### Build from source (optional)

Local building is only needed for development or to test unreleased changes. It produces the local image `vllm-pascal:5-sm61`; substitute that local tag for `ghcr.io/ggeorgovassilis/vllm-pascal:latest` in the recipes below.

Build the base images first (one-time, and again after any pin or requirements change), then build the runtime image (uses the precompiled extension when available locally, otherwise compiles from source):

```bash
python3 docker/scripts/base_images.py build
docker/scripts/build_pascal.sh
```

Plain-Docker equivalent:

```bash
docker build -f docker/Dockerfile.pascal -t vllm-pascal:5-sm61 .
```

The image targets only Pascal `sm_61` (+ `compute_61` PTX) and therefore skips the FlashAttention/FlashInfer fast paths Pascal cannot use. See [`docker/README.md`](docker/README.md) for the full build recipe (pinned base images, precompiled extension artefact, caching) and the [release tagging procedure](docker/README.md#release-tagging-procedure).

### Run Qwen3-ASR

Use eager execution with conservative scheduler settings:

```bash
docker run --gpus all --rm -p 8010:8010 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  ghcr.io/ggeorgovassilis/vllm-pascal:latest \
  vllm serve Qwen/Qwen3-ASR-1.7B \
    --host 0.0.0.0 --port 8010 --served-model-name qwen3-asr-rt \
    --hf-overrides '{"architectures":["Qwen3ASRRealtimeGeneration"]}' \
    --max-model-len 4096 --max-num-seqs 1 --gpu-memory-utilization 0.85 \
    --limit-mm-per-prompt '{"audio":1}' --enforce-eager --disable-log-stats \
    --no-enable-prefix-caching --no-enable-chunked-prefill --no-async-scheduling
```

To cache model weights between runs, mount the Hugging Face cache, e.g. `-v ~/.cache/huggingface:/root/.cache/huggingface` (the container runs as root). If the model is in a local Hugging Face snapshot directory, replace `Qwen/Qwen3-ASR-1.7B` with that path.

### Run a 256K-context model

Serve `Qwen/Qwen3-4B-Instruct-2507` with a 262,144-token context. The #2 long-context fixes are merged into `main` and included in release images published from `main`; when building locally, build `vllm-pascal:5-sm61` from `main` (see [Build from source (optional)](#build-from-source-optional)). Set `--tensor-parallel-size` to the number of GPUs; the example derives it from `nvidia-smi`:

```bash
GPUS=$(nvidia-smi --list-gpus | wc -l)
docker run --gpus all --rm -p 8013:8013 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  --shm-size 4g \
  ghcr.io/ggeorgovassilis/vllm-pascal:latest \
  vllm serve Qwen/Qwen3-4B-Instruct-2507 \
    --host 0.0.0.0 --port 8013 --served-model-name Qwen3-4B-Instruct-2507 \
    --dtype half --max-model-len 262144 --gpu-memory-utilization 0.95 \
    --tensor-parallel-size "$GPUS" --enforce-eager
```

Notes:

- The default attention backend auto-selects `CUDA_PAGED_ATTN` (from `['CUDA_PAGED_ATTN', 'TRITON_ATTN']`); `--attention-backend TRITON_ATTN` also works with the same configuration.
- Chunked prefill and prefix caching stay enabled by default in V1; do not pass `--no-enable-chunked-prefill` or `--no-enable-prefix-caching`.
- Long-context prefill is memory-bounded but slow.

### Run Qwen3.6-35B-A3B

`Qwen3.6-35B-A3B` serves from the GPTQ-Int4 checkpoint `palmfuture/Qwen3.6-35B-A3B-GPTQ-Int4` (only the routed MoE experts are int4; everything else is BF16 loaded as fp16). Download that repository with the Hugging Face client of your choice into a local directory, e.g. `/path/to/models/qwen3.6-35b-a3b-gptq-int4`. Set `--tensor-parallel-size` to the number of GPUs; the example derives it from `nvidia-smi`:

```bash
mkdir -p ~/.cache/triton
GPUS=$(nvidia-smi --list-gpus | wc -l)
docker run -d --name qwen36 --gpus all --shm-size 4g \
  -p 127.0.0.1:8023:8023 \
  -v /path/to/models:/models:ro \
  -v ~/.cache/triton:/triton-cache \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=2400 -e TRITON_CACHE_DIR=/triton-cache \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  ghcr.io/ggeorgovassilis/vllm-pascal:latest \
  vllm serve /models/qwen3.6-35b-a3b-gptq-int4 \
    --host 0.0.0.0 --port 8023 --served-model-name qwen3.6-35b-a3b \
    --tensor-parallel-size "$GPUS" --dtype half --enforce-eager \
    --max-model-len 8192 --gpu-memory-utilization 0.75 --language-model-only \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 --enable-prefix-caching --mamba-cache-mode align \
    --enable-prompt-tokens-details
```

### Flags and caveats

- `--dtype half`: required on Pascal (`sm_61`); no native BF16.
- `--enforce-eager`: recommended on Pascal; pre-Volta CUDA uses the `eager` compile backend.
- `--language-model-only`: suppresses modality limits; the vision tower is not exercised.
- `--enable-prefix-caching --mamba-cache-mode align`: recommended; `all` is rejected for Qwen3.5-family models, and `align` logs an experimental warning.
- Attention backend: default `CUDA_PAGED_ATTN` works; `--attention-backend TRITON_ATTN` is an alternative, and is required on trees that predate the hybrid-GDN fix.
- Cold Triton compilation is slow: set `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=2400` and mount a persistent `TRITON_CACHE_DIR`.
- Quantisation: GPTQ-Int4 is the viable format on `sm_61` for Qwen3.6-35B-A3B; AWQ-backed MoE is rejected below CC 75, compressed-tensors W4A16 MoE is unverified, GGUF is unsupported, and full BF16/FP16 does not fit. See the [FLA/GDN report](docs/pascal-fla-gdn-feasibility.md) and [quantisation report](docs/pascal-quantization-feasibility.md).

### Verify basic health

Use the port of the recipe you started, e.g.:

```bash
curl http://127.0.0.1:8010/health
curl http://127.0.0.1:8010/v1/models
```

### Pascal runtime notes

- Constraints: no FlashAttention/FlashInfer/FlashMLA/QuTLASS/vllm-flash-attn; 48 KiB shared-memory limit per block; no native BF16; no FP8.
- Long-context attention is memory-bounded and tiled; long-context prefill is slow.
- Qwen3-ASR: keep the serve flags shown above; removing them can reintroduce crashes or unstable behaviour.
- Voxtral: safer attention/backend fallbacks on Pascal.
- MinerU2.5: `--dtype half` and `--max-num-seqs 1` unless verified on your setup; built-in `no_repeat_ngram_size` processor.
- Qwen3.5-family hybrid GDN: default `CUDA_PAGED_ATTN` after the hybrid KV write-stride fix; prefix caching requires `--mamba-cache-mode align`.
- RAM offloading: capacity feature, not speed; see the [offload feasibility report](docs/pascal-offload-feasibility.md).
- Browser microphone capture requires `localhost` or `HTTPS`; that is a browser security rule, not a vLLM limitation.

## About vLLM

This repository is a Pascal (`sm_61`) build of [vLLM](https://github.com/vllm-project/vllm). Learn more at the [vLLM website](https://vllm.ai) and the [vLLM documentation](https://docs.vllm.ai). If you use vLLM in your research, please cite the [paper](https://arxiv.org/abs/2309.06180).
