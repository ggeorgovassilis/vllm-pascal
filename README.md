# Forks all the way down

> This repository is a fork of a fork.

The fork chain is exactly three nodes:

1. [vllm-project/vllm](https://github.com/vllm-project/vllm) — upstream
2. [uaysk/vllm-pascal](https://github.com/uaysk/vllm-pascal) — first Pascal fork
3. [ggeorgovassilis/vllm-pascal](https://github.com/ggeorgovassilis/vllm-pascal) — this repository (revives the effort, started late 2026)

Upstream vLLM was forked by [uaysk/vllm-pascal](https://github.com/uaysk/vllm-pascal) to add Pascal (`sm_61`) support. This repository is a late-2026 revival of that effort, and its current development platform is a cluster of 8× NVIDIA Tesla P104-100 GPUs.

![vLLM](docs/assets/logos/vllm-logo-text-light.png)

**Easy, fast, and cheap LLM serving for everyone**

[Documentation](https://docs.vllm.ai) · [Blog](https://blog.vllm.ai/) · [Paper](https://arxiv.org/abs/2309.06180) · [Twitter/X](https://x.com/vllm_project) · [User Forum](https://discuss.vllm.ai) · [Developer Slack](https://slack.vllm.ai)

---

## Build and run with Docker

This fork is patched to run vLLM on NVIDIA Tesla P40 / Pascal (`sm_61`) and
has been validated with `Qwen/Qwen3-ASR-1.7B`,
`mistralai/Voxtral-Mini-4B-Realtime-2602`, and
`opendatalab/MinerU2.5-2509-1.2B`.

Validated models on this fork:

- `Qwen/Qwen3-ASR-1.7B`
- `mistralai/Voxtral-Mini-4B-Realtime-2602`
- `opendatalab/MinerU2.5-2509-1.2B`

The commands below are the reproducible path used to build and run this fork on
P40 entirely inside Docker.

### Build the Docker image

Build the base images first (one-time, and again after any pin or requirements
change):

```bash
python3 docker/scripts/base_images.py build
```

Then build the runtime image `vllm-pascal:5-sm61` (uses the precompiled
extension when available locally, otherwise compiles from source):

```bash
docker/scripts/build_pascal.sh
```

Plain-Docker equivalent:

```bash
docker build -f docker/Dockerfile.pascal -t vllm-pascal:5-sm61 .
```

The image targets only Pascal `sm_61` (+ `compute_61` PTX) and therefore skips
the FlashAttention/FlashInfer fast paths Pascal cannot use. See
[`docker/README.md`](docker/README.md) for the full recipe (pinned base images,
precompiled extension artifact, caching).

### Run Qwen3-ASR on P40

For P40, the stable runtime path is eager execution with conservative scheduler settings:

```bash
docker run --gpus all --rm -p 8010:8010 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm-pascal:5-sm61 \
  vllm serve Qwen/Qwen3-ASR-1.7B \
    --host 0.0.0.0 \
    --port 8010 \
    --served-model-name qwen3-asr-rt \
    --hf-overrides '{"architectures":["Qwen3ASRRealtimeGeneration"]}' \
    --max-model-len 4096 \
    --max-num-seqs 1 \
    --gpu-memory-utilization 0.85 \
    --limit-mm-per-prompt '{"audio":1}' \
    --enforce-eager \
    --disable-log-stats \
    --no-enable-prefix-caching \
    --no-enable-chunked-prefill \
    --no-async-scheduling
```

To cache model weights between runs, mount the Hugging Face cache, e.g.
`-v ~/.cache/huggingface:/root/.cache/huggingface` (the container runs as root).

If you already have the model in a local Hugging Face snapshot directory, replace `Qwen/Qwen3-ASR-1.7B` with that local path.

### Run MinerU2.5 on P40

`opendatalab/MinerU2.5-2509-1.2B` uses the existing `Qwen2-VL` model path in
vLLM. The official model card recommends a logits processor for
`no_repeat_ngram_size`; this fork includes that processor built in, so you do
not need an extra `--logits-processors` flag.

The model card is published with `torch_dtype=bfloat16`, but Tesla P40 does not
support BF16. Use `--dtype half` explicitly for Pascal:

```bash
docker run --gpus all --rm -p 8011:8011 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm-pascal:5-sm61 \
  vllm serve opendatalab/MinerU2.5-2509-1.2B \
    --host 0.0.0.0 \
    --port 8011 \
    --served-model-name mineru25-p40 \
    --dtype half \
    --max-model-len 4096 \
    --limit-mm-per-prompt '{"image":1}' \
    --gpu-memory-utilization 0.85 \
    --enforce-eager \
    --max-num-seqs 1 \
    --disable-log-stats \
    --no-enable-prefix-caching \
    --no-enable-chunked-prefill \
    --no-async-scheduling
```

If you already downloaded the model to a local Hugging Face snapshot directory,
replace `opendatalab/MinerU2.5-2509-1.2B` with that local path.

Minimal extraction example with `mineru-vl-utils`:

```bash
python - <<'PY'
from PIL import Image
from mineru_vl_utils import MinerUClient

client = MinerUClient(
    backend="http-client",
    server_url="http://127.0.0.1:8011",
)

image = Image.open("/path/to/page.png")
blocks = client.two_step_extract(image)
print(blocks[:3])
PY
```

Validated MinerU result on this P40 environment:

- Model path: local Hugging Face snapshot of `opendatalab/MinerU2.5-2509-1.2B`
- Test input: single document page image through `MinerUClient.two_step_extract`
- Observed cold load time: about `143s`
- Observed layout detect time: about `82s`
- Observed extract time: about `134s` on the first run
- Output quality check: document header, journal line, figure caption, and formula text were extracted correctly on the validation sample

Two warnings can still appear during layout detection on the validation sample:

- `Warning: The output was truncated due to length limit.`
- `Warning: line does not match layout format: <|box_start|>844 119 958 124`

In the validated P40 run these warnings did not prevent extraction; the model still returned `122` parsed blocks successfully.

### Run Voxtral Mini 4B on P40

`Voxtral Mini 4B Realtime` support is included in this fork for Pascal/P40.
Use the same conservative runtime settings as the validated path:

```bash
docker run --gpus all --rm -p 8012:8012 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  vllm-pascal:5-sm61 \
  vllm serve mistralai/Voxtral-Mini-4B-Realtime-2602 \
    --host 0.0.0.0 \
    --port 8012 \
    --served-model-name voxtral-mini-rt \
    --enforce-eager \
    --tokenizer-mode mistral \
    --config-format mistral \
    --load-format mistral \
    --max-model-len 4096 \
    --max-num-seqs 1 \
    --gpu-memory-utilization 0.85 \
    --disable-log-stats \
    --no-enable-prefix-caching \
    --no-enable-chunked-prefill \
    --no-async-scheduling
```

### Run a 256K-context model on 8x P104-100

On a cluster of 8x NVIDIA P104-100 (8 GB, `sm_61`) the default Pascal attention
path serves `Qwen3-4B-Instruct-2507` with a 262,144-token context. Build
`vllm-pascal:5-sm61` from a tree containing the #2 fixes (branch
`2-sm61-256k-context` or `main` once merged):

```bash
docker run --gpus all --rm -p 8013:8013 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  --shm-size 4g \
  vllm-pascal:5-sm61 \
  vllm serve Qwen/Qwen3-4B-Instruct-2507 \
    --host 0.0.0.0 \
    --port 8013 \
    --served-model-name Qwen3-4B-Instruct-2507 \
    --dtype half \
    --max-model-len 262144 \
    --gpu-memory-utilization 0.95 \
    --tensor-parallel-size 8 \
    --enforce-eager
```

Expected startup signals:

- The default attention backend auto-selects `CUDA_PAGED_ATTN` (from
  `['CUDA_PAGED_ATTN', 'TRITON_ATTN']`).
- The KV cache reports `297,008 tokens` (`18,563` blocks) and
  `Maximum concurrency for 262,144 tokens per request: 1.13x`.
- `/health` returns 200 and `/v1/models` reports `max_model_len: 262144`.
- Chunked prefill and prefix caching stay enabled by default in V1; do not pass
  `--no-enable-chunked-prefill` or `--no-enable-prefix-caching`.

`--attention-backend TRITON_ATTN` also works with the same 256K configuration
(health 200, KV cache 297,008 tokens, 4K prompt served in ~22 s).

The validation run on 8x P104-100 used `--load-format dummy` because only the
model config and tokenizer were downloaded; omit it to serve real weights.
`--load-format dummy` skips weight loading, so generated text is meaningless
and only startup, memory, and throughput behavior are validated.

**Prefill-time caveat:** long-context prefill is memory-bounded and correct on
8x P104-100, but slow. Measured `/v1/completions` latencies (default
`CUDA_PAGED_ATTN`, chunked prefill, prefix caching, `max_tokens=4`) were:

| Prompt tokens | Elapsed |
|---:|---:|
| 4,007 | 33.9 s |
| 16,010 | 75 s |
| 32,010 | 127 s |
| 64,010 | 357 s |
| 128,011 | 1,116 s (~18.6 min) |
| 261,011 | 3,978 s (~66 min) |

GPU peak memory stayed flat at 8,085 MiB across all prompts and the server
remained healthy. Short prompts and prefix caching still work on the same 256K
configuration: an exact repeat of a 4,007-token prompt reused 4,000 cached
tokens (1.37 s), and 3-way concurrent shared-prefix requests all returned HTTP
200 with 3,008 cached tokens on the reuse requests. Further prefill speed
tuning is separate work.

### Verify basic health

```bash
curl http://127.0.0.1:8010/health
curl http://127.0.0.1:8010/v1/models
curl http://127.0.0.1:8011/health
curl http://127.0.0.1:8011/v1/models
curl http://127.0.0.1:8012/health
curl http://127.0.0.1:8012/v1/models
curl http://127.0.0.1:8013/health
curl http://127.0.0.1:8013/v1/models
```

### Known Pascal-specific runtime notes

- This fork intentionally avoids FlashAttention/FlashInfer-style fast paths that are not usable on Pascal.
- For Qwen3-ASR on P40, use the serve flags shown above. Removing them can reintroduce crashes or unstable behavior.
- Voxtral realtime support is included for Pascal/P40 in this fork.
- On Pascal, Voxtral realtime uses safer attention/backend fallbacks instead of unstable Triton paths.
- For MinerU2.5 on P40, force `--dtype half` and keep `--max-num-seqs 1` unless you have verified a larger concurrency setting on your card.
- MinerU2.5 uses the existing Qwen2-VL implementation in this fork; Pascal uses safe pre-Volta attention fallbacks for the vision path.
- This fork includes built-in handling for MinerU's `no_repeat_ngram_size` extra arg, so `mineru-vl-utils` works without adding a separate logits processor plugin.
- On pre-Volta CUDA (`sm_61`) the fork selects the torch `eager` compile backend instead of `inductor` (`CudaPlatformBase._supports_inductor()`), so tensor-parallel (`--tensor-parallel-size 8`) serving starts without `GPUTooOldForTriton`; keep `--enforce-eager` for the validated recipes.
- Long-context serving on Pascal is memory-bounded: the default `CUDA_PAGED_ATTN` path runs the sm_61-tiled Triton prefix-prefill kernel (48 KiB shared-memory limit) and tiles the remaining torch fallbacks with online softmax, so 256K requests do not grow GPU memory with context length. Prefill is slow on 8x P104-100 (4K ~34 s, 16K ~75 s, 128K ~19 min, 261K ~66 min); see the 256K recipe above.
- RAM offloading on Pascal is a capacity feature, not a speed feature: the #18 spike measured PCIe Gen1 ×4 links on 8x P104-100 (~0.8 GB/s per GPU, ~5 GB/s aggregate pinned), so selective UVA expert offload is the only tolerable MoE path and SATA-only storage streaming is a no-go; see [docs/pascal-offload-feasibility.md](docs/pascal-offload-feasibility.md) for the measured matrix, go/no-go envelopes (#13/#19) and gaps.
- Quantization on Pascal (branch `15-pascal-quantization`, not merged into `main`): AWQ dense (via `awq_dequantize + torch.matmul` on CC < 7.5) and compressed-tensors WNA16 dense (Exllama) are validated on real sm_61 with `--dtype half`; AWQ-backed MoE is rejected below CC 75 and WNA16 MoE is selection-only/unverified E2E; see [docs/pascal-quantization-feasibility.md](docs/pascal-quantization-feasibility.md).
- The validated path is vLLM serving plus Qwen3-ASR transcription / realtime transcription on P40, Voxtral Mini 4B Realtime serving on P40, MinerU2.5 document parsing on P40, and 256K-context serving of Qwen3-4B-Instruct-2507 on 8x P104-100.
- Browser microphone capture still requires `localhost` or `HTTPS`; that is a browser security rule, not a vLLM limitation.

## About vLLM

This repository is a Pascal (`sm_61`) build of [vLLM](https://github.com/vllm-project/vllm). Learn more at the [vLLM website](https://vllm.ai) and the [vLLM documentation](https://docs.vllm.ai). If you use vLLM in your research, please cite the [paper](https://arxiv.org/abs/2309.06180).
