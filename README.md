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

### Verify basic health

```bash
curl http://127.0.0.1:8010/health
curl http://127.0.0.1:8010/v1/models
curl http://127.0.0.1:8011/health
curl http://127.0.0.1:8011/v1/models
curl http://127.0.0.1:8012/health
curl http://127.0.0.1:8012/v1/models
```

### Known Pascal-specific runtime notes

- This fork intentionally avoids FlashAttention/FlashInfer-style fast paths that are not usable on Pascal.
- For Qwen3-ASR on P40, use the serve flags shown above. Removing them can reintroduce crashes or unstable behavior.
- Voxtral realtime support is included for Pascal/P40 in this fork.
- On Pascal, Voxtral realtime uses safer attention/backend fallbacks instead of unstable Triton paths.
- For MinerU2.5 on P40, force `--dtype half` and keep `--max-num-seqs 1` unless you have verified a larger concurrency setting on your card.
- MinerU2.5 uses the existing Qwen2-VL implementation in this fork; Pascal uses safe pre-Volta attention fallbacks for the vision path.
- This fork includes built-in handling for MinerU's `no_repeat_ngram_size` extra arg, so `mineru-vl-utils` works without adding a separate logits processor plugin.
- The validated path is vLLM serving plus Qwen3-ASR transcription / realtime transcription on P40, Voxtral Mini 4B Realtime serving on P40, and MinerU2.5 document parsing on P40.
- Browser microphone capture still requires `localhost` or `HTTPS`; that is a browser security rule, not a vLLM limitation.

## About vLLM

This repository is a Pascal (`sm_61`) build of [vLLM](https://github.com/vllm-project/vllm). Learn more at the [vLLM website](https://vllm.ai) and the [vLLM documentation](https://docs.vllm.ai). If you use vLLM in your research, please cite the [paper](https://arxiv.org/abs/2309.06180).
