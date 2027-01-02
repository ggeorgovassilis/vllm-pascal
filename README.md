# Forks all the way down

> This repository is a fork of a fork.

The fork chain is exactly three nodes:

1. [vllm-project/vllm](https://github.com/vllm-project/vllm) — upstream
2. [uaysk/vllm-pascal](https://github.com/uaysk/vllm-pascal) — first Pascal fork
3. [ggeorgovassilis/vllm-pascal](https://github.com/ggeorgovassilis/vllm-pascal) — this repository (revives the effort, started late 2026)

Upstream vLLM was forked by [uaysk/vllm-pascal](https://github.com/uaysk/vllm-pascal) to add Pascal (`sm_61`) support. This repository is a late-2026 revival of that effort, and its current development platform is a cluster of 8× NVIDIA Tesla P104-100 GPUs.

![vLLM](docs/assets/logos/vllm-logo-text-light.png)

<h3 align="center">Easy, fast, and cheap LLM serving for everyone</h3>

[Documentation](https://docs.vllm.ai) · [Blog](https://blog.vllm.ai/) · [Paper](https://arxiv.org/abs/2309.06180) · [Twitter/X](https://x.com/vllm_project) · [User Forum](https://discuss.vllm.ai) · [Developer Slack](https://slack.vllm.ai)

---

## Fork progress since creation

This fork revives the uaysk Pascal effort from upstream vLLM at `5d6aae457`
(~March 2026). Since then, `main` has delivered:

- **Models**: Qwen3-ASR-1.7B (speech-to-text and realtime), Voxtral Mini 4B
  Realtime, MinerU2.5 (Qwen2-VL) document parsing, and Qwen3/Qwen3-Next/Qwen3.5
  model support. Qwen3-4B-Instruct-2507 serves a 262,144-token context on
  8× P104-100, and Qwen3.6-35B-A3B runs at TP=8 from a GPTQ-Int4 checkpoint on
  the same cluster.
- **Operational features**: a Docker-first Pascal (`sm_61`) build with pinned
  `torch==2.10.0+cu126` base images, a precompiled-extension artifact and a
  slim test image ([docker/README.md](docker/README.md)); 256K-context serving
  with chunked prefill and prefix caching; a pre-Volta `eager` compile backend
  for tensor-parallel startup; sm_61 quantization for AWQ and
  compressed-tensors WNA16 dense models
  ([quantization report](docs/pascal-quantization-feasibility.md)); and
  RAM/MoE offloading backports with measured capacity guidance
  ([offload feasibility report](docs/pascal-offload-feasibility.md)).
- **Important fixes**: Pascal 48 KiB shared-memory guards across the Triton
  attention and FLA kernels; memory-bounded long-context and sliding-window
  attention; the sliding-window window-size off-by-one; hybrid attention/Mamba
  KV-cache write stride (fixes default `CUDA_PAGED_ATTN` serving of
  Qwen3.5-family hybrid GDN models); bf16 packing for CUDA 12.2; and
  Pascal-safe sampling and attention fallbacks.
- **Upstream vLLM backports**: attention (`prefix_prefill`, `TRITON_ATTN`),
  MoE/V1 scheduling and KV handling, FLA/GDN kernels (including
  Qwen3-Next/Qwen3.5 tensor-parallel sharding) and offloader fixes. The fork
  keeps a frozen base and backports selectively instead of rebasing; details
  are in the [attention/SWA backports report](docs/pascal-attention-swa-backports.md)
  and [FLA/GDN report](docs/pascal-fla-gdn-feasibility.md).

## Build and run with Docker

This fork is patched to run vLLM on Pascal (`sm_61`) GPUs such as the NVIDIA
Tesla P40 and P104-100, and has been validated with `Qwen/Qwen3-ASR-1.7B`,
`mistralai/Voxtral-Mini-4B-Realtime-2602`, and
`opendatalab/MinerU2.5-2509-1.2B`.

Validated models on this fork:

- `Qwen/Qwen3-ASR-1.7B`
- `mistralai/Voxtral-Mini-4B-Realtime-2602`
- `opendatalab/MinerU2.5-2509-1.2B`
- `Qwen/Qwen3-4B-Instruct-2507` (256K context on 8× P104-100)
- `palmfuture/Qwen3.6-35B-A3B-GPTQ-Int4` (Qwen3.6-35B-A3B at TP=8 on 8× P104-100)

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
path serves `Qwen3-4B-Instruct-2507` with a 262,144-token context. The #2 fixes
are merged into `main`; build `vllm-pascal:5-sm61` from `main`:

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

### Run Qwen3.6-35B-A3B on 8x P104-100

On the same 8x NVIDIA P104-100 cluster, `Qwen3.6-35B-A3B` serves at
`--tensor-parallel-size 8` from the GPTQ-Int4 checkpoint
`palmfuture/Qwen3.6-35B-A3B-GPTQ-Int4` (revision
`00a66983516f8f8057741221277eed4141c9e431`, 24.42 GB; only the routed MoE
experts are int4, everything else is BF16 loaded as fp16). Download that
repository with the Hugging Face client of your choice into
`/data/models/qwen3.6-35b-a3b-gptq-int4`.

The #17 changes are merged into `main` at merge commit `a220b20cf` and the #16
fixes are merged into `main` at merge commit `34e79bd7f`; build the serving
image `vllm-pascal:5-sm61` from merged `main`. The canonical frankenrig tag
was rebuilt from merged `main` at `34e79bd7f` on 2027-01-02: image
`2f4c9d849386`, vllm `0.1.dev14666+g34e79bd7f.d20270102`, torch
`2.10.0+cu126`. The #16 fixes resolve the default `CUDA_PAGED_ATTN` decode
defect for Qwen3.5-family hybrid GDN models; the default-backend validation
used the branch test image `vllm-pascal:16-sm61-test`
(`0.1.dev14662+g1c8b32bc7`, torch `2.10.0+cu126`), while the #17 measurements
used `vllm-pascal:17-sm61-test` (`0.1.dev14646+g368c453aa`). The command below
uses the canonical runtime tag; on a tree that predates the #16 merge, add
`--attention-backend TRITON_ATTN`.

```bash
mkdir -p "$HOME/.cache/triton-vllm"
docker run -d --name qwen36 --gpus all --shm-size 4g \
  -p 127.0.0.1:8023:8023 \
  -v /data/models:/models:ro \
  -v "$HOME/.cache/triton-vllm:/triton-cache" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=2400 \
  -e TRITON_CACHE_DIR=/triton-cache \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e OMP_NUM_THREADS=1 \
  vllm-pascal:5-sm61 \
  vllm serve /models/qwen3.6-35b-a3b-gptq-int4 \
    --host 0.0.0.0 --port 8023 --served-model-name qwen3.6-35b-a3b \
    --tensor-parallel-size 8 --dtype half --enforce-eager \
    --max-model-len 8192 --gpu-memory-utilization 0.75 \
    --language-model-only \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --enable-prefix-caching --mamba-cache-mode align \
    --enable-prompt-tokens-details
```

Flags and caveats:

- **`--attention-backend TRITON_ATTN` is no longer required as of the #16
  fix.** The default `CUDA_PAGED_ATTN` decode path on sm_61 was wrong for
  Qwen3.5-family hybrid GDN models (tool calls not parsed, wrong long-context
  answers, token-0 loops, corrupted cached-prefix reuse) because the hybrid
  attention/Mamba block-major KV cache made `ops.reshape_and_cache` write at
  the packed block stride while decode read at the 2× block stride. #16 fixes
  the write in `do_kv_cache_update` to use the stride-aware
  `triton_reshape_and_cache_flash` (branch
  `16-pascal-attention-swa-backports`, merged into `main` at `34e79bd7f`).
  The default backend was re-validated on real sm_61 for Qwen3.6-35B-A3B TP=8
  (below) and Qwen3.5-0.8B; `--attention-backend TRITON_ATTN` remains a valid
  alternative and was used for all the #17 measurements in the table below.
- `--dtype half` is required because Pascal has no native BF16;
  `--enforce-eager` matches the other validated recipes (pre-Volta CUDA uses
  the `eager` compile backend); `--language-model-only` suppresses the
  modality limits (the vision tower is still built/loaded/sharded with
  `TORCH_SDPA` on CC < 7 and was not exercised).
- `--enable-prefix-caching --mamba-cache-mode align` is recommended ON. Prefix
  caching works reliably with both `TRITON_ATTN` and (after the #16 fix) the
  default `CUDA_PAGED_ATTN`, reusing 272-token blocks; `--mamba-cache-mode all`
  is rejected for Qwen3.5-family models (`NotImplementedError`), and the
  engine logs an "experimental" warning for Mamba `align` caching. Drop both
  flags for the no-prefix baseline.
- Cold Triton compilation is slow (~21 min of `ptxas` on 4 CPUs for the
  baseline; the first warm-up request took ~450 s). Keep
  `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=2400` and mount a persistent
  `TRITON_CACHE_DIR` so later starts reuse the compiled kernels.
- Other Qwen3.6 formats are not usable on sm_61/TP=8: AWQ-MoE is rejected
  below CC 75, compressed-tensors W4A16 MoE computes zero `w2` groups at TP=8,
  GGUF is unsupported, and full BF16/FP16 (~72 GB) does not fit disk/VRAM.

Measured on real sm_61 (2027-01-01, `TRITON_ATTN`, image
`vllm-pascal:17-sm61-test`):

| Metric | Result |
|---|---|
| Startup | health 395 s, model load 186.2 s, engine init 23.5 s |
| KV cache | 0.87 GiB / 22,848 tokens, block size 272 |
| Peak GPU memory | 6,909 MiB of 8,192 MiB per GPU |
| Max concurrency @ 8192 | 9.88x (no prefix) / 9.08x (prefix); accounting only, not stress-tested |
| Warm request (58 tokens, temp 0, no thinking) | TTFT 1.333 s, wall 36.990 s, 1.625 tok/s decode |
| Needle answers, 1,715 / 3,393 / 4,872 tokens | `7641` greedy and sampled; TTFT 7.56 / 15.02 / 21.29 s |
| Tool calling (`qwen3_coder`) | `finish_reason=tool_calls`, `get_weather {"city":"Paris"}` (greedy 23.274 s, sampled 19.005 s) |
| Reasoning (`qwen3`) | `message.reasoning` / `message.content` separated; 2+2=4 with sampling |
| Prefix cache hit, 3,393 tokens | cached 3,264; TTFT 30.206 → 2.635 s, wall 33.036 → 4.803 s, answer `7641` |
| Prefix cache hit, 4,624 tokens | TTFT 8.898 → 3.064 s, answer `7641` |

Default `CUDA_PAGED_ATTN` re-validation after #16 (same checkpoint, TP=8, **no
`--attention-backend` flag**, prefix caching ON, image
`vllm-pascal:16-sm61-test`, vllm `0.1.dev14662+g1c8b32bc7`, torch
`2.10.0+cu126`): health 396 s, model load 185.08 s (weights 168.5 s), KV
0.87 GiB / 22,848 tokens, block 272, peak 6,911 MiB of 8,192 MiB per GPU;
coherent Hello / sky / France / raw France / Germany; needle `7641` at
1,715 / 3,393 / 4,872 tokens (greedy and sampled); tool calls parse
(`finish_reason=tool_calls`, `get_weather {"city":"Paris"}`, thinking off
greedy and sampled; sampled thinking also parsed); prefix-cache hits:
3,393-token run 2 `cached_tokens=3264`, TTFT 2.842 s → `7641`; 4,872-token
run 2 `cached_tokens=4624` → `7641`; tool repeat `cached_tokens=272`, parsed;
warm sky request (~62 tokens, temperature 0, no thinking) TTFT 1.392 s,
decode 1.528 tok/s, wall 41.98 s (vs #17 `TRITON_ATTN` 1.333 s / 1.625 tok/s /
36.99 s, 58 tokens; the #16 run had prefix caching ON). Caveat: the greedy
thinking-mode tool call hit `max_tokens=400` (the thinking trace was cut
mid-tool-call at 264.9 s; #17's greedy thinking run finished in ~105 s) — a
budget/length anomaly, not a correctness failure; the sampled thinking tool
call worked. Details:
[docs/pascal-attention-swa-backports.md](docs/pascal-attention-swa-backports.md).

Known caveats: the first request after startup pays extra latency (e.g. 18.1 s
vs 7.3/7.0 s, identical content; cause not investigated), and long-context
prefill is slow. Details, controls and the root-cause diagnosis are in
[docs/pascal-fla-gdn-feasibility.md](docs/pascal-fla-gdn-feasibility.md).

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
curl http://127.0.0.1:8023/health
curl http://127.0.0.1:8023/v1/models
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
- Quantization on Pascal (merged in #15): AWQ dense (via `awq_dequantize + torch.matmul` on CC < 7.5) and compressed-tensors WNA16 dense (Exllama) are validated on real sm_61 with `--dtype half`; AWQ-backed MoE is rejected below CC 75 and WNA16 MoE is selection-only/unverified E2E; see [docs/pascal-quantization-feasibility.md](docs/pascal-quantization-feasibility.md).
- Qwen3.6-35B-A3B on 8x P104-100 (#17; default backend fixed by #16, merged at `34e79bd7f`): the default `CUDA_PAGED_ATTN` backend now works for Qwen3.5-family hybrid GDN models on sm_61 (the #16 fix writes the hybrid attention/Mamba KV cache via the stride-aware `triton_reshape_and_cache_flash`); `--attention-backend TRITON_ATTN` remains a working alternative. Prefix caching works with `--mamba-cache-mode align`; only the GPTQ-Int4 checkpoint is viable on sm_61 at TP=8; see [docs/pascal-fla-gdn-feasibility.md](docs/pascal-fla-gdn-feasibility.md) and [docs/pascal-attention-swa-backports.md](docs/pascal-attention-swa-backports.md). The canonical `vllm-pascal:5-sm61` image rebuilt from merged `main` at `34e79bd7f` is `2f4c9d849386` (vllm `0.1.dev14666+g34e79bd7f.d20270102`).
- Sliding-window attention (SWA) on `CUDA_PAGED_ATTN` is memory-bounded and window-correct as of #16 (merged at `34e79bd7f`): the unreachable dense O(N²)-mask fast path is removed, SWA layers route through `chunked_prefill_paged_decode` (sm_61-tiled Triton prefix-prefill kernel or bounded online-softmax fallback; Triton 2D paged-attention decode with `SLIDING_WINDOW` or bounded key-tiled fallback), and the window-size off-by-one is fixed (`window_left + 1`). Validated E2E on real sm_61 with `hf_overrides` window 512; see [docs/pascal-attention-swa-backports.md](docs/pascal-attention-swa-backports.md).
- The validated path is vLLM serving plus Qwen3-ASR transcription / realtime transcription on P40, Voxtral Mini 4B Realtime serving on P40, MinerU2.5 document parsing on P40, 256K-context serving of Qwen3-4B-Instruct-2507 on 8x P104-100, and Qwen3.6-35B-A3B serving on 8x P104-100 (default `CUDA_PAGED_ATTN` after #16, or `--attention-backend TRITON_ATTN`).
- Browser microphone capture still requires `localhost` or `HTTPS`; that is a browser security rule, not a vLLM limitation.

## About vLLM

This repository is a Pascal (`sm_61`) build of [vLLM](https://github.com/vllm-project/vllm). Learn more at the [vLLM website](https://vllm.ai) and the [vLLM documentation](https://docs.vllm.ai). If you use vLLM in your research, please cite the [paper](https://arxiv.org/abs/2309.06180).
