# Pascal (`sm_61`) RAM offload benchmark harness (#18)

Reproducible benchmark harness for the ticket #18 spike
("Pascal (sm_61) RAM Offloading, MoE Expert Offloading & Storage Streaming
Feasibility"). It starts a `vllm serve` container with the requested offload
backend/flags, waits for `/health`, runs `vllm bench serve` from the same image
against it, records server logs / VRAM / result JSON, and removes both
containers.

Validated on **`frankenrig`** (8× P104-100 8 GB, CC 6.1, 4 CPUs, 62 GiB host
RAM, PCIe Gen1 ×4 per GPU ~0.81 GB/s H2D, SATA SSD `/data` ~0.52 GB/s).
The #18 spike used two historical branch images:
**`vllm-pascal:18-offload`**
(`1c26e4e62`, includes the Batch 1 offloader backports, the adapted `#62054`
host-resident MoE sorted path and the `torch_utils.py` `-> None` custom-op
registration fix) and **`vllm-pascal:18-offload-moefix`** (`d00d3119a`, adds
the fixed-length tuple custom-op fix required by the Qwen1.5-MoE phase-2
rows). The harness default is the canonical recipe tag
**`vllm-pascal:5-sm61`**; rebuild it from this branch or `main` at
**>= `d00d3119a`** before running (older `5-sm61` images also predate the #2
eager-compile fixes):

```bash
docker build -f docker/Dockerfile.pascal -t vllm-pascal:5-sm61 .
```

To rerun against the historical spike images instead, set
`IMG=vllm-pascal:18-offload-moefix` (Qwen1.5-MoE rows) or
`IMG=vllm-pascal:18-offload` (dense and granite phase-1 rows).

## Files

| File | Purpose |
|---|---|
| `pascal_offload_bench.sh` | `run` one scenario, `matrix` (the #18 scenario list), `summarize` |
| `summarize.py` | Parses `logs/*.cmd`, `*.status`, `*.server.log`, `*.vram-load.csv` and `results/*.json` into a markdown table |

## Usage

On the benchmark host (frankenrig; needs Docker, `curl`, `nvidia-smi` and the
model checkpoints under `/data/models`):

```bash
# Rebuild the default image from branch/main HEAD >= d00d3119a first (see above)
export IMG=vllm-pascal:5-sm61
export MODELS=/data/models
export BENCH_DIR=$HOME/al18-bench

# Entire matrix (phase1 = local checkpoints, phase2 = downloaded Qwen2.5-7B and
# Qwen1.5-MoE; run only when those downloads completed cleanly):
tools/pascal_offload_bench/pascal_offload_bench.sh matrix phase1
tools/pascal_offload_bench/pascal_offload_bench.sh matrix phase2

# Qwen1.5-MoE scenarios need branch HEAD >= d00d3119a (see above). A rebuilt
# vllm-pascal:5-sm61 works as-is; the #18 run used this separate historical tag:
IMG=vllm-pascal:18-offload-moefix tools/pascal_offload_bench/pascal_offload_bench.sh \
  matrix qmoe-tp8-base qmoe-tp8-uva qmoe-tp8-pref qmoe-tp8-base-c4 \
  qmoe-tp8-uva-c4 qmoe-tp8-pref-c4 qmoe-tp1-resident qmoe-tp1-uva qmoe-tp1-pref

# Or explicit scenarios / a single one:
tools/pascal_offload_bench/pascal_offload_bench.sh matrix granite-uva q3b-base
tools/pascal_offload_bench/pascal_offload_bench.sh run \
  --tag q3b-uva1 --port 18201 --gpus device=0 \
  --model Qwen2.5-3B-Instruct --name q3b --util 0.90 \
  -- --offload-backend uva --cpu-offload-gb 1

# Markdown summary table (reads $BENCH_DIR/logs and $BENCH_DIR/results):
tools/pascal_offload_bench/pascal_offload_bench.sh summarize
```

`run` options: `--tag --port --gpus --model --name --util` (required),
`--input-len` (16), `--output-len` (8), `--num-prompts` (4), `--concurrency`
(1), `--warmups` (0), `--startup-timeout` (1200 s), `--client-timeout`
(1200 s), `--memlock`, `--extra-env KEY=VALUE`, and after `--` any extra
`vllm serve` flags (`--tensor-parallel-size 8`,
`--offload-backend {uva,prefetch}`, ...).

Outputs (under `$BENCH_DIR`):

- `logs/<tag>.cmd` — image, model, GPUs, util, bench parameters, extra env and serve flags
- `logs/<tag>.status` — `health_ok`, `startup_seconds`, `client_rc`, `bench_seconds`
- `logs/<tag>.server.log` — full server log (offloader/attention/MoE/KV lines, errors)
- `logs/<tag>.client.log` — `vllm bench serve` stdout/stderr
- `logs/<tag>.vram-load.csv`, `logs/<tag>.vram-run.csv` — `nvidia-smi` VRAM per GPU
- `logs/<tag>.mem-load.txt`, `logs/<tag>.mem-run.txt` — `free -m` host RAM
- `results/<tag>.json` — `vllm bench serve --save-result` JSON

## Scenario matrix

Server flags common to every scenario: `--dtype half --enforce-eager
--max-model-len 2048 --max-num-batched-tokens 256`, `VLLM_WORKER_MULTIPROC_METHOD=spawn`,
`--shm-size 4g`, `--network host`, `-v /data/models:/models:ro`.
Client: `vllm bench serve --backend vllm --base-url http://127.0.0.1:<port>
--dataset-name random --random-input-len 16 --random-output-len <out>
--num-prompts <n> --max-concurrency <c> --ignore-eos --seed 0
--percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99
--save-result`.

Phase 1 (local checkpoints):

| tag | model | TP | backend / flags | util | in/out | prompts | conc |
|---|---|---|---|---|---|---|---|
| `q3b-base` | Qwen2.5-3B-Instruct | 1 | resident | 0.95 | 16/8 | 4 | 1 |
| `q3b-uva1` | Qwen2.5-3B-Instruct | 1 | `uva --cpu-offload-gb 1` | 0.90 | 16/8 | 4 | 1 |
| `q3b-pref-s2` | Qwen2.5-3B-Instruct | 1 | `prefetch --offload-group-size 9 --offload-num-in-group 2 --offload-params gate_up_proj down_proj --offload-prefetch-step 2` | 0.90 | 16/8 | 4 | 1 |
| `q3b-pref-s1` | Qwen2.5-3B-Instruct | 1 | same, `--offload-prefetch-step 1` | 0.90 | 16/8 | 4 | 1 |
| `granite-base` | granite-3.1-3b-a800m-instruct | 1 | resident | 0.90 | 16/8 | 4 | 1 |
| `granite-uva` | granite-3.1-3b-a800m-instruct | 1 | `uva --cpu-offload-gb 7 --cpu-offload-params experts` | 0.90 | 16/8 | 4 | 1 |
| `granite-pref-all` | granite-3.1-3b-a800m-instruct | 1 | `prefetch --offload-group-size 8 --offload-num-in-group 8 --offload-params experts --offload-prefetch-step 2` | 0.90 | 16/4 | 2 | 1 |
| `granite-pref-part` | granite-3.1-3b-a800m-instruct | 1 | same, `--offload-num-in-group 2` | 0.90 | 16/8 | 4 | 1 |
| `granite-tp8-base` | granite-3.1-3b-a800m-instruct | 8 | resident | 0.90 | 16/8 | 4 | 1 |
| `granite-tp8-uva` | granite-3.1-3b-a800m-instruct | 8 | `uva --cpu-offload-gb 1 --cpu-offload-params experts` | 0.90 | 16/8 | 4 | 1 |
| `granite-tp8-pref` | granite-3.1-3b-a800m-instruct | 8 | `prefetch --offload-group-size 4 --offload-num-in-group 2 --offload-params experts --offload-prefetch-step 2` | 0.90 | 16/8 | 4 | 1 |
| `granite-tp8-*-c4` | granite-3.1-3b-a800m-instruct | 8 | as above, `--max-concurrency 4` | 0.90 | 16/8 | 4 | 4 |

Phase 2 (downloaded checkpoints, run after the downloads completed cleanly):

| tag | model | TP | backend / flags | util | in/out | prompts | conc |
|---|---|---|---|---|---|---|---|
| `7b-tp1-resident` | Qwen2.5-7B-Instruct | 1 | resident (expected OOM) | 0.95 | 16/4 | 2 | 1 |
| `7b-tp1-pref-4n3` | Qwen2.5-7B-Instruct | 1 | `prefetch --offload-group-size 4 --offload-num-in-group 3 --offload-params gate_up_proj down_proj --offload-prefetch-step 2` (expected OOM at sampler warmup) | 0.90 | 16/4 | 2 | 1 |
| `7b-tp1-pref-s2` | Qwen2.5-7B-Instruct | 1 | `prefetch --offload-group-size 4 --offload-num-in-group 4 --offload-params gate_up_proj down_proj --offload-prefetch-step 2 --max-num-seqs 4` | 0.80 | 16/4 | 2 | 1 |
| `7b-tp1-uva` | Qwen2.5-7B-Instruct | 1 | `uva --cpu-offload-gb 9 --cpu-offload-params gate_up_proj down_proj` | 0.90 | 16/4 | 2 | 1 |
| `7b-tp8-invalid` | Qwen2.5-7B-Instruct | 8 | resident (rejected: 28 attention heads not divisible by 8) | 0.90 | 16/4 | 2 | 1 |
| `7b-tp4-base` | Qwen2.5-7B-Instruct | 4 | resident (largest valid TP that fits: 4×8 GB) | 0.90 | 16/8 | 4 | 1 |
| `qmoe-tp8-base` | Qwen1.5-MoE-A2.7B-Chat | 8 | resident | 0.90 | 16/8 | 4 | 1 |
| `qmoe-tp8-uva` | Qwen1.5-MoE-A2.7B-Chat | 8 | `uva --cpu-offload-gb 4 --cpu-offload-params experts` | 0.90 | 16/8 | 4 | 1 |
| `qmoe-tp8-pref` | Qwen1.5-MoE-A2.7B-Chat | 8 | `prefetch --offload-group-size 1 --offload-num-in-group 1 --offload-params experts --offload-prefetch-step 2` (expected host OOM, see below) | 0.90 | 16/4 | 2 | 1 |
| `qmoe-tp8-pref-pin` | Qwen1.5-MoE-A2.7B-Chat | 8 | pinned fallback: `prefetch --offload-group-size 2 --offload-num-in-group 1 --offload-params experts --offload-prefetch-step 2` (12/24 layers) | 0.90 | 16/4 | 2 | 1 |
| `qmoe-tp8-pref-nopin` | Qwen1.5-MoE-A2.7B-Chat | 8 | full all-expert prefetch with `-e VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1` (pageable CPU storage) | 0.90 | 16/4 | 2 | 1 |
| `qmoe-tp8-pref-nopin-c4` | Qwen1.5-MoE-A2.7B-Chat | 8 | as `qmoe-tp8-pref-nopin`, `--max-concurrency 4` | 0.90 | 16/4 | 4 | 4 |
| `qmoe-tp8-*-c4` | Qwen1.5-MoE-A2.7B-Chat | 8 | as above, `--max-concurrency 4` | 0.90 | 16/8 (4) | 4 | 4 |
| `qmoe-tp1-resident` | Qwen1.5-MoE-A2.7B-Chat | 1 | resident (expected OOM) | 0.95 | 16/2 | 1 | 1 |
| `qmoe-tp1-uva` | Qwen1.5-MoE-A2.7B-Chat | 1 | `uva --cpu-offload-gb 25 --cpu-offload-params experts` | 0.90 | 16/4 | 1 | 1 |
| `qmoe-tp1-pref` | Qwen1.5-MoE-A2.7B-Chat | 1 | `prefetch --offload-group-size 1 --offload-num-in-group 1 --offload-params experts --offload-prefetch-step 2` (expected host OOM, see below) | 0.90 | 16/2 | 1 | 1 |
| `qmoe-tp1-pref-pin` | Qwen1.5-MoE-A2.7B-Chat | 1 | pinned fallback: `prefetch --offload-group-size 2 --offload-num-in-group 1 --offload-params experts --offload-prefetch-step 2` (12/24 layers; expected GPU OOM, 15 GiB resident > 8 GB) | 0.90 | 16/2 | 1 | 1 |
| `qmoe-tp1-pref-nopin` | Qwen1.5-MoE-A2.7B-Chat | 1 | full all-expert prefetch with `-e VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1 --max-num-seqs 4` | 0.70 | 16/2 | 1 | 1 |

### Notes on expected failures (measured on frankenrig)

- `7b-tp8-invalid`: Qwen2.5-7B has 28 attention heads and 4 KV heads; TP=8 is
  rejected at config validation (`Total number of attention heads (28) must be
  divisible by tensor parallel size (8)`). `7b-tp4-base` is the largest valid
  TP and fits resident on 4 GPUs.
- `7b-tp1-resident`: `torch.OutOfMemoryError` while loading the model
  (14.2 GiB weights on one 8 GB P104).
- `7b-tp1-pref-4n3`: 21/28 MLP layers offloaded (8.55 GB) leaves 6.24 GiB
  resident + 0.81 GB static pool → OOM (`Tried to allocate 298.00 MiB`) while
  warming up the sampler with 256 dummy requests. `7b-tp1-pref-s2` offloads
  all 28 MLP layers (11.4 GB) and starts.
- `qmoe-tp1-resident`: same OOM as 7B (28.6 GB weights on one P104).
- `qmoe-tp1-pref`: pinned all-expert prefetch on TP=1 needs 23.2 GiB of pinned
  CPU storage; the pre/post weight-load copies plus torch's cached host blocks
  push `VLLM::EngineCore` to ~25 GB anon + ~38 GB shmem and the kernel OOM-kills
  it on the 62 GiB host.
- `qmoe-tp1-pref-pin`: halving the offload (12/24 layers, 12.4 GB) leaves
  15 GiB of weights resident on an 8 GB P104 → GPU OOM while loading the model.
  TP=1 requires all 24 layers offloaded.
- `qmoe-tp1-pref-nopin` without `--max-num-seqs 4`: 3.47 GiB model + 1.93 GiB
  static pool leaves no room for the default 256-request sampler warmup
  (`torch.OutOfMemoryError: ... Tried to allocate 92.00 MiB`, 67 MiB free).
  With `--max-num-seqs 4` but util 0.90 it then OOMs allocating the KV cache
  (150.00 MiB): the 2.08 GB/tp1 static pool is not fully reflected in the
  reported `Available KV cache memory: 3.49 GiB` (only ~2 GiB was free).
  util 0.70 leaves enough real headroom.
- `7b-tp1-pref-s2`: with the default `--max-num-seqs 256`, model 3.57 GiB +
  pool 0.81 GB + `Available KV cache memory: 2.09 GiB` leaves 23 MiB free and
  the sampler warmup OOMs requesting 446 MiB. With `--max-num-seqs 4` at util
  0.90 the reported KV grows to 3.44 GiB but only ~3.2 GiB is actually free
  (the 0.76 GiB static pool is not counted in the reported KV memory), so KV
  allocation OOMs requesting 126 MiB. The matrix uses util 0.80.
- `qmoe-tp8-pref` / `qmoe-tp8-pref-c4`: full all-expert prefetch on TP=8 pins
  2.9 GiB/rank × 8 ranks = 23.2 GiB host RAM, and torch's caching host
  allocator additionally retains the pinned blocks created by the
  post-load re-pinning pass; the 62 GiB host hits global OOM and the kernel
  kills a `VLLM::Worker_TP*` process (`Out of memory: Killed process ...`).
  Use the `-pin` partial or `-nopin` pageable variants above.

## Interpreting the output

`summarize.py` extracts from each server log:

- `Offloader set to UVAOffloader|PrefetchOffloader`
- `Total CPU offloaded parameters: <GiB>` (UVA) or
  `[PrefetchOffloader] Initialized N modules. Total GPU memory saved: <GB>, Static buffer pool: <GB> (...)`
- `Using TRITON backend for Unquantized MoE` (granite)
- `Using <backend> attention backend` (`CUDA_PAGED_ATTN` on sm_61)
- `Model loading took <GiB> memory` / `Available KV cache memory: <GiB>`
- error lines (OOM, `No available memory for the cache blocks`, ...)

`nvidia-smi memory.used` stays near `--gpu-memory-utilization × 8 GB` after
load because vLLM assigns memory freed by offloading to the KV cache; the
offload win shows up in `Model loading took X GiB` and in
`Available KV cache memory`/`GPU KV cache size`, not in total VRAM used.

Offload adds PCIe traffic per forward pass, so throughput is bounded by the
measured link: ~0.81 GB/s host→device and ~0.84 GB/s device→host per GPU
(aggregate ~4.4–5.1 GB/s pinned across 8 GPUs), UVA reads/writes at the same
rate. See the #18 issue comments for the raw measured results and
[`docs/pascal-offload-feasibility.md`](../../docs/pascal-offload-feasibility.md)
for the full results matrix, interpretation and go/no-go envelopes.
