# Pascal (sm_61) RAM offloading, MoE expert offloading & storage streaming feasibility (#18)

Spike report for ticket #18. All measurements were taken on **`frankenrig`**
(8× NVIDIA Tesla P104-100, CC 6.1, 62 GiB host RAM) on 2027-01-01 UTC with
branch `18-pascal-offload-feasibility` (base `main` `69c820bee`). Figures marked
**(projected)** are estimates derived from the measured constants in this
document; everything else is measured. Raw evidence (probe scripts, server and
client logs, `nvidia-smi`/`free` captures, result JSONs) is attached to the
[#18 issue comments](#8-evidence-index) and was staged under
`.tmp-dsh/{hw-baseline,validation,bench}/` in the #18 worktree at the time of
writing (untracked).

## 1. Scope, branch and images

Branch `18-pascal-offload-feasibility` adds the following commits on top of
`main` (`69c820bee`, which already contains the #2 256K-context work through
`553ffa3f0`/`8b74299f5`). The work is merged into `main` at merge commit
`a51c34443` (branch tip `39dd57346`; this doc-sync commit follows the merge).
The table below lists the six code/tool commits; docs and review follow-ups
(`7cb2e393c`, `eaacafe41`, `39dd57346`) are on the same branch.

| Commit | Subject | Effect |
|---|---|---|
| `9ec9e8798` | `model_executor: backport Batch 1 offloader fixes from upstream (#18)` | upstream `#37699`, `#37178`, `#40432`, `#54975` |
| `e26d8508a` | `fused_moe: force sorted path for UVA host-resident expert weights (#18)` | adapted upstream `#62054` |
| `1c26e4e62` | `utils: register custom ops with a -> None return annotation (#18)` | `torch_utils.py` custom-op `NoneType` fix |
| `d00d3119a` | `utils: keep fixed-length tuple return annotations for custom ops (#18)` | `torch_utils.py` fixed-length tuple return fix |
| `ec95b2794` | `tools: add sm_61 RAM offload benchmark harness (#18)` | `tools/pascal_offload_bench/` |
| `63f71e7b6` | `tools: tune TP=1 prefetch benchmark util for static-pool headroom (#18)` | harness util tuning for `7b-tp1-pref-s2` |

Images built on `frankenrig` for this spike:

| Image | Branch commit | Used for |
|---|---|---|
| `vllm-pascal:18-offload` | `1c26e4e62` | dense, granite and Qwen2.5-7B benchmark rows |
| `vllm-pascal:18-offload-moefix` | `d00d3119a` | Qwen1.5-MoE benchmark rows (adds the fixed-length tuple annotation fix; shared-expert `moe_forward_shared` otherwise fails at startup) |

**Stale-image warning:** images built before the #2 merge (e.g. `bf7289df1`
(#12)) **predate the #2 eager-compile fixes** that are already in `main`. On
sm_61 such an image reports
`current_platform.get_compile_backend() == "inductor"` and TP=8 startup fails
with `GPUTooOldForTriton`. **Rebuild `vllm-pascal:5-sm61` from `main` before
using it for Pascal offload work**; the `5-sm61` tag on `frankenrig` was
rebuilt from merged `main` (`a51c34443`) on 2027-01-01 and again from merged
`main` at `5cd0561c4` after #15 (image `8c268d3f0fb6`, native key
`sha256-c2b96af3f3190fed`; see
[docs/pascal-quantization-feasibility.md](pascal-quantization-feasibility.md)
§2.6.3).

Validation ran before `18-offload` existed, using `vllm-pascal:2-sm61-256k` /
`-test` (built from `553ffa3f0`) with the five branch runtime files bind-mounted
read-only over the installed package (sha256 verified). Benchmark rows used the
two `18-offload*` images above.

## 2. frankenrig hardware baseline

Measured 2027-01-01 UTC on `frankenrig` (kernel `6.8.0-163-generic`, NVIDIA
driver `580.196.11`). Raw probe output and scripts are under
`.tmp-dsh/hw-baseline/`; the full write-up is the
[#18 hardware baseline comment](https://github.com/ggeorgovassilis/vllm-pascal/issues/18#issuecomment-8276800467).

| Item | Measured value |
|---|---|
| Host CPU | Intel Xeon E5-2620 v2 @ 2.10 GHz, **4 logical CPUs online** (2 sockets × 2 cores, 1 thread/core) |
| Host RAM | **62 GiB** (65,785,208 kB), **0 swap**, ~61 GiB available idle |
| NUMA | 1 node (node0: CPUs 0–3); PCI `numa_node=-1` for all GPUs → not a factor |
| GPUs | 8× NVIDIA Tesla P104-100, 8 GiB, **CC 6.1** |
| PCIe link (all 8 GPUs) | **Gen1 ×4**: endpoint LnkCap = LnkSta = 2.5 GT/s ×4; root-port LnkCap 8 GT/s ×8, LnkSta 2.5 GT/s ×4 |
| PCIe topology | No switches; no active IOMMU. GPUs 0–3 on root complex `0000:00`, GPUs 4–7 on `0000:80` |
| P2P | `nvidia-smi topo -p2p r`: OK within 0–3 and within 4–7, **TNS across** the two root complexes; `topo -m`: `PHB` within group, `NODE` across; no NVLink |
| Pinned H2D/D2H, single GPU 0 (256 MiB) | **0.8145 / 0.8393 GB/s** median (64 MiB: 0.8143 / 0.8391) |
| Pinned 8-GPU aggregate (sum of per-GPU medians) | **5.018 GB/s H2D / 5.096 GB/s D2H** at 256 MiB (64 MiB: 5.063 / 5.075) |
| Pinned 8-GPU synchronized wall-window | **4.365–4.390 GB/s H2D / 3.558–3.568 GB/s D2H** (256 MiB) |
| Pageable 8-GPU aggregate | **~1.4–1.65 GB/s H2D / ~1.8–2.8 GB/s D2H** (sum of medians 1.61–1.65 / 2.48–2.81; wall-window 1.42–1.46 / 1.83–2.07); CPU-bound on 4 host CPUs |
| UVA on sm_61 | **Works**: `UnifiedAddressing=1`, `CanMapHostMemory=1`, host ptr == device ptr; kernel read 0.811–0.813 GB/s, write 0.839 GB/s; `torch.pin_memory()` and vLLM `get_cuda_view_from_cpu_tensor` work for both pinned and mapped branches |
| Pinned host allocations | `cudaHostAlloc` (Default and Mapped) succeeds to **32 GiB**; `torch.pin_memory()` to 8 GiB; 8×4 GiB concurrent OK; cost ≈0.82 s/GiB; host default `ulimit -l` 8,223,148 KiB (~7.8 GiB nominal) did not cap CUDA pinned allocations |
| Storage `/data` | **SATA SSD** (INTENSO 953.9 GiB, ext4, SATA 6 Gbps, ROTA=0; ~66 GiB free at baseline; shared `/dev/sdb1` with `/var/lib/docker`); **no NVMe device on this host** |
| Sequential read (O_DIRECT, 1 MiB blocks) | **520–527 MB/s** (8 runs, median ~522); 128 KiB blocks 429 MB/s |
| Random 4 KiB read (O_DIRECT, QD1) | **4.3–7.0k IOPS (18–29 MB/s)** |
| Random 4 KiB read (O_DIRECT, QD8) | **18.9–32.6k IOPS (77–134 MB/s)**, typically ~21–30k IOPS (~84–120 MB/s); long steady-state QD8 18.9k IOPS (77 MB/s) |
| Buffered 4 KiB random (page cache, 8 threads) | cold-ish 35.2k IOPS (144 MB/s); **warm 997k IOPS (4.1 GB/s)** — page-cache bound |

### 2.1 Methodology

- Host/NUMA: `lscpu`, `free`, `numactl --hardware`, `swapon --show`, `ulimit -l`.
- PCIe: `nvidia-smi --query-gpu=pcie.link.gen.max,...,pcie.link.width.current`
  plus root `lspci -vv` `LnkCap`/`LnkSta`; topology from `nvidia-smi topo -m`
  and `topo -p2p r`.
- Pinned/pageable bandwidth: torch 2.10.0+cu126 inside `vllm-pascal:5-sm61`,
  `gpu.copy_(cpu, non_blocking=...)` bracketed by CUDA events; 3 warmups then
  20 iters at 64 MiB / 10 at 256 MiB; GB/s = 10^9 B/s. Aggregate runs spawned 8
  processes (one per GPU), barrier-synchronized; both the sum of per-GPU medians
  and the synchronized wall-window aggregate are reported.
- UVA: device attributes via ctypes on `libcudart`; `cudaHostAlloc` +
  `cudaHostGetDevicePointer`; CUDA kernels compiled `-arch=sm_61` in the
  build-base image; `torch.pin_memory()` and `get_cuda_view_from_cpu_tensor`
  exercised end-to-end.
- Storage: fresh 2 GiB file on `/data` (O_DIRECT writes, deleted afterwards);
  sequential via `dd iflag=direct`; random 4 KiB via a host-native gcc/pthreads
  O_DIRECT reader (`fio` is not installed); buffered test with 8 threads. The
  disk is shared with Docker/containerd, 93% full and the test file was
  fragmented, so QD≥4 random numbers are noisy — treat QD8 as ~20–30k IOPS
  typical rather than a hard ceiling.

### 2.2 Implications

- **PCIe is the bottleneck.** Gen1 ×4 gives ~0.81 GB/s H2D / ~0.84 GB/s D2H
  per GPU and ~5 GB/s aggregate pinned across 8 GPUs. Against the recorded
  285 GB/s VRAM bandwidth per GPU (prior rigctl/clpeak measurement, not
  re-measured here), the host↔device link is ~0.25–0.3% of VRAM bandwidth
  (~350× slower per byte).
- **Pin host staging:** pageable copies collapse under 8-GPU concurrency; pinned
  allocation capacity is fine on this host (32 GiB single, 8×4 GiB concurrent).
- **UVA is viable on sm_61**, so no no-UVA fallback is required on this host.
- **Storage is SATA-SSD-bound** (~0.52 GB/s sequential, ~10× below the pinned
  8-GPU PCIe aggregate) and there is no NVMe.

## 3. Offloader audit and backports

The fork already shipped `UVAOffloader` (host-mapped zero-copy weights via
`get_cuda_view_from_cpu_tensor` / `cudaHostGetDevicePointer`) and
`PrefetchOffloader` (pinned CPU storage, `StaticBufferPool`, copy stream and
CUDA events, `wait_prefetch`/`start_prefetch` custom ops). `wrap_modules` is
called only from `make_layers`, and `mode` is hardcoded `"cpu"` in
`vllm/model_executor/offloader/base.py`.

### 3.1 Batch 1 backports (`#37699`, `#37178`, `#40432`, `#54975`)

| Upstream PR | Change landed | Commit |
|---|---|---|
| `#37699` | `should_pin_memory()` combines `is_pin_memory_available()` with `VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY`; used by prefetch allocation/assert/re-pin and UVA; exported from `offloader/__init__.py` | `9ec9e8798` |
| `#37178` | prefetch prunes parameters deleted by `process_weights_after_loading` (`_param_deleted` flag, guarded `sync_cpu_storage`) | `9ec9e8798` |
| `#40432` | `ParamInfo.num_bytes` uses `get_dtype_size` instead of `torch.finfo`, fixing integer/bool quantized dtypes under prefetch | `9ec9e8798` |
| `#54975` | `_get_next_prefetch_index` preserves static-buffer slot ownership when module count % `prefetch_step` ≠ 0 | `9ec9e8798` |

### 3.2 Adapted `#62054` and fork divergence

Upstream `#62054` ("Use the sorted fused-MoE path for host-resident expert
weights") was adapted in `e26d8508a`:

- `vllm/model_executor/layers/fused_moe/fused_moe.py` adds
  `_weights_host_resident(*weights) -> bool` (true when any weight carries
  `_vllm_is_uva_offloaded`). In `fused_experts_impl`, the naive
  `sorted_token_ids is None` fast path is now taken only when the weights are
  **not** host-resident; UVA host-resident experts go through
  `moe_align_block_size` / sorted token ids so each routed expert's host weights
  are read once per step instead of once per (token, expert) pair.
- **Fork divergence:** this fork has no `_prepare_expert_assignment` helper and
  no `experts/triton_moe.py`, and the modular unquantized `TritonExperts` /
  `TritonWNA16Experts` already always call `moe_align_block_size`. The naive
  path therefore exists only in the legacy `fused_experts_impl`, which covers
  `moe_wna16`, `experts_int8`, bitsandbytes, quark, compressed_tensors, arctic
  and minicpm callers. Unquantized MoE benchmarks take the sorted path with or
  without this change.
- Test: `tests/kernels/moe/test_moe.py::test_host_resident_weights_take_sorted_path`
  (`host_resident ∈ {False,True}` × `m ∈ {1,2,4}`, fp16, counts
  `moe_align_block_size` calls and compares output against `torch_moe`).

### 3.3 Two `torch_utils.py` custom-op annotation bugs (sm_61 / torch 2.10)

Both were found on the fork's torch 2.10 stack during sm_61 validation and
fixed on the branch:

1. **`-> None` return annotation lost custom-op registration** (`1c26e4e62`).
   `_normalize_op_func_annotations()` calls `typing.get_type_hints()`, which
   resolves `-> None` to `NoneType`; `torch.library.infer_schema` 2.10 rejects
   it and `direct_register_custom_op` catches the `ValueError` and skips
   registration. This silently dropped `wait_prefetch` and `start_prefetch`
   (prefetch) plus `fp8_gemm_nt_op` and `inplace_fused_experts`; the first
   prefetch forward then failed with `AttributeError: '_OpNamespace' 'vllm'
   object has no attribute 'wait_prefetch'`. The fix restores the plain `None`
   return annotation in `vllm/utils/torch_utils.py`.
2. **Fixed-length tuple return annotation flattened to `List`** (`d00d3119a`).
   `_normalize_infer_schema_annotation()` flattened a fixed-length
   `tuple[T, T]` return annotation to `List[T]`, so `moe_forward_shared` was
   registered as `-> Tensor[]`; torch then returned a list and Qwen2Moe's
   shared-expert path failed at startup in `DefaultMoERunner._reduce_output`
   (`assert len(trunc_sizes) == 1`). Fixed in `vllm/utils/torch_utils.py`; the
   fix is why all Qwen1.5-MoE benchmark rows use `18-offload-moefix`
   (`d00d3119a`).

### 3.4 Test coverage and validation summary

Fork-added/new tests:

- `tests/model_executor/offloader/test_base.py` — `should_pin_memory` env/
  platform matrix, package export, `UVAOffloader.pin_memory` respects the env.
- `tests/model_executor/offloader/test_prefetch.py` — slot-ownership table
  (`(3,1)…(3,4)`), `ParamInfo.num_bytes` for fp16/fp32/int8/int32/bool,
  deleted-param marking/pruning, pin-memory policy, plus two CUDA-gated tests
  (pinned allocation; unpinned storage accepted when pinning is disabled).
- `tests/utils_/test_torch_utils.py` — regression tests for the `-> None`
  return annotation (incl. `from __future__ import annotations`) and for the
  fixed-length tuple return annotation.
- `tests/kernels/moe/test_moe.py::test_host_resident_weights_take_sorted_path`
  — 6 parametrizations (`host_resident` × `m`), fp16.

Validation on real sm_61 (`frankenrig`, 2027-01-01):

- **23 offloader tests passed** on `vllm-pascal:2-sm61-256k-test` (21 CPU + the
  2 CUDA-gated tests executing on GPU); the same 23 pass on the stale
  `5-sm61-test` image.
- **6 MoE host-resident sorted-path tests passed** on `2-sm61-256k-test`; they
  fail on `5-sm61-test` only because that image's `torch_moe` reference hits
  `GPUTooOldForTriton` from the pre-#2 `inductor` backend.
- **Unquantized FusedMoE Triton works on sm_61** (granite TP=1 and TP=8 log
  `Using TRITON backend for Unquantized MoE`, no 48 KiB shared-memory failure).
- Serving matrix: every successful offload scenario produced the **same greedy
  outputs** as its matching resident baseline; no `--ulimit memlock=-1` and no
  `NCCL_P2P_DISABLE=1` workarounds were needed (default NCCL worked across both
  root complexes).
- `nvidia-smi memory.used` stays near the util budget after load (7.4–8.0 GiB
  per active GPU) because memory freed by offloading goes to the KV cache; the
  offload win is visible in `Model loading took` and `Available KV cache
  memory`.
- Full details: the
  [#18 validation comment](https://github.com/ggeorgovassilis/vllm-pascal/issues/18#issuecomment-8277655697)
  and [#18 torch_utils fix comment](https://github.com/ggeorgovassilis/vllm-pascal/issues/18#issuecomment-8277752938).

### 3.5 Other upstream PRs audited (not backported in #18)

- **Batch 2 / deferred:** `#53120` (VLM tower offload), `#75485` (host-resident
  params), `#62407` (param-identity refactor, needs absent `#62326`/`#62405`),
  `#55985` (fastsafetensors fit planner), `#71321` (runai TP=1 streaming), and
  `#67332` (open UVA pointer re-offload check; adopt when merged).
- **Track only / not applicable now:** `#67136` (online NVFP4, Blackwell),
  `#59958`/`#62847`/`#66464`/`#66941` (Qwen4Exp PLE/Engram, model absent),
  `#75967` and `#72056` (Nemotron Shortcut: MoE workspace/fusion during expert
  offload and GDP/SDSA setup; NVFP4 serving; model absent), `#51710` and
  `#66372` (open, large), `#73994`, `#77956` (no-UVA only), `#57215` (XPU),
  `#64670` (no target in fork), `#78141` (KV-offload FS, belongs with #14),
  `#66467`/`#63666` (RFC issues, not PRs).

## 4. Benchmark results

### 4.1 Method

All rows were measured on `frankenrig` on 2027-01-01 UTC. Server:
`vllm serve <model> --dtype half --enforce-eager --max-model-len 2048
--max-num-batched-tokens 256 --gpu-memory-utilization <util>` plus the listed
offload flags, `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `--shm-size 4g`,
`--network host`, `-v /data/models:/models:ro`. Client: `vllm bench serve
--backend vllm --base-url http://127.0.0.1:<port> --dataset-name random
--random-input-len 16 --random-output-len <out> --num-prompts <n>
--max-concurrency <c> --ignore-eos --seed 0 --save-result` (0 warmups). All
server logs show `CUDA_PAGED_ATTN`; MoE logs show `Using TRITON backend for
Unquantized MoE` with the default (non-tuned) P104 MoE config. Dense, granite
and Qwen2.5-7B rows used `vllm-pascal:18-offload` (`1c26e4e62`); Qwen1.5-MoE
rows used `vllm-pascal:18-offload-moefix` (`d00d3119a`).

Notes: `KV GiB` is the `Available KV cache memory` reported per worker/rank;
`load GiB` is `Model loading took` per worker/rank. `c=4` rows are marked in
the flags column. Rows with a reduced client workload (to bound runtime):
`granite-pref-all`, `7b-tp1-pref-s2`, `7b-tp1-uva`, `qmoe-tp8-pref-pin`,
`qmoe-tp8-pref-nopin` used 2 prompts × 4 output tokens;
`granite-tp8-pref-c4` and `qmoe-tp8-pref-nopin-c4` used 4 prompts × 4 output;
`qmoe-tp1-uva` used 1 prompt × 4 output; `qmoe-tp1-pref-nopin` used 1 prompt ×
2 output. All other rows produced 4 prompts × 8 output tokens, verified via
`total_output_tokens`.

### 4.2 Resident vs UVA vs Prefetch matrix (measured)

| tag | model | TP | flags | util | offloaded / saved | load GiB | KV GiB | out tok/s | TTFT ms | TPOT ms |
|---|---|---|---|---|---|---|---|---|---|---|
| `q3b-base` | Qwen2.5-3B | 1 | resident | 0.95 | — | 5.79 | 0.31 | 11.45 | 290 | 58 |
| `q3b-uva1` | Qwen2.5-3B | 1 | UVA `--cpu-offload-gb 1` | 0.90 | 1.0 GiB | 4.78 | 0.93 | 0.52 | 5785 | 1351 |
| `q3b-pref-s2` | Qwen2.5-3B | 1 | Prefetch g9/n2/s2 `gate_up_proj down_proj` | 0.90 | 8 mod, 1.0821 GB, pool 0.2705 GB | 4.78 | 0.93 | 0.75 | 2664 | 1145 |
| `q3b-pref-s1` | Qwen2.5-3B | 1 | same, step 1 | 0.90 | 8 mod, 1.0821 GB, pool 0.1353 GB | 4.78 | 0.93 | 0.74 | 2753 | 1159 |
| `7b-tp4-base` | Qwen2.5-7B | 4 | resident, `--gpus device=0..3` | 0.90 | — | 3.55 | 2.15 | 9.39 | 272 | 83 |
| `7b-tp1-pref-s2` | Qwen2.5-7B | 1 | Prefetch g4/n4/s2 `gate_up_proj down_proj --max-num-seqs 4` | 0.80 | 28 mod, 11.4064 GB, pool 0.8147 GB | 3.57 | 2.65 | 0.07 | 27649 | 9347 |
| `7b-tp1-uva` | Qwen2.5-7B | 1 | UVA `--cpu-offload-gb 9 --cpu-offload-params gate_up_proj down_proj` | 0.90 | 9.11 GiB | 5.10 | 0.57 | 0.03 | 105360 | 9153 |
| `granite-base` | granite-3.1-3b-a800m | 1 | resident | 0.90 | — | 6.17 | 0.39 | 1.84 | 2794 | 223 |
| `granite-uva` | granite | 1 | UVA `--cpu-offload-gb 7 --cpu-offload-params experts` | 0.90 | 5.62 GiB | 0.54 | 6.01 | 0.44 | 8838 | 1338 |
| `granite-pref-all` | granite | 1 | Prefetch g8/n8/s2 experts | 0.90 | 32 mod, 6.0398 GB, pool 0.3775 GB | 0.54 | 6.01 | 0.12 | 18248 | 4985 |
| `granite-pref-part` | granite | 1 | Prefetch g8/n2/s2 experts | 0.90 | 8 mod, 1.5099 GB, pool 0.3775 GB | 4.76 | 1.79 | 0.48 | 5412 | 1599 |
| `granite-tp8-base` | granite | 8 | resident | 0.90 | — | 0.82 | 5.74 | 0.90 | 3464 | 779 |
| `granite-tp8-uva` | granite | 8 | UVA `--cpu-offload-gb 1 --cpu-offload-params experts` | 0.90 | 0.7 GiB/rank | 0.08 | 6.47 | 0.77 | 4053 | 899 |
| `granite-tp8-pref` | granite | 8 | Prefetch g4/n2/s2 experts | 0.90 | 16 mod, 0.3775 GB/rank, pool 0.0472 GB | 0.45 | 6.10 | 0.72 | 3431 | 1095 |
| `granite-tp8-base-c4` | granite | 8 | resident, c=4 | 0.90 | — | 0.82 | 5.74 | 0.60 | 34264 | 2655 |
| `granite-tp8-uva-c4` | granite | 8 | UVA experts, c=4 | 0.90 | 0.7 GiB/rank | 0.08 | 6.47 | 0.55 | 35928 | 3121 |
| `granite-tp8-pref-c4` | granite | 8 | Prefetch g4/n2/s2 experts, c=4 | 0.90 | 16 mod, 0.3775 GB/rank | 0.45 | 6.10 | 0.31 | 34267 | 5895 |
| `qmoe-tp8-base` | Qwen1.5-MoE-A2.7B | 8 | resident | 0.90 | — | 3.37 | 2.25 | 1.18 | 2650 | 586 |
| `qmoe-tp8-uva` | Qwen1.5-MoE | 8 | UVA `--cpu-offload-gb 4 --cpu-offload-params experts` | 0.90 | 2.9 GiB/rank (23.2 GiB total pinned) | 0.45 | 5.16 | 0.67 | 5866 | 862 |
| `qmoe-tp8-pref-nopin` | Qwen1.5-MoE | 8 | Prefetch g1/n1/s2 experts + `VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1` | 0.90 | 24 mod, 3.1143 GB/rank, pool 0.2595 GB | 0.45 | 5.17 | 0.05 | 21412 | 18347 |
| `qmoe-tp8-pref-pin` | Qwen1.5-MoE | 8 | Prefetch g2/n1/s2 (12/24 layers, pinned) | 0.90 | 12 mod, 1.5571 GB/rank, pool 0.2595 GB | 1.91 | 3.71 | 0.21 | 7093 | 4112 |
| `qmoe-tp8-base-c4` | Qwen1.5-MoE | 8 | resident, c=4 | 0.90 | — | 3.37 | 2.25 | 0.59 | 35111 | 2763 |
| `qmoe-tp8-uva-c4` | Qwen1.5-MoE | 8 | UVA experts, c=4 | 0.90 | 2.9 GiB/rank | 0.45 | 5.16 | 0.44 | 43287 | 4099 |
| `qmoe-tp8-pref-nopin-c4` | Qwen1.5-MoE | 8 | Prefetch g1/n1/s2 + nopin, c=4 | 0.90 | 24 mod, 3.1143 GB/rank | 0.45 | 5.17 | 0.12 | 58300 | 23768 |
| `qmoe-tp1-uva` | Qwen1.5-MoE | 1 | UVA `--cpu-offload-gb 25 --cpu-offload-params experts` | 0.90 | 23.2 GiB | 3.47 | 2.06 | 0.13 | 26473 | 1562 |
| `qmoe-tp1-pref-nopin` | Qwen1.5-MoE | 1 | Prefetch g1/n1/s2 experts + nopin `--max-num-seqs 4` | 0.70 | 24 mod, 24.9142 GB, pool 2.0762 GB | 3.47 | 1.91 | 0.03 | 70622 | 1.5* |

`*` `qmoe-tp1-pref-nopin` ran with `--random-output-len 2 / --num-prompts 1`;
the tool's TPOT collapses to 1.5 ms because both tokens arrived at ~70.6 s
(reported TTFT = E2E). Treat 70.6 s for 16 prompt + 2 output tokens as ~2
forwards × 24.9 GB pageable copies (~0.7 GB/s per forward).

### 4.3 Failures (captured, with root cause)

| scenario | result | root cause |
|---|---|---|
| `7b-tp1-resident` (util 0.95) | **FAIL 50s** | `torch.OutOfMemoryError: Tried to allocate 260 MiB`, GPU 7.92 GiB / 153 MiB free — 14.2 GiB fp16 weights cannot fit one P104. Offload enables TP=1 (prefetch 28/28 MLP layers: load 3.57 GiB, KV 2.65 GiB; UVA 9.11 GiB: load 5.10 GiB, KV 0.57 GiB). |
| `7b-tp8-invalid` | **FAIL 29s** | `Value error, Total number of attention heads (28) must be divisible by tensor parallel size (8)` (Qwen2.5-7B `qwen2` config). `7b-tp4-base` is the largest valid TP and is the resident reference (4×8 GB). |
| `7b-tp1-pref-4n3` (g4/n3, util 0.90) | **FAIL 170s** | 21/28 MLP layers (8.5548 GB) + pool 0.8147 GB left 6.24 GiB load; sampler warmup OOM (`Tried to allocate 298 MiB`, 157 MiB free). Fixed by offloading all 28 layers (g4/n4) and `--max-num-seqs 4`; at util 0.90 with `--max-num-seqs 4` the static pool is not fully counted in the reported KV (3.44 GiB reported, only ~3.2 GiB free) → KV allocation OOM (126 MiB); util 0.80 works. |
| `qmoe-tp1-resident` (util 0.95) | **FAIL 56s** | `torch.OutOfMemoryError: Tried to allocate 330 MiB`, 89 MiB free — 28.6 GB weights on one P104. Offload enables TP=1: UVA 23.2 GiB (load 3.47, KV 2.06) and pageable all-expert prefetch 24.91 GB (load 3.47, KV 1.91). |
| `qmoe-tp1-pref` (pinned g1/n1, util 0.90) | **FAIL 286s** | Host OOM-kill of `VLLM::EngineCore` (`anon-rss 25.0 GB + shmem-rss 38.4 GB`): 23.2 GiB pinned all-expert storage + non-pinned copies from post-weight-load processing + torch's cached pinned blocks exceed 62 GiB. |
| `qmoe-tp1-pref-pin` (pinned g2/n1 = 12/24 layers) | **FAIL 67s** | GPU OOM at model load (Tried 660 MiB, 103 MiB free): half the experts offloaded leaves ~15 GiB resident on an 8 GB P104. TP=1 requires all 24 layers offloaded. |
| `qmoe-tp8-pref` / `qmoe-tp8-pref-c4` (pinned g1/n1, util 0.90) | **FAIL 247s / 250s** | Host OOM-kill of `VLLM::Worker_TP*`: 2.9 GiB/rank pinned × 8 ranks = 23.2 GiB plus post-load pinned copies exceed the 62 GiB host. Fallbacks that ran: pageable all-expert (`-nopin`, 24 mod, 3.1143 GB/rank) and pinned 12/24 layers (`-pin`). |
| `qmoe-tp1-pref-nopin` at util 0.90 | OOM | With `--max-num-seqs 4`, sampler warmup passes but KV allocation fails (`Tried to allocate 150 MiB`, 83 MiB free): 2.08 GB static pool not fully reflected in reported KV (3.49 GiB at util 0.90); util 0.70 works. |
| `qmoe-tp8-base` on `18-offload` (`1c26e4e62`) | **FAIL 198s** | `AssertionError` in `DefaultMoERunner._reduce_output` (`assert len(trunc_sizes) == 1`): `_normalize_infer_schema_annotation` flattened fixed-length `tuple[T, T]` return annotations to `List[T]`, so `moe_forward_shared` was registered as `-> Tensor[]` and torch returned a list. Fixed in `d00d3119a` (branch HEAD); all Qwen1.5-MoE rows above use `vllm-pascal:18-offload-moefix`. |

### 4.4 Interpretation

Effective offloaded-traffic rate at conc 1 (delta TPOT vs the matching resident
row, measured nominal bytes per token):

| scenario | offloaded bytes / token | Δ TPOT vs resident | effective rate |
|---|---|---|---|
| Qwen2.5-3B TP=1 UVA 1.0 GiB | 1.0737 GB | +1.293 s | 0.83 GB/s |
| Qwen2.5-3B TP=1 prefetch step 2 | 1.0821 GB | +1.087 s | 1.00 GB/s |
| Qwen2.5-3B TP=1 prefetch step 1 | 1.0821 GB | +1.101 s | 0.98 GB/s |
| granite TP=1 UVA (routed top-8/40) | 1.208 GB | +1.115 s | 1.08 GB/s |
| granite TP=1 prefetch-all (all 40 experts) | 6.0398 GB | +4.762 s | 1.27 GB/s |
| granite TP=1 prefetch partial (8/32 layers) | 1.5099 GB | +1.376 s | 1.10 GB/s |
| Qwen2.5-7B TP=1 UVA | 9.11 GiB | +9.070 s | 1.07 GB/s |
| Qwen1.5-MoE TP=1 UVA (routed, no resident TP=1 baseline) | 1.66 GB | ~1.56 s | 1.06 GB/s |
| Qwen1.5-MoE TP=8 UVA (routed/rank) | 208 MB/rank | +0.276 s | 0.75 GB/s |

- **Measured decode cost:** ≈1.1–1.2 s per GiB of offloaded bytes read per
  token at TP=1 (effective 0.83–1.08 GB/s; prefetch-all up to 1.27 GB/s
  because overlap hides a few % of compute). All rows sit at the measured
  Gen1 ×4 pinned-link ceiling (~0.8–1.0 GB/s nominal bytes per GPU), so decode
  cost is predictable: **budget ≈1.1–1.2 s/GiB/token at TP=1**, or
  **≈0.15–0.25 s per GiB of total across-rank traffic at TP=8** for pinned
  traffic (aggregate ≈5 GB/s; pageable is ≈0.7 s/GiB total).
- **UVA selective vs prefetch-all experts:** granite TP=1 UVA moves only the
  top-8/40 routed experts (1.21 GB/token → 1.34 s/token); prefetch-all copies
  all 40 experts (6.04 GB/token → 4.99 s/token). With the `#62054` sorted path,
  **UVA is 3.7× faster than prefetch-all for MoE decode at conc 1.** At TP=8 the
  same ordering holds (UVA 0.90 vs prefetch partial 1.10 s/token; pageable
  all-expert prefetch 18.3 s/token).
- **UVA vs prefetch for dense:** at decode they are equivalent within ~15%
  (UVA 1.35 s vs prefetch 1.15 s for Qwen2.5-3B). The big difference is
  **prefill/TTFT**: UVA reads host weights inside the GEMM per M-tile, so a
  16-token prompt re-reads them ~4.3× (Qwen2.5-3B TTFT delta +5.5 s vs +1.29 s
  per decode token; 7B UVA TTFT 105 s ≈ 11.5× its 9.15 s decode step).
  Prefetch copies each offloaded tensor once per forward, so TTFT is
  independent of prompt length (Qwen2.5-3B prefetch TTFT delta +2.4 s ≈ 2.2×
  the decode copy; Qwen2.5-7B 27.6 s vs 9.3 s). **For prefill-heavy workloads
  prefetch is the better dense path; for MoE decode UVA (selective) is the
  better path.**
- **step 1 vs step 2:** Qwen2.5-3B prefetch `--offload-prefetch-step 2` vs `1`:
  1.145 vs 1.159 s/token (1.2% faster), TTFT 2.66 vs 2.75 s (pool 0.2705 vs
  0.1353 GB). With per-layer compute only ~1.6 ms on the P104, one intervening
  layer of overlap is worth almost nothing at TP=1; step 2 matters only where
  compute per layer is a meaningful fraction of copy time.
- **TP scaling / resident baseline:** resident Qwen2.5-3B TP=1 = 11.45 tok/s
  (TPOT 58 ms); Qwen2.5-7B TP=4 = 9.39 tok/s (TPOT 83 ms) and TP=1 is
  resident-OOM. Resident granite TP=1 = 1.84 tok/s, TP=8 = 0.90 tok/s
  (TPOT 0.78 s). **TP=8 does not speed up a single stream** (MoE prefill/decode
  is compute-bound in the sm_61 Triton/GEMM fp16 paths, not VRAM-bandwidth
  bound); TP=8 buys VRAM capacity (granite load 0.82 GiB/rank, KV 5.74 GiB/rank;
  Qwen1.5-MoE load 3.37 GiB, KV 2.25 GiB/rank), not latency.
- **Concurrency 4 does not amortize offload on this hardware.** For granite
  TP=8, c=4 prefill of 64 tokens takes 34.3 s (vs 3.46 s for 16 tokens), so TTFT
  dominates; resident throughput drops 0.90→0.60 tok/s, UVA 0.77→0.55, prefetch
  0.72→0.31. For Qwen1.5-MoE TP=8: base 1.18→0.59 tok/s, UVA 0.67→0.44,
  prefetch (pageable) 0.05→**0.12** tok/s. Only the pageable all-expert
  prefetch gains from batching (its fixed 3.11 GB/rank copy is amortized over 4
  tokens — 5.9 s/token vs 18.3 s/token); UVA's routed traffic also shrinks per
  token but its per-step latency grows ~3.5–4.7×. Batching therefore helps only
  when per-step offload traffic is the dominant cost, not when prefill/compute
  dominates.
- **Offload enables models that do not fit:** Qwen2.5-7B TP=1 (UVA 9.11 GiB or
  prefetch 28/28 MLP layers) and Qwen1.5-MoE TP=1 (UVA 23.2 GiB or pageable
  prefetch 24.9 GB) both go from resident-OOM to serving at ~0.03–0.13 tok/s.
  On this PCIe Gen1 ×4 rig, offload is a **capacity feature, not a speed
  feature**: the host↔device link is ~0.25–0.3% of the 285 GB/s VRAM
  bandwidth per GPU.
- **Prefetch host-memory amplification is a practical blocker on 62 GiB hosts:**
  full pinned prefetch of Qwen1.5-MoE exceeds host RAM at both TP=8 (23.2 GiB
  pinned across ranks) and TP=1 (23.2 GiB in one process) because the
  post-weight-load re-pinning plus non-pinned copies roughly double the pinned
  footprint (torch caching host allocator, `shmem-rss` 38 GB). Pageable
  (`VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1`) and partial-layer pinned
  variants are workable; pageable throughput drops to ~0.18 GB/s/rank (~1.45
  GB/s aggregate across 8 ranks).
- **Static-pool accounting gap:** `PrefetchOffloader`'s `StaticBufferPool`
  (0.76–2.08 GB) is not fully reflected in `Available KV cache memory`, so with
  a tight KV budget the server reports KV that does not physically fit and OOMs
  during KV allocation (`7b-tp1-pref-s2` at util 0.90, `qmoe-tp1-pref-nopin` at
  util 0.90). Lowering util (0.80 / 0.70) or `--max-num-seqs` works around it.
- **Sampler warmup** (default 256 dummy requests) allocates ~0.45 GiB beyond
  the profiling budget and OOMs any tight-budget prefetch config;
  `--max-num-seqs 4` avoids it.

Exact commands and the full scenario list are in
[`tools/pascal_offload_bench/README.md`](../tools/pascal_offload_bench/README.md).

## 5. Storage streaming feasibility

### 5.1 General `mode="disk"` layer streaming — no-go on frankenrig

`mode="disk"` is **not merged upstream** and there is no code target in the
fork: `vllm/model_executor/offloader/base.py` hardcodes `mode="cpu"` and
`_BaseParamOffloader.create` raises for any other mode. The #18 finding is that
general disk layer streaming is **not justified on frankenrig**:

- SATA sequential read is ~0.52 GB/s — **below** the per-GPU PCIe H2D of
  ~0.81 GB/s and ~10× below the ~5 GB/s pinned 8-GPU aggregate. A disk streamer
  would make an already PCIe-bound path slower.
- Every local checkpoint fits host RAM: the largest downloaded HF checkpoint is
  Qwen1.5-MoE at 28.6 GB against 62 GiB RAM. Disk streaming only becomes
  relevant for models larger than RAM, and no such checkpoint is present or
  loadable on this fork (Qwen4-35B-A3B and NemoChonk-95B-A7B are not ported).
- Projected cost from SATA (0.52 GB/s sequential, **projected**) compared with
  measured RAM-offload references:

| payload streamed from SATA | projected SATA time | measured RAM-offload reference |
|---|---|---|
| Qwen2.5-7B TP=1, 11.4 GB offloaded per forward (28/28 MLP layers) | **~22 s/forward** | 9.35 s/token prefetch (`7b-tp1-pref-s2`, TPOT 9347 ms) |
| Qwen1.5-MoE TP=1, 24.9 GB all experts | **~48 s/forward** | ~35 s/forward pageable prefetch (`qmoe-tp1-pref-nopin`: 70.6 s for 2 forwards) |

Revisit general disk streaming only on an **NVMe host** with a quantized model
that exceeds RAM.

### 5.2 Upstream PLE `disk_offload` (`#59958` / `#62847`) — no-go on this host

Upstream `#59958` adds `--engram-config '{"disk_offload": true}'` for qwen4_exp
and reads sparse hashed rows from checkpoint files through the OS page cache;
`#62847` adds host-staged rows when UVA is unavailable; `#66464`/`#66941` (open)
add batched O_DIRECT and prefill overlap. **The code targets are absent from
this fork** (`vllm/models/` and `vllm/config/engram.py` do not exist), so this
is a design/feasibility assessment, not a runnable path.

On frankenrig the SATA random 4 KiB rate is only **18–29 MB/s at QD1** and
**77–134 MB/s at QD8** (typically ~84–120 MB/s). A 20.5 GB PLE table that does
not fit in free page cache would therefore be **no-go on this host**: it needs
NVMe (not present) or the table resident in RAM. With the table warm in the
page cache, reads are memory-speed (buffered warm 997k IOPS, 4.1 GB/s) — that
is the "table in RAM" case, not disk streaming.

### 5.3 `PosixFSOffloadingWorker` (`#78141`)

`#78141` is the **KV-cache** filesystem offload worker (`vllm/v1/kv_offload/fs/`
absent in this fork), evaluated with #14; it is not weight streaming and has no
target here.

## 6. Go/no-go envelopes feeding #13/#19

### 6.1 Measured constants and projection formula

| constant | measured value |
|---|---|
| `BW_offload` per GPU | **0.8–1.0 GB/s** (pinned H2D 0.8145 / D2H 0.8393 GB/s; UVA kernel read 0.811–0.813 / write 0.839 GB/s; effective decode rates 0.83–1.08 GB/s) |
| Aggregate TP=8, pinned | **~5.0 GB/s** (sum of per-GPU medians 5.02–5.10; synchronized wall-window 3.56–4.39 GB/s) |
| Aggregate TP=8, pageable | **~1.5–2.5 GB/s** (sum of per-GPU medians 1.61–2.81; wall-window 1.42–2.07 GB/s) |
| Usable VRAM (8× P104-100) | util 0.90 ≈ **8×7.4 = 59 GB**; util 0.95 ≈ **8×7.8 = 62 GB** |
| Host RAM | **62 GiB**; safe pinned single-process budget **≤~25 GB** (observed ~2× prefetch host amplification; OOM already at 23.2 GiB pinned). `cudaHostAlloc` verified to 32 GiB |
| Host `ulimit -l` | ~7.8 GiB nominal; did not cap CUDA pinned allocations |
| SATA sequential / random 4K | 0.52 GB/s sequential; 18–29 MB/s (QD1) / 77–134 MB/s (QD8) random |

Decode projection:

```text
t_token ≈ TPOT_resident + B_offloaded_per_token / BW_offload
```

- `B_offloaded_per_token` is the bytes read from host memory per generated
  token by one GPU (the per-GPU share at TP=8); `BW_offload` = 0.8–1.0 GB/s.
- Equivalently, for TP=8 use total across-rank bytes with `BW_offload` =
  ~5 GB/s pinned (or ~1.5–2.5 GB/s pageable).
- This is a **decode** formula. Prefill/TTFT is worse for UVA (re-reads per
  M-tile) and prompt-length independent for prefetch; see §4.4.

### 6.2 Model-by-model envelopes (projected)

Model footprints and expert/active-parameter figures below are **planning
assumptions for #13/#19 (projected, not measured in #18)**; the P104 hardware
constants used in the arithmetic are the measured values in §6.1. The models are
not ported to this fork and not present on frankenrig.

**Qwen4-35B-A3B** — 35B total / 3B active MoE, 20B-class PLE table (20.5 GB),
2B MTP; ~39.7 GB FP8 body.

- fp16 body ≈70 GB, larger than both the 62 GiB host RAM and the 59–62 GB
  usable VRAM on the 8× P104-100 rig → **cannot be resident**; full body from
  SATA is impossible (~135 s/token projected).
- **Go only with a quantized body** (FP8 W8A16 software dequant or W4A16
  re-quant from #15) resident in 64 GB VRAM (+KV).
- If an 8-bit body is offloaded to host: active ~3B ≈3 GB/token → ≈0.6 s/token
  PCIe at 5 GB/s aggregate → ceiling **~1.6 tok/s** before compute.
- fp16 RAM offload of the active 6 GB/token → ≈1.2 s/token → **~0.8 tok/s**
  ceiling, but the 70 GB body cannot fit RAM anyway.
- The **20.5 GB PLE table must be RAM-resident** (host UVA / row staging)
  because SATA `disk_offload` is a no-go on this host.

**NemoChonk-Nano-95B-A7B** — 95.2B total / 6.7B active, 10/512 experts,
~63.3 GB footprint, MXFP4 experts.

- 4-bit experts ≈47.6 GB fit 62 GiB host RAM only via UVA/pageable with tight
  headroom (pinned prefetch amplification observed ~2× risks host OOM already
  at 23 GB on this 62 GiB host).
- VRAM 64 GB cannot hold 63.3 GB + KV/workspace.
- If all active 6.7B experts (4-bit ≈3.35 GB/token) are read via the host
  sorted path, PCIe adds ≈**0.67 s/token** at 5 GB/s aggregate → ceiling
  **~1.5 tok/s** before compute. If dequantized to fp16 traffic (13.4 GB/token)
  → ≈2.7 s/token → **~0.37 tok/s**.
- **Conditional**, blocked on MXFP4/software-dequant support (#15) and
  sorted-path/offload memory-accounting fixes; projected ≤1.5 tok/s decode and
  likely lower with P104 compute/dequant. Prefer a quantization that fits VRAM,
  or at most narrow expert offload.

**Muse-Glimmer-1.5-30B** — 29.6B dense, 52 layers (39 SWA + 13 global).

- fp16 ≈59.2 GB ≈ entire usable VRAM (59 GB at util 0.90 / 62 GB at 0.95),
  leaving no practical KV headroom → **not sensibly resident in fp16**.
- Full dense offload streams ≈59 GB/token → ≈**11.8 s/token** (0.08 tok/s) —
  **no-go**.
- Narrow-miss offload of ~5–10 GB/token adds ≈1–2 s/token (≈0.5–1 tok/s)
  before compute — only as a capacity extension.
- **Go only quantized-resident** (W4A16/FP8 dequant, #15) plus SWA fixes (#16).
  Dense offload prefill/TTFT cost is severe with UVA (measured 7B UVA TTFT
  105 s vs Prefetch 27.6 s) → Prefetch is preferred for dense prefill, but
  still PCIe-bound.

**Qwen3.6-35B-A3B baseline (#17)** — ~35B total / 3B active. The GGUF IQ3_XXS
(14 GB) local file is not a vLLM unquantized checkpoint. Under #18's envelope
an unquantized fp16 35B-A3B (~70 GB) has the same constraints as the Qwen4 body
without PLE; with W4A16 (~18 GB) it fits VRAM resident → **go for #17/#15**.

### 6.3 Go/no-go summary (feeding #13/#19)

1. **RAM offload is a capacity feature, not a speed feature on this rig.**
   Budget ≥1.1–1.2 s per GiB of offloaded read per token at TP=1 (≈0.15–0.25 s
   per GiB of total traffic at TP=8 pinned).
2. **UVA selective expert offload is the only path with tolerable speed**
   (3.7× faster than prefetch-all at granite TP=1; 0.67 vs 0.05 tok/s at
   Qwen1.5-MoE TP=8).
3. **No `mode="disk"` layer streaming and no PLE `disk_offload` on the
   SATA-only frankenrig** (no NVMe). Disk streaming needs an NVMe host and a
   model that exceeds RAM.
4. **Target models must budget quantization to fit VRAM**, otherwise expect
   ≤0.1–1.5 tok/s with host RAM offload.
5. **Prefetch pinned host amplification and `StaticBufferPool` KV accounting
   must be fixed/accounted before large pinned offloads are reliable.**
6. **TP=8 gives capacity, not single-stream speed** on P104; concurrency does
   not amortize offload (prefill dominates).

## 7. Known gaps and follow-ups (not fixed in #18)

- **`StaticBufferPool` not reflected in `Available KV cache memory`.** Tight
  KV budgets OOM during KV allocation; workaround: lower util (0.80/0.70) and
  `--max-num-seqs 4`. Worth fixing upstream/backporting.
- **Prefetch pinned-memory amplification ~2× host.** OOM at 23 GB pinned on the
  62 GiB host at both TP=1 and TP=8 (post-load re-pinning + non-pinned copies +
  torch cached pinned blocks). Pageable and partial-layer pinned variants are
  workable.
- **`vllm-pascal:5-sm61` images built before the #2 merge** (e.g.
  `bf7289df1`) are stale pre-#2; rebuild from `main` before reusing them (the
  frankenrig `5-sm61` tag was rebuilt from merged `main` (`a51c34443`) on
  2027-01-01 and again from merged `main` at `5cd0561c4` after #15, image
  `8c268d3f0fb6`).
- **`docker/scripts/precompiled_wheel.py` / `build_pascal.sh --precompiled`
  fails on a non-git build context**: the `wheel-precompiled` stage does not set
  `SETUPTOOLS_SCM_PRETEND_VERSION` (unlike `csrc-build`), so setuptools-scm
  cannot detect a version. Workaround: build from a git checkout (note only).
- **Upstream `mode="disk"` is not merged**; no fork code exists.
- **frankenrig has no NVMe** (SATA SSD only).
- **PLE / Qwen4Exp / NemoChonk / Muse-Glimmer models are not ported** to this
  fork; the §6.2 envelopes are planning projections only.
- **Prefetch step 1 vs 2 is negligible at TP=1** (1.2% at Qwen2.5-3B).
- **No tuned P104 MoE config** (`Using default MoE config` warning; no
  `fused_moe/configs/E=40,N=512,device_name=NVIDIA_P104-100.json`), so MoE
  compute timings may improve with a tuned config.
- **Sampler warmup** allocates ~0.45 GiB beyond the profiling budget; default
  256 dummy requests OOM tight prefetch configs (`--max-num-seqs 4` avoids it).
- **Audit observation (not exercised):** `GPUModelRunner.load_model`
  early-returns for `CompilationMode.STOCK_TORCH_COMPILE` before
  `get_offloader().post_init()`, so prefetch pool setup would be skipped under
  torch.compile. The validated recipes use `--enforce-eager` (mode `NONE`) and
  are unaffected.

### 7.1 Validation / benchmark image provenance

- Unit tests and the validation serving matrix ran on `vllm-pascal:2-sm61-256k`
  / `-test` (installed vLLM from `553ffa3f0`) with the five branch runtime files
  bind-mounted read-only (sha256 matched the worktree) because `18-offload` did
  not exist yet; `current_platform.get_compile_backend()` reported `eager`.
- Benchmark rows used `vllm-pascal:18-offload` (`1c26e4e62`) for dense, granite
  and Qwen2.5-7B, and `vllm-pascal:18-offload-moefix` (`d00d3119a`) for
  Qwen1.5-MoE.
- `vllm-pascal:5-sm61` on frankenrig was rebuilt from merged `main`
  (`a51c34443`) on 2027-01-01 and again from merged `main` at `5cd0561c4` after
  #15 (image `8c268d3f0fb6`, vllm `0.1.dev14642+g5cd0561c4.d20270101`), so
  pre-#2 images are superseded; images built before the #2 merge must not be
  used for these paths without a rebuild.

## 8. Evidence index

| Topic | Where |
|---|---|
| Upstream offloading PR audit | [#18 comment](https://github.com/ggeorgovassilis/vllm-pascal/issues/18#issuecomment-8276424076) |
| Fork offloader code-path audit and validation plan | [#18 comment](https://github.com/ggeorgovassilis/vllm-pascal/issues/18#issuecomment-8276453452) |
| Batch 1 backport (`#37699`, `#37178`, `#40432`, `#54975`) | [#18 comment](https://github.com/ggeorgovassilis/vllm-pascal/issues/18#issuecomment-8276541387) |
| Adapted `#62054` host-resident sorted path | [#18 comment](https://github.com/ggeorgovassilis/vllm-pascal/issues/18#issuecomment-8276605715) |
| Hardware baseline (PCIe, UVA, pinned, storage) | [#18 comment](https://github.com/ggeorgovassilis/vllm-pascal/issues/18#issuecomment-8276800467) |
| sm_61 offloader validation | [#18 comment](https://github.com/ggeorgovassilis/vllm-pascal/issues/18#issuecomment-8277655697) |
| `torch_utils.py` `-> None` custom-op fix | [#18 comment](https://github.com/ggeorgovassilis/vllm-pascal/issues/18#issuecomment-8277752938) |
| Branch image build (`vllm-pascal:18-offload`) | [#18 comment](https://github.com/ggeorgovassilis/vllm-pascal/issues/18#issuecomment-8277877910) |
| Benchmark matrix, failures and interpretation | [#18 comment](https://github.com/ggeorgovassilis/vllm-pascal/issues/18#issuecomment-8280783911) |
| Benchmark harness, scenario matrix, exact commands | [`tools/pascal_offload_bench/README.md`](../tools/pascal_offload_bench/README.md) |
