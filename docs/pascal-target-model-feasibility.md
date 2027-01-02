# Pascal (sm_61) target model feasibility: Qwen4-35B-A3B, NemoChonk-Nano-95B-A7B, Muse-Glimmer-1.5-30B (#19)

Spike report for ticket #19. This ticket performed **static and offline evidence
gathering only**: no model was ported, no fork code changed, and no new
hardware runs were made. Every hardware constant and baseline cited here is
copied from the #18 offload report, the #17 FLA/GDN report or the #16
attention/SWA report; all throughput, footprint and effort figures for the
three candidate models are marked **(projected)** unless explicitly labelled
otherwise.

The fork base is `main` `1ca5c56a3` (frozen upstream base `5d6aae457`, ~March
2026, plus the #2/#6-#18 patches). The upstream snapshots inspected are
late-2026 (Qwen4 `vllm-project/vllm#71659` merged 2026-12-04, NemoChonk `vllm-project/vllm#75326` merged
2026-12-18, Muse-Glimmer `vllm-project/vllm#75696` merged 2026-12-21; Qwen4 kernel audit against
upstream `main` `1833ee21eb`), so every porting estimate is a **lower bound**
for the drift between the fork and the late-2026 upstream.

## 1. Scope, method and evidence base

### 1.1 What this report covers

The spike evaluated the three candidate architectures named in the issue and
their checkpoints against the fork's `sm_61` constraints (48 KiB
shared-memory per block, no Tensor Cores, no native BF16, no FP8/FP4, no
FlashAttention/FlashInfer/FlashMLA/QuTLASS, pre-Volta `eager` compile backend):

- porting surface and dependencies (upstream PRs, files/LOC adapted to this
  frozen-base fork, `transformers`/`mistral_common` status, parser/renderer
  work);
- `sm_61` kernel and attention risk (offline Triton compile sweeps at
  `GPUTarget("cuda", 61, 32)` against the 49,152 B shared-memory limit, plus
  nvcc `-arch=sm_61` checks of new CUDA C++ kernels);
- VRAM / host RAM / NVMe footprint and projected decode throughput on 8×
  P104-100 (`frankenrig`) using the #18 measured constants.

It does **not** port a model, modify fork code, validate kernels on real
`sm_61` hardware or produce any measured target-model throughput. Those are
explicitly follow-up work (§6).

### 1.2 Evidence labels

| Label | Meaning |
|---|---|
| **verified (upstream)** | Read from `vllm-project/vllm` (or `huggingface/transformers`) at the cited PR/commit via `gh`/raw GitHub on 2027-01-02 |
| **verified (local)** | Read from this fork worktree at the cited `path:line` (`1ca5c56a3`) |
| **verified (checkpoint)** | Read from the Hugging Face repo via the HF API, `config.json`/`params.json`, safetensors index and shard headers |
| **verified (sm_61, offline)** | Compiled offline for `GPUTarget("cuda", 61, 32)` with a fake CPU-only Triton driver, or with `nvcc -arch=sm_61`; no Pascal hardware execution |
| **measured (#18/#17/#16, cite section)** | Copied from the merged #18/#17/#16 reports in `docs/` (real `frankenrig` measurements) |
| **(projected)** | Arithmetic from the above, not measured on hardware |

### 1.3 Upstream inspection snapshots

| Model | Upstream origin and snapshot | Notes |
|---|---|---|
| Qwen4-35B-A3B | Model origin `vllm-project/vllm#53896` (merged 2026-08-31, merge `e126687a9a828d513c01a07cd69f025f27d63280`, +19,425/−451, 124 files); MoE/alias/parser PR `vllm-project/vllm#71659` (merged 2026-12-04, merge `937ab3837e9b19af5e79681c800e3c2edd3920e5`, +5,437/−836, 95 files); kernel audit against upstream `main` `1833ee21ebe50955bcbb7429901e5992d9b9405e` (2026-12-04 → 2027-01-02) plus `vllm-project/vllm#71748` (`c1c04896c1aa7db80c5c6d6872fdcedfa1b3a7f2`) and `vllm-project/vllm#74492` (`0558379cef559515f591e0fd4b74087c09b58ad2`) | `vllm-project/vllm#71659` is the Qwen4 MoE alias/CPU-side PR, **not** the model origin; upstream history for `vllm/models/qwen4_exp` has ≥100 commits 2026-08-31 → 2026-12-30 (`gh api` 100-commit page cap; latest sampled `42e9de72f3`) |
| NemoChonk-Nano-95B-A7B | `vllm-project/vllm#75326` (merged 2026-12-18, merge `ca8a384c54e9f6dd680e9c79d8026667dd28de05`, +12,146/−50, 57 files); related `vllm-project/vllm#64406` (`96ad207c2cb02c01005c1eb96db16ccba70a36bd`), `vllm-project/vllm#68086` (`578be86c94a26dda09eceb00c67c7ca62deefeb0`), `vllm-project/vllm#50814` (`2af05512cf94eda87b4eb51e9f1345a12337a36d`), `vllm-project/vllm#62054` (`3b364baef5cd731b5e1f14ff16387feb69d01f10`); `vllm-project/vllm#75967` (`28202a5c8dc844ef65bda3cfdff23170797c4e07`, 2026-12-22); rename `vllm-project/vllm#75716` (`f29d4b85cbd206a23d36fe7f145f739351011f82`) | `vllm-project/vllm#75967` touches **only** `vllm/models/nemotron_shortcut/**` and its tests — it is **not** a NemoChonk prerequisite (`verified (upstream)`) |
| Muse-Glimmer-1.5-30B | `vllm-project/vllm#51655` (merged 2026-08-14, merge `6adad08767583f52eb4d2122111af0bf638ed5e6`, +4,333/−16, 21 files); `vllm-project/vllm#75696` (merged 2026-12-21, merge `db427dc2d09f1f655bbf4bd5ef5b84e1c4cdd6d9`, +721/−78, 5 files); `vllm-project/vllm#76099` (merged 2026-12-21, merge `5abeebdb5b181f4c625f00d58ae0cabb58c179d0`, +7/−10, 1 file); `vllm-project/vllm#60823` (`19997aac51`, deletes the vendored config/processor); `vllm-project/vllm#36847` (DFlash, `494636b29d`, optional) | Upstream `main` at `vllm-project/vllm#75696` requires `transformers >= 5.18.0, < 5.28.0` and `huggingface_hub >= 2.6.0` |

Fork pin status (`verified (local)`): `requirements/common.txt:10` is
`transformers >= 4.56.0, < 5`; `mistral_common >= 1.9.1` (test pin 1.9.1) for
NemoChonk. The fork has no `vllm/models/` tree, no Rust crate and no
`vllm/third_party/flash_linear_attention`.

Citation convention: upstream PR references are fully qualified as
`vllm-project/vllm#<N>` (and `huggingface/transformers#<N>` for the
transformers PRs); bare `#<N>` references in this report are `vllm-pascal`
issues (fork tickets such as `#13`–`#19`).

### 1.4 Verification commands

Representative commands (all run 2027-01-02; scratch downloads were removed
after the reports were written — the commands below regenerate them):

```bash
# Upstream PR metadata, merge SHAs and file lists
gh pr view 71659 --repo vllm-project/vllm \
  --json number,title,mergedAt,mergeCommit,additions,deletions,files
gh pr view 75326 --repo vllm-project/vllm --json mergeCommit,title,files
gh pr view 51655 75696 76099 60823 36847 45161 --repo vllm-project/vllm \
  --json number,mergeCommit,title,additions,deletions,files
gh api "repos/vllm-project/vllm/commits?path=vllm/models/qwen4_exp&per_page=100"

# Upstream source at the cited SHAs
curl -sSL https://raw.githubusercontent.com/vllm-project/vllm/937ab3837e9b19af5e79681c800e3c2edd3920e5/vllm/models/qwen4_exp/nvidia/qsa.py
curl -sSL https://raw.githubusercontent.com/vllm-project/vllm/ca8a384c54e9f6dd680e9c79d8026667dd28de05/vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_triton.py
curl -sSL https://raw.githubusercontent.com/vllm-project/vllm/db427dc2d09f1f655bbf4bd5ef5b84e1c4cdd6d9/vllm/model_executor/models/muse_glimmer.py

# Checkpoint metadata (HF API, config, index, safetensors headers)
curl -sSL https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/main/config.json
curl -sSL https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/main/model.safetensors.index.json
curl -sSL https://huggingface.co/api/models/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/main
curl -sSL https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/resolve/main/model.safetensors.index.json

# Fork gap checks
grep -n 'transformers' requirements/common.txt                    # >= 4.56.0, < 5
grep -rn 'Qwen4' vllm/model_executor/models/registry.py         # none
grep -rn 'MistralLarge5\|MistralLarge5QuantConfig' vllm/        # none
grep -rn 'MuseGlimmer' vllm/                                    # none
grep -rn 'def is_arch_support_pdl' vllm/platforms               # none
```

Offline `sm_61` compile sweeps (`verified (sm_61, offline)`):

```bash
# Qwen4 and NemoChonk Triton sweeps (CPU-only, no --gpus, fake driver target sm_61)
docker run --rm -v /tmp/19-audit:/scratch -w /scratch vllm-pascal:5-sm61 \
  python audit.py
# Each row: jit.warmup(grid=(1,1,1), ...) under a fake driver returning
# GPUTarget("cuda", 61, 32) / max_shared_mem=49152; then read
# kernel.metadata.shared and PTX ".target sm_61"; regs/stack via
# cuobjdump --dump-resource-usage on kernel.asm["cubin"].

# Qwen4 CUDA C++ arch checks (build-base image has nvcc 12.9.86)
docker run --rm -v /tmp/19-qwen4:/scratch -w /scratch/main \
  ghcr.io/ggeorgovassilis/vllm-pascal-build-base:sha256-27e06c61df1a89ae \
  /usr/local/cuda/bin/nvcc -std=c++20 -arch=sm_61 -c \
    csrc/qwen4_exp/hc_up_gate_mix.cu -o /scratch/out/x.o ...
```

### 1.5 Measured constants and baselines reused

All values in this table are **measured** on `frankenrig` (8× P104-100, CC 6.1,
62 GiB host RAM) and copied from the cited sections; none was re-measured in
ticket #19.

| Constant / baseline | Value | Citation |
|---|---|---|
| PCIe per GPU (pinned) | H2D 0.8145 GB/s, D2H 0.8393 GB/s; UVA kernel read 0.811–0.813 / write 0.839 GB/s | measured (#18 §2, §6.1) |
| PCIe TP=8 aggregate | pinned ~5.0 GB/s (sum of medians 5.02–5.10; synchronized wall 3.56–4.39 GB/s); pageable ~1.5–2.5 GB/s | measured (#18 §6.1) |
| Usable VRAM (8× 8 GB) | ~59 GB at util 0.90, ~62 GB at util 0.95 | measured (#18 §6.1) |
| Host RAM / pinned budget | 62 GiB; safe pinned single-process ≤~25 GB; OOM observed at 23.2 GiB pinned with prefetch copies; `cudaHostAlloc` verified to 32 GiB; prefetch amplification ~2× | measured (#18 §2, §4.3, §6.1) |
| Storage | SATA SSD only (no NVMe): 0.52 GB/s sequential, 18–29 MB/s random 4K QD1 | measured (#18 §2) |
| Offload decode cost | ≈1.1–1.2 s/GiB/token at TP=1; ≈0.15–0.25 s/GiB total traffic at TP=8 pinned; pageable ≈0.7 s/GiB total | measured (#18 §4.4, §6.1) |
| Qwen3.6-35B-A3B baseline | GPTQ-Int4, TP=8, default `CUDA_PAGED_ATTN`: decode **1.528 tok/s**, warm TTFT 1.392 s, load 185.08 s, KV 0.87 GiB/22,848 tokens, peak 6,911 MiB; prefill ≈225 tok/s (1,715/3,393/4,872-token TTFT 7.56/15.02/21.29 s) | measured (#16 §7.4; #17 §5.5) |
| Qwen1.5-MoE-A2.7B TP=8 resident | 1.18 tok/s (0.847 s/token) | measured (#18 §4.2) |
| granite TP=1 / TP=8 resident; TP=1 UVA experts | 1.84 / 0.90 tok/s; 0.44 tok/s | measured (#18 §4.2) |
| Qwen2.5-3B TP=1 resident; Qwen2.5-7B TP=4 resident | 11.45 tok/s (TPOT 58 ms); 9.39 tok/s (TPOT 83 ms) | measured (#18 §4.2) |
| Exllama WNA16 dense on sm_61 | TinyLlama-1.1B TP=1: load 179.58 s (warmup 143.86 s), 5.30 s for 8 tokens (≈0.66 s/token) | measured (#15 §2.6.3) |
| AWQ dense on sm_61 | Qwen2.5-0.5B: load 37.86 s, 0.68 s for 8 tokens | measured (#15 §2.6.3) |
| Cold Triton compile | Qwen3.6 first warm-up ~450 s (persistent `TRITON_CACHE_DIR` used) | measured (#17 §5.8, #16 §7.4) |
| Fusion-safety reference | 7B UVA TTFT 105 s vs Prefetch 27.6 s | measured (#18 §4.4) |

## 2. Decision table

All three targets are compared against the validated Qwen3.6-35B-A3B baseline
(1.528 tok/s TP=8). Footprint figures are per-checkpoint arithmetic; projected
decode ranges assume TP=8 and the #18 constants above. **No target has a
measured `sm_61` throughput** — every tok/s number in this table is
**(projected)**.

| Model | Porting effort (files/LOC/deps) | `sm_61` kernel / attention risk (concrete blockers/guards) | VRAM / RAM / NVMe footprint | Projected decode tok/s (8× P104-100) | Verdict / blockers / next step |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (`Qwen4MoeForConditionalGeneration` / `qwen4_exp`) | **High.** Upstream tree at `vllm-project/vllm#71659` is 49 files / 23,328 LOC (non-AMD 35 / 16,156; minimal core 24–25 / 12.2–12.7k); origin `vllm-project/vllm#53896` + ≥100 commits; full port estimate **~60–85 files touched, ~19k–26k new/adapted LOC** (excl. tests/docs/AMD/XPU/Rust and the new dequant path); +parsers 11 files/~3.9k (or minimal ~0.2–0.5k); +tests ~10–12k. Deps: `transformers >= 5.16.1` (`>= 5.18.0` after `vllm-project/vllm#71846`) vs fork `< 5`; missing V2 `mamba_hybrid` model-state / PLE ngram runner path, `mamba/gdn/`, PLE short-conv backend, `CircularBufferManager` sparse KV, `config/engram.py`; tiktoken remote-code tokenizer + absent parser-engine/Rust | **High.** No upstream FP16 QSA path: hard BF16 checks (`qsa.py:436-438,728`; `qsa_indexer.py:112-113`), BF16 raw key cache, hard-coded `tl.bfloat16` rounding in `qsa_prepare`. `verified (sm_61, offline)`: indexer fails ptxas on `evict_first` (all configs), post-`vllm-project/vllm#74492` prefill tile **98,304 B > 49,152 B** (fits at `TILE_R=8`/warps 8 = 49,152 B or `TILE_R=16, BLOCK_N=32` = 49,152 B); main split-K `BLOCK_N=64` 67,584–73,728 B (fits `BLOCK_N=32` = 34,816–40,960 B, warps≥4 removes spills); `qsa_prepare` FP8 fails (`fp8e4nv`); FP8/NVFP4/FlashInfer kernels fail or are SM100-gated; CUDA `.cu` blockers `__grid_constant__` (`csrc/qwen4_exp/*`) and `cp.async` (`csrc/gdn/fused_gdn_decode_kernel.cu`); HC/PLE/GDN Triton fit (max 16,384 B) | (a) FP8 body resident **36.96 GiB** + KV ~0.66 GiB @8K / ~10.6 GiB @128K, PLE **19.07 GiB** pinned host, **60.16 GB** checkpoint on SATA; (b) INT4 experts ~21.6 GiB body + same PLE; (c) body+PLE host = 56.0 GiB → no-go on 62 GiB host; (d) FP16-at-load 113.65–120.31 GB → no-go. No NVMe | (a) **~0.4–1.1** (central 0.6–0.8; 4K TTFT 27–80 s); (b) **~0.8–1.4** (central 1.0–1.2; 4K TTFT 18–40 s); (c) theoretical 0.4–0.8 pinned / 0.15–0.4 pageable, **host no-go**; (d) ~0.01 (SATA stream) **no-go**. All **(projected)**, anchored to measured Qwen3.6 1.528 tok/s | **No-go today; defer, conditional prototype-first.** Gates: #15 P1 block-FP8→FP16 (or P3 INT4 requant + validated W4A16 MoE E2E), minimal language-only port, PLE runner/model-state path, QSA/indexer FP16 adaptation + 48 KiB/evict guards. Highest strategic fit (3B active MoE) but highest porting cost |
| **NemoChonk-Nano-95B-A7B** (Mistral 5, `mistral_large5` / `mistral5`) | **Medium-high.** `vllm-project/vllm#75326` +12,146/−50 / 57 files (includes SM100-only CuTeDSL/FlashInfer, MTP, SP/AR, tests); text-only no-MTP/no-SP/no-FP8/no-CuTeDSL **~7.9–8.3k LOC / ~25 files**; with adapted tests/recipes ~8.5–9.6k. Deps: `mistral_common >= 1.13.0` (fork 1.9.1; checkpoint `tekken.json` v15); upstream `transformers >= 5.18.0, < 5.28.0` with `PreTrainedConfig` vs fork 4.x `PretrainedConfig`; fork-side pure-torch MXFP4 dequant, routed-only emulation MoE, `CLAMPED_RELU2_NO_MUL` activation, tokenizer adaptation; missing `mamba/gdn/base.py`, `mamba/checkpoint.py`, `kimi_k3.dsa_cache`, `kv_cache_layout.py`, `SparseCacheRole`, `SelfAddressedMLASpec`, `third_party/flash_linear_attention`; `vllm-project/vllm#75967` is **not** a prerequisite | **High.** `verified (sm_61, offline)` 187 rows: 127 fit, 26 over, 34 compile errors. Shipped sparse-MQA BF16 tile `BLOCK_N=64`/head_dim 256 = **81,920–131,072 B** (fitting guard `BLOCK_N=16`, warps 8, `BLOCK_H≤32` → 32,768/49,152 B; `BLOCK_N=8` fails); FP8 `e4m3fn` kernels fail IR (`fp8e4nv` unsupported) incl. indexer FP8 and MXFP8 wide residual; **DSA indexer requires DeepGEMM** on CUDA (no fallback); GDP split-K `.acq_rel` requires sm_70 (bypass via FLA or `SPLIT_K=1, BLOCK_K=64` = 32,768 B); PDL `griddepcontrol` requires sm_90 (fork has no `is_arch_support_pdl`); fork `fused_moe_kernel` fits 32,768 B but spills REG 32 / STACK 2,800–10,696 B; `MistralLarge5QuantConfig` floor 90 / BF16-only; fork `Mxfp4MoEMethod` picks MARLIN on CC 6.1 (needs CC≥75) | Checkpoint **63.284 GB** (58.94 GiB): routed experts **49.627 GB** (main 47.916 + MTP 1.711), non-expert text-only 10.151 GB, vision 3.339 GB; per rank TP=8: non-expert 1.586 GB + experts 5.990 GB = **7.576 GB/rank > 7.4–7.8 GB usable** → **8–12 GB narrow offload** needed; all-expert 49.6 GB = 46.24 GiB pinned > ≤25 GB budget, prefetch 2× ~92.5 GiB impossible; SATA-only → no disk streaming | **~0.33–0.52** with narrow 8–12 GB UVA offload (planning ≤0.5, central ~0.4); prefetch narrow 0.18–0.29; prefetch all 0.08–0.09; TP=1 ~0.07–0.08; #18 ≤1.5 tok/s is PCIe-only before compute. All **(projected)** | **Defer / conditional no-go today.** Three decoupled spikes first: (i) pure-torch/Triton routed-only MXFP4 dedup+dequant + fork fused-MoE; (ii) FP16 sparse-MQA + non-FP8, DeepGEMM-free indexer; (iii) 48 KiB audit of GDP/wide-residual/MoE shapes + PDL guard. Then ~8–10k LOC port + narrow UVA offload at TP=8. Text-only (`--language-model-only`) only; lowest projected throughput |
| **Muse-Glimmer-1.5-30B** (dense 29.78B, 52 layers: 39 SWA + 13 global) | **Low-medium.** `vllm-project/vllm#51655` + `vllm-project/vllm#75696` (+ `vllm-project/vllm#76099` trivial): model path **~3.0–3.1k LOC / ~7 files** (75696 model 1,981 L + vendored 51655 config 389 + processor 582 + registrations ~22 + ~50–100 fork adaptation lines); + parsers ≈4.0k; +tests ≈5.0k; +DFlash (`vllm-project/vllm#36847`) ≈6.6k. Hard dep: `transformers >= 5.15` (`MuseGlimmerConfig/Processor`; fork `<5`) → **Option B** vendor the 51655 config+processor (971 L) on 4.x (medium risk, contained) or **Option A** lift pin to ≥5.18 (fork-wide migration; `vllm-project/vllm#45161` 19 files + `vllm-project/vllm#58550`-era drift ~218 files, high risk). Six fork API gaps (§5.2). Non-JSON ATEM/channel parsers (`vllm-project/vllm#51655`, 501+327 L) | **Low.** No new Triton/CUDA kernels in the 1.5 model path (`verified (upstream)`: no `@triton.jit`/`custom_op` in `muse_glimmer.py`). SWA(2048) routes through the #16-fixed `CUDA_PAGED_ATTN` path; for these shapes the #16-audited tile sizes are prefill `(64,32)` = 49,152 B, decode 16,384–24,576 B, `TRITON_ATTN` tile 32/16 (derived from the fork's existing kernels; no new compile needed); iRoPE (SWA RoPE + global NoPE, NEOX), weightless QK-norm, `GemmaRMSNorm`, `get_rope(rope_parameters)` compatible; per-head sigmoid gate is one extra GEMM/layer (1.42B params); vision = `TORCH_SDPA`; no ALiBi; 2 KV groups supported | FP16 full 59.55 GB (not resident at util 0.90; marginal at 0.95); **FP16 LM-only 55.71 GB** (marginal 0.90, workable 0.95 with short context; `--language-model-only` drops 3.84 GB vision); community **W4A16 22.20–22.31 GB** (2.78–2.79 GB/GPU; LM-only 18.36–18.47 GB) resident with ample KV; KV 26,624 B/token/rank at TP=8 (4× KV replication), 104 MiB/rank @4K; host-pinned offload ≤~12 GB with 2× prefetch ≈24 GB; no NVMe | FP16 LM-only resident **≈5–8** (TPOT 0.13–0.20 s, **(projected)**, marginal fit); W4A16 resident **0.3–1 unproven** (only sm_61 WNA16 datum ≈0.66 s/token on 1.1B; resident-GEMM upper bound 16–46 only if Exllama overhead absent); 8–12 GB Prefetch **≈0.3–0.75**; full dense offload 0.07–0.12; prefill 4K **≈1.5–5 min (projected)** | **Do not port yet; first candidate after two bounded prerequisites.** (1) Pick transformers Option B vs A (Option A needs its own ticket); (2) measure the decoupled W4A16/FP16 TP=8 throughput. Then port the ~3k LOC model path and run one TP=8 measurement (`Firworks`/`diyarcelik` symmetric compressed-tensors W4A16). No AWQ-format checkpoint exists; GPTQ 4-bit `gptq_gemm` flagged buggy; official INT4/NVFP4 formats unsupported |

Reading the table: **none of the three targets is ready to port today** and
none has a measured throughput; all projected numbers are lower-confidence
than the measured Qwen3.6-35B-A3B baseline (1.528 tok/s TP=8), which remains
the working large-MoE target on this fork. The evidence supports a clear
ordered sequence of bounded work in §6.

## 3. Qwen4-35B-A3B

### 3.1 Architecture and checkpoint facts (verified (checkpoint))

`Qwen/Qwen4-35B-A3B-FP8` (sha `96ea0a8503cae69ab63ba4710bce595e50d2998e`,
last modified 2026-12-08):

- `architectures: ["Qwen4MoeForConditionalGeneration"]`, `model_type=qwen4_moe`
  (text `qwen4_moe_text`, vision `qwen4_moe_vision`), `transformers_version:
  "5.26.0.dev0"`, 33 shards, index `total_size = 60,156,564,986` B
  (**60.16 GB**), 64,361 tensors; 809 `modules_to_not_convert` entries.
- Text: **40 layers**, hidden 2048, vocab 248,320, head_dim 256, 16 attention
  heads / 2 KV heads, partial RoPE factor 0.25, MRoPE sections `[11,11,10]`,
  max positions 1,048,576. `layer_types` = **30 `linear_attention` (GDN) + 10
  `full_attention` (QSA)** in a 3:1 pattern (full at 3,7,…,39).
- QSA is active on every full-attention layer: `indexer_n_heads=4`,
  `indexer_kv_heads=1`, `indexer_head_dim=128`, `indexer_budget=2048`,
  `indexer_compress_ratio=4`.
- MoE: 256 experts, top-8, `moe_intermediate_size=512`, one shared expert of
  512, silu, sigmoid output gate. HyperConnections: `hc_count=4`,
  `hc_lowrank=256`, `hc_per_branch_norm=true`.
- PLE: `ple_layer_ids=[2]` (layer index 1), `ple_embed_dim=2048`,
  `ngram_size=3`, `heads_per_ngram=8` (16 ngram heads, 128-dim rows),
  `split_ngram_parts=128`, `ple_conv_kernel_size=4`; 128 PLE shards.
- MTP: 1 layer (`mtp_num_hidden_layers=1`), 0.81 GB of FP8 experts; can be
  skipped for a first text-only port (weights ignored by the loader).
- Vision: Qwen4-Qwen3-VL style tower (27 layers, hidden 1152); fork has
  Qwen3-VL code and `--language-model-only` avoids vision.
- Quantization: `quant_method="fp8"`, `weight_block_size=[128,128]`, dynamic
  activations. `modules_to_not_convert` excludes lm_head, embeddings, HC,
  linear-attention, attention/QSA projections, shared experts/router, PLE
  projections and all vision blocks; **only routed experts (main + MTP) are
  block-FP8, everything else is BF16** (`verified (checkpoint)`, matches
  #15 §4.3).
- Byte arithmetic (`verified (checkpoint)`): PLE n-gram table **20.48 GB**,
  routed experts **33.02 GB**, everything else **6.66 GB**; total **60.16 GB**;
  body excluding PLE **39.68 GB**; FP16 at load **113.65–120.31 GB**; base BF16
  checkpoint `Qwen/Qwen4-35B-A3B` is 113.65 GB. INT4 experts only: ~16.51 GB
  experts + 6.66 GB rest = **~23.17 GB** body, ~43.65 GB with PLE.
- Parameter accounting note: the "35B-A3B" name excludes the ~20.48B PLE
  table; the FP8 file stores ~56.8B parameters (33.02B experts + 20.48B PLE +
  ~3.33B BF16 non-expert) plus scales. Use the byte arithmetic, not additive
  "35B + 20B" totals (clarifies #18 §6.2).

### 3.2 True porting surface and dependencies

`vllm-project/vllm#71659` is **not** the model's origin (`verified (upstream)`): the
implementation entered upstream with `vllm-project/vllm#53896` (`[Model]
Support Qwen3.8-Flash-Next`, merged 2026-08-31, merge `e126687a9a`, +19,425/−451,
124 files), whose first 100-entry file list already includes ≥25 files / +9,341
lines under `vllm/models/qwen4_exp/`. The tree grew to **49 Python files /
23,328 LOC at `vllm-project/vllm#71659`** (non-AMD 35 files / 16,156 LOC; AMD 14 / 7,172
excluded), and the directory has ≥100 commits through 2026-12-30. Porting only
`vllm-project/vllm#71659` would not give a runnable model.

Porting estimate (method: file/LOC counts from the `vllm-project/vllm#71659` tree with `wc -l`;
PR diffs from `gh pr diff`; fork gaps by grep/import resolution at
`1ca5c56a3`; excludes AMD, XPU `vllm-project/vllm#71866`/`vllm-project/vllm#71939`, CPU/CI `vllm-project/vllm#75287`, tests, docs
and Rust):

- **Model code only:** full CUDA/common tree 35 files / 16,156 LOC; minimal core
  excluding optional high-end paths (`ops/cute_dsl/**`, `mega_moe.py`,
  `low_latency_gemm.py`, `qsa_nvfp4.py`, `qsa_hisparse.py`,
  `qsa_flashinfer.py`) 24–25 files / 12,164–12,684 LOC; optional
  `csrc/qwen4_exp` 2 files / 1,567 LOC (SM100-only kernels) and `csrc/gdn`
  3 / 1,311 LOC.
- **Supporting/adaptation work in the fork:** ~20–30 new/ported support files
  and **~6k–8k LOC** (GDN refactor 3,441 LOC or adapt the fork's
  `Qwen3NextGatedDeltaNet` ~530; `mamba_hybrid.py` 526; PLE short-conv backend
  ~545; sparse/circular KV manager ~300–600; `config/engram.py` 257;
  `sequence_parallel.py`, `breakable_cudagraph.py`, stubs); ~20–30 modified
  fork files with ~0.5k–2k adapted LOC.
- **Bottom line:** **~60–85 files touched, ~19k–26k new/adapted LOC**
  (model code only, excluding tests/docs/AMD/XPU/Rust and the new
  block-FP8→FP16/INT4 dequant path). With Python parsers/renderers add ~11
  files / ~3.9k LOC (parser engine 3,240 + `parser/qwen3.py` 392 +
  `parser/qwen4.py` 70 + renderer/wrappers 183), or a minimal standalone
  parser ~0.2–0.5k LOC reusing the fork's `qwen3_coder`/`qwen3` parsers
  (unverified parity); with upstream tests add ~10k–12k LOC.
- **Dependencies:** `transformers >= 5.16.1` needed for the Qwen4Exp config
  classes, `>= 5.18.0` after `vllm-project/vllm#71846` (which also renames the layer type
  `qwen_sparse_attention` → `indexed_attention`); the fork pins `>= 4.56.0,
  < 5` (`requirements/common.txt:10`). The upstream adapter maps
  `qwen4_moe` → `qwen4_exp`; the fork's `ModelConfig` has no Qwen4 support.
  No Rust crate exists in the fork (upstream `vllm-project/vllm#71659` adds 22 Rust files), so
  the native tiktoken renderer/parser is unavailable. Tokenizer is
  `Qwen4Tokenizer`, tiktoken remote-code, `trust_remote_code=True`; the
  checkpoint ships `tokenizer-compat/` fast-tokenizer assets (unverified with
  the fork's HF path). Vendoring the config classes from transformers 5 is
  feasible in principle but requires adapting v5 `PreTrainedConfig`
  decorators to transformers 4 and reproducing the `layer_types` rewrite.
- **Hidden infrastructure cost:** Qwen4 requires V2-style
  `Qwen4ExpModelState(MambaHybridModelState)` + `get_model_state_cls` +
  ngram/PLE runner plumbing (`model.py:876,1085`; `model_state.py:23`). The
  fork defaults to MRV1 (`gpu_worker.py`, `VLLM_USE_V2_MODEL_RUNNER` default
  false); its V2 `model_states/__init__.py:10-18` hardcodes
  `DefaultModelState` and has no `mamba_hybrid.py`, and its MRV1
  `gpu_model_runner.py` has no `ngram_context`/`query_start_loc` kwargs. A port
  must port the V2 model-state/mamba-hybrid path or add equivalent PLE state to
  MRV1.
- **Optional/pruned upstream code:** XPU `vllm-project/vllm#71866`/`vllm-project/vllm#71939` and CPU `vllm-project/vllm#75287` are
  excluded; `vllm-project/vllm#59958` PLE disk offload is a no-go on SATA-only `frankenrig`
  (#18 §5.2); `vllm-project/vllm#62847` host staging is the fallback for hosts without UVA but
  UVA is present on `sm_61` (#18 §2.2/§6.1), so the pinned-UVA PLE backend is
  the target path; MTP and vision are optional for first validation.

### 3.3 `sm_61` kernel and attention audit (verified (sm_61, offline))

The offline sweep compiled **302 Triton rows** (297 main-sweep rows + 5 PLE
lookup rows) for `GPUTarget("cuda", 61, 32)`; every successful row reported
`.target sm_61`. **8 rows were expected failures** (FP8/NVFP4/Blackwell-only
plus the unpatched `evict_first` probe) and **19 fitted-tree rows exceeded
49,152 B** (plus 2 pre-`vllm-project/vllm#74492` comparison rows).

Concrete findings and required guards:

- **QSA indexer compile blocker:** both
  `_qsa_mqa_paged_uniform_kernel` and `_qsa_mqa_paged_prefill_kernel` use
  `eviction_policy="evict_first"` (`ops/qsa_indexer.py:99,215`); ptxas rejects
  it: `Modifier '.evict_first' on 'ld' requires .target sm_70 or higher`. It
  fails for all configs and must be removed/guarded below sm_70.
- **`vllm-project/vllm#74492` is not sufficient for Pascal:** after removing `evict_first`, the
  post-fix non-SM100 prefill config `TILE_R=32, STAGES=2, num_warps=8` uses
  **98,304 B** (7,400 B stack); pre-fix `TILE_R=64, warps=4` uses 163,840 B
  (18,112 B stack). `vllm-project/vllm#74492`'s comment targets 99 KiB, not 48 KiB. Fitting
  configs on sm_61: `TILE_R=8, warps=8, BLOCK_N=64` = **49,152 B, 0 stack**
  (exact), or `TILE_R=16, BLOCK_N=32, warps=8` = **49,152 B, 0 stack**.
- **QSA main split-K:** `BLOCK_N=64` configs (selected for `base_programs >
  256/512`, i.e. decode batches >128 at TP=1 with 2 KV heads or >256 at
  TP=2/4/8 with 1 KV head) use **67,584–73,728 B**; `BLOCK_N=32` fits at
  34,816–40,960 B. All `BLOCK_N=32` profiles with `num_warps=1` spill
  3.5–6.4 KiB; `num_warps=4` removes spills (217–255 regs). `BLOCK_N=16` gives
  24,576 B; the merge kernel is 256 B.
- **QSA indexer decode dql=4** (MTP/verify) with host `num_warps=2` spills
  2,496 B; `num_warps=4` removes it (69 regs).
- **QSA prepare** fits (4,096 B, 0 stack) for BF16/FP16 but hard-codes
  `tl.bfloat16` rounding (`qsa_prepare.py:92,228-229,249,400`); FP8 cache/output
  fails (`type fp8e4nv not supported in this architecture`).
- **FP8 / NVFP4 / FlashInfer are unusable on sm_61:** `qsa_fp8` decode fails
  ptxas (`cvt.rn.f16x2.e4m3x2` requires sm_89+); `qsa_nvfp4_triton` fails
  lowering (`fp8e4nv`, `cvt.rn.f16x2.e2m1x2` requires sm_120); the
  `_store_nvfp4` integer fallback fits (16 B) but `QSAImpl` rejects NVFP4 when
  `cap < (8,0)`; FlashInfer prefill is gated to SM100 family; the `vllm-project/vllm#71748`
  FP8-indexer gate (`qsa_indexer.py:171-177`) works as intended
  (`auto`/`bf16` on `sm_61`).
- **Everything else fits:** HC glue ≤2,048 B, PLE ≤1,024 B (lookup 0 B),
  GDN/conv/MTP/post-conv ≤2,048 B, metadata 0–256 B; optional
  `_hc_up_gate_mix_triton_kernel` 16,384 B (not dispatched on sm_61; warps=4
  spills 5,432 B, warps=8 → 352 B); `_hc_down_partial_kernel` 255 regs /
  ≤168 B stack (bypassed on sm_61 by the family-80 gate); `gdn_mtp_update`
  255 regs / ≤16 B stack.
- **CUDA C++ arch blockers:** `csrc/qwen4_exp/hc_up_gate_mix.cu` and
  `hc_down_silu.cu` fail `nvcc -arch=sm_61` with `error: __grid_constant__
  annotation is only allowed for architecture compute_70 or later`
  (removing the keyword compiles rc=0; host launchers already reject
  non-SM100). `csrc/gdn/fused_gdn_decode_kernel.cu` fails with `Feature
  'cp.async' requires .target sm_80 or higher` (guarding `cp.async` with a
  synchronous copy fallback compiles rc=0, or bypass the op and use the
  Triton fallback `fused_gdn_decode_post_conv_mtp` which compiles/fits);
  `fused_gdn_decode_16bit_kernel.cu` compiles cleanly.
- **Cross-cutting dtype blocker:** Pascal has no native BF16 and the recipe
  uses `--dtype half`; Qwen4 QSA/indexer require BF16 (model dtype, cache
  dtype, raw key ring, hard-coded `tl.bfloat16` rounding). All audited kernels
  compile with FP16 operands, so FP16 adaptation is feasible at the Triton
  level, but host dtype checks, cache dtypes and rounding casts must change.
  This is new model-port work, not a tiling guard. Top-k selection uses CUDA
  custom ops `persistent_topk`/`cooperative_topk` (the latter gated ≥90;
  `persistent_topk` is chosen) and was not part of the Triton sweep.

Risk by area (from the audit): QSA main **High** (over-limit at `BLOCK_N=64`,
spills at warps=1; tiling guards verified); indexer **High** (compile failure
and tile over limit; fixes straightforward); prepare **Medium**; metadata/low
glue **Low**; PLE **Low**; GDN **Low–Medium**; FP16 port **High
(projected)**; FP8/NVFP4/FlashInfer paths **High if attempted, otherwise
bypassed** (they must be disabled, not weakly enabled).

### 3.4 Weight paths (#15 P1/P3 verdicts applied)

The official checkpoint has no non-FP8 routed-expert path, so a Pascal port
must choose one of:

| Path | Verdict | Evidence |
|---|---|---|
| **(a) Software block-FP8→FP16** (body resident, PLE host) | **Prototype-first**; no in-tree path. This is #15 P1 (§5.1). Requires a block-128×128 dequant helper (weight F8_E4M3 + F32 `weight_scale_inv` → FP16) for dense + routed experts, routed-only MoE dequant feeding the existing Triton fused-MoE kernel | #15 §4.3, §4.5, §5.1; `verified (local)`: `Fp8Config.get_min_capability` 75 (`fp8.py:147-149`), enforced at `vllm/config/vllm.py:505-515`; `supports_fp8()` CC≥8.9 (`cuda.py:538-541`); FP8 KV rejected below 8.9 (`cuda.py:213-231`) |
| **(b) INT4-expert requant** (block-FP8 → W4A16 at load/offline) | **Evaluate later**, after (a)'s model port; requires a new block-FP8→INT4 requantizer (no in-tree path) and validated W4A16 MoE E2E on `sm_61` (selection only in #15 §2.6.3) | #15 §4.5 ("evaluate later"), §5.3 P3 deferred, §2.6.3 (W4A16 MoE E2E unverified; AWQ-MoE rejected <75) |
| **(c) Offloaded body** (host UVA/prefetch) | **No-go on the 62 GiB host** (body 39.68 GB pinned >> ≤25 GB budget; experts-only 33.02 GB + PLE 20.48 GB = 53.5 GB host data); capacity extension only on a larger-RAM/NVMe host | #18 §4.3, §6.1, §6.3; §3.5 below |
| **(d) FP16-at-load** | **No-go** (113.65–120.31 GB > host RAM and usable VRAM; SATA stream ~116–135 s/token) | #15 §4.5; #18 §6.2 |

Related upstream PRs already evaluated in #15 §3.2 remain inert/no-go on
`sm_61`: `vllm-project/vllm#64406` (OCP MX routed-only dequant, needs `amd-quark`), `vllm-project/vllm#50814`
(load-time MXFP4 dequant, `amd-quark`), `vllm-project/vllm#71875` (ModelOpt W8A16_FP8),
`vllm-project/vllm#72563` (XPU Triton W4A16), `vllm-project/vllm#60276` (online requant API framework absent),
`vllm-project/vllm#68171` (block-FP8→MXFP4), `vllm-project/vllm#68150` (ROCm block-FP8→int4). PLE FP8 shards
are decoded by a small row lookup (`embeddings.to(output_dtype) *
weight_scale`, `common/ngram_embedding.py:367-397`) rather than a GEMM, so the
PLE table does not need the FP8 GEMM path; its FP16 lookup/dequant on `sm_61`
is `(projected)` and unverified for torch 2.10/cu126.

### 3.5 Footprint and projected throughput

Measured constants from §1.5 apply; all target numbers are **(projected)**.
Active routed-expert traffic is (8/256)×33.02 = **1.03 GB FP8/token**; active
dense text weights (lm_head 1.02 GB + shared/attention/GDN/HC/embed) are
≈2–3 GB/token; PLE per-token lookup traffic is ~2 KB/token (negligible
bandwidth; UVA kernel latency unmeasured). QSA main KV at TP=8 (1 KV head per
rank, 10,240 B/token/rank) is **81,920 B/token aggregate**; with the compressed
indexer cache (≈5,120 B/token) the QSA cache is ≈87,040 B/token aggregate →
≈0.66 GiB @8K, 2.7 GiB @32K, 10.6 GiB @128K, 21.2 GiB @256K. GDN state
≈60 MiB/seq aggregate (~0.5 GiB @8 seqs).

| Scenario | VRAM (8× P104, util 0.90/0.95) | RAM (62 GiB host) | Disk | Projected decode | Projected prefill / TTFT | Verdict |
|---|---|---|---|---|---|---|
| **(a) FP8 body resident + PLE host-resident** | **36.96 GiB** body (39.68 GB) + KV ~0.66 GiB @8K / ~2.7 @32K / ~10.6 @128K + GDN state ~0.5 GiB @8 seqs; fits util 0.90 (~59 GiB) with ~20–22 GiB headroom at 8K–32K; 128K tighter; 256K tight | **19.07 GiB** (20.48 GB) PLE table pinned host, within ≤~25 GB alone; keep PLE pinned, do not combine with body offload/prefetch | **60.16 GB** on SATA (no NVMe); load projected ~8–12 min (measured 186 s for 21.9 GB Qwen3.6 weights) + Triton warm-up | **~0.4–1.1 tok/s** (central 0.6–0.8; TPOT 1.0–2.5 s); anchored to measured Qwen3.6 1.528 tok/s with 1.3–3× slowdown for FP32-dequant-to-FP16 + QSA indexer/prepare + HC + PLE + eager | baseline ~225 tok/s; Qwen4 software dequant + QSA may give ~50–150 tok/s → 4K TTFT **~27–80 s**, 8K ~55–160 s (first request adds cold JIT) | **Conditional / prototype-first** after model port + #15 P1 + QSA/indexer FP16 adaptation; 8K–32K realistic |
| **(b) INT4-expert requant + PLE host** | **~21.6 GiB** body (~16.51 GB INT4 experts + 6.66 GB rest) + same KV/state; ~37 GiB headroom at util 0.90 | same 19.07 GiB pinned PLE | 60.16 GB official checkpoint; offline conversion needs extra ~23.17 GB (body) or ~43.65 GB total | **~0.8–1.4 tok/s** (central 1.0–1.2; TPOT 0.7–1.25 s); bounded by measured Qwen3.6 GPTQ-Int4 1.528 tok/s (same 3B-active 40-layer class), 1.1–1.8× slower for PLE/QSA/HC | closer to measured Qwen3.6: ~100–225 tok/s → 4K TTFT ~18–40 s | **Best memory/perf shape**, but needs block-FP8→INT4 requant (no in-tree path) + validated W4A16 MoE E2E; evaluate after (a) |
| **(c) FP8 body host-offloaded** | fits VRAM but capacity extension only | **No-go:** PLE 20.48 GB + body 39.68 GB = 60.16 GB (56.0 GiB) host data; body pinned far above ≤25 GB budget (OOM at 23.2 GiB); even experts-only 33.02 GB + 20.48 GB PLE = 53.5 GB; pinned 33 GB > budget | 60.16 GB on SATA | theoretical if host allowed: ~0.4–0.8 pinned / 0.15–0.4 pageable; **no-go on current host** | UVA re-reads per M-tile; 4K prefill hundreds of seconds to minutes | **No-go for frankenrig** |
| **(d) FP16-at-load** | 113.65–120.31 GB >> 59–62 GiB usable | 106–112 GiB > 62 GiB host | would need ~114–120 GB | ~0.01 tok/s if streamed from SATA (~116–135 s/token) | no-go | **No-go** (matches #15/#18) |

Caveats (`projected`): PLE 20.48 GB pinned is within the ≤25 GB budget *by
itself* but tight against host OOM observed at 23.2 GiB pinned with copies;
`cudaHostAlloc` to 32 GiB is verified (#18 §6.1). QSA overhead, software
block-FP8 dequant cost and PLE UVA lookup latency are unmeasured. Throughput
ranges are anchored to measured Qwen3.6's TP=8 GPTQ-Int4 1.528 tok/s, not to
a Qwen4 run; TP=8 gives VRAM capacity, not single-stream speed (#18 §4.4).

**Qwen4 verdict:** **no-go today; conditional prototype-first, defer.** The
gates, in order: (1) #15 P1 software block-FP8→FP16 (or P3 INT4 requant +
validated W4A16 MoE E2E); (2) minimal language-only Qwen4Exp port (model, QSA,
PLE, GDN, config vendoring, no MTP/vision/parsers) including the V1/V2 PLE
ngram runner path; (3) QSA indexer/attention/prepare FP16 adaptation plus the
48 KiB/`evict_first`/`BLOCK_N`/tile guards from §3.3; (4) TP=8 frankenrig run
at 8K/32K with PLE pinned UVA measuring load, decode tok/s, TTFT, host RSS and
QSA correctness. Until then keep Qwen3.6-35B-A3B (measured 1.528 tok/s TP=8)
as the working 3B-active baseline.

## 4. NemoChonk-Nano-95B-A7B

### 4.1 Architecture and checkpoint facts (verified (checkpoint))

`mistralai/NemoChonk-Nano-95B-A7B-Preview` (last modified 2026-12-21):

- No `config.json`; Mistral `params.json` only, with
  `"converted": {"PackMxfp4RoutedExperts": true}`, `quantization` block
  (`qformat_weight="fp8_e4m3"`, `use_ue8m0_for_qscales=true`,
  `quantize_attn_projections=true`), `experts_fake_quant="mxfp4"`, and
  `dsa.fp8_indexer=true`, `dsa.fp8_kv_cache=true` (both rejected by the fork
  below CC 8.9, `platforms/cuda.py:213-230`).
- Index `consolidated.safetensors.index.json`:
  `total_size = 63,283,851,710` B (**63.284 GB = 58.94 GiB**), 4 shards,
  60,861 tensors. Dtypes: U8 59,392 tensors / **49.627 GB** (all routed-expert
  packed weights + E8M0 scales), BF16 1,328 / 13.494 GB, F32 141 / 0.163 GB.
- **40 decoder blocks from 72 sublayers**: 32 GDP (`M`) + 8 full/DSA (`*`),
  28 MoE (`E`), 4 dense FFN (`-`) at blocks 0,1,38,39; DSA blocks
  3,7,12,17,22,27,32,36, each with its own indexer (`sharing` all `full`).
- MoE geometry: latent MoE `dim=3072` → `expert_latent_dim=768`,
  `expert_hidden_dim=4096`, 512 experts, top-10, 1 shared expert,
  `routed_scale=3.16`, clamped-ReLU² scale 16, normalized-sigmoid routing,
  `unemb_logits_in_fp32=true`. DSA: `topk=2048`, 4 heads, head_dim 128.
- Dense weights are stored **BF16** with F32 power-of-two `qscale_weight`
  (sampled weights are not on an E4M3 grid); upstream's load-time BF16→MXFP8
  conversion is a lossy re-quantization and is unnecessary on Pascal.
- Routed experts: 28 MoE layers × 512 experts = **47.916 GB** main +
  **1.711 GB** MTP (1 layer) = **49.627 GB** (matches #15's 47.92 GB; fixes
  #15's "1,024 MTP expert tensors/scales" to 2,048 tensors / 1.711 GB).
  Non-expert text-only = **10.151 GB** (BF16 9.997 + F32 0.154); vision
  **3.339 GB** (1.637B params); active params **6.760B** (dense active 4.193B
  plus routed active 1.762B plus embedding 0.805B); active routed-expert traffic
  **0.936 GB/token** (trunk) / 0.969 GB/token with MTP; FP16 dequantised active
  experts = **3.523 GB/token** aggregate (0.440 GB/rank).
- Tokenizer: `tekken.json` v15 (33.5 MB, vocab 262,144); fork pins
  `mistral_common >= 1.9.1`, upstream `vllm-project/vllm#75326` targets `>= 1.13.0`.

### 4.2 Porting surface and dependencies

- `vllm-project/vllm#75326` adds 57 files / +12,146/−50; its text-only
  Pascal-relevant subset (no MTP, no SP/fused-AR, no FP8, no CuTeDSL, no
  FlashInfer experts) is **~7.9–8.3k LOC across ~25 files**; with adapted
  tests/recipes ~8.5–9.6k. Skipped: CuTeDSL all-reduce 1,115, FlashInfer MXFP4
  MoE/tactics 641, MTP 424, full SP/AR 923, FP8 sparse-MQA cache 113, most of
  the 1,175 test lines.
- `vllm-project/vllm#75967` is **not** a prerequisite: its 14 files are all
  `vllm/models/nemotron_shortcut/**` + tests (the new `_uniform_slots_kernel`
  is 0 B shared, 12 regs); the model's files are all from `vllm-project/vllm#75326`, renamed
  `mistral_large5/` → `mistral5/` by `vllm-project/vllm#75716`.
- Related patterns: `vllm-project/vllm#64406` adds routed-only MXFP4 gathering in
  `OCP_MXQuantizationEmulationTritonExperts`; `vllm-project/vllm#68086` adds pure-Triton
  `_dequant_routed_mxfp4_kernel` (4,096 B) / `_rank_routed_experts_kernel`
  (2,048 B) / `_renumber_routed_experts_kernel` (0 B) that **compile and fit
  on sm_61** but are gated `is_rocm() and dtype == bfloat16` and still need
  `amd-quark` for the OCP emulation path; `vllm-project/vllm#50814` is a load-time dequant
  switch only (also `amd-quark`); `vllm-project/vllm#62054` host-resident sorted MoE is
  **already adapted in the fork** (#18 §3.2, `fused_moe.py:1639-1665`,
  `:1800-1850`) and is what a narrow UVA expert offload relies on.
- Fork prerequisites not in `vllm-project/vllm#75326`'s diff: pure-torch/Triton MXFP4 dequant
  (fork `mxfp4_utils.py:118-130` raises `ImportError` without `amd-quark`),
  routed-only emulation MoE method on fork `FusedMoE` (no `RoutedExperts` /
  `FusedMoEFactory`), `MoEActivation.CLAMPED_RELU2_NO_MUL` +
  `activation_clamped_relu2_limit` plumbing, `mistral_common >= 1.13` +
  tokenizer adaptation, `PreTrainedConfig` → `PretrainedConfig` rename, and
  missing helper modules (`mamba/gdn/base.py`, `mamba/checkpoint.py`,
  `kimi_k3.common.dsa_cache`, `kv_cache_layout.py`, `SparseCacheRole`,
  `SelfAddressedMLASpec`, `vllm/third_party/flash_linear_attention`,
  `breakable_cudagraph.py`, `sparse_mla_prefill_workspace_factor`).

### 4.3 `MistralLarge5QuantConfig` gates and Pascal replacements (verified (upstream))

Upstream `quant_config.py` at `ca8a384c` is a thin config: MXFP4 routed
experts via the shared `Mxfp4MoEMethod`, dense linears MXFP8 when
`mxfp8_linears` (Nano) else unquantized (Flash). Every `sm_61` blocker and
replacement:

| # | Blocker | Pascal replacement |
|---|---|---|
| 1 | `get_supported_act_dtypes() == [bfloat16]` (`:34-36`); the global gate rejects `--dtype half` (`vllm/config/vllm.py:495-525`), BF16 is rejected on CC < 8.0 (`cuda.py:132-140`) | Return `[torch.float16]` (or `[float16, bfloat16]`) and run `--dtype half` |
| 2 | `get_min_capability() == 90` (`:38-40`), enforced at `vllm/config/vllm.py:509-515` | Lower to 60/61 **only** for the emulation path; gate real hardware backends separately |
| 3 | `from_config` requires `mxfp8_linears`; the parser sets it `bool(quantization)` (`configs/mistral.py:431-441`) and `build_linear_method(..., "MXFP8", ...)` is absent in the fork | Force `mxfp8_linears=false` for `sm_61`; dense BF16 weights run via `UnquantizedLinearMethod` |
| 4 | ModelOpt MXFP8 dense: `ModelOptMxFp8Config` floor 100 / BF16-only (`modelopt.py:1482-1488`), hard-coded `FLASHINFER_CUTLASS` backend (`modelopt.py:1554`) | Skip dense quantization (BF16→FP16 is higher precision than upstream's lossy MXFP8 re-quant) |
| 5 | `isinstance(layer, RoutedExperts)` (`:53`) — fork has no `RoutedExperts` | Use `isinstance(layer, FusedMoE)` (`layer.py:275`) |
| 6 | `Mxfp4MoEMethod` picks `MARLIN` on CC 6.1 (`mxfp4.py:109-184,157-170`); Marlin requires CC≥75 (`marlin.cu:394-395`, `marlin_utils.py:55`) | New emulation MoE method (e.g. `Mxfp4EmulationMoEMethod`) on fork `FusedMoE`: create packed U8 weights + U8 E8M0 scales (no Marlin padding), on `apply` dedup/dequant distinct routed experts to FP16, call the existing unquantized Triton `fused_experts`, scatter outputs |
| 7 | `mxfp4` dequant depends on `amd-quark` (`mxfp4_utils.py:118-130`); no pure-torch fallback | Pure-torch/Triton E2M1×E8M0→FP16 dequant (or adapt `vllm-project/vllm#68086`'s kernels to CUDA/fp16); fork's `fused_experts_impl(ocp_mx_scheme=...)` dequantises whole stacked weights (805 MB/rank/layer at TP=8) and is prohibitive |
| 8 | `Mxfp4Config` floor 80 / BF16-only (`mxfp4.py:196-206`) | Do not use for NemoChonk; keep the dedicated `mistral_large5` config with emulation method |
| 9 | `QuantizedActivation`/`kMxfp8Dynamic` plumbing in model code (`model.py:33`, `gdp.py:21`, `sparse_mqa.py:46`, `wide_residual.py:13`, `mlp.py:7`, `moe.py:22`) — `fusion/quant_activation.py` absent | Strip; pass plain FP16 tensors; remove MXFP8 `QUANTIZE` kernel cells |
| 10 | FlashInfer CuTeDSL MXFP4 experts/tactics — SM100/103 only | Skip |
| 11 | Humming/FlashInfer activation maps | Skip |
| 12 | `params.json` `fp8_indexer=true`/`fp8_kv_cache=true`; upstream verify hook defaults `cache_dtype="fp8_ds_mla"` when `index_topk` is set | Force non-FP8 (FP16) KV cache and `dsa_fp8_indexer=false`; numeric deviation from training needs accuracy validation |
| 13 | Upstream uses `PreTrainedConfig` (transformers 5); fork 4.56 has `PretrainedConfig` | Rename or add a compatibility alias |

`params.json` load flow (`verified (upstream)`): `--config-format mistral`
(auto-detected for Mistral repos), `adapt_config_dict` detects ML5 from
`hybrid_layer_pattern` + `gdp`, `PackMxfp4RoutedExperts=true` sets
`quantization_config = {"quant_method": "mistral_large5", "mxfp8_linears":
bool(quantization)}`. With `mxfp8_linears=false` all `qscale_weight` tensors
are yielded to `AutoWeightsLoader`, which raises for unmatched weights
(`models/utils.py:186-215`), so a port must drop `*.qscale_weight` in weight
preparation. The tokenizer is `tekken.json` v15.

Also note the commercial license restriction (Mistral 5 Ecosystem Open-Weight
License) flagged in the spike; this is a non-technical consideration for the
project owner.

### 4.4 `sm_61` kernel and attention audit (verified (sm_61, offline))

The NemoChonk/Mistral-5 sweep compiled **187 rows**: **127 fit ≤49,152 B, 26
compiled but exceeded, 34 failed to compile**; all successful rows reported
`.target sm_61`. Representative results:

- **Sparse MQA (`sparse_mqa_triton.py`) is the largest 48 KiB risk.** At the
  shipped tiling (`BLOCK_N=64`, head_dim 256, `num_stages=2`, BF16) the final
  and split kernels use **81,920 B** (`BLOCK_H=16`), **98,304 B**
  (`BLOCK_H=32`) and **131,072 B** (`BLOCK_H=64`) — 1.67×–2.67× the limit
  (18 over-limit rows), with heavy stack spills. A fitting guard exists:
  `BLOCK_N=16`, `num_warps=8`, `num_stages=1`, `BLOCK_H≤32` (16 for h_q>32)
  gives **32,768 B** (128 regs, 0 stack) for Nano's 16 heads and **49,152 B**
  (255 regs) for Flash's 32 heads; `BLOCK_N=8` does not compile
  (`tl.dot` minimum tile); `BLOCK_N=32` with warps=8 also reaches exactly
  49,152 B. Expect a large slowdown from 4× more loop iterations over
  `topk=2048` plus BF16/FP16 emulation `(projected)`. The backend itself
  advertises only CC 9/10 and `bfloat16` (`sparse_mqa.py:170,227-228`;
  `_run_sparse_mqa` asserts bf16).
- **FP8 `e4m3fn` is structurally unavailable on sm_61:** 22 rows fail at IR
  creation (`type fp8e4nv not supported in this architecture. The supported
  fp8 dtypes are ('fp8e4b15', 'fp8e5')`), covering both FP8 indexer kernels,
  the FP8 sparse-MQA final/split, `_gather_mqa_fp8_rows_kernel`,
  `_write_fp8_rows_kernel`, and the MXFP8 `QUANTIZE` branch of
  `_fused_wide_read_rms_norm_kernel`. `params.json` requests
  `fp8_kv_cache=true`/`fp8_indexer=true`.
- **The DSA indexer has no CUDA fallback without DeepGEMM:**
  `SparseAttnIndexer.__init__` raises
  `RuntimeError("Sparse Attention Indexer CUDA op requires DeepGEMM support in
  the current vLLM environment.")` when `is_cuda() and not has_deep_gemm()`;
  scoring calls DeepGEMM `fp8_fp4_mqa_logits`/`fp8_fp4_paged_mqa_logits`.
  A new non-DeepGEMM indexer (Triton/torch QK scores + top-k + paged cache
  update) is required — the largest single kernel gap after 48 KiB.
- **GDP decode-prep GEMM:** all realistic `SPLIT_K>1` configs fail ptxas with
  `Feature '.acq_rel' requires .target sm_70 or higher`
  (`tl.atomic_add(..., sem="acq_rel")`). `SPLIT_K=1` probes fit with
  `BLOCK_K=64`/`BLOCK_N=128` = 32,768 B, `BLOCK_K=32` = 16,384 B, or
  `BLOCK_N=64` = 32,768 B; `BK=128` is 65,536 B. The kernel is gated behind
  FlashInfer Cake GDP (SM100-only `_use_fused_decode_prep`), so bypassing it
  on Pascal is possible.
- **PDL:** `LAUNCH_PDL=True` emits `griddepcontrol`/`.wait`/
  `.launch_dependents` and fails ptxas (`requires .target sm_90 or higher`) in
  `_gdn_decode_prep_gemv_kernel`, `_clamped_relu2_kernel`, and
  `_fused_wide_read_rms_norm_kernel`; the fork has **no**
  `current_platform.is_arch_support_pdl()` (upstream CUDA returns
  `has_device_capability(90)`).
- **Fitting kernels:** `_bounded_log_decay_kernel` 0 B, `_clamped_relu2_kernel`
  0 B, `_sigmoid_bias_topk_kernel` 512 B (bitonic `tl.topk`, ≤256 tokens) /
  0 B (loop), wide residual non-quant 64 B, `_gdn_decode_prep_gemv_kernel`
  2,048 B (6/6 non-PDL), `_sparse_mqa_merge_kernel` 0 B,
  `sparse_mla_index_remap_kernel` 8,192 B, and `vllm-project/vllm#68086`'s three routed
  dequant kernels (4,096/2,048/0 B). The **fork's** `fused_moe_kernel`
  fits 32,768 B for all 26 tested NemoChonk latent-MoE shapes but spills
  REG 32 / STACK 2,800–10,696 B/thread — the existing Qwen3.6 GPTQ-MoE path,
  workable but spill-heavy.
- **Other hardware gates disabled on sm_61:** cuDNN Frost GDP and FlashInfer
  Cake GDP, `sp_mla_prefill` SM100 paths, CuTeDSL/FlashInfer experts,
  FlashMLA sparse-MQA SM100; upstream `vllm/third_party/flash_linear_attention`
  (the GDP fallback) is absent in the fork (fork FLA lives at
  `vllm/model_executor/layers/fla/ops` and was audited in #17; upstream's copy
  adds files and must be re-audited).

Overall: NemoChonk is **not** a 48 KiB guard task. Beyond the MQA tiling, the
blockers are FP8, a DeepGEMM-only indexer, MXFP4/`amd-quark` backend gaps,
BF16-only gates, `mistral_common` and missing platform modules.

### 4.5 Footprint, offload and projected throughput

Per-rank at TP=8 (`verified (checkpoint)` + sharding assumptions): non-expert
text-only **1.586 GB/rank** (sharded dense/attention/shared/dense FFN/embed/lm_head
1.201 + replicated indexer/latent/router/norms 0.385), routed experts
**5.990 GB/rank**, MTP experts 0.214 GB/rank, vision +3.339 GB/rank if
multimodal (replicated; `--language-model-only` required). All-resident
text-only = **7.576 GB/rank** before runtime/KV, versus 7.4 GB/rank at util
0.90 and 7.8 GB/rank at util 0.95 → **does not fit resident**. KV: 8 full-attn
layers × (K 256 + V 256) × 2 B = 8 KiB/token + indexer 2 KiB/token (FP16),
GDP state ~3.4 MiB/seq/rank; 8K context ≈80 MiB, 32K ≈0.33 GiB, 128K ≈1.4 GiB.
KV is not the limiting resource; host RAM/PCIe is.

Offload options (all **projected**):

| Option | Host bytes | Pinned GiB | Verdict |
|---|---:|---:|---|
| All main+MTP routed experts (UVA) | 49.627 GB | 46.24 GiB | exceeds ≤~25 GB safe budget by ~1.9×; not viable |
| All experts with prefetch | 49.627 GB | ~92.5 GiB (2×) | impossible on 62 GiB host |
| All experts pageable | 49.627 GB | 46.24 GiB unpinned | fragile, pageable ~1.5–2.5 GB/s; no-go |
| **Narrow offload 5–12 GB** | 5–12 GB | 4.7–11.2 GiB | workable, single UVA copy; **recommended 8–12 GB** |
| NVMe/disk streaming | 49.6 GB | — | no NVMe; SATA 0.52 GB/s ≈95 s/read; no-go |

VRAM-driven offload need at TP=8: util 0.90 **8.6 GB**, util 0.95 **5.4 GB**
(32K: 13.4 / 10.2 GB); with MTP add ~2.0 GB. Recommended operating point:
**8–12 GB narrow offload** (`--cpu-offload-gb` 1.0–1.5 per GPU with
`--cpu-offload-params experts`, UVA, per-GPU semantics in
`vllm/config/offload.py:17-49`; `uva.py:64-103` stops at the per-rank budget),
`--dtype half --language-model-only`, MTP off, `--max-model-len` 8K–32K, util
0.90.

Decode projection (TP=8, all **(projected)**): resident TPOT ≈1.9–3.0 s/token
(0.33–0.53 tok/s) central ~2.4 s (0.42), derived by scaling the measured
Qwen1.5-MoE-A2.7B (0.847 s/token) and Qwen3.6 (0.654 s/token) TP=8 baselines by
active params (6.76/2.7 ≈ 2.5×; 6.76/3.0 ≈ 2.25×) and applying a 1.0–1.5×
factor for MXFP4 dequant, GDP Householder ×3 and DSA indexer/sparse attention.

| Scenario | Offloaded bytes/token | PCIe term @5 GB/s aggregate | TPOT | Decode |
|---|---:|---:|---:|---:|
| **UVA selective narrow 8–12 GB (recommended)** | 0.156–0.234 GB | 0.031–0.047 s | 1.93–3.05 s | **0.33–0.52 tok/s** |
| UVA selective all 49.6 GB | 0.936–0.969 GB | 0.187–0.194 s | 2.09–3.19 s | 0.31–0.48 (host fails) |
| Prefetch narrow 8–12 GB | copies 8–12 GB/forward | 1.6–2.4 s | 3.5–5.4 s | 0.18–0.29 (host ~15–22 GiB borderline) |
| Prefetch all 49.6 GB | copies 49.6 GB/forward | 9.9 s | 11.8–12.9 s | 0.08–0.09 (host OOM) |
| TP=1 all dense+experts UVA | 9.32 GB/token | 11.65 s @0.8 GB/s | ~12–14 s | ~0.07–0.08 (10.15 GB dense cannot fit one P104) |
| TP=8 with 4-bit planning figure 3.35 GB/token | 3.35 GB | 0.67 s | 2.57–3.67 s | 0.27–0.39 (#18 ≤1.5 is PCIe-only ceiling) |

Prefill is dominated by dense compute: 4K ≈**85–170 s** projected (2.5–5× the
Qwen3.6 4K ~34 s datum); narrow UVA adds ~2–10 s PCIe per 4K prompt; narrow
prefetch 3.2–4.8 s per 4K; all-expert 20–40+ s and host-invalid. Routed-only
dequant temp is ~805 MB/rank/layer at TP=8 (512 experts × 1,572,864 B), ~6.4 GB
at TP=1; cap `max_num_batched_tokens` (512–1024) or dequant in sub-chunks.
Cold start projected ≥10 min (more kernels than Qwen3.6's ~450 s); mount
`TRITON_CACHE_DIR`, raise `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`. Multimodal is
not viable (vision replicated 3.34 GB/rank leaves no expert VRAM; would need
~34 GB offload > pinned budget).

**NemoChonk verdict:** **as-is no-go; defer / conditional no-go for a full port
now.** Three decoupled Pascal spikes (each testable on one P104, no model
port): (i) pure-torch/Triton routed-only MXFP4 dedup+dequant + fork
`fused_experts` on synthetic shapes; (ii) an FP16 sparse-MQA + non-FP8,
DeepGEMM-free indexer prototype for `topk=2048`; (iii) a 48 KiB audit of the
GDP/wide-residual/MoE kernels for the new shapes plus an
`is_arch_support_pdl()` guard. Only if those pass: port the model (~8–10k LOC)
and validate with narrow 8–12 GB UVA offload at TP=8. Projected planning
envelope **≤~0.5 tok/s**, central ~0.4, plausible floor 0.2.

## 5. Muse-Glimmer-1.5-30B

### 5.1 Architecture and checkpoint facts (verified (checkpoint))

`meta-models/Muse-Glimmer-1.5-30B` (sha
`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, last modified 2026-12-18):

- BF16, `architectures=["MuseGlimmerForConditionalGeneration"]`,
  `model_type="muse_glimmer"`, index `total_size = 59,553,253,376` B
  (**59.55 GB**), 1,436 tensors, 12 shards; **29.78B params** (27.85B text +
  1.92B vision; the model card says ~30B).
- Text: **52 layers**, hidden 6656, 32 query heads / 2 KV heads, head_dim 128,
  intermediate 19968, vocab 202,048, max positions 1,048,576, `sliding_window`
  2048, `qk_scale_factor` 3.87, `output_multiplier` 0.196116,
  `final_logit_softcapping` 20.0, `rope_parameters` theta 500000.
  `layer_types` = **39 `sliding_attention` + 13 `full_attention`** (full at
  3,7,…,51); `layer_rope_theta` is 500000 everywhere except **0 (NoPE) on the
  13 full-attention layers** (iRoPE).
- Vision: 50 layers, hidden 1536, 16 heads, 37 window + 13 full; 1.5 adds
  `use_ij_pos_encoding` and `video_compression_ratio=4`
  (`huggingface/transformers#52262` still open upstream; the 1.5 sampling/
  resize code lives in vLLM's `_call_hf_processor` workarounds).
- FP16 weights: text **55.71 GB** (layers 50.33 GB + embed + untied lm_head
  5.38 GB), vision **3.84 GB**, total **59.55 GB**. KV: **26,624 B/token/rank**
  at TP=8 (52 layers × K+V × 1 KV head × 128 × 2 B; KV heads replicated 4× at
  TP=8), 104 MiB/rank @4K, 208 MiB @8K, 832 MiB @32K. TP must divide 32.
- Official quant variants: `-INT4` (16.02 GB, custom QAT `fractional_q4`: U8
  `weight_packed` + F16 `weight_scale`/`weight_offset`), `-NVFP4` (17.40 GB,
  ModelOpt `MIXED_PRECISION`, group 16), `-assistant` DFlash2 draft head
  (5.54 GB, optional). No official AWQ/GPTQ/WNA16.
- Community W4A16/GPTQ: `Firworks/Muse-Glimmer-1.5-30B-awq` (22.201 GB,
  compressed-tensors `pack-quantized` int4 g128 **symmetric**, BF16 scales,
  ignore = 304 vision tensors + `lm_head`) and `diyarcelik/...-GPTQ-Int4`
  (22.201 GB, same symmetric layout) map to the #15-validated
  compressed-tensors WNA16 dense path (Exllama, floor 60);
  `stelterlab/...-W4A16-AWQ` is **asymmetric** (`weight_zero_point` → `uint4`)
  and is **not** supported by Exllama's `SUPPORTED_QUANT_TYPES`;
  `muni501/...-GPTQ-Int4-G128` (22.312 GB) is GPTQ-4-bit whose `gptq_gemm` is
  flagged buggy upstream; `halt95/...-Merlin` uses custom rotations
  (incompatible); `Firworks/...-fp8` (34.393 GB) is block-FP8 (no FP8 on sm_61).

### 5.2 Porting surface, dependencies and fork gaps

Upstream: `vllm-project/vllm#51655` (base 1.0, +4,333/−16 / 21 files) + `vllm-project/vllm#75696` (1.5, +721/−78
/ 5 files) + `vllm-project/vllm#76099` (optional `F.rms_norm`, +7/−10 / 1 file). `vllm-project/vllm#60823`
deleted the vendored vLLM config/processor, so at `vllm-project/vllm#75696` the model imports
`transformers` classes directly (`muse_glimmer.py:48`). `vllm-project/vllm#61448` fusion passes
and `vllm-project/vllm#76086`'s post-1.5 Triton decoder are optional and target the fork's
eager backend / absent `vllm/models/` layout.

Porting estimate (`verified (upstream)` + fork edits): model path **~3.0–3.1k
LOC / ~7 files** (75696 model 1,981 L + vendored config 389 + processor 582 +
registrations ~22 + ~50–100 adaptation lines); + parsers ≈4.0k; + selective
tests ≈5.0k; + DFlash (`vllm-project/vllm#36847`, ~1.6k LOC / 17 files) ≈6.6k — optional.

`transformers` blocker and options (`verified (upstream/checkpoint)`):

- `MuseGlimmerConfig`/`MuseGlimmerProcessor` first ship in **transformers
  5.15.0** (`huggingface/transformers#47867`); the fork pins `>=4.56.0, <5`;
  upstream `vllm-project/vllm#75696` requires `>= 5.18.0, < 5.28.0` (with `vllm-project/vllm#71846`).
- **Option A — lift the pin to ≥5.18, <5.28**: removes vendoring but is a
  fork-wide migration (`vllm-project/vllm#45161` 19 files + dependency bumps
  `huggingface_hub >=2.6`, `tokenizers >=0.23.1,<0.24`, `safetensors >=0.8` +
  `vllm-project/vllm#58550` "use Transformers v5 names" drift touching 218 files). **High
  risk; needs its own ticket.**
- **Option B — vendor the `vllm-project/vllm#51655` config (389 L, `Qwen3Config`/
  `PretrainedConfig`) and processor (582 L, `BatchFeature`/`BaseImageProcessor`/
  `ProcessorMixin`/`BaseVideoProcessor`, all present in 4.x)**, add the 1.5
  vision fields (`use_ij_pos_encoding`, `video_compression_ratio`) and
  reconcile the 1.5 video/grid-thw processor contract. **Medium risk,
  contained to the model path.** Recommended unless the project separately
  modernizes transformers.

Six fork API gaps the port must resolve (`verified (local)` vs upstream):

1. `WeightsMapper(orig_to_new_regex=..., orig_to_new_stacked=...)`
   (`muse_glimmer.py:1719-1800`) — fork `models/utils.py:46-106` has only
   `orig_to_new_substr`/`prefix`/`suffix`; either backport the mapper or
   rewrite the mapping for the older API.
2. `configure_mm_token_handling` (`muse_glimmer.py:1869`) absent in fork
   `interfaces.py` — backport or drop (verify no duplicate-token check is lost).
3. `EagleModelMixin` / `_maybe_add_hidden_state` (`muse_glimmer.py:1634,1690,
   1698`) absent — backport the mixin or strip aux-hidden-state collection
   (fine without DFlash).
4. `is_vit_use_data_parallel(num_heads)` (`muse_glimmer.py:793`) vs fork
   `models/vision.py:127` taking no argument — call with no argument or
   backport the signature.
5. `get_fp8_padded_hidden_size(...)` (`muse_glimmer.py:115,1003,1179`) absent
   in fork `vision.py` — only needed for FP8 ViT attention (unsupported on
   sm_61); stub/return None.
6. `MMEncoderAttention.maybe_compute_seq_lens(backend, cu_seqlens, device)`
   (`muse_glimmer.py:1161`) vs fork `maybe_compute_sequence_lengths`/
   `maybe_recompute_cu_seqlens` (`mm_encoder_attention.py:122-160`) — rename/
   adapt arguments (both only special-case FlashInfer and no-op on sm_61).

Also: `MultiModalDummyOptions` → fork `MMDummyOptions`; and under Option B
the vendored processor's old field names (`image_pixel_values`/
`image_feature_sizes`) must be reconciled with the 1.5 model's transformers-5
grid contract (`pixel_values`/`image_grid_thw`, video equivalents).

**Non-JSON ATEM/channel parsers** (`verified (upstream)`, `vllm-project/vllm#51655`/`vllm-project/vllm#75696`):
Muse-Glimmer does **not** emit JSON tool calls and does not wrap reasoning in
`<think>`. Assistant turns are channel-scoped text
(`to=self`, `to=<tool>.<fn>`, `to=user`, `to=commentary`) with an XML-ish
`<atem:function_calls>`/`<atem:invoke>`/`<atem:parameter>` format.
`muse_glimmer_tool_parser.py` (501 L at `6adad0876`) and
`muse_glimmer_reasoning_parser.py` (327 L) are used together, with
`supports_required_and_named=False` (no JSON guided decoding); the reasoning
parser is regex-based over decoded text (forces `skip_special_tokens=False`).
The `vllm-project/vllm#51655` standalone parser files import protocol modules that exist in the
fork; the `vllm-project/vllm#75696`/`vllm-project/vllm#62207` generic files import
`vllm.entrypoints.generate.base.protocol`, which does **not** exist in the
fork. The 1.5 delta is +12/−9 (reasoning) and +2/−2 (tool) plus the
`commentary` recipient. Parser ports are recommended for parity but optional
for plain text generation.

**DFlash spec decode** (`vllm-project/vllm#36847`, `vllm/v1/spec_decode/dflash.py` 282 L +
`qwen3_dflash.py` 619 L + plumbing, ~1,577 lines / 17 files) is absent in the
fork; optional and not needed for a first serving port.

### 5.3 Quantization / memory strategy

- **W4A16 compressed-tensors (Firworks/diyarcelik symmetric int4 g128):**
  closest fit to the #15-validated path (`CompressedTensorsWNA16` dense →
  `ExllamaLinearKernel`, config/scheme/kernel floor 60). Needs `--dtype half`,
  the model port passing `quant_config` to all LM layers (and to
  `VocabParallelEmbedding` for quantized-embed formats), vision tower
  unquantized (`quant_config=None`), and `hf_to_vllm_mapper` exposed before
  quantization resolution. The only sm_61 WNA16 datum is TinyLlama-1.1B TP=1
  at ≈0.66 s/token (load 179.58 s, Exllama warmup 143.86 s) — **throughput
  unproven at this size** (explicit `(projected)` risk).
- **GPTQ 4-bit:** fork `GPTQConfig` floor 60 and `gptq_gemm` exist, but
  upstream logs "4-bit gptq_gemm kernel for GPTQ is buggy" (`gptq.py:96-101`),
  `gptq_marlin` needs CC 75, and #15 did not validate GPTQ dense on sm_61;
  `apply_vllm_mapper` only remaps `modules_in_block_to_quantize`. Lower
  confidence than compressed-tensors.
- **Online NVFP4→W4A16 requant (`vllm-project/vllm#60276`):** the online framework
  (`quantization/online/`, `vllm/config/quantization.py`) is absent in the
  fork and NVFP4 sources are ModelOpt/Quark (gates 75/89); **no-go on this
  tree** (#15 §3.2).
- **FP16 `--language-model-only` + offload:** full FP16 59.55 GB / LM-only
  55.71 GB; `--language-model-only` drops the 3.84 GB vision tower via
  `StageMissingLayer` (`interfaces.py:225-267`, `models/utils.py:500-517`).
  Prefetch offload is the dense-friendly path (UVA re-reads per M-tile; #18
  measured 7B UVA TTFT 105 s vs Prefetch 27.6 s); host pinned ≤~12 GB with
  ~2× prefetch amplification.
- **Official `fractional_q4` (16.02 GB):** needs a new vLLM quant method +
  dequant and handling of quantized embed/lm_head/vision; memory-best but a
  new quantization method, not a port — evaluate later.
- **Official NVFP4 (17.40 GB) / FP8 (34.39 GB):** no FP4/FP8 on sm_61
  (ModelOpt floors 89/75; block-FP8 needs #15's new dequant path); no-go
  today. GGUF/MLX/EXL3 are wrong engine formats.
- **KV quantization:** `kv_cache_dtype` fp8 is rejected below CC 8.9
  (`platforms/cuda.py:213-231`); the `vllm-project/vllm#75696` PR body's `--cache-type-k-swa`/
  `--cache-type-v-swa` flags are not in the merged code (they do not exist in
  `vllm/config/cache.py`/`arg_utils.py` at `db427dc2d`) and are out of scope.

### 5.4 SWA / iRoPE / gate on `sm_61` (verified (local))

- **No new kernels:** at `db427dc2d`, `muse_glimmer.py` contains no
  `@triton.jit`, `torch.library.custom_op` or `torch.ops.*`; it uses in-tree
  `RMSNorm`, `GemmaRMSNorm`, `ApplyRotaryEmb`, `Attention`,
  `MMEncoderAttention`, parallel linears, `get_rope` and plain torch
  `sigmoid`/`tanh`. No offline compile check is warranted for the base port.
- **iRoPE:** `use_rope = bool(layer_rope_theta[layer_idx])` → RoPE on the 39
  SWA layers, **NoPE on the 13 full-attention layers** (`muse_glimmer.py:1489`,
  `:1521-1532`). NEOX half-split (`is_neox_style=True`); weightless fp32
  QK-norm before RoPE; query pre-scaled by `qk_scale_factor`; attention scale
  `head_dim**-0.5`; no attention-logit soft cap; final logits
  `20*tanh((x*output_multiplier)/20)`. All compatible with fork `get_rope`
  (`rope_parameters` accepted), `RMSNorm(has_weight=False)`,
  `GemmaRMSNorm` (two eps).
- **Per-head sigmoid gate:** `output_gate_proj` (6656→4096) reads the layer
  input hidden states and computes `sigmoid(gate) * attn_output` before
  `o_proj` (`muse_glimmer.py:1512-1519,1570-1571`); 1.42B extra params
  (~4.8% of the model), one extra GEMM per layer, no custom kernel.
- **SWA on `CUDA_PAGED_ATTN`:** mixed `layer_types` → `is_interleaved` true
  (`transformers_utils/config.py:463-470`), so `CacheConfig.sliding_window`
  stays `None` and the 13 global layers are unwindowed; SWA layers get
  `per_layer_sliding_window=2048` (`attention.py:199-263`). SWA layers route
  through `chunked_prefill_paged_decode`; `_paged_sliding_window()` returns
  `window_left+1 = 2048` (#16 fix). Fits the sm_61 tiles (head_size 128,
  fp16): prefill `(64,32)` = **49,152 B** (warps 8); decode **16,384 B**
  (block 16) / **24,576 B** (block 32), well within 49,152 B (derived from
  the fork's #16-audited tile formulas; no Muse offline compile was run).
  KV cache specs:
  `SlidingWindowSpec` + `FullAttentionSpec` (two V1 groups). Fast paths stay
  disabled for SWA layers; custom CUDA paged attention is used only for global
  layers. No ALiBi (`alibi_slopes=None`), so the pre-existing ALiBi+SWA Pascal
  limitation is not hit.
- **`TRITON_ATTN`:** valid alternative; `_get_tile_size` returns tile 32
  (prefill) / 16 (decode) for these shapes; fp16-KV bypasses the fp8 guard;
  Pascal fp16→fp32 output fallback exists.
- **Vision:** `MMEncoderAttention` backend on sm_61 is `TORCH_SDPA`
  (`platforms/cuda.py:500-506`); `ApplyRotaryEmb` runs its native torch path;
  no `sm_61` kernel risk (slow, prefill-only).
- Remaining gap: an actual Muse-Glimmer E2E run (blocked on the port + a
  fitting checkpoint). The attention/SWA correctness risk on the fork's
  default backend is **low** — same path validated in #16.

### 5.5 Footprint and projected throughput

Measured constants from §1.5; all target numbers are **(projected)**.

| Configuration | Total | Per GPU at TP=8 | Resident util 0.90 (59 GB)? | Resident util 0.95 (62 GB)? |
|---|---:|---:|---|---|
| FP16 full (text+vision) | 59.55 GB | 7.44 GB | No (−0.55 GB) | Marginal (2.45 GB headroom) |
| FP16 `--language-model-only` | 55.71 GB | 6.96 GB | Marginal (3.29 GB total, 0.41 GB/GPU) | Workable (6.29 GB total, 0.79 GB/GPU) |
| W4A16 compressed-tensors full | 22.20 GB | 2.78 GB | **Yes** | Yes |
| W4A16 compressed-tensors LM-only | 18.36 GB | 2.29 GB | Yes | Yes |
| GPTQ-Int4 full / LM-only | 22.31 / 18.47 GB | 2.79 / 2.31 GB | Yes | Yes |
| Official INT4 / NVFP4 | 16.02 / 17.40 GB | 2.00 / 2.18 GB | (format unsupported) | — |

- About the FP16 LM-only fit: the 0.41 GB/GPU headroom at util 0.90 is easily
  consumed by one batched-token chunk (`lm_head` logits `[B, 202048]` fp16 =
  404 KB/token → 207 MB at `--max-num-batched-tokens 512`), so util 0.95 with a
  small `--max-num-batched-tokens` (≤128) and short `--max-model-len` is
  required.
- **Decode, resident FP16 LM-only (TP=8):** scanning 45.9–106.6 GB/s effective
  per-GPU dense weight bandwidth (calibrated from measured Qwen2.5-3B TP=1 =
  106.6 GB/s and Qwen2.5-7B TP=4 = 45.9 GB/s) gives 6.6–15.3 tok/s before
  conservative overhead; the **planning number is ≈5–8 tok/s (TPOT
  0.13–0.20 s, projected)**, reduced for TP=8 all-reduce/attention/launch
  overhead at 52 layers. No dense TP=8 measurement exists.
- **Decode, W4A16 resident:** memory-clean (2.29–2.78 GB/GPU) but throughput
  **unproven**. Weight traffic suggests 21–61 ms/token (≈16–46 tok/s) only if
  the Exllama dequant behaves like a resident GEMM; the only sm_61 WNA16 datum
  (≈0.66 s/token on 1.1B, ~11× slower than Qwen2.5-3B FP16 despite 3× fewer
  params) extrapolates to **≈1–3 s/token (≈0.3–1 tok/s)** at 52 layers ×
  TP=8. Treat 0.3–1 tok/s as the unvalidated planning range; do not plan on
  >1–2 tok/s without a measurement.
- **Decode, FP16 LM-only + Prefetch offload** (measured #18 cost 0.15–0.25
  s/GiB total traffic at TP=8 pinned, 0.14 s resident baseline):

  | Offloaded FP16 (total) | Added/token | TPOT | tok/s | Host pinned (×2) |
  |---:|---:|---:|---:|---:|
  | 0 (resident, util 0.95) | 0 | 0.14 s | ~7 | 0 |
  | 4 GB | 0.6–1.0 s | 0.74–1.14 s | 0.9–1.4 | 8 GB |
  | 8 GB | 1.2–2.0 s | 1.34–2.14 s | 0.47–0.75 | 16 GB |
  | 12 GB (max pinned-safe) | 1.8–3.0 s | 1.94–3.14 s | 0.32–0.52 | 24 GB |
  | 24 GB (host-risk) | 3.6–6.0 s | 3.74–6.14 s | 0.16–0.27 | 48 GB |
  | 55.7 GB (full dense) | 8.4–13.9 s | 8.5–14.0 s | **0.07–0.12** | n/a |

  Full-dense lower bound: 55.7 GB / 5.0 GB/s = 11.1 s/token (wall-window
  3.56–4.39 GB/s → 12.7–16.7 s/token) → ≈0.06–0.09 tok/s; pageable
  (~1.5–2.5 GB/s) → 22–40 s/token.
- **Prefill/TTFT:** 4K ≈**1.5–5 min** resident projected (scaling measured
  Qwen3.6 ≈227 prompt tok/s by the ~10× active-parameter ratio gives ≈23
  prompt tok/s → 4K ≈180 s; a GEMM view gives 30–60 s). With 12 GB Prefetch
  add 2.4–3.3 s per chunked forward (e.g. ×8 chunks at 512 tokens → +19–26 s).
  Interactive TTFT is seconds-to-minutes regardless of decode rate.

**Muse-Glimmer verdict:** **do not port yet; first candidate after two bounded
prerequisites** (§6). The model has the smallest port and the lowest kernel/
attention risk of the three, and the only path that plausibly beats the
measured Qwen3.6 baseline is the FP16-LM-only resident configuration
(≈5–8 tok/s projected, marginal fit, minutes-scale prefill). W4A16 is
memory-optimal but its throughput is unproven; the Exllama measurement
(0.66 s/token on a 1.1B model) is a red flag. Next step, if chosen: decide the
transformers strategy (Option B preferred), port the model path (~3k LOC),
then run **one** TP=8 measurement of `Firworks/Muse-Glimmer-1.5-30B-awq` (or
`diyarcelik`) with `--dtype half --enforce-eager --max-model-len 4096
--gpu-memory-utilization 0.90` and record TPOT/TTFT. That single number
decides whether the W4A16 resident path is viable; only if it fails, consider
FP16 LM-only + Prefetch (≈0.3–0.75 tok/s).

## 6. Recommended target order and next steps

### 6.1 Bottom line

**No target is ready for a full port today.** All three need at least one
bounded prerequisite or decoupled prototype spike before a port is justified.
The validated Qwen3.6-35B-A3B recipe (measured 1.528 tok/s TP=8) remains the
working large-MoE baseline on this rig.

Based on the evidence — porting effort, kernel risk, dependency/transformers
blockers, memory fit, projected throughput and strategic value — the single
recommended order is:

1. **Muse-Glimmer-1.5-30B (first candidate, conditional go).** Smallest port
   (~3.0–3.1k LOC / ~7 files), lowest `sm_61` kernel risk (no new kernels; SWA
   path already fixed in #16), needs no *new* dequantization path (its
   community symmetric compressed-tensors W4A16 checkpoint relies on the
   already-implemented #15 Exllama WNA16 dense path), and the only target with
   a projected resident configuration (FP16 LM-only ≈5–8 tok/s) above the
   Qwen3.6 baseline; its W4A16 checkpoint fits VRAM comfortably. Its blockers
   are bounded and well-defined (transformers
   vendor-vs-lift decision, six fork API gaps, unproven W4A16 throughput, and
   minutes-scale dense prefill). **Go only after:** (a) the transformers
   strategy is decided — Option B (vendor the 51655 config+processor on 4.x) is
   the low-risk default, Option A (lift to ≥5.18) needs its own ticket; and
   (b) the decoupled W4A16/FP16 TP=8 throughput is measured on `sm_61`. Then
   port the model path and run the single W4A16 measurement that decides the
   serving path. **No-go if** the W4A16 measurement lands at the low end
   (≈0.3 tok/s) *and* the FP16 LM-only fit/prefill is unacceptable — in that
   case Muse-Glimmer joins Qwen3.6 as a sub-baseline dense model and should not
   displace the baseline.

2. **Qwen4-35B-A3B (second, deferred).** Highest strategic fit (3B active MoE,
   best compute/bandwidth match to Pascal) and the only other target whose
   projected range (≈0.8–1.4 tok/s with INT4 experts) approaches the measured
   Qwen3.6 baseline, but the porting cost is 6–8× Muse's (~19–26k LOC, V2-like
   PLE runner/model-state, QSA FP16 rewrite) and it needs a new
   block-FP8→FP16/INT4 dequantization path. **Go only after:** #15 P1 software
   block-FP8→FP16 (optionally P3 INT4 requant plus validated W4A16 MoE E2E) is
   implemented and tested on a small model, and the PLE ngram runner path has a
   concrete design. Then a minimal language-only port and the QSA FP16/48 KiB/
   `evict_first`/`BLOCK_N` guards. **No-go today.** Keep it behind Qwen3.6
   unless #15 P1 lands and the strategic value of a second 3B-active MoE is
   worth the port.

3. **NemoChonk-Nano-95B-A7B (last, deferred/conditional no-go).** Porting ~8–10k
   LOC is comparable to a moderate project, but the blocking stack is the
   largest (FP8 `e4m3fn` unavailable, DeepGEMM-only DSA indexer, `amd-quark`
   MXFP4 dequant, BF16-only quant config, missing modules), the checkpoint
   cannot fit VRAM (requires 8–12 GB narrow UVA expert offload), and the
   projected decode (≈0.33–0.52 tok/s) is well below the Qwen3.6 baseline.
   **Go only after three decoupled Pascal spikes pass:** (i) pure-torch/Triton
   routed-only MXFP4 dedup+dequant + fork `fused_experts` on synthetic shapes;
   (ii) an FP16 sparse-MQA + non-FP8, DeepGEMM-free indexer prototype for
   `topk=2048`; (iii) a 48 KiB audit of GDP/wide-residual/MoE shapes plus the
   `is_arch_support_pdl()` guard. If any fails, stop and keep Qwen3.6-35B-A3B
   (or Muse/Qwen4 if those landed).

The contrast with the existing baseline: Qwen3.6-35B-A3B already achieves a
measured 1.528 tok/s with a fitting GPTQ-Int4 checkpoint, and no #19 target
has a measured number. Porting effort, not only projection, therefore drives
the order: Muse-Glimmer first because its prerequisites are small and bounded;
Qwen4 next once #15 P1 and the PLE runner path are proven; NemoChonk last
because both its blockers and its projected throughput are the least
favourable.

### 6.2 Cross-cutting follow-up work and tickets

1. **Transformers strategy decision (Muse-Glimmer; also Qwen4).** Choose Option
   B (vendor the `vllm-project/vllm#51655` config+processor, ~971 L, stay on 4.x) or Option A
   (lift to ≥5.18; ~19-file `vllm-project/vllm#45161` + dependency bumps + 218-file `vllm-project/vllm#58550`-era
   drift, needs its own migration ticket). Muse-Glimmer cannot be ported
   without this decision; Qwen4 additionally needs ≥5.16.1/≥5.18 config classes.
2. **Decoupled W4A16/FP16 TP=8 throughput benchmark on `sm_61`.** Measure the
   existing Exllama compressed-tensors WNA16 dense path at TP=8 on a fitting
   quantized model (52-layer-like or smaller), recording load/warmup/TPOT/
   TTFT. This single measurement informs Muse-Glimmer's W4A16 go/no-go and
   Qwen4's INT4-expert scenario (b); #15 §2.6.3 currently has only a 1.1B TP=1
   point.
3. **#15 P1 — Pascal software block-FP8→FP16 linear and routed-expert path.**
   Required for Qwen4's official FP8 checkpoint (details in #15 §5.1); only if
   memory forces INT4, add the block-FP8→INT4 requantizer + validated W4A16 MoE
   E2E (P3, deferred).
4. **Qwen4 minimal language-only port + V1/V2 PLE runner path.** Port the
   minimal model/QSA/PLE/GDN/config-vendoring subset, decide the
   `MambaHybridModelState`/`get_model_state_cls` vs MRV1 PLE-state approach,
   adapt QSA/indexer/prepare to FP16, and apply the §3.3 tile/`evict_first`/
   `BLOCK_N`/`__grid_constant__`/`cp.async` guards.
5. **NemoChonk three decoupled spikes.** (i) pure-torch/Triton routed-only
   MXFP4 dedup+dequant + fork `fused_experts` (adapt `vllm-project/vllm#68086`/`vllm-project/vllm#64406` to
   CUDA/fp16; also replaces `amd-quark`); (ii) FP16 sparse-MQA + non-FP8,
   DeepGEMM-free indexer prototype (48 KiB tile `BLOCK_N=16`, `BLOCK_H≤32`,
   warps 8); (iii) 48 KiB audit of GDP decode-prep/wide-residual/MoE new shapes
   plus the `is_arch_support_pdl()` platform helper (return False below CC 90).
6. **NemoChonk dependency/tokenizer port (only if spikes pass).**
   `mistral_common >= 1.13.0` with `tekken.json` v15 support, `PreTrainedConfig`
   compatibility, `--config-format mistral`/`--tokenizer-mode mistral`,
   `--dtype half --language-model-only`, MTP off, non-FP8 KV (`params.json`
   FP8 flags disabled).
7. **Muse-Glimmer port + single measurement (if prerequisites pass).** Port
   the model path under Option B, add the six API adaptations and the
   standalone ATEM/channel parsers, then run the one TP=8 W4A16 measurement;
   defer DFlash (`vllm-project/vllm#36847`) and the `vllm-project/vllm#76086` Triton decoder.
8. **Deferred/optional evaluations:** Muse-Glimmer official `fractional_q4`
   (new quant method; memory-best 16.02 GB), Qwen4 MTP/vision, NemoChonk MTP
   (1.711 GB experts) and Flash-422B-A24B (out of scope).

## 7. Known gaps and unverified items

- **No hardware validation in #19.** Offline kernel results exist only for
  Qwen4 and NemoChonk (compile/PTX/resource inspection, `verified (sm_61,
  offline)`); Muse-Glimmer adds no new kernels, so its tile-fit figures are
  derived from the fork's #16-audited tiles rather than a Muse compile. No
  correctness, numerics or performance on real `sm_61`. Register/stack figures
  are `cuobjdump` static values; runtime local-memory behaviour and occupancy
  are projected.
- **No target model ported.** None of the three models exists in the fork; no
  target throughput, load time, TTFT or memory figure is measured. The
  upstream snapshots are late-2026 while the fork base is ~March 2026; drift
  between them and any 2027 upstream changes could enlarge the porting
  estimates.
- **Transformers option A scope is unbounded in this spike.** The v5 migration
  (`vllm-project/vllm#45161`, `vllm-project/vllm#58550`-era drift) was counted but not ported or tested; it may
  surface runtime API changes (compile backend, tokenizer, multimodal
  processors) needing a full `sm_61` regression pass.
- **W4A16/GPTQ throughput at 29.6B / 52 layers is unmeasured.** The only
  sm_61 WNA16 data point is TinyLlama-1.1B TP=1 at ≈0.66 s/token with a
  143.86 s Exllama warmup; Exllama compiles per shape/warp configuration, so
  TP=8 with 52 layers × 7 linears may have a minutes-scale warmup and
  multi-second token times.
- **FP16 LM-only fit is arithmetic, not measured.** Logits/activation peaks,
  `StaticBufferPool` accounting (#18 §7) and sampler warmup need
  `--max-num-batched-tokens`/`--max-num-seqs` tuning; the 0.41 GB/GPU headroom
  at util 0.90 is easily consumed.
- **Prefill projections** for all three targets are scaled from different
  anchors (Qwen3.6 active-param ratio and the #2 4K datum); no target prefill
  exists on frankenrig.
- **Qwen4 unknowns:** QSA/indexer FP16 adaptation, software block-FP8→FP16 or
  block-FP8→INT4 dequant, PLE UVA lookup latency and host page-cache
  behaviour, PyTorch FP8 tensor ops on `sm_61`, top-k selection
  (`persistent_topk`) audit, PLE/MTP/vision path, and the PLE runner/V2 model
  state design. These may change the porting estimate and throughput
  materially.
- **NemoChonk unknowns:** the non-DeepGEMM DSA indexer design, routed-only
  MXFP4 emulation MoE integration with fork `FusedMoE`, sparse-MQA FP16
  correctness/performance, GDP/FLA shapes on the newer upstream FLA copy,
  `amd-quark` removal, and the `mistral_common` v15 tokenizer adaptation.
  The NemoChonk kernel sweep's harness used image `vllm-pascal:5-sm61`
  (`1e75eb5bcbb0`, torch 2.10.0+cu129, Triton 3.6.0) and reduced non-constexpr
  runtime extents (e.g. expert count E=8) for CPU-only allocation.
- **Muse-Glimmer unknowns:** Option B processor/grid-thw field contract, the
  six fork API adaptations, the W4A16 throughput, and `huggingface/
  transformersvllm-project/vllm#52262` still open for 1.5 vision/video (the 1.5 workarounds
  live in vLLM's `_call_hf_processor`).
- **Qwen4 kernel sweep provenance:** the Triton harness used
  `vllm-pascal:5-sm61` with torch 2.10.0+cu129 (CPU-only) and `nvcc` from the
  build-base image with CUTLASS 4.8.1 headers; the CUDA C++ checks used an
  `aoti_stub.h` for two missing AOTI host helpers (unrelated to device arch
  guards). Exact upstream QSA indexer sources do not compile on sm_61 until
  `evict_first` is removed; indexer results are from a scratch copy with only
  that hint removed.
- **Non-technical:** NemoChonk's Mistral 5 Ecosystem Open-Weight License
  restriction should be reviewed by the project owner before a port.

## 8. Evidence index

| Topic | Where / value |
|---|---|
| Qwen4 upstream | `vllm-project/vllm#53896` merge `e126687a9a828d513c01a07cd69f025f27d63280`; `vllm-project/vllm#71659` merge `937ab3837e9b19af5e79681c800e3c2edd3920e5`; `vllm-project/vllm#71748` `c1c04896c1aa7db80c5c6d6872fdcedfa1b3a7f2`; `vllm-project/vllm#74492` `0558379cef559515f591e0fd4b74087c09b58ad2`; `vllm-project/vllm#71846` `bc6b89ad68217d7efa9e9a59631aebc1a04464a5`; `vllm-project/vllm#59958` `b44a48cef1c08cbdc30a0953c724f18cd434e612`; `vllm-project/vllm#62847` `93873e7aca8765abf83524e27a56fac638326104`; `vllm-project/vllm#71866` `f3698f2ce752070a6d31f771201b669003eed128`; `vllm-project/vllm#71939` `eb9504410e3ec5adcae3a418e30089917beadf44`; `vllm-project/vllm#75287` `639cb0b00624ea36480ee84b1448b0093bf01056`; kernel audit at `main` `1833ee21ebe50955bcbb7429901e5992d9b9405e` |
| Qwen4 checkpoint | `Qwen/Qwen4-35B-A3B-FP8` sha `96ea0a8503cae69ab63ba4710bce595e50d2998e`; index total 60,156,564,986 B; base `Qwen/Qwen4-35B-A3B` 113.65 GB; `config.json`, `model.safetensors.index.json`, `tokenizer_config.json`, `README-tokenizer.md` fetched from HF |
| Qwen4 fork gaps | `requirements/common.txt:10`; `vllm/model_executor/layers/quantization/fp8.py:147-149`; `vllm/config/vllm.py:505-515`; `vllm/platforms/cuda.py:213-231`, `:538-541`; `vllm/v1/worker/gpu/model_states/__init__.py:10-18`; `vllm/envs.py:236`; `vllm/model_executor/models/registry.py:114,193-194,501-507` (no Qwen4) |
| Qwen4 kernel audit | 302 Triton rows (8 expected failures, 19 over-limit) with `GPUTarget("cuda", 61, 32)`; nvcc `-arch=sm_61` on `csrc/qwen4_exp/*.cu` and `csrc/gdn/fused_gdn_decode_kernel.cu`; source files under `vllm/models/qwen4_exp/` at upstream `main` `1833ee21eb` |
| NemoChonk upstream | `vllm-project/vllm#75326` merge `ca8a384c54e9f6dd680e9c79d8026667dd28de05`; `vllm-project/vllm#75967` merge `28202a5c8dc844ef65bda3cfdff23170797c4e07` (nemotron_shortcut only); `vllm-project/vllm#75716` `f29d4b85cbd206a23d36fe7f145f739351011f82`; `vllm-project/vllm#64406` `96ad207c2cb02c01005c1eb96db16ccba70a36bd`; `vllm-project/vllm#68086` `578be86c94a26dda09eceb00c67c7ca62deefeb0`; `vllm-project/vllm#50814` `2af05512cf94eda87b4eb51e9f1345a12337a36d`; `vllm-project/vllm#62054` `3b364baef5cd731b5e1f14ff16387feb69d01f10` |
| NemoChonk checkpoint | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (2026-12-21); `params.json`, `consolidated.safetensors.index.json` (63,283,851,710 B), 4 safetensors headers (60,861 tensors), `tekken.json` v15 |
| NemoChonk kernel audit | 187 Triton rows (127 fit, 26 over, 34 compile errors) with `GPUTarget("cuda", 61, 32)`; image `vllm-pascal:5-sm61` (`1e75eb5bcbb0`, Triton 3.6.0, torch 2.10.0+cu129) |
| Muse-Glimmer upstream | `vllm-project/vllm#51655` merge `6adad08767583f52eb4d2122111af0bf638ed5e6`; `vllm-project/vllm#75696` merge `db427dc2d09f1f655bbf4bd5ef5b84e1c4cdd6d9`; `vllm-project/vllm#76099` merge `5abeebdb5b181f4c625f00d58ae0cabb58c179d0`; `vllm-project/vllm#60823` `19997aac51`; `vllm-project/vllm#76086` `f84f11ae3d`; `vllm-project/vllm#36847` `494636b29d`; `vllm-project/vllm#45161` `18d87a87dc`; `huggingface/transformers#47867` (5.15), `huggingface/transformers#52262` (open) |
| Muse-Glimmer checkpoint | `meta-models/Muse-Glimmer-1.5-30B` sha `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` (59,553,253,376 B, 1,436 tensors); `Muse-Glimmer-30B` `1b461a26…`; `-INT4` `a40eef96…`; `-NVFP4` `10be8b0a…`; `-assistant` `f8417c12…`; community checkpoints listed in §5.1 |
| Muse-Glimmer fork paths | `vllm/v1/attention/backends/cuda_paged_attn.py:252-256,315-439,441-453,519-586`; `vllm/v1/attention/ops/chunked_prefill_paged_decode.py:27-53,450-472,735-773`; `vllm/v1/attention/ops/prefix_prefill.py:1178-1240`; `vllm/v1/attention/ops/triton_unified_attention.py:879-946,1030-1049`; `vllm/model_executor/layers/attention/attention.py:199-263,519-539`; `vllm/transformers_utils/config.py:463-470`; `vllm/v1/kv_cache_interface.py:91,129-163,248`; `models/utils.py:46-106,327-341,500-517`; `vllm/model_executor/kernels/linear/mixed_precision/exllama.py:18-170` |
| Measured constants and baselines | `docs/pascal-offload-feasibility.md` §2, §4.2, §4.4, §6.1–§6.3; `docs/pascal-quantization-feasibility.md` §2.6, §3.2, §4.5, §5.1–§5.3; `docs/pascal-fla-gdn-feasibility.md` §4.1–§4.2, §5.5; `docs/pascal-attention-swa-backports.md` §2, §7.4, #16 validation |
| Upstream evaluation workflow | `.github/agents/vllm-pascal.agent.md` §4 (Pascal Applicability Gate), `AGENTS.md` §6–§7 |
