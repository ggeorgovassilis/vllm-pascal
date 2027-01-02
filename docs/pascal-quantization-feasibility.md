# Pascal (sm_61) quantization and software dequantization feasibility (#15)

Spike report for ticket #15. The static analysis in this report uses the frozen
fork base `5d6aae457` plus the fork patches through `main` `e104c7d2e`.
Upstream PR facts were captured on 2027-01-01 with `gh pr view` and `gh pr diff`
against `vllm-project/vllm`; checkpoint facts were fetched from the Hugging Face
API with `curl`. No GPU was used for the static analysis.

Measurements in this document are copied from the #18 report
([`docs/pascal-offload-feasibility.md`](pascal-offload-feasibility.md)) or are
facts read from the named checkpoint files. Everything else is marked
**(projected)**. The #15 implementation (AWQ/WNA16 unlock, commits
`3f3087d1e`..`ed0235847`: code `3f3087d1e`, report `cbfb4d9b0`, docs
`ed0235847`) is merged into `main` at merge commit `5cd0561c4` and was
subsequently built and validated on real frankenrig sm_61 (8× P104-100,
CC 6.1) on 2027-01-01; the implementation and validation evidence are recorded
in §2.6, and §1.2 separates static analysis from that validation.

## 1. Scope, method and verification base

### 1.1 What this report covers

- The quantization capability gates and per-scheme minimums in this tree.
- What the Pascal constraints mean for each quantization family.
- Eight upstream software-dequantization / online-requantization PRs
  (`#68328`, `#64406`, `#50814`, `#71875`, `#72563`, `#60276`, `#68171`,
  `#68150`): what exists in this tree, what is new upstream, Pascal
  applicability, and a per-PR verdict.
- Quantization/dequantization feasibility for the official
  `Qwen/Qwen4-35B-A3B-FP8` and
  `mistralai/NemoChonk-Nano-95B-A7B-Preview` checkpoints, feeding #13/#19.
- A minimal prototype plan for the feasible paths.

Model porting (architecture code, sparse attention, GDN/FLA, parsers) is **out of
scope** and is tracked by #19. This report only assesses the quantization and
dequantization path assuming the model architecture exists. The two target
architectures are absent from this tree (§4.2).

### 1.2 Verified facts, projections and unverified items

| Label | Meaning |
|---|---|
| **verified (local)** | Read from this tree at the cited `path:line` |
| **verified (upstream)** | `gh pr view` / `gh pr diff` result for `vllm-project/vllm` on 2027-01-01 |
| **verified (checkpoint)** | Hugging Face API / file header fetched by `curl` on 2027-01-01 |
| **measured (#18)** | Copied from `docs/pascal-offload-feasibility.md` (frankenrig P104-100) |
| **verified (sm_61)** | Executed/measured on real frankenrig P104-100 (CC 6.1) on 2027-01-01 against the #15 implementation (branch commit `cbfb4d9b0`, code `3f3087d1e`; merged into `main` at `5cd0561c4`); see §2.6 |
| **(projected)** | Arithmetic from the above; not measured on hardware |

No GPU was used for the static analysis (upstream PRs, checkpoint metadata and
the tree at `e104c7d2e`). The #15 implementation (code `3f3087d1e`, validated
from branch commit `cbfb4d9b0`; merged into `main` at `5cd0561c4`) was
validated on real frankenrig sm_61 on 2027-01-01; those results are labelled
**verified (sm_61)** and collected in §2.6. Any throughput number below for the
target checkpoints is still explicitly marked **(projected)**.

### 1.3 Commands used to verify

```bash
# local base
git -C .worktrees/15-pascal-report rev-parse HEAD          # e104c7d2e

# upstream PR metadata and diffs
gh pr view <N> --repo vllm-project/vllm \
  --json number,title,state,mergedAt,mergeCommit,baseRefName,additions,deletions,author,files
gh pr diff <N> --repo vllm-project/vllm > /tmp/pr15/<N>.diff

# Hugging Face checkpoint metadata
curl -sSL https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B-FP8
curl -sSL https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/main/config.json
curl -sSL https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/main/model.safetensors.index.json
curl -sSL https://huggingface.co/api/models/mistralai/NemoChonk-Nano-95B-A7B-Preview
curl -sSL https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/main/params.json
curl -sSL https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/main/consolidated.safetensors.index.json
```

The #15 implementation and its validation (§2.6) were built and run on
frankenrig on 2027-01-01; the source checkout, validation logs and models are
under `/home/george/v15-src`, `/home/george/v15-validation/` and
`/home/george/v15-models` (not committed). They are listed in §2.6.3 and §7.

## 2. Quantization capability landscape in this tree

### 2.1 Global config-time gate

`VllmConfig._get_quantization_config` (`vllm/config/vllm.py:494-525`) selects
the quantization config, then checks the selected config class against the
device:

- `capability < quant_config.get_min_capability()` raises
  `ValueError` (`vllm/config/vllm.py:505-515`);
- the model's activation dtype must be in
  `quant_config.get_supported_act_dtypes()` (`vllm/config/vllm.py:516-522`);
- on Pascal `--dtype half` is required for BF16 checkpoints because BF16 is
  rejected at `CC < 8.0` (`vllm/platforms/cuda.py:132-140`, `:588-608`).

The config-time check applies to the class returned by `get_quant_config`. A
MoE method constructed *inside* another config can bypass it; see the AWQ-MoE
hazard in §2.6.

### 2.2 Config-level capability floors (verified local)

The table records the floors read from the static base tree (`e104c7d2e`), as
cited. On `main` after the #15 merge (`5cd0561c4`; code `3f3087d1e`)
`AWQConfig` and `CompressedTensorsConfig` are lowered to 60 and AWQ-backed MoE
is explicitly rejected below 75; see §2.6.

| Quantization method (config class) | `get_min_capability()` | Citation |
|---|---:|---|
| `awq` (`AWQConfig`) | 75 (60 on `main` after #15, §2.6) | `vllm/model_executor/layers/quantization/awq.py:72-75` |
| `awq_marlin` (`AWQMarlinConfig`) | 75 | `awq_marlin.py:122-124` |
| `gptq` (`GPTQConfig`) | 60 (fork-lowered) | `gptq.py:133-136` |
| `gptq_marlin` (`GPTQMarlinConfig`) | 75 | `gptq_marlin.py:182-184` |
| `compressed-tensors` (`CompressedTensorsConfig`) | 70 (60 on `main` after #15, §2.6) | `compressed_tensors/compressed_tensors.py:115-117` |
| `moe_wna16` (`MoeWNA16Config`) | 60 (GPTQ-backed; AWQ-backed rejected below 75 on `main` after #15, §2.6) | `moe_wna16.py:96-100` |
| `fp8` (`Fp8Config`) | 75 | `fp8.py:147-149` |
| `mxfp4` (`Mxfp4Config`, BF16-only act dtypes) | 80 | `mxfp4.py:196-198`, `:204-206` |
| `modelopt` (`ModelOptFp8Config`) | 89 | `modelopt.py:396-398` |
| `modelopt_fp4` (`ModelOptNvFp4Config`) | 75 | `modelopt.py:998-1000` |
| `modelopt_mxfp8` (`ModelOptMxFp8Config`, BF16-only) | 100 | `modelopt.py:1485-1488`, `:1482-1483` |
| `modelopt_mixed` (`ModelOptMixedPrecisionConfig`) | 89 | `modelopt.py:1737-1739` |
| `quark` (`QuarkConfig`) | 70 | `quark/quark.py:86-88` |
| `gguf` | 60 | `gguf.py:70-72` |
| `bitsandbytes` | 60 | `bitsandbytes.py:106-108` |
| `fbgemm_fp8` | 80 | `fbgemm_fp8.py:65-67` |
| `inc` (`auto-round`) | 60 | `inc.py:104-106` |
| `torchao` | 75 | `torchao.py:128-130` |
| `experts_int8` | 80 | `experts_int8.py:41-43` |
| `petit_nvfp4` | 90 | `petit.py:83-85` |
| `fp_quant` | 100 | `fp_quant.py:68-70` |

The quantization method name → config class mapping is in
`vllm/model_executor/layers/quantization/__init__.py:103-138`.

### 2.3 Per-scheme floors and mixed-precision kernel floors

Compressed-tensors schemes (`vllm/model_executor/layers/quantization/compressed_tensors/schemes/`):

| Scheme | `get_min_capability()` | Citation |
|---|---:|---|
| `CompressedTensorsWNA16` | 60 (fork-lowered) | `compressed_tensors_wNa16.py:78-82` |
| `CompressedTensorsW8A16Fp8` | 75 (FP8 Marlin path) | `compressed_tensors_w8a16_fp8.py:48-51` |
| `CompressedTensorsW8A8Fp8` | 89 | `compressed_tensors_w8a8_fp8.py:94-97` |
| `CompressedTensorsW8A8Int8` | 75 | `compressed_tensors_w8a8_int8.py:34-37` |
| `CompressedTensorsW4A16Mxfp4` | 80 | `compressed_tensors_w4a16_mxfp4.py:39-41` |
| `CompressedTensorsW4A4Nvfp4` | 75 | `compressed_tensors_w4a4_nvfp4.py:30-32` |
| `CompressedTensorsW4A16Nvfp4` | 75 | `compressed_tensors_w4a16_nvfp4.py:28-31` |
| `CompressedTensorsW4A8Fp8` | 90 | `compressed_tensors_w4a8_fp8.py:67-70` |
| `CompressedTensorsW4A8Int` | 1 | `compressed_tensors_w4a8_int.py:55-57` |
| `CompressedTensorsW4A4Fp4` (24.py) | 90 | `compressed_tensors_24.py:73-76` |

The per-scheme check is enforced in `CompressedTensorsConfig.get_scheme`
(`compressed_tensors.py:755-760`) via `_check_scheme_supported`
(`compressed_tensors.py:329-362`). The scheme is selected in
`_get_scheme_from_parts` (`compressed_tensors.py:582-680`): WNA16 at
`:609-618`, W8A8 FP8 with fallback to W8A16 FP8 at `:629-654`.
On `main` after the #15 merge this dense check is kept, and equivalent
per-scheme minima are also enforced on every
`CompressedTensorsMoEMethod.get_moe_method` return and on FP8 KV-cache schemes in
`CompressedTensorsKVCacheMethod.validate_kv_cache_scheme` (§2.6).

Mixed-precision linear kernels (`vllm/model_executor/kernels/linear/`):

| Kernel | Floor | Citation |
|---|---:|---|
| `ExllamaLinearKernel` | 60 | `mixed_precision/exllama.py:23-25` |
| `MarlinLinearKernel` | 75 | `mixed_precision/marlin.py:31-33` |
| `MacheteLinearKernel` | 90 | `mixed_precision/machete.py:25-27` |
| `CutlassW4A8LinearKernel` | 90 | `mixed_precision/cutlass.py:27-29` |
| `AllSparkLinearKernel` / `ConchLinearKernel` | 80 | `mixed_precision/allspark.py:20-22`, `conch.py:24-26` |

CUDA kernel priority is Cutlass → Machete → AllSpark → Marlin → Conch →
Exllama (`vllm/model_executor/kernels/linear/__init__.py:128-136`). The chooser
skips any kernel whose floor exceeds the device capability
(`mixed_precision`/`__init__.py:335-358`). On CC 6.1 the only WNA16 dense
kernel that passes is **Exllama**, which requires FP16 activations
(`mixed_precision/exllama.py:28-73`) and calls `ops.gptq_gemm`
(`mixed_precision/exllama.py:142-170`).

Marlin is capability-gated globally:
`query_marlin_supported_quant_types` returns `[]` for capabilities below 75
(`vllm/model_executor/layers/quantization/utils/marlin_utils.py:55-56`).

### 2.4 Pascal constraints that shape the analysis

| Constraint | Verified local fact |
|---|---|
| No native BF16 | `supported_dtypes` for `CC >= 6.0` is `[float16, float32]` (`vllm/platforms/cuda.py:132-140`); BF16 raises unless `CC >= 8.0` (`cuda.py:588-608`) |
| No native FP8 | `supports_fp8()` returns `has_device_capability(89)` (`cuda.py:538-541`); FP8 KV cache is rejected below 8.9 (`cuda.py:213-231`) |
| No tensor cores, no FP4/FP8 GEMM, no Marlin/Machete/Humming/FlashInfer | Platform toolchain/fork constraints; kernel floors above |
| 48 KiB shared memory per block | Fork constraint (AGENTS.md §7) and existing 48 KiB guards |
| Pre-Volta eager compile backend | `CudaPlatformBase.get_compile_backend()` returns `eager` when `CC < 7.0` (`cuda.py:165-168`); `simple_compile_backend` likewise (`cuda.py:158-162`) |
| Attention backends | `CC < 8.0`: `CUDA_PAGED_ATTN` → `TRITON_ATTN` (`cuda.py:84-91`); MLA uses `TRITON_MLA` |
| Runtime pins | `torch == 2.10.0` (`pyproject.toml:9`; Docker base `torch==2.10.0+cu126` at `docker/Dockerfile.pascal-base:28`), `transformers >= 4.56.0, < 5` (`requirements/common.txt:10`) |

### 2.5 What actually runs on sm_61 today

This subsection describes the static base tree (`e104c7d2e`); the implemented
\#15 state on `main` and real-sm_61 results are in §2.6.

- **GPTQ dense (min 60) and the Exllama W4A16/W8A16 dense fallback** are the
  only quantized dense families whose config and kernel floors are at or below
  60 in this tree. Exllama calls `ops.gptq_gemm`; the GPTQ low-architecture
  shims exist (`csrc/quantization/gptq/compat.cuh:45-58`). Real sm_61 execution
  is not validated in this report.
- **compressed-tensors WNA16 dense is blocked before the scheme floor**:
  `CompressedTensorsConfig.get_min_capability()` is 70
  (`compressed_tensors.py:115-117`) while the scheme itself is 60
  (`compressed_tensors_wNa16.py:78-82`).
- **AWQ is blocked** at the config floor 75 (`awq.py:72-75`), the GEMM kernel's
  `__CUDA_ARCH__ < 750` `assert(false)` (`csrc/quantization/awq/gemm_kernels.cu:29-30`),
  and the shared dequant helper `dequantize_s4_to_fp16x2` also has
  `__CUDA_ARCH__ < 750` `assert(false)` (`csrc/quantization/awq/dequantize.cuh:17-20`).
  `AWQLinearMethod.apply` routes batch `< 256` to `ops.awq_gemm` and larger
  batches to `ops.awq_dequantize + torch.matmul` (`awq.py:268-278`).
- **FP8** is blocked at config floor 75 (`fp8.py:147-149`); block-FP8 W8A8 uses
  `W8A8BlockFp8LinearOp` or FP8 Marlin (`fp8.py:446-510`), and
  `supports_fp8()` is only true at CC ≥ 8.9. The in-tree compressed-tensors
  `W8A16Fp8` scheme exists, but its floor is 75 and it is implemented with FP8
  Marlin (`compressed_tensors_w8a16_fp8.py:108-149`), not a software dequant.
  There is a torch dequant+`F.linear` pattern for *per-tensor/channel* FP8 in
  `Fp8LinearMethod.apply` under batch-invariant mode (`fp8.py:454-482`), but it
  hardcodes `torch.bfloat16` and does not cover block-quantized weights.
- **MXFP4** is blocked at config floor 80 (`mxfp4.py:196-198`) and supports only
  BF16 activations (`mxfp4.py:204-206`). Even if both were relaxed,
  `get_mxfp4_backend()` returns `Mxfp4Backend.MARLIN` on CC 6.1: the TRITON
  branch requires `has_triton_kernels()` and `9.0 <= CC < 11.0`
  (`mxfp4.py:157-170`), and `Mxfp4MoEMethod` asserts a non-NONE backend
  (`mxfp4.py:288-292`). The `OAITritonExperts` selection is only under
  `Mxfp4Backend.TRITON` (`mxfp4.py:1015-1022`). MXFP4 linear layers fall back to
  `UnquantizedLinearMethod` (`mxfp4.py:212-230`). The in-tree MXFP4 dequant op
  additionally imports `quark.torch.kernel.mx` (`amd-quark`,
  `vllm/model_executor/layers/quantization/utils/mxfp4_utils.py:127-139`).
- **Quark** config floor is 70 (`quark/quark.py:86-88`); its OCP-MX scheme has
  an emulation branch for `not current_platform.supports_mx()`
  (`quark/schemes/quark_ocp_mx.py:218-231`) but the scheme floor is still 70
  (`quark_ocp_mx.py:268-270`) and the dequant helpers use the same
  `amd-quark`-backed ops (`quark_ocp_mx.py:196-204`). `Platform.supports_mx()`
  defaults to `False` (`vllm/platforms/interface.py:524-528`).
- **ModelOpt** floors are 89 / 75 / 100 / 89 (`modelopt.py:396-398`,
  `:998-1000`, `:1485-1488`, `:1737-1739`); there is no `W8A16_FP8` algorithm or
  `ModelOptLinearMethod`/`init_wfp8_a16_linear_kernel` in this tree.
- **WNA16 MoE** (`moe_wna16` / compressed-tensors MoE) is not established on
  sm_61: `should_moe_wna16_use_cuda()` requires `CC >= 7.0`
  (`vllm/model_executor/layers/fused_moe/fused_moe.py:1215-1224`), so CC 6.1
  would use `invoke_fused_moe_wna16_triton_kernel` (`fused_moe.py:638-660`,
  `:869-900`). The in-tree `TritonWNA16Experts` (`fused_moe.py:2181-2220`) is
  only wired in the LoRA path (`compressed_tensors_moe.py:1853-1863`) and its
  `_supports_*` methods raise `NotImplementedError`. The Triton fused-MoE
  kernel itself (unquantized) is reported as working on sm_61 in #18
  (`docs/pascal-offload-feasibility.md:202-203`), so the WNA16 Triton variant is
  plausible but unverified.

### 2.6 #15 implementation, resolved hazards and sm_61 validation

#### 2.6.1 Implemented changes (merged into `main` at `5cd0561c4`)

The #15 implementation is commits `3f3087d1e`..`ed0235847` (code `3f3087d1e`,
report `cbfb4d9b0`, docs `ed0235847`) on top of `main` `e104c7d2e`; it is
merged into `main` at merge commit `5cd0561c4`.

- **AWQ dense:** `AWQConfig.get_min_capability()` is lowered 75 → 60
  (`awq.py:74-79`). `AWQLinearMethod.apply()` routes batches on CC < 7.5 (and
  when the device capability is unknown) through
  `ops.awq_dequantize + torch.matmul`, keeping `ops.awq_gemm` for CC >= 7.5
  small batches (`awq.py:286-300`).
- **AWQ CUDA kernels:** `csrc/quantization/awq/gemm_kernels.cu` backports the
  16-byte `uint4` output store in `dequantize_weights` from
  `vllm-project/vllm#63590` (AWQ kernel part only). `dequantize_s4_to_fp16x2`
  in `csrc/quantization/awq/dequantize.cuh` changes its guard from
  `__CUDA_ARCH__ < 750` to `< 530` (`lop3.b32` is sm_50+, `f16x2` arithmetic
  sm_53+; Pascal sm_61 is native). The Turing+
  `gemm_forward_4bit_cuda_m16nXk32` keeps its `< 750` guard.
- **AWQ-backed MoE rejected below CC 75:** both `AWQConfig.get_quant_method`
  (FusedMoE) and `MoeWNA16Config.__init__` / `is_moe_wna16_compatible` gate on
  `AWQMarlinConfig.get_min_capability()` (75) rather than the lowered dense AWQ
  floor, so lowering the dense floor does not enable Marlin-only/unverified MoE
  paths. On sm_61 this raises an explicit `ValueError` (min 75, current 61)
  (`awq.py:113-130`, `moe_wna16.py:66-88`, `:155-170`). GPTQ-backed
  `moe_wna16` remains at 60.
- **compressed-tensors:** `CompressedTensorsConfig.get_min_capability()` is
  lowered 70 → 60 with per-scheme minima enforced on dense `get_scheme()` and
  on every `CompressedTensorsMoEMethod.get_moe_method()` return: WNA16 60
  (non-Marlin `CompressedTensorsWNA16MoEMethod` selected on sm_61), Marlin
  WNA16 75, W4A4 MXFP4 80, W4A4 NVFP4 75, W8A8 FP8 89, W8A8 INT8 75, W4A8 FP8
  90 (exact-90). `CompressedTensorsKVCacheMethod.validate_kv_cache_scheme`
  gates FP8 KV cache at 89. Dense W4A8-FP8 classification now distinguishes
  FP8 activations and raises an explicit exact-90 capability error off sm_90
  (`compressed_tensors.py:116-121`, `:601-614`, `:946-961`;
  `compressed_tensors_moe.py:129-284`).
- **Tests:** `tests/kernels/quantization/test_awq.py` adds the `#63590`
  dequantize parity test and an sm_61 `AWQLinearMethod` routing test;
  `tests/model_executor/test_pascal_quantization_gating.py` (441 lines) adds
  pure-Python capability/routing/MoE gating tests.

#### 2.6.2 Resolved hazards

Both hazards called out in the earlier draft are resolved in `3f3087d1e`:

1. **AWQ dequantize guard:** `dequantize_s4_to_fp16x2` now only rejects below
   sm_53, so `ops.awq_dequantize` builds and runs on Pascal sm_61; the
   dequantize parity test matches the torch reference exactly (`atol=rtol=0`)
   on real P104-100.
2. **AWQ-MoE after lowering the AWQ floor:** AWQ-backed MoE layers below CC 75
   fail explicitly at config/MoE construction with a clear `ValueError` instead
   of reaching the Marlin-only path or falling through silently; GPTQ-backed
   `moe_wna16` is unchanged.

Compressed-tensors keeps the dense per-scheme check and now also enforces the
per-scheme floor on MoE method selection and FP8 KV cache, so lowering the
config floor to 60 does not enable W8A8 FP8 (89), W4A8 FP8 (90), MXFP4 (80),
NVFP4 (75) or WNA16-Marlin (75) on sm_61; only non-Marlin WNA16 (60) is
reachable.

#### 2.6.3 Real sm_61 validation (frankenrig, 2027-01-01)

All results in this subsection are **verified (sm_61)**.

Validated on frankenrig (8× P104-100, CC 6.1) from `/home/george/v15-src` at
`cbfb4d9b0` (branch commit; code `3f3087d1e`, merged into `main` at
`5cd0561c4`); artifacts in `/home/george/v15-validation/`, models in
`/home/george/v15-models/`.

- **Build and images:** native key `sha256-c2b96af3f3190fed` (the `main` key
  was `sha256-4e0c48917aa8f454`); precompiled extension image
  `ghcr.io/ggeorgovassilis/vllm-pascal-extension:sha256-c2b96af3f3190fed`
  (ID `sha256:05266864124e...`); test image `vllm-pascal:15-sm61-test` =
  `sha256:2c70924cf4f64d56fcb10f74a3911f9ad99df5036aafc45074efb7a3034e8c49`,
  installed vllm `0.1.dev14640+gcbfb4d9b0.d20270101`, torch `2.10.0+cu126`,
  CUDA 12.6. The canonical `vllm-pascal:5-sm61` (`d528e73d08cd`) and
  `5-sm61-test` (`48bb923bd24c`) images were left untouched during this
  pre-merge validation (see the post-merge rebuild below).
- **Post-merge canonical rebuild:** after merging #15 (`5cd0561c4`), the
  canonical `vllm-pascal:5-sm61` on frankenrig was rebuilt from merged `main`
  at `5cd0561c4` using the precompiled path with native key
  `sha256-c2b96af3f3190fed` (the #15 extension artifact
  `ghcr.io/ggeorgovassilis/vllm-pascal-extension:sha256-c2b96af3f3190fed`;
  the `main` key before #15 was `sha256-4e0c48917aa8f454`). New image ID
  `8c268d3f0fb6`
  (`sha256:8c268d3f0fb634d6d8fe48fa2ff315c2a14a0a74a50097aaca29080aaf872c02`),
  created 2027-01-01T14:47:07Z, label
  `org.opencontainers.image.revision=5cd0561c44937ea572862587a49c5cf747b0d048`,
  installed vllm `0.1.dev14642+g5cd0561c4.d20270101`, built from `main` at
  `5cd0561c4`.
    - The superseded old `vllm-pascal:5-sm61` image `d528e73d08cd` (built from
      `a51c34443`, the #18 merge) is no longer present in the local store; the
      Docker/containerd image store dropped it when the tag moved (no explicit
      prune).
    - `vllm-pascal:5-sm61-test` was left unchanged at `48bb923bd24c` (pre-#15
      build); `vllm-pascal:15-sm61-test` (`2c70924cf4f6`) remains the
      #15-branch validated test image.
    - Build was precompiled, ccache not re-entered; build log on frankenrig
      `/home/george/v15-validation/merged-main-build.log`, smoke log
      `/home/george/v15-validation/merged-main-smoke.log`.
    - Smoke inside the new image on P104-100: GPU `NVIDIA P104-100` CC `(6,1)`,
      `torch 2.10.0+cu126`, `compile_backend: eager`,
      `torch.ops._C.awq_dequantize` exists and a small `awq_dequantize` call on
      real P104-100 returned finite fp16 output `(128, 512)`.
- **Tests:**
    - `pytest -q tests/model_executor/test_pascal_quantization_gating.py` →
      **42 passed, 0 skipped** (including
      `test_wna16_dense_selects_exllama_on_sm61`).
    - `pytest -q tests/kernels/quantization/test_awq.py` → **18 passed,
      1 skipped** (skipped only upstream `test_awq_gemm_opcheck`; all 16
      `test_awq_dequantize` parity params were exact at `atol=rtol=0`, opcheck
      passed, `test_awq_linear_method_decode_uses_dequantize_on_sm61` passed on
      real P104-100).
- **Real-platform checks (no monkeypatch):** `get_device_capability() = (6,1)`;
  AWQ config min cap 60; compressed-tensors config min cap 60; AWQ-backed MoE
  rejected with a clear `ValueError` (min 75, current 61);
  `choose_mp_linear_kernel` (real and `compute_capability=61`) returns
  `ExllamaLinearKernel`; MoE selection on real sm_61 returns
  `CompressedTensorsWNA16MoEMethod` (non-Marlin); dense WNA16 returns
  `CompressedTensorsWNA16`.
- **E2E TP=1** (`--dtype half --enforce-eager --max-model-len 512
  --gpu-memory-utilization 0.75`, default `CUDA_PAGED_ATTN`, no
  `TRITON_ATTN` override, HF offline):
    - AWQ dense `Qwen/Qwen2.5-0.5B-Instruct-AWQ`: `quantization=awq`, model
      load 0.43 GiB, KV cache 4.08 GiB / 356,432 tokens, total engine load
      37.86 s, generate 0.68 s for 8 greedy tokens, output
      `' Paris. The capital of the United States'` (greedy 8 tokens from "The
      capital of France is"). A first harness run failed only because the
      validation script lacked an `if __name__ == "__main__"` multiprocessing
      guard; that is not a vLLM issue.
    - compressed-tensors WNA16 dense
      `nm-testing/tinyllama-oneshot-w4a16-group128-v2`: log
      `Using ExllamaLinearKernel for CompressedTensorsWNA16`,
      `quantization=compressed-tensors`, model load 0.74 GiB, KV cache
      4.81 GiB / 229,424 tokens, total engine load 179.58 s (profile/create kv
      cache/warmup model 143.86 s), generate 5.30 s for 8 greedy tokens, output
      `' Paris. The capital of France is Paris'`.
- **Performance note:** Exllama WNA16 warmup is slow on P104-100 (143.86 s for
  TinyLlama-1.1B TP=1) but functional; this is an honest observation, not a
  failure.
- **MoE WNA16 caveat:** only selection was verified on real sm_61 (non-Marlin
  `CompressedTensorsWNA16MoEMethod`); no E2E MoE checkpoint was run, because no
  small compressed-tensors W4A16 MoE checkpoint fits one 8 GB P104-100
  (candidate checkpoints are 8.3–16.7 GB and need TP >= 2). MoE WNA16 E2E
  remains **unverified**.
- **Artifacts:** `/home/george/v15-validation/` (`precompiled-build.log`,
  `test-image-build.log`, `smoke.log`, `gating-test.log`, `test-awq.log`,
  `real-platform-check.log`, `real-moe-check.log`, `e2e-awq.log`,
  `e2e-wna16.log`); source checkout `/home/george/v15-src` at `cbfb4d9b0`;
  models `/home/george/v15-models`. These artifacts are not committed to the
  repo.

## 3. Upstream PR evaluation

### 3.1 Verified upstream metadata

All eight PRs are **merged** into `vllm-project/vllm` `main`. Their files and
merge metadata were verified with `gh pr view` on 2027-01-01.

| PR | Title | State | Merged (UTC) | Merge commit | Files (+/−) | In this tree? |
|---|---|---|---|---|---:|---|
| [#68328](https://github.com/vllm-project/vllm/pull/68328) | `[Fast Start] Support compressed-tensors WNA16 pre-processed weights` | MERGED | 2026-11-19T04:12:46Z | `7a59edd859a5d8f3bc92a19347c632a03f07e642` | 2 (+30/−1) | No; Fast Start/preload API absent |
| [#64406](https://github.com/vllm-project/vllm/pull/64406) | `[Perf][MoE] OCP MX emulation: dequantize only the routed experts` | MERGED | 2026-11-16T19:57:14Z | `96ad207c2cb02c01005c1eb96db16ccba70a36bd` | 2 (+187/−6) | No; emulation experts class and MXFP4 oracle absent |
| [#50814](https://github.com/vllm-project/vllm/pull/50814) | `[Kernel] Add opt-in load-time MXFP4 dequantization` | MERGED | 2026-09-22T06:51:13Z | `2af05512cf94eda87b4eb51e9f1345a12337a36d` | 3 (+112/−3) | No; MXFP4 emulation linear kernel absent |
| [#71875](https://github.com/vllm-project/vllm/pull/71875) | `[Quantization] ModelOpt: W8A16_FP8, FP8 weights with 16-bit activations` | MERGED | 2026-12-11T00:13:57Z | `58af02e7f7dd57ecf941579302cb7b8765423476` | 5 (+300/−15) | No; `W8A16_FP8`, `ModelOptLinearMethod` absent |
| [#72563](https://github.com/vllm-project/vllm/pull/72563) | `[XPU][Quantization] Use the Triton W4A16 kernel for 8-bit and other WNA16 layers XPUwNa16 cannot run` | MERGED | 2026-12-15T07:02:07Z | `4ed9373be69fe4533dda3f7dd503c3083c1198b0` | 8 (+155/−37) | No; `triton_w4a16.py`, WNa4/WNa8 schemes absent |
| [#60276](https://github.com/vllm-project/vllm/pull/60276) | `[Online quantization] Extend re-quantization API to MOE` | MERGED | 2026-10-14T07:49:38Z | `c9bfa574ce690e45d1da5d506d17ed1586dcf9dd` | 17 (+1351/−146) | No; `quantization/online/` and `--quantization-config` absent |
| [#68171](https://github.com/vllm-project/vllm/pull/68171) | `[Quantization] Lower peak memory of online requantization, support block-FP8 to MXFP4` | MERGED | 2026-11-19T12:15:02Z | `fd2b7ac40fba94906ad44c84b6a51e77c9fae8a8` | 14 (+715/−69) | No; online requant files and FP8 MoE dequant helper absent |
| [#68150](https://github.com/vllm-project/vllm/pull/68150) | `[ROCm][Quantization] Re-quantize block-FP8 MoE experts to int4 on gfx942` | MERGED | 2026-12-01T09:20:22Z | `28c91b69e64ba2628b744b264948426e0756d95f` | 17 (+1122/−448) | No; `int4` online method, config, oracle and AITER backend absent |

No PR diff references Model Runner V2, `torch >= 2.11` or
`transformers >= 5.18` by version check; the API gate is instead the newer core
refactors (`RoutedExperts`, `QuantSpec`, `ModelOptLinearMethod`, `online/`,
`oracle/mxfp4.py`, `oracle/int_wna16.py`, `vllm/config/quantization.py`) that do
not exist in this March-2026 base. The fork pins `torch 2.10.0` and
`transformers < 5` (§2.4).

### 3.2 Per-PR analysis

#### #68328 — compressed-tensors WNA16 pre-processed weights (Fast Start)

- **What it changes:** only `compressed_tensors_wNa16.py`, plus a docs note.
  Adds `supports_pre_processed_weights` requiring `MarlinLinearKernel` with
  FP16/BF16 activations, registers an empty Marlin zero-point with
  `marlin_make_empty`, and skips repacking when `is_weights_pre_processed()`.
  Humming, Machete, Exllama, batch-invariant dequantization and WNA16 MoE are
  excluded. Validation was on B300 with BF16 and Marlin.
- **In this tree:** absent. `is_weights_pre_processed` does not exist; the tree
  has no `preload` CLI/Fast Start plumbing; `marlin_make_empty` is absent
  (`marlin_utils.py:282` only has `marlin_make_empty_g_idx`); the current
  `compressed_tensors_wNa16.py` has no `use_batch_invariant` branch.
- **Pascal gate:** dead code. The only eligible kernel is Marlin (floor 75), and
  the capability check in `choose_mp_linear_kernel` selects Exllama on CC 6.1
  (`kernels/linear/__init__.py:128-136`, `:335-358`). No Triton kernel; no
  48 KiB concern. Capability gate: Marlin floor 75.
- **Verdict:** **no-go** for Pascal. Effort if ever needed: low, but it would
  only add value on Sm75+; risk low. `WNA16` on Pascal remains Exllama.

#### #64406 — OCP MX emulation: dequantize only routed experts

- **What it changes:** adds `_routed_experts()` and a routed gather in
  `OCP_MXQuantizationEmulationTritonExperts.apply` (new file under
  `fused_moe/experts/ocp_mx_emulation_moe.py`, plus a ROCm-only bf16 test). If a
  batch routes to at most `num_experts // 4` local experts, it gathers only
  those experts' packed weights/scales, dequantizes them to the activation dtype
  and renumbers `topk_ids`; single-token decode uses a capture-safe sort. EP
  (`expert_map`), LoRA and biases keep the full-dequant path.
- **In this tree:** absent. `OCP_MXQuantizationEmulationTritonExperts` and
  `fused_moe/experts/ocp_mx_emulation_moe.py` do not exist
  (`fused_moe/experts/` has only TRT-LLM files); `oracle/mxfp4.py` and
  `Mxfp4MoeBackend` are absent from `fused_moe/oracle/` (only `fp8`, `nvfp4`,
  `unquantized`). `Mxfp4Backend` exists (`mxfp4.py:67-82`) but has no
  `EMULATION` member.
- **Pascal gate:** dead code as a cherry-pick. Hardware/compiler: pure torch
  gather/from-index and `dequant_mxfp4`, no tensor-core/FP8/FP4 instructions;
  the subsequent `TritonExperts` uses the existing fused-MoE Triton kernel
  (unquantized variant proven on sm_61 in #18). 48 KiB: no new Triton tile
  config is added. FP16/BF16: the upstream test and `TritonExperts` path use
  BF16; on Pascal the dequant must target `hidden_states.dtype` FP16. The
  in-tree `dequant_mxfp4` requires `amd-quark` (`mxfp4_utils.py:127-139`).
  Capability gate: `Mxfp4Config` floor 80 and BF16-only act dtypes
  (`mxfp4.py:196-206`) reject sm_61 before this path; `Mxfp4MoEMethod` would
  select MARLIN on CC 6.1 (`mxfp4.py:157-170`).
- **Verdict:** **evaluate later / port-with-adaptation** (the routed-only idea is
  directly relevant to NemoChonk's 10/512 experts). Effort: medium-large (new
  emulation MoE method plus #19 model support); risk: medium (memory of
  dequantized active experts, pure-torch MXFP4 dequant missing). Not a
  cherry-pick.

#### #50814 — opt-in load-time MXFP4 dequantization

- **What it changes:** adds `VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD`
  (`vllm/envs.py`) and modifies `kernels/linear/mxfp4/emulation.py` so
  `EmulationMxfp4LinearKernel.process_weights_after_loading` dequantizes packed
  MXFP4 to BF16 once when enabled; `apply_weights` then runs `F.linear` with a
  >1-byte weight, otherwise dequantizes per call. Default off. Tests cover
  BF16/FP16 activations and both env modes.
- **In this tree:** absent. There is no `vllm/model_executor/kernels/linear/mxfp4/`
  directory, no `EmulationMxfp4LinearKernel` or `Mxfp4LinearLayerConfig`, no such
  env var, and `Mxfp4Config` has no dense MXFP4 linear method (falls back to
  unquantized at `mxfp4.py:212-230`). `dequant_mxfp4` in-tree is the
  `amd-quark` op (`mxfp4_utils.py:127-139`).
- **Pascal gate:** dead code. Hardware: pure torch dequant + `F.linear`, no
  special instructions, but the load-time branch hardcodes
  `torch.bfloat16`; Pascal would need FP16. 48 KiB: none. Capability: MXFP4
  config floor 80/BF16-only still applies. This PR only touches the emulation
  *linear* path, not MoE.
- **Verdict:** **evaluate later / port-with-adaptation** as a small pattern for
  a future dense MXFP4 emulation path (after model/emulation support exists).
  Effort small-medium; risk low-medium (2× memory when dequantized at load).

#### #71875 — ModelOpt `W8A16_FP8`

- **What it changes:** adds the `W8A16_FP8` ModelOpt algorithm (per-tensor FP8
  weights, no activation quantization), resolves it model-wide and in
  `MIXED_PRECISION`, expands fused shard scales to per-channel, rejects MoE
  (`RoutedExperts`) with `NotImplementedError`, and routes through the existing
  W8A16 kernel list (`init_wfp8_a16_linear_kernel`: Humming or FP8 Marlin).
  Tests are on GB10 (Humming) and FP8 Marlin.
- **In this tree:** absent. There is no `W8A16_FP8` string, no
  `ModelOptLinearMethod`, `resolve`, `QuantSpec`, `select_linear_kernel` or
  `init_wfp8_a16_linear_kernel`; ModelOpt uses the older
  `ModelOptFp8Config`/`ModelOptFp8LinearMethod` classes
  (`modelopt.py:355-518`), and `RoutedExperts` does not exist. The
  compressed-tensors `W8A16Fp8` scheme is separate and uses FP8 Marlin
  (`compressed_tensors_w8a16_fp8.py:133-149`).
- **Pascal gate:** dead code and hardware-incompatible. Humming and FP8 Marlin
  require Sm75+/Sm89+; there is no torch software dequant in the PR. 48 KiB:
  none (no Triton kernel added). Capability: ModelOpt FP8 config floor 89
  (`modelopt.py:396-398`). FP16 activations are accepted by the ModelOpt config
  (`get_supported_act_dtypes` includes half at `modelopt.py:393-394`), but no
  Pascal kernel exists.
- **Verdict:** **no-go** as-is. The format resolution and per-shard scale
  handling are useful references, but porting requires a new software W8A16 FP8
  kernel that this PR does not provide. Also, `Qwen4-35B-A3B-FP8` uses generic
  `quant_method: "fp8"`, not ModelOpt, so this PR would not unlock the target
  checkpoint even if ported. Effort to adapt: large; risk high.

#### #72563 — Triton W4A16 kernel on XPU

- **What it changes:** allows XPU in `TritonW4A16LinearKernel.can_implement`,
  appends it to `_POSSIBLE_KERNELS[XPU]`, rejects padded K (`K % pack`), and
  rejects 8-bit activation-quant schemes on XPU. CUDA kernel selection is
  unchanged (the PR explicitly says so). Tests and a Buildkite job are added.
- **In this tree:** absent. The PR's changed `triton_w4a16.py` does not exist,
  nor do `compressed_tensors_wNa4.py`/`wNa8.py`; the kernel chooser here uses
  `_POSSIBLE_KERNELS` (`kernels/linear/__init__.py:128-148`), not the newer
  `_resolve_backend_kernels` structure.
- **Pascal gate:** dead on Pascal/CUDA (XPU-only enablement). However the
  upstream kernel it extends is relevant as a future *dense W4A16* fallback:
  its `get_min_capability()` is 0 (Triton checks), it uses `tl.dot` on
  FP16/BF16 with block configs of 32×64×32 (M ≤ 32), 64×64×32 (M ≤ 64) or
  128×128×32 (M > 64), and CUDA leaves `num_stages` at the default. That is
  within the same `tl.dot` family as the unquantized fused-MoE Triton kernel
  that works on sm_61, but the 128×128×32 tile with default pipeline stages can
  exceed the 48 KiB shared-memory limit; an adaptation would need smaller
  blocks/stages and real compilation on P104. It also rejects 8-bit and group-16
  on CUDA (fine for W4A16 group 32/64/128). Capability: no capability gate in
  the kernel itself.
- **Verdict:** **no-go** for this PR, and **evaluate later** only the separate
  Triton W4A16 kernel port if Exllama proves unsuitable for Pascal dense WNA16.
  Effort for the kernel port: medium; risk: medium (48 KiB, `tl.dot` speed).

#### #60276 — extend online re-quantization API to MoE

- **What it changes:** adds generic online MoE requantization
  (`online/moe_base.py`, `online/requantization.py`, `online/{fp8,int8,mxfp4,
  mxfp8,nvfp4}.py`), shared logic with linear requantization, and NVFP4 MoE
  source dequantizers for compressed-tensors/ModelOpt/Quark. It edits
  `base_config.py`, `linear.py`, `routed_experts.py` and modelopt/quark MoE
  files. Tests run on H100/MI350.
- **In this tree:** absent. `vllm/model_executor/layers/quantization/online/`
  does not exist; `vllm/config/quantization.py` (the `--quantization-config`
  plumbing) does not exist; `RoutedExperts`/`SharedExperts` are absent. The tree
  does have `uses_meta_device` (`base_config.py:20-24`),
  `Fp8OnlineLinearMethod`/`Fp8OnlineMoEMethod` for BF16→FP8
  (`fp8.py:519-545`, `:1006-1030`) and layerwise reload helpers
  (`vllm/model_executor/model_loader/reload/layerwise.py`), but not the generic
  online framework this PR builds on.
- **Pascal gate:** dead code. No new Triton kernel; requantization is torch
  tensor math (BF16 intermediates), which would need FP16 adaptation. Sources
  are NVFP4/ModelOpt/Quark NVFP4, none of which exist on Pascal. Capability
  gates (NVFP4 75, ModelOpt 89) still apply. 48 KiB: none directly.
- **Verdict:** **no-go**; only relevant if the whole online framework is ported
  later. Effort: very large; risk: high (many missing refactors and NVFP4
  sources are not Pascal targets).

#### #68171 — lower peak memory of online requantization, block-FP8 to MXFP4

- **What it changes:** meta-device layerwise requantization sources (one layer
  materialized at a time), `dequantize_weight` for FP8 MoE methods
  (`Fp8MoEMethod`, `CompressedTensorsW8A8Fp8MoEMethod`, `QuarkW8A8Fp8MoEMethod`)
  and `dequantize_fp8_moe_weights`, peak-memory measurements on
  Mistral-Large-4-1T-A52B. The PR also moves `dequant_block_fp8` into
  `utils/fp8_utils.py`.
- **In this tree:** absent. `online/fp8_requant.py`, `online/moe_base.py`, the
  FP8 MoE `dequantize_weight` methods and `dequantize_fp8_moe_weights` do not
  exist (`utils/fp8_utils.py` is present but lacks that symbol);
  `oracle/fp8.py` exists, but the online framework and `RoutedExperts` refactor
  do not. The layerwise meta/reload machinery it uses *does* exist
  (`model_loader/reload/layerwise.py`, `reload/meta.py`).
- **Pascal gate:** dead code; pure torch dequant, no new compiler/instruction
  assumptions, but it uses BF16 staging and the FP8 MoE source still needs FP8
  kernels to be runnable. 48 KiB: none. The *pattern* — dequantize a block-FP8
  layer to high precision at load time, layer by layer — is directly relevant
  to a Pascal FP8→FP16 prototype. FP16 would have to replace BF16. Capability
  gate: FP8 floor 75.
- **Verdict:** **evaluate later / port-with-adaptation** for the load-time
  layerwise dequant pattern (not the whole PR). Effort: medium-large if done
  via the online framework; a minimal Pascal-specific dequant method is
  smaller. Risk: medium-high (memory staging, FP16 conversion, MoE path).

#### #68150 — re-quantize block-FP8 MoE experts to int4 on gfx942

- **What it changes:** adds `int4_per_group_32` as an online MoE method on the
  WNA16 oracle, a chunked MXFP4 dequant helper, and an AITER gfx942 backend;
  it is **ROCm-only and raises off ROCm** (the PR body says the CUDA WNA16
  backends it would select have not been validated with it), so it explicitly
  does not enable CUDA/Pascal. It dequantizes block-FP8/MXFP4 experts to BF16
  and quantizes to symmetric int4 group 32 with a plain torch quantizer
  (`quantize_int4_per_group_sym`).
- **In this tree:** absent. It adds `vllm/config/quantization.py`,
  `online/base.py`, `online/int4.py`, `oracle/int_wna16.py` and
  `oracle/mxfp4.py`; none exist here (`fused_moe/oracle/` has only `fp8`,
  `nvfp4`, `unquantized`). It also edits the newer `mxfp4.py`,
  `compressed_tensors_moe_w4a8_mxfp4.py` and ROCm AITER files that are absent
  or different.
- **Pascal gate:** dead code on CUDA by design; no new Triton kernel in the
  core quantizer (the non-AITER ROCm fallback uses Triton, not relevant to
  sm_61). The plain-torch int4 quantizer math is reusable. FP16 staging would
  replace BF16. 48 KiB: none in the quantizer; any W4A16 MoE kernel on Pascal
  would still need a real kernel.
- **Verdict:** **no-go** as a port. Reuse only the int4 quantizer idea in a
  minimal custom prototype if residency forces W4A16. Effort: large; risk: high.

### 3.3 Recommendation summary

| PR | Verdict | Effort | Risk | Why |
|---|---|---|---|---|
| #68328 | **no-go** | low | low | Marlin + Fast Start only; dead on Pascal |
| #64406 | **evaluate later / port-with-adaptation** | medium-large | medium | Routed-only dequant is the right idea for NemoChonk; emulation/oracle/model absent |
| #50814 | **evaluate later / port-with-adaptation** | small-medium | low-medium | Useful load-time dequant pattern; only applies after an MXFP4 emulation path exists |
| #71875 | **no-go as-is** | large | high | Humming/Marlin kernels; no software dequant; ModelOpt refactor absent; target checkpoint is generic `fp8` |
| #72563 | **no-go as-is**; kernel port later | medium | medium | XPU-only PR; Triton W4A16 kernel absent and needs 48 KiB/FP16 validation |
| #60276 | **no-go** | very large | high | Depends on absent generic online framework and NVFP4 sources |
| #68171 | **evaluate later / port-with-adaptation** | medium-large | medium-high | Pattern for layerwise block-FP8 dequant; online/RoutedExperts files absent |
| #68150 | **no-go** | large | high | ROCm-only int4 MoE; online config/oracles absent; reuse quantizer math only |

## 4. Target checkpoint feasibility envelopes

### 4.1 Checkpoint retrieval

Retrieved on 2027-01-01 with the commands in §1.3. Repo revisions:
`Qwen/Qwen4-35B-A3B-FP8` `sha=96ea0a8503cae69ab63ba4710bce595e50d2998e`
(last modified 2026-12-08);
`mistralai/NemoChonk-Nano-95B-A7B-Preview`
`sha=001e8a39c5a0559a4da5683056bcc5547f0a2a18` (last modified 2026-12-21).

The Qwen4 FP8 checkpoint has `config.json` and
`model.safetensors.index.json`; the NemoChonk repo has `params.json`,
four `consolidated-*.safetensors` shards and
`consolidated.safetensors.index.json`, but **no `config.json`**
(`/resolve/main/config.json` returns HTTP 404 "Entry not found") and **no
`hf_quant_config.json` / `quantize_config.json` / `quant_config.json`** (all
404). The HF API model info for NemoChonk has an empty `config: {}`. This is a
Mistral-format checkpoint; its quantization metadata is in `params.json`.

### 4.2 Model architecture status (not a quantization result)

| Target | Architecture | In this tree? | Citation |
|---|---|---|---|
| `Qwen/Qwen4-35B-A3B-FP8` | `Qwen4MoeForConditionalGeneration`, `model_type=qwen4_moe` | **No** | `vllm/model_executor/models/registry.py:160-161`, `:193-194`, `:501-506` list up to `Qwen3_5*`; `grep -rIn -i qwen4 vllm/` returns nothing |
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` | Mistral-5 / `mistral_large5` family | **No** | Registry has `MistralLarge3ForCausalLM` (`registry.py:160-161`) but no `mistral_large5`; `grep -rIn -i 'mistral_large5\|nemochonk' vllm/` returns nothing |

These model ports are #19 work. The fork's `transformers` pin is
`>= 4.56.0, < 5` (`requirements/common.txt:10`); the Qwen4 model support is
tracked in #19. The NemoChonk checkpoint's `params.json` (not HF
`quantization_config`) also needs Mistral-format config/quantization loading.
Nothing below changes that; the envelopes only answer whether the
quantization/dequantization path is feasible once a model exists.

### 4.3 `Qwen/Qwen4-35B-A3B-FP8`

**Verified checkpoint facts** (HF API, `config.json`, index metadata, and
safetensors headers):

- architecture `Qwen4MoeForConditionalGeneration` / `model_type=qwen4_moe`;
  text config 40 layers, hidden 2048, 256 experts, top-8,
  `moe_intermediate_size=512`, vocab 248320, dtype `bfloat16`; vision config
  present.
- `quantization_config`: `quant_method="fp8"`, `weight_block_size=[128,128]`,
  `activation_scheme="dynamic"`, `weight_per_tensor=false`,
  `act_per_tensor=false`, 809 `modules_to_not_convert` entries (embeddings,
  PLE projections, shared experts, hyper-connections, linear-attention
  projections, MTP attention q/v, `lm_head`).
- index metadata `total_size = 60,156,564,986` bytes (**60.16 GB**, 33 shards).
- safetensors headers: routed-expert `gate_proj.weight` is `F8_E4M3`
  `[512, 2048]` with `weight_scale_inv` `F32` `[4, 16]`; `down_proj.weight`
  `F8_E4M3` `[2048, 512]`; `shared_expert.gate_proj.weight` is `BF16`
  `[512, 2048]`; `embed_tokens`/`lm_head` are `BF16` `[248320, 2048]`
  (1.017 GB each); PLE `ngram_embedding.shard_0.weight` is `F8_E4M3`
  `[1250028, 128]` = 160,003,584 B per shard × 128 shards = **20.48 GB**.

**Verified byte arithmetic** (from the shapes above, no hardware needed):

| Component | Bytes | Notes |
|---|---:|---|
| PLE n-gram table (FP8) | **20.48 GB** | 128 shards × 160,003,584 B; lookup, not a GEMM |
| Routed experts, main + MTP (FP8) | **33.02 GB** | 40 layers × 256 experts × 3 × 512×2048 FP8; + 1 MTP layer (0.81 GB) |
| Everything else (embeddings, lm_head, shared experts, attention, vision, norms) | **6.66 GB** | sampled as BF16 / small FP8; `total − PLE − experts` |
| **Total checkpoint** | **60.16 GB** | index metadata |
| **Body excluding PLE** | **39.68 GB** | matches the ticket's "~39.7 GB FP8 body" |
| FP16 if PLE+experts dequantized at load | **113.65 GB** | `2 × 53.50 + 6.66`; if every byte were FP8, 120.31 GB |
| INT4 experts only (0.5 B/param) + PLE + rest | **43.65 GB** (total), **23.17 GB** without PLE | projection; scales add a few % |

Per-token bytes touched (projected): active routed experts `8/256` of
33.02 GB = **1.01 GB/token** FP8 (0.50 GB/token at INT4); `lm_head` BF16
**1.02 GB/token** at TP=1; other active attention/shared weights add on the
order of 0.5–1 GB/token. Treat ~2–3 GB/token of weight reads as an
order-of-magnitude planning figure.

Feasibility by format/path:

| Path | Footprint / execution on sm_61 | Verdict |
|---|---|---|
| Official block-FP8 as-is (1 B/param + 128×128 F32 scales) | 60.16 GB total cannot fit 59 GB usable VRAM (util 0.90) with KV/workspace; with PLE (20.48 GB) offloaded to host, 39.68 GB body fits with ~19 GB headroom at util 0.90. No in-tree kernel: generic `fp8` config floor 75 and block W8A8 kernels need FP8 hardware; `supports_fp8()` requires CC ≥ 8.9. A new software block-FP8→FP16 dequant + `torch.matmul` path is required. | **Prototype-first**, conditional on a new dequant path (and model port #19) |
| Dequantize all FP8 to FP16 at load | 113.65 GB (or up to 120.31 GB): larger than 59 GB VRAM and larger than the 62 GiB host (~66 GB), so it cannot be resident in either tier; SATA streaming is a no-go on frankenrig (#18 §5). | **No-go** |
| Keep FP8 resident, dequant on the fly per GEMM | Body 39.68 GB resident (PLE 20.48 GB in host RAM). Weight read per token ~1.0 GB FP8 experts + ~1 GB BF16 lm_head at TP=1; VRAM read floor ~8–9 ms at the recorded 285 GB/s. Dequant writes 2× temporaries; FP16 GEMM/attention on P104 is the dominant cost (measured resident Qwen2.5-3B fp16 TP=1 TPOT 58 ms in #18 §4.2, and TP=8 does not speed a single stream, #18 §4.4). Projection: tens to >100 ms/token before kernel tuning; **no throughput claim** without sm_61 measurement. | **Viable memory-wise; prototype-first** |
| Offload the FP8 body to host | Active host traffic ~1.0 GB FP8 experts + other active weights per token; #18 measured 1.1–1.2 s/GiB/token at TP=1 (≈1.1 s/token for 1 GiB) and TP=8 pinned aggregate ~5 GB/s (≈0.2–0.5 s/token for 1–2.5 GB). Fallback/capacity-only. | **No-go for speed**; only as a capacity extension |
| Online requant to INT4 W4A16 | Experts 33.02→~16.5 GB; total ~43.65 GB with PLE, or ~23.17 GB with PLE host-offloaded; fits VRAM comfortably. No in-tree block-FP8→int4 requant path; #68150 is ROCm-only MoE and not portable; dense W4A16 can use the #15 Exllama path on `main` (dense WNA16 validated on sm_61, §2.6); MoE W4A16 on sm_61 is unverified. | **Evaluate later** (memory best, most new code) |

PLE note: 20.48 GB pinned host memory fits the #18 safe pinned budget (≤~25 GB)
only without prefetch amplification; it leaves little headroom on the 62 GiB
host. PLE is a row lookup, so bytes/token are small (order of tens of KB to a
few MB, not measured), and SATA `disk_offload` is a no-go on frankenrig
(#18 §5.2). Keeping PLE host-resident is the only workable capacity trick for
this checkpoint on the current rig.

**Qwen4 go/no-go:** **No-go on this tree today** (generic fp8 floor 75, no
block-W8A16 dequant path). **Go for a bounded prototype** if #19 ports the
model: PLE host-resident, body resident as block-FP8, software block-FP8→FP16
dequant per linear and per active routed expert, `--dtype half`, top-level
attention `CUDA_PAGED_ATTN`/`TRITON_ATTN`, eager mode.

### 4.4 `mistralai/NemoChonk-Nano-95B-A7B-Preview`

**Verified checkpoint facts** (HF API, `params.json`, index, safetensors
headers):

- no `config.json`; `params.json`: 72 layers, `dim=3072`, `head_dim=256`,
  `hidden_dim=12288`, 16 heads / 1 KV head, `vocab_size=262144`,
  `max_position_embeddings=1048576`; DSA sparse attention `topk=2048`,
  `fp8_indexer=true`, `fp8_kv_cache=true`; MoE `num_experts=512`,
  `num_experts_per_tok=10`, `expert_hidden_dim=4096`,
  `expert_latent_dim=768`, `first_k_dense_replace=0`,
  `num_shared_experts=1`, `experts_fake_quant="mxfp4"`.
- `quantization`: `qscheme_weight="BLOCK"`, `qformat_weight="fp8_e4m3"`,
  `block_size_in=32`, `use_ue8m0_for_qscales=true`, `qdynamic_act=true`;
  `converted.PackMxfp4RoutedExperts=true`.
- index `total_size = 63,283,851,710` bytes (**63.28 GB**, 4 shards, 60,861
  tensors). 28,672 routed-expert weight tensors + 28,672 scale tensors
  (94% of all tensors), plus 1,024 MTP expert tensors/scales.
- headers: `layers.12.experts.0.w1.weight` is `U8` `[4096, 384]`
  (1,572,864 B = packed 4096×768 MXFP4), `w1.weight_scale` is `U8`
  `[4096, 24]` (one E8M0 byte per 32 values); `w2.weight` `U8`
  `[768, 2048]` (1,572,864 B); sampled dense `layers.12.attention.wq.weight`
  is `BF16` `[4096, 3072]` with `qscale_weight` `F32` `[4096, 96]`, and
  `layers.12.shared_experts.w1.weight` is `BF16` `[4096, 3072]` with
  `qscale_weight` `F32` `[4096, 96]`; vision encoder is `BF16`.
- **Important:** in the sampled dense tensors the weights are stored **BF16**
  (2 B/param) with F32 block scales (`qscale_weight`, 32-wide blocks), while
  routed experts are packed MXFP4 (U8 weights + U8 scales). The file is not a
  uniform 1 B/param checkpoint. The `params.json` `qformat_weight=fp8_e4m3` and
  the dense BF16 storage should be reconciled by the #19 model/loader work.

Footprint and execution envelope:

| Path | Footprint / execution on sm_61 | Verdict |
|---|---|---|
| Official checkpoint as-is | 63.28 GB > 59 GB usable VRAM (util 0.90) and > 62 GB at util 0.95 before KV/workspace; cannot be fully resident even at max util. Routed experts are ~49.6 GB of the file (main experts 47.92 GB from the expert tensor sizes, 3,342,336 B/expert × 512 × 28 layers, + MTP ~1.71 GB), dense/vision ~13.6 GB sampled BF16. No in-tree MXFP4 emulation MoE or MXFP8/block-FP8 dense dequant path; `Mxfp4Config` floor 80/BF16-only, `Mxfp4MoEMethod` selects MARLIN on CC 6.1; in-tree MXFP4 dequant needs `amd-quark`. | **No-go on this tree** |
| All routed experts offloaded to host | ~49.6 GB far exceeds the #18 safe pinned budget (~25 GB) and leaves no room on the 62 GiB host with prefetch amplification; #18 already concluded the ~47.6 GB expert set does not fit safe pinned memory. | **No-go** (current host/offloader) |
| Narrow expert offload to fit 8× P104-100 VRAM | At TP=8, 59 GB usable minus dense ~13.6 GB leaves ~45 GB for experts; ~5–10 GB of experts must be offloaded (plus KV/workspace). Active host bytes/token ≈ offloaded fraction × ~0.97 GB/token (10/512 of ~49.6 GB experts), e.g. ~0.08–0.2 GB/token for 4–10 GB offloaded. At TP=8 pinned aggregate ~5 GB/s, that is ~0.02–0.04 s/token of PCIe traffic (projected); at TP=1 it would be ~0.1–0.25 s/token. Requires per-expert offload granularity and sorted-path accounting that this tree does not have (fused expert parameters are stacked; #18/#19 follow-ups). | **Conditional / evaluate later** after #19 and offload granularity work |
| Dequantize experts to FP16 in VRAM | ~2× experts ≈96–100 GB; impossible on 59 GB VRAM and on the 62 GiB host. | **No-go** |
| Online block-FP8→INT4 requant (NemoChonk experts are already MXFP4) | Would require MXFP4→int4 requant (like #68150 but ROCm-only and not portable) and a W4A16 MoE kernel on Pascal. No in-tree path. | **Evaluate later**, high effort |

Per-token bandwidth projection for routed experts: if routed experts are ~49.6 GB
and 10/512 are active, active expert bytes ≈ **0.97 GB/token**; if the #13
planning figure of 6.7B active parameters at 4-bit is used instead, it is
**3.35 GB/token**. Using #18's measured 1.1–1.2 s/GiB/token at TP=1, those are
≈1.1 s/token and ≈3.7–4.0 s/token respectively; at TP=8 pinned aggregate
~5 GB/s they are ≈0.19 s and ≈0.67 s/token before compute. Dense attention
(+ shared experts) is active every token and is stored BF16 (sampled ~13.6 GB
for the non-expert file portion); a full dense read at TP=1 would be ~48 ms at
285 GB/s VRAM, but P104 FP16/MoE compute is the larger cost (#18 resident
granite TP=1 1.84 tok/s, TPOT 223 ms; TP=8 resident Qwen1.5-MoE 1.18 tok/s).
The #18 projection of **≤1.5 tok/s** for NemoChonk remains the right planning
envelope; no higher throughput is claimed.

Other verified model constraints for #19 (not #15): `params.json` requests
`fp8_kv_cache=true` and `fp8_indexer=true`; this fork rejects FP8 KV cache on
`CC < 8.9` (`platforms/cuda.py:213-231`), so a Pascal port must disable/emulate
those. DSA sparse attention and GDN/Mamba layers are #19/#17 work.

**NemoChonk go/no-go:** **No-go on this tree** (model missing, MXFP4 MoE
emulation missing, MXFP4 dequant requires `amd-quark`, dense dequant missing,
63.28 GB > usable VRAM, all-expert offload does not fit safe pinned host
memory). **Prototype-first only after #19** model port plus a pure-torch MXFP4
dequant and a routed-only emulation MoE path; expected decode ≤1.5 tok/s
(projected).

### 4.5 Go/no-go summary and follow-ups feeding #13/#19

| Target / format | Memory verdict | Kernel/quant verdict | Overall |
|---|---|---|---|
| Qwen4 FP8 body resident + PLE host | Fits ~39.68 GB body in 59 GB; PLE 20.48 GB pinned is tight but within ≤25 GB | Needs new block-FP8→FP16 torch dequant (dense + routed MoE); no in-tree kernel | **Prototype-first after #19** |
| Qwen4 FP16 dequant at load | 113.65–120.31 GB; no | no | **No-go** |
| Qwen4 FP8 body offloaded to host | Capacity possible, PCIe cost ~1 s/GiB/token at TP=1 | same missing dequant path | **No-go for speed / capacity only** |
| Qwen4 INT4 experts | ~43.65 GB total, ~23.17 GB without PLE; fits | no in-tree block-FP8→int4; MoE W4A16 unverified | **Evaluate later** |
| NemoChonk as-is | 63.28 GB > 59–62 GB usable VRAM; experts ~49.6 GB > safe pinned host | no MXFP4 emulation MoE; MXFP4 dequant needs `amd-quark`; dense BF16 qscale path missing | **No-go today** |
| NemoChonk narrow expert offload | ~5–10 GB offload may fit TP=8; needs per-expert granularity | plus MXFP4/dense dequant after #19 | **Evaluate later after #19** |

Recommended follow-up tickets (feeding #13/#19, not implemented here):

1. **Pascal software block-FP8→FP16 linear/MoE path** (dense and
   compressed-tensors/ModelOpt-style block-FP8): reuse the load-time layerwise
   pattern from #68171 but implement block-128×128 dequant and FP16 `F.linear`;
   for MoE, dequantize only routed experts (#64406 idea) or dequantize the
   active expert slice and call the existing Triton fused-MoE kernel. Depends
   on #19 for Qwen4; prototype on a small converted model first.
2. **Pure-torch MXFP4 dequant** (replace the `amd-quark` dependency for
   `dequant_mxfp4`/`quant_dequant_mxfp4`), with FP16 and BF16 output, plus a
   routed-only MXFP4 emulation MoE method; then evaluate NemoChonk after #19.
3. **Per-expert (not whole-tensor) offload granularity** for stacked MoE expert
   weights, or a model layout with per-expert parameters; needed to fit
   NemoChonk with narrow offload on 8× P104-100.
4. **If memory forces INT4 for Qwen4:** a minimal block-FP8→INT4 group-32
   torch requantizer (reference #68150's quantizer math) + a Pascal W4A16
   kernel (Exllama dense, and a tested MoE fallback); do not port #68150 as-is.
5. **#15 follow-ups:** the `dequantize.cuh` sm_53 guard and the explicit
   AWQ-MoE capability guard are implemented and validated in #15 (`3f3087d1e`,
   merged into `main` at `5cd0561c4`; §2.6); WNA16 MoE selection is verified
   on sm_61 but E2E MoE remains
   unvalidated. Validate WNA16 MoE E2E when a fitting checkpoint/TP setup is
   available.

## 5. Prototype assessment

The prototypes below are not implemented in this report; the #15 AWQ/WNA16
unlock is separate and recorded in §2.6. The prototypes are scoped so they can
be validated on `frankenrig` (8× P104-100, real sm_61) with a test image built
from `main` (which includes #15 at `5cd0561c4`); the frankenrig
`vllm-pascal:5-sm61` image must be rebuilt from `main` as documented in #18,
not reused if stale (it has since been rebuilt from merged `main` at
`5cd0561c4`; see §2.6.3).

### 5.1 P1 — software block-FP8→FP16 linear and routed-expert path (Qwen4 FP8)

- **What to port/build:** a block-aware dequant helper (weight `F8_E4M3` +
  `F32` `weight_scale_inv` with 128×128 blocks, expanded to `[N, K]` FP16) and a
  linear method that runs `F.linear(x_fp16, w_dequant_fp16)`; for MoE, gather
  the active routed experts, dequantize only those, and call the existing
  unquantized Triton fused-MoE kernel (or a small Dequant+FusedMoE method that
  wraps `fused_experts`). The in-tree per-tensor torch dequant pattern at
  `fp8.py:454-482` is the nearest starting point but is BF16-hardcoded and not
  block-aware; `#68171`'s layerwise meta-device loading pattern is the model for
  load-time memory bounding. Do not port the Marlin/Humming kernels.
- **Files likely touched:** `vllm/model_executor/layers/quantization/fp8.py`
  (method selection/min-capability path for Pascal), a new helper under
  `utils/fp8_utils.py` or a new scheme, and either a new `FusedMoE` method or a
  small wrapper around `fused_moe.py`'s `fused_experts` for routed-only
  dequant. Model files are #19 and not part of this prototype.
- **Test strategy:** CPU unit test of block-scale expansion and dequantization
  vs an FP32 reference (tiny shapes, 128×128 blocks, partial tail blocks);
  GPU test for one linear layer on sm_61 comparing against a torch dequant
  reference; then a tiny model converted to block-FP8 and served with
  `--dtype half --enforce-eager` on P104-100 (TP=1 and TP=8); check greedy
  parity against an FP16 copy and record startup/VRAM/tokens/s. Run on `hiphop`
  only with `TORCH_CUDA_ARCH_LIST=6.1` and treat frankenrig as the real
  validation.
- **48 KiB/Triton risk:** low for the linear path (torch elementwise + cuBLAS,
  no new Triton tile). The MoE path uses the existing Triton fused-MoE kernel
  whose unquantized form is already exercised on sm_61 (#18); adding an
  elementwise dequant does not add a new `tl.dot` tile. If a Triton dequant
  kernel is written instead, keep tile dimensions small and `num_stages` at
  1–2, and guard shared memory as for the attention kernels.
- **Expected bottlenecks:** (1) per-token dequant of ~1 GB of active FP8
  weights and temporary FP16 matrices (2× write traffic); (2) P104 FP16 GEMM
  and attention throughput; (3) PLE 20.48 GB host lookup/page-cache behavior;
  (4) `lm_head` BF16 (1.02 GB) at TP=1; (5) eager-mode overhead and the lack of
  inductor; (6) TP=8 gives capacity, not single-stream speed (#18). Throughput
  must be measured on frankenrig; no tok/s number is claimed here.

### 5.2 P2 — MXFP4/MXFP8 emulation path for NemoChonk (after #19)

- **What to port/build:** a pure-torch MXFP4 dequant helper (E2M1 table +
  E8M0 scale, FP16/BF16 output) to remove the `amd-quark` dependency from
  `mxfp4_utils.py`; a routed-only dequant MoE method adapted from #64406
  (threshold `num_experts // 4`, single-token capture-safe path, no EP/LoRA/bias
  fallback) feeding the existing Triton fused-MoE kernel; and a dense
  block-FP8/MXFP8→FP16 dequant path for the sampled BF16+qscale dense layers
  once the #19 loader decides how those tensors are interpreted. The PR #50814
  load-time dequant switch is a useful pattern but must target FP16 and only
  after an emulation linear path exists.
- **Files likely touched:** `utils/mxfp4_utils.py` (pure-torch dequant),
  `mxfp4.py` (emulation backend/method, FP16 act dtype and capability/floor
  changes for the emulation-only path), a new MoE experts/method, and #19 model
  files.
- **Test strategy:** bit-exact MXFP4 dequant against a reference table over
  all finite E8M0 scales and E2M1 codes; memory test of the active-expert
  temporary for 10/512 experts; tiny MoE forward on sm_61; then NemoChonk
  after #19 with narrow expert offload. Check that `params.json`'s
  `fp8_kv_cache` is disabled for Pascal.
- **48 KiB/Triton risk:** the Triton fused-MoE kernel has the same tile family
  as the unquantized path (proven on sm_61 in #18); the risk is the temporary
  dequantized-expert memory and any added Triton dequant kernel (same
  48 KiB/FP16 rules as P1). Full-expert dequant would be ~96–100 GB and is a
  no-go; routed-only dequant is the point of #64406.
- **Expected bottlenecks:** host/PCIe for offloaded experts (narrow offload) or
  full VRAM (63.28 GB > 59 GB, so not resident); P104 MoE compute; dense
  active-weight reads; offload accounting/static-pool gaps from #18.

### 5.3 P3 — online requantization to INT4 (deferred)

- Only pursue if P1/P2 residency or speed forces W4A16. Reuse the plain-torch
  int4 group-32 quantizer idea from #68150 (not its ROCm AITER path), produce
  GPTQ/compressed-tensors-compatible packed weights, and run through Exllama
  (dense, via the #15 Exllama path) or a validated W4A16 MoE kernel. The upstream
  online framework (`online/`, `--quantization-config`, `RoutedExperts`) is
  absent and its port is not justified for this spike. Effort large; risk high.

### 5.4 Shared validation and risks

- **Real sm_61 is mandatory:** `hiphop` is Ada and must build/run against
  sm_6.1 (`TORCH_CUDA_ARCH_LIST=6.1`); `frankenrig` is the real validation
  target. Use a Docker test image built from `main` (which includes #15 at
  `5cd0561c4`), never install packages on the host.
- **FP16 only:** all dequant prototypes must produce/consume FP16 on Pascal;
  BF16 in upstream paths/tests must be adapted, and `--dtype half` is required
  for BF16 checkpoints.
- **48 KiB, no tensor cores, eager:** avoid new large Triton tiles; prefer
  torch elementwise + cuBLAS or the already-proven fused-MoE Triton kernel;
  measure register/shared-memory compile limits on P104 before claiming a
  kernel.
- **Model support is the other half:** Qwen4/NemoChonk model ports (#19),
  sparse attention/gated deltas (#17/#19), FP8 KV-cache rejection
  (`platforms/cuda.py:213-231`) and transformers version are outside this
  report's quantization assessment.

## 6. Known gaps and recommendations summary

| Area | Gap (verified) | Impact | Recommendation / owner |
|---|---|---|---|
| AWQ dense | static base: config floor 75 (`awq.py:72-75`); GEMM and dequant both `assert(false)` < 750 (`gemm_kernels.cu:29-30`, `dequantize.cuh:17-20`); decode `< 256` uses GEMM (`awq.py:268-278`) | **resolved in #15** (`3f3087d1e`, merged at `5cd0561c4`); validated on real sm_61 (§2.6) | Implemented: floor 60, CC < 7.5 routes decode through `awq_dequantize + torch.matmul`, `dequantize.cuh` guard < 530, `#63590` uint4 store; e2e AWQ dense works on P104-100 |
| AWQ MoE | static base: lowering the AWQ floor makes Marlin-compatible `FusedMoE` layers build `AWQMarlinConfig`, whose `verify_marlin_supported` raises on CC 6.1 (`awq.py:107-140`, `awq_marlin.py:72-105`); shape-unsupported layers fall to `MoeWNA16Config` and the unverified Triton WNA16 path (`moe_wna16.py:63-78`, `:367-392`) | **resolved in #15** (merged at `5cd0561c4`): explicit `ValueError` below CC 75; no silent Marlin/unverified fallback | Implemented in `3f3087d1e`: gate on `AWQMarlinConfig.get_min_capability()` (75) in `AWQConfig` and `MoeWNA16Config`; rejection verified on real sm_61 |
| compressed-tensors WNA16 | static base: config floor 70 (`compressed_tensors.py:115-117`) blocked scheme floor 60 (`compressed_tensors_wNa16.py:78-82`) | **resolved in #15** (merged at `5cd0561c4`): config floor 60 with per-scheme enforcement; dense WNA16 via Exllama validated e2e on sm_61 (§2.6) | Implemented in `3f3087d1e`: per-scheme minima enforced on dense and every MoE method return, FP8 KV cache gated at 89; W4A8-FP8 off-sm90 error path is unit-tested only |
| WNA16 MoE on sm_61 | `should_moe_wna16_use_cuda` needs CC ≥ 7.0 (`fused_moe.py:1215-1224`); falls to Triton WNA16 (`fused_moe.py:869-900`); `TritonWNA16Experts` only LoRA and raises `_supports_*` (`fused_moe.py:2181-2220`, `compressed_tensors_moe.py:1853-1863`) | in #15 (merged at `5cd0561c4`), selection picks non-Marlin `CompressedTensorsWNA16MoEMethod` on sm_61; **E2E unverified** | Selection verified on real sm_61 (§2.6.3); keep MoE WNA16 E2E unclaimed until validated with a fitting checkpoint/TP setup |
| FP8 dense | config floor 75 (`fp8.py:147-149`); `supports_fp8()` CC ≥ 8.9 (`cuda.py:538-541`); block-FP8 uses `W8A8BlockFp8LinearOp`/Marlin (`fp8.py:446-510`); W8A16Fp8 scheme floor 75 + Marlin (`compressed_tensors_w8a16_fp8.py:48-51`, `:133-149`); torch dequant pattern is BF16/per-tensor only (`fp8.py:454-482`) | Qwen4 FP8 needs new software block-FP8→FP16 path | Follow-up ticket (P1) feeding #13/#19; prototype after model port. In #15 (merged at `5cd0561c4`) dense W4A8-FP8 raises an explicit exact-90 error off sm_90 (unit-tested only) |
| MXFP4 / NemoChonk | config floor 80 + BF16-only (`mxfp4.py:196-206`); backend MARLIN on CC 6.1 (`mxfp4.py:157-170`); no `EMULATION` backend / `OCP_MXQuantizationEmulationTritonExperts`; dequant needs `amd-quark` (`mxfp4_utils.py:127-139`); 63.28 GB > 59–62 GB VRAM; experts ~49.6 GB > safe pinned host | NemoChonk no-go today | Follow-up ticket (P2) after #19; pure-torch MXFP4 dequant + routed-only MoE + narrow offload |
| Online requant PRs | `online/`, `vllm/config/quantization.py`, `RoutedExperts`, `oracle/mxfp4.py`, `oracle/int_wna16.py`, `dequantize_fp8_moe_weights`, `dequantize_nvfp4_moe_weights` absent; #68150 ROCm-only | #60276/#68171/#68150 not cherry-pickable | Do not port wholesale; reuse patterns (§3.2) |
| Fast Start / preload | `is_weights_pre_processed`, `preload` CLI, `marlin_make_empty` absent | #68328 no-go | Skip |
| Triton W4A16 dense | `triton_w4a16.py`/`TritonW4A16LinearKernel` absent; upstream kernel `tl.dot` tiles up to 128×128×32 with default stages; 48 KiB unverified | No Pascal W4A16 Triton fallback today | Optional kernel port later if Exllama is insufficient; validate smem on P104 |
| Model support | Qwen4 and NemoChonk architectures absent (`registry.py:160-161`, `:193-194`, `:501-506`; grep negative); transformers pin `<5` (`requirements/common.txt:10`); NemoChonk has no `config.json` (404) and uses `params.json` | Both targets need #19 porting; quant path assessment is conditional | #19 |
| FP8 KV cache | fork rejects FP8 KV cache below CC 8.9 (`platforms/cuda.py:213-231`); NemoChonk `params.json` has `fp8_kv_cache=true`, `fp8_indexer=true` | NemoChonk port must disable/emulate FP8 KV/indexer | #19/#17 |
| PLE 20.48 GB | host pinned budget ≤~25 GB (#18 §6.1); no SATA streaming (#18 §5.2) | PLE host-resident is tight but the only viable trick for Qwen4 FP8 | #13/#19 planning; avoid disk streaming |
| Validation | static analysis used no GPU; the #15 implementation (code `3f3087d1e`, merged at `5cd0561c4`) was built and validated on real frankenrig sm_61 on 2027-01-01 (§2.6) | AWQ and dense WNA16 kernel/e2e claims are now measured on sm_61 | Still unvalidated: MoE WNA16 E2E; W4A8-FP8 off-sm90 error path is unit-tested only (not run on a non-sm90 GPU); target-checkpoint paths (§4–§5) remain **(projected)** |

## 7. Evidence index

| Topic | Where |
|---|---|
| Static analysis tree | `e104c7d2e`; this worktree `.worktrees/15-pascal-report`; report path `docs/pascal-quantization-feasibility.md` |
| #15 implementation | `15-pascal-quantization`: commits `3f3087d1e`..`ed0235847` (code `3f3087d1e`, report `cbfb4d9b0`, docs `ed0235847`), based on `main` `e104c7d2e`; merged into `main` at merge commit `5cd0561c4`; worktree `.worktrees/15-pascal-quantization` |
| #15 implementation citations | `vllm/model_executor/layers/quantization/awq.py:74-79`, `:113-130`, `:286-300`; `vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py:116-121`, `:601-614`, `:946-961`; `vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe.py:129-284`; `vllm/model_executor/layers/quantization/moe_wna16.py:66-88`, `:155-170`; `csrc/quantization/awq/dequantize.cuh:18-24`; `csrc/quantization/awq/gemm_kernels.cu:351-401` |
| #15 validation (build, tests, e2e) | native key `sha256-c2b96af3f3190fed`; extension image `ghcr.io/ggeorgovassilis/vllm-pascal-extension:sha256-c2b96af3f3190fed`; test image `vllm-pascal:15-sm61-test` (`sha256:2c70924cf4f64d56...`); `tests/model_executor/test_pascal_quantization_gating.py` → 42 passed, 0 skipped; `tests/kernels/quantization/test_awq.py` → 18 passed, 1 skipped; e2e AWQ/compressed-tensors WNA16 dense results in §2.6.3 |
| #15 merged-main rebuild (post-merge) | canonical `vllm-pascal:5-sm61` rebuilt from merged `main` at `5cd0561c4` (ID `8c268d3f0fb6`, vllm `0.1.dev14642+g5cd0561c4.d20270101`, native key `sha256-c2b96af3f3190fed`, precompiled; superseded `d528e73d08cd` dropped by Docker/containerd when the tag moved); smoke on real P104-100 in §2.6.3; frankenrig logs `/home/george/v15-validation/merged-main-build.log`, `/home/george/v15-validation/merged-main-smoke.log` |
| #15 validation artifacts (frankenrig, not committed) | `/home/george/v15-validation/` (`precompiled-build.log`, `test-image-build.log`, `smoke.log`, `gating-test.log`, `test-awq.log`, `real-platform-check.log`, `real-moe-check.log`, `e2e-awq.log`, `e2e-wna16.log`); source `/home/george/v15-src` at `cbfb4d9b0`; models `/home/george/v15-models` |
| Global capability gate | `vllm/config/vllm.py:494-525` |
| Config/scheme/kernel floors | §2.2–§2.3 citations; `vllm/model_executor/layers/quantization/__init__.py:103-138`; `vllm/model_executor/kernels/linear/__init__.py:127-148`, `:335-358` |
| Pascal platform constraints | `vllm/platforms/cuda.py:84-91`, `:132-140`, `:158-168`, `:213-231`, `:538-541`, `:588-608`; `vllm/platforms/interface.py:524-528` |
| AWQ/kernel guards | `vllm/model_executor/layers/quantization/awq.py:69-75`, `:95-141`, `:268-278`; `csrc/quantization/awq/gemm_kernels.cu:29-30`, `:351-460`; `csrc/quantization/awq/dequantize.cuh:17-20`; `csrc/quantization/gptq/compat.cuh:45-58` |
| Compressed-tensors routing | `compressed_tensors.py:329-362`, `:582-680`, `:755-760`; `compressed_tensors_wNa16.py:77-82`; `compressed_tensors_w8a16_fp8.py:41-51`, `:108-149` |
| MoE WNA16/AWQ hazards | `moe_wna16.py:63-78`, `:145-170`, `:367-392`; `awq_marlin.py:199-218`, `:221-244`, `:761-785`; `marlin_utils.py:55-56`, `:230-246`; `fused_moe.py:638-660`, `:869-900`, `:1215-1224`, `:2181-2220`; `compressed_tensors_moe.py:153-193`, `:1853-1863` |
| MXFP4/quark paths | `mxfp4.py:66-82`, `:109-184`, `:187-206`, `:212-244`, `:288-292`, `:1015-1022`; `mxfp4_utils.py:127-139`; `quark/schemes/quark_ocp_mx.py:196-231`, `:268-270` |
| FP8/ModelOpt floors | `fp8.py:124-137`, `:147-149`, `:446-510`; `modelopt.py:389-400`, `:971-1009`, `:1454-1490`, `:1734-1740` |
| #18 measured envelope | `docs/pascal-offload-feasibility.md:257-291` (matrix), `:307-390` (interpretation), `:444-456` (constants), `:471-543` (model envelopes/go-no-go), `:395-437` (storage no-go) |
| Unrelated architecture remains | `vllm/model_executor/models/registry.py:160-161`, `:193-194`, `:501-506`; no `qwen4`/`mistral_large5`/`nemochonk` string in `vllm/` |
| Upstream PR metadata | `gh pr view <N> --repo vllm-project/vllm --json ...` on 2027-01-01; PR links in §3.1 |
| Upstream diffs | `gh pr diff <N> --repo vllm-project/vllm` saved as `/tmp/pr15/<N>.diff` at analysis time (not committed) |
| Qwen4 FP8 checkpoint | `https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B-FP8`; `.../resolve/main/config.json`; `.../model.safetensors.index.json`; safetensors header ranges for `ple...shard_0.weight` (`F8_E4M3` `[1250028,128]`), `...experts.0.gate_proj.weight` (`F8_E4M3` `[512,2048]`), `...shared_expert.gate_proj.weight` (`BF16` `[512,2048]`), `embed_tokens`/`lm_head` (`BF16` `[248320,2048]`) |
| NemoChonk checkpoint | `https://huggingface.co/api/models/mistralai/NemoChonk-Nano-95B-A7B-Preview`; `.../resolve/main/params.json`; `.../consolidated.safetensors.index.json` (`total_size=63283851710`); `config.json` HTTP 404; headers for `layers.12.experts.0.w1.weight` (`U8` `[4096,384]`), `w1.weight_scale` (`U8` `[4096,24]`), `w2.weight` (`U8` `[768,2048]`), `layers.12.attention.wq.weight` (`BF16` `[4096,3072]`), `qscale_weight` (`F32` `[4096,96]`), `shared_experts.w1.weight` (`BF16` `[4096,3072]`) |
| Runtime pins | `pyproject.toml:9` (`torch == 2.10.0`); `docker/Dockerfile.pascal-base:28`; `requirements/common.txt:10` (`transformers >= 4.56.0, < 5`) |
