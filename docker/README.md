# Docker builds (Pascal `sm_61` fork)

The supported Docker recipe for this fork is
[`Dockerfile.pascal`](Dockerfile.pascal); [`Dockerfile`](Dockerfile) is a
symlink to it so both `-f docker/Dockerfile.pascal` and
`-f docker/Dockerfile` build the same image. Upstream's multi-arch CUDA
Dockerfile and the other upstream platform Dockerfiles (CPU/ROCm/TPU/XPU/
PowerPC/s390x/nightly) are not maintained for this fork; the requirements for
those platforms were removed in #3 and are not part of the supported build
path.

## Runtime image (default target)

```bash
docker build -f docker/Dockerfile.pascal -t vllm-pascal:4-sm61 .
# or: docker buildx bake -f docker/docker-bake.hcl pascal
```

Default build arguments:

| Argument | Default | Notes |
|---|---|---|
| `CUDA_VERSION` | `12.9.1` | Matches torch `2.10.0+cu129` |
| `PYTHON_VERSION` | `3.12` | |
| `TORCH_VERSION` / `TORCHVISION_VERSION` / `TORCHAUDIO_VERSION` | `2.10.0` / `0.25.0` / `2.10.0` | Matches repo pins |
| `TORCH_CUDA_ARCH_LIST` | `6.1+PTX` | `sm_61` SASS + `compute_61` PTX only |
| `MAX_JOBS` | `16` | Ninja jobs |
| `NVCC_THREADS` | `2` | `num_jobs = MAX_JOBS // NVCC_THREADS` |

The default image contains no pytest/test extras. Targeting `6.1` selects the
fork's Pascal build path, which skips FlashMLA, QuTLASS, vllm-flash-attn and
FA2/FA3/FA4; this recipe also never builds DeepGEMM/DeepEP or installs
FlashInfer cubin/jit-cache artifacts.

## Optional test image

```bash
docker build -f docker/Dockerfile.pascal --target test -t vllm-pascal:4-sm61-test .
# or: docker buildx bake -f docker/docker-bake.hcl test
docker run --gpus all --rm vllm-pascal:4-sm61-test \
  python -m pytest -q tests/test_logger.py tests/v1/logits_processors/test_no_repeat_ngram.py
```

This target is intentionally slim: it adds only `libxcb1` and the pinned
`pytest==8.3.5` / `tblib==3.1.0` subset (same pins as `requirements/test.txt`)
before copying `tests/` and `pyproject.toml`. It does **not** install the full
suite dependencies from `requirements/test.txt` (mteb, terratorch, torchgeo,
lm-eval, ...); install those separately if you need the whole test suite.
The fast subset above requires `--gpus all` because `VllmConfig()` infers the
device by querying the platform.

## Smoke run on the Ada test host

The image targets only Pascal `sm_61` (plus `compute_61` PTX), so it does not
contain FlashAttention/FlashInfer kernels. On a true Pascal GPU (CC 6.1) the
fork's default attention priority is `CUDA_PAGED_ATTN` → `TRITON_ATTN`. On the
Ada RTX 4060 test host (CC 8.9), platform selection would otherwise pick
`FLASH_ATTN` (unavailable in this image), so pass an explicit Pascal-safe
backend when running the smoke test on Ada:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    dtype="half",
    enforce_eager=True,
    max_model_len=2048,
    max_num_seqs=1,
    enable_prefix_caching=False,
    enable_chunked_prefill=False,
    attention_backend="TRITON_ATTN",  # only needed on non-Pascal (e.g. Ada) hosts
)
out = llm.chat([{"role": "user", "content": "hi"}], SamplingParams(temperature=0, max_tokens=64))
print(out[0].outputs[0].text)
```

This is a runtime flag/documentation note only; no engine code is changed.

## Caching

- `csrc-build` copies only `setup.py`, `CMakeLists.txt`, `cmake/`, `csrc/`,
  `vllm/envs.py`, `vllm/__init__.py`, `README.md`, `LICENSE`. Python-only
  changes skip this stage entirely.
- `ccache` is installed in `csrc-build` and wired in automatically by
  `setup.py` as the CMake compiler launcher for C, C++ and CUDA. Its cache
  lives in a BuildKit cache mount (`id=vllm-pascal-ccache`), together with pip
  (`vllm-pascal-pip`) and FetchContent dependencies (`vllm-pascal-deps`).
- The extension wheel from `csrc-build` is consumed by the `wheel` stage via
  `VLLM_USE_PRECOMPILED`, so rebuilding the final wheel after a Python-only
  change does not compile anything.
