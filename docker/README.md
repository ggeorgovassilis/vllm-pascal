# Docker builds (Pascal `sm_61` fork)

The supported Docker recipe for this fork is
[`Dockerfile.pascal`](Dockerfile.pascal); [`Dockerfile`](Dockerfile) is a
symlink to it so both `-f docker/Dockerfile.pascal` and
`-f docker/Dockerfile` build the same image. Upstream's multi-arch CUDA
Dockerfile and the other upstream platform Dockerfiles (CPU/ROCm/TPU/XPU/
PowerPC/s390x/nightly) are not maintained for this fork; the requirements for
those platforms are not part of the supported build path.

The recipe is split into two pinned base images plus the application image:

| Image | Defined by | Contents |
|---|---|---|
| `ghcr.io/ggeorgovassilis/vllm-pascal-build-base:<base-tag>` | [`Dockerfile.pascal-base`](Dockerfile.pascal-base) target `build-base` | CUDA 12.9.1 devel, gcc-12/g++-12, ccache, venv, torch 2.10.0+cu126, build + runtime requirements |
| `ghcr.io/ggeorgovassilis/vllm-pascal-runtime-base:<base-tag>` | [`Dockerfile.pascal-base`](Dockerfile.pascal-base) target `runtime-base` | CUDA 12.9.1 base, gcc-12/g++-12/python-dev (Triton runtime compiler), venv, torch 2.10.0+cu126, runtime requirements only (no pytest, no build tools) |
| `ghcr.io/ggeorgovassilis/vllm-pascal-extension:<native-key>` | [`Dockerfile.precompiled-artifact`](Dockerfile.precompiled-artifact) | precompiled Pascal native-extension wheel + manifest |
| `vllm-pascal:5-sm61` | [`Dockerfile.pascal`](Dockerfile.pascal) target `runtime` or `runtime-precompiled` | runtime base + small vLLM wheel layer |

`<base-tag>` is the truncated SHA-256 of the base recipe inputs
(`docker/Dockerfile.pascal-base`, `requirements/build.txt`,
`requirements/common.txt`, `requirements/cuda.txt`, `pyproject.toml`), currently
`sha256-39ad81479a7374f5`. It is computed and checked by
[`scripts/base_images.py`](scripts/base_images.py), which keeps the defaults in
`Dockerfile.pascal` and `docker-bake.hcl` in sync. `<native-key>` is the
truncated SHA-256 of the native build inputs; see
[Precompiled extension wheel](#precompiled-extension-wheel).

## Quick start

The single obvious build command picks the precompiled extension artefact when
one exists locally for the current native key and otherwise compiles
`csrc-build` from source:

```bash
# one-time, and after changing version pins or requirements/*.txt (local tags; no push):
python3 docker/scripts/base_images.py build
# optional fast path: build/load the precompiled extension artefact for this tree
python3 docker/scripts/precompiled_wheel.py build
# runtime image vllm-pascal:5-sm61 (precompiled if built, else source compile)
docker/scripts/build_pascal.sh
```

Explicit equivalents:

```bash
docker build -f docker/Dockerfile.pascal -t vllm-pascal:5-sm61 .        # source compile (default)
docker buildx bake -f docker/docker-bake.hcl pascal                     # same via bake
docker buildx bake -f docker/docker-bake.hcl pascal-precompiled         # requires NATIVE_KEY, see below
docker build -f docker/Dockerfile.pascal --target test -t vllm-pascal:5-sm61-test .
docker/scripts/build_pascal.sh --test                                   # bake target test/test-precompiled
```

A plain `docker build`/bake does not build or pull the base images itself: by
default the `FROM` refs are the `ghcr.io/ggeorgovassilis/...:<hash>` images. If
they are present locally they are used without a pull; otherwise Docker pulls
them. **Local/offline fallback** (no registry access): build them locally with
`python3 docker/scripts/base_images.py build` (or
`docker buildx bake -f docker/docker-bake.hcl bases`), which tags exactly the
refs the application recipe expects. To use a mirror or different names,
override `--build-arg BUILD_BASE_IMAGE=... --build-arg RUNTIME_BASE_IMAGE=...`
(or `IMAGE_REGISTRY=...` for bake/`build_pascal.sh`).

All `build`/`publish` helpers are run from the host; nothing in this repository
pushes to an external registry as part of the local workflow.

## Base images

Base-image definitions live in [`Dockerfile.pascal-base`](Dockerfile.pascal-base)
and use BuildKit pip cache mounts (`id=vllm-pascal-pip`), so rebuilding after a
pin or requirements change reuses the pip cache instead of re-downloading
multi-GB torch/CUDA wheels. `build-base` installs `requirements/build.txt` +
`requirements/cuda.txt` and the CUDA devel toolchain; `runtime-base` installs
only the PyTorch stack plus `requirements/cuda.txt` and the runtime-imported
`packaging`/`jinja2` pins (same versions as `requirements/build.txt`). The
runtime base keeps gcc-12/g++-12, Python headers and
`libgomp1`/`libibverbs1`/`libnuma1` because Triton compiles its CUDA driver shim
at runtime.

The PyTorch stack comes from the CUDA 12.6 wheel index
(`https://download.pytorch.org/whl/cu126`) while the CUDA toolkit stays 12.9.1:
`torch 2.10.0+cu126` includes the `sm_60`/`sm_61` kernels needed by Pascal,
whereas the `2.10.0+cu129` wheel only ships `sm_70+` kernels and fails on
`sm_61` with `CUDA error: no kernel image is available for execution on the
device`. The 12.9.1 toolkit is only used to compile the fork's `6.1+PTX` vLLM
extensions.

Helper commands:

```bash
python3 docker/scripts/base_images.py tag       # print hash tag
python3 docker/scripts/base_images.py refs      # print BUILD_BASE_IMAGE / RUNTIME_BASE_IMAGE
python3 docker/scripts/base_images.py check     # verify Dockerfile+bake defaults and version pins match
python3 docker/scripts/base_images.py update    # rewrite defaults after pin/requirements changes
python3 docker/scripts/base_images.py build     # build/tag both bases locally (sequential, shared pip cache)
python3 docker/scripts/base_images.py build --push   # build + push both bases (external publish)
```

Bake targets: `pascal-build-base`, `pascal-runtime-base`, groups `bases`
(parallel local build) and `bases-push` (registry output), with tags
`<IMAGE_REGISTRY>/vllm-pascal-{build,runtime}-base:<BASE_TAG>`.

**Publishing workflow:**

1. Change pins in `docker/Dockerfile.pascal-base` and/or
   `requirements/{build,common,cuda}.txt`/`pyproject.toml`; mirror any changed
   version ARGs in `Dockerfile.pascal`.
2. Run `python3 docker/scripts/base_images.py update` (rewrites the hash-tag
   defaults in `Dockerfile.pascal` and `docker-bake.hcl`) and
   `python3 docker/scripts/base_images.py check`; commit with the change.
3. Authenticate to ghcr (CI: `GITHUB_TOKEN` with `write:packages`):
   `echo "$GH_TOKEN" | docker login ghcr.io -u <user> --password-stdin`.
4. Run `python3 docker/scripts/base_images.py build --push` to push both hash
   tags. `docker buildx bake -f docker/docker-bake.hcl bases-push` is the
   equivalent bake target. Tags are immutable per input hash; no `latest` tag
   is produced. `--dry-run` prints the two bake push commands without
   contacting a registry.
5. Consumers either pull the hash-tagged bases implicitly via `FROM` or build
   them locally with step 1 for offline use.

## Precompiled extension wheel

`docker/scripts/precompiled_wheel.py` builds, exports, verifies and (optionally)
publishes the extension wheel produced by `csrc-build` (the native `.so`
extensions + generated `triton_kernels` Python files), consumed through the
fork's existing `VLLM_USE_PRECOMPILED` path.

The artefact key (`sha256-<16 hex>`) is derived from:

- the base-image hash tag (CUDA/Python/torch/toolchain/requirements pins),
- `TORCH_CUDA_ARCH_LIST` (default `6.1+PTX`),
- the normalised `csrc-build` stage text in `Dockerfile.pascal` (copy list,
  env flags, build command; comments stripped),
- contents of `csrc/`, `cmake/`, `CMakeLists.txt`, `setup.py`,
  `vllm/envs.py`, `vllm/__init__.py`.

Any change to those inputs produces a new key; an old artefact is never
reused (the container build also verifies `manifest.json`'s key equals the
`PRECOMPILED_WHEEL_KEY` build arg). Python-only changes under `vllm/` (other
than `envs.py`/`__init__.py`) do **not** invalidate the artefact.

Local artefact location (gitignored, excluded from the main build context):

```text
docker/precompiled/<native-key>/
  vllm-0.0.0+csrc.build-cp312-cp312-linux_x86_64.whl
  manifest.json
```

The same content is loaded as an OCI image
`ghcr.io/ggeorgovassilis/vllm-pascal-extension:<native-key>`;
`Dockerfile.pascal`'s `wheel-precompiled` stage copies
`/precompiled/{manifest.json,*.whl}` from it. The artefact image is consumed
locally (`--load` by the build script) or pulled by tag when published.

Commands:

```bash
python3 docker/scripts/precompiled_wheel.py key          # current native key
python3 docker/scripts/precompiled_wheel.py image-ref    # artefact image ref for current key
python3 docker/scripts/precompiled_wheel.py build        # build wheel, write local dir, load artefact image
python3 docker/scripts/precompiled_wheel.py verify       # verify manifest/wheel/image for current key
python3 docker/scripts/precompiled_wheel.py publish      # push artefact image to registry
python3 docker/scripts/precompiled_wheel.py build --no-cache  # force cold native rebuild of the artefact
```

Consume it locally without compiling (`csrc-build` is not in this chain):

```bash
NATIVE_KEY="$(python3 docker/scripts/precompiled_wheel.py key)"
NATIVE_KEY="$NATIVE_KEY" docker buildx bake -f docker/docker-bake.hcl pascal-precompiled
# or:
NATIVE_KEY="$NATIVE_KEY" docker buildx bake -f docker/docker-bake.hcl pascal-precompiled --no-cache   # cold app test
# plain docker build (pass both args explicitly):
docker build -f docker/Dockerfile.pascal --target runtime-precompiled \
  --build-arg PRECOMPILED_WHEEL_KEY="$NATIVE_KEY" \
  --build-arg PRECOMPILED_EXTENSION_IMAGE="ghcr.io/ggeorgovassilis/vllm-pascal-extension:$NATIVE_KEY" \
  -t vllm-pascal:5-sm61 .
```

`docker/scripts/build_pascal.sh` auto-selects `pascal-precompiled` when the
artefact image for the current key exists locally, and otherwise falls back to
the source `pascal` target. `--precompiled` requires the artefact (use
`--pull` to allow pulling from a registry); `--source` forces compilation.
If no artefact is available, the source build remains fully supported
(`csrc-build` compiles with ccache and cache mounts).

**Publishing workflow:**

1. Ensure base images are present (`base_images.py build`).
2. `python3 docker/scripts/precompiled_wheel.py build` then `verify` (artefact
   dir + local image).
3. `docker login ghcr.io` with a token that can write packages, then
   `python3 docker/scripts/precompiled_wheel.py publish` (pushes
   `ghcr.io/ggeorgovassilis/vllm-pascal-extension:<native-key>`). The image is
   immutable per native key; rebuild when native inputs or the base tag change.
   `--dry-run` prints the buildx push command without contacting a registry.
4. Consumers can keep using `build_pascal.sh` after `docker pull` of the keyed
   image, or pass `PRECOMPILED_EXTENSION_IMAGE=...:<native-key>`; the build
   still validates the manifest key against the source tree.

## Runtime image defaults

| Argument | Default | Notes |
|---|---|---|
| `BUILD_BASE_IMAGE` | `ghcr.io/ggeorgovassilis/vllm-pascal-build-base:sha256-39ad81479a7374f5` | hash-tagged pinned build base |
| `RUNTIME_BASE_IMAGE` | `ghcr.io/ggeorgovassilis/vllm-pascal-runtime-base:sha256-39ad81479a7374f5` | hash-tagged pinned runtime base |
| `CUDA_VERSION` | `12.9.1` | CUDA toolkit/devel base for compiling `6.1+PTX` extensions; PyTorch wheels come from the cu126 index (`torch 2.10.0+cu126`), which has `sm_60`/`sm_61` kernels |
| `PYTHON_VERSION` | `3.12` | |
| `TORCH_VERSION` / `TORCHVISION_VERSION` / `TORCHAUDIO_VERSION` | `2.10.0` / `0.25.0` / `2.10.0` | Matches repo pins |
| `TORCH_CUDA_ARCH_LIST` | `6.1+PTX` | `sm_61` SASS + `compute_61` PTX only |
| `MAX_JOBS` | `16` | Ninja jobs |
| `NVCC_THREADS` | `1` | `num_jobs = MAX_JOBS // NVCC_THREADS`; also passed to nvcc `--threads` |
| `CCACHE_CACHE_ID` | `vllm-pascal-ccache` | override the ccache mount id |
| `DEPS_CACHE_ID` | `vllm-pascal-deps` | FetchContent dir mount; override the deps mount id |

The default image contains no pytest/test extras. Targeting `6.1` selects the
fork's Pascal build path, which skips FlashMLA, QuTLASS, vllm-flash-attn and
FA2/FA3/FA4; this recipe also never builds DeepGEMM/DeepEP or installs
FlashInfer cubin/jit-cache artefacts.

## Optional test image

```bash
docker build -f docker/Dockerfile.pascal --target test -t vllm-pascal:5-sm61-test .
# or: docker buildx bake -f docker/docker-bake.hcl test
# or with the precompiled extension: docker/scripts/build_pascal.sh --test
docker run --gpus all --rm vllm-pascal:5-sm61-test \
  python -m pytest -q tests/test_logger.py tests/v1/logits_processors/test_no_repeat_ngram.py
```

This target is intentionally slim: it adds only `libxcb1` and the pinned
`pytest==8.3.5` / `tblib==3.1.0` subset (same pins as `requirements/test.txt`)
before copying `tests/` and `pyproject.toml`. It does **not** install the full
suite dependencies from `requirements/test.txt` (mteb, terratorch, torchgeo,
lm-eval, ...); install those separately if you need the whole test suite.
The fast subset above requires `--gpus all` because `VllmConfig()` infers the
device by querying the platform.

## Smoke run

The image targets only Pascal `sm_61` (plus `compute_61` PTX), so it does not
contain FlashAttention/FlashInfer kernels. On a true Pascal GPU the fork's
default attention priority is `CUDA_PAGED_ATTN` → `TRITON_ATTN`. On a
non-Pascal host, platform selection may otherwise pick `FLASH_ATTN`
(unavailable in this image), so pass an explicit Pascal-safe backend:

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
    attention_backend="TRITON_ATTN",  # only needed on non-Pascal hosts
)
out = llm.chat([{"role": "user", "content": "hi"}], SamplingParams(temperature=0, max_tokens=64))
print(out[0].outputs[0].text)
```

This is a runtime flag/documentation note only; no engine code is changed.

## Caching and incremental rebuilds

- `csrc-build` copies only `setup.py`, `CMakeLists.txt`, `cmake/`, `csrc/`,
  `vllm/envs.py`, `vllm/__init__.py`, `README.md`, `LICENSE`. Python-only
  changes skip this stage entirely.
- `ccache` is installed in the build base and wired in by `setup.py` as the
  CMake compiler launcher for C, C++ and CUDA. Its cache lives in a BuildKit
  cache mount (`id=vllm-pascal-ccache`), together with pip
  (`vllm-pascal-pip`) and FetchContent dependencies (`vllm-pascal-deps`).
  Override the mount ids with `CCACHE_CACHE_ID` / `DEPS_CACHE_ID` to use fresh
  caches.
- The extension wheel from `csrc-build` is consumed by the `wheel` stage via
  `VLLM_USE_PRECOMPILED`, so a Python-only change does not recompile anything.
- The final runtime image inherits `runtime-base` and adds only the vLLM wheel
  layer; it does not copy the build virtualenv.
- Native builds are CPU-bound; tune `MAX_JOBS` / `NVCC_THREADS` to the host
  (`num_jobs = MAX_JOBS // NVCC_THREADS`) and allow enough RAM for the chosen
  parallelism.

## Caveats

- Use cu126 PyTorch wheels on Pascal; `2.10.0+cu129` ships `sm_70+` kernels only.
- The image targets `sm_61` only and skips FlashAttention, FlashInfer,
  FlashMLA, QuTLASS, vllm-flash-attn and FA2/FA3/FA4. No DeepGEMM/DeepEP build
  or FlashInfer cubin/JIT-cache artefacts are installed.
- The default image has no pytest; the optional test target adds a pinned
  pytest subset only, not the full `requirements/test.txt` suite.
- Build and publish helpers are run from the host; nothing is pushed to an
  external registry unless you explicitly log in and run the publish step.
- The base images and precompiled extension artefact are large; pulling or
  pushing them is the main network cost when they are not local.
