# Docker builds (Pascal `sm_61` fork)

The supported Docker recipe for this fork is
[`Dockerfile.pascal`](Dockerfile.pascal); [`Dockerfile`](Dockerfile) is a
symlink to it so both `-f docker/Dockerfile.pascal` and
`-f docker/Dockerfile` build the same image. Upstream's multi-arch CUDA
Dockerfile and the other upstream platform Dockerfiles (CPU/ROCm/TPU/XPU/
PowerPC/s390x/nightly) are not maintained for this fork; the requirements for
those platforms were removed in #3 and are not part of the supported build
path.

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

The single obvious build command picks the precompiled extension artifact when
one exists locally for the current native key and otherwise compiles
`csrc-build` from source:

```bash
# one-time, and after changing version pins or requirements/*.txt (local tags; no push):
python3 docker/scripts/base_images.py build
# optional fast path: build/load the precompiled extension artifact for this tree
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
and use BuildKit pip cache mounts (`id=vllm-pascal-pip`) with
`PIP_NO_CACHE_DIR` removed, so rebuilding a base after a pin/requirements change
reuses the pip cache instead of re-downloading multi-GB torch/CUDA wheels.
`build-base` installs `requirements/build.txt` + `requirements/cuda.txt` and
the CUDA devel toolchain; `runtime-base` installs only the PyTorch stack plus
`requirements/cuda.txt` and the runtime-imported `packaging`/`jinja2` pins
(same versions as `requirements/build.txt`). The runtime base keeps
gcc-12/g++-12, Python headers and `libgomp1`/`libibverbs1`/`libnuma1` because
Triton compiles its CUDA driver shim at runtime.

`uv` was evaluated and not adopted for the base installs: the dominant cost is
bandwidth for the multi-GB torch/CUDA wheels (observed ~6-7 MB/s on `hiphop`),
which `uv`'s parallel resolver does not reduce; pip now has a persistent
BuildKit cache mount and the base images turn the install into a
once-per-pin/requirements-change step; and keeping pip avoids changing
resolver selection for the many unpinned `>=` dependencies in
`requirements/common.txt`/`cuda.txt` (validated stack reproducibility). Exact
pins (`torch==2.10.0+cu126`, `torchvision==0.25.0`, `torchaudio==2.10.0`,
CUDA 12.9.1 toolkit, Python 3.12, flashinfer-python 0.6.4, etc.) are
unchanged. The PyTorch stack comes from the CUDA 12.6 wheel index
(`https://download.pytorch.org/whl/cu126`) while the CUDA toolkit stays
12.9.1: `torch 2.10.0+cu126` includes `sm_60`/`sm_61` kernels needed by Pascal,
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
python3 docker/scripts/base_images.py build --push   # build + push both bases (external publish; not run here)
```

Bake targets: `pascal-build-base`, `pascal-runtime-base`, groups `bases`
(parallel local build) and `bases-push` (registry output), with tags
`<IMAGE_REGISTRY>/vllm-pascal-{build,runtime}-base:<BASE_TAG>`.

**Publishing workflow** (push-capable; not executed against a remote in this
run):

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

The artifact key (`sha256-<16 hex>`) is derived from:

- the base-image hash tag (CUDA/Python/torch/toolchain/requirements pins),
- `TORCH_CUDA_ARCH_LIST` (default `6.1+PTX`),
- the normalized `csrc-build` stage text in `Dockerfile.pascal` (copy list,
  env flags, build command; comments stripped),
- contents of `csrc/`, `cmake/`, `CMakeLists.txt`, `setup.py`,
  `vllm/envs.py`, `vllm/__init__.py`.

Any change to those inputs produces a new key; an old artifact is never
reused (the container build also verifies `manifest.json`'s key equals the
`PRECOMPILED_WHEEL_KEY` build arg). Python-only changes under `vllm/` (other
than `envs.py`/`__init__.py`) do **not** invalidate the artifact.

Local artifact location (gitignored, excluded from the main build context):

```text
docker/precompiled/<native-key>/
  vllm-0.0.0+csrc.build-cp312-cp312-linux_x86_64.whl
  manifest.json
```

The same content is loaded as an OCI image
`ghcr.io/ggeorgovassilis/vllm-pascal-extension:<native-key>`;
`Dockerfile.pascal`'s `wheel-precompiled` stage copies
`/precompiled/{manifest.json,*.whl}` from it. The artifact image is consumed
locally (`--load` by the build script) or pulled by tag when published.

Commands:

```bash
python3 docker/scripts/precompiled_wheel.py key          # current native key
python3 docker/scripts/precompiled_wheel.py image-ref    # artifact image ref for current key
python3 docker/scripts/precompiled_wheel.py build        # build wheel, write local dir, load artifact image
python3 docker/scripts/precompiled_wheel.py verify       # verify manifest/wheel/image for current key
python3 docker/scripts/precompiled_wheel.py publish      # push artifact image to registry (not run locally)
python3 docker/scripts/precompiled_wheel.py build --no-cache  # force cold native rebuild of the artifact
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
artifact image for the current key exists locally, and otherwise falls back to
the source `pascal` target. `--precompiled` requires the artifact (use
`--pull` to allow pulling from a registry); `--source` forces compilation.
If no artifact is available, the source build remains fully supported
(`csrc-build` compiles with ccache and cache mounts).

**Publishing workflow** (push-capable; not executed against a remote here):

1. Ensure base images are present (`base_images.py build`).
2. `python3 docker/scripts/precompiled_wheel.py build` then `verify` (artifact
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
| `CCACHE_CACHE_ID` | `vllm-pascal-ccache` | override for cold-cache measurements |
| `DEPS_CACHE_ID` | `vllm-pascal-deps` | FetchContent dir mount; override for cold measurements |

The default image contains no pytest/test extras. Targeting `6.1` selects the
fork's Pascal build path, which skips FlashMLA, QuTLASS, vllm-flash-attn and
FA2/FA3/FA4; this recipe also never builds DeepGEMM/DeepEP or installs
FlashInfer cubin/jit-cache artifacts.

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

## Caching and incremental rebuilds

- `csrc-build` copies only `setup.py`, `CMakeLists.txt`, `cmake/`, `csrc/`,
  `vllm/envs.py`, `vllm/__init__.py`, `README.md`, `LICENSE`. Python-only
  changes skip this stage entirely.
- `ccache` is installed in the build base and wired in automatically by
  `setup.py` as the CMake compiler launcher for C, C++ and CUDA. Its cache
  lives in a BuildKit cache mount (`id=vllm-pascal-ccache`), together with pip
  (`vllm-pascal-pip`) and FetchContent dependencies (`vllm-pascal-deps`).
  The mount ids are overridable (`CCACHE_CACHE_ID`, `DEPS_CACHE_ID`) so cold
  measurements use throwaway caches without evicting the persistent one.
- The extension wheel from `csrc-build` is consumed by the `wheel` stage via
  `VLLM_USE_PRECOMPILED`, so rebuilding the final wheel after a Python-only
  change does not compile anything.
- The final runtime image inherits `runtime-base` and adds only the vLLM wheel
  layer; there is no `COPY --from=build /opt/venv` (previously a new ~10.9 GB
  layer exported/unpacked on cold builds).

### Cold-build methodology

A **cold** application build below means:

- the pinned base images for the current hash are available locally (built by
  `base_images.py build` or pulled; base build/pull time is measured separately
  and excluded);
- all application build cache is bypassed (`docker buildx build/bake --no-cache`);
- the ccache and FetchContent deps mounts are fresh throwaway ids
  (`CCACHE_CACHE_ID=cold-...`, `DEPS_CACHE_ID=cold-...`) so there are no ccache
  hits or cached FetchContent clones (ccache stats in the build log show 0
  hits);
- for the precompiled path, the keyed extension artifact image is already
  available locally (its build time is reported separately).

Host: `hiphop` (16 CPUs, 62 GiB RAM, Ada RTX 4060, target `6.1+PTX`; no real
`sm_61` hardware here, validation is compute_61 PTX JIT on Ada).

Note: the timings below were measured during #4/#5 on `hiphop` against the
previous `sha256-27e06c61df1a89ae` (cu129) base tag. Issue #12 changes only the
PyTorch wheel index to cu126 (new base tag `sha256-39ad81479a7374f5`, new
precompiled native key `sha256-4e0c48917aa8f454`); the Dockerfile stages and
build structure are unchanged, so the cold/incremental behavior is the same,
but the timings were not re-benchmarked in #12. See the #12 entry in
[QA notes](#qa-notes) for the rebuild/validation evidence on the new bases.

Baseline (#4 recipe, fresh cold build): **57m47s** (dependency install, cold
native compile, ~10.9 GB `/opt/venv` copy/export).

| Measurement | Command (from repo root) | Wall time |
|---|---|---|
| Build bases locally (once per pin/requirements change) | `python3 docker/scripts/base_images.py build` | build-base 31m58s + runtime-base 23m01s (~55m one-time; see below) |
| Cold source build (bases only, no precompiled wheel) | `CCACHE_CACHE_ID=cold-src-... DEPS_CACHE_ID=cold-src-deps-... docker buildx bake -f docker/docker-bake.hcl pascal --no-cache` | 21m17s (1277s) |
| Cold precompiled build (bases + precompiled extension) | `NATIVE_KEY=$(python3 docker/scripts/precompiled_wheel.py key) docker buildx bake -f docker/docker-bake.hcl pascal-precompiled --no-cache` | 36.7s |
| Build precompiled extension artifact (once per native input change) | `python3 docker/scripts/precompiled_wheel.py build` | ~17.3m cold ccache; 4s with warm ccache/layer cache |

Measured breakdown (cold source, final defaults `MAX_JOBS=16`/`NVCC_THREADS=1`):
`csrc-build` RUN 1246.6s (FetchContent configure 220.5s, ninja compile/link
1014.8s, wheel assembly/ccache ~6s), `wheel` 14.8s, `runtime` pip install 4.8s,
export/unpack 8.5s; ccache hits 0/41, misses 41/41. The precompiled path
measured 36.7s total: `wheel-precompiled` 16.1s, `runtime-precompiled` pip
install 5.2s, export/unpack 12.4s. Relative to the #4 baseline 57m47s
(3467s), the cold source build is ~63% shorter and the cold precompiled build
is ~99% shorter (94x). The <15 min target is met with the precompiled
extension available; a bases-only cold build remains dominated by the native
compile (~17 min) plus the one-time FetchContent git fetch.

Base-image build times on the same host (one-time per pin/requirements
change, excluded from the application build times above): `build-base` 31m58s
(apt 63.9s, venv 3.5s, pip upgrade 21.5s, torch stack 1043.7s, build+runtime
requirements 305.6s, export/unpack 480.1s) and `runtime-base` 23m01s (torch
stack 767.3s, runtime requirements 146.9s, export/unpack 464.7s; pip's cache
mount is shared, but pip did not retain the pypi.nvidia.com wheel downloads
in its HTTP cache across the two base builds, so the nvidia wheels were
downloaded again). Resulting image sizes: `build-base` 33 GB, `runtime-base`
17.6 GB. Pushing/pulling these large bases is the main network cost when the
bases are not local; the base hash makes them immutable and publishable so a
CI/registry cache pays this once per pin change.

Remaining bottlenecks: base-image rebuilds are network-bound (multi-GB
torch/CUDA downloads at ~6-7 MB/s); source builds are CPU-bound in the native
compile (`csrc-build`); the full wheel assembly (`wheel`) and runtime pip
install remain small serial steps; image export now only carries the small
application layers. See the parallelism matrix below for `csrc-build` timing.

### Parallelism benchmark (`MAX_JOBS` / `NVCC_THREADS`)

`setup.py` computes `num_jobs = MAX_JOBS // NVCC_THREADS` for Ninja, and
`NVCC_THREADS` is also passed to nvcc as `--threads=N`. Measured on `hiphop`
with a genuine cold ccache (fresh throwaway `CCACHE_CACHE_ID` per row,
`--no-cache`, target `precompiled-wheel-export` so only `csrc-build` compiles;
FetchContent deps mount shared/warm unless noted; peak RAM is host `MemUsed`
sampled every second minus the pre-run baseline):

| `MAX_JOBS` | `NVCC_THREADS` | Ninja jobs | `csrc-build` RUN time | Peak host RAM (delta) | ccache hits / misses |
|---|---|---|---|---|---|
| 16 | 2 | 8 | 1331.8s compile (RUN total 1769.2s, 424.1s FetchContent configure) | +18.3 GiB | 0 / 41 |
| 16 | 1 | 16 | 1022.6s compile (RUN total 1331.6s, 297.2s FetchContent configure) | +37.2 GiB | 0 / 41 |
| 32 | 2 | 16 | 1020.2s compile (RUN total 1040.6s, 8.3s FetchContent configure) | +37.3 GiB | 0 / 41 |

Decision: default to `MAX_JOBS=16`, `NVCC_THREADS=1` (`num_jobs=16`,
matching the 16 host CPUs). It compiles ~23% faster than the old
`(16,2)` (8 Ninja jobs) and ties `(32,2)` within noise while avoiding nvcc's
per-file `--threads=2` oversubscription. Peak host RAM rises from ~18 GiB to
~37 GiB, which fits the 62 GiB host (override `NVCC_THREADS=2`/lower
`MAX_JOBS` on memory-constrained hosts). FetchContent configure times in the
table varied only because the triton/cutlass git fetch is network-bound
(cold deps ~424s, warm deps ~8s); compile time is measured from the first
ninja object to `[44/44]` to isolate parallelism.

Stage-overlap complexity (e.g. runtime dependency preparation in parallel
with `csrc-build`) was not added: dependencies now come from the pinned base
images, and the remaining application chain (`csrc-build` → `wheel` →
`runtime`) is mostly one compile step plus small serial wheel/install steps.
Duplicate torch downloads are avoided by building base images sequentially
with a shared pip cache.

### Incremental rebuilds (final recipe)

Measured after the base/precompiled work on the final recipe with the
persistent ccache warm (same methodology as #4: temp edit, rebuild, revert).
Baseline #4: no-op 0.95s, Python-only 31.5s, non-CUDA C++-only 1m27.6s.

| Change | Command | Wall time | Evidence |
|---|---|---|---|
| No-op rebuild | `docker/scripts/build_pascal.sh --source` (or `bake pascal`) with no source change | 1.01s (bake, warm benchmark cache id: 1.14s) | all stages CACHED / no compile, export 0.1s |
| Python-only temp edit + revert | edit a non-native Python file under `vllm/`, rebuild, revert | 34.4s | `csrc-build` CACHED, only `wheel` (16.0s), runtime install (5.0s), export (11.6s) |
| Non-CUDA C++ temp edit + revert | edit a `.cpp` under `csrc/`, rebuild, revert | 58.7s | ccache 40 hits / 1 miss for the 41 objects, `csrc-build` RUN 22.6s, link + wheel/runtime layers |

All three are within the #4 bounds (no-op <=2s, Python-only <=60s, non-CUDA
C++-only <=2min; baselines 0.95s / 31.5s / 1m27.6s). The Python-only edit was
appended to `vllm/renderers/hf.py` (not copied into `csrc-build`); the C++
edit added a temporary symbol to `csrc/cumem_allocator.cpp` so ccache missed
only that object (cumulative stats showed 81 hits / 42 misses / 123 calls =
40 new hits + 1 new miss for this run) and linked the extension. Both edits
were reverted and the final clean-tree image was rebuilt with
`docker build -f docker/Dockerfile.pascal -t vllm-pascal:5-sm61 .`
(succeeded, 36.4s) and `docker/scripts/build_pascal.sh --source` (cached,
1.01s). The warm ccache mount used for the incremental timing contained the
final `(16,1)` objects (from the cold benchmark); the persistent default
`vllm-pascal-ccache` mount was warmed with the same objects before the final
plain `docker build`, so a normal user's second build gets the same hits.
Note that changing `NVCC_THREADS` changes nvcc's `--threads` flag and thus
invalidates CUDA ccache entries on the first build after the default change.

## QA notes

The QA notes below were collected during #4/#5 on the previous
`sha256-27e06c61df1a89ae` (cu129) base tag. The #12 cu126 base/final-image
rebuild and real `sm_61` validation are recorded in the #12 note at the end of
this section.

- `docker build -f docker/Dockerfile.pascal -t vllm-pascal:5-sm61 .` succeeds
  (clean tree; 36.4s with warm cache, 21m17s cold as measured above);
  `docker/scripts/build_pascal.sh` auto-selected the precompiled path (34.6s)
  and `--source` succeeded from cache (1.01s).
- Smoke on `hiphop` with `--gpus all` and explicit
  `attention_backend="TRITON_ATTN"` answered "Hello! How can I assist you
  today?" for `Qwen/Qwen2.5-0.5B-Instruct` (log shows
  `Using AttentionBackendEnum.TRITON_ATTN backend`).
- `cuobjdump` on the final image's `_C.abi3.so` showed 31 `sm_61` cubins and
  31 PTX entries (compute_61 codegen; PTX `.target sm_61`); `_moe_C.abi3.so`
  showed 6 `sm_61` cubins and 6 PTX entries; `cumem_allocator.abi3.so` has no
  device code. No other SM architecture was present. The build log's only
  codegen flags were `sm_61`/`compute_61`.
- Build log shows `Pascal CUDA architectures detected (6.1+PTX); skipping
  FlashMLA, QuTLASS, and vllm-flash-attn external projects. Pascal builds use
  Triton/Torch fallbacks instead.` No FlashMLA/FA2/FA3/FA4 extension `.so`
  files are built/installed; no `deep_gemm`/`deep_ep` distributions, no
  `*.cubin`/`*.fatbin` files, and no `/root/.cache` FlashInfer JIT artifacts
  exist in the default image (the `flashinfer-python` Python package is the
  repo-pinned dependency; its cubin/jit-cache layers are not installed).
- Default image has no pytest (`import pytest` fails; `pip show pytest` not
  found); the optional `--target test` image built in 60.6s and passed
  `tests/test_logger.py tests/v1/logits_processors/test_no_repeat_ngram.py`
  (25 passed in 16.41s) with `--gpus all`.
- Residual risk: no real `sm_61` hardware on `hiphop`; validation is via
  `compute_61` PTX JIT on Ada. P40/P104 validation remains pending.

### #12 cu126 torch stack rebuild and real `sm_61` validation

Issue #12 switched the PyTorch wheels from cu129 to cu126 and rebuilt the
`sha256-39ad81479a7374f5` base images and the native key
`sha256-4e0c48917aa8f454` on `frankenrig` (8x P104-100, CC 6.1, 4 CPUs) from
commit `bf7289df1`. The build used host-local cache-mount seeds (pip, ccache,
FetchContent deps); the committed recipe itself is unchanged. Selected build
evidence:

- `base_images.py check` passes for
  `sha256-39ad81479a7374f5`; `precompiled_wheel.py verify` passes for
  `sha256-4e0c48917aa8f454`; `docker buildx bake -f docker/docker-bake.hcl
  --print` resolves all targets/tags and the precompiled target's
  `PRECOMPILED_EXTENSION_IMAGE` / `PRECOMPILED_WHEEL_KEY` to the new key;
  Dockerfile defaults, `docker/versions.json`, and bake `BASE_TAG` agree
  (`CUDA_VERSION=12.9.1`, `TORCH_VERSION=2.10.0`,
  `TORCHVISION_VERSION=0.25.0`, `TORCHAUDIO_VERSION=2.10.0`,
  `TORCH_CUDA_ARCH_LIST=6.1+PTX`, `MAX_JOBS=16`, `NVCC_THREADS=1`).
- The extension artifact was built and verified from the seeded ccache
  (`182/252` ccache hits in the `csrc-build` layer, 47s; build log shows
  `-gencode;arch=compute_61,code=sm_61;-gencode;arch=compute_61,code=compute_61`
  and `Pascal CUDA architectures detected (6.1+PTX); skipping FlashMLA,
  QuTLASS, and vllm-flash-attn external projects.`).
- `docker/scripts/build_pascal.sh` auto-selected the precompiled path and
  built `vllm-pascal:5-sm61`; `--test` built `vllm-pascal:5-sm61-test`.
  A temp Python-only edit + rebuild showed `[csrc-build 8/8] CACHED` (only
  `wheel`/`runtime` rebuilt), so the Python-only skip path still holds.
- PyTorch CUDA check on P104 (`sm_61`): `torch 2.10.0+cu126`, CUDA
  `12.6`, `arch_list` includes `sm_50`/`sm_60`; `torch.ones(8,
  device="cuda") + 1`, fp16 matmul and softmax all succeed on `(6, 1)`
  (no `no kernel image`).
- vLLM serve with the default backend auto-selected `CUDA_PAGED_ATTN`
  (log: `Using CUDA_PAGED_ATTN attention backend out of potential backends:
  ['CUDA_PAGED_ATTN', 'TRITON_ATTN']`), with `--dtype half --enforce-eager
  --max-model-len 8192 --max-num-batched-tokens 512 --enable-prefix-caching
  --enable-chunked-prefill --enable-prompt-tokens-details`:
    - `Qwen2.5-0.5B-Instruct` (head64): baseline HTTP 200; 1510-token chunked
      prefill HTTP 200; exact-repeat/shared-prefix cached tokens `1504`/`1488`;
      4-way concurrent shared-prefix batch all HTTP 200/non-empty.
    - `Qwen2.5-3B-Instruct` (head128): same scenarios all HTTP 200 with cached
      tokens `1504`/`1488` and 4-way concurrency; on the 8 GB P104 it needed
      `--gpu-memory-utilization 0.95` to leave KV-cache memory after the 5.79
      GiB model load. No `no kernel image`, `OutOfResources`, `CUDA error`, or
      `Traceback` appeared in server logs.
- `vllm-pascal:5-sm61-test` passed `tests/test_logger.py
  tests/v1/logits_processors/test_no_repeat_ngram.py` (25 passed in 22.26s
  with `--gpus all`).
- Residual caveats for #12: the rebuilt cu126 image was validated on real
  `sm_61` (P104-100); the Ada/`hiphop` `6.1+PTX` smoke was not re-run on the
  new image (the #4/#5 Ada smoke above used the previous cu129 image), and a
  native `sm_61` SASS/PTX `cuobjdump` audit of the rebuilt artifact was not
  repeated.

### #2 sm_61 256K long-context attention and 256K serving validation

Issue #2 was filed against the old V0 image; at `main` `f639b496e` (V1 engine
only) the remaining blockers were a pre-Volta `torch.compile` failure at TP > 1
and the quadratic-memory torch SDPA prefix-prefill fallback. Branch
`2-sm61-256k-context` (code commits `176e0d040`, `736ba6f39`, `553ffa3f0`,
plus docs commits starting at `45a70869f`; not merged at time of writing)
fixes both and was validated on `frankenrig` (8x P104-100 8 GB, CC 6.1)
with branch images
`vllm-pascal:2-sm61-256k` / `vllm-pascal:2-sm61-256k-test` built from code
commit `553ffa3f0`. The default `vllm-pascal:5-sm61` tag was not modified.

Code changes:

- `vllm/platforms/cuda.py`: `CudaPlatformBase._supports_inductor()` returns
  false below CC 7.0; `simple_compile_backend` and `get_compile_backend()` now
  return `eager` instead of `inductor`. This fixes `GPUTooOldForTriton` from
  standalone `@torch.compile` helpers (e.g. `get_masked_input_and_mask` at
  TP > 1, even with `--enforce-eager`); new test
  `tests/platforms/test_pascal_compile_backend.py`.
- `vllm/v1/attention/ops/prefix_prefill.py`: Pascal `context_attention_fwd`
  routes to the sm_61-tiled Triton `_fwd_kernel` when the 48 KiB shared-memory
  tile fits (Qwen3-4B head 128 fp16: `BLOCK_M=64`, `BLOCK_N=32`,
  `BLOCK_SIZE=32`, shared 49,152 B); Pascal non-alibi launches use
  `num_warps=8` (vs 4 elsewhere) to avoid register spills.
  `_run_torch_sdpa_prefix_prefill` is now a bounded fallback: query tiles of
  64, key tiles capped by a 64 MiB fp32 logits budget, online softmax, and a
  per-tile gather of only touched KV-cache blocks. The #11
  fp8/block-pointer/alibi/sinks/head>256 guards remain.
- `vllm/v1/attention/ops/chunked_prefill_paged_decode.py`: Pascal uses the
  existing custom CUDA `ops.paged_attention_v1/v2` (pure decode) or Triton
  `kernel_paged_attention_2d` (mixed batches, 16,384 B shared for Qwen3)
  instead of the full-cache SDPA fallback; `_run_torch_paged_decode_fallback`
  tiles the key scan with online softmax and gathers only touched blocks.
- New `tests/v1/attention/test_pascal_long_context_attention.py` covers the
  Pascal routing, bounded tiling, dense-reference correctness and #11 guards.

Validation on `frankenrig` (final branch image, version
`0.1.dev14622+g553ffa3f0.d20261231`), invocation `--dtype half --max-model-len
262144 --gpu-memory-utilization 0.95 --tensor-parallel-size 8 --enforce-eager
--load-format dummy`:

- Startup: default `CUDA_PAGED_ATTN`; `Available KV cache memory: 5.1 GiB`;
  KV cache **297,008 tokens** / 18,563 blocks; `Maximum concurrency for
  262,144 tokens per request: 1.13x`; `/health` 200; `/v1/models`
  `max_model_len: 262144`.
- Long-context `/v1/completions` (unique prompts, `max_tokens=4`, peak sampled
  across all 8 GPUs): 16,010 tokens 75.3 s; 32,010 127.4 s; 64,010 356.6 s;
  128,011 1,116.3 s; 261,011 3,977.7 s (~66.3 min). All HTTP 200, GPU peak
  flat at 8,085 MiB, server healthy, 0 error lines.
- Short-prompt/prefix-cache regression on the same 256K config: baseline
  5-token prompt 200 (3.46 s); 4,007-token chunked prompt 200 (33.89 s);
  exact repeat 200 in 1.37 s with `cached_tokens: 4000`; 3-way concurrent
  shared-prefix requests all 200 with `cached_tokens: 3008` on the reuse ones;
  0 error lines.
- `--attention-backend TRITON_ATTN` on the same 256K config: healthy startup,
  all 8 workers on `TRITON_ATTN`, KV 297,008 tokens / 1.13x; 4,007-token
  prompt HTTP 200 in 21.6 s; 0 error lines.
- Tests: `vllm-pascal:2-sm61-256k-test` passed
  `tests/v1/attention/test_pascal_long_context_attention.py
  tests/v1/attention/test_pascal_sm61_guards.py
  tests/platforms/test_pascal_compile_backend.py` -> **46 passed in 28.32 s**.
- Hardware numerical suite at `553ffa3f0` on P104: **12/12 PASS** against a
  dense fp32 reference (max_abs_diff 5.7e-6 .. 1.7e-4, tol 0.05), covering
  plain/extend/batch/sliding/alibi Triton prefill, chunked prefill + Triton
  paged-2d decode, custom CUDA paged v1/v2 decode, and bounded torch
  prefix/decode fallbacks; fallback peak memory flat (32.99 MiB at seq 4096
  vs 36.53 MiB at seq 32768).

Evidence on `frankenrig` under `/home/george/vllm-pascal-2/`:
`phase2-e2e-results.txt`, `phase2-e2e_<N>.out`, `phase2-e2e-server.log`,
`phase2-regression-short-results.txt`, `phase2-regression-short-server.log`,
`phase2-regression-triton-server.log`, `phase2-hw-validate-4.log`,
`phase2-final-pytest.log`, `phase2-final-build-runtime-2.log`,
`phase2-final-build-test-2.log`; phase-1/2 probes, scripts and logs are in the
same directory.

Caveats: long-context prefill is memory-bounded and correct on 8x P104-100 but
slow (4K ~34 s, 128K ~18.6 min, 261K ~66.3 min); further speed tuning is
separate work. Validation used `--load-format dummy` with only the model
config/tokenizer downloaded, so it verifies startup/memory/throughput/prefix
caching, not real-weight output quality. The branch was not merged at the time
of writing.
