# Dedicated Pascal (sm_61) build recipe for this fork.
#
# This is the supported Docker build path for this fork. `docker/Dockerfile` is
# a symlink to this file so `docker build -f docker/Dockerfile .` builds the
# same recipe. (Upstream's multi-arch docker/Dockerfile was removed: it copied
# paths this fork deleted, built Hopper/Blackwell DeepGEMM/DeepEP and FlashInfer
# cubin/jit-cache artifacts, and defaulted to 7.0-12.0 architectures.)
#
# What this recipe guarantees:
#   * TORCH_CUDA_ARCH_LIST defaults to "6.1+PTX": only sm_61 SASS is generated,
#     plus compute_61 PTX so the driver can JIT the cubin on newer GPUs (e.g.
#     the Ada RTX 4060 test host). No native Ada/Hopper/Blackwell codegen.
#   * Targeting 6.1 selects the fork's Pascal build path in setup.py
#     (_targets_pascal_cuda) and CMake (CUDA_PASCAL_ARCHS): FlashMLA, QuTLASS,
#     vllm-flash-attn and FA2/FA3/FA4 are skipped, and this recipe never builds
#     DeepGEMM/DeepEP or installs FlashInfer cubins/jit-cache.
#   * Slow-changing dependencies (CUDA toolkit, toolchain, venv, torch,
#     requirements) live in pinned base images defined by
#     docker/Dockerfile.pascal-base and consumed via BUILD_BASE_IMAGE /
#     RUNTIME_BASE_IMAGE. BUILD_BASE_IMAGE is only used by the source-compile
#     stages (csrc-build, wheel and the source runtime/test chain);
#     wheel-precompiled inherits RUNTIME_BASE_IMAGE and installs only a minimal
#     Python build frontend, so Python-only/precompiled releases never pull the
#     33 GB CUDA devel build base. The final runtime image inherits the runtime
#     base instead of copying a multi-GB /opt/venv layer, so creating it only
#     adds the small vLLM wheel layer. Base images are hash-tagged and can be
#     built locally or pulled from ghcr.io (see docker/README.md and
#     docker/scripts/base_images.py).
#   * Native extensions are built in an isolated `csrc-build` stage that only
#     sees the native/build-system inputs (CMakeLists.txt, cmake/, csrc/,
#     setup.py). ccache and BuildKit cache mounts (ccache, pip, FetchContent
#     deps) make rebuilds incremental; Python-only changes never re-enter this
#     stage.
#   * The final wheel is assembled in `wheel` from the precompiled extension
#     wheel produced by `csrc-build` (the fork's existing VLLM_USE_PRECOMPILED
#     path) plus the full Python tree, and installed into the runtime venv.
#     Alternatively, `runtime-precompiled` / `test-precompiled` consume a
#     prebuilt extension artifact (`PRECOMPILED_EXTENSION_IMAGE`, keyed by the
#     native inputs) and never enter `csrc-build`; see
#     docker/scripts/precompiled_wheel.py.
#   * `test` is an optional target (`--target test`) that adds test
#     dependencies. The default/runtime image contains no pytest/test extras.
#
# Build (from repository root):
#   # one-time / after pin or requirements changes (tags locally, no push):
#   python3 docker/scripts/base_images.py build
#   # single obvious path: uses the keyed precompiled artifact when available,
#   # otherwise compiles from source:
#   docker/scripts/build_pascal.sh
#   # or explicitly, plain Docker/bake:
#   docker build -f docker/Dockerfile.pascal -t vllm-pascal:5-sm61 .
#   docker buildx bake -f docker/docker-bake.hcl pascal
#   NATIVE_KEY=$(python3 docker/scripts/precompiled_wheel.py key) \
#     docker buildx bake -f docker/docker-bake.hcl pascal-precompiled
#
# Optional test image:
#   docker/scripts/build_pascal.sh --test
#   docker build -f docker/Dockerfile.pascal --target test -t vllm-pascal:5-sm61-test .
#
# Run:
#   docker run --gpus all --rm vllm-pascal:5-sm61 vllm --version

# Source-compile stages (csrc-build, wheel and the source runtime/test chain)
# only. The *-precompiled chain inherits RUNTIME_BASE_IMAGE and never references
# BUILD_BASE_IMAGE, so Python-only releases do not pull the large build base.
ARG BUILD_BASE_IMAGE=ghcr.io/ggeorgovassilis/vllm-pascal-build-base:sha256-39ad81479a7374f5
ARG RUNTIME_BASE_IMAGE=ghcr.io/ggeorgovassilis/vllm-pascal-runtime-base:sha256-39ad81479a7374f5
ARG PRECOMPILED_EXTENSION_IMAGE=ghcr.io/ggeorgovassilis/vllm-pascal-extension:unset
ARG CUDA_VERSION=12.9.1
ARG PYTHON_VERSION=3.12
ARG TORCH_VERSION=2.10.0
ARG TORCHVISION_VERSION=0.25.0
ARG TORCHAUDIO_VERSION=2.10.0
# Must contain 6.1: this selects the fork's Pascal build path in setup.py
# (_targets_pascal_cuda) and CMake (skip FlashMLA/QuTLASS/vllm-flash-attn).
# The +PTX suffix additionally embeds compute_61 PTX next to the sm_61 cubin so
# the NVIDIA driver can JIT the C++/CUDA extensions on newer GPUs (e.g. the Ada
# RTX 4060 on hiphop) without adding a native Ada architecture to the build.
# PTX is harmless on the P40/P104 (sm_61 cubin is still used there).
ARG TORCH_CUDA_ARCH_LIST=6.1+PTX
ARG MAX_JOBS=16
ARG NVCC_THREADS=1
# Release version stamped into the vllm wheel by setuptools-scm (used by the
# wheel stages below). Empty keeps the default git-derived version for local
# builds; setuptools-scm ignores an empty SETUPTOOLS_SCM_PRETEND_VERSION.
ARG SETUPTOOLS_SCM_PRETEND_VERSION=""

#################### NATIVE EXTENSION BUILD ####################
# Inherits the pinned build base (CUDA devel, gcc-12, ccache, venv, torch and
# build/runtime requirements). Only the native/build-system inputs are copied,
# so Python/docs/test changes never invalidate this stage's compile cache.
FROM ${BUILD_BASE_IMAGE} AS csrc-build

ARG TORCH_CUDA_ARCH_LIST
ARG MAX_JOBS
ARG NVCC_THREADS
# Cache-mount ids are overridable so cold-build benchmarks can use a throwaway
# ccache/deps cache without touching the persistent incremental cache.
ARG CCACHE_CACHE_ID=vllm-pascal-ccache
ARG DEPS_CACHE_ID=vllm-pascal-deps

WORKDIR /workspace/vllm-pascal

ENV CC=/usr/bin/gcc-12 \
    CXX=/usr/bin/g++-12 \
    CMAKE_ARGS="-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12" \
    VLLM_TARGET_DEVICE=cuda \
    CMAKE_BUILD_TYPE=Release \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    MAX_JOBS=${MAX_JOBS} \
    NVCC_THREADS=${NVCC_THREADS} \
    CCACHE_DIR=/root/.cache/ccache \
    CCACHE_COMPRESS=1 \
    CCACHE_COMPRESSLEVEL=6 \
    CCACHE_MAXSIZE=4G \
    CCACHE_SLOPPINESS=pch_defines,time_macros \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+csrc.build

# Copy ONLY the native/build-system inputs. Changes under vllm/ (other than
# envs.py/__init__.py needed by setup.py), tests/ or docs must not invalidate
# this layer. `setup.py` loads vllm/envs.py; `vllm/__init__.py` is part of the
# minimal package tree for the extension wheel.
COPY setup.py CMakeLists.txt README.md LICENSE ./
COPY cmake cmake/
COPY csrc csrc/
COPY vllm/envs.py vllm/envs.py
COPY vllm/__init__.py vllm/__init__.py

# Build the extension wheel. -v keeps the CMake output (architecture list and
# the Pascal skip message) in the Docker build log. The cache mounts are
# BuildKit-managed, persistent across builds, and never part of the image
# layer, so object files are reused without bloating the image.
RUN --mount=type=cache,id=${CCACHE_CACHE_ID},target=/root/.cache/ccache \
    --mount=type=cache,id=vllm-pascal-pip,target=/root/.cache/pip \
    --mount=type=cache,id=${DEPS_CACHE_ID},target=/workspace/vllm-pascal/.deps \
    python -m pip wheel -v --no-deps --no-build-isolation --wheel-dir /tmp/csrc-dist . \
    && rm -rf build vllm.egg-info \
    && ls -lh /tmp/csrc-dist \
    && ccache --show-stats

# Small export-only stage used by docker/scripts/precompiled_wheel.py to build
# the publishable precompiled extension artifact. Requires csrc-build.
FROM scratch AS precompiled-wheel-export
COPY --from=csrc-build /tmp/csrc-dist/ /

#################### PYTHON WHEEL (SOURCE-BUILT EXTENSIONS) ####################
# Full source tree + already-built extension wheel. No compilation happens
# here: setup.py's VLLM_USE_PRECOMPILED path extracts the extension .so files
# and the generated triton_kernels Python files from the wheel built above.
# Python-only source changes only invalidate this stage (and later ones).
FROM ${BUILD_BASE_IMAGE} AS wheel

ARG TORCH_CUDA_ARCH_LIST
ARG SETUPTOOLS_SCM_PRETEND_VERSION

ENV CC=/usr/bin/gcc-12 \
    CXX=/usr/bin/g++-12 \
    CMAKE_ARGS="-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12" \
    VLLM_TARGET_DEVICE=cuda \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    VLLM_DOCKER_BUILD_CONTEXT=1 \
    VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX=1 \
    SETUPTOOLS_SCM_PRETEND_VERSION=${SETUPTOOLS_SCM_PRETEND_VERSION}

WORKDIR /workspace/vllm-pascal

COPY --from=csrc-build /tmp/csrc-dist /precompiled-wheels
COPY . .

RUN --mount=type=cache,id=vllm-pascal-pip,target=/root/.cache/pip \
    VLLM_PRECOMPILED_WHEEL_LOCATION="$(ls /precompiled-wheels/*.whl | head -n 1)" \
    python -m pip wheel -v --no-deps --no-build-isolation --wheel-dir /tmp/vllm-dist . \
    && rm -rf build .deps vllm.egg-info \
    && ls -lh /tmp/vllm-dist

#################### PYTHON WHEEL (PREBUILT EXTENSION ARTIFACT) ####################
# Consumes a precompiled extension artifact image keyed by the native inputs
# (docker/scripts/precompiled_wheel.py). Unlike the source chain above this
# stage does NOT reference csrc-build, so native compilation is skipped
# entirely. The image is usually local (`--load` by the build script) or can
# be pulled from ghcr.io with PRECOMPILED_EXTENSION_IMAGE=<repo>:<native-key>.
FROM ${PRECOMPILED_EXTENSION_IMAGE} AS precompiled-extension

# Inherits the pinned runtime base (Python 3.12 venv, torch, CUDA runtime) and
# does NOT reference BUILD_BASE_IMAGE: this stage only assembles the full Python
# wheel from the precompiled extension artifact, so no CUDA devel toolkit or
# native compiler is needed.
FROM ${RUNTIME_BASE_IMAGE} AS wheel-precompiled

ARG TORCH_CUDA_ARCH_LIST
ARG PRECOMPILED_WHEEL_KEY=""
ARG SETUPTOOLS_SCM_PRETEND_VERSION

ENV CC=/usr/bin/gcc-12 \
    CXX=/usr/bin/g++-12 \
    CMAKE_ARGS="-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12" \
    VLLM_TARGET_DEVICE=cuda \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    VLLM_DOCKER_BUILD_CONTEXT=1 \
    VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX=1 \
    SETUPTOOLS_SCM_PRETEND_VERSION=${SETUPTOOLS_SCM_PRETEND_VERSION}

WORKDIR /workspace/vllm-pascal

# Install the minimal Python build frontend required by setup.py/pyproject.toml
# (setuptools, wheel, setuptools-scm and grpcio-tools for gRPC proto
# generation), matching the source `wheel` stage's build requirements so the
# generated wheel includes the same gRPC proto modules and license/notice
# metadata. grpcio-tools==1.78.0 requires protobuf<7 while runtime-base ships a
# newer protobuf, so the repo's protobuf constraint is applied explicitly for
# this build-stage install. `git` is also required: setuptools-scm's file finder
# uses it to include tracked package data (chat-template .jinja files, the gRPC
# .proto, config JSON/README files) in the wheel, matching the source `wheel`
# stage built on the build base. Keep these before the COPY lines so they are
# cached across local Python-only rebuilds.
RUN apt-get update -y \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN --mount=type=cache,id=vllm-pascal-pip,target=/root/.cache/pip \
    python -m pip install --disable-pip-version-check \
        "setuptools>=77.0.3,<81.0.0" \
        wheel \
        "setuptools-scm>=8" \
        "grpcio-tools==1.78.0" \
        "protobuf>=5.29.6,!=6.30.*,!=6.31.*,!=6.32.*,!=6.33.0.*,!=6.33.1.*,!=6.33.2.*,!=6.33.3.*,!=6.33.4.*"

COPY --from=precompiled-extension /precompiled /precompiled-wheels
COPY . .

# Verify that the artifact was built for the same native inputs as this source
# tree (manifest key must equal PRECOMPILED_WHEEL_KEY), then assemble the full
# vLLM wheel using the precompiled extension (VLLM_USE_PRECOMPILED path).
# runtime-base has no nvcc (the CUDA runtime base ships only runtime libraries),
# while setup.py's get_vllm_version() calls get_nvcc_cuda_version() unless the
# version is overridden. Derive the version once via setuptools-scm (honouring
# SETUPTOOLS_SCM_PRETEND_VERSION when set) and pass it as VLLM_VERSION_OVERRIDE
# so the version matches the source `wheel` stage without needing a CUDA
# compiler.
RUN --mount=type=cache,id=vllm-pascal-pip,target=/root/.cache/pip \
    test -n "${PRECOMPILED_WHEEL_KEY}" || { echo "error: PRECOMPILED_WHEEL_KEY build-arg is required for runtime-precompiled/test-precompiled; use docker/scripts/build_pascal.sh or pass --build-arg PRECOMPILED_WHEEL_KEY=<native-key>"; exit 1; } \
    && test -f /precompiled-wheels/manifest.json \
    && python -c 'import json,sys; m=json.load(open("/precompiled-wheels/manifest.json")); k=m["key"]; e=sys.argv[1]; print("precompiled artifact key:", k, "expected:", e); sys.exit(0 if k==e else 1)' "${PRECOMPILED_WHEEL_KEY}" \
    && test "$(ls /precompiled-wheels/*.whl | wc -l)" -eq 1 \
    && version="${SETUPTOOLS_SCM_PRETEND_VERSION:-$(python -c 'from setuptools_scm import get_version; print(get_version())')}" \
    && VLLM_VERSION_OVERRIDE="${version}" \
       VLLM_PRECOMPILED_WHEEL_LOCATION="$(ls /precompiled-wheels/*.whl | head -n 1)" \
        python -m pip wheel -v --no-deps --no-build-isolation --wheel-dir /tmp/vllm-dist . \
    && rm -rf build .deps vllm.egg-info \
    && ls -lh /tmp/vllm-dist

#################### RUNTIME IMAGE (SOURCE-BUILT EXTENSIONS) ####################
# Inherits the pinned runtime base (CUDA base + runtime libs + venv with torch
# and runtime requirements; gcc/g++/python-dev kept for Triton). Only the small
# vLLM wheel layer is added, so a cold build does not export/unpack a 10.9 GB
# /opt/venv layer.
FROM ${RUNTIME_BASE_IMAGE} AS runtime

COPY --from=wheel /tmp/vllm-dist /wheels
RUN /opt/venv/bin/python -m pip install --no-cache-dir --no-deps /wheels/vllm-*.whl \
    && rm -rf /wheels

#################### RUNTIME IMAGE (PREBUILT EXTENSION ARTIFACT) ####################
FROM ${RUNTIME_BASE_IMAGE} AS runtime-precompiled

COPY --from=wheel-precompiled /tmp/vllm-dist /wheels
RUN /opt/venv/bin/python -m pip install --no-cache-dir --no-deps /wheels/vllm-*.whl \
    && rm -rf /wheels

#################### TEST TARGET (OPTIONAL) ####################
# Only built with `--target test` / `--target test-precompiled`. The
# default/runtime images above contain no pytest or test extras. Test
# requirements are installed before the tests are copied so editing tests does
# not reinstall dependencies.
FROM runtime AS test

# Slim, pinned pytest subset for fast tests (same pins as requirements/test.txt).
# The full-suite test dependencies in requirements/test.txt (mteb, terratorch,
# torchgeo, lm-eval, ...) are intentionally NOT installed in this optional
# target; install them in an extended environment only if the whole suite is
# needed. libxcb1 keeps OpenCV imports working on headless test hosts.
RUN apt-get update -y \
    && apt-get install -y --no-install-recommends libxcb1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir \
        pytest==8.3.5 \
        tblib==3.1.0

COPY tests tests/
COPY pyproject.toml pyproject.toml

WORKDIR /workspace

CMD ["bash"]

#################### TEST TARGET (OPTIONAL, PREBUILT EXTENSION) ####################
FROM runtime-precompiled AS test-precompiled

RUN apt-get update -y \
    && apt-get install -y --no-install-recommends libxcb1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir \
        pytest==8.3.5 \
        tblib==3.1.0

COPY tests tests/
COPY pyproject.toml pyproject.toml

WORKDIR /workspace

CMD ["bash"]

#################### DEFAULT TARGET ####################
# Keep this as the last stage so a plain `docker build -f docker/Dockerfile.pascal .`
# (without --target) produces the runtime image, not the optional test image.
FROM runtime AS default
