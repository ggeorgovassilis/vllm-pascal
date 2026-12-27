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
#   * Native extensions are built in an isolated `csrc-build` stage that only
#     sees the native/build-system inputs (CMakeLists.txt, cmake/, csrc/,
#     setup.py). ccache and BuildKit cache mounts (ccache, pip, FetchContent
#     deps) make rebuilds incremental; Python-only changes never re-enter this
#     stage.
#   * The final wheel is assembled in `wheel` from the precompiled extension
#     wheel produced by `csrc-build` (the fork's existing VLLM_USE_PRECOMPILED
#     path) plus the full Python tree, and installed into the runtime venv.
#   * `test` is an optional target (`--target test`) that adds test
#     dependencies. The default/runtime image contains no pytest/test extras.
#
# Build (from repository root):
#   docker build -f docker/Dockerfile.pascal -t vllm-pascal:4-sm61 .
#
# Optional test image:
#   docker build -f docker/Dockerfile.pascal --target test -t vllm-pascal:4-sm61-test .
#
# Run:
#   docker run --gpus all --rm vllm-pascal:4-sm61 vllm --version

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
ARG NVCC_THREADS=2

#################### DEPENDENCIES (SHARED BASE) ####################
# Slow-changing layers live here and are shared by all build stages: system
# packages, venv, pinned PyTorch stack and runtime requirements. Keep this
# section stable so dependency layers stay cached.
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build

ARG PYTHON_VERSION
ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCHAUDIO_VERSION

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# nvcc 12.9 accepts the Ubuntu 24.04 default GCC, but keep gcc-12 to match the
# toolchain validated by the P40 recipe. libibverbs-dev/libnuma-dev are needed
# to build and load the vLLM extensions.
RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        gcc-12 \
        g++-12 \
        git \
        libibverbs-dev \
        libnuma-dev \
        python${PYTHON_VERSION} \
        python${PYTHON_VERSION}-dev \
        python${PYTHON_VERSION}-venv \
    && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv
RUN python${PYTHON_VERSION} -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

RUN pip install --no-cache-dir --upgrade pip "setuptools>=77,<81.0.0" wheel

WORKDIR /workspace/vllm-pascal

COPY requirements/build.txt requirements/build.txt
COPY requirements/common.txt requirements/common.txt
COPY requirements/cuda.txt requirements/cuda.txt
COPY pyproject.toml pyproject.toml

# Install the pinned PyTorch stack from the CUDA 12.9 wheel index. The torch
# version (2.10.0+cu129) satisfies the repo's `torch==2.10.0` pin.
RUN pip install --no-cache-dir \
        torch==${TORCH_VERSION} \
        torchvision==${TORCHVISION_VERSION} \
        torchaudio==${TORCHAUDIO_VERSION} \
        --index-url https://download.pytorch.org/whl/cu129

# Build and runtime Python dependencies (torch is already satisfied above).
# This includes flashinfer-python from the repo pins, but NOT the FlashInfer
# cubin/jit-cache image layers installed by upstream (unused on Pascal).
RUN pip install --no-cache-dir \
        -r requirements/build.txt \
        -r requirements/cuda.txt \
        --extra-index-url https://download.pytorch.org/whl/cu129

#################### NATIVE EXTENSION BUILD ####################
FROM build AS csrc-build

ARG TORCH_CUDA_ARCH_LIST
ARG MAX_JOBS
ARG NVCC_THREADS

# ccache is only needed while building. setup.py detects it on PATH and wires
# it in as CMAKE_{C,CXX,CUDA}_COMPILER_LAUNCHER, so unchanged C/C++/CUDA
# objects (including all CUDA kernels) are restored from the persistent cache
# mount instead of being recompiled when only some sources changed.
RUN apt-get update -y \
    && apt-get install -y --no-install-recommends ccache \
    && rm -rf /var/lib/apt/lists/*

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
RUN --mount=type=cache,id=vllm-pascal-ccache,target=/root/.cache/ccache \
    --mount=type=cache,id=vllm-pascal-pip,target=/root/.cache/pip \
    --mount=type=cache,id=vllm-pascal-deps,target=/workspace/vllm-pascal/.deps \
    python -m pip wheel -v --no-deps --no-build-isolation --wheel-dir /tmp/csrc-dist . \
    && rm -rf build vllm.egg-info \
    && ls -lh /tmp/csrc-dist \
    && ccache --show-stats

#################### PYTHON WHEEL (PRECOMPILED EXTENSIONS) ####################
# Full source tree + already-built extension wheel. No compilation happens
# here: setup.py's VLLM_USE_PRECOMPILED path extracts the extension .so files
# and the generated triton_kernels Python files from the wheel built above.
# Python-only source changes only invalidate this stage (and later ones).
FROM build AS wheel

ARG TORCH_CUDA_ARCH_LIST

ENV CC=/usr/bin/gcc-12 \
    CXX=/usr/bin/g++-12 \
    CMAKE_ARGS="-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12" \
    VLLM_TARGET_DEVICE=cuda \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    VLLM_DOCKER_BUILD_CONTEXT=1 \
    VLLM_SKIP_PRECOMPILED_VERSION_SUFFIX=1

COPY --from=csrc-build /tmp/csrc-dist /precompiled-wheels
COPY . .

RUN --mount=type=cache,id=vllm-pascal-pip,target=/root/.cache/pip \
    VLLM_PRECOMPILED_WHEEL_LOCATION="$(ls /precompiled-wheels/*.whl | head -n 1)" \
    python -m pip wheel -v --no-deps --no-build-isolation --wheel-dir /tmp/vllm-dist . \
    && rm -rf build .deps vllm.egg-info \
    && ls -lh /tmp/vllm-dist

#################### RUNTIME IMAGE ####################
FROM nvidia/cuda:${CUDA_VERSION}-base-ubuntu24.04 AS runtime

ARG PYTHON_VERSION

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# Minimal runtime: Python for the venv, plus the shared libraries the vLLM
# extensions load at runtime. CUDA runtime libraries come from the base image
# and the PyTorch wheels in /opt/venv.
# gcc/g++ and Python headers are required at runtime: Triton compiles its CUDA
# driver shim (and torch.compile/Inductor C++ code) with the host compiler.
RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
        gcc-12 \
        g++-12 \
        libgomp1 \
        libibverbs1 \
        libnuma1 \
        python${PYTHON_VERSION} \
        python${PYTHON_VERSION}-dev \
        python${PYTHON_VERSION}-venv \
    && rm -rf /var/lib/apt/lists/*

# Copy only the slow-changing dependency venv from `build` (cached across
# source changes), then install the vLLM wheel in a separate small layer. A
# Python-only source change therefore rebuilds only the small install layer,
# not the multi-GB dependency layer.
COPY --from=build /opt/venv /opt/venv
COPY --from=wheel /tmp/vllm-dist /wheels
RUN /opt/venv/bin/python -m pip install --no-cache-dir --no-deps /wheels/vllm-*.whl \
    && rm -rf /wheels

ENV PATH=/opt/venv/bin:$PATH \
    VIRTUAL_ENV=/opt/venv \
    CC=/usr/bin/gcc-12 \
    CXX=/usr/bin/g++-12 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn

WORKDIR /workspace

CMD ["bash"]

#################### TEST TARGET (OPTIONAL) ####################
# Only built with `--target test`. The default/runtime image above contains no
# pytest or test extras. Test requirements are installed before the tests are
# copied so editing tests does not reinstall dependencies.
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

#################### DEFAULT TARGET ####################
# Keep this as the last stage so a plain `docker build -f docker/Dockerfile.pascal .`
# (without --target) produces the runtime image, not the optional test image.
FROM runtime AS default
