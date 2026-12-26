# Dedicated Pascal (sm_61) image for this fork.
#
# Why this exists instead of upstream docker/Dockerfile:
#   - upstream docker/Dockerfile COPYs examples/, benchmarks/ and
#     .buildkite/check-wheel-size.py, all of which were removed from this fork;
#   - it unconditionally builds/installs DeepGEMM and DeepEP wheels for
#     Hopper/Blackwell (9.0a/10.0a);
#   - its default arch list does not include 6.1, and it installs FlashInfer
#     cubins/jit-cache that are not used on Pascal.
# This file builds only what this fork needs for a Pascal target: vLLM compiled
# with TORCH_CUDA_ARCH_LIST=6.1, the fork's Pascal external-project skip path,
# and a CUDA 12.9.1 / torch 2.10.0 Python environment matching the repo pins.
#
# Build (from the repository root):
#   docker build -f docker/Dockerfile.pascal -t vllm-pascal:1-sm61 .
#
# Run:
#   docker run --gpus all --rm vllm-pascal:1-sm61 vllm --version

ARG CUDA_VERSION=12.9.1
ARG PYTHON_VERSION=3.12
ARG TORCH_VERSION=2.10.0
ARG TORCHVISION_VERSION=0.25.0
ARG TORCHAUDIO_VERSION=2.10.0
# Must contain 6.1: this selects the fork's Pascal build path in setup.py
# (_targets_pascal_cuda) and CMake (skip FlashMLA/QuTLASS/vllm-flash-attn).
# The +PTX suffix additionally embeds compute_61 PTX next to the sm_61 cubin so
# the NVIDIA driver can JIT the C++/CUDA extension on newer GPUs (e.g. the Ada
# RTX 4060 on hiphop) without adding a native Ada architecture to the build.
# PTX is harmless on the P40 (sm_61 cubin is still used there).
ARG TORCH_CUDA_ARCH_LIST=6.1+PTX

#################### BUILD IMAGE ####################
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build

ARG PYTHON_VERSION
ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCHAUDIO_VERSION
ARG TORCH_CUDA_ARCH_LIST
ARG MAX_JOBS=16
ARG NVCC_THREADS=4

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
RUN pip install --no-cache-dir \
        -r requirements/build.txt \
        -r requirements/cuda.txt \
        --extra-index-url https://download.pytorch.org/whl/cu129

# Source tree, including .git so setuptools-scm can derive the version from HEAD.
COPY . .

ENV CC=/usr/bin/gcc-12 \
    CXX=/usr/bin/g++-12 \
    CMAKE_ARGS="-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-12" \
    VLLM_TARGET_DEVICE=cuda \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    MAX_JOBS=${MAX_JOBS} \
    NVCC_THREADS=${NVCC_THREADS}

# Build and install vLLM. `--no-build-isolation` reuses the torch/tooling
# installed above. `-v` keeps the CMake configure/build output in the Docker
# build log (including the CUDA target/architecture and Pascal skip messages);
# remove CMake scratch directories in the same layer.
RUN pip install -v --no-cache-dir . --no-build-isolation \
    && rm -rf /workspace/vllm-pascal/build /workspace/vllm-pascal/.deps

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

COPY --from=build /opt/venv /opt/venv

ENV PATH=/opt/venv/bin:$PATH \
    VIRTUAL_ENV=/opt/venv \
    CC=/usr/bin/gcc-12 \
    CXX=/usr/bin/g++-12 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn

WORKDIR /workspace

CMD ["bash"]
