# docker-bake.hcl - Docker build configuration for the vLLM Pascal fork
#
# The supported recipe is docker/Dockerfile.pascal (docker/Dockerfile is a
# symlink to it). Builds target Pascal sm_61 only, with compute_61 PTX embedded
# so the driver can JIT the cubin on newer GPUs (e.g. the Ada RTX 4060 test
# host) without adding native Ada codegen.
#
# Dependency layers live in pinned base images built from
# docker/Dockerfile.pascal-base and referenced by hash tag (BASE_TAG, derived
# by docker/scripts/base_images.py). The application recipe consumes them via
# BUILD_BASE_IMAGE / RUNTIME_BASE_IMAGE; if the bases are not present locally
# they are pulled from IMAGE_REGISTRY (ghcr.io default).
#
# Usage (from the repository root):
#   docker buildx bake -f docker/docker-bake.hcl --print          # Show resolved config
#   python3 docker/scripts/base_images.py build                   # Build/tag bases locally
#   docker buildx bake -f docker/docker-bake.hcl bases            # Same via bake
#   docker buildx bake -f docker/docker-bake.hcl bases-push       # Build + push bases (not run locally)
#   docker buildx bake -f docker/docker-bake.hcl pascal           # Runtime image (source compile)
#   docker buildx bake -f docker/docker-bake.hcl test             # Optional test image
#   NATIVE_KEY=$(python3 docker/scripts/precompiled_wheel.py key) \
#     docker buildx bake -f docker/docker-bake.hcl pascal-precompiled
#   docker/scripts/build_pascal.sh                                # Auto: precompiled if built, else source
#
# Reference: https://docs.docker.com/build/bake/reference/

# Build configuration

variable "IMAGE_REGISTRY" {
  default = "ghcr.io/ggeorgovassilis"
}

# Hash-derived tag of the pinned base images (see docker/scripts/base_images.py).
variable "BASE_TAG" {
  default = "sha256-39ad81479a7374f5"
}

variable "MAX_JOBS" {
  default = 16
}

variable "NVCC_THREADS" {
  default = 1
}

variable "TORCH_CUDA_ARCH_LIST" {
  default = "6.1+PTX"
}

# BuildKit cache-mount ids (override for cold-build measurements without
# touching the persistent incremental ccache/deps caches).
variable "CCACHE_CACHE_ID" {
  default = "vllm-pascal-ccache"
}

variable "DEPS_CACHE_ID" {
  default = "vllm-pascal-deps"
}

# Native-input key of the precompiled extension wheel
# (python3 docker/scripts/precompiled_wheel.py key). Required by the
# *-precompiled targets only.
variable "NATIVE_KEY" {
  default = ""
}

variable "COMMIT" {
  default = ""
}

# Release version stamped into the vllm wheel by setuptools-scm (passed to the
# application targets via _common). Empty keeps the git-derived local version.
variable "SETUPTOOLS_SCM_PRETEND_VERSION" {
  default = ""
}

# Groups

group "default" {
  targets = ["pascal"]
}

group "bases" {
  targets = ["pascal-build-base", "pascal-runtime-base"]
}

group "bases-push" {
  targets = ["pascal-build-base-push", "pascal-runtime-base-push"]
}

# Base targets

target "_base_labels" {
  labels = {
    "org.opencontainers.image.source"      = "https://github.com/ggeorgovassilis/vllm-pascal"
    "org.opencontainers.image.vendor"      = "vLLM Pascal fork"
    "org.opencontainers.image.licenses"    = "Apache-2.0"
    "org.opencontainers.image.revision"    = COMMIT
  }
}

target "pascal-build-base" {
  inherits   = ["_base_labels"]
  dockerfile = "docker/Dockerfile.pascal-base"
  context    = "."
  target     = "build-base"
  tags       = ["${IMAGE_REGISTRY}/vllm-pascal-build-base:${BASE_TAG}"]
  output     = ["type=docker"]
}

target "pascal-runtime-base" {
  inherits   = ["_base_labels"]
  dockerfile = "docker/Dockerfile.pascal-base"
  context    = "."
  target     = "runtime-base"
  tags       = ["${IMAGE_REGISTRY}/vllm-pascal-runtime-base:${BASE_TAG}"]
  output     = ["type=docker"]
}

target "pascal-build-base-push" {
  inherits = ["pascal-build-base"]
  output   = ["type=registry"]
}

target "pascal-runtime-base-push" {
  inherits = ["pascal-runtime-base"]
  output   = ["type=registry"]
}

target "_common" {
  dockerfile = "docker/Dockerfile.pascal"
  context    = "."
  args = {
    MAX_JOBS                       = MAX_JOBS
    NVCC_THREADS                   = NVCC_THREADS
    TORCH_CUDA_ARCH_LIST           = TORCH_CUDA_ARCH_LIST
    BUILD_BASE_IMAGE               = "${IMAGE_REGISTRY}/vllm-pascal-build-base:${BASE_TAG}"
    RUNTIME_BASE_IMAGE             = "${IMAGE_REGISTRY}/vllm-pascal-runtime-base:${BASE_TAG}"
    CCACHE_CACHE_ID                = CCACHE_CACHE_ID
    DEPS_CACHE_ID                  = DEPS_CACHE_ID
    SETUPTOOLS_SCM_PRETEND_VERSION = SETUPTOOLS_SCM_PRETEND_VERSION
  }
}

target "_labels" {
  labels = {
    "org.opencontainers.image.source"      = "https://github.com/ggeorgovassilis/vllm-pascal"
    "org.opencontainers.image.vendor"      = "vLLM Pascal fork"
    "org.opencontainers.image.title"       = "vLLM (Pascal sm_61)"
    "org.opencontainers.image.description" = "vLLM Pascal fork: high-throughput LLM inference on sm_61 GPUs"
    "org.opencontainers.image.licenses"    = "Apache-2.0"
    "org.opencontainers.image.revision"    = COMMIT
  }
  annotations = [
    "index,manifest:org.opencontainers.image.revision=${COMMIT}",
  ]
}

# Build targets

target "pascal" {
  inherits = ["_common", "_labels"]
  target   = "runtime"
  tags     = ["vllm-pascal:5-sm61"]
  output   = ["type=docker"]
}

target "test" {
  inherits = ["_common", "_labels"]
  target   = "test"
  tags     = ["vllm-pascal:5-sm61-test"]
  output   = ["type=docker"]
}

target "pascal-precompiled" {
  inherits = ["_common", "_labels"]
  target   = "runtime-precompiled"
  tags     = ["vllm-pascal:5-sm61"]
  output   = ["type=docker"]
  args = {
    PRECOMPILED_EXTENSION_IMAGE = "${IMAGE_REGISTRY}/vllm-pascal-extension:${NATIVE_KEY}"
    PRECOMPILED_WHEEL_KEY       = NATIVE_KEY
  }
}

target "test-precompiled" {
  inherits = ["_common", "_labels"]
  target   = "test-precompiled"
  tags     = ["vllm-pascal:5-sm61-test"]
  output   = ["type=docker"]
  args = {
    PRECOMPILED_EXTENSION_IMAGE = "${IMAGE_REGISTRY}/vllm-pascal-extension:${NATIVE_KEY}"
    PRECOMPILED_WHEEL_KEY       = NATIVE_KEY
  }
}
