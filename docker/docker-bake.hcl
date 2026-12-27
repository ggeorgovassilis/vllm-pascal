# docker-bake.hcl - Docker build configuration for the vLLM Pascal fork
#
# The supported recipe is docker/Dockerfile.pascal (docker/Dockerfile is a
# symlink to it). Builds target Pascal sm_61 only, with compute_61 PTX embedded
# so the driver can JIT the cubin on newer GPUs (e.g. the Ada RTX 4060 test
# host) without adding native Ada codegen.
#
# Usage (from the repository root):
#   docker buildx bake -f docker/docker-bake.hcl --print   # Show resolved config
#   docker buildx bake -f docker/docker-bake.hcl pascal    # Runtime image
#   docker buildx bake -f docker/docker-bake.hcl test      # Optional test image
#
# Reference: https://docs.docker.com/build/bake/reference/

# Build configuration

variable "MAX_JOBS" {
  default = 16
}

variable "NVCC_THREADS" {
  default = 2
}

variable "TORCH_CUDA_ARCH_LIST" {
  default = "6.1+PTX"
}

variable "COMMIT" {
  default = ""
}

# Groups

group "default" {
  targets = ["pascal"]
}

# Base targets

target "_common" {
  dockerfile = "docker/Dockerfile.pascal"
  context    = "."
  args = {
    MAX_JOBS             = MAX_JOBS
    NVCC_THREADS         = NVCC_THREADS
    TORCH_CUDA_ARCH_LIST = TORCH_CUDA_ARCH_LIST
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
  tags     = ["vllm-pascal:4-sm61"]
  output   = ["type=docker"]
}

target "test" {
  inherits = ["_common", "_labels"]
  target   = "test"
  tags     = ["vllm-pascal:4-sm61-test"]
  output   = ["type=docker"]
}
