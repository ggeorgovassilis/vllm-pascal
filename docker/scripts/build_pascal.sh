#!/usr/bin/env bash
# Single obvious build entry point for the Pascal runtime/test image.
#
# Uses the precompiled native-extension artifact when one exists locally for
# the current native-input key; otherwise falls back to compiling csrc-build
# from source. Both paths inherit the pinned base images.
#
# Usage (from anywhere; run with repo root as cwd or any cwd):
#   docker/scripts/build_pascal.sh                 # auto-select, runtime image
#   docker/scripts/build_pascal.sh --test          # optional slim test image
#   docker/scripts/build_pascal.sh --source        # force source compile
#   docker/scripts/build_pascal.sh --precompiled   # require precompiled artifact
#   docker/scripts/build_pascal.sh --precompiled --pull  # allow pulling from registry
#
# Environment:
#   IMAGE_REGISTRY  registry namespace (default ghcr.io/ggeorgovassilis)
#
# Precompiled artifact preparation (do this once per native input change):
#   python3 docker/scripts/precompiled_wheel.py build
# Base images (once per pin/requirements change):
#   python3 docker/scripts/base_images.py build

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

usage() {
  sed -n '2,28p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

MODE="auto"
TEST=0
PULL=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --source) MODE="source" ;;
    --precompiled) MODE="precompiled" ;;
    --test) TEST=1 ;;
    --pull) PULL=1 ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

REGISTRY="${IMAGE_REGISTRY:-ghcr.io/ggeorgovassilis}"
KEY="$(python3 "${SCRIPT_DIR}/precompiled_wheel.py" key)"
ARTIFACT_IMAGE="${REGISTRY}/vllm-pascal-extension:${KEY}"

if [ "${MODE}" = "auto" ]; then
  if docker image inspect "${ARTIFACT_IMAGE}" >/dev/null 2>&1; then
    MODE="precompiled"
    echo "build_pascal: using precompiled extension artifact ${ARTIFACT_IMAGE}"
  else
    MODE="source"
    echo "build_pascal: no local precompiled artifact ${ARTIFACT_IMAGE}; compiling csrc-build from source"
  fi
fi

if [ "${MODE}" = "precompiled" ]; then
  if ! docker image inspect "${ARTIFACT_IMAGE}" >/dev/null 2>&1; then
    if [ "${PULL}" = "1" ]; then
      echo "build_pascal: pulling ${ARTIFACT_IMAGE}"
      docker pull "${ARTIFACT_IMAGE}"
    else
      echo "build_pascal: precompiled artifact image ${ARTIFACT_IMAGE} is not present locally." >&2
      echo "  Build it first: python3 docker/scripts/precompiled_wheel.py build" >&2
      echo "  Or allow a registry pull: docker/scripts/build_pascal.sh --precompiled --pull" >&2
      exit 1
    fi
  fi
  export NATIVE_KEY="${KEY}"
  export IMAGE_REGISTRY="${REGISTRY}"
  if [ "${TEST}" = "1" ]; then TARGET="test-precompiled"; else TARGET="pascal-precompiled"; fi
else
  export IMAGE_REGISTRY="${REGISTRY}"
  if [ "${TEST}" = "1" ]; then TARGET="test"; else TARGET="pascal"; fi
fi

echo "build_pascal: target=${TARGET} registry=${REGISTRY} native_key=${KEY}"
cd "${REPO_ROOT}"
exec docker buildx bake -f docker/docker-bake.hcl "${TARGET}"
