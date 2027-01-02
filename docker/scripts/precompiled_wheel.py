#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build, verify and publish the precompiled Pascal native-extension wheel.

The wheel is the same extension wheel that ``csrc-build`` produces (native
extensions + generated triton_kernels Python files), consumed by
``Dockerfile.pascal`` through ``VLLM_USE_PRECOMPILED``. It is keyed by:

  * the base-image tag (CUDA/Python/torch/toolchain/requirements pins),
  * TORCH_CUDA_ARCH_LIST (default ``6.1+PTX``),
  * the native build recipe (the ``csrc-build`` stage text in
    Dockerfile.pascal, comments stripped),
  * contents of ``csrc/``, ``cmake/``, ``CMakeLists.txt``, ``setup.py``,
    ``vllm/envs.py``, ``vllm/__init__.py``.

Any change to those inputs yields a new key; the old artifact is never
silently reused. Python-only changes under ``vllm/`` (other than envs.py /
__init__.py) do not invalidate the artifact.

Artifacts are written to the local directory ``docker/precompiled/<key>/``
(wheel + manifest.json) and also loaded as a small OCI image
``<registry>/vllm-pascal-extension:<key>``. The image is what
Dockerfile.pascal's ``runtime-precompiled`` chain consumes, so the same image
can be pushed to and pulled from ghcr.io.

Usage (from anywhere; paths are resolved from the repo):

  python3 docker/scripts/precompiled_wheel.py key
  python3 docker/scripts/precompiled_wheel.py image-ref
  python3 docker/scripts/precompiled_wheel.py build [--registry REG] [--no-cache]
      [--max-jobs N] [--nvcc-threads N]
  python3 docker/scripts/precompiled_wheel.py verify
  python3 docker/scripts/precompiled_wheel.py publish [--registry REG]
      # pushes; not run locally

``build --max-jobs`` / ``--nvcc-threads`` forward ``MAX_JOBS`` /
``NVCC_THREADS`` build args to the ``precompiled-wheel-export`` target. When
omitted, the Dockerfile defaults are used unchanged.

Local cold-build consumption (after `build`):
  python3 docker/scripts/build_pascal.sh            # auto-selects precompiled
  # or explicitly:
  NATIVE_KEY=$(python3 docker/scripts/precompiled_wheel.py key) \
    docker buildx bake -f docker/docker-bake.hcl pascal-precompiled
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import base_images  # noqa: E402

REPO_ROOT = base_images.REPO_ROOT
DOCKER_DIR = REPO_ROOT / "docker"
APP_DOCKERFILE = DOCKER_DIR / "Dockerfile.pascal"
ARTIFACT_DOCKERFILE = DOCKER_DIR / "Dockerfile.precompiled-artifact"
PRECOMPILED_DIR = DOCKER_DIR / "precompiled"

NATIVE_KEY_FORMAT_VERSION = b"pascal-native-v1"
EXTENSION_ARTIFACT_NAME = "vllm-pascal-extension"

# Directories copied into csrc-build whose contents affect the extension.
NATIVE_DIRS = ["csrc", "cmake"]
NATIVE_FILES = [
    "CMakeLists.txt",
    "setup.py",
    "vllm/envs.py",
    "vllm/__init__.py",
]


def extract_stage(stage_name: str) -> str:
    """Return the normalized text of a Dockerfile stage (comments stripped)."""
    lines = APP_DOCKERFILE.read_text().splitlines()
    start = None
    stage_re = re.compile(
        rf"^\s*FROM\s+.*\s+AS\s+{re.escape(stage_name)}\s*$", re.IGNORECASE
    )
    for i, line in enumerate(lines):
        if stage_re.match(line):
            start = i
            break
    if start is None:
        raise SystemExit(f"stage {stage_name!r} not found in {APP_DOCKERFILE}")

    end = len(lines)
    for j in range(start + 1, len(lines)):
        if re.match(r"^\s*FROM\s+", lines[j], re.IGNORECASE):
            end = j
            break

    normalized = []
    for line in lines[start:end]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        normalized.append(stripped)
    return "\n".join(normalized)


def native_key() -> str:
    """Compute the native-input key for the precompiled extension wheel."""
    base_tag = base_images.compute_tag()
    arch = base_images.read_arg_default(APP_DOCKERFILE, "TORCH_CUDA_ARCH_LIST")
    if not arch:
        raise SystemExit("TORCH_CUDA_ARCH_LIST has no default in Dockerfile.pascal")
    stage_text = extract_stage("csrc-build")

    digest = hashlib.sha256()
    digest.update(NATIVE_KEY_FORMAT_VERSION + b"\0")
    digest.update(base_tag.encode() + b"\0")
    digest.update(arch.encode() + b"\0")
    digest.update(stage_text.encode() + b"\0")

    for rel_dir in NATIVE_DIRS:
        root = REPO_ROOT / rel_dir
        if not root.is_dir():
            raise SystemExit(f"missing native input directory: {rel_dir}")
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            digest.update(rel.encode() + b"\0")
            digest.update(path.read_bytes() + b"\0")

    for rel_file in NATIVE_FILES:
        path = REPO_ROOT / rel_file
        if not path.is_file():
            raise SystemExit(f"missing native input file: {rel_file}")
        digest.update(rel_file.encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")

    return "sha256-" + digest.hexdigest()[:16]


def artifact_dir(key: str) -> Path:
    return PRECOMPILED_DIR / key


def artifact_image_ref(key: str, registry: str) -> str:
    registry = registry.rstrip("/")
    prefix = f"{registry}/" if registry else ""
    return f"{prefix}{EXTENSION_ARTIFACT_NAME}:{key}"


def run(cmd: list[str], **kwargs) -> int:
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=REPO_ROOT, **kwargs)


def docker_image_exists(ref: str) -> bool:
    return (
        subprocess.call(
            ["docker", "image", "inspect", ref],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        == 0
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_path(key: str) -> Path:
    return artifact_dir(key) / "manifest.json"


def verify_artifact(key: str, quiet: bool = False) -> dict:
    directory = artifact_dir(key)
    manifest_file = manifest_path(key)
    if not manifest_file.is_file():
        raise SystemExit(
            f"no precompiled artifact for key {key} at {manifest_file}; "
            "run: python3 docker/scripts/precompiled_wheel.py build"
        )
    manifest = json.loads(manifest_file.read_text())
    if manifest.get("key") != key:
        raise SystemExit(
            f"artifact manifest key {manifest.get('key')!r} != current key {key!r}"
        )
    wheel_name = manifest.get("wheel")
    wheel_path = directory / wheel_name if wheel_name else None
    if not wheel_path or not wheel_path.is_file():
        raise SystemExit(f"artifact wheel missing: {wheel_path}")
    actual_sha = sha256_file(wheel_path)
    if actual_sha != manifest.get("sha256"):
        raise SystemExit(
            f"artifact wheel sha256 mismatch for {wheel_path}: "
            f"{actual_sha} != {manifest.get('sha256')}"
        )
    if not quiet:
        print(f"artifact: {wheel_path}")
        print(f"key:      {key}")
        print(f"image:    {manifest.get('image')}")
        print(f"sha256:   {actual_sha}")
    return manifest


def build_artifact(
    key: str,
    registry: str,
    no_cache: bool,
    ccache_cache_id: str | None = None,
    deps_cache_id: str | None = None,
    pull_bases: bool = False,
    max_jobs: int | None = None,
    nvcc_threads: int | None = None,
) -> dict:
    base_build_ref, base_runtime_ref = base_images.image_refs(
        base_images.compute_tag(), registry
    )
    if pull_bases:
        print(
            "Base-image local check skipped (--pull-bases); BuildKit will pull "
            "missing base images from the registry."
        )
    else:
        for ref, hint in (
            (base_build_ref, "build-base"),
            (base_runtime_ref, "runtime-base"),
        ):
            if not docker_image_exists(ref):
                raise SystemExit(
                    f"base image {ref} is not available locally; build bases first:\n"
                    f"  python3 docker/scripts/base_images.py build\n"
                    f"(missing stage: {hint})"
                )

    arch = base_images.read_arg_default(APP_DOCKERFILE, "TORCH_CUDA_ARCH_LIST")
    output_dir = Path(tempfile.mkdtemp(prefix="vllm-pascal-prewheel-"))
    try:
        cmd = [
            "docker",
            "buildx",
            "build",
            "-f",
            "docker/Dockerfile.pascal",
            "--target",
            "precompiled-wheel-export",
            "--output",
            f"type=local,dest={output_dir}",
            "--progress=plain",
            "--build-arg",
            f"BUILD_BASE_IMAGE={base_build_ref}",
            "--build-arg",
            f"RUNTIME_BASE_IMAGE={base_runtime_ref}",
            "--build-arg",
            f"TORCH_CUDA_ARCH_LIST={arch}",
        ]
        if ccache_cache_id:
            cmd += ["--build-arg", f"CCACHE_CACHE_ID={ccache_cache_id}"]
        if deps_cache_id:
            cmd += ["--build-arg", f"DEPS_CACHE_ID={deps_cache_id}"]
        if max_jobs is not None:
            cmd += ["--build-arg", f"MAX_JOBS={max_jobs}"]
        if nvcc_threads is not None:
            cmd += ["--build-arg", f"NVCC_THREADS={nvcc_threads}"]
        if no_cache:
            cmd.append("--no-cache")
        cmd.append(".")
        rc = run(cmd)
        if rc != 0:
            raise SystemExit(f"extension wheel build failed (exit {rc})")

        wheels = sorted(output_dir.glob("*.whl"))
        if len(wheels) != 1:
            raise SystemExit(
                f"expected exactly one extension wheel in {output_dir}, "
                f"found: {[str(w) for w in wheels]}"
            )
        wheel = wheels[0]

        directory = artifact_dir(key)
        directory.mkdir(parents=True, exist_ok=True)
        # Replace any previous generated files for the same key.
        for old in directory.glob("*.whl"):
            old.unlink()
        shutil.copy2(wheel, directory / wheel.name)
        wheel_sha = sha256_file(directory / wheel.name)

        image = artifact_image_ref(key, registry)
        manifest = {
            "format": 1,
            "key": key,
            "wheel": wheel.name,
            "sha256": wheel_sha,
            "image": image,
            "torch_cuda_arch_list": arch,
            "base_tag": base_images.compute_tag(),
            "base_build_image": base_build_ref,
            "base_runtime_image": base_runtime_ref,
            "python_version": base_images.read_arg_default(
                base_images.BASE_DOCKERFILE, "PYTHON_VERSION"
            ),
            "torch_version": base_images.read_arg_default(
                base_images.BASE_DOCKERFILE, "TORCH_VERSION"
            ),
            "cuda_version": base_images.read_arg_default(
                base_images.BASE_DOCKERFILE, "CUDA_VERSION"
            ),
            "vllm_version": "0.0.0+csrc.build",
            "built_at": datetime.now(timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z"),
        }
        manifest_file = directory / "manifest.json"
        manifest_file.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

        # Build/load the tiny OCI artifact image so runtime-precompiled can
        # consume it (and publish can push the same image).
        rc = run(
            [
                "docker",
                "buildx",
                "build",
                "-f",
                str(ARTIFACT_DOCKERFILE),
                "--build-arg",
                f"ARTIFACT_KEY={key}",
                "-t",
                image,
                "--load",
                str(directory),
            ]
        )
        if rc != 0:
            raise SystemExit(f"artifact image build failed (exit {rc})")

        print(f"Precompiled extension wheel built for key {key}:")
        print(f"  local artifact: {directory}")
        print(f"  local image:    {image}")
        return manifest
    finally:
        shutil.rmtree(output_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default=base_images.DEFAULT_REGISTRY)
    parser.add_argument(
        "command", choices=["key", "image-ref", "build", "verify", "publish"]
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="build: pass --no-cache to the extension wheel build",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="build: rebuild even if a verified artifact/image already exists",
    )
    parser.add_argument(
        "--ccache-cache-id",
        default=None,
        help="build: BuildKit ccache mount id to reuse (default: Dockerfile default)",
    )
    parser.add_argument(
        "--deps-cache-id",
        default=None,
        help=(
            "build: BuildKit FetchContent deps mount id to reuse "
            "(default: Dockerfile default)"
        ),
    )
    parser.add_argument(
        "--pull-bases",
        action="store_true",
        help="build: allow BuildKit to pull missing base images from the registry "
        "instead of requiring them to exist locally",
    )
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help=(
            "build: forward MAX_JOBS=<n> to the extension build "
            "(default: Dockerfile default)"
        ),
    )
    parser.add_argument(
        "--nvcc-threads",
        type=int,
        default=None,
        help="build: forward NVCC_THREADS=<n> to the extension build "
        "(default: Dockerfile default)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="publish: print the push command without executing it",
    )
    args = parser.parse_args()
    key = native_key()

    if args.command == "key":
        print(key)
        return 0
    if args.command == "image-ref":
        print(artifact_image_ref(key, args.registry))
        return 0
    if args.command == "verify":
        verify_artifact(key)
        ref = artifact_image_ref(key, args.registry)
        if not docker_image_exists(ref):
            print(f"warning: artifact image not loaded locally: {ref}", file=sys.stderr)
        return 0
    if args.command == "build":
        if not args.force and not args.no_cache:
            try:
                manifest = verify_artifact(key, quiet=True)
            except SystemExit:
                manifest = None
            if manifest is not None and docker_image_exists(
                artifact_image_ref(key, args.registry)
            ):
                print(f"Precompiled artifact already present for key {key}.")
                print(f"  local artifact: {artifact_dir(key)}")
                print(f"  local image:    {artifact_image_ref(key, args.registry)}")
                print("Use --force to rebuild.")
                return 0
        build_artifact(
            key,
            args.registry,
            args.no_cache,
            ccache_cache_id=args.ccache_cache_id,
            deps_cache_id=args.deps_cache_id,
            pull_bases=args.pull_bases,
            max_jobs=args.max_jobs,
            nvcc_threads=args.nvcc_threads,
        )
        return 0

    # publish
    manifest = verify_artifact(key)
    directory = artifact_dir(key)
    image = artifact_image_ref(key, args.registry)
    cmd = [
        "docker",
        "buildx",
        "build",
        "-f",
        str(ARTIFACT_DOCKERFILE),
        "--build-arg",
        f"ARTIFACT_KEY={key}",
        "-t",
        image,
        "--push",
        str(directory),
    ]
    if args.dry_run:
        print("+ " + " ".join(cmd))
        return 0
    rc = run(cmd)
    if rc == 0:
        print(f"Published {image} ({manifest['wheel']})")
    return rc


if __name__ == "__main__":
    sys.exit(main())
