#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compute, check, update, build and publish the pinned Pascal base images.

The base-image tag is derived from the inputs that determine the dependency
layers:

  * docker/Dockerfile.pascal-base (base recipe + CUDA/Python/torch pins)
  * requirements/build.txt, requirements/common.txt, requirements/cuda.txt
  * pyproject.toml

The resulting tag looks like ``sha256-0123456789abcdef`` (a truncated SHA-256
of the inputs, not an OCI image digest). ``Dockerfile.pascal`` defaults
``BUILD_BASE_IMAGE`` / ``RUNTIME_BASE_IMAGE`` to
``ghcr.io/ggeorgovassilis/vllm-pascal-{build,runtime}-base:<tag>`` and
``docker-bake.hcl`` defaults ``BASE_TAG`` to the same tag.

Usage (from repository root, or anywhere; paths are resolved from the repo):

  python3 docker/scripts/base_images.py tag
  python3 docker/scripts/base_images.py refs
  python3 docker/scripts/base_images.py check
  python3 docker/scripts/base_images.py update     # rewrite defaults after pin/req
  python3 docker/scripts/base_images.py build      # build/tag both bases locally
  python3 docker/scripts/base_images.py build --push   # build + push to registry

``--registry`` overrides the default ghcr.io/ggeorgovassilis namespace for
``build`` (pass matching --build-arg BUILD_BASE_IMAGE/RUNTIME_BASE_IMAGE to
application builds when using a non-default registry).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKER_DIR = REPO_ROOT / "docker"
BASE_DOCKERFILE = DOCKER_DIR / "Dockerfile.pascal-base"
APP_DOCKERFILE = DOCKER_DIR / "Dockerfile.pascal"
BAKE_FILE = DOCKER_DIR / "docker-bake.hcl"

DEFAULT_REGISTRY = "ghcr.io/ggeorgovassilis"
BUILD_BASE_NAME = "vllm-pascal-build-base"
RUNTIME_BASE_NAME = "vllm-pascal-runtime-base"

# Inputs hashed for the base-image tag. Keep this list in sync with the COPY
# instructions in docker/Dockerfile.pascal-base (the whole base Dockerfile is
# hashed too, so recipe/apt/package changes also change the tag).
HASH_INPUTS = [
    "docker/Dockerfile.pascal-base",
    "requirements/build.txt",
    "requirements/common.txt",
    "requirements/cuda.txt",
    "pyproject.toml",
]

VERSION_ARGS = [
    "CUDA_VERSION",
    "PYTHON_VERSION",
    "TORCH_VERSION",
    "TORCHVISION_VERSION",
    "TORCHAUDIO_VERSION",
]

TAG_FORMAT_VERSION = b"pascal-base-v1"


def read_arg_default(path: Path, name: str) -> str | None:
    """Return the default of the first ``ARG NAME=value`` in a Dockerfile."""
    text = path.read_text()
    # Match ARG NAME=... up to end of line, preserving values with spaces only
    # if quoted; our defaults are simple tokens/URLs.
    match = re.search(rf"^\s*ARG\s+{re.escape(name)}=(.+?)\s*$", text, re.MULTILINE)
    if not match:
        return None
    value = match.group(1).strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return value


def compute_tag() -> str:
    digest = hashlib.sha256()
    digest.update(TAG_FORMAT_VERSION + b"\n")
    for rel in HASH_INPUTS:
        path = REPO_ROOT / rel
        if not path.is_file():
            raise SystemExit(f"missing base-image hash input: {rel}")
        digest.update(rel.encode() + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return "sha256-" + digest.hexdigest()[:16]


def image_refs(tag: str, registry: str = DEFAULT_REGISTRY) -> tuple[str, str]:
    registry = registry.rstrip("/")
    prefix = f"{registry}/" if registry else ""
    return (
        f"{prefix}{BUILD_BASE_NAME}:{tag}",
        f"{prefix}{RUNTIME_BASE_NAME}:{tag}",
    )


def update_defaults(tag: str, registry: str = DEFAULT_REGISTRY) -> list[str]:
    """Rewrite the tag/ref defaults in Dockerfile.pascal and docker-bake.hcl."""
    build_ref, runtime_ref = image_refs(tag, registry)
    changed: list[str] = []

    app_text = APP_DOCKERFILE.read_text()
    new_app_text = re.sub(
        r"(^\s*ARG\s+BUILD_BASE_IMAGE=).*$",
        rf"\g<1>{build_ref}",
        app_text,
        count=1,
        flags=re.MULTILINE,
    )
    new_app_text = re.sub(
        r"(^\s*ARG\s+RUNTIME_BASE_IMAGE=).*$",
        rf"\g<1>{runtime_ref}",
        new_app_text,
        count=1,
        flags=re.MULTILINE,
    )
    if new_app_text != app_text:
        APP_DOCKERFILE.write_text(new_app_text)
        changed.append(str(APP_DOCKERFILE.relative_to(REPO_ROOT)))

    bake_text = BAKE_FILE.read_text()
    new_bake_text = re.sub(
        r'(variable\s+"BASE_TAG"\s*\{[^}]*?default\s*=\s*)"[^"]*"',
        rf'\g<1>"{tag}"',
        bake_text,
        count=1,
        flags=re.DOTALL,
    )
    if new_bake_text != bake_text:
        BAKE_FILE.write_text(new_bake_text)
        changed.append(str(BAKE_FILE.relative_to(REPO_ROOT)))

    return changed


def check_sync(tag: str, registry: str = DEFAULT_REGISTRY) -> list[str]:
    problems: list[str] = []
    build_ref, runtime_ref = image_refs(tag, registry)

    for name, expected in (
        ("BUILD_BASE_IMAGE", build_ref),
        ("RUNTIME_BASE_IMAGE", runtime_ref),
    ):
        actual = read_arg_default(APP_DOCKERFILE, name)
        if actual != expected:
            problems.append(
                f"docker/Dockerfile.pascal {name}={actual!r} but expected {expected!r}"
            )

    bake_text = BAKE_FILE.read_text()
    match = re.search(
        r'variable\s+"BASE_TAG"\s*\{[^}]*?default\s*=\s*"([^"]*)"',
        bake_text,
        flags=re.DOTALL,
    )
    if not match or match.group(1) != tag:
        actual = match.group(1) if match else None
        problems.append(
            f"docker/docker-bake.hcl BASE_TAG={actual!r} but expected {tag!r}"
        )

    # Version pins are duplicated in the base Dockerfile (the source of truth
    # for the images) and the application Dockerfile (bake/versions metadata).
    # Keep them identical to avoid silent drift.
    for name in VERSION_ARGS:
        base_val = read_arg_default(BASE_DOCKERFILE, name)
        app_val = read_arg_default(APP_DOCKERFILE, name)
        if base_val != app_val:
            problems.append(
                f"version pin drift for {name}: "
                f"Dockerfile.pascal-base={base_val!r}, Dockerfile.pascal={app_val!r}"
            )

    return problems


def run(cmd: list[str], env: dict[str, str] | None = None) -> int:
    print("+ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=REPO_ROOT, env=env)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default=DEFAULT_REGISTRY)
    parser.add_argument("command", choices=["tag", "refs", "check", "update", "build"])
    parser.add_argument(
        "--push",
        action="store_true",
        help=(
            "build: push both base images to the registry (not run locally by default)"
        ),
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="build: pass --no-cache to bake (rebuild every base layer)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build: print the bake commands without executing them",
    )
    args = parser.parse_args()

    tag = compute_tag()

    if args.command == "tag":
        print(tag)
        return 0
    if args.command == "refs":
        build_ref, runtime_ref = image_refs(tag, args.registry)
        print(f"BUILD_BASE_IMAGE={build_ref}")
        print(f"RUNTIME_BASE_IMAGE={runtime_ref}")
        return 0
    if args.command == "check":
        problems = check_sync(tag, args.registry)
        if problems:
            print("Base image defaults are out of sync:")
            for problem in problems:
                print(f"  - {problem}")
            print("Fix with: python3 docker/scripts/base_images.py update")
            return 1
        print(f"OK: base image defaults match {tag} ({args.registry})")
        return 0
    if args.command == "update":
        changed = update_defaults(tag, args.registry)
        print(f"Base image tag: {tag}")
        print(
            "Updated: "
            + (", ".join(changed) if changed else "nothing (already in sync)")
        )
        return 0

    # build
    env = os.environ.copy()
    env["BASE_TAG"] = tag
    env["IMAGE_REGISTRY"] = args.registry.rstrip("/")
    if args.registry.rstrip("/") != DEFAULT_REGISTRY:
        print(
            "note: non-default registry requested; application builds must pass "
            f"--build-arg BUILD_BASE_IMAGE={image_refs(tag, args.registry)[0]} "
            f"--build-arg RUNTIME_BASE_IMAGE={image_refs(tag, args.registry)[1]}"
        )
    # Build one base at a time: the second build then hits the shared
    # vllm-pascal-pip cache mount for the multi-GB torch/CUDA wheels instead of
    # downloading them concurrently with the first. (The bake groups `bases` /
    # `bases-push` still exist for parallel builds when the cache is warm.)
    targets = (
        ["pascal-build-base-push", "pascal-runtime-base-push"]
        if args.push
        else ["pascal-build-base", "pascal-runtime-base"]
    )
    for target in targets:
        cmd = [
            "docker",
            "buildx",
            "bake",
            "-f",
            "docker/docker-bake.hcl",
            target,
        ]
        if args.no_cache:
            cmd.append("--no-cache")
        if args.dry_run:
            print(
                f"BASE_TAG={env['BASE_TAG']} IMAGE_REGISTRY={env['IMAGE_REGISTRY']} "
                f"+ {' '.join(cmd)}"
            )
            continue
        rc = run(cmd, env=env)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
