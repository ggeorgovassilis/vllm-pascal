#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate vllm-pascal release tags and derive release metadata.

Usage:
  release_version.py parse-tag <tag> <short_sha>   # JSON metadata on stdout
  release_version.py previous-tag <tag> <commit>   # previous release tag or empty
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys

# SemVer 2.0 release tag, PEP 440 compatible when mapped by setuptools-scm:
#   vMAJOR.MINOR.PATCH       -> MAJOR.MINOR.PATCH
#   vMAJOR.MINOR.PATCH-rc.N  -> MAJOR.MINOR.PATCHrcN
TAG_RE = re.compile(
    r"^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-rc\.(0|[1-9][0-9]*))?$"
)


def parse_tag(tag: str, short_sha: str) -> dict[str, object]:
    """Return PEP 440 version, prerelease flag and image tags for a release tag."""
    match = TAG_RE.fullmatch(tag)
    if match is None:
        raise ValueError(
            f"invalid release tag {tag!r}: expected vMAJOR.MINOR.PATCH or "
            "vMAJOR.MINOR.PATCH-rc.N (e.g. v0.1.0 or v0.1.0-rc.1)"
        )

    major = int(match.group(1))
    minor = int(match.group(2))
    patch = int(match.group(3))
    rc = int(match.group(4)) if match.group(4) is not None else None
    is_prerelease = rc is not None

    version = f"{major}.{minor}.{patch}"
    if is_prerelease:
        version += f"rc{rc}"
        # Pre-releases must never move the floating minor, latest or sm61 tags.
        image_tags = [tag, f"{tag}-sm61", f"sha-{short_sha}"]
    else:
        image_tags = [
            tag,
            f"{tag}-sm61",
            f"v{major}.{minor}",
            "latest",
            "sm61",
            f"sha-{short_sha}",
        ]

    return {
        "tag": tag,
        "version": version,
        "is_prerelease": is_prerelease,
        "major": major,
        "minor": minor,
        "patch": patch,
        "rc": rc,
        "image_tags": image_tags,
    }


def _sort_key(tag: str) -> tuple[int, int, int, int, int]:
    """Sort key implementing SemVer precedence (stable > rc for the same version)."""
    match = TAG_RE.fullmatch(tag)
    if match is None:
        raise ValueError(f"invalid release tag {tag!r}")
    major = int(match.group(1))
    minor = int(match.group(2))
    patch = int(match.group(3))
    rc = match.group(4)
    if rc is None:
        return (major, minor, patch, 1, 0)
    return (major, minor, patch, 0, int(rc))


def previous_tag(tag: str, commit: str) -> str:
    """Return the highest SemVer release tag reachable from commit, excluding tag."""
    result = subprocess.run(
        ["git", "tag", "--merged", commit],
        check=True,
        capture_output=True,
        text=True,
    )
    candidates = [
        candidate
        for candidate in result.stdout.splitlines()
        if candidate != tag and TAG_RE.fullmatch(candidate)
    ]
    if not candidates:
        return ""
    return max(candidates, key=_sort_key)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    parse_parser = subparsers.add_parser("parse-tag")
    parse_parser.add_argument("tag")
    parse_parser.add_argument("short_sha")

    previous_parser = subparsers.add_parser("previous-tag")
    previous_parser.add_argument("tag")
    previous_parser.add_argument("commit")

    args = parser.parse_args(argv)

    if args.command == "parse-tag":
        try:
            metadata = parse_tag(args.tag, args.short_sha)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(metadata, sort_keys=True))
        return 0

    print(previous_tag(args.tag, args.commit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
