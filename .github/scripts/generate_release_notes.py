#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Assemble AI-assisted and deterministic GitHub release notes for vllm-pascal.

The release workflow (.github/workflows/release.yml) supplies release metadata
through environment variables; this script writes the combined Markdown release
notes to ``--output``. The AI summary is best-effort: any failure logs a warning
and falls back to a placeholder so the release is never blocked by it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

DEFAULT_AI_ENDPOINT = "https://models.github.ai/inference/chat/completions"
DEFAULT_AI_MODEL = "openai/gpt-4o-mini"
DEFAULT_AI_TIMEOUT_SECONDS = 60
MAX_AI_CONTEXT_CHARS = 60000

UPSTREAM_REPO = "vllm-project/vllm"
UPSTREAM_REF_RE = re.compile(r"\bvllm-project/vllm#(\d+)\b")
REPO_REF_RE = re.compile(r"(?<![\w/])#(\d+)\b")

SYSTEM_PROMPT = """You are writing the executive summary for a release of \
ggeorgovassilis/vllm-pascal, a frozen-base Pascal (sm_61) LTS fork of vLLM.

Write a concise executive summary for Pascal (sm_61) operators as a Markdown
bullet list of 3-6 bullets. Cover, only when supported by the supplied context:
- highlights of the release
- newly supported models, quantization methods, or attention paths
- breaking changes or CLI/flag changes
- known Pascal (sm_61) caveats or limitations

Strictly ground every statement in the supplied commit log, merged PRs, and
closed issues. Do not invent benchmarks, performance numbers, model names,
versions, or any other claims. If the context lacks information for a category,
omit that category. Output only the 3-6 bullet Markdown list; do not add a
heading or extra prose."""


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def is_true(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes")


def read_generated_notes(path_str: str) -> str:
    if not path_str:
        print(
            "::warning::No generated-notes file was provided; continuing without "
            "GitHub's categorized release notes.",
            file=sys.stderr,
        )
        return ""
    path = Path(path_str)
    if not path.is_file():
        print(
            f"::warning::Generated release notes file {path_str!r} is missing; "
            "continuing without GitHub's categorized release notes.",
            file=sys.stderr,
        )
        return ""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        print(
            "::warning::GitHub generated release notes are empty; continuing with "
            "the commit list only.",
            file=sys.stderr,
        )
    return text


def parse_commits(path_str: str) -> list[dict[str, str]]:
    """Parse the NUL-separated git log records produced by the workflow."""
    if not path_str:
        return []
    path = Path(path_str)
    if not path.is_file():
        print(f"::warning::Commits file {path_str!r} is missing.", file=sys.stderr)
        return []

    commits: list[dict[str, str]] = []
    for record in path.read_bytes().split(b"\0"):
        if not record:
            continue
        parts = record.split(b"\x1f")
        if len(parts) < 3:
            continue
        sha = parts[0].decode("utf-8", errors="replace").strip()
        subject = parts[1].decode("utf-8", errors="replace").strip()
        body = parts[2].decode("utf-8", errors="replace").strip()
        if sha:
            commits.append({"sha": sha, "subject": subject, "body": body})
    return commits


def _unique_numbers(pattern: re.Pattern[str], text: str) -> list[str]:
    numbers: list[str] = []
    for match in pattern.finditer(text):
        number = match.group(1)
        if number not in numbers:
            numbers.append(number)
    return numbers


def _repo_link(number: str, repo: str, server_url: str) -> str:
    return f"[#{number}]({server_url}/{repo}/issues/{number})"


def _upstream_link(number: str) -> str:
    return (
        f"[vllm-project/vllm#{number}]"
        f"(https://github.com/{UPSTREAM_REPO}/issues/{number})"
    )


def link_refs(text: str, repo: str, server_url: str) -> str:
    """Link repo #N references and upstream vllm-project/vllm#N references."""
    linked = UPSTREAM_REF_RE.sub(lambda match: _upstream_link(match.group(1)), text)
    return REPO_REF_RE.sub(
        lambda match: _repo_link(match.group(1), repo, server_url), linked
    )


def build_commit_list(commits: list[dict[str, str]], repo: str, server_url: str) -> str:
    lines: list[str] = []
    for commit in commits:
        sha = commit["sha"]
        short_sha = sha[:7]
        subject = commit["subject"]
        body = commit["body"]

        linked_subject = link_refs(subject, repo, server_url)
        seen_repo_refs = set(_unique_numbers(REPO_REF_RE, subject))
        seen_upstream_refs = set(_unique_numbers(UPSTREAM_REF_RE, subject))

        extra_refs: list[str] = []
        for number in _unique_numbers(REPO_REF_RE, body):
            if number not in seen_repo_refs:
                extra_refs.append(_repo_link(number, repo, server_url))
                seen_repo_refs.add(number)
        for number in _unique_numbers(UPSTREAM_REF_RE, body):
            if number not in seen_upstream_refs:
                extra_refs.append(_upstream_link(number))
                seen_upstream_refs.add(number)

        commit_url = f"{server_url}/{repo}/commit/{sha}"
        line = f"- {linked_subject} ([{short_sha}]({commit_url}))"
        if extra_refs:
            line += " — refs: " + ", ".join(extra_refs)
        lines.append(line)
    return "\n".join(lines)


def build_ai_context(
    tag: str,
    version: str,
    previous_tag: str,
    generated_notes: str,
    commits_markdown: str,
) -> str:
    parts = [
        f"Release tag: {tag}",
        f"Release version: {version}",
        f"Previous tag: {previous_tag or '(none)'}",
        "",
        "GitHub generated PR/issue release notes:",
        generated_notes or "(none)",
        "",
        "Commits since previous tag:",
        commits_markdown or "(none)",
    ]
    text = "\n".join(parts)
    if len(text) > MAX_AI_CONTEXT_CHARS:
        text = text[:MAX_AI_CONTEXT_CHARS] + "\n[context truncated]"
    return text


def request_ai_summary(context: str, endpoint: str, model: str, token: str) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": context},
        ],
        "temperature": 0.2,
        "max_tokens": 800,
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(
        request, timeout=DEFAULT_AI_TIMEOUT_SECONDS
    ) as response:
        response_body = response.read().decode("utf-8")

    parsed = json.loads(response_body)
    choices = parsed.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("AI response contained no choices")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError("AI response choice contained no message")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("AI response message contained no summary text")
    return content.strip()


def placeholder_summary(reason: str) -> str:
    return (
        f"_AI-generated summary unavailable ({reason}). "
        "See the deterministic structured changelog below._"
    )


def ai_summary_or_placeholder(context: str) -> str:
    token = env("AI_SUMMARY_TOKEN")
    endpoint = env("AI_SUMMARY_ENDPOINT", DEFAULT_AI_ENDPOINT)
    model = env("AI_SUMMARY_MODEL", DEFAULT_AI_MODEL)
    if not token:
        print(
            "::warning::AI summary skipped: no AI_SUMMARY_TOKEN/GITHUB_TOKEN "
            "was available; using a placeholder.",
            file=sys.stderr,
        )
        return placeholder_summary("no API token was available")

    try:
        return request_ai_summary(context, endpoint, model, token)
    except Exception as exc:
        print(
            f"::warning::AI summary unavailable ({type(exc).__name__}: {exc}); "
            "continuing with the deterministic release notes.",
            file=sys.stderr,
        )
        return placeholder_summary("the AI summary request failed")


def render_artifacts(
    *,
    tag: str,
    version: str,
    sha: str,
    short_sha: str,
    base_tag: str,
    native_key: str,
    previous_tag: str,
    image_tags: list[str],
    digest: str,
    dry_run: bool,
    repo: str,
    server_url: str,
) -> str:
    image = "ghcr.io/ggeorgovassilis/vllm-pascal"
    lines = ["### Artifact & Verification", ""]
    if dry_run:
        lines.append(
            "- **Dry run:** no image tags or digest were pushed and no GitHub "
            "Release was created."
        )
    lines.append(f"- **Immutable release tag:** `{image}:{tag}`")
    if digest:
        lines.append(f"- **Immutable digest:** `{image}@{digest}`")
        lines.append(f"- **Pull (immutable tag):** `docker pull {image}:{tag}`")
        lines.append(f"- **Pull (immutable digest):** `docker pull {image}@{digest}`")
    elif dry_run:
        lines.append("- **Immutable digest:** _not pushed (dry run)_")
        lines.append(
            f"- **Pull (immutable tag, planned):** `docker pull {image}:{tag}`"
        )
    else:
        lines.append("- **Immutable digest:** _unavailable_")
        lines.append(f"- **Pull (immutable tag):** `docker pull {image}:{tag}`")

    tags_label = "Published tags" if not dry_run else "Planned tags (not pushed)"
    lines.append(f"- **{tags_label}:**")
    for image_tag in image_tags:
        lines.append(f"  - `{image}:{image_tag}`")

    lines.extend(
        [
            f"- **vLLM version (`vllm.__version__`):** `{version}`",
            f"- **Commit:** `{sha}` (`{short_sha}`)",
            f"- **BASE_TAG:** `{base_tag}`",
            f"- **NATIVE_KEY:** `{native_key}`",
            "- **PyTorch:** `torch==2.10.0+cu126`",
            "- **CUDA:** `12.9.1`",
            "- **TORCH_CUDA_ARCH_LIST:** `6.1+PTX`",
        ]
    )
    if previous_tag:
        compare_url = f"{server_url}/{repo}/compare/{previous_tag}...{tag}"
        lines.append(
            f"- **Compare:** [{previous_tag}...{tag}]({compare_url}) ({compare_url})"
        )
    else:
        tag_url = f"{server_url}/{repo}/releases/tag/{tag}"
        lines.append(f"- **Tag:** [{tag}]({tag_url}) ({tag_url})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="release-notes.md")
    args = parser.parse_args(argv)

    tag = env("RELEASE_TAG")
    if not tag:
        print("error: RELEASE_TAG is required", file=sys.stderr)
        return 2
    version = env("RELEASE_VERSION") or tag.removeprefix("v")
    sha = env("COMMIT_SHA")
    short_sha = env("SHORT_SHA") or sha[:7]
    base_tag = env("BASE_TAG")
    native_key = env("NATIVE_KEY")
    previous_tag = env("PREVIOUS_TAG")
    digest = env("IMAGE_DIGEST")
    dry_run = is_true(env("DRY_RUN"))
    repo = env("REPO", "ggeorgovassilis/vllm-pascal")
    server_url = env("SERVER_URL", "https://github.com").rstrip("/")
    image_tags = [
        line.strip() for line in env("IMAGE_TAGS").splitlines() if line.strip()
    ]

    generated_notes = read_generated_notes(env("GENERATED_NOTES_FILE"))
    commits = parse_commits(env("COMMITS_FILE"))
    commits_markdown = build_commit_list(commits, repo, server_url)
    ai_context = build_ai_context(
        tag, version, previous_tag, generated_notes, commits_markdown
    )
    summary = ai_summary_or_placeholder(ai_context)

    if previous_tag:
        commit_heading = f"### Commits since {previous_tag}"
    else:
        commit_heading = "### Commits (no previous release tag; latest commits)"

    structured_notes = generated_notes or (
        "_GitHub-generated release notes were unavailable; see the commit list below._"
    )

    lines = [
        "## AI-Generated Executive Summary",
        "",
        summary,
        "",
        "## Deterministic Structured Changelog",
        "",
        "### Generated release notes (merged PRs / closed issues)",
        "",
        structured_notes,
        "",
        commit_heading,
        "",
        commits_markdown or "_No commits found for this release range._",
        "",
        render_artifacts(
            tag=tag,
            version=version,
            sha=sha,
            short_sha=short_sha,
            base_tag=base_tag,
            native_key=native_key,
            previous_tag=previous_tag,
            image_tags=image_tags,
            digest=digest,
            dry_run=dry_run,
            repo=repo,
            server_url=server_url,
        ),
        "",
    ]

    output_path = Path(args.output)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote release notes to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
