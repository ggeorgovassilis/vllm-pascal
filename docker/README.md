# Docker builds (Pascal `sm_61` fork)

The supported Docker recipe for this fork is
[`Dockerfile.pascal`](Dockerfile.pascal); [`Dockerfile`](Dockerfile) is a
symlink to it so both `-f docker/Dockerfile.pascal` and
`-f docker/Dockerfile` build the same image. Upstream's multi-arch CUDA
Dockerfile and the other upstream platform Dockerfiles (CPU/ROCm/TPU/XPU/
PowerPC/s390x/nightly) are not maintained for this fork; the requirements for
those platforms are not part of the supported build path.

The recipe is split into two pinned base images plus the application image:

| Image | Defined by | Contents |
|---|---|---|
| `ghcr.io/ggeorgovassilis/vllm-pascal-build-base:<base-tag>` | [`Dockerfile.pascal-base`](Dockerfile.pascal-base) target `build-base` | CUDA 12.9.1 devel, gcc-12/g++-12, ccache, venv, torch 2.10.0+cu126, build + runtime requirements |
| `ghcr.io/ggeorgovassilis/vllm-pascal-runtime-base:<base-tag>` | [`Dockerfile.pascal-base`](Dockerfile.pascal-base) target `runtime-base` | CUDA 12.9.1 base, gcc-12/g++-12/python-dev (Triton runtime compiler), venv, torch 2.10.0+cu126, runtime requirements only (no pytest, no build tools) |
| `ghcr.io/ggeorgovassilis/vllm-pascal-extension:<native-key>` | [`Dockerfile.precompiled-artifact`](Dockerfile.precompiled-artifact) | precompiled Pascal native-extension wheel + manifest |
| `vllm-pascal:5-sm61` | [`Dockerfile.pascal`](Dockerfile.pascal) target `runtime` or `runtime-precompiled` | runtime base + small vLLM wheel layer |
| `ghcr.io/ggeorgovassilis/vllm-pascal:<tag>` | [`Dockerfile.pascal`](Dockerfile.pascal) target `runtime-precompiled` | published release image; see [Published release images (GHCR)](#published-release-images-ghcr) |

`<base-tag>` is the truncated SHA-256 of the base recipe inputs
(`docker/Dockerfile.pascal-base`, `requirements/build.txt`,
`requirements/common.txt`, `requirements/cuda.txt`, `pyproject.toml`), currently
`sha256-39ad81479a7374f5`. It is computed and checked by
[`scripts/base_images.py`](scripts/base_images.py), which keeps the defaults in
`Dockerfile.pascal` and `docker-bake.hcl` in sync. `<native-key>` is the
truncated SHA-256 of the native build inputs; see
[Precompiled extension wheel](#precompiled-extension-wheel).

## Published release images (GHCR)

Release images are published to GitHub Container Registry by
[`.github/workflows/release.yml`](../.github/workflows/release.yml) (see
[Release workflow](#release-workflow)); pull them as shown in the
[README quickstart](../README.md#quickstart).

| Property | Value |
|---|---|
| Repository | `ghcr.io/ggeorgovassilis/vllm-pascal` |
| Built from | [`Dockerfile.pascal`](Dockerfile.pascal) target `runtime-precompiled` (runtime base + precompiled Pascal extension; no source compilation at release time) |
| Platform | `linux/amd64` |
| GPU target | Pascal `sm_61`: `TORCH_CUDA_ARCH_LIST=6.1+PTX` (`sm_61` SASS + `compute_61` PTX) |
| Base images | pinned hash-tagged bases at `BASE_TAG` (`python3 docker/scripts/base_images.py tag`), currently `sha256-39ad81479a7374f5` |
| PyTorch / CUDA | `torch==2.10.0+cu126` wheels; CUDA 12.9.1 toolkit for extension builds |
| vLLM version | stamped from the release tag with `SETUPTOOLS_SCM_PRETEND_VERSION` (for example `v0.1.0` → `0.1.0`, `v0.1.0-rc.1` → `0.1.0rc1`) |

Each published image carries the OCI labels
`org.opencontainers.image.source=https://github.com/ggeorgovassilis/vllm-pascal`,
`org.opencontainers.image.version=<release tag>`,
`org.opencontainers.image.revision=<git commit>`,
`org.opencontainers.image.created=<RFC 3339 timestamp>`,
`org.opencontainers.image.description=vLLM V1 for NVIDIA Pascal (sm_61)`,
plus `org.opencontainers.image.title`, `.vendor` and `.licenses`. Pushes attach
BuildKit provenance (`mode=min`) and an SBOM (`sbom: true`). Every release also
records the immutable image digest
(`ghcr.io/ggeorgovassilis/vllm-pascal@sha256:...`) in the GitHub Release notes.

### Tag scheme

| Tag | Published for | Notes |
|---|---|---|
| `vX.Y.Z` | stable | immutable per release |
| `vX.Y.Z-sm61` | stable | explicit `sm_61` alias of the same image |
| `vX.Y` | stable | floating minor tag, updated by each stable `vX.Y.*` release |
| `latest`, `sm61` | stable | floating aliases, updated by stable releases only |
| `sha-<short>` | stable and pre-release | 7-character release commit SHA for traceability |
| `vX.Y.Z-rc.N` | pre-release | immutable release-candidate tag |
| `vX.Y.Z-rc.N-sm61` | pre-release | explicit `sm_61` alias for the release candidate |

Stable releases move the floating `vX.Y`, `latest` and `sm61` tags;
pre-releases (`vX.Y.Z-rc.N`) **never** move `latest`, `sm61` or the floating
minor tag. Release tags are created as described in the
[release tagging procedure](#release-tagging-procedure); see
[GitHub Releases](https://github.com/ggeorgovassilis/vllm-pascal/releases) for
tags that already exist.

```bash
docker pull ghcr.io/ggeorgovassilis/vllm-pascal:latest
# Pin a release (example: v0.1.0, once that release exists):
docker pull ghcr.io/ggeorgovassilis/vllm-pascal:v0.1.0
# Or pin the immutable digest recorded in the GitHub Release:
docker pull ghcr.io/ggeorgovassilis/vllm-pascal@sha256:<digest>
```

### GHCR package visibility

| Package | Visibility | Rationale |
|---|---|---|
| `ghcr.io/ggeorgovassilis/vllm-pascal` | Public | End-user application image; standard ecosystem practice under NVIDIA runtime redistributable terms with notices preserved. |
| `ghcr.io/ggeorgovassilis/vllm-pascal-extension` | Public | Only our compiled Apache-2.0 wheel + manifest, no NVIDIA binaries; lets contributors reuse precompiled extensions. |
| `ghcr.io/ggeorgovassilis/vllm-pascal-build-base` | Private | Derived from `nvidia/cuda` devel with full SDK/compiler, stricter redistribution terms; only Actions uses it via `GITHUB_TOKEN`. |
| `ghcr.io/ggeorgovassilis/vllm-pascal-runtime-base` | Private | Standalone CUDA+PyTorch layer without vLLM; end users only pull the app image. |

The release image and the extension artifact are public and pull anonymously.
The two base packages are linked to this repository, and GitHub Actions
accesses them with the workflow's `GITHUB_TOKEN` (the release jobs log in to
`ghcr.io` before pulling). Manual or local builders that pull the private
base images must authenticate first with `docker login ghcr.io`; alternatively
build both bases locally from the public upstream `nvidia/cuda` images with
`python3 docker/scripts/base_images.py build`, which needs no registry access
for the bases.

## Licensing and third-party notices

vLLM-Pascal itself is Apache-2.0 (see [`LICENSE`](../LICENSE)). The published
container image bundles NVIDIA CUDA base/runtime libraries (from the
`nvidia/cuda` base images) and PyTorch `cu126` NVIDIA packages/wheels, which
are subject to NVIDIA's container/CUDA EULA and their own package licenses.
The NVIDIA copyright/EULA/license files and the wheel `.dist-info` license
metadata are preserved (not stripped) in the image. The OCI label
`org.opencontainers.image.licenses=Apache-2.0` describes vLLM-Pascal only, not
the bundled third-party components. The release workflow's GPU-free smoke step
checks that the NVIDIA CUDA Debian package copyright files, the PyTorch wheel
`licenses/LICENSE`/`licenses/NOTICE` files and `METADATA` `License-File`
entries, and the NVIDIA pip-wheel license files remain present in the image.

## Quick start

Pulling the published release image is the default path (see
[Published release images (GHCR)](#published-release-images-ghcr)):

```bash
docker pull ghcr.io/ggeorgovassilis/vllm-pascal:latest
docker run --rm ghcr.io/ggeorgovassilis/vllm-pascal:latest \
  /opt/venv/bin/python -c 'import vllm; print(vllm.__version__)'
```

Use `ghcr.io/ggeorgovassilis/vllm-pascal:vX.Y.Z` (for example `:v0.1.0`) or a
`@sha256:...` digest in place of `:latest` when reproducibility matters.

### Local build from source (optional, development)

Local building is for development or for testing unreleased changes. It
produces the local image `vllm-pascal:5-sm61`; substitute that local tag for
`ghcr.io/ggeorgovassilis/vllm-pascal:latest` in the serving recipes. The
single obvious build command picks the precompiled extension artefact when one
exists locally for the current native key and otherwise compiles `csrc-build`
from source:

```bash
# one-time, and after changing version pins or requirements/*.txt (local tags; no push):
python3 docker/scripts/base_images.py build
# optional fast path: build/load the precompiled extension artefact for this tree
python3 docker/scripts/precompiled_wheel.py build
# runtime image vllm-pascal:5-sm61 (precompiled if built, else source compile)
docker/scripts/build_pascal.sh
```

Explicit equivalents:

```bash
docker build -f docker/Dockerfile.pascal -t vllm-pascal:5-sm61 .        # source compile (default)
docker buildx bake -f docker/docker-bake.hcl pascal                     # same via bake
docker buildx bake -f docker/docker-bake.hcl pascal-precompiled         # requires NATIVE_KEY, see below
docker build -f docker/Dockerfile.pascal --target test -t vllm-pascal:5-sm61-test .
docker/scripts/build_pascal.sh --test                                   # bake target test/test-precompiled
```

A plain `docker build`/bake does not build or pull the base images itself: by
default the `FROM` refs are the `ghcr.io/ggeorgovassilis/...:<hash>` images. If
they are present locally they are used without a pull; otherwise Docker pulls
them. The two base packages are private (see
[GHCR package visibility](#ghcr-package-visibility)), so pulling them manually
requires `docker login ghcr.io` first. **Local/offline fallback** (no registry
access): build them locally from the public upstream `nvidia/cuda` images with
`python3 docker/scripts/base_images.py build` (or
`docker buildx bake -f docker/docker-bake.hcl bases`), which tags exactly the
refs the application recipe expects. To use a mirror or different names,
override `--build-arg RUNTIME_BASE_IMAGE=...` (and
`--build-arg BUILD_BASE_IMAGE=...` for source-compile stages/targets only, or
`IMAGE_REGISTRY=...` for bake/`build_pascal.sh`). Precompiled/Python-only
builds (`runtime-precompiled`, `test-precompiled`) only need the runtime base
and never reference `BUILD_BASE_IMAGE`.

All `build`/`publish` helpers are run from the host; local workflow helpers
push to an external registry only when a publish step is explicitly invoked.
The release workflow (see [Release workflow](#release-workflow)) is the
automated publisher for release images and their cache images.

## Base images

Base-image definitions live in [`Dockerfile.pascal-base`](Dockerfile.pascal-base)
and use BuildKit pip cache mounts (`id=vllm-pascal-pip`), so rebuilding after a
pin or requirements change reuses the pip cache instead of re-downloading
multi-GB torch/CUDA wheels. `build-base` installs `requirements/build.txt` +
`requirements/cuda.txt` and the CUDA devel toolchain; `runtime-base` installs
only the PyTorch stack plus `requirements/cuda.txt` and the runtime-imported
`packaging`/`jinja2` pins (same versions as `requirements/build.txt`). The
runtime base keeps gcc-12/g++-12, Python headers and
`libgomp1`/`libibverbs1`/`libnuma1` because Triton compiles its CUDA driver shim
at runtime.

The PyTorch stack comes from the CUDA 12.6 wheel index
(`https://download.pytorch.org/whl/cu126`) while the CUDA toolkit stays 12.9.1:
`torch 2.10.0+cu126` includes the `sm_60`/`sm_61` kernels needed by Pascal,
whereas the `2.10.0+cu129` wheel only ships `sm_70+` kernels and fails on
`sm_61` with `CUDA error: no kernel image is available for execution on the
device`. The 12.9.1 toolkit is only used to compile the fork's `6.1+PTX` vLLM
extensions.

Helper commands:

```bash
python3 docker/scripts/base_images.py tag       # print hash tag
python3 docker/scripts/base_images.py refs      # print BUILD_BASE_IMAGE / RUNTIME_BASE_IMAGE
python3 docker/scripts/base_images.py check     # verify Dockerfile+bake defaults and version pins match
python3 docker/scripts/base_images.py update    # rewrite defaults after pin/requirements changes
python3 docker/scripts/base_images.py build     # build/tag both bases locally (sequential, shared pip cache)
python3 docker/scripts/base_images.py build --push   # build + push both bases (external publish)
```

Bake targets: `pascal-build-base`, `pascal-runtime-base`, groups `bases`
(parallel local build) and `bases-push` (registry output), with tags
`<IMAGE_REGISTRY>/vllm-pascal-{build,runtime}-base:<BASE_TAG>`.

**Publishing workflow:**

1. Change pins in `docker/Dockerfile.pascal-base` and/or
   `requirements/{build,common,cuda}.txt`/`pyproject.toml`; mirror any changed
   version ARGs in `Dockerfile.pascal`.
2. Run `python3 docker/scripts/base_images.py update` (rewrites the hash-tag
   defaults in `Dockerfile.pascal` and `docker-bake.hcl`) and
   `python3 docker/scripts/base_images.py check`; commit with the change.
3. Authenticate to ghcr (CI: `GITHUB_TOKEN` with `write:packages`):
   `echo "$GH_TOKEN" | docker login ghcr.io -u <user> --password-stdin`.
4. Run `python3 docker/scripts/base_images.py build --push` to push both hash
   tags. `docker buildx bake -f docker/docker-bake.hcl bases-push` is the
   equivalent bake target. Tags are immutable per input hash; no `latest` tag
   is produced. `--dry-run` prints the two bake push commands without
   contacting a registry.
5. Consumers either pull the hash-tagged bases implicitly via `FROM` (manual
   or local pulls require `docker login ghcr.io` because the base packages are
   private) or build them locally with step 1 for offline use.

## Precompiled extension wheel

`docker/scripts/precompiled_wheel.py` builds, exports, verifies and (optionally)
publishes the extension wheel produced by `csrc-build` (the native `.so`
extensions + generated `triton_kernels` Python files), consumed through the
fork's existing `VLLM_USE_PRECOMPILED` path.

The artefact key (`sha256-<16 hex>`) is derived from:

- the base-image hash tag (CUDA/Python/torch/toolchain/requirements pins),
- `TORCH_CUDA_ARCH_LIST` (default `6.1+PTX`),
- the normalised `csrc-build` stage text in `Dockerfile.pascal` (copy list,
  env flags, build command; comments stripped),
- contents of `csrc/`, `cmake/`, `CMakeLists.txt`, `setup.py`,
  `vllm/envs.py`, `vllm/__init__.py`.

Any change to those inputs produces a new key; an old artefact is never
reused (the container build also verifies `manifest.json`'s key equals the
`PRECOMPILED_WHEEL_KEY` build arg). Python-only changes under `vllm/` (other
than `envs.py`/`__init__.py`) do **not** invalidate the artefact.

Local artefact location (gitignored, excluded from the main build context):

```text
docker/precompiled/<native-key>/
  vllm-0.0.0+csrc.build-cp312-cp312-linux_x86_64.whl
  manifest.json
```

The same content is loaded as an OCI image
`ghcr.io/ggeorgovassilis/vllm-pascal-extension:<native-key>`;
`Dockerfile.pascal`'s `wheel-precompiled` stage copies
`/precompiled/{manifest.json,*.whl}` from it. The artefact image is consumed
locally (`--load` by the build script) or pulled by tag when published.

Commands:

```bash
python3 docker/scripts/precompiled_wheel.py key          # current native key
python3 docker/scripts/precompiled_wheel.py image-ref    # artefact image ref for current key
python3 docker/scripts/precompiled_wheel.py build        # build wheel, write local dir, load artefact image
python3 docker/scripts/precompiled_wheel.py verify       # verify manifest/wheel/image for current key
python3 docker/scripts/precompiled_wheel.py publish      # push artefact image to registry
python3 docker/scripts/precompiled_wheel.py build --no-cache  # force cold native rebuild of the artefact
python3 docker/scripts/precompiled_wheel.py build --pull-bases  # allow BuildKit to pull missing base images
python3 docker/scripts/precompiled_wheel.py build --pull-bases --max-jobs 2 --nvcc-threads 1  # cap compile parallelism
```

`build` requires the pinned base images to exist locally unless `--pull-bases`
is passed, in which case BuildKit pulls missing bases from the registry (the
release workflow uses `--pull-bases` in its `ensure-extension` job).
`--max-jobs` and `--nvcc-threads` are optional and forwarded as the
`MAX_JOBS` / `NVCC_THREADS` build args to the `precompiled-wheel-export`
target; when omitted, the Dockerfile defaults are used.

Consume it locally without compiling (`csrc-build` is not in this chain):

```bash
NATIVE_KEY="$(python3 docker/scripts/precompiled_wheel.py key)"
NATIVE_KEY="$NATIVE_KEY" docker buildx bake -f docker/docker-bake.hcl pascal-precompiled
# or:
NATIVE_KEY="$NATIVE_KEY" docker buildx bake -f docker/docker-bake.hcl pascal-precompiled --no-cache   # cold app test
# plain docker build (pass both args explicitly):
docker build -f docker/Dockerfile.pascal --target runtime-precompiled \
  --build-arg PRECOMPILED_WHEEL_KEY="$NATIVE_KEY" \
  --build-arg PRECOMPILED_EXTENSION_IMAGE="ghcr.io/ggeorgovassilis/vllm-pascal-extension:$NATIVE_KEY" \
  -t vllm-pascal:5-sm61 .
```

`docker/scripts/build_pascal.sh` auto-selects `pascal-precompiled` when the
artefact image for the current key exists locally, and otherwise falls back to
the source `pascal` target. `--precompiled` requires the artefact (use
`--pull` to allow pulling from a registry); `--source` forces compilation.
If no artefact is available, the source build remains fully supported
(`csrc-build` compiles with ccache and cache mounts).

`wheel-precompiled` inherits `RUNTIME_BASE_IMAGE` (not `BUILD_BASE_IMAGE`) and
installs only the minimal Python build frontend needed to assemble the full
wheel from the precompiled extension artifact (`setuptools>=77.0.3,<81.0.0`,
`wheel`, `setuptools-scm>=8`, `grpcio-tools==1.78.0` with the repository's
`protobuf` constraint) plus `git`, which setuptools-scm uses to include tracked
package data (chat templates, the gRPC `.proto`, config JSON/README files) in
the wheel. It generates the gRPC proto modules during the wheel build and needs
no CUDA compiler or toolchain. Python-only/precompiled releases therefore do
not pull the 33 GB `BUILD_BASE_IMAGE`; that base is only needed by the
source-compile stages (`csrc-build`, `wheel` and the source `runtime`/`test`
chain).

**Publishing workflow:**

1. Ensure base images are present (`base_images.py build`).
2. `python3 docker/scripts/precompiled_wheel.py build` then `verify` (artefact
   dir + local image).
3. `docker login ghcr.io` with a token that can write packages, then
   `python3 docker/scripts/precompiled_wheel.py publish` (pushes
   `ghcr.io/ggeorgovassilis/vllm-pascal-extension:<native-key>`). The image is
   immutable per native key; rebuild when native inputs or the base tag change.
   `--dry-run` prints the buildx push command without contacting a registry.
4. Consumers can keep using `build_pascal.sh` after `docker pull` of the keyed
   image, or pass `PRECOMPILED_EXTENSION_IMAGE=...:<native-key>`; the build
   still validates the manifest key against the source tree.

## Release tagging procedure

Release tags are created on commits that are already merged into `main` and
validated on real `sm_61` hardware (for example `frankenrig`). Use annotated
SemVer 2.0 tags that are PEP 440-compatible so `setuptools-scm` derives
`vllm.__version__` without `VLLM_VERSION_OVERRIDE`:

| Tag form | Example | `vllm.__version__` | GitHub Release |
|---|---|---|---|
| `vMAJOR.MINOR.PATCH` | `v0.1.0` | `0.1.0` | stable |
| `vMAJOR.MINOR.PATCH-rc.N` | `v0.1.0-rc.1` | `0.1.0rc1` | pre-release |

Rules:

- Create **annotated** tags (`git tag -a`) on a commit already merged into
  `main`; the workflow rejects lightweight tags, malformed tags and commits
  that are not ancestors of `origin/main`.
- Never re-tag or force-push an existing stable tag. To fix a bad release,
  publish a new patch version.
- Avoid non-PEP-440 suffixes (for example `-pascal.1`); the `validate` job only
  accepts `vMAJOR.MINOR.PATCH` and `vMAJOR.MINOR.PATCH-rc.N`, and
  `setuptools-scm` cannot produce a clean PEP 440 version from other suffixes.
- Pre-releases (`vX.Y.Z-rc.N`) are for validation; they never move the
  floating `latest`, `sm61` or `vX.Y` tags. Tag the stable `vX.Y.Z` only after
  the candidate has been validated.

Example:

```bash
git checkout main
git pull --ff-only
git tag -a vX.Y.Z -m "Release vX.Y.Z"
git push origin vX.Y.Z
```

Pushing the tag only creates the tag in the repository; it does not trigger any
workflow. After pushing an annotated tag on merged `main`, start the
[release workflow](#release-workflow) manually via `workflow_dispatch`, for
example:

```bash
gh workflow run release.yml --ref main -f tag=vX.Y.Z
```

The same run is available in the GitHub Actions UI under **Release -> Run
workflow** (choose the `tag`, and optionally set `dry_run=true` or
`draft=true`). The annotated tag must already exist in the repository.

## Release workflow

[`.github/workflows/release.yml`](../.github/workflows/release.yml) validates
the tag, ensures the hash-keyed cache images exist, builds, smoke-tests and
pushes the release image, and creates the GitHub Release.

Triggers:

- `workflow_dispatch` only (manual runs; tag pushes do not trigger the
  workflow). Inputs:

| Input | Type | Default | Meaning |
|---|---|---|---|
| `tag` | string, required | — | release tag to validate and publish (e.g. `v0.1.0` or `v0.1.0-rc.1`) |
| `dry_run` | boolean | `false` | validate, build and smoke-test without pushing images or creating/editing a release |
| `draft` | boolean | `false` | create or update the GitHub Release as a draft |

The workflow has five jobs:

1. **`validate`** (`ubuntu-24.04`): resolves the tag, checks that it is an
   annotated tag on an ancestor of `origin/main`, runs
   `python3 docker/scripts/base_images.py check`, and computes the PEP 440
   version, `is_prerelease`, `BASE_TAG`, `NATIVE_KEY`, previous release tag
   and image tags.
2. **`ensure-bases`**: checks GHCR for the hash-keyed
   `ghcr.io/ggeorgovassilis/vllm-pascal-build-base:<BASE_TAG>` and
   `ghcr.io/ggeorgovassilis/vllm-pascal-runtime-base:<BASE_TAG>` images with
   `docker buildx imagetools inspect`; when present the build is skipped,
   otherwise only the missing bases are built and pushed via the
   `pascal-build-base-push` / `pascal-runtime-base-push` bake targets.
3. **`ensure-extension`**: checks GHCR for
   `ghcr.io/ggeorgovassilis/vllm-pascal-extension:<NATIVE_KEY>`; when missing
   it runs
   `python3 docker/scripts/precompiled_wheel.py build --pull-bases --max-jobs 2 --nvcc-threads 1`
   followed by `python3 docker/scripts/precompiled_wheel.py publish`.
4. **`build-and-push-release`**: builds `Dockerfile.pascal` target
   `runtime-precompiled` for `linux/amd64` from the pinned `RUNTIME_BASE_IMAGE`
   and the precompiled extension (`PRECOMPILED_EXTENSION_IMAGE` /
   `PRECOMPILED_WHEEL_KEY`) with `SETUPTOOLS_SCM_PRETEND_VERSION` set to the
   release version and `TORCH_CUDA_ARCH_LIST=6.1+PTX`. It does not pass
   `BUILD_BASE_IMAGE`, because `wheel-precompiled` inherits the runtime base and
   installs only a minimal Python build frontend. It runs two GPU-free smoke
   checks: the existing `vllm.__version__` check
   (`docker run --rm <image> /opt/venv/bin/python -c 'import vllm; print(vllm.__version__)'`),
   which fails unless `vllm.__version__` matches the version derived from the
   tag, and a third-party notices check verifying the NVIDIA CUDA
   copyright/license files, PyTorch wheel license metadata and NVIDIA pip-wheel
   license files are present (see
   [Licensing and third-party notices](#licensing-and-third-party-notices)). It
   then pushes the image with the [tag scheme](#tag-scheme), OCI labels,
   BuildKit provenance (`mode=min`) and SBOM (`sbom: true`), and records the
   immutable digest.
5. **`create-release`** (`ubuntu-24.04`): collects merged pull requests and
   closed issues, requests GitHub's generated notes (categorised by
   [`.github/release.yml`](../.github/release.yml)), collects commits since
   the previous release tag (or the latest 200 non-merge commits for a first
   release), and assembles the notes with
   `.github/scripts/generate_release_notes.py`. The release is marked
   pre-release for `vX.Y.Z-rc.N`; if a release for the tag already exists it is
   edited in place.

The base and extension cache images are keyed by their inputs (`BASE_TAG` from
`docker/scripts/base_images.py`, `NATIVE_KEY` from
`docker/scripts/precompiled_wheel.py`). A release that leaves the native inputs
and dependency pins unchanged reuses them and only rebuilds the small vLLM
wheel/runtime layer; a changed base tag or native key builds and publishes new
cache images on first use. They can be pre-seeded outside a release run with
`python3 docker/scripts/base_images.py build --push` and
`python3 docker/scripts/precompiled_wheel.py build --pull-bases` followed by
`python3 docker/scripts/precompiled_wheel.py publish`.

**Release notes.** `.github/scripts/generate_release_notes.py` writes two
sections:

- **AI-Generated Executive Summary**: best-effort summary from the GitHub
  Models API. Failures (missing token, rate limit, network error) log a warning
  and emit a placeholder so the release is never blocked.
- **Deterministic Structured Changelog**: GitHub-generated notes grouped by
  [`.github/release.yml`](../.github/release.yml), merged pull requests, closed
  issues, upstream `vllm-project/vllm#N` backport references, the commit list
  since the previous tag, and an **Artifact & Verification** block with the
  immutable image tag/digest, published tags, `vllm.__version__`, commit,
  `BASE_TAG`, `NATIVE_KEY`, `torch==2.10.0+cu126`, CUDA `12.9.1`,
  `TORCH_CUDA_ARCH_LIST=6.1+PTX` and the GitHub compare link.

**Dry runs and drafts.** With `dry_run=true` the workflow validates, checks the
cache images, builds the runtime image locally, runs the version and
third-party notices smoke checks and generates the release notes, then prints
the planned tags and notes to the GitHub Actions step summary. It does not
push images or create/edit the GitHub Release. Because a dry run never builds
or pushes cache images, the
`ensure-bases` and `ensure-extension` jobs fail with a clear error if the
required base/extension images are missing from GHCR; publish them first (run
the workflow for the tag without `dry_run`, or pre-seed them as above), then
re-run the dry run. With `draft=true` the workflow creates or updates the
GitHub Release as a draft; image publishing is unaffected.

### Pre-commit workflow

[`.github/workflows/pre-commit.yml`](../.github/workflows/pre-commit.yml) is
manual-only via `workflow_dispatch`; it has no automatic `pull_request` or
`push` triggers. `release.yml` is likewise `workflow_dispatch` only. Run
pre-commit manually before tagging or releasing, for example
`gh workflow run pre-commit.yml --ref main` or locally
`pre-commit run --all-files --hook-stage manual`. The pre-commit workflow is
not wired as a gate inside `release.yml`, so existing release tag trees can
still be built and released.

**Permissions.** The workflow declares top-level `permissions: {}` and grants
each job only what it needs: `contents: read` for validation, cache and build
jobs; `packages: write` for GHCR pushes; `id-token: write` for the release
image build; and `contents: write`, `issues: read`, `pull-requests: read` and
`models: read` for release creation.

### Build runner

All release jobs run on the stock GitHub-hosted Ubuntu 24.04 LTS runner
(`ubuntu-24.04`: 4 vCPU, 16 GB RAM, standard runner storage). The
`ensure-bases`, `ensure-extension` and `build-and-push-release` jobs first run a
disk-reclaim step gated on `runner.environment == 'github-hosted'`.

The hash-keyed base and extension cache images are large and are published to
GHCR on first use for a new `BASE_TAG`/`NATIVE_KEY`; later Python-only releases
reuse them. Pre-seeding them is optional if the first build is too large for
the standard runner:

```bash
python3 docker/scripts/base_images.py build --push
python3 docker/scripts/precompiled_wheel.py build --pull-bases
python3 docker/scripts/precompiled_wheel.py publish
```

The stock `ubuntu-24.04` release runner caps the extension compile at
`MAX_JOBS=2` and `NVCC_THREADS=1` in the `ensure-extension` job because the
Dockerfile defaults (`MAX_JOBS=16`) can exhaust the runner's 16 GB RAM and
kill the hosted runner during the native extension build.

### Release-note labels and configuration

[`.github/release.yml`](../.github/release.yml) configures the GitHub-generated
release notes used by the `create-release` job. Create and apply these topic
labels to issues and pull requests:

| Category | Labels |
|---|---|
| Pascal Attention & Kernels | `attention`, `kernels` |
| Quantization & Offloading | `quantization`, `offloading` |
| Model Support & Recipes | `models`, `recipes` |
| Bug Fixes | `bug` |
| Docker, Build & CI | `docker`, `build`, `ci` |
| Documentation | `documentation` |
| Other Changes | `*` (unlabelled items fall through here) |

Items labelled `ignore-for-release` are excluded from the notes. Unlabelled
items, or items with labels not listed above, fall through to **Other
Changes**.

The AI summary is optional and configurable with repository variables and
secrets:

| Name | Kind | Default | Notes |
|---|---|---|---|
| `AI_SUMMARY_MODEL` | variable | `openai/gpt-4o-mini` | GitHub Models model name |
| `AI_SUMMARY_ENDPOINT` | variable | `https://models.github.ai/inference/chat/completions` | chat-completions endpoint |
| `AI_SUMMARY_TOKEN` | secret | `GITHUB_TOKEN` | token for the AI call; the fallback `GITHUB_TOKEN` needs `models: read` (granted to `create-release`) |

AI-summary failures are non-blocking: a warning is logged and a placeholder
summary is published alongside the deterministic changelog.

## Runtime image defaults

| Argument | Default | Notes |
|---|---|---|
| `BUILD_BASE_IMAGE` | `ghcr.io/ggeorgovassilis/vllm-pascal-build-base:sha256-39ad81479a7374f5` | hash-tagged pinned build base; only used by the source-compile stages (`csrc-build`, `wheel`, source `runtime`/`test`); `runtime-precompiled`/`test-precompiled` never reference it |
| `RUNTIME_BASE_IMAGE` | `ghcr.io/ggeorgovassilis/vllm-pascal-runtime-base:sha256-39ad81479a7374f5` | hash-tagged pinned runtime base; inherited by all runtime stages, including `runtime-precompiled`/`test-precompiled` |
| `CUDA_VERSION` | `12.9.1` | CUDA toolkit/devel base for compiling `6.1+PTX` extensions; PyTorch wheels come from the cu126 index (`torch 2.10.0+cu126`), which has `sm_60`/`sm_61` kernels |
| `PYTHON_VERSION` | `3.12` | |
| `TORCH_VERSION` / `TORCHVISION_VERSION` / `TORCHAUDIO_VERSION` | `2.10.0` / `0.25.0` / `2.10.0` | Matches repo pins |
| `TORCH_CUDA_ARCH_LIST` | `6.1+PTX` | `sm_61` SASS + `compute_61` PTX only |
| `MAX_JOBS` | `16` | Ninja jobs |
| `NVCC_THREADS` | `1` | `num_jobs = MAX_JOBS // NVCC_THREADS`; also passed to nvcc `--threads` |
| `CCACHE_CACHE_ID` | `vllm-pascal-ccache` | override the ccache mount id |
| `DEPS_CACHE_ID` | `vllm-pascal-deps` | FetchContent dir mount; override the deps mount id |

The default image contains no pytest/test extras. Targeting `6.1` selects the
fork's Pascal build path, which skips FlashMLA, QuTLASS, vllm-flash-attn and
FA2/FA3/FA4; this recipe also never builds DeepGEMM/DeepEP or installs
FlashInfer cubin/jit-cache artefacts.

## Optional test image

```bash
docker build -f docker/Dockerfile.pascal --target test -t vllm-pascal:5-sm61-test .
# or: docker buildx bake -f docker/docker-bake.hcl test
# or with the precompiled extension: docker/scripts/build_pascal.sh --test
docker run --gpus all --rm vllm-pascal:5-sm61-test \
  python -m pytest -q tests/test_logger.py tests/v1/logits_processors/test_no_repeat_ngram.py
```

This target is intentionally slim: it adds only `libxcb1` and the pinned
`pytest==8.3.5` / `tblib==3.1.0` subset (same pins as `requirements/test.txt`)
before copying `tests/` and `pyproject.toml`. It does **not** install the full
suite dependencies from `requirements/test.txt` (mteb, terratorch, torchgeo,
lm-eval, ...); install those separately if you need the whole test suite.
The fast subset above requires `--gpus all` because `VllmConfig()` infers the
device by querying the platform.

## Smoke run

The image targets only Pascal `sm_61` (plus `compute_61` PTX), so it does not
contain FlashAttention/FlashInfer kernels. On a true Pascal GPU the fork's
default attention priority is `CUDA_PAGED_ATTN` → `TRITON_ATTN`. On a
non-Pascal host, platform selection may otherwise pick `FLASH_ATTN`
(unavailable in this image), so pass an explicit Pascal-safe backend:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    dtype="half",
    enforce_eager=True,
    max_model_len=2048,
    max_num_seqs=1,
    enable_prefix_caching=False,
    enable_chunked_prefill=False,
    attention_backend="TRITON_ATTN",  # only needed on non-Pascal hosts
)
out = llm.chat([{"role": "user", "content": "hi"}], SamplingParams(temperature=0, max_tokens=64))
print(out[0].outputs[0].text)
```

This is a runtime flag/documentation note only; no engine code is changed.

## Caching and incremental rebuilds

- `csrc-build` copies only `setup.py`, `CMakeLists.txt`, `cmake/`, `csrc/`,
  `vllm/envs.py`, `vllm/__init__.py`, `README.md`, `LICENSE`. Python-only
  changes skip this stage entirely.
- `ccache` is installed in the build base and wired in by `setup.py` as the
  CMake compiler launcher for C, C++ and CUDA. Its cache lives in a BuildKit
  cache mount (`id=vllm-pascal-ccache`), together with pip
  (`vllm-pascal-pip`) and FetchContent dependencies (`vllm-pascal-deps`).
  Override the mount ids with `CCACHE_CACHE_ID` / `DEPS_CACHE_ID` to use fresh
  caches.
- The extension wheel from `csrc-build` is consumed by the `wheel` stage via
  `VLLM_USE_PRECOMPILED`, so a Python-only change does not recompile anything.
- `wheel-precompiled` inherits `runtime-base` (not the build base) and installs
  only the minimal Python build frontend (`setuptools`, `wheel`,
  `setuptools-scm`, `grpcio-tools` plus the repository's `protobuf` constraint,
  and `git` for setuptools-scm file discovery) to assemble the full wheel from
  the precompiled extension artifact, including the generated gRPC proto
  modules and tracked package data. Python-only/precompiled targets never pull
  `BUILD_BASE_IMAGE`; it is only used by `csrc-build`, the source `wheel` stage
  and the source `runtime`/`test` chain.
- The final runtime image inherits `runtime-base` and adds only the vLLM wheel
  layer; it does not copy the build virtualenv.
- Native builds are CPU-bound; tune `MAX_JOBS` / `NVCC_THREADS` to the host
  (`num_jobs = MAX_JOBS // NVCC_THREADS`) and allow enough RAM for the chosen
  parallelism.

## Caveats

- Use cu126 PyTorch wheels on Pascal; `2.10.0+cu129` ships `sm_70+` kernels only.
- The image targets `sm_61` only and skips FlashAttention, FlashInfer,
  FlashMLA, QuTLASS, vllm-flash-attn and FA2/FA3/FA4. No DeepGEMM/DeepEP build
  or FlashInfer cubin/JIT-cache artefacts are installed.
- The default image has no pytest; the optional test target adds a pinned
  pytest subset only, not the full `requirements/test.txt` suite.
- Local build and publish helpers are run from the host; local helpers push to
  an external registry only when you explicitly log in and run a publish step.
  The [release workflow](#release-workflow) is the automated publisher for
  release images and cache images.
- The base images and precompiled extension artefact are large; pulling or
  pushing them is the main network cost when they are not local.
