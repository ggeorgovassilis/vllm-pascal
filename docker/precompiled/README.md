# Local precompiled Pascal extension artifacts

This directory holds locally built precompiled native-extension wheels and
their OCI artifact images, keyed by the hash of the native build inputs
(`csrc/`, `cmake/`, `CMakeLists.txt`, `setup.py`, `vllm/envs.py`,
`vllm/__init__.py`, `csrc-build` recipe, `6.1+PTX`, base-image tag).

Generated files live in `docker/precompiled/<native-key>/` and are gitignored:

```text
docker/precompiled/<native-key>/
  vllm-0.0.0+csrc.build-cp312-cp312-linux_x86_64.whl
  manifest.json
```

The same artifact is loaded/pushed as
`ghcr.io/ggeorgovassilis/vllm-pascal-extension:<native-key>`.

```bash
python3 docker/scripts/precompiled_wheel.py key        # current native key
python3 docker/scripts/precompiled_wheel.py build      # build wheel + load image
python3 docker/scripts/precompiled_wheel.py verify     # verify wheel/manifest/image
python3 docker/scripts/precompiled_wheel.py publish    # push image (not done locally)
```

`docker/scripts/build_pascal.sh` automatically uses this artifact when the
image for the current key exists locally; otherwise it falls back to compiling
`csrc-build` from source.
