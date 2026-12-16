# CUDA 13 H200 patch images

The `publish-docker` workflow defaults to `full`. Its manual `patch` mode packages a selected `main` commit on top of a prebuilt CUDA 13 H200 dependency image and publishes the candidate to an internal Registry.

## Configure the A100 runner

- Set `LMDEPLOY_CUDA13_PATCH_REPOSITORY` to the internal image repository, including the Registry host and omitting the tag. Setting it enables automatic dependency builds on `main`.
- The workflow uses `INNER_DOCKER_REGISTRY`, `CLUSTER_DOCKERHUB_USERNAME`, and `CLUSTER_DOCKERHUB_TOKEN` for login. The repository host must match `INNER_DOCKER_REGISTRY`. Set `LMDEPLOY_CUDA13_PATCH_NO_PROXY` to a comma-separated list of any additional internal Registry authentication hosts that require a direct connection.
- The default runner label is `linux-a100-s2`. Override it with `LMDEPLOY_A100_RUNNER_LABEL` if needed. The default cache lives on the selected builder. Set `LMDEPLOY_CUDA13_PATCH_CACHE_MODE` to `registry` to use a Buildx builder with Registry cache export.
- For an uncached build, the runner and BuildKit need access to the CUDA base images, package repositories, and pinned third-party downloads used by `docker/Dockerfile`.

## Publish a patch

The CUDA full, dev, and patch image builds share the Mooncake and Router pins in `requirements/docker/`. Those files are part of the patch dependency base inputs.

The `CUDA 13 H200 patch base` workflow builds the dependency image with the SM90 DeepGEMM MegaMoE provider when tracked dependency inputs change on `main`. Its manual entry accepts a commit from `main` and can build either dependency variant.

In `publish-docker`, select `build_mode=patch` and set `repo_ref` to the desired `main` commit. The publisher derives a `base-h200-<input-hash>` tag from the commit's build inputs and uses its Registry digest to assemble the patch. The base workflow reuses an existing digest and builds only when that input hash has no published image. For a missing base, run `CUDA 13 H200 patch base` for the same commit and MegaMoE setting before retrying.

`turbomind=auto` reuses the SM90a build when the native inputs and native ABI match. The native ABI covers CUDA, the machine architecture, NCCL, and Python. A Torch-only change in the runtime ABI leaves the native cache reusable. Choose `rebuild` to rerun native compilation or `disabled` for a PyTorch-only image. Patch releases use the MegaMoE base by default. Use `deepgemm_megamoe=false` for a candidate with the standard DeepGEMM provider only.

The standard tag is `v<version>-main-<short-sha>-cu13.0-router<router-version>-YYYYMMDD`. The publisher reads both versions from the selected commit. Git uses at least eight hexadecimal digits for the unique abbreviated commit. The date uses Asia/Shanghai time. The `-pytorch` and `-no-megamoe` qualifiers identify the respective alternative variants. Rebuilding the same commit and variant on the same day updates its tag. The job summary reports the immutable candidate digest, and the image labels identify the LMDeploy version, full source SHA, and base digest.

## Inspect installed dependencies

Pass a base or patch image tag or digest to read its installed package versions, Python version, and CUDA build ABI. The inspection runs with container networking disabled and produces JSON. A package with a `null` value is absent from the image.

```bash
docker/inspect_image_dependencies.sh "$BASE_IMAGE" > dependencies.json
```

## Verify on H200

Set `CANDIDATE_IMAGE` to the candidate's full `repository@sha256:…` reference. Pull it from the internal Registry and run the dependency check with the network disabled.

```bash
docker pull "$CANDIDATE_IMAGE"
docker run --rm --gpus all --network none --entrypoint python \
  -v "$PWD/docker/check_cuda13_patch.py:/check_cuda13_patch.py:ro" \
  "$CANDIDATE_IMAGE" /check_cuda13_patch.py --turbomind enabled --megamoe
```

Use `--turbomind disabled` for a PyTorch-only candidate. For a `-no-megamoe` candidate, omit `--megamoe`. Run a minimal generation with a local model for each backend being validated.
