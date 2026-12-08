#!/usr/bin/env bash
set -euo pipefail

operation=${1:?Usage: publish_cuda13_pilot.sh base|patch}
case "$operation" in
    base|patch) ;;
    *) echo "Unknown operation: $operation" >&2; exit 2 ;;
esac
: "${PILOT_REPO:?Set PILOT_REPO to an explicit internal candidate repository, without a tag}"
if [[ ! "$PILOT_REPO" =~ ^[a-z0-9.-]+(:[0-9]+)?(/[a-z0-9._-]+)+$ ]]; then
    echo "Invalid pilot repository: $PILOT_REPO" >&2
    exit 2
fi
: "${PILOT_121_ENVIRONMENT:?Set the pinned A100 toolchain image}"
: "${PILOT_121_INPUTS:?Set the pinned A100 input image}"
for image in "$PILOT_121_ENVIRONMENT" "$PILOT_121_INPUTS"; do
    if [[ "$image" != "$PILOT_REPO"@* || ! "${image##*@}" =~ ^sha256:[0-9a-f]{64}$ ]]; then
        echo 'Both A100 inputs must be pinned by digest in the pilot repository.' >&2
        exit 2
    fi
done

case "${MEGAMOE:-false}" in
    false) base_target=pilot-base ;;
    true)  base_target=pilot-base-megamoe ;;
    *) echo "MEGAMOE must be true or false" >&2; exit 2 ;;
esac
wheel_target=pilot-wheel-turbomind
native_cache=()
turbomind_mode=${TURBOMIND_MODE:-auto}
if [[ "$operation" == patch ]]; then
    case "$turbomind_mode" in
        auto) ;;
        rebuild) native_cache+=(--no-cache-filter pilot-turbomind) ;;
        disabled) wheel_target=pilot-wheel-pytorch ;;
        *) echo "Unsupported TurboMind mode: $turbomind_mode" >&2; exit 2 ;;
    esac
    image_tag=${IMAGE_TAG:-trial}
    if [[ ! "$image_tag" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,47}$ ]]; then
        echo "Invalid or too long pilot image tag: $image_tag" >&2
        exit 2
    fi
fi

cache_mode=${PILOT_CACHE_MODE:-registry}
case "$cache_mode" in
    registry|builder) ;;
    *) echo "Unsupported pilot cache mode: $cache_mode" >&2; exit 2 ;;
esac

sha=$(git rev-parse HEAD)
platform=linux/amd64
cuda=cu130
build_args=(--build-arg "CUDA_VERSION=$cuda"
            --build-arg "PILOT_121_ENVIRONMENT=$PILOT_121_ENVIRONMENT"
            --build-arg "PILOT_121_INPUTS=$PILOT_121_INPUTS")
base_build_args=(--build-arg DEEPGEMM_BUILDER_STAGE=thirdparty-wheels --build-arg DG_FORCE_BUILD=1)
# Hash tracked inputs from the release commit, never the checkout's local edits.
base_key=$(
    {
        printf '%s\n' "$platform" "$base_target" "${build_args[@]}" "${base_build_args[@]}"
        git ls-tree -r "$sha" -- .dockerignore requirements requirements_cuda.txt \
            docker/Dockerfile docker/install.sh docker/prepare_3rdparty_wheel.sh docker/flashkda \
            docker/build_deepgemm_mega.sh docker/check_deepgemm_mega.py docker/cuda13_pilot_abi.py
    } | sha256sum | cut -d ' ' -f 1
)
base_tag="$PILOT_REPO:base-h200-$base_key"
base_cache_from=()
base_cache_to=()
wheel_cache_args=()
if [[ "$cache_mode" == registry ]]; then
    base_cache="$PILOT_REPO:cache-$base_target"
    wheel_cache="$PILOT_REPO:cache-$wheel_target"
    base_cache_from+=(--cache-from "type=registry,ref=$base_cache")
    base_cache_to+=(--cache-to "type=registry,ref=$base_cache,mode=max")
    wheel_cache_args+=(--cache-from "type=registry,ref=$wheel_cache"
                       --cache-to "type=registry,ref=$wheel_cache,mode=max")
fi
printf 'Source commit %s\nBase tag %s\n' "$sha" "$base_tag"

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
base_digest=
if docker buildx imagetools inspect "$base_tag" --raw >"$tmp/base-manifest.json" 2>"$tmp/inspect-error"; then
    if [[ ! -s "$tmp/base-manifest.json" ]]; then
        echo "Registry returned an empty image manifest for $base_tag" >&2
        exit 1
    fi
    base_digest="sha256:$(sha256sum "$tmp/base-manifest.json" | cut -d ' ' -f 1)"
elif ! grep -Eiq 'manifest unknown|not found' "$tmp/inspect-error"; then
    cat "$tmp/inspect-error" >&2
    exit 1
fi

if [[ "$operation" == patch && -z "$base_digest" ]]; then
    echo "Base image for $sha has not been published. Run the CUDA 13 H200 pilot base workflow for this commit and MegaMoE setting, then retry." >&2
    exit 1
fi

if [[ "$operation" == patch || -z "$base_digest" ]]; then
    mkdir "$tmp/source"
    git archive "$sha" | tar -x -C "$tmp/source"
    build=(docker buildx build --progress=plain --platform "$platform"
           --file "$tmp/source/docker/Dockerfile" "${build_args[@]}"
           "${base_cache_from[@]}"
           --provenance=false --push --metadata-file "$tmp/image.json")
fi

if [[ "$operation" == base && -z "$base_digest" ]]; then
    "${build[@]}" --target "$base_target" \
        "${base_build_args[@]}" \
        "${base_cache_to[@]}" \
        --label "org.opencontainers.image.revision=$sha" \
        --tag "$base_tag" "$tmp/source"
    base_digest=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["containerimage.digest"])' "$tmp/image.json")
fi

base_image="$PILOT_REPO@$base_digest"
printf 'Base image %s\n' "$base_image"
if [[ "$operation" == patch ]]; then
    run_id=${GITHUB_RUN_ID:-$(date -u +%Y%m%d%H%M%S)}
    attempt=${GITHUB_RUN_ATTEMPT:-1}
    candidate_tag="$PILOT_REPO:candidate-$image_tag-${sha:0:12}-$run_id-$attempt"
    "${build[@]}" --target pilot-release \
        --build-arg "PILOT_BASE=$base_image" \
        --build-arg "PILOT_WHEEL=$wheel_target" \
        "${native_cache[@]}" \
        "${wheel_cache_args[@]}" \
        --label "org.opencontainers.image.revision=$sha" \
        --label "org.opencontainers.image.base.digest=$base_digest" \
        --tag "$candidate_tag" "$tmp/source"
    candidate_digest=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["containerimage.digest"])' "$tmp/image.json")
    candidate_image="$PILOT_REPO@$candidate_digest"
    printf 'Candidate tag %s\nCandidate image %s\n' "$candidate_tag" "$candidate_image"
fi

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    {
        printf 'Source commit `%s`\n\nBase image `%s`\n' "$sha" "$base_image"
        if [[ "$operation" == patch ]]; then
            printf '\nCandidate for manual H200 validation `%s`\n\nTurboMind mode `%s`, MegaMoE `%s`\n' \
                "$candidate_image" "$turbomind_mode" "${MEGAMOE:-false}"
        fi
    } >> "$GITHUB_STEP_SUMMARY"
fi

if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
    {
        printf 'source=%s\nbase_digest=%s\n' "$sha" "$base_digest"
        if [[ "$operation" == patch ]]; then
            printf 'candidate_digest=%s\n' "$candidate_digest"
        fi
    } >> "$GITHUB_OUTPUT"
fi
