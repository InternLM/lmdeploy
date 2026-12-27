#!/usr/bin/env bash
set -euo pipefail

operation=${1:?Usage: publish_cuda13_patch.sh base|patch}
case "$operation" in
    base|patch) ;;
    *) echo "Unknown operation: $operation" >&2; exit 2 ;;
esac
: "${PATCH_REPO:?Set PATCH_REPO to an explicit internal candidate repository, without a tag}"
registry=${PATCH_REPO%%/*}
if [[ ! "$PATCH_REPO" =~ ^[a-z0-9.-]+(:[0-9]+)?(/[a-z0-9._-]+)+$ ||
      ( "$registry" != localhost && "$registry" != *.* && "$registry" != *:* ) ]]; then
    echo "Invalid patch repository: $PATCH_REPO" >&2
    exit 2
fi

megamoe_suffix=
megamoe="${MEGAMOE:-true}"
case "$megamoe" in
    true)  base_target=patch-base-megamoe ;;
    false) base_target=patch-base; megamoe_suffix=-no-megamoe ;;
    *) echo "MEGAMOE must be true or false" >&2; exit 2 ;;
esac
wheel_target=patch-wheel-turbomind
backend_suffix=
native_cache=()
turbomind_mode=${TURBOMIND_MODE:-auto}
if [[ "$operation" == patch ]]; then
    case "$turbomind_mode" in
        auto) ;;
        rebuild) native_cache+=(--no-cache-filter patch-turbomind) ;;
        disabled) wheel_target=patch-wheel-pytorch; backend_suffix=-pytorch ;;
        *) echo "Unsupported TurboMind mode: $turbomind_mode" >&2; exit 2 ;;
    esac
fi

cache_mode=${PATCH_CACHE_MODE:-builder}
case "$cache_mode" in
    registry|builder) ;;
    *) echo "Unsupported patch cache mode: $cache_mode" >&2; exit 2 ;;
esac

sha=$(git rev-parse HEAD)
platform=linux/amd64
cuda=cu130
base_build_args=(--build-arg DEEPGEMM_BUILDER_STAGE=thirdparty-wheels --build-arg DG_FORCE_BUILD=1)
# Hash tracked inputs from the release commit, never the checkout's local edits.
base_key=$(
    {
        printf '%s\n' "$platform" "$cuda" "$base_target" "${base_build_args[@]}"
        git ls-tree -r "$sha" -- .dockerignore requirements requirements_cuda.txt \
            docker/Dockerfile docker/install.sh docker/prepare_3rdparty_wheel.sh docker/flashkda \
            docker/build_deepgemm_mega.sh docker/check_deepgemm_mega.py docker/cuda13_patch_abi.py
    } | sha256sum | cut -d ' ' -f 1
)
base_tag="$PATCH_REPO:base-h200-$base_key"
base_cache_from=()
base_cache_to=()
wheel_cache_args=()
if [[ "$cache_mode" == registry ]]; then
    base_cache="$PATCH_REPO:cache-$base_target"
    wheel_cache="$PATCH_REPO:cache-$wheel_target"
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
elif ! grep -iq 'manifest unknown' "$tmp/inspect-error" && ! grep -Fq "$base_tag: not found" "$tmp/inspect-error"; then
    cat "$tmp/inspect-error" >&2
    exit 1
fi

if [[ "$operation" == patch && -z "$base_digest" ]]; then
    echo "Base image for $sha has not been published. Run the CUDA 13 H200 patch base workflow for this commit and MegaMoE setting, then retry." >&2
    exit 1
fi

if [[ "$operation" == patch || -z "$base_digest" ]]; then
    mkdir "$tmp/source"
    git archive "$sha" | tar -x -C "$tmp/source"
    build=(docker buildx build --progress=plain --platform "$platform"
           --file "$tmp/source/docker/Dockerfile" --build-arg "CUDA_VERSION=$cuda"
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

base_image="$PATCH_REPO@$base_digest"
printf 'Base image %s\n' "$base_image"
if [[ "$operation" == patch ]]; then
    short_sha=$(git rev-parse --short=8 "$sha")
    lmdeploy_version=$(git show "$sha:lmdeploy/version.py" |
        sed -nE "s/^[[:space:]]*__version__[[:space:]]*=[[:space:]]*'([^']+)'.*/\1/p")
    if [[ ! "$lmdeploy_version" =~ ^[0-9][a-zA-Z0-9._+-]*$ ]]; then
        echo "Could not identify the LMDeploy version in $sha" >&2
        exit 1
    fi
    router_requirements=requirements/docker/router.txt
    if git cat-file -e "$sha:$router_requirements" 2>/dev/null; then
        router_version=$(git show "$sha:$router_requirements" |
            sed -nE 's|^lmdeploy-router[[:space:]]+@[[:space:]]+[^[:space:]]*/lmdeploy_router-([^/-]+)-[^[:space:]]+\.whl.*|\1|p')
    else
        router_version=$(git show "$sha:docker/prepare_3rdparty_wheel.sh" | sed -n 's/^ROUTER_VERSION=//p')
    fi
    if [[ ! "$router_version" =~ ^[0-9][a-zA-Z0-9._+-]*$ ]]; then
        echo "Could not identify a pinned Router wheel version in $sha" >&2
        exit 1
    fi
    build_date=$(TZ=Asia/Shanghai date +%Y%m%d)
    candidate_tag="$PATCH_REPO:v${lmdeploy_version//+/_}-main-$short_sha-cu13.0"
    candidate_tag+="-router${router_version//+/_}$backend_suffix$megamoe_suffix-$build_date"
    "${build[@]}" --target patch-release \
        --build-arg "PATCH_BASE=$base_image" \
        --build-arg "PATCH_WHEEL=$wheel_target" \
        "${native_cache[@]}" \
        "${wheel_cache_args[@]}" \
        --label "org.opencontainers.image.revision=$sha" \
        --label "org.opencontainers.image.version=$lmdeploy_version" \
        --label "org.opencontainers.image.base.digest=$base_digest" \
        --label "org.lmdeploy.router.version=$router_version" \
        --label "org.lmdeploy.deepgemm-mega.enabled=$megamoe" \
        --tag "$candidate_tag" "$tmp/source"
    candidate_digest=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["containerimage.digest"])' "$tmp/image.json")
    candidate_image="$PATCH_REPO@$candidate_digest"
    printf 'Candidate tag %s\nCandidate image %s\n' "$candidate_tag" "$candidate_image"
fi

if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    {
        printf 'Source commit `%s`\n\nBase image `%s`\n' "$sha" "$base_image"
        if [[ "$operation" == patch ]]; then
            printf '\nCandidate tag `%s`\n\nCandidate for manual H200 validation `%s`\n\nTurboMind mode `%s`, MegaMoE `%s`\n' \
                "$candidate_tag" "$candidate_image" "$turbomind_mode" "$megamoe"
        fi
    } >> "$GITHUB_STEP_SUMMARY"
fi
