#!/usr/bin/env bash
# Build only vLLM's FlashKDA extension, in a separate distribution from the FLA wheel.
set -euo pipefail

wheel_dir=$(realpath "${1:?wheel output directory required}")
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT
cp "$(dirname "$0")/setup.py" "$build_dir"
cd "$build_dir"

flashkda_rev=9d9e928edc42475a67a523dd37814540d105f51c
vllm_rev=5328ae2fefc42039c15e8ecae9aefb5587df8efd
git init -q FlashKDA
git -C FlashKDA remote add origin https://github.com/vllm-project/FlashKDA.git
git -C FlashKDA fetch --depth 1 origin "$flashkda_rev"
git -C FlashKDA checkout -q --detach FETCH_HEAD
git -C FlashKDA submodule update --init --depth 1 cutlass

# Use the registration TU from the same vLLM build used for validation.
mkdir -p csrc/core
for file in csrc/flashkda_registration.cpp csrc/core/registration.h LICENSE; do
    curl -fsSL --retry 3 "https://raw.githubusercontent.com/vllm-project/vllm/$vllm_rev/$file" -o "$file"
done
cp FlashKDA/LICENSE LICENSE-FlashKDA
cp FlashKDA/cutlass/LICENSE.txt LICENSE-CUTLASS

MAX_JOBS=2 python -m pip wheel --no-build-isolation --no-deps -w "$wheel_dir" .
