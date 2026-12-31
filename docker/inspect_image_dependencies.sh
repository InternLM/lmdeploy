#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || "${1:-}" == -* ]]; then
    printf 'Usage: %s <image-tag-or-digest>\n' "${0##*/}" >&2
    exit 2
fi

image=$1
docker run --rm --network none --interactive --entrypoint python -- "$image" - "$image" <<'PYTHON'
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import re
import sys


key_packages = (
    "lmdeploy", "lmdeploy-router", "torch", "torchvision", "triton", "transformers",
    "cuda-bindings", "cuda-python", "cuda-tile", "nccl4py", "tilelang",
    "deepseek-recipe", "humming-kernels",
    "flashinfer-python", "flashinfer-cubin", "flashinfer-jit-cache", "flash-attn-3",
    "flash-linear-attention", "flash-kda", "lmdeploy-flashkda", "deep-ep", "deep-gemm",
    "deep-gemm-mega", "mooncake-transfer-engine", "mooncake-transfer-engine-cuda13",
    "runai-model-streamer", "runai-model-streamer-s3", "safetensors", "dlslime",
)
installed = {}
for package in distributions():
    name = package.metadata.get("Name")
    if name:
        canonical_name = re.sub(r"[-_.]+", "-", name).lower()
        installed.setdefault(canonical_name, package.version)

versions = {name: installed.get(name) for name in key_packages}
versions.update({name: installed[name] for name in installed if name.startswith("nvidia-")})

abi_path = Path("/etc/lmdeploy-build-abi.json")
abi = json.loads(abi_path.read_text()) if abi_path.is_file() else None
print(json.dumps({
    "image": sys.argv[1],
    "architecture": platform.machine(),
    "python": platform.python_version(),
    "cuda": os.getenv("CUDA_VERSION") or (abi or {}).get("cuda"),
    "build_abi": abi,
    "packages": versions,
}, indent=2, sort_keys=True))
PYTHON
