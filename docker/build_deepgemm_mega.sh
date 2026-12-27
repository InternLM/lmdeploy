#!/bin/bash
# Build against the newer stable-ABI headers while linking the image's selected Torch.
set -euo pipefail

revision=${1:?Pass a published DeepLink-org/DeepGEMM-MegaMoE adaptation commit}
wheel_dir=${2:?Pass a wheel output directory}
if [[ ! "$revision" =~ ^[[:xdigit:]]{40}$ ]]; then
    echo 'DeepGEMM-MegaMoE requires a full 40-character source commit' >&2
    exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python -m pip download --no-deps --only-binary=:all: 'torch==2.14.0+cu130' \
    --index-url "https://download.pytorch.org/whl/${PYTORCH_CUDA_VERSION}" -d "$tmp"
python - "$tmp" <<'PY'
from pathlib import Path
import sys
import zipfile

dest = Path(sys.argv[1])
wheel, = dest.glob('torch-*.whl')
with zipfile.ZipFile(wheel) as z:
    headers = [name for name in z.namelist() if name.startswith('torch/include/')]
    assert 'torch/include/torch/csrc/stable/library.h' in headers
    z.extractall(dest, headers)
PY

export CPPFLAGS="-I$tmp/torch/include ${CPPFLAGS:-}"
DG_FORCE_BUILD=1 python -m pip wheel --no-deps --no-build-isolation -w "$wheel_dir" \
    "deep-gemm-mega @ git+https://github.com/DeepLink-org/DeepGEMM-MegaMoE.git@$revision"
