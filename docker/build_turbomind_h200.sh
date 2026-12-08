#!/usr/bin/env bash
set -euo pipefail

test "${CUDA_VERSION_SHORT}" = cu130
cmake -S . -B /tmp/turbomind-build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=90a-real \
    -DNVCC_THREADS=2 \
    -DPython3_ROOT_DIR="$(python -c 'import sys; print(sys.prefix)')" \
    -DPYTHON_EXECUTABLE="$(command -v python)" \
    -DBUILD_SHARED_LIBS=OFF \
    -DBUILD_PY_FFI=ON \
    -DBUILD_MULTI_GPU=ON \
    -DUSE_NVTX=OFF "$@"
cmake --build /tmp/turbomind-build --target _turbomind turbomind_nccl_stub
cmake --install /tmp/turbomind-build --prefix /turbomind
