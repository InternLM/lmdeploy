#!/bin/bash -ex

export PATH=/opt/py3/bin:$PATH

pip install "cmake<4.0" wheel ninja setuptools packaging

if [[ ${PYTHON_VERSION} = "3.13" ]]; then
    curl https://sh.rustup.rs -sSf | sh -s -- -y
    . "$HOME/.cargo/env"

    pip install setuptools_rust
    pip wheel -v --no-build-isolation --no-deps -w /wheels "git+https://github.com/google/sentencepiece.git@v0.2.0#subdirectory=python"
fi

GDRCOPY_VERSION=2.5.1
DEEP_EP_VERSION=9af0e0d  # v1.2.1
DEEP_GEMM_VERSION=88965b0
FLASH_MLA_VERSION=9241ae3
FAST_HADAMARD_TRANSFORM_VERSION=v1.1.0.post2
FLASH_KDA_VERSION=d7e3b3a9f448500630fa60fb5200f4f9c9b1fc72

# DeepEP
if [[ "${CUDA_VERSION_SHORT}" = "cu130" ]]; then
    export CPLUS_INCLUDE_PATH="/usr/local/cuda/include/cccl":${CPLUS_INCLUDE_PATH}
    pip install nvidia-nvshmem-cu13==3.4.5
    pip install -r /tmp/requirements/docker/mooncake-cu13.txt || exit 1
else
    pip install nvidia-nvshmem-cu12==3.4.5
    pip install -r /tmp/requirements/docker/mooncake-cu12.txt || exit 1
fi
pip wheel -v --no-build-isolation --no-deps -w /wheels "git+https://github.com/deepseek-ai/DeepEP.git@${DEEP_EP_VERSION}"

# DeepGEMM
deepgemm_cache_args=()
if [[ "${DG_FORCE_BUILD:-0}" == 1 ]]; then
    deepgemm_cache_args+=(--no-cache-dir)
fi
# PyTorch 2.14 requires C++20, but DeepGEMM appends -std=c++17 after CXXFLAGS.
# Override only the host compiler for this wheel, keeping the pinned checkout clean.
(
    cxx=$(mktemp) || exit 1
    trap 'rm -- "$cxx"' EXIT
    cat > "$cxx" <<'EOF'
#!/bin/bash
exec g++ "${@/-std=c++17/-std=c++20}"
EOF
    chmod +x "$cxx" || exit 1
    CXX="$cxx" pip wheel -v "${deepgemm_cache_args[@]}" --no-build-isolation --no-deps -w /wheels \
        "git+https://github.com/deepseek-ai/DeepGEMM.git@${DEEP_GEMM_VERSION}"
) || exit 1

# Optional SM90 indexed KDA provider for the CUDA 13 runtime and dev images.
if [[ "${CUDA_VERSION_SHORT}" == "cu130" ]]; then
    # FLA's Python backend (#5073) and the independently importable indexed provider.
    FLASH_KDA_CUDA_ARCHS=all NVCC_THREADS=2 MAX_JOBS=2 \
        pip wheel -v --no-build-isolation --no-deps -w /wheels \
        "git+https://github.com/MoonshotAI/FlashKDA.git@${FLASH_KDA_VERSION}" || exit 1
    bash "$(dirname "$0")/flashkda/build.sh" /wheels || exit 1
fi

# FlashMLA
# sm100 compilation for Flash MLA requires NVCC 12.9 or higher
FLASH_MLA_DISABLE_SM100=1 pip wheel -v --no-build-isolation --no-deps -w /wheels "git+https://github.com/deepseek-ai/FlashMLA.git@${FLASH_MLA_VERSION}"

# fast_hadamard_transform
pip wheel -v --no-build-isolation --no-deps -w /wheels \
    "git+https://github.com/Dao-AILab/fast-hadamard-transform.git@${FAST_HADAMARD_TRANSFORM_VERSION}"

# flash_attn_3 (official, LibTorch ABI-stable wheels for torch >= 2.9).
# Select the FA3 channel matching the PyTorch binary. CUDA 13 FA3 wheels are
# published in the cu130 channel.
FA3_CUDA_VERSION="${PYTORCH_CUDA_VERSION:-${CUDA_VERSION_SHORT}}"
if [[ "${FA3_CUDA_VERSION}" == cu13* ]]; then
    FA3_CUDA_VERSION=cu130
fi
pip download --no-deps --only-binary=:all: -d /wheels \
    "flash-attn-3==3.0.0" \
    --index-url "https://download.pytorch.org/whl/${FA3_CUDA_VERSION}"

# Download and check the pinned Router wheel before the runtime stage installs it.
pip download --no-index --no-deps --only-binary=:all: --require-hashes -d /wheels \
    -r /tmp/requirements/docker/router.txt || exit 1

# GDRCopy debs
apt-get update -y \
&& apt-get install -y --no-install-recommends build-essential devscripts debhelper fakeroot pkg-config dkms

wget -q https://github.com/NVIDIA/gdrcopy/archive/refs/tags/v${GDRCOPY_VERSION}.tar.gz \
&& tar -xzf v${GDRCOPY_VERSION}.tar.gz && rm v${GDRCOPY_VERSION}.tar.gz \
&& cd gdrcopy-${GDRCOPY_VERSION}/packages \
&& CUDA=/usr/local/cuda ./build-deb-packages.sh \
&& mv ./*.deb /wheels

# Clean up build artifacts
cd / && rm -rf gdrcopy-${GDRCOPY_VERSION}
apt-get clean -y && rm -rf /var/lib/apt/lists/*
