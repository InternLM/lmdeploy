# Base images
ARG IMAGE_TYPE=final
ARG CUDA_VERSION=cu128
ARG PILOT_BASE=pilot-base
ARG PILOT_WHEEL=pilot-wheel-turbomind
ARG DEEPGEMM_BUILDER_STAGE=lmdeploy-wheel
ARG PILOT_121_INPUTS=registry.h.pjlab.org.cn/ailab-puyu-puyu_gpu/lmdeploy-dev@sha256:e515fe31dd269224aea017381a565db351da38e09d9c781580692ca15077631d

FROM nvidia/cuda:13.0.3-devel-ubuntu24.04 AS cu130
ENV FLA_FLASH_KDA=0
ENV CUDA_VERSION_SHORT=cu130
ENV PYTORCH_CUDA_VERSION=cu130

FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS cu128
ENV CUDA_VERSION_SHORT=cu128
# PyTorch 2.12 no longer publishes cu128 wheels; cu126 is its CUDA 12 build.
ENV PYTORCH_CUDA_VERSION=cu126

# Backward-compatible stage aliases.
FROM cu130 AS cu13
FROM cu128 AS cu12.8
FROM cu128 AS cu12

# Builder image
FROM ${CUDA_VERSION} AS dev
ARG PYTHON_VERSION=3.12

ENV PATH=/opt/py3/bin:/root/.local/bin:${PATH}
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

RUN --mount=type=cache,target=/root/.cache \
    if [ -f /etc/apt/sources.list ]; then \
        sed -i 's|http://archive.ubuntu.com|http://azure.archive.ubuntu.com|g' /etc/apt/sources.list; \
    fi && \
    if [ -d /etc/apt/sources.list.d ]; then \
        find /etc/apt/sources.list.d -type f -name '*.sources' -exec \
            sed -i 's|http://archive.ubuntu.com|http://azure.archive.ubuntu.com|g' {} +; \
    fi && \
    apt-get update -y && \
    apt-get install -y --no-install-recommends \
        tzdata wget curl openssh-server ssh sudo git-core \
        libibverbs1 ibverbs-providers ibverbs-utils librdmacm1 libibverbs-dev rdma-core libmlx5-1 \
        libssl-dev pkg-config vim rapidjson-dev libgoogle-glog-dev gdb && \
    apt-get clean -y && \
    rm -rf /var/lib/apt/lists/* && \
    wget -qO- https://astral.sh/uv/install.sh | sh && \
    uv venv -p python${PYTHON_VERSION} --seed /opt/py3 && \
    pip install --upgrade pip build

# Pip deps only (cache until requirements/common.txt or runtime_cuda.txt changes). No full repo COPY yet.
FROM dev AS runtime-deps-pip
ARG PYTHON_VERSION=3.12
ENV PYTHON_VERSION=${PYTHON_VERSION}

COPY requirements/common.txt requirements/runtime_cuda.txt /tmp/requirements/

RUN --mount=type=cache,target=/root/.cache \
    grep -E '^torch(vision)?([<>=]|$)' /tmp/requirements/runtime_cuda.txt > /tmp/requirements/torch.txt && \
    pip install -r /tmp/requirements/torch.txt --index-url https://download.pytorch.org/whl/${PYTORCH_CUDA_VERSION} && \
    pip install -r /tmp/requirements/runtime_cuda.txt

RUN mkdir -p /wheels

# Does not use lmdeploy sources; base on runtime-deps-pip so it is not invalidated by app code changes.
FROM runtime-deps-pip AS thirdparty-wheels
ARG MAX_JOBS
ARG DG_FORCE_BUILD=0

COPY docker/prepare_3rdparty_wheel.sh /tmp/prepare_3rdparty_wheel.sh
COPY docker/flashkda /tmp/flashkda

RUN --mount=type=cache,target=/root/.cache \
    --mount=type=secret,id=pip_config,target=/etc/pip.conf \
    bash -e /tmp/prepare_3rdparty_wheel.sh

# Full tree for local package build.
# Base on thirdparty-wheels (not runtime-deps-pip) to force buildx to build
# this stage only after thirdparty-wheels finishes. Both stages run heavy nvcc
# compilation; building them in parallel OOMs the 16GB CI runner (exit 143 /
# runner shutdown). Serializing halves peak memory. Only /wheels is consumed
# downstream, so the final image is unchanged.
FROM thirdparty-wheels AS lmdeploy-wheel
ARG CMAKE_BUILD_PARALLEL_LEVEL

COPY . /opt/lmdeploy
WORKDIR /opt/lmdeploy

RUN --mount=type=cache,target=/root/.cache \
    docker/build.sh

FROM runtime-deps-pip AS wheels

COPY --from=thirdparty-wheels /wheels /wheels
COPY --from=lmdeploy-wheel /wheels /wheels

# Runtime image
FROM nvidia/cuda:13.0.3-base-ubuntu24.04 AS cu130-base
ENV FLA_FLASH_KDA=0
ENV CUDA_VERSION_SHORT=cu130
ENV PYTORCH_CUDA_VERSION=cu130

FROM nvidia/cuda:12.8.1-base-ubuntu24.04 AS cu128-base
ENV CUDA_VERSION_SHORT=cu128
ENV PYTORCH_CUDA_VERSION=cu126

# Backward-compatible stage aliases.
FROM cu130-base AS cu13-base
FROM cu128-base AS cu12.8-base
FROM cu128-base AS cu12-base

FROM ${CUDA_VERSION}-base AS runtime-base
ARG PYTHON_VERSION=3.12
ENV PYTHON_VERSION=${PYTHON_VERSION}

# Install the CUDA runtime requirements explicitly so torch is selected from
# the matching PyTorch CUDA index before local wheels resolve dependencies.
# Some dependencies such as timm (required by InternVL models) are listed in requirements/serve.txt.
COPY requirements/common.txt requirements/runtime_cuda.txt requirements/serve.txt requirements/flashinfer_mla.txt /tmp/requirements/
COPY requirements/runai_streamer.txt /tmp/requirements/
COPY docker/install.sh /tmp/install.sh
ENV PATH=/opt/py3/bin:$PATH
ENV TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas

FROM runtime-base AS final
RUN --mount=type=cache,target=/root/.cache \
    --mount=type=bind,target=/wheels,from=wheels,source=/wheels \
    /tmp/install.sh

# Opt-in target: --target final-deepgemm-megamoe --build-arg CUDA_VERSION=cu130
# Override the pin only with a full commit from the SM90 provider fork.
# Build after the other C++ wheels to avoid simultaneous compiler peaks in CI.
FROM ${DEEPGEMM_BUILDER_STAGE} AS deepgemm-mega-wheel
ARG DEEPGEMM_MEGA_COMMIT=9730551156ca630c794aa6466043c705000ebdde
RUN test "$CUDA_VERSION_SHORT" = cu130 && apt-get update && \
    apt-get install -y --no-install-recommends libdw-dev libelf-dev && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache \
    --mount=type=bind,source=docker/build_deepgemm_mega.sh,target=/tmp/build_deepgemm_mega.sh \
    bash /tmp/build_deepgemm_mega.sh "$DEEPGEMM_MEGA_COMMIT" /mega-wheels

FROM final AS final-deepgemm-megamoe
RUN --mount=type=bind,from=deepgemm-mega-wheel,source=/mega-wheels,target=/mega-wheels \
    --mount=type=bind,source=docker/check_deepgemm_mega.py,target=/tmp/check_deepgemm_mega.py \
    python -m pip install --no-deps --no-index /mega-wheels/deep_gemm_mega-*.whl && \
    python /tmp/check_deepgemm_mega.py deep_gemm deep_gemm_mega && \
    python /tmp/check_deepgemm_mega.py deep_gemm_mega deep_gemm

# This validation branch uses a pinned A100 image for the Ubuntu and CUDA setup.
FROM registry.h.pjlab.org.cn/ailab-puyu-puyu_gpu/lmdeploy-dev@sha256:88ca097f84474761bd05bcf8ff873ce995871d110f938e967442a7a6355769b7 AS pilot-121-environment
FROM ${PILOT_121_INPUTS} AS pilot-121-inputs

FROM pilot-121-environment AS pilot-base
WORKDIR /
ENV PATH=/opt/py3/bin:$PATH
ENV TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
COPY requirements/common.txt requirements/runtime_cuda.txt requirements/serve.txt requirements/flashinfer_mla.txt /tmp/requirements/
COPY requirements/runai_streamer.txt /tmp/requirements/
RUN --mount=type=cache,target=/root/.cache \
    --mount=type=bind,target=/wheels,from=pilot-121-inputs,source=/wheels \
    --mount=type=bind,source=docker/cuda13_pilot_abi.py,target=/tmp/pilot-abi.py \
    python -m pip uninstall -y lmdeploy && \
    rm -rf /opt/py3/lib/python3.12/site-packages/lmdeploy && \
    python -c 'from importlib.util import find_spec; assert find_spec("lmdeploy") is None' && \
    python -c 'from importlib.metadata import version; print("torch==" + version("torch")); print("torchvision==" + version("torchvision"))' > /tmp/pilot-torch.txt && \
    python -m pip install -c /tmp/pilot-torch.txt -r /tmp/requirements/runtime_cuda.txt -r /tmp/requirements/serve.txt \
        -r /tmp/requirements/flashinfer_mla.txt -r /tmp/requirements/runai_streamer.txt \
        'nvidia-nvshmem-cu13==3.4.5' 'mooncake-transfer-engine-cuda13==0.3.12.post1' && \
    python -m pip install --no-index --no-deps --force-reinstall /wheels/*.whl && \
    python -m pip install -c /tmp/pilot-torch.txt 'tile-kernels==1.0.0' && \
    python -m pip install --no-deps 'nvidia-nccl-cu13>=2.30.4' && \
    python -c 'import torch; assert torch.version.cuda == "13.0", (torch.__version__, torch.version.cuda)' && \
    python /tmp/pilot-abi.py > /etc/lmdeploy-build-abi.json

FROM pilot-base AS pilot-base-megamoe
RUN --mount=type=bind,from=pilot-121-inputs,source=/mega-wheels,target=/mega-wheels \
    --mount=type=bind,source=docker/check_deepgemm_mega.py,target=/tmp/check_deepgemm_mega.py \
    python -m pip install --no-deps --no-index /mega-wheels/deep_gemm_mega-*.whl && \
    python /tmp/check_deepgemm_mega.py deep_gemm deep_gemm_mega && \
    python /tmp/check_deepgemm_mega.py deep_gemm_mega deep_gemm

FROM ${PILOT_BASE} AS pilot-selected-base

FROM pilot-121-environment AS pilot-turbomind
ARG CMAKE_BUILD_PARALLEL_LEVEL=8
WORKDIR /opt/turbomind-src
COPY requirements/build.txt /tmp/build-requirements.txt
COPY --from=pilot-selected-base /etc/lmdeploy-build-abi.json /tmp/runtime-abi.json
RUN --mount=type=cache,target=/root/.cache \
    --mount=type=secret,id=pip_config,target=/etc/pip.conf \
    --mount=type=bind,source=docker/cuda13_pilot_abi.py,target=/tmp/pilot-abi.py \
    nccl="$(python -c 'import json; print(json.load(open("/tmp/runtime-abi.json"))["nccl"])')" && \
    python -m pip install -r /tmp/build-requirements.txt "cmake<4.0" ninja "nvidia-nccl-cu13==$nccl" && \
    python /tmp/pilot-abi.py > /tmp/builder-abi.json && diff -u /tmp/runtime-abi.json /tmp/builder-abi.json
COPY CMakeLists.txt ./
COPY cmake ./cmake
COPY src ./src
RUN --mount=type=bind,from=pilot-121-inputs,source=/cmake-sources,target=/tmp/cmake-sources \
    --mount=type=bind,source=docker/build_turbomind_h200.sh,target=/tmp/build_turbomind_h200.sh \
    cuda_wheel="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cu13")')" && \
    for header in "$cuda_wheel"/include/*.h "$cuda_wheel"/include/nvtx3; do \
        dest="/usr/local/cuda/include/${header##*/}"; \
        if [ ! -e "$dest" ]; then ln -s "$header" "$dest" || exit; fi; \
    done && \
    for library in "$cuda_wheel"/lib/*.so.*; do \
        name="${library##*/}"; dest="/usr/local/cuda/lib64/${name%%.so.*}.so"; \
        if [ ! -e "$dest" ]; then ln -s "$library" "$dest" || exit; fi; \
    done && \
    cp -R /tmp/cmake-sources /tmp/cmake-dependencies && \
    bash /tmp/build_turbomind_h200.sh \
        -DFETCHCONTENT_SOURCE_DIR_FMT=/tmp/cmake-dependencies/fmt \
        -DFETCHCONTENT_SOURCE_DIR_REPO-CUTLASS=/tmp/cmake-dependencies/cutlass \
        -DFETCHCONTENT_SOURCE_DIR_YAML-CPP=/tmp/cmake-dependencies/yaml-cpp \
        -DFETCHCONTENT_SOURCE_DIR_XGRAMMAR=/tmp/cmake-dependencies/xgrammar \
        -DFETCHCONTENT_SOURCE_DIR_GLOO=/tmp/cmake-dependencies/gloo \
        -DFETCHCONTENT_SOURCE_DIR_CONCURRENTQUEUE=/tmp/cmake-dependencies/concurrentqueue \
        -DFETCHCONTENT_SOURCE_DIR_DEEPEP=/tmp/cmake-dependencies/deepep

FROM pilot-121-environment AS pilot-wheel-builder
WORKDIR /opt/lmdeploy
COPY requirements/build.txt /tmp/build-requirements.txt
RUN --mount=type=cache,target=/root/.cache \
    --mount=type=secret,id=pip_config,target=/etc/pip.conf \
    python -m pip install -r /tmp/build-requirements.txt build wheel
COPY . .

FROM pilot-wheel-builder AS pilot-wheel-pytorch
RUN DISABLE_TURBOMIND=1 python -m build --wheel --no-isolation --outdir /release-wheels

FROM pilot-wheel-builder AS pilot-wheel-turbomind
RUN --mount=type=bind,from=pilot-turbomind,source=/turbomind,target=/turbomind \
    LMDEPLOY_TURBOMIND_PREBUILT=/turbomind python -m build --wheel --no-isolation --outdir /release-wheels

FROM ${PILOT_WHEEL} AS pilot-wheel

FROM pilot-selected-base AS pilot-release
RUN --mount=type=bind,from=pilot-wheel,source=/release-wheels,target=/release-wheels \
    test -f /etc/lmdeploy-build-abi.json && \
    python -m pip install --force-reinstall --no-deps --no-index /release-wheels/lmdeploy-*.whl && \
    python -c 'import lmdeploy.pytorch.third_party.flash_attn_interface'

FROM ${IMAGE_TYPE}
