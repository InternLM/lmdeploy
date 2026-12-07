# CUDA 13 / H200 镜像试点交接

试点基于 LMDeploy `6e792e49`。A100 CI 负责构建、缓存和候选镜像发布。H200 通过可访问的内部镜像平台拉取候选，负责验证 SM90 运行时。正式发布切换以这两端的验证结果为准。

在 A100 上启动 Codex 时，可直接粘贴同目录的[启动提示词](cuda13-pilot-a100-prompt.txt)。

## 已有结果

- H200 主机使用内网 Python 镜像和已有第三方 wheel 跑通了 `pilot-base` 和 PyTorch-only `pilot-release` 的 Docker 构建。依赖检查确认了 CUDA 13.0 的 Torch、FlashInfer 0.7.4 和 Run:ai Streamer 0.17.0。在同类预置环境里另行通过了 H200 GPU 运算和依赖 smoke。
- 用测试用 ELF 文件跑通了预编译文件进入平台 wheel、再安装进候选镜像的路径。真实 TurboMind 构建遇到 CUTLASS Git 下载失败，真实 TurboMind wheel 和推理需要在 A100 构建、H200 验收。
- 纯 Python 变更试验中，第二次构建命中了两条 requirements 复制步骤，但底座安装步骤开始执行，随后按暂停要求停止。底座和 TurboMind 缓存命中、requirements 自动刷新、C++ 改动触发重编都需要完整复测。
- GitHub Actions 与内部 Registry 的构建、推送和缓存还需要在 A100 CI 上验收。分支中的 workflow 是试点模板。

## A100 手工构建候选

在 Fork 的 `codex/cuda13-image-pilot` 分支根目录执行。使用 A100 已有的 Buildx builder 和 Registry 登录方式。将 `PILOT_REPO` 设为允许写入试点镜像与构建缓存的内部 Registry 仓库名，省略 tag。下面的命令使用同一个 commit 的依赖底座和代码，并记录两份 digest。

```bash
set -euo pipefail

: "${PILOT_REPO:?Set PILOT_REPO to a writable pilot image repository}"
TURBOMIND_MODE="${TURBOMIND_MODE:-auto}"
MEGAMOE="${MEGAMOE:-false}"
BASE_TARGET=pilot-base
WHEEL_TARGET=pilot-wheel-turbomind
NATIVE_CACHE_ARGS=()

if [[ "$MEGAMOE" == true ]]; then
  BASE_TARGET=pilot-base-megamoe
fi

case "$TURBOMIND_MODE" in
  auto) ;;
  rebuild) NATIVE_CACHE_ARGS+=(--no-cache-filter pilot-turbomind) ;;
  disabled) WHEEL_TARGET=pilot-wheel-pytorch ;;
  *) echo "Unsupported TURBOMIND_MODE=$TURBOMIND_MODE" >&2; exit 2 ;;
esac

SHA="$(git rev-parse HEAD)"
RUN_TAG="${SHA:0:12}-$(date -u +%Y%m%d%H%M%S)"
REPORT_DIR="$(mktemp -d)"
BASE_CACHE="$PILOT_REPO:cache-$BASE_TARGET"
WHEEL_CACHE="$PILOT_REPO:cache-$WHEEL_TARGET"

docker buildx inspect --bootstrap
docker buildx build --progress=plain --platform linux/amd64 \
  -f docker/Dockerfile --target "$BASE_TARGET" \
  --build-arg CUDA_VERSION=cu130 \
  --build-arg DEEPGEMM_BUILDER_STAGE=thirdparty-wheels \
  --cache-from "type=registry,ref=$BASE_CACHE" \
  --cache-to "type=registry,ref=$BASE_CACHE,mode=max" \
  --provenance=false --push --tag "$PILOT_REPO:base-$RUN_TAG" \
  --metadata-file "$REPORT_DIR/base.json" . 2>&1 | tee "$REPORT_DIR/base.log"

BASE_DIGEST="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["containerimage.digest"])' \
  "$REPORT_DIR/base.json")"

docker buildx build --progress=plain --platform linux/amd64 \
  -f docker/Dockerfile --target pilot-release \
  --build-arg CUDA_VERSION=cu130 \
  --build-arg "PILOT_BASE=$PILOT_REPO@$BASE_DIGEST" \
  --build-arg "PILOT_WHEEL=$WHEEL_TARGET" \
  "${NATIVE_CACHE_ARGS[@]}" \
  --cache-from "type=registry,ref=$BASE_CACHE" \
  --cache-from "type=registry,ref=$WHEEL_CACHE" \
  --cache-to "type=registry,ref=$WHEEL_CACHE,mode=max" \
  --label "org.opencontainers.image.revision=$SHA" \
  --label "org.opencontainers.image.base.digest=$BASE_DIGEST" \
  --provenance=false --push --tag "$PILOT_REPO:candidate-$RUN_TAG" \
  --metadata-file "$REPORT_DIR/candidate.json" . 2>&1 | tee "$REPORT_DIR/candidate.log"

CANDIDATE_DIGEST="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["containerimage.digest"])' \
  "$REPORT_DIR/candidate.json")"
printf 'base=%s@%s\ncandidate=%s@%s\nreports=%s\n' \
  "$PILOT_REPO" "$BASE_DIGEST" "$PILOT_REPO" "$CANDIDATE_DIGEST" "$REPORT_DIR"
```

`MEGAMOE=true` 会同时装入可选的 SM90 DeepGEMM MegaMoE provider，默认底座已有标准 DeepGEMM。TurboMind 的构建目标显式设为 Hopper `90a-real`。A100 可以编译这个目标，GPU 实测交给 H200。底座还会记录 Python ABI、Torch、CUDA 和 NCCL 版本，TurboMind 构建会核对这些字段。

## A100 CI 接入和验收

`.github/workflows/docker_cuda13_pilot.yml` 目前使用 GitHub 托管 runner、GHCR 和单独的 H200 runner。接入内部试点时，把其中的构建 job 移到实际 A100 runner，复用现有的 Registry 登录和镜像上传步骤，并按 A100 runner 的配置处理磁盘与 swap。H200 可以先通过现有镜像平台手动验收。试点分支可先直接运行上面的命令，自动触发随后在 A100 CI 的试点分支上复测。

在有缓存的同一个 builder 或同一组 Registry cache ref 上跑以下变化。保留两个构建日志、两个 digest 和总耗时。缓存判定看具体构建步骤和镜像内容。

| 变更 | A100 验收 |
| --- | --- |
| 普通 Python 文件 | `pilot-base` 安装和 `pilot-turbomind` 编译命中缓存，候选 wheel 包含新源码 |
| `requirements/serve.txt` 增加一个原本缺省的依赖 | 底座重新安装，候选实际包含新依赖。ABI 相同的情况下复用 TurboMind |
| TurboMind C++ 文件 | 底座命中缓存，`pilot-turbomind` 重新执行编译 |
| `TURBOMIND_MODE=rebuild` | 基础输入相同的情况下强制重编 TurboMind |
| `TURBOMIND_MODE=disabled` | 构建图跳过 `pilot-turbomind`，生成 PyTorch-only 候选 |
| `MEGAMOE=true` | 标准与 SM90 DeepGEMM provider 均存在，且两种 import 顺序通过 |

如果纯 Python 变更时底座重建，先核对同一 Buildx builder、缓存导入结果和具体失效节点。保留这个用例为正式切换的验收项。

## H200 候选验收

使用内部镜像平台上对应候选的完整镜像名与 digest。启用 MegaMoE 的候选在检查命令末尾加 `--megamoe`。PyTorch-only 候选使用 `--turbomind disabled`。

```bash
: "${CANDIDATE_IMAGE:?Set the candidate repository and digest}"
docker pull "$CANDIDATE_IMAGE"
docker run --rm --gpus all --network none --entrypoint python \
  -v "$PWD/docker/check_cuda13_pilot.py:/check_cuda13_pilot.py:ro" \
  "$CANDIDATE_IMAGE" /check_cuda13_pilot.py --turbomind enabled
```

脚本验证 H200、Torch CUDA 13、FlashInfer、两种 FlashKDA wheel、DeepGEMM、Run:ai Streamer 和 TurboMind 状态。再用 H200 本地已有模型，为候选声明的每个后端跑一次最小生成。A100 发布和 H200 运行两端都通过后，再把正式发布切到候选镜像组装路径。
