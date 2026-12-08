# CUDA 13 / H200 镜像试点交接

试点以 LMDeploy `6e792e49` 为上游基线。A100 CI 构建底座和候选镜像，H200 通过内部镜像平台拉取候选并手工验收。两个构建都使用 `docker/Dockerfile`。底座入口是 `pilot-base`，候选入口是 `pilot-release`。

在 A100 上启动 Codex 时，可直接粘贴同目录的[启动提示词](cuda13-pilot-a100-prompt.txt)。

## A100 CI 入口

| 入口                             | 触发方式                                                                    | 产物                                          |
| -------------------------------- | --------------------------------------------------------------------------- | --------------------------------------------- |
| `CUDA 13 H200 pilot base`        | main 的生产 requirements、底座构建输入变更。也可以手动指定 main commit 补建 | `base-h200-<输入哈希>`                        |
| `publish-docker` 的 `patch` 模式 | 手动选择 `build_mode=patch`，用 `repo_ref` 指定目标 main commit             | `candidate-<image_tag>-<SHA>-<run>-<attempt>` |
| `publish-docker` 的 `full` 模式  | 现有自动触发或手动发布的默认选项                                            | 现有正式镜像                                  |

试点 job 使用现有 A100 runner，标签默认 `linux-a100`，可以用仓库变量 `LMDEPLOY_A100_RUNNER_LABEL` 指定实际标签。将 `LMDEPLOY_CUDA13_PILOT_REPOSITORY` 设为允许写入内部候选和 BuildKit 缓存的仓库全名。仓库地址包含 Registry hostname 和 repository，省略协议和 tag。登录使用现有的 `CLUSTER_DOCKERHUB_USERNAME` 和 `CLUSTER_DOCKERHUB_TOKEN`。

底座和补丁都从 Git 归档构建，确保用于底座匹配的 Git 提交与构建内容一致。底座 tag 按该提交的依赖、底座构建脚本、CUDA 目标和 MegaMoE 选项计算。补丁先查询对应 tag，再用解析出的 `仓库@sha256:…` 作为 `PILOT_BASE`。如果底座尚未发布，先用底座 workflow 为同一个提交和 MegaMoE 选项补建，再重试补丁。候选和底座 digest 会写到 A100 job summary。

自动构建默认更新标准底座。需要可选的 SM90 DeepGEMM MegaMoE provider 时，先手动构建 `deepgemm_megamoe=true` 的底座，再给补丁选择同一选项。标准 DeepGEMM 也会保留。补丁的 `turbomind` 选项支持 `auto`、`rebuild` 和 `disabled`。

## 在 A100 用 Fork 分支试跑

试点 workflow 校验目标 SHA 已在所在仓库的 main 历史中，目标 SHA 也需要包含试点构建配方。首次验证 Fork 试点分支时，可以直接在 A100 使用下面的命令。自动触发和 `publish-docker` 选项在试点仓库的 main 上验证。试点验证分支和正式主线分别使用各自的发布入口。

```bash
git clone --branch codex/cuda13-image-pilot \
  https://github.com/silencelamb/lmdeploy.git lmdeploy-cuda13-pilot
cd lmdeploy-cuda13-pilot

# 填写获准写入的内部候选仓库，沿用 A100 已有的 Registry 登录和 Buildx builder。
export PILOT_REPO='internal-registry.example/team/lmdeploy-pilot'
docker buildx inspect --bootstrap
bash docker/publish_cuda13_pilot.sh base
TURBOMIND_MODE=disabled bash docker/publish_cuda13_pilot.sh patch
TURBOMIND_MODE=auto bash docker/publish_cuda13_pilot.sh patch
```

进行对照验证时，把每个变化提交到独立验证分支，再运行命令。未提交改动不会进入构建上下文。用同一 A100 builder 和 Registry，保留构建日志、底座 digest、候选 digest 和耗时。

| 用例                        | 通过条件                                                                                  |
| --------------------------- | ----------------------------------------------------------------------------------------- |
| 初次构建                    | 真实工具链产出 FlashKDA 等依赖 wheel 和 TurboMind wheel，A100 推送候选成功                |
| 只改普通 Python 文件        | 底座 tag 和 digest 一致，底座免重建，TurboMind 编译缓存命中，候选包含新源码               |
| 改 `requirements/serve.txt` | 试点 main 的依赖变更自动触发新底座，候选实际装入新依赖。ABI 相同时验证 TurboMind 缓存命中 |
| 改 TurboMind C++            | 匹配并复用旧底座，重新执行 TurboMind 编译                                                 |
| 强制重编或禁用 TurboMind    | `rebuild` 重跑编译，`disabled` 的构建图跳过 TurboMind                                     |
| 可选 MegaMoE                | 用不同底座 tag 组装候选，标准与 SM90 DeepGEMM 两种 import 顺序通过                        |

上一轮在 H200 主机使用已有第三方 wheel 组装成功了 PyTorch-only 候选，并在同类预置环境里通过 GPU 运算和依赖 smoke。预编译 ELF 装入平台 wheel 的路径也用测试产物跑通了。真实 TurboMind 构建遇到 CUTLASS 下载失败。纯 Python 变更时底座安装曾重新启动，随后停止验证。A100 的真实构建、缓存和 Registry 交付仍待验收。

## H200 手工验收

通过既有内部镜像平台交付候选，从 H200 按平台中该候选的 digest 拉取。可从 A100 随候选传递 `docker/check_cuda13_pilot.py`，H200 无需访问 GitHub。PyTorch-only 候选使用 `--turbomind disabled`，MegaMoE 候选加 `--megamoe`。

```bash
: "${CANDIDATE_IMAGE:?Set the candidate repository and digest on the internal registry}"
docker pull "$CANDIDATE_IMAGE"
docker run --rm --gpus all --network none --entrypoint python \
  -v "$PWD/docker/check_cuda13_pilot.py:/check_cuda13_pilot.py:ro" \
  "$CANDIDATE_IMAGE" /check_cuda13_pilot.py --turbomind enabled
```

用 H200 本地模型为候选声明的后端跑最小生成。需要验收 FlashKDA 或 DeepGEMM 时，单独运行能实际走到对应 kernel 的用例。记录镜像 digest、模型和运行结果，并与 A100 构建记录一起交付。试点期间，正式发布继续使用 `full`。
