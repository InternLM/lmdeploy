# GLM-5.3-Flash

## 模型介绍

LMDeploy 在 PyTorch 引擎中支持视觉语言模型 GLM-5.3-Flash。
本文介绍单机 8 卡的服务部署，使用数据并行（DP8）和专家并行（EP8），
开启 MTP 投机解码和本地前缀缓存，
通过 OpenAI 兼容接口提供服务。Mooncake Store 可按需启用。

Prefill 和 Decode 在同一组 GPU 上执行。`lmdeploy-router` 作为统一入口，
将请求分发到各个 DP Rank。

## 环境准备

本部署使用 1 台配备 8 张 NVIDIA H200 GPU 的服务器，运行 Linux，
加载 FP8 格式的 GLM-5.3-Flash 权重。
权重目录应包含模型配置、tokenizer、聊天模板和 MTP 权重。
以下使用 `/path/to/GLM-5.3-Flash` 表示模型目录，请替换为实际路径。

请参考[安装文档](../get_started/installation.md)从最新源码安装 LMDeploy。
本文使用 PyTorch 引擎，安装时禁用 TurboMind 构建：

```shell
DISABLE_TURBOMIND=1 pip install 'lmdeploy[serve] @ git+https://github.com/InternLM/lmdeploy.git'
```

还需要安装与 CUDA、PyTorch 匹配的推理依赖，包括 DeepGEMM、FlashMLA、
FlashAttention、Flash Linear Attention 和 TileLang。版本与构建方式可参考仓库中的
[镜像构建文件](../../../docker/Dockerfile)和
[第三方依赖构建脚本](../../../docker/prepare_3rdparty_wheel.sh)。
使用已包含这些依赖的镜像时，可复用镜像环境。

本文于 2026-12-01 使用 LMDeploy
[`3d6f0bbf`](https://github.com/InternLM/lmdeploy/commit/3d6f0bbfceda3095d7959c72d534f9bb385f15ae)
完成实机部署与精度验证。测试环境为 Python 3.12.3、PyTorch 2.12.1+cu130、
Transformers 5.17.0、Ray 2.58.0，主机内存约 1.7 TiB。
复现本文结果时可参考该版本组合。

请确保 `HF_HOME` 指向可写目录。Ray worker 会在该目录下创建独立的模型代码缓存；
共享权重缓存只读时，可通过 `HF_HUB_CACHE` 单独指定其路径。

安装 Router。以下命令适用于 Linux x86_64 环境：

```shell
pip install https://github.com/DeepLink-org/router/releases/download/v0.1.0/lmdeploy_router-0.1.0-py3-none-linux_x86_64.whl
```

确认以下命令可用：

```shell
lmdeploy serve api_server --help
lmdeploy-router --help
```

## 部署服务

默认使用本地前缀缓存。先启动 Router，再在另一个终端启动 LMDeploy。

### 启动 Router

```shell
lmdeploy-router \
    --host 0.0.0.0 \
    --port 8800 \
    --policy sticky_least_loaded \
    --intra-node-data-parallel-size 1 \
    --request-timeout-secs 18000 \
    --prometheus-host 0.0.0.0 \
    --prometheus-port 6700
```

单机部署只需要启动一个 Router。LMDeploy 会将每个 DP Rank 的 API 地址分别注册到
Router，因此这里的 `--intra-node-data-parallel-size` 设为 `1`。
`sticky_least_loaded` 在保持会话亲和性的同时，根据正在处理的请求数量分配新会话。

### 启动 LMDeploy

执行以下命令启动单机 DP8/EP8 服务：

```shell
export LMDEPLOY_DP_MASTER_ADDR=127.0.0.1
export LMDEPLOY_DP_MASTER_PORT=9300

lmdeploy serve api_server /path/to/GLM-5.3-Flash \
    --backend pytorch \
    --tp 1 \
    --dp 8 \
    --ep 8 \
    --dtype auto \
    --model-name GLM-5.3-Flash \
    --server-name 0.0.0.0 \
    --server-port 9000 \
    --monitoring-port 29100 \
    --distributed-executor-backend ray \
    --proxy-url http://127.0.0.1:8800 \
    --enable-prefix-caching \
    --max-batch-size 32 \
    --cache-max-entry-count 0.7 \
    --max-prefill-token-num 8192 \
    --session-len 524288 \
    --reasoning-parser default \
    --tool-call-parser glm47 \
    --speculative-algorithm deepseek_mtp \
    --speculative-num-draft-tokens 5 \
    --prefill-save-alignment 64 \
    --prefix-cache-state-budget 32 \
    --prefix-cache-decode-save-first \
    --prefix-cache-decode-state-interval 1024 \
    --prefill-save-last-only \
    --trust-remote-code
```

`--tp` 的默认值为 `1`，显式写出 `--tp 1` 与省略该参数的部署行为相同。
`--model-name` 是对外提供服务的模型名称，客户端请求中的 `model` 需与其一致。

主要参数说明如下：

| 参数                                        | 说明                                                            |
| ------------------------------------------- | --------------------------------------------------------------- |
| `--tp 1 --dp 8 --ep 8`                      | 使用 8 张 GPU，非专家部分按 DP 执行，专家分布在 8 个 EP Rank 上 |
| `--distributed-executor-backend ray`        | 使用 Ray 分布式执行器                                           |
| `--max-batch-size 32`                       | 每个 DP Rank 的最大 batch size，按显存和业务并发量调整          |
| `--cache-max-entry-count 0.7`               | 用于分配 KV Cache 的可用显存比例                                |
| `--max-prefill-token-num 8192`              | 单次 Prefill 迭代的 token 预算                                  |
| `--session-len 524288`                      | 会话长度上限，包含输入和输出；需与权重支持的上下文长度匹配      |
| `--speculative-num-draft-tokens 5`          | 每次 MTP 提出 5 个 draft tokens，由主模型验证接受               |
| `--prefill-save-alignment 64`               | 按 64 tokens 对齐 Prefill 状态检查点                            |
| `--prefix-cache-state-budget 32`            | 为前缀缓存额外预留状态槽，会增加显存占用                        |
| `--prefix-cache-decode-save-first`          | 在输入结束后的首个安全对齐边界保存状态检查点                    |
| `--prefix-cache-decode-state-interval 1024` | 保存首个检查点后，按 1024-token 间隔保存后续解码状态            |
| `--prefill-save-last-only`                  | 每轮 Prefill 仅保存最后一个安全、对齐的可复用检查点             |

`--dtype auto` 是默认设置，按模型配置选择计算类型：在 H200 上，
BF16 配置使用 BF16，FP16 配置使用 FP16，FP32 或未指定 dtype 时回退到 FP16。
该选项不改变权重的 FP8 量化格式。KV Cache 量化独立配置；上述命令保留默认的
`quant_policy=0`，不额外启用 FP8 KV Cache 量化。

该示例使用默认状态缓存实现。若启用 [ReplaySSM](../advance/replayssm.md)，
MTP 或 Store 场景下需要移除 `--prefix-cache-decode-save-first`，并将
`--prefix-cache-decode-state-interval` 设为 `0`。

`--session-len` 只设置允许的长度上限，不保证每个并发请求都能使用完整的 512K 上下文。
请结合启动日志中的 KV Cache 容量调整 batch size、会话长度和缓存预算。
如需关闭 MTP，移除两个 `--speculative-*` 参数即可。

## 可选：启用 Mooncake Store

如需跨 DP Rank 复用前缀缓存，或利用主机内存保存前缀缓存，可以启用 Mooncake Store。
收益取决于前缀复用情况及缓存传输开销；只使用本地前缀缓存时，可跳过本节。

### 安装 Mooncake

CUDA 12 环境使用以下安装命令：

```shell
pip install mooncake-transfer-engine==0.3.12.post1
```

CUDA 13 环境使用 `mooncake-transfer-engine-cuda13==0.3.12.post1`。
请按 [Mooncake 安装说明](https://github.com/kvcache-ai/Mooncake)准备
`mooncake_master`，并确认以下命令可用：

```shell
mooncake_master --help
```

下方的 Store 配置使用 RDMA，需要正确配置 RDMA 设备、驱动及内存锁定额度。
在容器内运行时，还需向容器提供 RDMA 设备。

### 启动 Mooncake Master

```shell
mooncake_master \
    -rpc_port=50051 \
    -metrics_port=50052 \
    -rpc_thread_num=4 \
    -default_kv_lease_ttl=30000 \
    -eviction_high_watermark_ratio=0.95 \
    -eviction_ratio=0.1 \
    -logtostderr
```

`-metrics_port=50052` 为 Master 的
[HTTP 管理与指标服务](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/getting_started/observability.md)
单独分配端口，避免默认的 `9003` 与 LMDeploy API 冲突。

确认 Master 就绪：

```shell
curl --noproxy '*' --fail http://127.0.0.1:50052/health
```

将以下配置保存为 `mooncake_config.json`：

```json
{
    "mode": "embedded",
    "metadata_server": "P2PHANDSHAKE",
    "master_server_address": "127.0.0.1:50051",
    "global_segment_size": "128GB",
    "local_buffer_size": "4GB",
    "protocol": "rdma",
    "device_name": "mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7",
    "enable_offload": false
}
```

`master_server_address` 指向上一步启动的 Master；`device_name` 应替换为本机可用的
RDMA 设备名称，可通过 `ibv_devices` 查看。示例中的回环地址要求这些服务位于同一
网络命名空间；使用不同容器时，可以配置 host 网络或改为相互可达的地址。

> **注意：** Store 的内存配置按 worker 生效，并非整台服务器的总预算。
> 上述 DP8/EP8 配置下，8 个 worker 的 `global_segment_size` 合计约为 1 TiB，
> `local_buffer_size` 还需约 32 GiB。请按主机可用内存调整，
> 并为模型加载和其他进程预留空间。

### 接入 LMDeploy

保持 Mooncake Master 运行，在启动 LMDeploy 的终端中设置配置文件的绝对路径：

```shell
export MOONCAKE_CONFIG_PATH=/path/to/mooncake_config.json
```

在前面的 `lmdeploy serve api_server` 命令中追加以下参数：

```text
--kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}'
```

继续使用 `--distributed-executor-backend ray`；Mooncake Store 不支持 `mp` 执行器。
如果 LMDeploy 已经启动，需要带上新增配置重新启动该服务。

## 调用服务

等待模型加载完成且所有 DP Rank 就绪后，通过 Router 的 `8800` 端口访问服务。
本示例的端口分配如下，请确保这些端口未被其他服务占用：

| 服务                               | 端口        | 用途                                  |
| ---------------------------------- | ----------- | ------------------------------------- |
| Router                             | 8800        | 客户端统一入口                        |
| Router 指标                        | 6700        | Router 的 Prometheus 指标             |
| LMDeploy API                       | 9000–9007   | 8 个 DP Rank 的推理接口               |
| LMDeploy 监控                      | 29100–29107 | 各 DP Rank 的 `/health` 和 `/metrics` |
| DP 通信                            | 9300        | DP 进程间初始化通信                   |
| Mooncake Master（可选）            | 50051       | 启用 Store 时使用                     |
| Mooncake Master 管理与指标（可选） | 50052       | Master 的 `/health` 和 `/metrics`     |

开启独立监控端口后，健康检查和指标采集应使用 `29100–29107`。
DP 模式会使用自动检测的本机 IP 启动各 Rank，具体地址以启动日志为准。
将下面的 `SERVER_IP` 替换为日志中的实际 IP：

```shell
SERVER_IP=192.0.2.10
for port in {29100..29107}; do
    curl --noproxy '*' --fail "http://${SERVER_IP}:${port}/health" || break
done
```

查看可用模型并发送一个对话请求：

各 Rank 就绪后，通过 Router 访问服务可能还需短暂等待。
下方的模型列表请求会重试临时错误；确认请求成功后，再发送对话请求。
思考内容也会占用输出 token 预算，以下示例预留 `2048` tokens，可按请求复杂度调整。

```shell
curl --noproxy '*' --fail --retry 10 --retry-delay 2 --retry-connrefused \
    --max-time 10 http://127.0.0.1:8800/v1/models

curl --noproxy '*' --fail http://127.0.0.1:8800/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "GLM-5.3-Flash",
        "messages": [{"role": "user", "content": "你好，请介绍一下自己。"}],
        "max_tokens": 2048,
        "stream": false
    }'
```

也可以使用 OpenAI Python SDK：

```python
from openai import OpenAI

client = OpenAI(api_key='EMPTY', base_url='http://127.0.0.1:8800/v1')
response = client.chat.completions.create(
    model='GLM-5.3-Flash',
    messages=[{'role': 'user', 'content': '你好，请介绍一下自己。'}],
    max_tokens=2048,
)
print(response.choices[0].message.content)
```

在其他机器上访问时，将 `127.0.0.1` 替换为 Router 所在服务器的可达 IP。
更多用法请参考 [API 服务](../llm/api_server.md)、[思考内容解析](../llm/api_server_reasoning.md)和
[工具调用](../llm/api_server_tools.md)文档。

## 精度评测

### 单机部署验证

使用上述单机 DP8/EP8 命令，对比本地前缀缓存与 Mooncake Store。
评测工具为 EvalScope 1.12.0，MMMU-Pro 使用默认的 `standard (4 options)` 版本。
两组使用相同的数据、提示模板和生成参数。

共同采样参数为 `temperature=1.0`、`top_p=0.95`、`top_k=0`、
`repetition_penalty=1.0`、`presence_penalty=0.0`。
数据处理种子为 `42`。
GPQA 使用按题目文本 SHA256 派生种子、固定选项顺序的本地适配器。
分布式调度与缓存模式不同，相同种子不保证输出逐字一致。

本次实测准确率如下：

| 数据集       | LMDeploy | LMDeploy + Mooncake |
| ------------ | -------- | ------------------- |
| GPQA Diamond | 88.95%   | 89.14%              |
| AIME 2025    | 95.63%   | 95.52%              |
| GSM8K        | 97.19%   | 97.35%              |
| MMMU-Pro     | 82.66%   | 83.41%              |

每组完成 5593 条正式评测，最终记录均无请求错误。计分只使用最终回答文本；
达到输出上限或最终文本为空的样本保留在分母内，不选择性重跑。
两组逐题输入和生成参数已核对一致。
