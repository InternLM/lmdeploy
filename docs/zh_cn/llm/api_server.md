# 部署 LLM 类 openai 服务

本文主要介绍单个模型在单机多卡环境下，部署兼容 openai 接口服务的方式，以及服务接口的用法。为行文方便，我们把该服务名称为 `api_server`。对于多模型的并行服务，请阅读[请求分发服务器](./proxy_server.md)一文。

在这篇文章中， 我们首先介绍服务启动的两种方法，你可以根据应用场景，选择合适的。

其次，我们重点介绍服务的 RESTful API 定义，以及接口使用的方式，并展示如何通过 Swagger UI、LMDeploy CLI 工具体验服务功能

## 启动服务

以 huggingface hub 上的 [internlm2_5-7b-chat](https://huggingface.co/internlm/internlm2_5-7b-chat) 模型为例，你可以任选以下方式之一，启动推理服务。

### 方式一：使用 lmdeploy cli 工具

```shell
lmdeploy serve api_server internlm/internlm2_5-7b-chat --server-port 23333
```

api_server 启动时的参数可以通过命令行`lmdeploy serve api_server -h`查看。
比如，`--tp` 设置张量并行，`--session-len` 设置推理的最大上下文窗口长度，`--cache-max-entry-count` 调整 k/v cache 的内存使用比例等等。

### 方式二：使用 docker

使用 LMDeploy 官方[镜像](https://hub.docker.com/r/openmmlab/lmdeploy/tags)，可以运行兼容 OpenAI 的服务。下面是使用示例：

```shell
docker run --runtime nvidia --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    --env "HUGGING_FACE_HUB_TOKEN=<secret>" \
    -p 23333:23333 \
    --ipc=host \
    openmmlab/lmdeploy:latest \
    lmdeploy serve api_server internlm/internlm2_5-7b-chat
```

在这个例子中，`lmdeploy server api_server` 的命令参数与方式一一致。

每个模型可能需要 Docker 映像中未包含的特定依赖项。如果遇到问题，您可能需要根据具体情况自行安装这些依赖项。如有疑问，请参阅特定模型的项目以获取文档。

例如，对于 Llava

```
FROM openmmlab/lmdeploy:latest

RUN apt-get update && apt-get install -y python3 python3-pip git

WORKDIR /app

RUN pip3 install --upgrade pip
RUN pip3 install timm
RUN pip3 install git+https://github.com/haotian-liu/LLaVA.git --no-deps

COPY . .

CMD ["lmdeploy", "serve", "api_server", "liuhaotian/llava-v1.6-34b"]
```

### 方式三：部署到Kubernetes集群

使用[kubectl](https://kubernetes.io/docs/reference/kubectl/)命令行工具，连接到一个运行中Kubernetes集群并部署internlm2_5-7b-chat模型服务。下面是使用示例（需要替换`<your token>`为你的huggingface hub token）：

```shell
sed 's/{{HUGGING_FACE_HUB_TOKEN}}/<your token>/' k8s/deployment.yaml | kubectl create -f - \
    && kubectl create -f k8s/service.yaml
```

示例中模型数据来源于node上的本地磁盘（hostPath），多副本部署时考虑替换为高可用共享存储，通过[PersistentVolume](https://kubernetes.io/docs/concepts/storage/persistent-volumes/)方式挂载到容器中。

### 日志输出

LMDeploy 的 Python 日志、周期性吞吐统计，以及 Uvicorn 的访问和错误日志均由后台线程输出。
每个输出队列最多保存 8192 条记录；队列满时丢弃新日志（包括错误日志），格式化或输出失败时也丢弃，
不会同步向 stderr 打印兜底错误。退出时不等待日志输出，因此尚未输出的记录可能丢失。
`LMDEPLOY_LOG_FILE` 指定文件的创建操作在 logger 初始化时启动的后台线程中执行。
首次打开文件失败时，通过异步控制台 handler 报告一次错误；后续日志会重试打开文件，但不重复报告该错误。
logger 初始化不会等待文件打开或错误提示输出。

日志在调用线程完成格式化，队列只保存确定的字符串，不保留可变参数、额外字段或异常对象的引用。
后台线程有日志就按入队顺序逐条输出，不等待固定周期或攒批；0.1 秒的空闲超时仅用于检查关闭状态，
新日志入队会立即唤醒线程。生产者只在入队和初始化日志线程时短暂持锁，格式化和输出 I/O 均不持有该锁。

`--log-level` 控制 LMDeploy 日志（包括吞吐统计），`UVICORN_LOG_LEVEL` 控制 Uvicorn 日志。
API 端口和独立 monitoring 端口共用 Uvicorn 日志处理器。
上述保证适用于这些 Python 日志处理器；第三方库和原生后端日志使用各自的输出策略。

## 管理端点安全

除公开的推理端点（`/v1/*`、`/generate`、`/health` 等）之外，api_server 还暴露一组**管理端点**：
权重更新（`/update_weights`、`/init_weights_update_group`、`/update_weights_from_ipc`、
`/update_weights_from_distributed`、`/destroy_weights_update_group`）、引擎生命周期
（`/sleep`、`/wakeup`、`/is_sleeping`、`/abort_request`、`/terminate`）以及 PD 控制面
（`/distserve/*`）。这些端点可以替换模型权重、卸载引擎甚至终止进程，绝不能暴露给不可信的客户端。

默认配置下，管理面是**加门禁，而不是关掉**。每个管理请求按顺序判定：

1. 源地址是**回环接口**（`127.0.0.1` / `::1`）——放行。同机 RL 回路（XTuner、
   checkpoint-engine）零配置、零感知。
2. 请求携带有效的 `Authorization: Bearer <key>`（匹配 `--management-key` **或**
   `--api-keys`）——放行。
3. 启动时设置了 `--allow-insecure-management`——放行并记录 WARNING
   （精确恢复旧行为的逃生门）。
4. 否则返回 `403`，响应体内附带修复指引：

```json
{
  "error": "management endpoint requires authentication for non-loopback clients",
  "remediation": [
    "add --management-key <key> and send 'Authorization: Bearer <key>'",
    "or start with --allow-insecure-management to restore legacy behavior",
    "or use --management-api-mode=separate-port for hard isolation"
  ]
}
```

每个管理请求都会输出一条 INFO 审计日志
（`management <method> <path> from <client host>`）；当管理端点在无任何 key 的情况下
可被远程访问时，启动日志会给出 WARNING。

### 挂载模式

| `--management-api-mode` | 行为                                                   |
| ----------------------- | ------------------------------------------------------ |
| `auto`（默认）          | 管理端点留在主端口，按上述门禁矩阵鉴权。               |
| `separate-port`         | 管理端点迁移到独立监听端口；主端口对这些路径返回 404。 |
| `off`                   | 完全不挂载管理端点。                                   |

使用 `separate-port` 时，通过 `--management-api-port`（必填，不能与 `--server-port`、
`--monitoring-port` 冲突）和 `--management-api-host`（默认 `127.0.0.1`：同机 RL 开箱即用；
跨节点 PD 控制面请改为内网 IP）指定监听。DP 模式下每个副本各占一个管理端口
（`port`、`port + 1`、…），与 `--monitoring-port` 的规则一致。

```shell
lmdeploy serve api_server <model> \
    --management-api-mode separate-port \
    --management-api-port 23334 \
    --management-key <key>

curl -s -X POST -H 'Authorization: Bearer <key>' localhost:23334/sleep
```

`/terminate` 在此门禁之外还保留自己的 `--allow-terminate-by-client` 开关：两者都允许时请求才会执行。

## RESTful API

LMDeploy 的 RESTful API 兼容了 OpenAI 以下 3 个接口：

- /v1/chat/completions
- /v1/models
- /v1/completions

对于 `/v1/chat/completions`，内容数组中的每个块必须是包含受支持 `type` 的对象。
未知或缺失的块类型、非对象内容块会在生成前返回 HTTP 400，`stream=true` 时也一样。
错误消息会指出具体位置，例如 `messages[0].content[1].type`，不会再静默删除不支持的内容块。

服务启动后，你可以在浏览器中打开网页 http://0.0.0.0:23333，通过 Swagger UI 查看接口的详细说明，并且也可以直接在网页上操作，体验每个接口的用法，如下图所示。

![swagger_ui](https://github.com/InternLM/lmdeploy/assets/4560679/b891dd90-3ffa-4333-92b2-fb29dffa1459)

若需要把服务集成到自己的项目或者产品中，我们推荐以下用法：

### 采样默认值

请求中显式指定的采样参数优先于模型或服务端默认值。如果两者均未提供温度，
LMDeploy 使用 `temperature=1.0`。要保留之前的兜底行为，请显式设置
`temperature=0.8`。贪心解码行为不变。

设置 `top_k=0` 或 `top_k=-1` 均可关闭 top-k 过滤，也可覆盖模型或服务端的正整数默认值。
两种写法都会在进入推理后端前统一为 `0`。小于 `-1` 的值会被拒绝。
该行为适用于 Chat Completions、Completions、Responses、Anthropic Messages、
`/generate` 和 Python `GenerationConfig`。使用 OpenAI Python 客户端时，传入
`extra_body={"top_k": -1}`。

### 查看渲染后的 chat prompt

向 `/v1/chat/completions` 传入 `return_prompt_text=true`，响应会包含实际渲染的 `prompt_text`。使用 Python OpenAI 客户端时传入 `extra_body={"return_prompt_text": True}`；原始 JSON 同时支持顶层字段和该嵌套对象，顶层值优先。流式响应在每个 choice 的首个 chunk 中返回 prompt。该值来自实际模板输出，推理强度标记取决于模型模板；原始 `input_ids` 请求没有渲染 prompt，返回 `null`。未请求时不返回此字段。

### 返回 Chat token IDs

向 `/v1/chat/completions` 传入 `return_token_ids=true`，响应顶层会返回
`prompt_token_ids`，每个 choice 中保留生成部分的 `output_ids`。使用 Python
OpenAI 客户端时传入 `extra_body={"return_token_ids": True}`；原始 JSON 同时支持
顶层字段和该嵌套对象，顶层值优先。未请求时不返回新增的 `prompt_token_ids` 字段，
该开关与 `return_prompt_text`、logprobs 独立生效。

输入 IDs 来自准备传给生成过程的输入，包含聊天模板 token，不会通过重新编码
`prompt_text` 来还原。直接传入 `input_ids` 时，即使没有渲染文本，也会返回
预处理后的输入 IDs。

例如，非流式响应包含：

```json
{
  "prompt_token_ids": [101, 102, 103],
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "..."},
      "output_ids": [201, 202],
      "finish_reason": "stop"
    }
  ]
}
```

流式响应在每个 choice 的首个数据 chunk 中返回完整输入 IDs，即使该 chunk
没有可见文本。`n > 1` 时，此字段可能出现在多个 chunk 中；多个 choice 合并到
同一 chunk 时，共用一份顶层字段。客户端保存一份完整输入列表即可，仅按 choice
分别拼接增量 `output_ids`。仅包含 usage 的 chunk 不携带输入 IDs。

这些 IDs 可用于固定序列打分和控制 token 排障，但此开关本身不会请求 logprobs，
也不改变 `output_ids` 原有的停止 token 过滤行为。回放时仍需保存模型和 tokenizer
版本及推理配置；多模态请求还需要原始媒体及预处理配置。

### 使用 PyTorch 返回更多 Chat logprobs

使用 `--backend pytorch --logprobs-mode raw_logprobs` 启动服务。Chat 请求允许
`0 <= top_logprobs <= vocab_size`，上限取自已加载模型的输出词表，多进程引擎同样适用。
对于 154880 词表的模型，在请求中添加
`"logprobs": true, "top_logprobs": 154880, "max_completion_tokens": 1` 即可验证。
越界请求返回 HTTP 400；TurboMind 的上限仍为 20。

原始 logprobs 在 temperature、惩罚及采样过滤前计算。分析分布时，若已选 token 不在
`top_logprobs` 中，应合并外层的分数。无 tokenizer 映射的 ID 使用 `token_id:<id>` 标识，
不提供 bytes。全词表响应较大，建议限制输出 token 数。
低精度分数存在舍入误差，分析时可对完整返回分布重新归一化。

支持 Chat 的流式和非流式请求。Responses 忽略 `top_logprobs`；
Messages 的 `return_logprob` 仅返回已生成 token 的分数。

### 使用 openai 接口

使用默认响应解析器时，`json_object`、`json_schema` 和 `regex_schema` 约束整个生成序列。这些模式通过聊天模板关闭思考，并将受约束的输出放入 `content`，流式响应同样如此；答案中的协议标签字符串按普通数据保留。强制工具调用使用独立的标签语法，仍可包含思考。

最后一条非空 assistant 消息会作为续写前缀。普通文本前缀的续写放入 `content`；若前缀停在显式的 `<think>` 块内，则继续输出到思考通道。

原始 JSON 请求也支持在 `extra_body` 中传入 `enable_thinking` 和 `media_io_kwargs`，顶层值优先。新接入建议使用 `chat_template_kwargs={"enable_thinking": false}`；顶层 `enable_thinking` 参数已弃用。

以下代码是通过 openai 包使用 `v1/chat/completions` 服务的例子。运行之前，请先安装 openai 包: `pip install openai`。

```python
from openai import OpenAI
client = OpenAI(
    api_key='YOUR_API_KEY',
    base_url="http://0.0.0.0:23333/v1"
)
model_name = client.models.list().data[0].id
response = client.chat.completions.create(
  model=model_name,
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": " provide three suggestions about time management"},
  ],
    temperature=0.8,
    top_p=0.8
)
print(response)
```

如果你想使用异步的接口，可以尝试下面的例子：

```python
import asyncio
from openai import AsyncOpenAI

async def main():
    client = AsyncOpenAI(api_key='YOUR_API_KEY',
                         base_url='http://0.0.0.0:23333/v1')
    model_cards = await client.models.list()._get_page()
    response = await client.chat.completions.create(
        model=model_cards.data[0].id,
        messages=[
            {
                'role': 'system',
                'content': 'You are a helpful assistant.'
            },
            {
                'role': 'user',
                'content': ' provide three suggestions about time management'
            },
        ],
        temperature=0.8,
        top_p=0.8)
    print(response)

asyncio.run(main())
```

关于其他 openai 接口的调用，也可以如法炮制。详情请参考 openai 官方[文档](https://platform.openai.com/docs/guides/text-generation)

### 工具调用

参考 [api_server_tools](./api_server_tools.md)。

### Anthropic 兼容接口

参考 [api_server_anthropic](./api_server_anthropic.md)。

### OpenAI Responses 兼容接口

参考 [api_server_responses](./api_server_responses.md)。

### 使用 `/generate` 计算输入 token 的 logprob

使用 `--backend pytorch --logprobs-mode raw_logprobs` 启动服务，然后在直接
`/generate` 请求中设置 `return_logprob` 和 `logprob_start_len`：

```bash
curl http://{server_ip}:{server_port}/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "input_ids": [1234, 5678, 9012],
    "return_logprob": true,
    "logprob_start_len": 0,
    "max_tokens": 0
  }'
```

`meta_info.input_token_logprobs` 只发送一次。对于
`N=logprob_start_len`，返回行对应位置 `N` 之后的已处理源 token ids，每项为
`[value, token_id]`。如果直接传入 `input_ids`，即对应
`input_ids[N + 1:]`；如果传入 `prompt` 或图像输入，则在分词和 VLM 占位符扩展后
检查边界。边界后必须至少有一个 token，否则端点会拒绝该请求。流式和非流式都只返回一个终止
payload，流式随后发送 `[DONE]`。

对于通过 `--enable-return-routed-experts` 启动且支持该功能的 MoE 模型，设置
`return_routed_experts: true` 可在同一个响应中获取 `meta_info.routed_experts`。
专家路由行沿用 `routed_experts_start_len` 偏移，独立于输入 logprob 的起始位置。

此直接接口要求设置 `max_tokens=0` 并禁用推测解码。TurboMind、DistServe、代理
`/generate` 以及 OpenAI、Anthropic 和 Responses 协议暂不支持输入 logprob。

### 使用 Java/Golang/Rust

可以使用代码生成工具 [openapi-generator-cli](https://github.com/OpenAPITools/openapi-generator-cli) 将 `http://{server_ip}:{server_port}/openapi.json` 转成 java/rust/golang 客户端。
下面是一个使用示例：

```shell
$ docker run -it --rm -v ${PWD}:/local openapitools/openapi-generator-cli generate -i /local/openapi.json -g rust -o /local/rust

$ ls rust/*
rust/Cargo.toml  rust/git_push.sh  rust/README.md

rust/docs:
ChatCompletionRequest.md  EmbeddingsRequest.md  HttpValidationError.md  LocationInner.md  Prompt.md
DefaultApi.md             GenerateRequest.md    Input.md                Messages.md       ValidationError.md

rust/src:
apis  lib.rs  models
```

### 使用 cURL

cURL 也可以用于查看 API 的输出结果

- 查看模型列表 `v1/models`

```bash
curl http://{server_ip}:{server_port}/v1/models
```

- 对话 `v1/chat/completions`

```bash
curl http://{server_ip}:{server_port}/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "intern-s2-preview",
    "messages": [{"role": "user", "content": "Hello! How are you?"}]
  }'
```

- 文本补全 `v1/completions`

```shell
curl http://{server_ip}:{server_port}/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
  "model": "llama",
  "prompt": "two steps to build a house:"
}'
```

## 同时启动多个 api_server

两步直接启动多机多卡服务。先用下面的代码创建一个启动脚本。然后：

1. 按照[安装说明](proxy_server.md#安装)安装 LMDeploy Router，然后执行 `lmdeploy-router --host 0.0.0.0 --port 8000 --policy round_robin` 启动请求分发服务。
2. torchrun 启动脚本 `torchrun --nproc_per_node 2 script.py InternLM/internlm2-chat-1_8b --proxy_url http://{proxy_node_name}:{proxy_node_port}`. **注意**： 多机多卡不要用默认 url `0.0.0.0:8000`，我们需要输入真实ip对应的地址，如：`11.25.34.55:8000`。多机情况下，因为不需要子节点间的通信，所以并不需要用户指定 torchrun 的 `--nnodes` 等参数，只要能保证每个节点执行一次单节点的 torchrun 就行。

```python
import os
import socket
from typing import List, Literal

import fire


def get_host_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    finally:
        s.close()
    return ip


def main(model_path: str,
         tp: int = 1,
         proxy_url: str = 'http://127.0.0.1:8000',
         port: int = 23333,
         backend: Literal['turbomind', 'pytorch'] = 'turbomind'):
    local_rank = int(os.environ.get('LOCAL_RANK', -1))
    world_size = int(os.environ.get('WORLD_SIZE', -1))
    local_ip = get_host_ip()
    if isinstance(port, List):
        assert len(port) == world_size
        port = port[local_rank]
    else:
        port += local_rank * 10
    if (world_size - local_rank) % tp == 0:
        rank_list = ','.join([str(local_rank + i) for i in range(tp)])
        command = f'CUDA_VISIBLE_DEVICES={rank_list} lmdeploy serve api_server {model_path} '\
                  f'--server-name {local_ip} --server-port {port} --tp {tp} '\
                  f'--proxy-url {proxy_url} --backend {backend}'
        print(f'running command: {command}')
        os.system(command)


if __name__ == '__main__':
    fire.Fire(main)
```

### 示例

为了进一步展示如何在集群环境中使用多机多卡服务。下面提供一个在火山云的用例：

```shell
#!/bin/bash
# 激活 conda 环境
source /path/to/your/home/miniconda3/bin/activate /path/to/your/home/miniconda3/envs/your_env
export HOME=/path/to/your/home
# 获取主节点IP地址（假设 MLP_WORKER_0_HOST 是主节点的IP）
MASTER_IP=${MLP_WORKER_0_HOST}
# 检查是否为主节点
if [ "${MLP_ROLE_INDEX}" -eq 0 ]; then
    # 启动 lmdeploy-router 并放入后台
    echo "Starting lmdeploy-router on master node..."
    PROXY_PORT=8000
    lmdeploy-router --host ${MASTER_IP} --port ${PROXY_PORT} --policy round_robin &
else
    # 这里我们默认调度平台同时启动了所有机器，否则要sleep一会，等待 proxy 启动成功
    echo "Not starting lmdeploy-router on worker node ${MLP_ROLE_INDEX}."
fi
# 启动 torchrun 并放入后台
# 再次强调多机环境下并不需要传--nnodes 或者 --master-addr 等参数，相当于每个机器上执行一次单节点的 torchrun 即可。
torchrun \
--nproc_per_node=${MLP_WORKER_GPU} \
/path/to/script.py \
InternLM/internlm2-chat-1_8b 8 http://${MASTER_IP}:${PROXY_PORT}
# 打印主机的IP地址
echo "Host IP addresses:"
hostname -I
```

## 增量返回 routed experts（PyTorch）

MoE router replay 需要先开启 `PytorchEngineConfig.enable_return_routed_experts`
（服务端 CLI 为 `--enable-return-routed-experts`），再在请求中设置
`return_routed_experts=True`。可选参数 `routed_experts_start_len` 指定返回路由的起始行：

- 支持 Python `GenerationConfig`、`/generate`、`/v1/chat/completions` 和
  [`/v1/messages`](./api_server_anthropic.md)；chat
  支持顶层字段和嵌套 `extra_body`。本字段是 LMDeploy 扩展，
  不是 OpenAI 或 Anthropic 标准字段；不支持 TurboMind 后端。
- 默认 `0`，保持全量返回。必须是非负整数（不接受布尔值、浮点数或字符串），
  且不能超过 tokenization、chat template 和多模态展开后的实际输入长度。
- 设处理后的 prompt 长度为 `P`、生成长度为 `G`，正常返回行范围为
  `[routed_experts_start_len, P + G - 1)`。最后生成的 token 尚未参与模型前向。
  切片后没有剩余行时返回空数组；原本无路由数据时仍不返回数据。该字段不会自动开启路由采集。
- 在最终 finish/cancel 输出处裁剪；使用 Ray shared store 时在 put 前裁剪，
  本地数组输出同样裁剪，返回数据的表示方式不变。不修改 prefix-cache 匹配、缓存路由历史、
  GPU 采集或 target/MTP accepted-route 筛选。缓存命中可以超过此偏移，它不是缓存边界。

例如，OpenAI 客户端可使用以下扩展参数，仅请求从位置 4 开始的路由行
（处理后的 prompt 至少需要 4 tokens）：

```python
extra_body = {
    'return_routed_experts': True,
    'routed_experts_start_len': 4,
}
# 将 extra_body=extra_body 传给 client.chat.completions.create(...)。
```

`/generate` 将两个字段直接放在 JSON 请求体中；Python 使用
`GenerationConfig(return_routed_experts=True, routed_experts_start_len=4)`。

Partial continuation 示例：输入 `A B C`，生成 `D E` 后暂停，客户端已保留
`A B C D` 的 4 行路由。续跑输入 `A B C D E` 时，偏移应设为 **4，而不是 5**；
若继续生成 `F G`，仅返回 `E F` 的路由，拼接后恢复完整 6 行。
只有历史路由恰好覆盖未修改的 token 前缀时，才使用 `len(resumed_prompt_ids) - 1`。
客户端须校验长度并拼接，本 PR 不实现客户端续跑逻辑；编辑历史或插入 tool tokens
需要额外连续性检查。旧服务端可能忽略新字段，客户端须检查返回长度，不能直接拼接旧全量响应。

该选项只减少重复返回的路由行，不减少 GPU→CPU 全量采集、内部缓存或训练所需的最终完整历史。

## FAQ

1. 当返回结果结束原因为 `"finish_reason":"length"`，这表示回话长度超过最大值。如需调整会话支持的最大长度，可以通过启动`api_server`时，设置`--session_len`参数大小。

2. 当服务端显存 OOM 时，可以适当减小启动服务时的 `backend_config` 的 `cache_max_entry_count` 大小

3. API 服务如何处理请求中 `stop` 字段指定的停止串？

   - **单 token 停止串。** 如果模型的 tokenizer 将停止串单独编码为一个 token，引擎生成任一匹配的 token ID 就会停止。词表里可能有多个条目都包含这段文字。如果候选 ID 超过 5 个，LMDeploy 只保留单独解码后恰好等于停止串的 ID，最多保留 5 个。如果没有留下候选 ID，则使用停止串自身编码得到的 ID。模型用多个 token 拼出相同文字时，不会触发这项 ID 检查。
   - **GLM 聊天请求中的多 token 停止串。** 在 `/v1/chat/completions` 启用 GLM 的 token ID 解析器且 `ignore_eos` 为默认值 `false` 时，服务端会在助手正文 `content` 中匹配这些停止串，即使它们跨越多个输出批次。例如，请求传入 `stop=["STOP_HERE"]` 后，模型在思考或工具调用中提到 `STOP_HERE` 可以继续生成。如果正文是 `answerSTOP_HEREtail`，默认只返回 `answer`。流式和非流式请求都支持，同一请求中的单 token 停止串仍由引擎按 ID 判断。
   - **客户端匹配。** 对于 `/v1/completions`，以及未启用上述 GLM 正文匹配的 `/v1/chat/completions` 请求，服务端会跳过多 token 停止串。需要遇到这类字符串就停止时，可以使用流式客户端，每收到一批就检查已拼接的文本，匹配成功后退出读取循环。这样也能识别从上一批末尾延续到下一批开头的停止串。

4. 自定义对话模板，请参考[chat_template.md](../advance/chat_template.md)
