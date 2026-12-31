# 请求分发服务器

LMDeploy 内置的 proxy 服务及 `lmdeploy serve proxy` 命令已移除。推荐使用 [LMDeploy Router](https://github.com/DeepLink-org/router)，将请求分发到多个 LMDeploy API server 实例。

## 安装

从 [LMDeploy Router releases](https://github.com/DeepLink-org/router/releases) 下载适合当前平台的 wheel 包，然后执行 `python -m pip install /path/to/lmdeploy_router-<version>-<tags>.whl`，将路径替换为实际下载的文件。

例如，可以直接安装适用于 Linux x86_64 的 v0.1.0 wheel 包：

```shell
python -m pip install https://github.com/DeepLink-org/router/releases/download/v0.1.0/lmdeploy_router-0.1.0-py3-none-linux_x86_64.whl
lmdeploy-router --help
```

## 启动

本文介绍的部署方式中，**每个 `lmdeploy-router` 进程仅支持一个 model name**。注册到同一 Router 的所有 API server 实例必须提供相同的模型，并使用相同的模型名称；如果设置了 `--model-name`，所有实例必须使用相同的值。不同 model name 应使用独立的 Router 进程和端口。下文的普通路由模式不会根据请求中的 `model` 筛选 worker，因此注册不同的 model name 可能导致请求被分发到不支持目标模型的 worker。

先启动 Router。API server 支持动态注册，因此启动时无需指定后端地址：

```shell
lmdeploy-router --host 0.0.0.0 --port 8000 --policy round_robin
```

在同一台机器的另一个终端中启动 API server，通过 `--proxy-url` 指定 Router 地址：

```shell
lmdeploy serve api_server InternLM/internlm2-chat-1_8b \
    --server-name 127.0.0.1 \
    --server-port 23333 \
    --proxy-url http://127.0.0.1:8000
```

可以在其他 GPU 或机器上启动同一模型的更多实例，并注册到同一个 Router。多机部署时，将 `--proxy-url` 设置为可访问的 Router 地址，并将每个 API server 的 `--server-name` 设置为其所在机器上、Router 能够访问的本机 IP。`--server-name` 同时用于监听和生成向 Router 注册的 worker URL，因此保留默认值 `0.0.0.0` 无法向 Router 提供可访问的远端 worker 地址。Router 自身仍可使用 `--host 0.0.0.0` 监听。

例如，Router 位于 `10.0.0.10`，API server 位于 `10.0.0.20`，则在 `10.0.0.20` 上执行：

```shell
lmdeploy serve api_server InternLM/internlm2-chat-1_8b \
    --server-name 10.0.0.20 \
    --server-port 23333 \
    --proxy-url http://10.0.0.10:8000
```

客户端通过 Router 地址访问兼容 OpenAI 的接口，包括 `/v1/models`、`/v1/chat/completions` 和 `/v1/completions`。例如，上述同机部署可使用：

```shell
curl http://127.0.0.1:8000/v1/models
```

## 节点管理

API server 通过 `--proxy-url` 自动注册。使用以下命令查询 Router 管理的所有 worker：

```shell
curl http://127.0.0.1:8000/list_workers
curl http://127.0.0.1:8000/workers
```

`/list_workers` 在 `urls` 字段中返回 worker 地址；`/workers` 在 `workers` 字段中返回详细信息，包括 `url`、`is_healthy` 和 `worker_type`。两者都包含静态配置和动态注册的 worker。在 worker 尚未就绪时，可以通过 `/liveness` 检查 Router 是否存活。

`/nodes/status` 只返回通过 `/nodes/add` 注册的元数据，包括 LMDeploy 使用 `--proxy-url` 上报的信息。即使 Router 已通过其他方式添加 worker，该接口也可能返回 `{}`。模型名称应单独通过 `/v1/models` 查询；worker 元数据中的 `model_id` 可能是 `unknown`。

删除节点时，通过 JSON 请求体传递节点 URL：

```shell
curl -X POST http://127.0.0.1:8000/nodes/remove \
    -H 'Content-Type: application/json' \
    -d '{"url": "http://127.0.0.1:23333"}'
```

LMDeploy Router 也支持 `/nodes/add` 和 `/nodes/remove`。请求格式和部署细节请参考其 [LMDeploy 支持指南](https://github.com/DeepLink-org/router/blob/main/docs/lmdeploy_support_guide.md)。旧 proxy 的 Swagger UI 和 `proxy_config.json` 不再提供。

旧的 `/nodes/terminate_all` 接口不再提供。如需停止 API server，请终止自己管理的进程；如果启动时启用了 `--allow-terminate-by-client`，也可以直接向各 API server 发送 `GET /terminate`。随后通过 `POST /nodes/remove` 从 Router 注销对应的 URL；注销 worker 不会终止其进程。

:::{note}
`GET /terminate` 受[管理端点门禁](api_server.md#管理端点安全)约束：跨节点终止时，
Router 与 api_server 需共享 `--management-key` / `--api-keys` token，或同机部署，
或临时设置 `--allow-insecure-management`。配置了 `--api-keys` 时，
api_server 注册到 Router 的请求会自动携带 Bearer。
:::

## Prefill/Decode 分离部署

PD 分离部署时，使用 LMDeploy 专用模式启动 Router：

```shell
lmdeploy-router --host 0.0.0.0 --port 8000 \
    --lmdeploy-pd-disaggregation \
    --policy round_robin
```

随后启动 PyTorch API server，分别指定 `--role Prefill` 或 `--role Decode`，并使用同一个 `--proxy-url`。注册到同一 Router 的所有 Prefill 和 Decode 实例必须提供相同的模型，并使用相同的模型名称。完整部署方式和支持范围见 [PD 分离指南](../advance/pd_disaggregation.md)。

PyTorch Mooncake PD 后端默认每个 worker 使用 4 个传输线程，所有 peer 共享线程池和相同数量的提交 slot。
启动 API server 前可通过环境变量 `LMDEPLOY_PD_TRANSFER_THREADS` 设置线程数，取值必须为正整数；该配置也会透传给 Ray workers。例如：

```shell
export LMDEPLOY_PD_TRANSFER_THREADS=8
```

使用 Rust lmdeploy-router 的完整 prefill PD 链路时，Prefill 处理图片并传输完整的 prompt KV/状态缓存、首个输出 token、展开后的 token IDs、图片身份和后续位置状态。Decode 保存原始图文请求，正常 decode 不下载或预处理图片。请求被抢占、需要本地重算时，Decode 异步读取和预处理图片，校验其内容及位置与 Prefill 一致，然后恢复原请求；补齐后的数据保留至请求结束，可用于后续重算。图片 URL/路径必须在首次重算时仍可访问且内容不变；base64 图片随请求保存。handoff 不传输图片或视觉 embedding。该链路使用 handoff version 4，需要同时更新 Prefill、Decode 和 router，无需新增部署参数。

## 分发策略

通过 `--policy` 选择策略，例如 `round_robin`、`random`、`power_of_two` 或 `consistent_hash`。旧 proxy 的 `--routing-strategy` 和 `--serving-strategy` 参数不适用于 LMDeploy Router。支持的策略和配置项请参考 [Router 文档](https://github.com/DeepLink-org/router)及 `lmdeploy-router --help`。
