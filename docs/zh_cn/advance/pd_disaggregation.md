# 基于 Mooncake 的 Prefill/Decode 分离

PD（Prefill/Decode）分离把 prompt 处理与 token 生成拆到不同 worker 上。Prefill
worker 完整执行一次 prompt，Decode worker 导入生成的缓存后继续解码。PyTorch 引擎
使用 [Mooncake](https://github.com/kvcache-ai/Mooncake) 的 transfer engine（TE）
完成完整 prompt 状态的零拷贝 RDMA 交接。

## 原理

1. Router 把请求发送到某个 Prefill worker。
2. Prefill 处理完整 prompt，并导出：
   - target 与 draft 的 attention KV 块；
   - hybrid attention 模型所需的 recurrent 和 auxiliary 状态；
   - 完整的 prompt block table 与位置信息；
   - 首个输出 token、其 logprobs 和采样状态；
   - 展开后的 token ID 与多模态内容标识。
3. Decode 把传输结果导入自己的缓存池并继续解码，不重新计算 prompt。首个 token
   直接来自交接的采样状态。
4. Prefill 保留源端的块，直到 Decode 通知释放或租约过期。如果无法确认所有 rank 的
   原生 I/O 都已结束，Decode 会继续隔离目标缓冲区。

Decode 用共享前缀块替换私有 KV 块后，后续推理可以立即使用共享块。即使原会话已经结束，
也要等所有 TP 分片完成最后一次使用旧块的推理，或执行端排空后，新的 PD 接收才能复用旧块。

Mooncake TE 对每个 worker 的 GPU 缓存池只注册一次，校验双方执行 schema 兼容后，
只传输选定的块区间。Prefill 和 Decode 的缓存容量、DP/EP 布局可以不同，但模型执行
契约必须一致。

PD 可以与 [Mooncake Store 多级缓存](./mooncake_store.md)同时使用。此时 Prefill 使用
`kv_both`，既恢复已缓存前缀又发布新块；Decode 使用 `kv_producer`，把 decode
checkpoint 保存下来供后续轮次复用。PD 模式下 Decode 不能使用 `kv_consumer` 或
`kv_both`，启动时会直接拒绝。

多模态请求由 Prefill 完成媒体加载和预处理，并交接媒体标识与续写位置。正常情况下
Decode 不下载、不预处理媒体。若发生抢占需要本地重算，Decode 会异步重新加载媒体，
并与 Prefill 交接的内容和位置校验后再继续。图片 URL 或路径必须在首次重算之前保持
可访问且内容不变；base64 图片随请求保留。

## Sage2.1-Flash FP8 与 DFlash2

P 和 D 各用一个 Ray 实例。两端使用相同的目标模型、BF16 草稿权重、验证模式和并行配置。
单机八卡时，两端都用 DP4/TP1/EP4，P 设置 `CUDA_VISIBLE_DEVICES=0,1,2,3`，D 设置为
`4,5,6,7`。两端的 `LMDEPLOY_DP_MASTER_PORT` 应不同，API 端口范围不能重叠。
每端八卡时可选 DP4/TP2/EP8 或 DP8/TP1/EP8。传输使用 Mooncake TE
和 RDMA，可启用本地前缀缓存。请关闭 Mooncake Store 和 decode checkpoint。

| 验证方式         | 两端的启动选项                              | D 每轮验证的草稿数 |
| ---------------- | ------------------------------------------- | ------------------ |
| 固定 K=7         | `--speculative-num-draft-tokens 7`          | 7                  |
| 自适应验证（AV） | 同上，追加 `--enable-adaptive-verification` | 0 到 7             |

两种模式下，P 都先生成一个确定的首 token，再用它作为锚点提议 7 个草稿。
只有首 token 计入已生成长度。v4 交接消息携带每个草稿位置的候选 ID 和条件概率，
使 D 能按 P 实际使用的分布执行拒绝采样。KV 和循环状态经 RDMA 传输。

开启 AV 后，P 还会传递草稿特征。D 使用本地接受率估计器分配验证预算，
并为目标模型的输出预留一个位置。假设请求最多生成 4 个 token，P 已生成 1 个，
则 D 首轮最多验证 2 个草稿。如果首 token 已触发停止条件，D 直接完成请求。

在两端分别设置 `ROLE` 为 `Prefill` 和 `Decode`，将 `PORT` 设为各自的起始端口。
`TARGET` 和 `DRAFT` 指向对应权重目录。以下命令使用固定 K=7。

```bash
lmdeploy serve api_server "$TARGET" --model-name Sage2.1-Flash --backend pytorch \
  --server-port "$PORT" --role "$ROLE" --migration-backend Mooncake \
  --distributed-executor-backend ray --dp 4 --tp 1 --ep 4 --moe-backend deepgemm_mega_moe \
  --session-len 131072 --max-batch-size 16 --max-prefill-token-num 8192 \
  --enable-prefix-caching --prefix-cache-state-budget 16 --prefill-save-alignment 1024 \
  --speculative-algorithm dflash --speculative-draft-model "$DRAFT" \
  --speculative-num-draft-tokens 7 --enable-abort-handling
```

如需启用主模型分段 CUDA 图，两端都添加 `--piecewise-cudagraph-max-tokens 8192`。
纯解码轮保留完整 CUDA 图。每个 DP rank 暴露一个 API 端口，请按下文 Router 示例
注册所有端口。后续 MTP 示例的 Store 参数仅适用于该示例。跨机 GPU 执行仍待验证。

## 支持范围

| 项目     | 支持情况                                                                             |
| -------- | ------------------------------------------------------------------------------------ |
| 后端     | 仅 PyTorch                                                                           |
| 传输     | Mooncake TE over RDMA；后端要求至少一张 RDMA 网卡                                    |
| 设备     | 支持 GPUDirect RDMA 的 NVIDIA GPU                                                    |
| DCP      | `--dcp 1`；不支持 attention context parallel                                         |
| 缓存分配 | 仅 GPU；`num_cpu_blocks` 必须为 `0`                                                  |
| 块大小   | 两端的逻辑块大小 `block_size` 和物理页大小 `kernel_block_size` 须分别一致            |
| KV 淘汰  | 需要完整 prompt block table；滑动窗口淘汰会被拒绝                                    |
| 模型     | 缓存 schema 兼容的 PyTorch 模型；已验证 GLM-5.3-Flash（hybrid attention、MTP）等模型 |

Prefill 和 Decode 必须满足：

- 模型 revision 和权重相同；
- dtype 和量化方式相同；
- 缓存布局相同；
- attention TP 配置相同；
- 启用 MTP 时，MTP 方法和 draft token 数相同。

两者的 DP/EP 大小和缓存容量可以不同。注册到同一 router 的所有 worker 必须暴露
相同的 model name。

当前交接协议为 version 4。升级时请同时更新 Prefill、Decode 和 router；混部会被
拒绝或导致请求处理异常。

## 部署

下面的示例对应已验证的 GLM-5.3-Flash 配置：8 张 H200，4 张用于 Prefill、4 张用于
Decode，每个池 DP4/EP4，Ray 执行器，本地前缀缓存，MTP 使用 5 个 draft token。

### 1. 安装依赖

```shell
# CUDA 12
pip install mooncake-transfer-engine==0.3.14

# CUDA 13
pip install mooncake-transfer-engine-cuda13==0.3.14
```

-请安装 [LMDeploy Router](https://github.com/DeepLink-org/router/releases) v0.1.2
-或更高版本。包括 v0.1.1 在内的更早版本在 PD 模式下会拒绝
-`--policy sticky_least_loaded`，且不会返回 `cache_block_ids`，无法运行本文示例。
-启动前检查 RDMA 设备：

```shell
ibv_devices
```

### 2. 启动 Mooncake master 和配置

```bash
mooncake_master \
  -rpc_port=50051 \
  -rpc_thread_num=4 \
  -default_kv_lease_ttl=30000 \
  -eviction_high_watermark_ratio=0.95 \
  -eviction_ratio=0.1 \
  -logtostderr
```

```json
{
  "mode": "embedded",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "store-master:50051",
  "global_segment_size": "128GB",
  "local_buffer_size": "4GB",
  "protocol": "rdma",
  "device_name": "mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7",
  "enable_offload": false
}
```

PD 可以独立于 Store 运行。本示例同时启用了多级缓存，请确保每个 Ray worker 都能
通过第 3、4 步中的 `mooncake_config_path` 读取上述 JSON 文件。

### 3. 启动 Prefill worker

```bash
export MC_TE_FILTERS=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7
export LMDEPLOY_DP_MASTER_ADDR=127.0.0.1
export LMDEPLOY_DP_MASTER_PORT=10500
export CUDA_VISIBLE_DEVICES=0,1,2,3

lmdeploy serve api_server /path/to/GLM-5.3-Flash \
  --dp 4 \
  --ep 4 \
  --backend pytorch \
  --model-name GLM-5.3-Flash \
  --server-port 20500 \
  --enable-prefix-caching \
  --max-batch-size 16 \
  --cache-max-entry-count 0.7 \
  --reasoning-parser default \
  --tool-call-parser glm47 \
  --max-prefill-token-num 8192 \
  --session-len 1048576 \
  --log-level INFO \
  --distributed-executor-backend ray \
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"mooncake_config_path":"/path/to/mooncake_config.json"}}' \
  --prefill-save-alignment 64 \
  --prefix-cache-state-budget 16 \
  --speculative-algorithm deepseek_mtp \
  --speculative-num-draft-tokens 5 \
  --prefill-save-last-only \
  --enable-abort-handling \
  --role Prefill \
  --migration-backend Mooncake
```

### 4. 启动 Decode worker

```bash
export MC_TE_FILTERS=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7
export LMDEPLOY_DP_MASTER_ADDR=127.0.0.1
export LMDEPLOY_DP_MASTER_PORT=10700
export CUDA_VISIBLE_DEVICES=4,5,6,7

lmdeploy serve api_server /path/to/GLM-5.3-Flash \
  --dp 4 \
  --ep 4 \
  --backend pytorch \
  --model-name GLM-5.3-Flash \
  --server-port 20700 \
  --enable-prefix-caching \
  --max-batch-size 16 \
  --cache-max-entry-count 0.7 \
  --reasoning-parser default \
  --tool-call-parser glm47 \
  --max-prefill-token-num 512 \
  --session-len 1048576 \
  --log-level INFO \
  --distributed-executor-backend ray \
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_producer","kv_connector_extra_config":{"mooncake_config_path":"/path/to/mooncake_config.json"}}' \
  --prefill-save-alignment 64 \
  --prefix-cache-state-budget 16 \
  --speculative-algorithm deepseek_mtp \
  --speculative-num-draft-tokens 5 \
  --prefill-save-last-only \
  --prefix-cache-decode-save-first \
  --prefix-cache-decode-state-interval 1024 \
  --enable-abort-handling \
  --role Decode \
  --migration-backend Mooncake
```

两种角色的差异：

| 配置                        | Prefill                 | Decode                                                                     |
| --------------------------- | ----------------------- | -------------------------------------------------------------------------- |
| `--role`                    | `Prefill`               | `Decode`                                                                   |
| `--migration-backend`       | `Mooncake`              | `Mooncake`                                                                 |
| `--kv-transfer-config` 角色 | `kv_both`               | `kv_producer`                                                              |
| `--max-prefill-token-num`   | 按 prompt 设置，如 8192 | 较小值，如 512                                                             |
| decode checkpoint 选项      | 不需要                  | `--prefix-cache-decode-save-first`、`--prefix-cache-decode-state-interval` |

使用 `--dp 4` 时，API server 为第一个 DP rank 绑定指定端口，并自动选择后续端口。
DP 模式下它还会绑定 `get_host_ip()` 并忽略 `--server-name`；应使用启动日志中打印的
URL。即使在同一台机器上，router 使用 `127.0.0.1` 也无法访问 worker。请将下面的
`PD_WORKER_HOST` 设为该 IP，并按各 DP 进程实际监听的地址注册。

### 5. 启动 router

```bash
# 将 YOUR_DP_SERVER_IP 替换为 DP server 启动日志中打印的 IP。
export PD_WORKER_HOST=YOUR_DP_SERVER_IP

lmdeploy-router \
  --host 0.0.0.0 \
  --port 9990 \
  --prometheus-host 0.0.0.0 \
  --prometheus-port 6100 \
  --policy sticky_least_loaded \
  --intra-node-data-parallel-size 1 \
  --request-timeout-secs 14400 \
  --lmdeploy-pd-disaggregation \
  --lmdeploy-migration-protocol rdma \
  --lmdeploy-rdma-link-type ib \
  --prefill "http://${PD_WORKER_HOST}:20500" \
  --prefill "http://${PD_WORKER_HOST}:20501" \
  --prefill "http://${PD_WORKER_HOST}:20502" \
  --prefill "http://${PD_WORKER_HOST}:20503" \
  --decode "http://${PD_WORKER_HOST}:20700" \
  --decode "http://${PD_WORKER_HOST}:20701" \
  --decode "http://${PD_WORKER_HOST}:20702" \
  --decode "http://${PD_WORKER_HOST}:20703"
```

`--policy sticky_least_loaded` 同时作用于两个池；也可以用 `--prefill-policy` 和
`--decode-policy` 分别配置。每个池独立维护会话分配，后续轮次可以被路由到已经持有
匹配前缀的 worker。

客户端访问 router 地址：

```shell
curl http://127.0.0.1:9990/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"GLM-5.3-Flash","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

同一 router 注册的所有 worker 必须提供相同的 model name。不要把 Prefill 和
Decode worker 注册到不同 router。

### RDMA 亲和性与传输线程

PyTorch Mooncake PD 后端根据已注册 buffer 的 GPU/NUMA 拓扑选择网卡，不再按 worker
rank 分配单张网卡。启动 worker 前限定业务网络允许使用的设备：

```shell
export MC_TE_FILTERS=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7
```

该变量会转发给 Ray worker。Prefill 和 Decode 可以使用相同的白名单，Mooncake 在
集合内根据实际 GPU 位置选择就近网卡，并处理 CUDA 设备编号重映射。未设置非空
白名单时，所有可发现的网卡都可能参与选路，包括管理网卡和 VF；拓扑距离不能保证
网络互通或带宽隔离。

`MC_TE_FILTERS` 也会约束同一 worker 中的 Mooncake Store 引擎。Store 显式设置
`device_name` 时，设备发现使用两者的交集。应保持配置一致，并重启 worker 使变更
生效。Store 与 PD 仍可能共享网卡带宽。

每个 worker 默认使用 4 个传输线程，可在启动 API server 前调整：

```shell
export LMDEPLOY_PD_TRANSFER_THREADS=8
```

## 运维与限制

- 单次传输超时为 180 秒。只要原生 I/O 仍在进行，Decode 就会每 30 秒向 Prefill
  续租一次，即使请求已超时或取消。关闭时最多等待 30 秒让原生 I/O 结束。
- Prefill 导出完整 prompt，不支持部分前缀的 PD 交接。会淘汰部分 prompt block
  table 的配置（如滑动窗口 KV 缓存）会被拒绝。
- PD 不支持 DCP 和 CPU KV 分页。
- GLM-5.3 要求 `block_size=64` 和 `kernel_block_size=64`。对于支持一个逻辑块
  对应多个物理页的模型，Mooncake 会传输该块的所有页。`block_size` 必须是
  `kernel_block_size` 的正整数倍，两个参数在 Prefill 和 Decode 两端须分别一致。
- 使用 Store 连接器时，Decode 必须为 `kv_producer`；Prefill 可使用 `kv_both`，
  既恢复已有前缀又发布新块。
- Store 与 PD 共享 RDMA 带宽，容量规划需要同时考虑两者。

## 故障排查

- **找不到 RDMA 设备**：Mooncake 初始化报 `No RDMA devices available`。检查
  `ibv_devices`、RDMA 驱动以及容器内的设备映射。
- **选错网卡**：设置 `MC_TE_FILTERS` 并重启所有 worker。
- **启动时对端校验失败**：核对模型 revision、dtype、`block_size`、
  `kernel_block_size`、attention TP 和 MTP 配置。
- **传输超时**：检查网络可达性和 `LMDEPLOY_PD_TRANSFER_THREADS`。超时后若原生
  I/O 仍在进行，Decode 仍会定期续租。Prefill 连续 300 秒未收到续租请求后，
  可回收源缓冲区。租约过期不会释放 Decode 的目标缓冲区。所有 rank 都确认原生
  I/O 已结束后，Decode 才会解除隔离。
- **经 router 请求失败**：确认所有端点使用相同 model name 注册，且 Prefill 与
  Decode 使用相同版本的 PD router 协议。
