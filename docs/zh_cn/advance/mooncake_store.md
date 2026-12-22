# 基于 Mooncake Store 的多级 KV Cache

PyTorch 引擎可以把 [Mooncake Store](https://github.com/kvcache-ai/Mooncake)
作为 GPU 本地前缀缓存之后的共享 KV Cache 池。一级缓存（L1）是每个引擎实例私有
的显存前缀缓存；二级缓存（L2）是 Mooncake Store，由指向同一 Store 的所有
worker 和实例共享。因此，一个前缀只需计算一次，在本地缓存被淘汰后、跨副本、
或新实例启动后都可以复用。

该特性与 PD 分离相互独立。两者同时使用时，请参阅
[PD 分离](./pd_disaggregation.md)。

## 原理

- **内容寻址。** 对完整的缓存块按 token ID 做链式 SHA-256。摘要同时包含块大小、
  adapter 标识和多模态内容标识，因此图片或 LoRA 不同的前缀不会互相命中。
  adapter 标识取 adapter 名称而不是权重：共享命名空间的副本必须保证同名 adapter
  对应完全相同的权重；权重变化后应改用新的 adapter 名称或新的 `cache_prefix`。
  MTP 匹配还会包含 draft cache 消费的已接受后继 token。prompt 末尾不完整的块
  不会写入 Store。
- **prefill 前查询。** 调度器对 prompt 前缀计算哈希并异步查询 Store。命中后，
  匹配的块通过 RDMA 直接装入 GPU 块，无需 host 中转；prefill 只计算未命中的后缀。
- **异步写入。** prefill 完成后在后台发布已完成的块。Hybrid 模型可选择在
  decode checkpoint 处或本轮生成结束时发布。默认不发布生成的 token。
  保存不阻塞推理；当 Store 或传输额度落后于引擎时，
  本次保存会被跳过，稍后的 checkpoint 可以重试。
- **Hybrid attention。** 含线性注意力层的模型除了 full-attention KV 块，还需要
  恢复对应的 recurrent/convolution 状态。连接器在 checkpoint 边界把 KV 块与状态
  一起保存和加载，保证恢复出的前缀自洽。对齐与保留策略见
  [前缀缓存](./prefix_caching.md#hybrid-attention-模型的-prefill-checkpoint)。
- **MTP。** target 与 draft cache 在同一位置保存和匹配，见
  [投机解码](./spec_decoding.md#deepseek-mtp)。
- **多模态。** 图片和视频标识参与 cache key，同一媒体内容才能命中。

## 支持范围

| 项目     | 支持情况                                                                                    |
| -------- | ------------------------------------------------------------------------------------------- |
| 后端     | 仅 PyTorch；不支持 TurboMind                                                                |
| 设备     | 支持 GPUDirect RDMA 的 NVIDIA GPU；Ascend NPU（`device_backend` 设为 `auto` 或 `ascend`）   |
| 执行器   | `ray`；`distributed_executor_backend="mp"` 会被拒绝                                         |
| 缓存分配 | 仅 GPU；`num_cpu_blocks` 必须为 `0`                                                         |
| 并行     | 支持 TP、DP、EP 以及 attention 副本                                                         |
| 模型     | Full-attention 模型；带状态缓存的 hybrid 模型（已验证 Qwen3.5、GLM-5.3-Flash）；MTP；多模态 |
| 块大小   | 默认 64 token；命中和保存都以完整块为单位                                                   |

Ascend A3 上需要在启动 worker 前设置 `ASCEND_ENABLE_USE_FABRIC_MEM=1`，并在 Store
JSON 中将 `"protocol"` 设为 `"ascend"`，而不是 CUDA 示例中的 `"rdma"`。共享 Store
的传输会跨进程 segment，HIXL fabric memory 是当前 CANN 栈上受支持的跨段传输路径。

以下场景不支持 Mooncake Store：

- 滑动窗口 KV 淘汰（`window_size > 1`）；
- SSD offload（`enable_ssd_offload` 会被拒绝）；
- standalone-store 模式（`mode` 只能为 `embedded`）；
- CPU KV 分页。

对于 MLA 等 KV head 在 TP rank 间冗余的模型，连接器按模型实际的 KV-head 布局
去重存储，无需额外配置。

## 部署

### 1. 安装 Mooncake

安装与容器 CUDA 版本匹配的 transfer engine。官方镜像使用：

```shell
# CUDA 12
pip install mooncake-transfer-engine==0.3.14

# CUDA 13
pip install mooncake-transfer-engine-cuda13==0.3.14
```

### 2. 启动 Mooncake master

master 负责 Store 元数据，必须能被所有 LMDeploy worker 访问：

```bash
mooncake_master \
  -rpc_port=50051 \
  -rpc_thread_num=4 \
  -default_kv_lease_ttl=30000 \
  -eviction_high_watermark_ratio=0.95 \
  -eviction_ratio=0.1 \
  -logtostderr
```

### 3. 准备 Store 配置

每个 worker 读取 JSON 配置文件，路径通过 `MOONCAKE_CONFIG_PATH` 或
`kv_connector_extra_config.mooncake_config_path` 指定：

```json
{
  "mode": "embedded",
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "store-master:50051",
  "global_segment_size": "160GB",
  "local_buffer_size": "4GB",
  "protocol": "rdma",
  "device_name": "mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7",
  "enable_offload": false
}
```

`global_segment_size` 和 `local_buffer_size` 均按**每个 Store worker** 计算。
按上面的取值，单节点 8 个 worker 共贡献 8 × 160 GB 共享缓存，并预留
8 × 4 GB 本地传输缓冲区。请填写所有节点都可达的 master 地址，不要使用
`127.0.0.1`。启用 RDMA 自动发现时可省略 `device_name`；手动指定时填写本机
RDMA 设备名。

### 4. 启动 API server

通过 `--kv-transfer-config` 启用连接器；如需同时保留本地缓存，再开启
`--enable-prefix-caching`：

```bash
# JSON 文件必须存在于每个 Ray worker；加入已有集群时，worker 可能不会继承
# 启动 shell 的环境变量。
lmdeploy serve api_server /path/to/GLM-5.3-Flash \
  --backend pytorch \
  --tp 8 \
  --enable-prefix-caching \
  --distributed-executor-backend ray \
  --prefill-save-alignment 1024 \
  --prefix-cache-state-budget 32 \
  --speculative-algorithm deepseek_mtp \
  --speculative-num-draft-tokens 3 \
  --kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"model_name":"GLM-5.3-Flash","cache_prefix":"run-42","mooncake_config_path":"/path/to/mooncake_config.json"}}'
```

显式设置 `mooncake_config_path`，是因为 Ray worker 在加入已有集群时可能不会继承
启动 shell 的 `MOONCAKE_CONFIG_PATH`。如果所有 worker 都能继承启动环境（例如
API server 自行启动的本地 Ray 集群，或在同一容器内启动的 raylet），该环境变量
同样可用。

Full-attention 模型可去掉 `--prefill-save-alignment`、
`--prefix-cache-state-budget` 和投机解码参数。MTP 配置与 Store 相互独立，
不使用 MTP 时省略即可。

`kv_role` 决定传输方向：

| `kv_role`     | 行为                             |
| ------------- | -------------------------------- |
| `kv_producer` | 只写入新计算的块，不加载         |
| `kv_consumer` | 只加载命中的块，不写入           |
| `kv_both`     | 既写入也加载；共享缓存池使用该值 |

**State 发布一致性**。发布 ID 校验仅适用于 Compact 布局中带标签的分片。
使用无标签旧布局的混合注意力读取端（`kv_consumer` 或 `kv_both`）若开启严格校验，会在初始化时报错。
纯 FA 模型和只写入的 Worker 不要求 State 发布 ID。

读取端默认使用 `LMDEPLOY_MOONCAKE_STORE_STRICT_STATE_PUBLICATION=0`。
对于同一前缀，允许加载不同批次写入的 State 和边界处的全注意力 KV 块。例如，另一个请求可以为已有的 KV 块补写 State。
若要求两者的发布 ID 相同，请设为 `1`。校验不通过时，读取端撤销本次加载，
在被拒绝的边界之前重新查询一次。开启按需续租时，这次查询会给更早的候选重新续租。
重试仍未命中或加载失败时，回退到本地匹配和重算。调度器单独记录 State 发布 ID 不一致的次数。
即使发布 ID 相同，Prefill 切块方式不同也可能影响 logits 和生成结果。
两种模式都会校验读取长度、KV 与 R3 路由数据的发布 ID（若启用 R3），并检查各 TP rank 的发布 ID 是否一致。
LMDeploy 会将此变量传给 Ray worker。切换模式不会改变 Store 的键和数据格式。

**按需续租 State**。在读取端设置 `LMDEPLOY_MOONCAKE_STORE_SELECTIVE_LEASE=1`
即可启用，默认关闭。LMDeploy 会将此变量传给 Ray worker。Hybrid 模型要求
Mooncake 客户端和 Master 支持 `batch_probe_key` 的 `LastHitOnly` 策略（例如 v0.3.14）。
若旧版客户端提供了该方法但不支持策略参数，Worker 会告警一次，并改用 `batch_is_exist` 检查所有候选。

1. Worker 用一次 `batch_is_exist` 检查候选 FA 块和可选的专家路由，同时给已有
   key 续租，包括 GPU 已命中的块，以及前缀缺口之后仍存在的块。
2. Worker 根据连续 FA 前缀、MTP 回退和路由覆盖范围筛选候选 State 检查点。
   若有候选，Worker 按检查点对应的前缀长度从小到大排列，每个检查点的分片 key
   按 TP rank 顺序连续存放。Worker 将整个列表一次性传给 `batch_probe_key`，
   设置 `policy='LastHitOnly'` 和 `candidate_size=TP`。
3. Master 先探测所有 key 的可读性，再从列表末尾向前扫描，每组包含连续的 TP 个 key。
   对于所有分片均可读的组，Master 逐个复查分片并续租，直到一组全部成功或查完所有组。
   Master 返回每个 key 的探测结果，Worker 据此确定恢复边界，并利用更早的检查点判断已有覆盖范围。

例如，TP=2 时，Worker 将 1024、2048、3072 token 处的三个检查点按此顺序放入同一批次。
若探测结果为 `[1, 1, 1, 1, 1, 0]`，Master 会跳过缺少一个可读分片的 3072 组，
为最深的完整检查点（2048）续租。1024 处的两个分片仍报告命中，本次查询不会为它们续租。

默认查询在一次 `batch_is_exist` 中给全部已命中的候选 key 续租。开启后 hybrid
查询最多调用两次 Store 接口。纯 FA 模型和写入前的去重查询保持原样。

`kv_connector_extra_config` 支持以下键：

| 键                        | 含义                                                        |
| ------------------------- | ----------------------------------------------------------- |
| `model_name`              | key 命名空间的一部分；默认取模型目录名                      |
| `cache_prefix`            | 为独立任务增加命名空间前缀                                  |
| `mooncake_config_path`    | Store 配置路径；优先于 `MOONCAKE_CONFIG_PATH`               |
| `device_backend`          | `auto`（默认）、`cuda` 或 `ascend`，必须与引擎设备一致      |
| `rl_weight_versioning`    | 开启 RL 权重版本化 key；需要非空的 `weight_version`         |
| `rl_share_across_engines` | RL 权重更新时在副本间共享同一版本                           |
| `store_routed_experts`    | 在支持返回 routed expert 的模型上，将专家 ID 与 KV 一起缓存 |

只有 `model_name`、权重、TP 大小和缓存布局都兼容的实例才能共享缓存池。
独立的训练或推理任务应使用不同的 `cache_prefix`。key 不一定完整编码并行布局：
full-attention 模型的 key 只包含 KV-head rank，因此 TP 变化后 rank 0 仍可能使用
相同的 key。修改 TP 大小、量化方式、block size 或不兼容的缓存布局时，应分配新的
`cache_prefix`，而不是依赖 key 自动隔离旧条目。

### 5. 多实例共享缓存池

每个副本使用相同的 master 地址和连接器参数：

```shell
--kv-transfer-config '{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"model_name":"GLM-5.3-Flash","cache_prefix":"run-42","mooncake_config_path":"/path/to/mooncake_config.json"}}'
```

新实例可以直接复用其他实例已写入的块，消除公共 system prompt、few-shot 示例
等前缀的冷启动 prefill。

## Hybrid attention 的 checkpoint 策略

线性注意力模型按 `prefill_save_alignment`（默认 1024，必须是块大小的正整数倍）
保存 checkpoint。`prefill_save_last_only` 只保存每轮输入最后一个安全边界，
减少追加式对话的拷贝和 Store 提交次数。decode checkpoint 由
`prefix_cache_decode_save_first` 和 `prefix_cache_decode_state_interval` 控制，
默认在每个成功的边界尝试写入 Store。

若只想在本轮正常结束时写一次，在 Decode 端启用以下选项。Prefill 策略不变。

```bash
--enable-prefix-caching --prefix-cache-decode-save-first \
  --prefix-cache-decode-state-interval 1024 --prefix-cache-decode-store-last-only
```

Decode State checkpoint 目前需要 CUDA 缓存后端。仅在结束时写入 Store 需要启用本地前缀缓存，
并至少启用一种 Decode checkpoint 策略。单独指定 Last Only 不会开启 Decode 保存。

GPU 仍按首个安全位置和间隔更新 checkpoint。回收 GPU 状态空间时，引擎会
优先保留运行中请求的最新待写快照。其他候选都用尽时，该快照也可能被淘汰。
结束时异步提交本轮最新的可用 State 和尚需保存的完整 FA 块，包括该 State 之后的块。
只写入已接受且完成计算的 token，末尾不足一块的部分不写入。例如块大小为 64，最新 State 位于 2240，
已计算到 2495 时，FA 可写到 2432。下次命中仍受 State 边界限制，最多恢复到
2240。若尚未产生快照、快照已被淘汰或替换，或没有可用的 Store
State 写入额度，则只尝试保存 FA。取消请求不会触发最终保存。

`--mooncake-state-save-slots`（默认 8）为 hybrid 模型的异步 Store 保存预留临时
状态快照，并增加状态缓存显存占用。槽位全部占用时，本次保存会被跳过，不会阻塞
推理；需要更多并发 checkpoint 写入时可适当调大。

仅作用于 Store 的尾部相对 checkpoint 网格通过环境变量配置：

```bash
export LMDEPLOY_STORE_CHECKPOINT_INTERVAL=4096
export LMDEPLOY_STORE_CHECKPOINT_KEEP=2
```

这两个变量只有在 API server 同时设置 `--prefill-save-last-only`、作为 Store
producer（`kv_producer` 或 `kv_both`）、并使用默认的非 auxiliary compact state
runtime（未启用 ReplaySSM）时才会生效。没有 `--prefill-save-last-only` 时，
checkpoint 间隔保持为零，不会创建额外恢复点。它们不影响本地 HBM 缓存。
Full-attention 模型会忽略 hybrid checkpoint 选项。具体选点规则见
[Mooncake Store checkpoint 选点策略](./prefix_caching.md#mooncake-store-checkpoint-选点策略)。

## 验证与监控

- `Response.cached_tokens` 给出单个请求实际复用的 token 数。
- 引擎日志会打印 `External prefix cache hit rate`，即使命中率为 0 也会输出。
- Prometheus 提供累计的外部查询、命中、加载 token 和失败计数，见
  [生产环境指标监控](./metrics.md)。

查询统计在请求准入时计数；之后的传输失败或取消不会撤销已记录的命中。本地命中率
和外部命中率相互独立，不能相加。

## RL 权重更新

训练与推理共卡时，在 `kv_connector_extra_config` 中按需添加：

- 设置 `rl_weight_versioning=True`，并为初始权重指定非空的 `weight_version`。
  不同权重不能共用版本号。
- 跨副本复用缓存时，设置 `rl_share_across_engines=True`，各副本使用相同的权重
  版本。引擎休眠后，须先提交权重更新，再唤醒 KV 缓存。
- 若模型支持返回路由专家 ID，可设置 `store_routed_experts=True`，将这些 ID 与 KV
  一起缓存。这会额外占用输出 rank 的显存。

独立任务应使用不同的 `cache_prefix`，并在整个[权重更新](./update_weights.md)流程中
保持不变。显式指定版本时，`rl_share_across_engines=False` 不会为 Store key 添加
引擎标识；两个任务使用相同前缀和版本号仍可能互相命中。每轮只在最后一个 bucket
的 `/update_weights` 请求（`finished=True`）中传入新权重的 `weight_version`
（如 `step-1`），共享缓存的所有 rank 和副本使用同一版本号。如果同一引擎的所有
rank 都省略版本号，引擎会生成新的私有版本，不会沿用上一轮版本。

**版本号校验失败不会回滚已加载的权重。** 引擎先加载最后一个权重 bucket，再跨
rank 校验 `weight_version`。如果校验失败，沿用旧版本号恢复推理可能会复用与当前
权重不匹配的 KV 缓存。请重新加载完整权重，成功提交对应版本号后再唤醒 KV 缓存。

sleep 会等待本地 I/O 完成再释放 worker 缓存。切换版本不会清空共享 Store；存活
segment 上的旧对象可以保留到被淘汰。若希望 worker 休眠期间 Store 容量不变，可由
独立常驻进程提供 segment，仅在推理 worker 上将 `global_segment_size` 设为 `0`；
`local_buffer_size` 仍需大于零。

## 限制

Store 不提供容量保证。Mooncake 按自身的水位和 lease 策略淘汰条目，LMDeploy 不会
固定它们；未命中时回退到正常 prefill。由于 key 包含 token 内容、模型命名空间、
TP rank 和布局指纹，更换权重或并行拓扑后应使用新的命名空间，而不是复用旧条目。

Mooncake Store 与 PD 分离可能共享 RDMA 网卡带宽。同时部署 PD 时，可用
`MC_TE_FILTERS` 限制设备发现范围。
