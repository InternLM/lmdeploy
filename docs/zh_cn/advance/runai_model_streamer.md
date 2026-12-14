# 使用 Run:ai Model Streamer 0.17.0 加载 S3 safetensors

LMDeploy 的 PyTorch 后端可用官方原版 `runai-model-streamer[s3]==0.17.0`
从 `s3://` 路径流式加载 safetensors 权重。安装可选依赖：

```bash
pip install 'lmdeploy[runai-streamer]'
```

CUDA 和昇腾 A3 发布镜像从 `requirements/runai_streamer.txt` 安装 Run:ai 依赖。
构建自定义 S3 服务镜像时，先安装适配设备的 PyTorch，再安装服务与 Run:ai 依赖。

```bash
pip install -r requirements/serve.txt -r requirements/runai_streamer.txt
pip install --no-deps /path/to/lmdeploy.whl
```

Run:ai 用于启动时加载权重；[Checkpoint Engine](checkpoint_engine.md) 用于服务
运行期间接收权重更新。本功能不增加模型架构或投机解码方法。

| 项目              | 支持范围                                                                           |
| ----------------- | ---------------------------------------------------------------------------------- |
| 后端              | PyTorch                                                                            |
| 来源              | S3 兼容对象存储，`s3://` URI                                                       |
| 格式              | 单文件或带索引的分片 safetensors；不支持 PyTorch `.bin`                            |
| 多 GPU            | 各 rank 读取自身所需张量；已验证 4 卡 GLM-5.3-Flash 服务                           |
| 多节点            | Ray worker 在所在节点准备元数据缓存；尚未完成端到端服务验证                        |
| Run:ai 分布式加载 | `false`：各 rank 独立读取；`true`：Run:ai 在 GPU rank 间共享读取，已验证 TP=2 服务 |

## S3 配置

私有桶使用标准 AWS 凭证链。匿名访问 S3 兼容 endpoint 的示例：

```bash
export RUNAI_STREAMER_S3_ENDPOINT=https://s3.example.com
export AWS_DEFAULT_REGION=us-east-1
export RUNAI_STREAMER_S3_UNSIGNED=1
export RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING=0
export AWS_EC2_METADATA_DISABLED=true

lmdeploy serve api_server s3://my-bucket/my-model \
  --backend pytorch \
  --load-format runai_streamer \
  --model-loader-extra-config '{"distributed":false,"concurrency":4,"memory_limit":0}'
```

私有桶不要设置 `RUNAI_STREAMER_S3_UNSIGNED`。Ray 会转发 endpoint、region
及 Run:ai 配置，不会把 AK/SK 或会话令牌放进运行环境；多卡或多节点私有桶
应在每个 worker 上提供实例角色或凭证文件。不要把凭证写进模型路径或
启动命令。也可用 `AWS_ENDPOINT_URL_S3` 或 `AWS_ENDPOINT_URL` 配置 endpoint。
`RUNAI_STREAMER_S3_ENDPOINT` 只映射为 `AWS_ENDPOINT_URL_S3` 供 boto3 下载元数据，
不会影响 STS。元数据发现需要 `ListBucket` 和 `GetObject` 权限；缓存
新鲜度检查即使命中缓存仍需要 `ListBucket`。带索引权重随后按 `model.safetensors.index.json`
中的对象名直接读取，无需单独列举权重。无索引权重只读取根目录的
`model.safetensors`。
并发数应按 endpoint 与负载选择，示例中的 `4` 不是通用上限。
匿名访问且不使用 EC2 实例角色时，设置
`AWS_EC2_METADATA_DISABLED=true` 可避免无谓的实例元数据探测；
若凭证依赖实例角色，则不要设置。

S3 路径会自动选择 PyTorch Run:ai 加载器，故可省略 `--load-format`。
未指定时 LMDeploy 默认 `distributed=false`。
`distributed=false` 时各 rank 将权重流式加载到 CPU；`distributed=true`
时 Run:ai 将权重加载到 CUDA，并在 GPU 进程组的 rank 间共享读取。
两种模式都传入 `owned=True`，模型加载代码可保留或修改输出张量。
`concurrency` 和 `memory_limit` 仅在对应 worker 加载权重期间生效，之后恢复原环境。
已使用 Qwen3-1.7B、TP=2、并发 8 验证 `distributed=true` 的 S3 服务。
此模式要求各 rank 按相同分片顺序加载，加载器会保持顺序。Python API 也支持
相同参数：

```python
from lmdeploy import PytorchEngineConfig, pipeline

pipe = pipeline('s3://my-bucket/my-model', backend_config=PytorchEngineConfig(
    model_loader_extra_config={'distributed': False, 'concurrency': 4, 'memory_limit': 0}))
```

## 元数据缓存与草稿权重

LMDeploy 默认把配置、tokenizer 文件和 safetensors 索引缓存到
`<系统临时目录>/lmdeploy_runai`；可用 `LMDEPLOY_RUNAI_CACHE_DIR` 改路径。
缓存键包含实际 S3 endpoint、URI 和远端元数据对象的签名；缓存目录保留
模型名，以供聊天模板匹配。每次以 S3 URI 启动时，LMDeploy 根据对象的 ETag、
大小及修改时间检查变化，无需下载权重。若同一 URI 的元数据变化，LMDeploy
会建立新缓存目录，并保留旧目录供运行中的服务使用；旧版本不再使用后可清理。
仍建议使用带版本且内容不变的模型前缀，避免模型更新期间混读不同版本的权重。
直接传入缓存目录会跳过 S3 新鲜度检查，并校验记录的 endpoint 与当前设置一致。
如果切换了 endpoint，或者旧缓存没有记录 endpoint，请传入原始 `s3://` URI，
以准备当前 endpoint 的缓存。Ray worker 会在自身节点准备缓存，
共享缓存不是必需条件。

对于带索引的检查点，现有 DeepSeek、GLM、Qwen3.5、Hy3 的内置 MTP 草稿只
请求自身张量及所在分片，避免再读主模型全部权重。无索引的单文件检查点无法
按张量筛选。本 PR 不增加 DeepSeek-V4.1-Flash 及其内置 DSpark 支持。

Run:ai 0.17.0 存在[上游报告的 rank 发现死锁](https://github.com/dsx-ai-factory/model-streamer/pull/303)：
在分布式进程组中，如果只有部分 rank 调用非分布式 `stream_files`，其他
rank 在别处等待，就可能卡住。这个条件与 `concurrency` 无关；H200 上
单 rank、`concurrency=1` 的 S3 读取已通过。本 PR 按要求固定官方
0.17.0；生产使用前仍需验证不对称的多 rank 加载流程。对于独立 S3 草稿模型，
目标 TP>1 而草稿 TP=1 时，仅目标 leader 会加载草稿，因此启动前直接拒绝。
