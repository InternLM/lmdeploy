# 前缀缓存（PyTorch）

本文介绍 PyTorch 后端的本地前缀缓存，以及与 Mooncake Store 共用的 hybrid
state checkpoint 保存策略。通过 `PytorchEngineConfig.enable_prefix_caching=True`
启用本地缓存；Mooncake Store 需通过 `kv_transfer_config` 单独配置。
TurboMind 后端请参阅其[前缀缓存配置](../inference/turbomind_config.md#前缀缓存开关)。

## Hybrid attention 模型的 prefill checkpoint

Hybrid attention 模型复用前缀时，需要同时具备 full-attention KV blocks
和该前缀边界上的 linear-attention state。

- `prefill_save_alignment`（CLI 参数 `--prefill-save-alignment`，默认 1024）统一控制
  本地 prefix caching 和 Mooncake Store 的 prefill 状态快照分块边界，取值必须是缓存块大小的正整数倍。设置为 512、
  token 预算为 8192 时，首次处理 800-token 纯文本输入会切成 512 和 288 两段，
  同时开启两种缓存也一样。仅含 full attention 的模型忽略此参数；对齐不代表每到一个倍数都保存快照。
- `prefix_cache_state_budget` 为 checkpoint 预留额外状态槽，会增加显存占用。
  设为零表示不额外预留，仍可复用空闲的运行时状态槽。

### 仅保存最后一个 checkpoint

`prefill_save_last_only=True`（CLI 参数 `--prefill-save-last-only`，默认关闭）
每轮输入仅保存最后一个对齐 `prefill_save_alignment` 的可复用边界。
该边界至少保留一个输入 token，遇到多模态 span 时向前回退，并考虑 MTP 的输入偏移。
此前的 chunk 按正常 token 预算推进；到达目标边界的 chunk 同时保存本地 state checkpoint，
并向 Mooncake Store 发送截至该边界尚未保存的全部 full-attention KV blocks 和对应 state snapshot。
两种缓存仍需分别启用。

例如显式将对齐设为 8192，输入长度 20,000 时保存在 16,384；
若图像占据 \[16,000, 18,000)，则回退到 8192。输入长度恰为 32,768 时保存在 24,576，
留出后缀用于 prefix 复用。没有正数安全边界或缓存命中已到达该边界时，本轮不新增保存。
旧轮次的 checkpoint 仍按原有规则淘汰，snapshot 槽不足时仍按现有策略跳过。

该选项可减少追加式 agent 多轮对话的 checkpoint 拷贝和 Store 提交次数，
代价是编辑历史或分叉对话时可复用的中间前缀更少。仅含 full attention 的模型忽略此参数。

支持的 MTP 方法在本地和 Store 匹配时均使用 token lookahead，不采用整块回退，
因此远端复用无需 state 边界之后的额外 KV blocks。

### 向 Mooncake Store 发布中间 prefill 状态

启用 compact state 和 `--prefill-save-last-only` 的 Mooncake 生产方可在启动前设置
`LMDEPLOY_STORE_PREFILL_CHECKPOINT_INTERVAL=16384`，按绝对 token 位置额外保存递归状态和卷积历史。
周期须为保存对齐粒度与 compact checkpoint 步长的公倍数。每个请求每个分块最多导出一份，常规 checkpoint 优先；
没有常规点时只检查块内最深的周期网格点。边界切入多模态片段、偏移不受支持或输入包含原始 embeddings 时跳过。

中间快照只发布到 Store。后续请求还需要匹配到该位置的普通 attention KV，以及 MTP 所需的后继 token。
每个 rank 最多允许两笔额外写入在途。周期写入会留下一个 Store 写入额度，需要新分配时也会留下一个可选物理状态槽。
默认周期为 `0`；以 `0` 重启可停止产生新的中间快照，已有兼容快照仍可命中。
更换模型、草稿或 adapter 权重时使用不同的 Store `cache_prefix`，冷缓存对照也应隔离命名空间。

单机 `kv_both` 服务可以按业务会话滚动保留中间状态：

```bash
export LMDEPLOY_STORE_PREFILL_CHECKPOINT_INTERVAL=4096
export LMDEPLOY_STORE_PREFILL_CHECKPOINT_KEEP=2
```

间隔以 token 计。保留数量 **N** 指安全 prefill 末端之前、最近的 N 个正绝对网格点，末端另计。
例如末端在 103,040 时，以上配置的候选位置为 98,304、102,400 和 103,040；把间隔改为 8,192，
候选位置为 90,112、98,304 和 103,040。实际写入还取决于分块、已有命中、边界安全和传输资源。
数量默认为 `0`，配正间隔时沿用固定网格策略。间隔为 `0` 时关闭中间发布和滚动管理。

同一业务会话的 chat 请求应携带相同的 `X-Correlation-ID`，Python 接口可以传入
`GenerationConfig.rolling_conversation`。成功结束的一轮会替换该会话的旧引用。其他会话、在途读写及常规
decode 保存仍可持有状态。没有会话标识时，已发布状态由 Store 管理生命周期。这个上限只统计每个会话
当前的 prefill 引用，在途请求可以暂时增加引用。本地 HBM 和原有 decode 配置独立生效。

服务自动在本机临时目录中创建 SQLite 注册表，各 rank 共享该目录。本次启动有独立的滚动状态键空间，
服务重启或独立启动另一实例后使用新的状态键空间。Attention KV 沿用已有键空间。

## GLM-5.3-Flash

GLM-5.3-Flash 的普通自回归解码和 [`deepseek_mtp`](./spec_decoding.md#deepseek-mtp) 都可以启用
`PytorchEngineConfig.enable_prefix_caching`。下面是 TP4 的纯文本示例，
请根据硬件选择 TP 和缓存预算。将 `speculative_config` 设为 `None` 即可关闭
MTP，同时保留 prefix caching。

```python
from lmdeploy import GenerationConfig, PytorchEngineConfig, pipeline
from lmdeploy.messages import SpeculativeConfig

if __name__ == '__main__':
    engine = PytorchEngineConfig(
        tp=4,
        max_batch_size=4,
        enable_prefix_caching=True,
        prefix_cache_state_budget=8,
        max_prefill_token_num=512,
        language_model_only=True,
    )
    spec = SpeculativeConfig(method='deepseek_mtp', num_speculative_tokens=3)
    with pipeline('/path/to/GLM-5.3-Flash', backend_config=engine,
                  speculative_config=spec) as pipe:
        notes = 'A rectangle has four sides and four right angles. ' * 80
        prompt = notes + '\nHow many sides does a rectangle have?'
        generation = GenerationConfig(max_new_tokens=128, do_sample=False)
        cold = pipe(prompt, gen_config=generation)
        warm = pipe(prompt, gen_config=generation)
        print(cold.cached_tokens, warm.cached_tokens)
```

### 配置限制

- 缓存块大小为 64 tokens。手动设置 `num_gpu_blocks` 时按此计数，而不是按 KPool 条目计数。
- MTP 下保持 `prefix_cache_decode_state_interval=0`；非 MTP 的正值必须是 64 的倍数。
- 暂不支持 PD 迁移。

原生 FP8 CUDA 路径也支持 DP/EP 服务，例如 `--tp 2 --dp 2 --ep 4`。
使用 `--piecewise-cudagraph-max-tokens 512 --max-prefill-token-num 512`
启用文本 prefill PCG。启动 warmup 负责准备 plan；禁用 warmup 时未准备的
prefill 走 eager，包含视觉输入的 chunk 也回退到 eager。MTP draft prefill
仍走 eager，受支持的 decode 使用普通 CUDA graph。这些选项与 prefix caching 独立。

用 `Response.cached_tokens` 检查实际命中，本地和 Store 的累计命中率见[缓存命中指标](./metrics.md)。
Prefill 分块、PCG padding、batch 形状或并行拓扑变化可能改变 FP8 的生成轨迹；
应同时检查任务 accuracy、MTP accept rate 和缓存命中，不能默认逐 token 完全相同或一定获得性能收益。
