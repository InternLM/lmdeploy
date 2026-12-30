# Speculative Decoding

投机解码是一种优化技术，它通过引入轻量级草稿模型来预测多个后续token，再由主模型在前向推理过程中验证并选择匹配度最高的长token序列。与标准的自回归解码相比，这种方法可使系统一次性生成多个token。

:::{note}
请注意，这是lmdeploy中的实验性功能。
:::

在 PyTorch CUDA 后端，`GenerationConfig.random_seed`（或 OpenAI API 的 `seed`）控制
草稿接受判定、拒绝后的重采样和 bonus token 采样。保持随机种子、请求随机流、
token 位置、logits、草稿 token 和验证长度一致时，可复现采样结果。
批处理、硬件或模型计算的变化仍可能影响输出。相同 seed 下，投机解码与普通
自回归解码可能生成不同的序列。

如需对输入打分（`logprob_start_len >= 0`），请关闭投机解码。

## 示例

请参考如下使用示例。

### Eagle 3

#### 安装依赖

安装 [flash-atten3 ](https://github.com/Dao-AILab/flash-attention?tab=readme-ov-file#flashattention-3-beta-release)

```shell
git clone --depth=1 https://github.com/Dao-AILab/flash-attention.git
cd flash-attention/hopper
python setup.py install
```

#### pipeline

```python
from lmdeploy import PytorchEngineConfig, pipeline
from lmdeploy.messages import SpeculativeConfig


if __name__ == '__main__':

    model_path = 'meta-llama/Llama-3.1-8B-Instruct'
    spec_cfg = SpeculativeConfig(
        method='eagle3',
        num_speculative_tokens=3,
        model='yuhuili/EAGLE3-LLaMA3.1-Instruct-8B',
    )
    pipe = pipeline(model_path, backend_config=PytorchEngineConfig(max_batch_size=128), speculative_config=spec_cfg)
    response = pipe(['Hi, pls intro yourself', 'Shanghai is'])
    print(response)

```

#### serving

```shell
lmdeploy serve api_server \
meta-llama/Llama-3.1-8B-Instruct \
--backend pytorch \
--server-port 24545 \
--speculative-draft-model yuhuili/EAGLE3-LLaMA3.1-Instruct-8B \
--speculative-algorithm eagle3 \
--speculative-num-draft-tokens 3 \
--max-batch-size 128
```

### Deepseek MTP

#### 安装依赖

Install [FlashMLA](https://github.com/deepseek-ai/FlashMLA?tab=readme-ov-file#installation)

```shell
git clone https://github.com/deepseek-ai/FlashMLA.git flash-mla
cd flash-mla
git submodule update --init --recursive
pip install -v .
```

#### pipeline

```python
from lmdeploy import PytorchEngineConfig, pipeline
from lmdeploy.messages import SpeculativeConfig


if __name__ == '__main__':

    model_path = 'deepseek-ai/DeepSeek-V3'
    spec_cfg = SpeculativeConfig(
        method='deepseek_mtp',
        num_speculative_tokens=3,
    )
    pipe = pipeline(model_path,
                    backend_config=PytorchEngineConfig(tp=16, max_batch_size=128),
                    speculative_config=spec_cfg)
    response = pipe(['Hi, pls intro yourself', 'Shanghai is'])
    print(response)
```

#### serving

```shell
lmdeploy serve api_server \
deepseek-ai/DeepSeek-V3 \
--backend pytorch \
--server-port 24545 \
--tp 16 \
--speculative-algorithm deepseek_mtp \
--speculative-num-draft-tokens 3 \
--max-batch-size 128
```

### DFlash

DFlash 支持 DP/EP 并行推理。

对于 DFlash，block size 表示完整的草稿查询/目标验证窗口，其中包含一个当前
目标 token。因此 block size 为 8 时会提出 7 个新的草稿 token。运行时 block
size 不能超过草稿模型 checkpoint 中声明的最大值。

#### pipeline

```python
from lmdeploy import PytorchEngineConfig, pipeline
from lmdeploy.messages import SpeculativeConfig

spec_cfg = SpeculativeConfig(
    method='dflash',
    model='z-lab/Qwen3.5-35B-A3B-DFlash',
    dflash_block_size=8,
)
pipe = pipeline(
    'Qwen/Qwen3.5-35B-A3B',
    backend_config=PytorchEngineConfig(tp=2),
    speculative_config=spec_cfg,
)
```

#### serving

```shell
lmdeploy serve api_server \
Qwen/Qwen3.5-35B-A3B \
--backend pytorch \
--tp 2 \
--speculative-algorithm dflash \
--speculative-draft-model z-lab/Qwen3.5-35B-A3B-DFlash \
--speculative-dflash-block-size 8
```

设置 DFlash block size 后，它会覆盖 `--speculative-num-draft-tokens`，
并将新提出的 token 数设置为 `block_size - 1`。

### DSpark

DSpark 使用 DFlash 风格的并行草稿骨干网络，并通过轻量的从左到右 Markov
校正引入块内依赖。LMDeploy 的首个实现使用固定验证窗口。草稿 token 采用确定性
生成，目标验证则通过通用拒绝采样器同时支持贪心和非贪心采样。Qwen3.5 使用独立的
DSpark 草稿 checkpoint。

```python
from lmdeploy import PytorchEngineConfig, pipeline
from lmdeploy.messages import SpeculativeConfig

def main():
    model = 'Qwen/Qwen3.5-35B-A3B'
    pipe = pipeline(
        model,
        backend_config=PytorchEngineConfig(tp=2),
        speculative_config=SpeculativeConfig(
            method='dspark',
            model='jinzex/Qwen3.5-35B-A3B-DSpark',
            num_speculative_tokens=3,
        ),
    )


if __name__ == '__main__':
    main()
```

```shell
lmdeploy serve api_server Qwen/Qwen3.5-35B-A3B \
  --backend pytorch \
  --tp 2 \
  --speculative-algorithm dspark \
  --speculative-draft-model jinzex/Qwen3.5-35B-A3B-DSpark \
  --speculative-num-draft-tokens 3
```

DSpark 默认启用 CUDA Graph，支持 DP/EP 并行推理。
Qwen3.5 搭配 `Qwen3DSparkModel` 草稿模型时，还支持本地前缀缓存，
可与 DP/EP 组合使用。

DSpark 的本地前缀缓存仅复用对齐的 prefill checkpoint。设置
`enable_prefix_caching=True`（或 `--enable-prefix-caching`）可启用，并通过
`prefix_cache_state_budget` 预留额外的 checkpoint 容量。

DSpark 支持在 EP > 1 时使用 Mooncake Store，要求主模型与草稿模型的 KV head
复制倍数一致。要复用周期性 decode checkpoint，请在 Store 的生产端和消费端设置
相同的 `prefill_save_alignment` 和非零的 `prefix_cache_decode_state_interval`。
只读消费端无需启用本地前缀缓存。

GLM-5.3-Flash 使用独立草稿模型 `RedHatAI/GLM-5.3-Flash-speculator.dspark`（每轮最多 8 个提议）。
本地前缀缓存由每个 attention TP rank 复用自己的对齐 prefill checkpoint，不要求 TP=1。
Mooncake Store 仍要求主模型与草稿模型的 KV head 复制倍数相同。这组模型在 attention TP4、TP8 下复制倍数不同，请只开本地缓存，不开 Store。
attention TP1（含 DP/EP）可同时开启两者。该模型启用本地前缀缓存或 Mooncake Store 时，请关闭 decode checkpoint。

对于该 checkpoint，`PytorchEngineConfig(hf_overrides={"fp32_lm_head": True})` 同时启用主模型和草稿模型的 FP32 输出投影。
草稿仍使用自身 checkpoint 的输出头，无需为 `SpeculativeConfig` 额外设置精度；草稿主干和 vanilla Markov head 的 W1 嵌入保持原精度，W2 输出投影及其产生的 Markov 偏置使用 FP32。

仅加载原生 FP8 主模型时，发布的 BF16 草稿保持 BF16。显式设置 `model_format="fp8"` 在线量化时，
草稿仅量化五层 attention 和 MLP 的 35 个投影矩阵，辅助投影 `fc` 保持 BF16。
加载已量化的草稿 checkpoint 时，仍使用 checkpoint 自己的权重与 scale 布局。

GLM 草稿的因果滑窗当前需要 CUDA paged FA3：同一提议块的各行共享历史左界，各行只能看到块内的因果前缀。
跨挂载路径复用相同 checkpoint 时，在生产端和消费端的 `kv_connector_extra_config` 中设置相同的两项，
例如 `{"model_name":"glm53-flash","cache_prefix":"target-r1-dspark-r1"}`。这里的 `model_name` 是 connector 的名称，
不是 HTTP 模型名；默认取目标模型真实路径的最后一级目录名。任一权重变更时都要更换 prefix，目标和草稿模型的配置及缓存布局也必须匹配。

### DeepSeek-V4 内置草稿模型

V4 内置 DSpark 草稿在 Hybrid 模式下允许 MooncakeStoreConnector，不要求开启本地前缀缓存。主模型和草稿的 KV head 复制倍数必须一致，不支持 CPU 换页或 PD。只支持 prefill 检查点，请保持 `prefix_cache_decode_save_first=False` 和 `prefix_cache_decode_state_interval=0`。跨实例须使用一致的权重版本和 Store 命名空间。Store 路径尚属实验性：准入不证明远端 KV 和窗口状态恢复正确。

DeepSeek-V4-Flash-0731 的 `mtp.*` 包含 DSpark 草稿权重，不需要另指定草稿模型。
本地对齐前缀缓存支持纯 TP4 和 attention TP=1 的 DP/EP。

```shell
lmdeploy serve api_server deepseek-ai/DeepSeek-V4-Flash-0731 \
  --backend pytorch --tp 4 \
  --speculative-algorithm dspark --speculative-num-draft-tokens 3 \
  --enable-prefix-caching
```

可选的 V4 Flash 路由专家后端：在上例 TP4 命令中追加 `--ep 4 --moe-backend deepgemm_mega_moe`，
或将 `--tp 4` 替换为 `--tp 1 --dp 4 --ep 4 --moe-backend deepgemm_mega_moe`。
需要单机 SM90、BF16 激活、原生 FP4 专家以及支持 SM90 FP8×FP4 的 `deep_gemm_mega` 和配套
JIT 工具链（验证使用 NVCC 13.2 和 CCCL）。要求 EP > 1、DP × TP = EP、256 个专家能按 EP 均分，
且各 rank 所在 GPU 支持节点内对等访问。
TP 切分注意力而非单个专家。不支持 DCP、EPLB 或微批重叠。共享专家仍使用原生路径。
省略此选项保留默认 Triton；同一后端对支持的分块 FP8 布局使用融合共享专家。

## 投机解码与结构化输出

投机解码（MTP）可以与[结构化输出](./structed_output.md)结合使用，使草稿模型提出的 token 也遵循语法约束（如 JSON Schema、正则表达式），从而显著提高接受率。

:::{note}
该功能支持继承自 `DeepseekMTP` 的投机方法，包括 `deepseek_mtp`、`qwen3_5_mtp` 和 `eagle3`。仅支持 PyTorch 后端。
:::

### 工作原理

语法掩码在两个阶段分别施加：

1. **草稿模型** — 使用 fork 出的语法匹配器，逐位置串行施加掩码。每个位置的掩码依赖于前一位置接受的 token，确保草稿模型提出符合语法的 token。
2. **主模型验证** — 对主模型的 logits 进行逐位置串行的语法掩码处理。拒绝采样后，仅将接受的 token 反馈给原始（未 fork 的）语法匹配器，使其为下一步保持正确的状态。

当草稿模型使用与主模型不同的词表时（例如 Eagle 3 使用压缩的草稿词表），xgrammar 生成的目标词表位掩码会通过高效的 scatter-add 内核转换为草稿词表位掩码，然后再应用于草稿 logits。

### pipeline

```python
from lmdeploy import PytorchEngineConfig, pipeline
from lmdeploy.messages import GenerationConfig, SpeculativeConfig

model_path = 'deepseek-ai/DeepSeek-V3'
spec_cfg = SpeculativeConfig(method='deepseek_mtp', num_speculative_tokens=3)
pipe = pipeline(
    model_path,
    backend_config=PytorchEngineConfig(tp=16, max_batch_size=128),
    speculative_config=spec_cfg,
)

schema = {
    'type': 'object',
    'properties': {
        'name': {'type': 'string'},
        'age': {'type': 'integer'},
    },
    'required': ['name', 'age'],
}
gen_config = GenerationConfig(
    response_format=dict(type='json_schema', json_schema=dict(name='person', schema=schema)),
    max_new_tokens=256,
)

if __name__ == '__main__':

  response = pipe(['请用 JSON 格式做自我介绍。'], gen_config=gen_config)
  print(response)
```

### api_server

```shell
lmdeploy serve api_server \
deepseek-ai/DeepSeek-V3 \
--backend pytorch \
--server-port 24545 \
--tp 16 \
--speculative-algorithm deepseek_mtp \
--speculative-num-draft-tokens 3 \
--max-batch-size 128
```

客户端可以按照[结构化输出](./structed_output.md)文档中的方式使用 `response_format`：

```python
from openai import OpenAI

schema = {
    'type': 'object',
    'properties': {
        'name': {'type': 'string'},
        'age': {'type': 'integer'},
    },
    'required': ['name', 'age'],
}
response_format = dict(type='json_schema', json_schema=dict(name='person', schema=schema))

if __name__ == '__main__':

  client = OpenAI(api_key='YOUR_API_KEY', base_url='http://0.0.0.0:24545/v1')
  model_name = client.models.list().data[0].id
  response = client.chat.completions.create(
      model=model_name,
      messages=[{'role': 'user', 'content': '请用 JSON 格式做自我介绍。'}],
      response_format=response_format,
  )
  print(response)
```

### DFlash2（PyTorch，实验性）

公开接口仍为 `method='dflash'` / `--speculative-algorithm dflash`。
`DFlash2DraftModel` checkpoint 启用块内动态卷积和条件候选选择器；
`DFlashDraftModel` 保持原实现。block size 包含 anchor，8 表示 7 个 draft token。

请选择对应的 target/draft 配对；两个 GLM-5.3 版本不能混用：

| Target                  | DFlash2 draft                  | 并行方式                                                 | Prefix 复用                              |
| ----------------------- | ------------------------------ | -------------------------------------------------------- | ---------------------------------------- |
| `zai-org/GLM-5.3`       | `incoai/GLM-5.3-DFlash2`       | TP；不支持 DP/EP                                         | 不支持                                   |
| `zai-org/GLM-5.3-Flash` | `incoai/GLM-5.3-Flash-DFlash2` | TP、DP2/EP4/TP2、DP4/EP4/TP1、DP4/EP8/TP2 或 DP8/EP8/TP1 | 本地及 Mooncake Store prefill checkpoint |

#### Sage2.1-Flash 与 DFlash2

自适应验证（AV）默认关闭。DFlash2 在每轮解码中为每条请求提议 K 个草稿 token。
主模型根据估计的接受概率和执行成本，验证当前 token 和前 0 到 K 个草稿 token。

以下示例使用 8 张 GPU，假设 LMDeploy 代理已在 8800 端口运行。
草稿路径应指向包含 DFlash2 配置和权重的推理目录。块大小为 8 时，K 为 7。
移除 `--enable-adaptive-verification` 即可使用固定 K。

若使用 DP8 × TP1 + EP8，将 `--dp 4 --tp 2 --ep 8` 换为 `--dp 8 --tp 1 --ep 8`。
在 Prefill 和 Decode 混合轮中，AV 使用全局 Prefill 模式下单独测量的草稿和主模型耗时。
主模型计时包含输出投影。在 DP8 × TP1 + EP8 下，若单个 Prefill 副本的 token 数
达到所有活跃解码副本的完整块 token 总数，解码副本可送验全部可用前缀。

AV 在引擎生命周期内为采样请求分配新的随机数流。所有会话结束后会释放请求映射，
但不回收随机流编号，因为在线估计器仍保留先前采样的反馈。重复使用同一 seed
不会重置请求随机流。复现结果还需保持随机流分配、token 偏移和
每轮验证的前缀长度一致。即使结束之前的会话，在线估计器和计时数据仍可能改变前缀
长度。前缀变短后，原本要验证草稿的位置可能改为从目标分布直接采样 bonus token。
两种路径都遵循目标分布，但单次采样结果可能不同。

```shell
lmdeploy serve api_server /path/to/Sage2.1-Flash \
  --backend pytorch --dp 4 --tp 2 --ep 8 \
  --distributed-executor-backend ray --proxy-url http://127.0.0.1:8800 \
  --speculative-algorithm dflash --speculative-draft-model /path/to/DFlash2 \
  --speculative-dflash-block-size 8 --enable-adaptive-verification
```

在 Python 中可以使用以下等价的投机解码配置。

```python
from lmdeploy.messages import SpeculativeConfig

speculative_config = SpeculativeConfig(
    method='dflash',
    model='/path/to/DFlash2',
    dflash_block_size=8,
    enable_adaptive_verification=True,
)
```

AV 需要 CUDA 和预热，主模型须为使用 Gated Delta 和索引式状态缓存的 `glm5_next`，
草稿模型须为 `DFlash2DraftModel`。请设置 `DCP=1`，保持 MLP 与注意力的 TP 大小一致。
仅使用 TP 时，可省略 `mlp_tp_size` 和 `attn_tp_size`，或将两者都设为 `tp`。
DP/EP 部署还须满足 `moe_tp_size == 1`。
AV 支持 CUDA Graph 回放，仅允许通过预填充检查点复用本地前缀。
暂不支持 KV 传输（包括 Mooncake Store）、微批重叠执行、ReplaySSM 和路由专家输出。

若要为启用 AV 的主模型开启分段 CUDA 图（PCG），请保持草稿块大小为 8，
沿用上例的 DP4/TP2/EP8，或改为 `--dp 8 --tp 1 --ep 8`。
为每个副本添加相同的参数。

```shell
--enable-prefix-caching --prefix-cache-state-budget 16 --prefill-save-alignment 1024 \
  --max-prefill-token-num 8192 --piecewise-cudagraph-max-tokens 8192
```

纯预填充轮和混合轮中，主模型可以回放命中已捕获尺寸的预填充。
混合轮中的打包验证和小批量解码走 eager 路径，纯解码轮保留完整 CUDA 图。
捕获的图会占用显存，可能减少 KV 缓存容量。在支持的硬件上，
也可指定 `--moe-backend deepgemm_mega_moe`。

#### GLM-5.3

使用 `zai-org/GLM-5.3`（revision
`e0b07fd2751b42d5efa199cc02c2b271deadc516`）与 `incoai/GLM-5.3-DFlash2`
（revision `425aa615ce320caac34400208b30808c8f14f76c`），请使用固定的本地 snapshot。
Target 为原生 block-128 FP8，动态 activation 量化，embedding/head 为 BF16；draft 为 BF16。
Target 的 model format / HF overrides 不会污染外部 draft；两者 RoPE theta 分别为
8,000,000 和 1,000,000。

```shell
lmdeploy serve api_server /path/to/pinned/GLM-5.3 \
  --backend pytorch --tp 8 --dtype bfloat16 \
  --speculative-algorithm dflash \
  --speculative-draft-model /path/to/pinned/GLM-5.3-DFlash2 \
  --speculative-dflash-block-size 8 \
  --session-len 8192 --max-batch-size 8 --max-prefill-token-num 1024 \
  --cache-max-entry-count 0.65
```

8 张 H200 是初始全模型验证拓扑，并非无条件的容量/加速保证。需测量可用显存和实际
context/concurrency 上限。Draft 的非因果滑窗 attention 要求 FA3，target 仍为 MLA/DSA。
`--eager-mode` 可关闭图执行。允许 runtime block 从 2 到 checkpoint 最大值。
采样验证使用实际条件 proposal q，而非把采样 draft 当作贪心 point mass。

此非 Flash 配对不支持 DP/EP、prefix caching、Mooncake Store、KV/draft/head 量化、PD、
grammar、自定义/依赖历史的
logit processor、非默认 repetition penalty、`min_new_tokens`、level-2 sleep 和在线换权重。
Level-1 sleep 清理请求状态，本配对使用 pageable CPU offload，避免 pinned 分配取整带来的
内存膨胀。必须核算**容器** host-memory 上限，而非仅查看整机空闲内存：TP8 全部 rank
的权重/buffer 精确大小合计约 730 GiB，此外还需进程与临时内存余量。
Level-1 sleep 不保证释放每一项 GPU 分配。
Temperature/top-p/target top-k 不会改变 checkpoint 的 selector K。

固定 GLM 模板总以 `<think>` 开始，支持 `reasoning_effort=low/high/max`（默认 max），
不支持 `enable_thinking=false`；不能把被忽略的参数称为非思考模式验证。
本特性不承诺 VLM 或 1M context；全模型正确性、GSM8K 准确率/接受率与性能须分别实测。

#### GLM-5.3-Flash

使用 `zai-org/GLM-5.3-Flash`（revision
`3f1971b7b5f7a528c9c4ef6212c8785298a8c24a`）与
`incoai/GLM-5.3-Flash-DFlash2`（revision
`bf582e4eacc1810f76656d1811693ff6c6737d2a`）。保持原生 FP8 target、
BF16 activation 和 BF16 draft。Flash 可接收文本和图片输入。
以下示例启用本地 prefix caching：

```shell
lmdeploy serve api_server /path/to/pinned/GLM-5.3-Flash \
  --backend pytorch --tp 4 --dtype bfloat16 \
  --speculative-algorithm dflash \
  --speculative-draft-model /path/to/pinned/GLM-5.3-Flash-DFlash2 \
  --speculative-dflash-block-size 4 \
  --enable-prefix-caching --prefix-cache-state-budget 8 \
  --prefill-save-alignment 1024 \
  --session-len 32768 --max-batch-size 8 --max-prefill-token-num 1024
```

本地 prefix caching 与 `MooncakeStoreConnector` 可以独立或同时启用。
本地复用需要正数的 `prefix_cache_state_budget`。当前只支持 prefill checkpoint：
`prefill_save_alignment` 必须是 1024 的整数倍，保持
`prefix_cache_decode_state_interval=0`、`prefix_cache_decode_save_first=False`。
使用 Store 时，显式设置 `kv_connector_extra_config.cache_prefix`，标识 target/draft
revision 与权重代次，producer 和 consumer 的身份配置必须一致。
Store 要求 `kv_head_replica_num=1`。
Compact Store 会自动隔离 `store_routed_experts` ON/OFF 的命名空间。
从 publication-v1 升级后，远端缓存从冷态重新建立；旧对象不会被删除或修复，
producer 和 consumer 应使用相同协议版本。

使用 DP/EP 时，dense MLP TP 必须等于 attention TP，DCP 保持为 1。
不支持 prefill microbatch、EPLB、ReplaySSM、KV/draft/head 量化、PD 和在线换权重。
上文的采样策略及 level-2 sleep 限制也适用于 Flash。

DP4/TP2/EP8 和 DP8/TP1/EP8 可为主模型开启分段 CUDA 图。
单机八卡、每副本一卡时，使用 Ray 执行器及 `--dp 8 --tp 1 --ep 8`。
使用默认 MoE 后端或 `deepgemm_mega_moe`，开启本地前缀缓存，
关闭 KV 传输和路由专家输出。
将 Flash 示例中的草稿块大小改为 `--speculative-dflash-block-size 8`（K=7），
并为所有副本设置 `--max-prefill-token-num 8192 --piecewise-cudagraph-max-tokens 8192`。
纯 Prefill 和混合轮中，命中已捕获尺寸时回放分段图，其他尺寸走 eager。
纯 Decode 轮保留完整 CUDA 图。
