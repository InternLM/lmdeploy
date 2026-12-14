# Speculative Decoding

投机解码是一种优化技术，它通过引入轻量级草稿模型来预测多个后续token，再由主模型在前向推理过程中验证并选择匹配度最高的长token序列。与标准的自回归解码相比，这种方法可使系统一次性生成多个token。

:::{note}
请注意，这是lmdeploy中的实验性功能。
:::

在 PyTorch CUDA 后端，`GenerationConfig.random_seed`（或 OpenAI API 的 `seed`）控制 draft 接受判定、拒绝后的重采样和 bonus token 采样。随机数由每个请求的 seed 和 token 位置确定，不受其他请求影响。logits 和 draft tokens 相同时，同 seed 可复现采样结果；batch、硬件或模型计算变化仍可能改变输出。开启投机解码不保证与相同 seed 的普通自回归解码逐 token 一致。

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
