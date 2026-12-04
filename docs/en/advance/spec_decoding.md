# Speculative Decoding

Speculative decoding is an optimization technique that introcude a lightweight draft model to propose multiple next tokens and then, the main model verify and choose the longest matched tokens in a forward pass. Compared with standard auto-regressive decoding, this methold lets the system generate multiple tokens at once.

:::{note}
This is an experimental feature in lmdeploy.
:::

On the PyTorch CUDA backend, `GenerationConfig.random_seed` (or `seed` in the OpenAI API) controls draft acceptance, rejected-token recovery, and bonus-token sampling. Random numbers are tied to each request's seed and token position, independently of other requests. Repeating the same seed reproduces sampling when logits and draft tokens are identical; changes in batching, hardware, or model computation can still change the output. Enabling speculative decoding does not guarantee the same token sequence as ordinary autoregressive decoding with the same seed.

## Examples

Here are some examples.

### Eagle 3

#### Prepare

Install [flash-atten3 ](https://github.com/Dao-AILab/flash-attention?tab=readme-ov-file#flashattention-3-beta-release)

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

#### Prepare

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

DFlash supports DP/EP parallel inference.

For DFlash, the block size is the complete draft query/target verification
window. It includes one current target token, so a block size of 8 proposes
seven new draft tokens. The block size must not exceed the maximum declared by
the draft checkpoint.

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

When a DFlash block size is provided, it overrides
`--speculative-num-draft-tokens` by setting the number of newly proposed
tokens to `block_size - 1`.

### DSpark

DSpark uses a parallel DFlash-style draft backbone followed by a lightweight
left-to-right Markov correction. The first LMDeploy implementation uses a
fixed verification window. Draft proposals are deterministic, while target
verification supports both greedy and non-greedy sampling through the common
rejection sampler. Qwen3.5 and GLM-5.3-Flash use separate DSpark draft checkpoints.
For GLM-5.3-Flash, set the target to `zai-org/GLM-5.3-Flash` and the draft to
`RedHatAI/GLM-5.3-Flash-speculator.dspark` with up to 8 speculative tokens.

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

DSpark enables CUDA Graph by default and supports DP/EP parallel inference.
Qwen3.5 with a `Qwen3DSparkModel` draft also supports local prefix caching, including with DP/EP.

Local DSpark prefix caching reuses aligned prefill checkpoints only. Enable it with
`enable_prefix_caching=True` (or `--enable-prefix-caching`) and use
`prefix_cache_state_budget` to reserve additional checkpoint capacity.

DSpark supports Mooncake Store with EP > 1 when the target and draft KV-head
replication factors match. To reuse periodic decode checkpoints, set the same
`prefill_save_alignment` and nonzero `prefix_cache_decode_state_interval` on the
Store producer and consumer. A read-only consumer does not need local prefix caching.

GLM-5.3-Flash uses the separate `RedHatAI/GLM-5.3-Flash-speculator.dspark` draft (up to 8 proposals).
Local prefix caching reuses each attention TP rank's own aligned prefill checkpoints; it does not require TP=1.
Mooncake Store still requires matching target and draft KV-head replication factors. With this model pair,
attention TP4 and TP8 have different replication factors: use local prefix caching without Store.
Attention TP1, including DP/EP, supports both. Disable decode checkpoints when using local prefix caching or Mooncake Store with this target.

For this checkpoint, `PytorchEngineConfig(hf_overrides={"fp32_lm_head": True})` enables FP32 output
projection for both the target and the draft. The draft keeps its own checkpoint head; no additional
`SpeculativeConfig` option is needed. The draft backbone and the vanilla Markov head's W1 embedding keep their original
precision. Its W2 output projection and the resulting Markov bias use FP32.

Loading the native FP8 target alone leaves the published BF16 draft unchanged. With explicit online
`model_format="fp8"`, only the draft backbone's attention and MLP projections are quantized (35 matrices
across five layers); its auxiliary `fc` projection stays BF16. Already-quantized draft checkpoints use
their own weight and scale layout.

The GLM draft requires paged CUDA FA3 for its block-anchored causal sliding window: all rows of a proposal
block share one history cutoff, while each row can see only its causal prefix inside the block.
To reuse identical checkpoints across mount paths, set the same `model_name` and versioned `cache_prefix` in
the producer and consumer `kv_connector_extra_config`, for example `{"model_name":"glm53-flash","cache_prefix":"target-r1-dspark-r1"}`. This is the connector's `model_name`,
not the HTTP model name; its default is the basename of the resolved target path. Change the prefix when either
checkpoint changes. The target/draft configurations and cache layouts must also match.

## Guided Decoding with Speculative Decoding

Speculative decoding (MTP) can be combined with [structured output](./structed_output.md) so that the draft tokens proposed by the spec model also respect the grammar constraints (e.g. JSON schema, regex). This significantly improves the acceptance rate compared to running spec decoding without grammar masks.

:::{note}
This feature is supported for spec methods that inherit from `DeepseekMTP`, including `deepseek_mtp`, `qwen3_5_mtp`, and `eagle3`. Only the PyTorch backend is supported.
:::

### How it works

The grammar mask is applied at two stages:

1. **Draft model** — forked grammar matchers are used to mask each draft position serially. Each position's mask depends on the token accepted at the previous position, ensuring the draft model proposes grammatically valid tokens.
2. **Target model verification** — position-serial grammar masking is applied to the target model's logits. After rejection sampling, only the accepted tokens are fed back to the original (un-forked) grammar matchers, keeping them in sync for the next step.

When the draft model uses a different vocabulary from the target model (e.g. Eagle 3 with a compressed draft vocabulary), the target-vocab bitmask produced by xgrammar is translated to a draft-vocab bitmask via an efficient scatter-add kernel before being applied to the draft logits.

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

  response = pipe(['Introduce yourself as JSON.'], gen_config=gen_config)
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

The client can then use `response_format` as described in the [structured output](./structed_output.md) documentation:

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
      messages=[{'role': 'user', 'content': 'Introduce yourself as JSON.'}],
      response_format=response_format,
  )
  print(response)
```
