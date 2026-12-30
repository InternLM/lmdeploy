# Speculative Decoding

Speculative decoding is an optimization technique that introcude a lightweight draft model to propose multiple next tokens and then, the main model verify and choose the longest matched tokens in a forward pass. Compared with standard auto-regressive decoding, this methold lets the system generate multiple tokens at once.

:::{note}
This is an experimental feature in lmdeploy.
:::

On the PyTorch CUDA backend, `GenerationConfig.random_seed` (or `seed` in the OpenAI API)
controls draft acceptance, rejected-token recovery, and bonus-token sampling. With the same
seed, request stream, token positions, logits, draft tokens and verification lengths, sampling
is reproducible. Changes in batching, hardware or model computation may affect the output.
Speculative decoding can produce a different sequence from ordinary autoregressive decoding
with the same seed.

For input scoring (`logprob_start_len >= 0`), run without speculative decoding.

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

### DeepSeek-V4 bundled draft

The bundled V4 DSpark draft admits MooncakeStoreConnector in Hybrid mode with or without local prefix caching. Target and draft KV-head replication must match; CPU paging and PD are not supported. Only prefill checkpoints are supported: leave `prefix_cache_decode_save_first=False` and `prefix_cache_decode_state_interval=0`. Use identical checkpoint revisions and Store namespaces across instances. Store is experimental: admission does not prove remote KV and window-state restoration.

DeepSeek-V4-Flash-0731 includes DSpark draft weights under `mtp.*`. Omit the draft model argument to use
the same checkpoint. Local aligned prefix caching supports both TP4 and DP/EP with attention TP=1.

```shell
lmdeploy serve api_server deepseek-ai/DeepSeek-V4-Flash-0731 \
  --backend pytorch --tp 4 \
  --speculative-algorithm dspark --speculative-num-draft-tokens 3 \
  --enable-prefix-caching
```

Optional V4 Flash routed experts: add `--ep 4 --moe-backend deepgemm_mega_moe` to the TP4 example
above, or replace `--tp 4` with `--tp 1 --dp 4 --ep 4 --moe-backend deepgemm_mega_moe`.
Use one SM90 node, BF16 activations, native FP4 experts, and a compatible `deep_gemm_mega`
SM90 FP8×FP4 build with its JIT toolchain (tested with NVCC 13.2 and CCCL). The backend
requires EP > 1, DP × TP = EP, and 256 experts evenly divisible by EP.
All ranks must share a peer-accessible node. TP shards attention, not individual experts.
DCP, EPLB and microbatch overlap are unsupported. The shared expert stays on the native path.
Omit the flag to retain Triton. The same backend selects a fused shared expert for supported block-FP8 layouts.

### DFlash2 (PyTorch, experimental)

DFlash2 uses the same `method='dflash'` / `--speculative-algorithm dflash`
interface. Checkpoint architecture `DFlash2DraftModel` selects block-local
convolutions and a conditional candidate selector; `DFlashDraftModel` retains
the original implementation. Block size includes the anchor: 8 means 7 draft tokens.

Choose the matching target/draft pair; the two GLM-5.3 variants are not interchangeable:

| Target                  | DFlash2 draft                  | Parallelism                                              | Prefix reuse                                 |
| ----------------------- | ------------------------------ | -------------------------------------------------------- | -------------------------------------------- |
| `zai-org/GLM-5.3`       | `incoai/GLM-5.3-DFlash2`       | TP; no DP/EP                                             | Not supported                                |
| `zai-org/GLM-5.3-Flash` | `incoai/GLM-5.3-Flash-DFlash2` | TP, DP2/EP4/TP2, DP4/EP4/TP1, DP4/EP8/TP2 or DP8/EP8/TP1 | Local and Mooncake Store prefill checkpoints |

#### Sage2.1-Flash with DFlash2

Adaptive verification (AV) is off by default. Each decoding step, DFlash2 proposes K draft
tokens per request. The target verifies the current token and the first 0 to K draft tokens
based on estimated acceptance probabilities and execution costs.

This eight-GPU example assumes a running LMDeploy proxy on port 8800. Use the inference
directory containing the DFlash2 config and weights. A block size of 8 gives K=7.
Omit `--enable-adaptive-verification` to use fixed K.

For DP8 × TP1 + EP8, replace `--dp 4 --tp 2 --ep 8` with `--dp 8 --tp 1 --ep 8`.
In a mixed prefill/decode step, AV uses separate draft and target timings for the
global prefill execution mode. Target timings include the output projection.
On DP8 × TP1 + EP8, decoding replicas can verify all eligible prefixes when one
prefill is at least as large as their combined full blocks.

AV assigns fresh random streams to sampling requests throughout the engine's
lifetime. Ending every session releases request mappings but does not recycle
stream IDs, because the online estimator retains feedback from earlier draws.
Repeating a seed therefore does not reset the request's random stream.
Reproducing a sample also requires the same stream assignment, token offsets
and verified prefix lengths. The online estimator and timing measurements can
change those lengths even after previous sessions end. At a prefix boundary,
the target draws a fresh bonus token where a longer prefix would test a draft
token. Both follow the target distribution but can produce different tokens.

```shell
lmdeploy serve api_server /path/to/Sage2.1-Flash \
  --backend pytorch --dp 4 --tp 2 --ep 8 \
  --distributed-executor-backend ray --proxy-url http://127.0.0.1:8800 \
  --speculative-algorithm dflash --speculative-draft-model /path/to/DFlash2 \
  --speculative-dflash-block-size 8 --enable-adaptive-verification
```

Use the same speculative decoding settings in Python with the following configuration.

```python
from lmdeploy.messages import SpeculativeConfig

speculative_config = SpeculativeConfig(
    method='dflash',
    model='/path/to/DFlash2',
    dflash_block_size=8,
    enable_adaptive_verification=True,
)
```

AV requires CUDA, warmup, a `glm5_next` target with Gated Delta and an indexed state cache,
and a `DFlash2DraftModel`. Use `DCP=1` and equal MLP and attention TP sizes.
For standalone TP, omit `mlp_tp_size` and `attn_tp_size` or set both to `tp`.
DP/EP also requires `moe_tp_size == 1`. AV supports CUDA Graph replay and
local prefix reuse for prefill checkpoints only. KV transfer, including Mooncake Store,
microbatch overlap, ReplaySSM and routed-expert output are unsupported.

To enable piecewise CUDA graphs (PCG) for the target with AV, keep the block size
at 8 and use the DP4/TP2/EP8 example above or change it to `--dp 8 --tp 1 --ep 8`.
Add the same options on every replica.

```shell
--enable-prefix-caching --prefix-cache-state-budget 16 --prefill-save-alignment 1024 \
  --max-prefill-token-num 8192 --piecewise-cudagraph-max-tokens 8192
```

PCG replays matching prefill shapes in both prefill-only and mixed rounds.
In mixed rounds, packed verification and small decode batches run eagerly.
Decode-only rounds keep their full CUDA graphs. Captured plans reserve GPU memory
and may reduce KV cache capacity. On supported hardware, the same settings work
with `--moe-backend deepgemm_mega_moe`.

#### GLM-5.3

Use **zai-org/GLM-5.3** revision
`e0b07fd2751b42d5efa199cc02c2b271deadc516` and **incoai/GLM-5.3-DFlash2**
revision `425aa615ce320caac34400208b30808c8f14f76c`. Use pinned local snapshots.
The target has native block-128 FP8 weights with BF16 embeddings/head and dynamic
activation quantization; the draft remains BF16. Target format/HF overrides are
not propagated into the external draft. In particular, their RoPE theta values
remain 8,000,000 and 1,000,000 respectively.

```shell
lmdeploy serve api_server /path/to/pinned/GLM-5.3 \
  --backend pytorch --tp 8 --dtype bfloat16 \
  --speculative-algorithm dflash \
  --speculative-draft-model /path/to/pinned/GLM-5.3-DFlash2 \
  --speculative-dflash-block-size 8 \
  --session-len 8192 --max-batch-size 8 --max-prefill-token-num 1024 \
  --cache-max-entry-count 0.65
```

Eight H200-class GPUs are the initial full-model qualification topology, **not
an unconditional capacity or speed guarantee**. Check available memory and
qualify the chosen context/concurrency envelope. Draft non-causal sliding
attention requires FA3; GLM target attention remains MLA/DSA. Eager mode is
available via `--eager-mode`. Runtime block sizes 2 through the checkpoint's
maximum are accepted. Sampled verification uses the actual conditional draft
probabilities, including target mass outside the selector's top-K.

For this non-Flash pair, exclusions are DP/EP, prefix caching, Mooncake Store,
quantized KV/draft/head, PD,
grammar/custom or history-dependent logit processing, non-default repetition
penalty, `min_new_tokens`, level-2 sleep and live weight replacement. Level-1
sleep clears request state and uses pageable CPU offload for this pair to avoid
pinned-allocation rounding. Qualify the **container** host-memory limit, not only
host-wide free memory: the TP8 pair requires about 730 GiB of exact weight/buffer
storage across ranks, plus process and transient headroom. Level-1 sleep is not
a promise to release every GPU allocation. Temperature, top-p and target top-k
do not change checkpoint selector K.

The pinned GLM template always starts `<think>` and supports `reasoning_effort`
`low`, `high`, or `max` (default). It does **not** implement `enable_thinking=false`.
Do not label that ignored option a non-thinking accuracy run. No VLM or 1M-context
support claim follows from this text-model integration. Full-model correctness,
GSM8K accuracy/acceptance and acceleration require separate measured evidence.

#### GLM-5.3-Flash

Use **zai-org/GLM-5.3-Flash** revision
`3f1971b7b5f7a528c9c4ef6212c8785298a8c24a` with
**incoai/GLM-5.3-Flash-DFlash2** revision
`bf582e4eacc1810f76656d1811693ff6c6737d2a`. Keep the native FP8 target,
BF16 activations and BF16 draft. Flash accepts text and image inputs.
For example, serve the pinned pair with local prefix caching:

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

Local prefix caching and `MooncakeStoreConnector` can be enabled independently
or together. Local reuse requires a positive `prefix_cache_state_budget`.
Only prefill checkpoints are supported: use a `prefill_save_alignment` that is
a multiple of 1024, keep `prefix_cache_decode_state_interval=0`, and leave
`prefix_cache_decode_save_first=False`. For Store, set an explicit
`kv_connector_extra_config.cache_prefix` identifying both model revisions and
the weight generation; producers and consumers must use matching identities.
Store requires one KV-head replica (`kv_head_replica_num=1`).
Compact Store automatically separates `store_routed_experts` ON/OFF namespaces.
Upgrading from publication-v1 starts with a cold remote cache; old objects are
not deleted or repaired, and producers and consumers should run the same protocol version.

For DP/EP, keep dense MLP TP equal to attention TP and use DCP1.
Prefill microbatching, EPLB, ReplaySSM, quantized KV/draft/head, PD and live weight
replacement are unsupported. The sampling and level-2 sleep restrictions above also apply to Flash.

DP4/TP2/EP8 and DP8/TP1/EP8 can use piecewise CUDA graphs for the target model.
For eight single-GPU replicas, set `--dp 8 --tp 1 --ep 8` with the Ray executor.
Choose the default MoE backend or `deepgemm_mega_moe` and use local prefix caching
without KV transfer or routed expert output.
Replace the block size in the Flash example with `--speculative-dflash-block-size 8` (K=7).
Set `--max-prefill-token-num 8192 --piecewise-cudagraph-max-tokens 8192` on every replica.
Matching prefill and mixed rounds replay captured shapes. Other shapes run eagerly.
Decode-only rounds retain full CUDA graphs.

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
