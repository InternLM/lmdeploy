# Context Parallel

LMDeploy exposes two backend-specific context-parallel features:

- TurboMind context parallelism uses `--cp`.
- PyTorch decode context parallelism (DCP) uses `--dcp`.

## TurboMind context parallelism

When the memory on a single GPU is insufficient to deploy a model, it is often deployed using tensor parallelism (TP), which generally requires `num_key_value_heads` to be divisible by `TP`. If you want to deploy with `TP > num_key_value_heads`, the kv-heads should be duplicated to meet the divisibility requirement. However, this has two disadvantages:

1. The amount of available kv_cache is halved, which reducing the maximum supported session length.
2. The maximum inference batch size is reduced, leading to lower throughput.

To address this issue, the TurboMind inference backend supports setting `attn_dp_size`, which avoids creating copies of kv-heads, but this introduces data imbalance. To eliminate data imbalance, TurboMind supports sequence parallelism, which allowing kv_cache to be stored interleaved on different cp_ranks. See the example below:

```
cp_rank=2, prompt_len=5, generation_len=4
kv_cache stored on cp_rank0: 0, 2, 4, 6, 8
kv_cache stored on cp_rank1: 1, 3, 5, 7
```

Under context parallelism, `cache_block_seq_len` remains the physical number of tokens stored by one rank in a k/v cache block. The scheduler treats the corresponding logical block as `cache_block_seq_len * cp` global tokens. Therefore k/v block memory on each rank is unchanged, while full-block prefix reuse and read-only cache boundaries use the larger global span.

### Usage

Taking Intern-S1 / Qwen3-235B-A22B as an example, their `num_key_value_heads` is 4. If you want to deploy with `TP=8` and avoid duplication of kv_cache, you can deploy in the following way:

```
lmdeploy serve api_server internlm/Intern-S1 --tp 8 --cp 2

lmdeploy serve api_server Qwen/Qwen3-235B-A22B --tp 8 --cp 2
```

## Decode context parallelism (PyTorch)

Decode context parallelism (DCP) shards a request’s KV cache along the sequence dimension within each attention replica. The `dcp` parameter sets the **number of GPUs per DCP group**. The default value, `dcp=1`, disables DCP.

PyTorch DCP supports FlashMLA-backed dense MLA, sparse DSA, and GQA with replicated KV heads. Sharding previously replicated KV cache increases effective cache capacity.

```bash
lmdeploy serve api_server <mla-model> --backend pytorch --tp 4 --dcp 2

# Both Qwen3 models have four KV heads; TP=8 replicates each head twice.
lmdeploy serve api_server Qwen/Qwen3-30B-A3B --backend pytorch --tp 8 --dcp 2
lmdeploy serve api_server Qwen/Qwen3-235B-A22B --backend pytorch --tp 8 --dcp 2

# DCP groups sit inside each DP replica's attention TP group (attn_tp=4 here).
lmdeploy serve api_server <mla-moe-model> --backend pytorch --tp 8 --dp 2 --ep 8 --dcp 4
```

For Python, use `PytorchEngineConfig(tp=4, dcp=2)`.

### DCP groups within an attention replica

Each attention replica uses `attn_tp` GPUs. DCP partitions those GPUs into `attn_tp / dcp` groups, so `attn_tp` must be divisible by `dcp`. DCP reuses the GPUs already assigned to the replica.

For example, `tp=8, dp=2, ep=8, dcp=2` uses eight GPUs. Each of the two attention replicas contains four GPUs and forms two DCP groups.

| Attention replica | GPU IDs in the attention TP group | GPU IDs in each DCP group |
| ----------------- | --------------------------------- | ------------------------- |
| Replica 0         | `[0, 1, 2, 3]`                    | `[0, 1]` and `[2, 3]`     |
| Replica 1         | `[4, 5, 6, 7]`                    | `[4, 5]` and `[6, 7]`     |

### KV-head replication requirements for GQA

In grouped-query attention (GQA), multiple query heads share a KV head. To use DCP, the GPUs in a DCP group must be assigned to the **same logical KV head**. Each GPU then stores the keys and values for that head at a different set of token positions.

Let `num_kv_heads` be the model’s KV-head count before tensor parallelism, and let `R` be the replication factor of each KV head within one attention replica. For a valid attention TP configuration, `R = attn_tp / num_kv_heads` when `attn_tp > num_kv_heads`. Otherwise, `R = 1`. GQA requires both `attn_tp` and `R` to be divisible by `dcp`.

Consider replica 0 in the table above and a model with two KV heads. With `attn_tp=4`, GPUs 0 and 1 are assigned to KV head 0, and GPUs 2 and 3 are assigned to KV head 1. Each KV head therefore has a replication factor of two.

- **`dcp=2` is valid.** GPUs `[0, 1]` shard the cache for KV head 0 along the sequence dimension. GPUs `[2, 3]` do the same for KV head 1.
- **`dcp=4` is invalid.** A group containing all four GPUs would span two different KV heads. Each head has only two replicas, so a DCP group of four exceeds its replication factor.

Qwen3-235B-A22B has four KV heads. At `--tp 8 --dp 2`, `attn_tp=4` and each KV head has a single copy, so use `dcp=1`.

### Requirements and supported features

- The MoE layers in Hy3 and Qwen2-MoE reduce routed and shared expert outputs together.
  With DCP, these layers require matching attention and routed-expert TP widths to avoid counting the routed output more than once.
- MLA requires NVIDIA Hopper/SM90 GPUs, FlashMLA, and BF16 activations.
  Sparse DSA also requires compatible DeepGEMM and TileLang top-k kernels
  (top-k 512 or 2048).
- GQA uses Triton for decode and FlashAttention-3, when available, for prefill,
  with a Triton prefill fallback. It supports BF16/FP16 activations and
  unquantized or per-tensor FP8 KV cache (`--quant-policy fp8` for E4M3,
  `--quant-policy fp8_e5m2` for E5M2). Cached-prefix chunks are dequantized
  before gathering. INT8, INT4, TurboQuant, ALiBi, and attention sinks are not supported.
- With `dp > 1` and `dcp > 1`, leave `--enable-microbatch` off for models
  that split the input to their MoE layers into two microbatches, including
  DeepSeek V2/V3, V3.2, GLM-4.7-Flash and the Kimi-K2 language model.
  Each microbatch gets the block table rows and global KV lengths for its
  requests. The rank-local KV lengths still cover every request in the full batch.
  GLM models using `GlmMoeDsaModel` run one forward pass on the full batch
  with shared top-k indices.
- Prefix caching and `deepseek_mtp` are supported for compatible MLA models,
  including DeepSeek V3/V3.1, DeepSeek V3.2, and GLM DSA.
- GLM-5.3-Flash assigns each four-token KPool group and its MLA KV entries to
  the same DCP rank. With TP8 and DCP2, one rank in each pair holds tokens
  0–3, 8–11, … and the other holds tokens 4–7, 12–15, …. Each rank scores
  its local pools. With the published model configuration, each query selects
  up to 512 closed pools (2,048 tokens) across the group and attends to any
  remaining tokens in the open pool. KDA layers retain their recurrent state.
  The model selects this layout automatically.
  With `--quant-policy fp8`, sparse prefill under DCP uses BF16 KV for the
  current chunk and dequantizes the cached prefix. Dense prefill and
  non-DCP prefill read both from the FP8 cache.
  With DCP, GLM-5.3-Flash does not support LoRA on `kv_b_proj`. Local decode
  checkpoints must fall on a multiple of `64 × dcp` tokens. This applies to
  `prefill_save_alignment` when `prefix_cache_decode_save_first` is enabled
  and to any nonzero `prefix_cache_decode_state_interval`.
- GQA prefill retains local query heads and gathers cached K/V in bounded
  chunks. Decode gathers query heads within each replicated-KV group and
  merges shard outputs using their softmax normalization factors.
- BF16 KV cache is supported. Sparse MLA also supports FP8 KV cache via
  `--quant-policy fp8`.
- Sliding-window attention, MemDecode, prefill/decode disaggregation,
  external KV-cache connectors, and the TileLang attention backend are not supported.
- GQA DCP rejects active sliding windows at the individual layer boundary,
  including mixed local/global models such as Gemma 3. Non-causal GQA attention
  and SDAR/dLLM block-sparse attention (`dllm_block_length > 1`) are also rejected.
- DFlash and DSpark require `dcp=1` for draft cache writes and non-causal
  block attention. Llama EAGLE3 also requires `dcp=1` when its unsharded
  draft reuses the target's page table. Speculative methods such as
  `deepseek_mtp` can use DCP when the target and draft share a compatible cache layout.

### Communication policy and compatibility

`--communication-backend nccl` is the default and uses native collectives unless
an existing operation-specific environment variable explicitly opts into an
optimization. `--communication-backend auto` opts into eligible symmetric-memory
gathers and TP all-reduce, with native fallback for unsupported inputs/topologies.

The existing `LMDEPLOY_ENABLE_FLASHINFER_ALLREDUCE`,
`LMDEPLOY_ENABLE_SYMM_MEM_ALLREDUCE`, and `LMDEPLOY_ENABLE_SYMM_MEM_LMHEAD`
options retain their TP/LM-head scope. An explicit FlashInfer opt-in takes
precedence over `auto` for TP all-reduce and preserves DeepSeek V3.2's
all-reduce + residual + RMSNorm dispatch. Enabling both legacy all-reduce
providers is an error. Legacy TP options do not enable DCP gather optimization.

`LMDEPLOY_SYMM_MEM_LMHEAD_MAX_MB` continues to limit the LM-head gather workspace
per rank (default 64 MiB, minimum 1 MiB), including with `auto`. It does not set
the size of DCP query/prefix workspaces. Communication settings must agree
across ranks in each group.

### GQA FP8 prefill precision

DCP prefill uses the current chunk's unquantized K/V and combines it with cached
prefix K/V, dequantized using the cache's per-tensor scales. Decode reads all K/V
from the cache. This follows the MLA DCP prefill strategy, but differs from
ordinary GQA prefill, which reads both current and prefix K/V from the cache.
Consequently, enabling DCP, changing prefill chunk boundaries, or reusing a
prefix can change which tokens undergo FP8 rounding; bitwise-equivalent outputs
are not promised, and the difference is not evidence of a communication error.

`tests/pytorch/test_dcp_gqa_reference.py` covers full/chunked prefill, reuse of
cached prefix pages, and single/multi-token decode with BF16, E4M3, and E5M2.
It checks cache ownership and compares against both an independent FP32
attention oracle with the same K/V precision and the non-DCP GQA path. For its
fixed bounded inputs, the oracle tolerance is `rtol=atol=0.02`; the non-DCP and
chunk-boundary comparison tolerances are 0.02 (BF16), 0.04 (E4M3), and 0.08
(E5M2). These are regression thresholds for the fixture, not model-accuracy
guarantees.
