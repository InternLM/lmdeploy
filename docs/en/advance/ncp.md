# NCP Qwen3.5 PyTorch model

`NCPForCausalLM` is an LMDeploy model with Encoder, Predictor and Decoder stacks.
It owns checkpoint parameters and the three-stage execution order. It does not
construct a Hugging Face model or replace methods on another runtime's model.

## Supported execution

The PyTorch backend supports the PR100 geometry with the default Megatron
arithmetic and hf-6379 with YaRN32 and XTuner arithmetic. Both use BF16
activations, TP1 on CUDA/H200, raw-logit codebooks and four-token pooling.
For hf-6379, set the reference at engine construction:

```python
from lmdeploy import PytorchEngineConfig, pipeline

config = PytorchEngineConfig(
    dtype='bfloat16',
    hf_overrides={'numerical_reference': 'xtuner'},
    session_len=262144,
    max_batch_size=1,
    cache_max_entry_count=0.85,
    max_prefill_token_num=4096,
    eager_mode=True,
    enable_prefix_caching=False,
)
pipe = pipeline(model_path, backend_config=config)
```

The configuration reads the frequency scale and amplitude from the checkpoint.
Encoder and Decoder share the text-position metadata. Predictor applies the
same YaRN frequencies at its own concept positions. GDN retains checkpoint
precision for its master parameters and prepares the BF16 convolution weight
once per completed load. Quantization and LoRA are unsupported.

## Local prefix caching

With the XTuner numerical reference, set `enable_prefix_caching=True` on the
PyTorch engine. Each engine owns its trie. `prefix_cache_state_budget` budgets
additional request-state slots. `prefill_save_alignment` sets the ordinary
prefill cadence. NCP can also freeze a partial prompt block. A repeated prompt
retains at least one query token for logits. A request without a matching state
checkpoint runs its prefill normally. To save accepted generation positions,
set `prefix_cache_decode_state_interval` to a positive multiple of the scheduler
block size.

At text position `n`, the checkpoint covers `n` text KV positions and
`n // 4` concept KV positions. Complete KV blocks are shared. The incomplete
block is copied into each branch's private storage before forward. When a
producer has privately recomputed complete pages, its checkpoint holds references
to those exact pages until eviction. The same
restore copies every GDN layer's convolution, recurrent boundary and unfinished
chunk, both encoder pools, the last concept and its predictor sources. The
receiver keeps its own prompt length and writable state slot. Its pooling
remainder is `n % 4`. Sleep the engine before replacing weights so the framework
drains in-flight copies and discards the old trie before inference resumes.

Text positions advance in the Encoder and Decoder; concept positions advance
in the Predictor only when a complete pooling group is available. Both clocks
use framework cache slots and block-cache declarations. The GDN boundary/tail
state, convolution state and four cross-stage tensors remain request-owned.
Their reset, reordering, recomputation and release use the engine lifecycle.

The YaRN model enforces its declared 262144-token window, including generation.
The explicit session length may be smaller. The framework verifies the effective
rotary base, the 64 rotary dimensions, and the 32 FP32 frequencies used by MLA.
Appending input to a PyTorch engine session checks the existing token history
and the new input against the effective window before updating the session.
An overlong append returns `INPUT_LENGTH_ERROR`. The session can accept a shorter retry.

The training-only concept loss weight is optional. Each complete checkpoint load
rebuilds the decoder router projections and the nonpersistent BF16 convolution
buffers from the newly loaded BF16 or FP32 master weights.

## Operator ownership

The model calls `nn` wrappers, which construct typed `BuildSpec` operators through
the selected backend. Self/Cross-MUDD receive explicit tensor weights rather
than model objects. Concept pooling/alignment receives four named state views
and explicit row/slot metadata. MLP, MLA, GDN, router and concept-head projections consume the packed rows
on their respective text or concept clock. The kernels retain their output-channel
layout and normalization order. GEMM row counts follow the input and can affect
BF16 rounding when requests are batched differently.

`GatedDeltaChunk` includes projections, convolution, Q/K normalization, chunk
state calculation and output normalization/gating/projection. It projects new
rows once and replays the cached incomplete tail from the last 64-token boundary;
it is not the single-token recurrent operator. See its backend interface for
input/state ownership and output lifetime.

The model splits the packed input into bounded phases before constructing the
GDN and paged-attention metadata that each phase uses. Workspace allocation and
phase capacity share the same limit (at most 4096 rows); request count and replay
tail capacity remain separately bounded.

## Warmup and batch consumers

Stateful warmup uses temporary `CacheEngine` and `StateCacheEngine` allocations
and the ordinary model-forward path. At initialization and cache wakeup, these
private pools are used and released before allocating the live KV/state caches.
This preserves the configured live capacity without reserving a second full set
of state slots beside it. Warmup executes real prefill and continuations,
including concept updates and the LM head. Live cache owners are never rebound.
Dummy padding remains inactive and does not write state. Temporary warmup memory
is released before requests enter the engine.

`EngineInstance.async_batch_infer` registers a complete batch and returns ordered
terminal results. Its optional async `output_processor(session_id, output)`
callback can trim a successful token fragment and return `FINISH`. The engine
owns cancellation and cleanup, including callback exceptions. Tokenizers, text
stop policy, evaluator batching and the outer GPU pool remain in the caller.
