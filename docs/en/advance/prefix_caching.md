# Prefix caching (PyTorch)

This guide covers local prefix caching in the PyTorch backend and the hybrid
state-checkpoint policies shared with Mooncake Store. Local caching is enabled
with `PytorchEngineConfig.enable_prefix_caching=True`; Mooncake Store must be
configured separately through `kv_transfer_config`.
For TurboMind, see its [prefix caching settings](../inference/turbomind_config.md#prefix-caching-switch).

## Prefill checkpoints for hybrid attention models

Hybrid attention models need both full-attention KV blocks and the
linear-attention state at a reusable prefix boundary.

- `prefill_save_alignment` (`--prefill-save-alignment`, default 1024) controls
  prefill state-checkpoint boundaries for both local prefix caching and Mooncake
  Store. It must be a positive multiple of the cache block size.
  With alignment 512 and a token budget of 8192,
  an uncached 800-token text prompt uses two chunks: 512 and 288 tokens,
  including when both caches are enabled. Full-attention-only models ignore this
  option. Alignment does not require a checkpoint at every multiple.
- `prefix_cache_state_budget` reserves extra checkpoint slots and uses additional
  memory. Zero adds no reserved slots; idle runtime slots may still be reused.

### Save only the last checkpoint

`prefill_save_last_only=True` (`--prefill-save-last-only`, disabled by default)
saves only the last reusable boundary aligned to `prefill_save_alignment` in
each input turn. The boundary leaves at least one input token and moves back
if needed to avoid splitting multimodal inputs, including the shifted MTP
input. Earlier chunks use their normal token budget; the chunk reaching this
boundary saves the local state checkpoint and sends all unsaved full-attention
KV blocks through that boundary, together with its state snapshot, to Mooncake
Store. Each cache must be enabled separately.

For example, with alignment explicitly set to 8192 and 20,000 input tokens,
the save is at 16,384; if an image spans \[16,000, 18,000), it moves back to 8192.
A 32,768-token input saves at 24,576, leaving a suffix for prefix reuse.
No save is made if no positive safe boundary exists or a cache hit already
reaches it. Earlier turns' checkpoints remain subject to normal eviction,
and unavailable snapshot slots retain the existing skip behavior.

This policy reduces checkpoint copies and Store submissions for append-only
agent conversations, at the cost of fewer intermediate prefixes for edited
or branching conversations. Full-attention-only models ignore it.

Supported MTP methods use token lookahead instead of block rewind for both
local and Store matches, so they do not require extra KV blocks beyond the
saved state boundary for remote reuse.

### Intermediate prefill states in Mooncake Store

On a Mooncake producer with compact state and `--prefill-save-last-only`,
set `LMDEPLOY_STORE_PREFILL_CHECKPOINT_INTERVAL=16384` before startup to
publish additional recurrent and convolution states at absolute token positions.
Choose a positive interval divisible by both the prefill save alignment and the
compact checkpoint stride. The normal checkpoint takes priority. If a chunk
has no normal checkpoint, it tries only the deepest interval boundary within
the chunk; an unsafe multimodal boundary or unsupported offset is skipped.
Inputs with raw embeddings are ineligible.

Each intermediate PUT contains only state. A consumer can resume there once it
can also match the ordinary attention KV through that boundary, including any
MTP lookahead. These writes do not publish local trie checkpoints. Each rank
admits at most two intermediate writes in flight. An intermediate save leaves
one Store credit and, when allocating a new unit, one free optional state unit
for ordinary work. Capacity or an unsafe boundary can still prevent a save.

The default interval is `0`. Restart with `0` to stop producing intermediate
states. Compatible entries already in Store remain available for lookup.
Use a distinct Store `cache_prefix` for incompatible model, draft or adapter
weights, and separate namespaces when comparing cold-cache runs.

To bound intermediate states per conversation in a single-node `kv_both` service:

```bash
export LMDEPLOY_STORE_PREFILL_CHECKPOINT_INTERVAL=4096
export LMDEPLOY_STORE_PREFILL_CHECKPOINT_KEEP=2
```

The interval is in tokens. A positive keep count selects the last **N** positive absolute grid points **strictly before**
the safe prefill end, plus the end itself. For an aligned end of 103,040, the example selects 98,304, 102,400 and
103,040. An interval of 8,192 selects 90,112, 98,304 and 103,040. These are candidate positions: chunk boundaries,
existing hits, input safety and transfer capacity determine which snapshots are actually written. The keep count
defaults to `0`, which preserves the fixed-grid policy when an interval is configured. An interval of `0` disables
intermediate publication and rolling ownership.

Supply a stable `X-Correlation-ID` across the chat requests in one conversation (or use
`GenerationConfig.rolling_conversation` in Python). On successful completion, the new turn replaces the conversation's
previous claims. Other conversations, pending reads/writes and ordinary decode snapshots can keep a state alive.
Without a conversation ID, the Store manages the lifetime of the published states. The cap applies to prefill claims
per conversation; multiple requests in flight can hold additional temporary claims. Local HBM checkpoint policy and
the existing decode options are independent.

The service automatically creates a private SQLite registry on the local temporary filesystem and shares it among its
ranks. Rolling state keys belong to this launch. Independently launched services and restarts have separate rolling
state namespaces. Attention KV retains its existing namespace. All ranks participating in rolling ownership must share
the launch's temporary directory.

## GLM-5.3-Flash

GLM-5.3-Flash can reuse prefix caches with ordinary autoregressive decoding or
[`deepseek_mtp`](./spec_decoding.md#deepseek-mtp).
Enable `PytorchEngineConfig.enable_prefix_caching` in either mode.
The following text-only example uses TP4; choose a TP size and cache budget that
fit your hardware. Set `speculative_config=None` to disable MTP without disabling
prefix caching.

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

### Configuration limits

- Cache blocks contain 64 tokens. If setting `num_gpu_blocks` manually, count
  these blocks rather than KPool entries.
- With MTP, keep `prefix_cache_decode_state_interval=0`. Without MTP, positive
  values must be multiples of 64.
- PD migration is not supported.

The native FP8 CUDA path also supports DP/EP serving, for example `--tp 2 --dp 2 --ep 4`. Enable text-prefill PCG with `--piecewise-cudagraph-max-tokens 512`
and `--max-prefill-token-num 512`. Startup warmup prepares these plans; skipping
warmup leaves unprepared prefills eager. Vision-bearing chunks also fall back to
eager execution. MTP draft prefill remains eager, while supported decode steps
use the ordinary CUDA graph path. These choices are independent of prefix caching.

Inspect `Response.cached_tokens` to verify actual reuse. For aggregate local
and Store hit rates, see [cache hit metrics](./metrics.md).
Changing prefill, PCG padding, batch shapes or parallel topology can change
FP8 generation trajectories; compare task accuracy and MTP acceptance as well
as cache hits rather than assuming bitwise-identical outputs or a guaranteed speedup.
