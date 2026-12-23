# Sage-NCP 9B inference with PyTorch

Use one CUDA GPU per model replica with BF16 weights and activations. This guide
uses a single H200. For installation, Python inference and serving, see the
[quick start](../../../README.md#sage-ncp-9b-inference).

## Supported checkpoints

Point LMDeploy at the original directory containing `config.json`, the tokenizer
and all weight shards. The checkpoint determines the context window.

| Checkpoint                         | `model_type`    | Positional encoding | Maximum session length |
| ---------------------------------- | --------------- | ------------------- | ---------------------: |
| `Sage-NCP-Preview-9B-Base`         | `ncp_qwen35_v3` | Standard RoPE       |                  8,192 |
| `Sage-NCP-Preview-9B-Base-Long`    | `ncp_qwen35_v4` | YaRN, factor 32     |                262,144 |
| `Sage-NCP-Preview-9B-Base-Agentic` | `ncp_qwen35_v4` | YaRN, factor 32     |                262,144 |

LMDeploy recognizes `SageNCPForCausalLM`, `NCPQwen35V3ForCausalLM` and
`NCPQwen35V4ForCausalLM`. It resolves `auto_map.AutoModelForCausalLM` first
when present and otherwise reads `architectures`. All three names use the same
`NCPForCausalLM` implementation. Keep the original `model_type` and architecture
names. The built-in mappings work without `custom_module_map` or manual registration.

The 8K Base model can omit both `rope_parameters` and `rope_scaling`.
LMDeploy uses the checkpoint's rotary base for standard RoPE. V4 requires explicit
YaRN settings with an original window of 8,192 and a factor of 32. Earlier V3
checkpoints with the same 256K YaRN settings are also supported. If both RoPE
fields are populated, they must agree. LMDeploy validates the rotary base,
64 rotary dimensions and 32 FP32 frequencies used by MLA.

## Run a checkpoint

After installation, run the [generation example](../../../examples/ncp/generate.py)
from the repository root. Replace the path with the local directory for any
checkpoint above.

```bash
python examples/ncp/generate.py /path/to/Sage-NCP-Preview-9B-Base "The solar system consists of"
```

The session window includes previous turns, new input and generated tokens.
Leave `session_len` unset to use the checkpoint limit, subject to available
cache capacity. You can request a smaller window with `PytorchEngineConfig` or
`--session-len`. A larger value fails at startup. An append that exceeds the
session limit returns `INPUT_LENGTH_ERROR` and leaves the session available
for a shorter retry.

For long prompts on an H200, install the [compact KV kernel](#hopper-scaled-flashmla)
to reduce memory use. The following example limits concurrency to one request
and sets a prefill budget of 4,096 tokens per step. The model still accepts
longer prompts in multiple steps.

```python
from lmdeploy import GenerationConfig, PytorchEngineConfig, pipeline

if __name__ == '__main__':
    model_path = '/path/to/Sage-NCP-Preview-9B-Base-Long'
    config = PytorchEngineConfig(
        dtype='bfloat16',
        max_batch_size=1,
        max_prefill_token_num=4096,
    )
    with pipeline(model_path, backend_config=config) as pipe:
        response = pipe(
            'The solar system consists of',
            gen_config=GenerationConfig(max_new_tokens=512, do_sample=False),
            do_preprocess=False,
        )
        print(response.text)
```

## Precision and weight loading

- The LM head multiplies BF16 hidden states by BF16 weights and writes FP32
  logits directly. This preserves small score differences for token selection
  and log probabilities without keeping an FP32 copy of the vocabulary weights.
- NCP stores GDN recurrent state in FP32 by default. Set
  `LMDEPLOY_FP32_MAMBA_SSM_DTYPE=0` before starting Python or the API server
  to use BF16 and save 24 MiB per state slot on this 9B model. An explicit
  value of `1` keeps FP32. The convolution history stays in BF16 in both modes.
- The optional training weight `model.concept_vq_pred_norm.weight` may be BF16
  or FP32 with shape `[4096]`. LMDeploy validates it at load time and skips it
  during inference. No checkpoint conversion is needed.
- Each full weight load rebuilds the decoder router projections and the BF16
  convolution buffers from the loaded parameters. GDN preserves the checkpoint
  precision of the convolution weights, `A_log` and `dt_bias`.

This model supports ordinary autoregressive generation with TP, EP and DCP set
to one. Quantized weights, quantized KV caches, LoRA and speculative decoding
are unsupported.

## CUDA dependencies

### FA3 on Hopper

Run the dependency installer from the repository root in your LMDeploy CUDA environment.

```bash
python -m pip install ninja
python scripts/install_ncp_dependencies.py
```

The installer reuses an existing FA3 installation. In the tested environment
(Linux x86-64, Python 3.12, PyTorch 2.10.0+cu128), it installs missing FA3 from the
[official cu128 wheel index](https://download.pytorch.org/whl/cu128/flash-attn-3/).
NCP uses FA3 for cold and chunked prefill. Zero-centered GDN output RMSNorm is
provided directly by the built-in Triton kernel without requiring Transformer
Engine. Run inference in a new process.

The script also checks the CuTe DSL Self-MUDD imports and the NCP FlashMLA
extension. It reports failures separately and leaves these optional packages
unchanged. After installing both as described below, run
`python scripts/install_ncp_dependencies.py --require-hopper-deps` to require
all three import checks to pass. These checks do not run inference.

### Hopper scaled FlashMLA

The optional Hopper kernel supports both standard RoPE and YaRN. The wheel was
built with CUDA 12.8 and PyTorch 2.10.0+cu128.
It uses its own Python and operator namespaces so the ordinary FlashMLA package can coexist.

Use the same LMDeploy checkout and revision selected for the engine. From the
checkout root, fetch this wheel with Git LFS and verify its bytes against the
pointer committed at HEAD. Reinstalling also handles a previous build with the
same distribution version. Run the engine in a new Python process after installation.

```bash
set -e
wheel=artifacts/wheels/ncp_flash_mla-1.0.0-cp310-abi3-linux_x86_64.whl
git lfs pull --include="$wheel" --exclude=""
expected=$(git show "HEAD:$wheel" | sed -n 's/^oid sha256://p')
printf '%s  %s\n' "$expected" "$wheel" | sha256sum --check
python -m pip install --no-index --no-deps --force-reinstall "./$wheel"
```

For offline installation, place the wheel for the selected revision at the same
path and start with the checksum step. The [kernel source and build instructions](../../../artifacts/ncp_flash_mla/README.md)
are part of this checkout.

With the kernel installed, text and concept attention cache the normalized 512-wide
latent, rotated 64-wide position key and 24 FP32 content scales in framework-owned
pages. Cold prefill computes expanded attention with FA3. Decode reads compact pages.
For a request with history, up to 128 new positions on its clock use native multi-query
FlashMLA. With 64-position FlashMLA tiles and at least 8,192 cached positions, this
extends to 160 new positions, or 192 for a single request with at least 32,768 cached
positions. The other appends use FA3. When the active history and new rows fit in
8,192 positions, the engine packs them by request for one right-aligned causal FA3 call.
Otherwise it packs history into tiles of at most 8,192 positions, attends to each
history tile without a mask, and combines it with causal attention on the new block
using FP32 log-sum-exp. Only compact pages persist between chunks.
Short concept pages contain 16 or 32 actual positions, and the same physical
page identifiers apply to the latent and the scales. The expanded backend remains
available without the optional package but requires substantially more KV memory.

### Self-MUDD on Hopper

To enable the Hopper BF16 Self-MUDD kernels, install CuTe DSL in the engine
environment and start a new process.

```bash
python -m pip install 'nvidia-cutlass-dsl==4.5.2' 'cuda-python==12.9.4'
```

The PyTorch backend selects these kernels for supported Self-MUDD shapes.
Cross-MUDD uses the existing fused CUDA implementation. Environments without
CuTe DSL use the built-in Self-MUDD implementation.

## Local prefix caching

Set `enable_prefix_caching=True` in `PytorchEngineConfig` to reuse prefixes
within one engine. Both 8K and 256K checkpoints support this option. A match
needs the KV pages and a state snapshot at the same text position. If the
snapshot is missing, LMDeploy computes the prefix normally. Even an exact prompt
match leaves at least one query token to compute logits.

- `prefix_cache_state_budget` reserves additional request-state slots.
- `prefill_save_alignment` controls the regular spacing of prefill snapshots.
  NCP can also save a partial prompt block.
- Set `prefix_cache_decode_state_interval` to a positive multiple of the
  scheduler block size to save checkpoints during generation.

At text position `n`, a snapshot covers `n` text KV positions and `n // 4`
concept KV positions. The receiver shares complete blocks and copies partial
blocks into private storage before the next forward pass. A checkpoint keeps
references to the producer's actual pages until eviction.

Each request has its own writable state slot. Restoring a snapshot also restores
the GDN convolution history and recurrent state, both encoder pools with
`n % 4` pending text tokens, the most recent concept and its Predictor sources.
Sleep the engine before replacing weights so it drains in-flight copies and
discards the old prefix cache.

## Operator ownership

The Encoder and Decoder track text positions. The Predictor advances once per
four text tokens. Both clocks use the checkpoint's rotary settings at their own
positions. The model uses raw concept logits for the codebooks and manages
request state through the engine's cache lifecycle.

The model calls `nn` wrappers, which construct typed `BuildSpec` operators through
the selected backend. Self-MUDD and Cross-MUDD receive explicit tensor weights.
Concept pooling and alignment use four named state views and explicit row and
slot metadata. MLP, MLA, GDN, router and concept-head projections consume the
packed rows on their respective text or concept clock. The kernels retain their output-channel
layout and normalization order. GEMM row counts follow the input and can affect
BF16 rounding when requests are batched differently.

GDN uses chunked prefill and updates the recurrent state directly for
single-token decode. Short appends can also use recurrence. Each GDN layer
keeps the three most recent convolution inputs and its recurrent state.

The model splits packed inputs into bounded phases before building GDN and
paged-attention metadata. The configured prefill budget and available memory
determine the chunk size. An isolated long prompt can use larger chunks up to
16,384 rows when the budget and memory allow.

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
