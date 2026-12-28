# Batch invariance (BI)

> **Experimental feature.** BI is off by default. The table lists the models and weight formats validated for this revision.

In the validated configurations below, the raw logits at a given token position are bitwise identical whether a request runs alone, in a mixed batch, or in a different batch order. Keep the weights, precision, hardware, topology, token history and computation phase fixed. BI does not align prefill with decode or require BI ON and OFF to agree.

| Model           | Weight formats                          |
| --------------- | --------------------------------------- |
| Qwen3.5-35B-A3B | BF16, official FP8, online MoE-only FP8 |
| GLM-5.3 Flash   | BF16, official FP8                      |

Use the PyTorch engine on NVIDIA Hopper.

When using BI with MTP, leave ReplaySSM disabled. Enabling all three is not supported.

## Install and run

The default Linux CUDA installation includes `flashinfer-python` for routing; no BI-specific extra is needed. Qwen non-MLA attention additionally requires a `flash-attn-3` wheel matching the worker’s PyTorch and CUDA ABI. Use the wheel prepared by this revision’s LMDeploy CUDA image build.

The official GLM FP8 target uses sparse FlashMLA by default and requires DeepGEMM; it does not use Qwen's FlashInfer top-k router. DeepEP deployments additionally require DeepEP and NVSHMEM. Check draft-model dependencies separately. To serve native BF16 Qwen on four GPUs with Ray installed:

```bash
lmdeploy serve api_server /path/to/Qwen3.5-35B-A3B --backend pytorch --tp 4 \
  --distributed-executor-backend ray --enable-batch-invariant
```

In Python, use `PytorchEngineConfig(enable_batch_invariant=True)`. For Qwen online MoE-only FP8, use TP4 and set `LMDEPLOY_FP8_MOE_ONLY=1`, `model_format='fp8'` and `fp32_lm_head=True`.

### MegaMoE for GLM-5.3 Flash FP8

Use a single SM90 node with mutual GPU peer access, an SM90 build of `deep_gemm_mega`, and NVCC 12.9 or later for JIT compilation. With EP of 4 or 8, attention TP equals EP / DP. Routed experts remain unsharded. For example, run two TP pairs on four GPUs:

```bash
lmdeploy serve api_server /path/to/GLM-5.3-Flash --backend pytorch --tp 2 --dp 2 --ep 4 \
  --distributed-executor-backend ray --moe-backend deepgemm_mega_moe --enable-batch-invariant
```

With BI, the target model's routed layers use a single fixed-capacity workspace and a fixed tile hint. The kernel accumulates the shared expert first, then the routed experts in slot order. If a rank exceeds the prefill capacity, the group fails instead of switching to DeepEP. BI does not guarantee identical results across MoE backends.

## Replay and configuration

- To replay random sampling, fix the request seed and sampling parameters. See the [API guide](../llm/api_server.md#lmdeploy_auto_seed) for automatic seeds on single-output requests. Measure peak sampling memory at your intended batch size and MTP depth.
- Start with the settings above and keep the default unquantized KV cache. To reuse prefixes across requests, enable [local prefix caching](prefix_caching.md).
- Compare BI ON/OFF in separate processes. If your application initializes CUDA before the engine, set `CUBLAS_WORKSPACE_CONFIG=:16:8` and `CUBLASLT_WORKSPACE_SIZE=1` before starting the process.

## CPU snapshots during eviction

BI reserves up to 4 GiB per worker for snapshot data by default. Set `LMDEPLOY_BI_SNAPSHOT_MAX_BYTES` to a nonnegative byte count before startup. This budget covers tensor data and excludes allocator overhead. Even a finished request can retain a snapshot until its session resumes or ends.

If a snapshot would exceed the budget, the scheduler warns and keeps the data on the GPU to avoid recomputation. New requests may wait if no blocks can be freed. End idle sessions to release their snapshots or increase the budget at the next startup.

When the remaining budget may be insufficient for concurrent snapshots, the scheduler estimates KV growth up to each request's output limit and can delay admission. If eviction is denied and waiting requests hold the blocks needed for progress, the stall check ends one blocked session with an explicit error once no runnable work or pending releases remain.
