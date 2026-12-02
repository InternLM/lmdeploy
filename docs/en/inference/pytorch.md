# Architecture of lmdeploy.pytorch

`lmdeploy.pytorch` is an inference engine in LMDeploy that offers a developer-friendly framework to users interested in deploying their own models and developing new features.

## Parallel configuration for the PyTorch engine

### Tensor, data, and expert parallelism

The LMDeploy PyTorch engine supports tensor parallelism (TP), data parallelism (DP), and expert parallelism (EP). The corresponding parameters are `tp`, `dp`, and `ep`. All three default to `1`.

- **Tensor parallelism (TP)** shards a layer’s weight tensors across GPUs. The GPUs compute their respective shards and combine the results. The `tp` parameter sets the maximum TP size for any layer. Each layer’s TP size must divide `tp`. Setting `tp=1` disables tensor parallelism.
- **Data parallelism (DP)** distributes different inputs across replicas that use the same weights. In the LMDeploy PyTorch engine, `dp` sets the number of attention replicas. Each replica serves its assigned requests and can use either a single GPU or multiple GPUs with tensor parallelism.
- **Expert parallelism (EP)** distributes the routed experts of a mixture-of-experts (MoE) model across GPUs. The `ep` parameter sets the number of GPUs in the expert parallel group. Setting `ep=1` disables expert parallelism. With `ep>1`, each GPU hosts a subset of the experts and stores the complete weights of each expert assigned to it.

### GPU count and attention TP size

The examples assume one model worker per GPU, so `world_size` equals the total GPU count. Under these configuration rules, the GPUs are divided evenly among the `dp` attention replicas. The number of GPUs in each replica is the attention TP size, `attn_tp`.

| Configuration        | Total GPUs (`world_size`) | GPUs per attention replica (`attn_tp`) |
| -------------------- | ------------------------: | -------------------------------------: |
| EP disabled (`ep=1`) |                      `tp` |                              `tp / dp` |
| EP enabled (`ep>1`)  |                      `ep` |                              `ep / dp` |

The total GPU count must be divisible by both `tp` and `dp`. With EP enabled, `attn_tp × dp = ep`.

### Per-layer tensor parallelism

Use the following `PytorchEngineConfig` fields to configure tensor parallelism for attention layers, dense feed-forward layers, and routed experts.

| Parameter      | Description                                                                                                                                                                                                   |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `attn_tp_size` | TP size of each attention replica. Defaults to `world_size / dp`. An explicit value must match this size.                                                                                                     |
| `mlp_tp_size`  | TP size of dense feed-forward layers (MLPs). Defaults to `tp`.                                                                                                                                                |
| `moe_tp_size`  | TP size **within a single routed expert**. With EP disabled, it defaults to `tp` independently of `mlp_tp_size`. With EP enabled, each expert’s weights reside on a single GPU, so `moe_tp_size` must be `1`. |

With `dp>1`, the dense MLP and expert TP sizes must each divide `tp`. Each must also be either `1` or a multiple of `attn_tp`. With `dp=1`, layers use their default TP sizes. Any explicit values must match those defaults.

To shard the KV cache within an attention replica, see [DCP groups within an attention replica](../advance/context_parallel.md#dcp-groups-within-an-attention-replica).

`dp=2, ep=8` requires `attn_tp=4`, so this configuration is unsupported when `tp` is omitted or set to `1`.

## Design

![pytorch arch](../_static/image/lmdeploy_pytorch_arch.png)

## API

`lmdeploy.pytorch` shares service interfaces with `Turbomind`, and the inference service is implemented by `Engine` and `EngineInstance`.

`EngineInstance` acts as the sender of inference requests, encapsulating and sending requests to the `Engine` to achieve streaming inference. The inference interface of `EngineInstance` is thread-safe, allowing instances in different threads to initiate requests simultaneously. The `Engine` will automatically perform batch processing based on the current system resources.

Engine is the request receiver and executor. It contain modules:

- `ModelAgent` serves as a wrapper for the model, handling tasks such as loading model/adapters, managing the cache, and implementing tensor parallelism.
- The `Scheduler` functions as the sequence manager, determining the sequences and adapters to participate in the current step, and subsequently allocating resources for them.
- `RequestManager` is tasked with sending and receiving requests. acting as the bridge between the `Engine` and `EngineInstance`.

## Engine

The Engine responses to requests in a sub-thread, following this looping sequence:

1. Get new requests through `RequestManager`. These requests are cached for now.
2. The `Scheduler` performs scheduling, deciding which cached requests should be processed and allocating resources for them.
3. `ModelAgent` swaps the caches according to the information provided by the Scheduler, then performs inference with the patched model.
4. The `Scheduler` updates the status of requests based to the inference results from `ModelAgent`.
5. `RequestManager` responds to the sender (`EngineInstance`), and the process return to step 1.

Now, Let's delve deeper into the modules that participate in these steps.

### Scheduler

In LLM inference, caching history key and value states is a common practice to prevent redundant computation. However, as history lengths vary in a batch of sequences, we need to pad the caches to enable batching inference. Unfortunately, this padding can lead to significant memory wastage, limiting the transformer's performance.

[vLLM](https://docs.vllm.ai) employs a paging-based strategy, allocating caches in page blocks to minimize extra memory usage. Our Scheduler module in the Engine shares a similar design, allocating resources based on sequence length in blocks and evicting unused blocks to support larger batching and longer session lengths.

Additionally, we support [S-LoRA](https://github.com/S-LoRA/S-LoRA), which enables the use of multiple LoRA adapters on limited memory.

### ModelAgent

`lmdeploy.pytorch` supports Tensor Parallelism, which leads to complex model initialization, cache allocation, and weight partitioning. ModelAgent is designed to abstract these complexities, allowing the Engine to focus solely on maintaining the pipeline.

ModelAgent consists of two components:

1. \`**patched_model**: : This is the transformer model after patching. In comparison to the original model, the patched model incorporates additional features such as Tensor Parallelism, quantization, and high-performance kernels.
2. **cache_engine**: This component manages the caches. It receives commands from the Scheduler and performs host-device page swaps. Only GPU blocks are utilized for caching key/value pairs and adapters.

## Features

`lmdeploy.pytorch` supports new features including:

- **Continuous Batching**: As the sequence length in a batch may vary, padding is often necessary for batching inference. However, large padding can lead to additional memory usage and unnecessary computation. To address this, we employ continuous batching, where all sequences are concatenated into a single long sequence to avoid padding.

- **Tensor Parallelism**: The GPU memory usage of LLM might exceed the capacity of a single GPU. Tensor parallelism is utilized to accommodate such models on multiple devices. Each device handles parts of the model simultaneously, and the results are gathered to ensure correctness.

- **S-LoRA**: LoRA adapters can be used to train LLM on devices with limited memory. While it's common practice to merge adapters into the model weights before deployment, loading multiple adapters in this way can consume a significant amount of memory. We support S-LoRA, where adapters are paged and swapped in when necessary. Special kernels are developed to support inference with unmerged adapters, enabling the loading of various adapters efficiently.

- **Quantization**: Model quantization involves performing computations with low precision. `lmdeploy.pytorch` supports w8a8 quantization. For more details, refer to [w8a8](../quantization/w8a8.md).

### Fused mHC decode on Hopper

Set `LMDEPLOY_FUSED_MHC_DECODE=1` before starting the PyTorch engine to fuse adjacent mHC Post and Pre operations. GLM-5.3-Flash and DeepSeek-V4 (Flash and Pro) use this opt-in path for BF16 decode batches of 1–32 tokens per rank on SM90. The kernel supports four residual streams and hidden sizes of 4096 or 7168. It keeps BF16 rounding at the residual and RMSNorm boundaries. FP32 reductions may differ from the default implementation. Prefill and deterministic mode use the existing path.
