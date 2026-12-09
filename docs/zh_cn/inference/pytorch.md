# lmdeploy.pytorch 架构

`lmdeploy.pytorch` 是 LMDeploy 提供的推理后端之一。与着重于性能的 turbomind 相比，lmdeploy.pytorch 以较小的性能开销为代价，提供了一套更容易开发与扩展的大模型推理实现。

## 设计

![pytorch arch](../_static/image/lmdeploy_pytorch_arch.png)

## API

lmdeploy.pytorch 可以与 turbomind 共享同样的服务接口，这些服务接口通过 Engine 与 EngineInstance 与 lmdeploy.pytorch 进行交互。

EngineInstance 是推理请求的发起者，它会将推理请求组织成特定格式发送给 Engine，以此实现流式推理。EngineInstance 的推理接口是线程安全的，服务发起者可以在不同线程中启动各自的 EngineInstance，Engine 回根据当前资源与推理请求自动进行 batch 化处理。

Engine 是推理请求的接收与执行者。它包含如下的组件来完成这项任务：

- ModelAgent 对象负责模型的加载、缓存管理以及 tensor parallelism 的管理。
- Scheduler 对象负责 session 的管理，sequence 与 lora adapter 所需要的资源的分配。
- RequestManager 负责请求的发送与接收，可以通过它与 EngineInstance 交互。

## Engine

为了应对异步推理请求，Engine 在启动后会维护一个线程，循环如下操作：

1. 通过 RequestManager 读取请求，对各种请求进行分类处理。
2. Scheduler 规划哪些请求可以被处理，以及它们所需的缓存和 adapters。
3. ModelAgent 根据步骤 2. 得到的信息为输入分配资源，然后使用 patch 后的模型进行推理
4. Scheduler 根据推理结果更新请求状态
5. RequestManager 将输出返回给发送者（EngineInstance），回到步骤 1.

下面我们将介绍上述步骤中用到的几个重要组件

### Scheduler

在进行大模型的推理时，通常会把 attention 的历史输入 key 和 value 缓存起来，以避免在未来的推理中进行重复计算。这种情况下如果要进行多 batch 的推理，由于不同数据的序列长度可能不同，kv 会进行大量的填充，浪费很多显存资源，也限制了模型的并发推理能力上限。

[vLLM](https://docs.vllm.ai) 提了一种 paging 策略，以 page block 为单位为 key value 分配缓存，这样就可以避免由于 padding 导致的显存浪费。 lmdeploy.pytorch 中的 Scheduler 也遵循同样的设计，根据请求的长度合理分配所需的资源，并撤出暂时不使用的资源以保证存储资源的高效利用。

lmdeploy.pytorch 还对 [S-LoRA](https://github.com/S-LoRA/S-LoRA) 的支持，S-LoRA 是一种对单模型多 adapter 的支持方案。LoRA 在推理时通常会把 adapter 融合进模型权重当中，同时使用复数个 adapter 会导致显存使用量的激增；S-LoRA 不对 adapter 进行融合，通过使用 unified paging，在推理时动态换入需要使用的 adapter，大幅降低了使用 adapter 的显存开销。Scheduler 中也实现了相关的功能，让用户可以更方便的使用自己的 adapter.

### ModelAgent

lmdeploy.pytorch 中对 Tensor Parallelism（TP）进行了支持，不同的 TP 参数对模型的构造、权重处理、分配 cache 都存在影响。ModelAgent 对这些内容进行了封装，让 Engine 不用再关心这部分细节。

ModelAgent 有两个重要组件：

1. patched_model 是更新后的 transformer 模型，更新后的模型添加了各种功能的支持，包括更高性能的子模块实现、TP、量化等等
2. cache_engine 是缓存的分配与交换模块。它接收来自 scheduler 的交换请求，执行 host-device 间显存交换，adapter 加载等工作

## 特性

- **Continuous Batching**: 由于输入序列的长度不一样，batching 通常需要对输入进行 padding，这种 padding 会导致后续运算的计算量增加、影响速度，也会使得显存的占用大幅增加。遵循许多其他成熟框架的方案，lmdeploy.pytorch 采用了 continuous batching 的方式对输入做了连续化处理，避免了多余的资源占用。

- **Tensor Parallelism**: 大模型可能会占用远超一张显卡的显存量，为了支持这样的大模型的推理，我们实现了 Tensor 并发，模型的权重会被分布在不同的设备中，每张 GPU 设备负责一部分计算，减少了单卡显存占用，也充分利用了多显卡的计算优势。

- **S-LoRA**: LoRA adapter 可以帮助我们使用有限的显存来调优大模型，S-LoRA 可以帮助我们在有限的显存中同时使用复数个 LoRA 权重，扩展模型的能力。

- **Quantization**: 量化可以帮助我们进一步减少显存占用，提高推理性能。lmdeploy.pytorch 分支中添加了 w8a8 模型量化的支持，可以阅读 [w8a8](../quantization/w8a8.md) 了解更多细节。

### Hopper 上的 mHC 融合解码

在启动 PyTorch 引擎前设置 `LMDEPLOY_FUSED_MHC_DECODE=1`，可以融合相邻子层的 mHC Post 和 Pre。该选项默认关闭。GLM-5.3-Flash 与 DeepSeek-V4（Flash 和 Pro）共用该选项，适用于 SM90 上每个 rank 有 1–32 个 token 的 BF16 解码。算子支持四路残差流，隐藏宽度为 4096 或 7168。融合实现保留残差写回和 RMSNorm 输入的 BF16 舍入，FP32 归约可能产生微小数值差异。Prefill 和确定性模式沿用原有实现。

### Hopper 上的稀疏 MLA 解码

标准 CUDA Docker 镜像预装 `flashinfer-python==0.7.4`。在 Linux CUDA 环境中使用 pip 安装时，运行 `pip install 'lmdeploy[flashinfer-mla]'` 即可安装该后端。在启动引擎前设置 `LMDEPLOY_SPARSE_MLA_BACKEND=flashinfer`，即可在 SM90 上为 BF16 潜变量 KV 缓存（512 维 latent，0 或 64 维 RoPE）选择 FlashInfer FA3 稀疏解码。默认值为 `flashmla`。Prefill、FP8 缓存和上下文并行仍沿用已有实现。FA3 在 CUDA Graph 重放中复用固定地址的调度计划，并按每行当前实际选中的 token 数限制计算。

**显存预算。** 每个 CUDA Graph 的 FA3 plan 需要 128 MiB 浮点工作区，另加调度和索引缓冲。在单张 H200 上，`max_batch_size=1024` 的 12 个默认 decode 捕获档位，单一 BF16 NoPE 配置（64 个头、2,051 列索引）的 plan 合计实测占用 **1,655.8 MiB**。额外的图变体或 draft 模型还可能各自持有 plan。创建 eager plan 的实现实例最多缓存两个条目，按 CUDA stream 隔离；缓存未命中时会先分配新 plan 再淘汰旧条目。

引擎在图预热前就已确定 KV 缓存大小。使用自动 KV 定容时可调低 `cache_max_entry_count`，或减少 `cudagraph_capture_batch_sizes` 的档位，为 plan 留出显存。
