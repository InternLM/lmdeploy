# 批次不变性（BI）

> **实验性功能。** BI 默认关闭，下表列出本版本已验证的模型和权重格式。

在下列已验证配置中，同一请求独跑、混批或换序时，同一位置的原始 logits 逐位一致。前提是权重、精度、硬件、并行拓扑、token 历史和计算阶段不变。BI 不对齐 prefill 与 decode，也不要求开启和关闭 BI 时的数值相同。

| 模型            | 权重格式                          |
| --------------- | --------------------------------- |
| Qwen3.5-35B-A3B | BF16、官方 FP8、在线 MoE-only FP8 |
| GLM-5.3 Flash   | BF16、官方 FP8                    |

适用于 NVIDIA Hopper 上的 PyTorch 引擎。BI 通过固定各 token 的归约顺序等方式避免批次变化引入舍入差异，见 [KDA、GDN 和 DSA 实现笔记](batch_invariant_design.md)。

BI 与 MTP 同时开启时，请保持 ReplaySSM 关闭。暂不支持三者同时启用。

## 安装并启动

Linux CUDA 默认安装已包含路由器所需的 `flashinfer-python`，不需要 BI 专用安装选项。Qwen 的非 MLA 注意力另需与 worker 的 PyTorch/CUDA ABI 匹配的 `flash-attn-3`；可使用本版本 LMDeploy CUDA 镜像构建流程准备的 wheel。

GLM 官方 FP8 target 默认使用稀疏 FlashMLA 和 DeepGEMM，不因 Qwen 使用 FlashInfer top-k 就要求相同路由依赖。使用 DeepEP 时还需 DeepEP 和 NVSHMEM；草稿模型按自身后端检查。以下示例使用已安装 Ray 的四卡 worker 和原生 BF16 Qwen：

```bash
lmdeploy serve api_server /path/to/Qwen3.5-35B-A3B --backend pytorch --tp 4 \
  --distributed-executor-backend ray --enable-batch-invariant
```

Python 使用 `PytorchEngineConfig(enable_batch_invariant=True)`。Qwen 在线 MoE-only FP8 使用 TP4，另设 `LMDEPLOY_FP8_MOE_ONLY=1`、`model_format='fp8'` 和 `fp32_lm_head=True`。

### GLM-5.3 Flash FP8：MegaMoE

在单机、GPU 彼此可直接访问的 SM90 环境中，安装支持 SM90 的 `deep_gemm_mega`，并为 JIT 提供 NVCC 12.9 或更新版本。EP 为 4 或 8 时，注意力 TP 等于 EP / DP，路由专家不做 TP 切分。例如，四卡可以使用 DP2、TP2、EP4：

```bash
lmdeploy serve api_server /path/to/GLM-5.3-Flash --backend pytorch --tp 2 --dp 2 --ep 4 \
  --distributed-executor-backend ray --moe-backend deepgemm_mega_moe --enable-batch-invariant
```

BI 下，主模型的路由层共用固定容量的 workspace 和固定的分块参数。共享专家与路由专家按固定槽位顺序累加。若某个 rank 的 prefill 超出容量，整组报错，不会因其他请求而切换到 DeepEP。不同 MoE 后端之间不保证逐位一致。

## 重放与配置

- 随机生成还需固定每个请求的 seed 和采样参数；单输出 API 的自动 seed 见 [API 指南](../llm/api_server.md#lmdeploy_auto_seed)。随机采样可能增加峰值显存，请按目标 batch 和 MTP 深度实测。
- 从上面的启动配置开始，保留默认的非量化 KV cache；需要跨请求复用前缀时，可开启[本地前缀缓存](prefix_caching.md)。
- 在独立进程中对照 BI ON/OFF。如果应用先于引擎初始化 CUDA，在进程启动前设置 `CUBLAS_WORKSPACE_CONFIG=:16:8` 和 `CUBLASLT_WORKSPACE_SIZE=1`。

## 驱逐时的 CPU 快照

BI 默认允许每个 worker 使用最多 4 GiB 的快照预算。启动前可将 `LMDEPLOY_BI_SNAPSHOT_MAX_BYTES` 设为非负整数字节数。预算只计张量数据，不计内存分配器开销。请求完成后，如果保留会话，快照可能一直保留到会话恢复或结束。

如果快照会超出预算，调度器会告警并将数据保留在 GPU 上，避免重算。没有可释放的块时，新请求可能等待。可结束闲置会话以释放快照，或在下次启动时调高预算。

当剩余快照预算不足以覆盖同时运行的请求时，调度器会估算请求生成至各自长度上限所需的 KV 空间，必要时推迟新请求准入。如果预算拒绝驱逐后，等待中的请求互相占用所需的 GPU 块，且没有可运行的请求或在途释放，调度器会在停滞检查时明确报错并结束一个阻塞会话，释放资源。
