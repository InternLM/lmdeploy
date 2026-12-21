# 序列并行

在单卡显存不足以部署模型的时候，通常会以 `TP` 的方式进行部署，而这一般要求 `num_key_value_heads` 被 `TP` 整除。如果要以 `TP > num_key_value_heads` 的方式进行部署，需要创建 kv-heads 的副本，以满足整除需求。但是这样会有两个缺点：

1. 可用的 kvcache 数量减半，进而减少请求最大推理长度
2. 降低推理的最大 batch 数量，减少吞吐量。

为了解决这个问题，TurboMind 推理后端支持设置 `attn_dp_size`，避免了创建 kv-heads 的副本，但是这会引入数据的不均衡性。为了消除数据的不均衡，TurboMind 支持了序列并行，支持将 kv_cache 交错存储到不同的 cp_rank 上，例如

```
cp_rank=2, prompt_len=5, generation_len=4
kv_cache stored on cp_rank0: 0, 2, 4, 6, 8
kv_cache stored on cp_rank1: 1, 3, 5, 7
```

在序列并行模式下，`cache_block_seq_len` 仍表示每个 rank 的一个 k/v cache block 实际存放的 token 数。调度器中对应的逻辑块覆盖 `cache_block_seq_len * cp` 个全局 token。因此每个 rank 上 k/v block 的显存大小不变，而整块前缀复用和只读 cache 边界按更大的全局跨度计算。

## 使用说明

以 `Intern-S1` / `Qwen3-235B-A22B` 为例，他们的 `num_key_value_heads` 为 4，若要用 `TP=8` 的方式部署，并避免 kv_cache 的拷贝，可以用如下的方式部署

```
lmdeploy serve api_server internlm/Intern-S1 --tp 8 --cp 2

lmdeploy serve api_server Qwen/Qwen3-235B-A22B --tp 8 --cp 2
```

## 解码上下文并行（PyTorch）

解码上下文并行（Decode Context Parallelism，DCP）在一个注意力副本内，沿序列长度维度切分同一条请求的 KV 缓存。`dcp` 指定**每个 DCP 组使用的 GPU 数**。默认值 `dcp=1` 表示关闭 DCP。

PyTorch 后端使用 `--dcp`，支持基于 FlashMLA 的稠密 MLA、稀疏 DSA，以及具有 KV 头副本的 GQA。对原本重复存储的 KV 缓存进行分片，可以提高有效缓存容量。

```bash
lmdeploy serve api_server <mla-model> --backend pytorch --tp 4 --dcp 2

# 这两个 Qwen3 模型有 4 个 KV heads；TP8 时每个 KV head 有两个副本。
lmdeploy serve api_server Qwen/Qwen3-30B-A3B --backend pytorch --tp 8 --dcp 2
lmdeploy serve api_server Qwen/Qwen3-235B-A22B --backend pytorch --tp 8 --dcp 2

# DCP 组位于每个 DP 副本的 attention TP 组内部（此例 attn_tp=4）。
lmdeploy serve api_server <mla-moe-model> --backend pytorch --tp 8 --dp 2 --ep 8 --dcp 4
```

Python 接口可设置 `PytorchEngineConfig(tp=4, dcp=2)`。

### DCP 组与注意力副本

每个注意力副本使用 `attn_tp` 张 GPU。开启 DCP 时，这些 GPU 被划分为 `attn_tp / dcp` 个组，因此 `dcp` 必须整除 `attn_tp`。DCP 使用副本已有的 GPU，部署所需的 GPU 总数保持不变。

例如，`tp=8, dp=2, ep=8, dcp=2` 使用 8 张 GPU。每个注意力副本使用 4 张 GPU，在副本内部划分为两个 DCP 组。

| 注意力副本 | 副本使用的 GPU | DCP 分组             |
| ---------- | -------------- | -------------------- |
| 副本 0     | GPU 0、1、2、3 | `[0, 1]` 和 `[2, 3]` |
| 副本 1     | GPU 4、5、6、7 | `[4, 5]` 和 `[6, 7]` |

### GQA 的 KV 头复制要求

对于分组查询注意力（GQA），多个查询头共享一个 KV 头。使用 DCP 时，同一组内的 GPU 必须对应**同一个逻辑 KV 头**，组内各 GPU 分别保存这个头在不同 token 位置上的键和值。

设 `R` 为同一个 KV 头在一个注意力副本内的复制倍数。对于满足基本头数整除要求的模型，当 `attn_tp` 大于原始 KV 头数时，`R = attn_tp / 原始 KV 头数`。当 `attn_tp` 小于或等于原始 KV 头数时，`R = 1`。GQA 要求 `dcp` 同时整除 `attn_tp` 和 `R`。

以上表中的副本 0 为例，假设模型有 2 个 KV 头。注意力层采用四路张量并行时，GPU 0、1 负责 KV 头 0，GPU 2、3 负责 KV 头 1，每个 KV 头的复制倍数为 2。

- **`dcp=2` 满足要求。** `[0, 1]` 组切分 KV 头 0 的缓存，`[2, 3]` 组切分 KV 头 1 的缓存。
- **`dcp=4` 不满足要求。** 四张 GPU 对应两个不同的 KV 头。每个 KV 头只有两个副本，无法组成四卡 DCP 组。

Qwen3-235B-A22B 有 4 个 KV 头。配置 `--tp 8 --dp 2` 时，`attn_tp=4`，每个 KV 头只有一份，因此应使用 `dcp=1`。

### 支持范围与限制

- Hy3 和 Qwen2-MoE 的 MoE 层将路由专家和共享专家的输出相加后一起归约。启用 DCP 时，这些层要求注意力与路由专家的 TP 度相同，以免重复累加路由专家输出。
- MLA 要求 NVIDIA Hopper/SM90、FlashMLA 和 BF16 激活。Sparse DSA 还需要兼容的 DeepGEMM、TileLang top-k 算子（top-k 为 512 或 2048）。
- GQA decode 使用 Triton；prefill 在可用时使用 FlashAttention-3，否则使用 Triton。支持 BF16/FP16 激活、未量化或 per-tensor FP8 KV cache（`--quant-policy fp8` / `fp8_e5m2`）。不支持 INT8、INT4、TurboQuant、ALiBi 和 attention sinks。
- 同时使用 `dp > 1` 和 `dcp > 1` 时，若模型将 MoE 层的输入拆成两个子批，请关闭 `--enable-microbatch`。DeepSeek V2/V3、V3.2、GLM-4.7-Flash 和 Kimi-K2 语言模型均使用这条路径。每个子批使用本批请求的页表行和全局 KV 长度。各 DCP rank 仍沿用整批请求的本地 KV 长度。采用 `GlmMoeDsaModel` 的模型用整批完成一次前向计算，共享 top-k 索引。
- 兼容的 MLA 模型支持 prefix caching 和 `deepseek_mtp`，包括 DeepSeek V3/V3.1、DeepSeek V3.2 和 GLM DSA。Sparse MLA 也支持 FP8 KV cache。
- GLM-5.3-Flash 将每 4 个 token 组成一个 KPool，并把该池的索引和 MLA KV 放在同一个 DCP rank 上。以 TP8、DCP2 为例，每组的一个 rank 保存 token 0–3、8–11 等，另一个保存 4–7、12–15 等。各 rank 对本地已满的池打分。按官方模型配置，每个 query 在组内最多选出 512 个已满的池（2,048 个 token），并关注末尾尚未成池的 token。KDA 层沿用原有的循环状态。模型自动选择这一布局。
  使用 `--quant-policy fp8` 时，DCP 稀疏 prefill 直接使用当前块的 BF16 KV，仅从缓存反量化历史前缀。稠密 prefill 或关闭 DCP 时，当前块和历史前缀的 KV 都从 FP8 缓存读取。
  GLM-5.3-Flash 开启 DCP 后不支持在 `kv_b_proj` 上使用 LoRA。使用本地前缀缓存时，解码阶段的状态只能在 `64 × dcp` 个 token 的整数倍处保存。开启 `prefix_cache_decode_save_first` 时，`prefill_save_alignment` 必须满足这一要求。非零的 `prefix_cache_decode_state_interval` 也必须满足这一要求。
- GQA prefill 保持本地 Q heads，按有界分块收集 cached K/V；decode 收集 Q，按 softmax 归一化因子合并各上下文分片的输出。
- 不支持滑窗、MemDecode、PD 分离、外部 KV-cache connector 和 TileLang attention backend。GQA 的滑窗检查逐层执行，覆盖 Gemma 3 这类局部/全局 attention 混合模型。非因果 GQA 和 SDAR/dLLM block-sparse attention（`dllm_block_length > 1`）也会被拒绝。
- DFlash 和 DSpark 的草稿模型在写入 KV cache 和执行非因果 block attention 时要求 `dcp=1`。Llama EAGLE3 的草稿模型未分片，与 DCP 目标模型共用页表时也要求 `dcp=1`。共享兼容缓存布局的投机解码方法（如 `deepseek_mtp`）仍可使用 DCP。

### 通信策略与兼容性

`--communication-backend nccl` 为默认值；未显式设置已有优化环境变量时使用原生 collective。`auto` 启用符合条件的 symmetric-memory gather 和 TP all-reduce，不满足输入或拓扑条件时回退到原生通信。

原有 `LMDEPLOY_ENABLE_FLASHINFER_ALLREDUCE`、`LMDEPLOY_ENABLE_SYMM_MEM_ALLREDUCE`、`LMDEPLOY_ENABLE_SYMM_MEM_LMHEAD` 保留各自的 TP/LM-head 作用范围。显式开启 FlashInfer 时，它优先于 `auto` 的 TP all-reduce 选择，并保留 DeepSeek V3.2 的 all-reduce + residual + RMSNorm 分派。两个原有 all-reduce 开关不能同时开启；这些 TP 开关不会开启 DCP gather 优化。

`LMDEPLOY_SYMM_MEM_LMHEAD_MAX_MB` 继续限制每个 rank 的 LM-head gather workspace，包括 `auto` 模式；默认 64 MiB、最小 1 MiB，不影响 DCP query/prefix workspace。组内各 rank 的通信配置必须一致。

### GQA FP8 prefill 精度语义

DCP prefill 使用当前块未量化的 K/V，并与从 FP8 cache 反量化的 prefix K/V 合并；decode 的全部 K/V 来自 cache。这延续 MLA DCP 的策略，但与普通 GQA prefill 从 cache 读取全部 K/V 的方式不同。因此开启 DCP、改变分块边界或复用 prefix 都可能改变哪些 token 经历 FP8 舍入，不保证逐位一致；这种差异本身不能归因于通信错误。

`tests/pytorch/test_dcp_gqa_reference.py` 覆盖 BF16、E4M3、E5M2 下的完整/分块 prefill、prefix cache 页复用、单/多 token decode。测试独立检查 cache 分片，并分别比较使用相同 K/V 精度的 FP32 attention reference 和非 DCP GQA 路径。对于测试中固定的有界输入，reference 的容差为 `rtol=atol=0.02`；非 DCP 和分块边界比较的容差分别为 0.02（BF16）、0.04（E4M3）、0.08（E5M2）。这些是该测试样例的回归阈值，不是模型精度保证。
