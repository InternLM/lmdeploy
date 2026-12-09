# 批次不变性（Batch Invariant，BI）

同一个请求 A，单独推理和与长短不同的请求 B 一起推理，在 A 的同一逻辑位置上应得到相同的原始 logits。这是**普通 BI** 的目标。它不要求 BI ON 与 OFF 的数值相同，也不要求把同一段历史从 decode 改用 prefill 计算后仍然相同。普通 BI 默认关闭，通过 `enable_batch_invariant=True` 开启。比较时应固定模型权重、精度、并行拓扑、输入 token 和逻辑位置；BI 不是跨硬件、跨精度或跨拓扑的可复现承诺。

## 技术原理

浮点加法不满足结合律。加入请求 B 后，即使 A 的输入没变，矩阵形状也可能变化，进而改变沿哪个维度切分、部分和相加的次序，或 MoE 专家的输出如何合并。微小差异可能在两个候选 token 接近时改变生成结果。固定随机种子并不能修复这种采样前的差异。

- **线性层、注意力与 MoE。** BI 在 CUDA 初始化前设置 cuBLAS 工作区，关闭 TF32 和部分低精度归约捷径；在支持的算子上固定切分或归约方式。例如 FA3 decode 固定为一个 split，通用 DSA 短 prefill 仍生成显式 top-k 索引，不因同批最长请求改变而在 dense 与 sparse 路径间切换。BI 使用默认 MoE 后端，不把可选 MegaMoE 或 FlashInfer sparse MLA 视为等价替代。
- **GLM 短 prefill。** 如果 KPool 的候选能容纳全部可见 token，索引每行先列出有效位置，最后才是无效填充。支持逐行长度的 Hopper FlashMLA 只跳过末尾填充，仍按原顺序计算同一个 sparse attention；不支持该接口时继续使用完整宽度。
- **采样。** BI 的候选排序在分数相同时按词表顺序打破平局。验收先比较采样前的 logits；要比较生成序列，建议先用 greedy。随机采样还需固定每个请求的 seed 和采样参数，不应把不同草稿策略的随机轨迹当作 BI 的判据。
- **多轮与缓存。** 在 GLM-5.3 Flash 上，普通 BI 保留历史 token 原先由 prompt 还是 decode 算出。相邻两轮都是 prefill 时，也保留上一轮的分块结束位置：前 32 行与后 16 行分开扫描，不等价于一次扫描 48 行。状态被驱逐后，按原区间和轮界重算。若冷历史超过一次 forward 的容量，中间切点也要落在原 prompt 的 64-token 网格上：例如某轮从位置 32 开始，容量为 512 时，从零重放的第一段可在 480（32 + 7×64）处结束，而不是在 512 截断。[前缀缓存](prefix_caching.md)不能仅凭 token 相同就复用算术来源不符的状态。这正是普通 BI 不必把所有 prompt 都改成逐 token 递推的原因。

## API 服务未传 seed 时如何重放随机采样

启动时设置 `LMDEPLOY_AUTO_SEED=1`，API 服务会对未显式传 `seed` 的非 greedy 请求，从模板处理后、本次输入的完整 token ID 派生一个固定 seed。默认关闭；显式 seed（包括 0）始终优先，独立 Python pipeline 不读取该变量。

```bash
LMDEPLOY_AUTO_SEED=1 lmdeploy serve api_server "$MODEL" --backend pytorch --enable-batch-invariant
```

去掉 `--enable-batch-invariant` 仍能得到相同 seed，但不保证换批后输出相同；只开 BI 不会固定未传的 seed。要重放输出，还应保持模型、模板、采样参数和执行配置相同。Chat 请求指定 `n>1` 时，自动模式为第 `i` 个候选分配 `(prompt 基准 seed + i) mod 2³²`（从 0 开始），第一个与 `n=1` 相同。不同 seed 不保证文本一定不同。重复提交同一 prompt 的 `n=1` 请求不会自动换 seed；要做多个不同 rollout，请显式传不同 seed。单题重放请保存请求和有效 seed，不要把进程的随机种子当成请求 seed。派生值只有 32 位，不能用来去重或标识媒体内容。

[API 服务指南](../llm/api_server.md#lmdeploy_auto_seed)提供了不传 seed 请求多个候选的完整示例。

## 支持模型与边界

下表为普通 BI 的交付范围。**已验证**指有相应模型和拓扑的实模输出对照；**未验证**表示代码允许，但没有以该配置签收；**不支持**表示准入拒绝。MTP 后的数字是草稿深度。

| 模型与权重                                                       | TP4（DP1/EP1）                     | DP4/EP4（TP1）   | DP8/EP8（TP1） |
| ---------------------------------------------------------------- | ---------------------------------- | ---------------- | -------------- |
| Qwen3.5-35B-A3B，原生 BF16                                       | 已验证：AR、MTP3（原生 BF16 head） | 不支持           | 不支持         |
| Qwen3.5-35B-A3B，原生 BF16 在线 MoE-only FP8，FP32 head          | 已验证：AR、MTP3                   | 不支持           | 不支持         |
| GLM-5.3 Flash，45 层，官方 blocked FP8                           | 已验证：AR、MTP1/2/3/5             | 已验证：AR、MTP5 | 未验证         |
| GLM-5.3 Flash，45 层，原生 BF16                                  | 未验证                             | 未验证           | 未验证         |
| GLM-5.3 Flash，45 层，BF16 在线 MoE-only FP8                     | 未验证                             | 未验证           | 未验证         |
| GLM-5.3-Flash-25B，5 主层裁剪，BF16 在线 MoE-only FP8，FP32 head | 已验证：AR、MTP5                   | 未验证           | 未验证         |

公共前提：PyTorch/CUDA Hopper；EP 两列的 attention/dense TP 均为 1，不启用 microbatch 或 EPLB。表格不是 prefix 开关、吞吐或跨阶段算术的全组合证明。Qwen 在线组和 GLM 25B 在线组的独跑/混批/乱序对照使用 prefix OFF；不能用 5 层裁剪模型替代 45 层整模。Qwen 在线组可用[四卡实模回归](../../../tests/pytorch/models/test_qwen35_online_fp8_bi.py)复验；准入及负例见[配置测试](../../../tests/pytorch/test_batch_invariant.py)。GLM 官方 FP8 的独立质量对照使用 MTP5、每组 1319 题；在普通 BI 提交 `e8556cd76` 的 TP4 和 DP4/EP4 上，普通 BI ON 分别为 1285、1282 题答对。GSM8K 分数不是 logits 位级证据。表中 GLM DP4/EP4 的 AR 与 MTP5 批次换序位级对照来自 rebase 前的普通 BI 快照；并非当前提交的逐位复验。

**本次普通 BI 怎么验的：** 同一个 5-token 请求 A 单独运行，再和 64-token 的 B 分别以 `[A,B]`、`[B,A]` 同批 prefill；另比较 A 单独与同批实际生成时的 5 行（末个 prompt 位置 + 4 步 decode）。三组比较中，Qwen 每组 1,241,600 个、GLM 每组 774,400 个 FP32 logits 均逐位相同。两模型关闭 BI 后，同一用例的 greedy token 仍相同，但原始 logits 都出现位差；只比文本会漏掉这个区别。本例不覆盖 MTP、DP/EP 或 prefix cache ON。

量化**模型权重**要求动态 E4M3 FP8、128×128 权重块、浮点 scale 和 BF16 激活；仅放行 GLM-5.3 Flash 或表中 Qwen 在线 MoE-only 配置；这不包含量化 **KV cache**。BI 不支持量化 KV、microbatch、EPLB 或 DCP > 1。EP 只允许匹配的 DP4/EP4 或 DP8/EP8，attention/dense TP 为 1；未量化 EP 另要求 GLM-5.3 BF16。普通 TP4 的验证不能代替这些拓扑的验收。

## 使用说明

要使用 Qwen 的 **在线 MoE-only FP8**，从原生 BF16 checkpoint 启动，在启动进程前设置 `LMDEPLOY_FP8_MOE_ONLY=1`，给下方 TP4 的 Python 配置增加 `model_format='fp8'`（CLI：`--model-format fp8`），保留 `fp32_lm_head=True`。只有 routed experts 转为 FP8；attention 与 shared expert 保留 BF16。不设置该环境变量的全量在线 FP8 不在本模式内。

以下 Python 和 CLI 为同一套**普通 BI** 配置：选择 Qwen3.5-35B-A3B 原生 BF16，或 GLM-5.3 Flash 官方 FP8，使用 4 张 Hopper 卡。`fp32_lm_head` 用于与示例的 FP32 输出头配置一致，不是 BI 的开关。

```python
from lmdeploy import GenerationConfig, PytorchEngineConfig, pipeline

model = "/path/to/Qwen3.5-35B-A3B"  # 原生 BF16
# model = "/path/to/GLM-5.3-Flash"  # 官方 blocked FP8，使用相同的普通 BI 开关
config = PytorchEngineConfig(
    tp=4, distributed_executor_backend="ray",
    enable_batch_invariant=True,
    hf_overrides={"fp32_lm_head": True},
)
with pipeline(model, backend_config=config) as pipe:
    print(pipe("1 + 1 等于多少？", gen_config=GenerationConfig(top_k=1, max_new_tokens=16)))
```

```bash
MODEL=/path/to/Qwen3.5-35B-A3B  # 或 /path/to/GLM-5.3-Flash
lmdeploy serve api_server "$MODEL" \
  --backend pytorch --tp 4 --distributed-executor-backend ray \
  --enable-batch-invariant --hf-overrides '{"fp32_lm_head": true}'
```

- **切换模式：** 默认 OFF，仅由 Python 配置项或对应 CLI 参数开启。不传 CLI 参数或在 Python 显式设为 False 即为 OFF；旧的 BI 环境变量不再读取。请另起进程做 OFF 对照；不要在同一 Python 进程内轮流创建 ON/OFF CUDA 引擎。
- **启动时机：** 在干净进程中直接创建引擎即可，多模态入口会在视觉编码器前准备环境。如果应用会提前初始化 CUDA，必须在进程启动前设置 `CUBLAS_WORKSPACE_CONFIG=:16:8` 和 `CUBLASLT_WORKSPACE_SIZE=1`。上述多卡 GLM 示例使用 Ray；旧 MP executor 不支持其 compact state。
- **独立服务与缓存：** 普通 BI 不改变默认的 `preserve_cache=False`，decode 保持预取重叠。独立服务（Hybrid）的 BI 请求若显式设置 `preserve_cache=True`，引擎会在创建会话前拒绝，不会静默关闭该选项。此限制针对请求私有状态，不禁用本地 prefix cache，也不更改 PD 的缓存交接接口。
- **OpenAI 错误回包：** 上述不支持的保留请求，非流式返回 HTTP 400；流式已发送 HTTP 200 响应头，首个 SSE 数据帧为 `error.code=400`，随后是 `[DONE]`，没有成功 token。客户端须检查流内错误，不能只看 HTTP 状态。单个/多个 prompt 的 completions 和 chat/completions 遵循同一规则。
- **采样与候选：** 重复惩罚和重复 n-gram 仅看本请求真实生成的历史；真实生成过的 token 0 不是填充。AR 的下一步包含刚输出的 token；MTP 验证位置 j 还包含该窗前 j 个草稿，拒绝后的草稿不进入下一轮。Python logits processor 收到本请求真实的 prompt 和当前位置之前的输出，不含同批补齐。BI 的 top-logprobs 按分数降序、同分时按 token ID 升序；同批其他请求增加返回宽度不会改变已有候选。未请求候选的 greedy 解码不执行候选排序。
- **远端缓存：** BI目前拒绝 `MooncakeStoreConnector` 的读、写及读写角色：现有远端键没有区分计算历史，不能安全共享 KV 或循环状态。此限制不等于关闭本地前缀缓存，也不改变 BI OFF 的 Store 配置。
- **功能限制：** GLM 的 BI 路径不支持以 KPool 的 `weights_proj` 为目标的 LoRA，加载时会报错。若指定非默认 MoE 后端，BI 会记录 warning 并使用 `default`；BI OFF 保留原选择。
- **怎样验收：** 固定请求 A 的 token 历史，先单跑，再与不同长度的 B 同批，在 A 的同一逻辑位置逐位比较整行原始 logits。另用未打补丁版本的 OFF 对照候选版本的 OFF，检查默认路径有无回归。两项是不同实验；只比生成文本不能证明整行一致。
