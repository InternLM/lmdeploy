# 支持的模型

以下列表分别为 LMDeploy TurboMind 引擎和 PyTorch 引擎在不同软硬件平台下支持的模型

## TurboMind CUDA 平台

|              Model               |      Size      | Type | FP16/BF16 | KV INT8 | KV INT4 | W4A16 |
| :------------------------------: | :------------: | :--: | :-------: | :-----: | :-----: | :---: |
|              Llama               |    7B - 65B    | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|              Llama2              |    7B - 70B    | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|              Llama3              |    8B, 70B     | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|             Llama3.1             |    8B, 70B     | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|     Llama3.2<sup>\[2\]</sup>     |     1B, 3B     | LLM  |    Yes    |  Yes\*  |  Yes\*  |  Yes  |
|            InternLM2             |    7B - 20B    | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|           InternLM2.5            |       7B       | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|            InternLM3             |       8B       | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|            Intern-S1             |      241B      | MLLM |    Yes    |   Yes   |   Yes   |  No   |
|          Intern-S1-mini          |      8.3B      | MLLM |    Yes    |   Yes   |   Yes   |  No   |
|          Intern-S1-Pro           |      1TB       | MLLM |    Yes    |    -    |    -    |  No   |
|     Qwen1.5<sup>\[1\]</sup>      |  1.8B - 110B   | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|      Qwen2<sup>\[2\]</sup>       |   0.5B - 72B   | LLM  |    Yes    |  Yes\*  |  Yes\*  |  Yes  |
|            Qwen2-MoE             |    57BA14B     | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|     Qwen2.5<sup>\[2\]</sup>      |   0.5B - 72B   | LLM  |    Yes    |  Yes\*  |  Yes\*  |  Yes  |
|              Qwen3               |   0.6B-235B    | LLM  |    Yes    |   Yes   |  Yes\*  |  Yes  |
|     Qwen3.5<sup>\[3\]</sup>      |   0.8B-397B    | LLM  |    Yes    |   Yes   |   No    |  Yes  |
|     Mistral<sup>\[1\]</sup>      |       7B       | LLM  |    Yes    |   Yes   |   Yes   |  No   |
|             Mixtral              |  8x7B, 8x22B   | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|           DeepSeek-V2            |   16B, 236B    | LLM  |    Yes    |   Yes   |   Yes   |  No   |
|          DeepSeek-V2.5           |      236B      | LLM  |    Yes    |   Yes   |   Yes   |  No   |
|           DeepSeek-VL            |       7B       | MLLM |    Yes    |   Yes   |   Yes   |  Yes  |
|            Code Llama            |    7B - 34B    | LLM  |    Yes    |   Yes   |   Yes   |  No   |
|                YI                |    6B - 34B    | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|          LLaVA(1.5,1.6)          |    7B - 34B    | MLLM |    Yes    |   Yes   |   Yes   |  Yes  |
|             InternVL             |  v1.1 - v1.5   | MLLM |    Yes    |   Yes   |   Yes   |  Yes  |
|            InternVL2             | 1-2B, 8B - 76B | MLLM |    Yes    |  Yes\*  |  Yes\*  |  Yes  |
| InternVL2.5(MPO)<sup>\[2\]</sup> |    1 - 78B     | MLLM |    Yes    |  Yes\*  |  Yes\*  |  Yes  |
|    InternVL3<sup>\[2\]</sup>     |    1 - 78B     | MLLM |    Yes    |  Yes\*  |  Yes\*  |  Yes  |
|   InternVL3.5<sup>\[3\]</sup>    |  1 - 241BA28B  | MLLM |    Yes    |  Yes\*  |  Yes\*  |  No   |
|             ChemVLM              |    8B - 26B    | MLLM |    Yes    |   Yes   |   Yes   |  Yes  |
|       MiniCPM-Llama3-V-2_5       |       -        | MLLM |    Yes    |   Yes   |   Yes   |  Yes  |
|          MiniCPM-V-2_6           |       -        | MLLM |    Yes    |   Yes   |   Yes   |  Yes  |
|               GLM4               |       9B       | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|          GLM-4.7-Flash           |      30B       | LLM  |    Yes    |   No    |   No    |  No   |
|            CodeGeeX4             |       9B       | LLM  |    Yes    |   Yes   |   Yes   |   -   |
|              Molmo               |    7B-D,72B    | MLLM |    Yes    |   Yes   |   Yes   |  No   |
|             gpt-oss              |    20B,120B    | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |

“-” 表示还没有验证。

```{note}
* [1] turbomind 引擎不支持 window attention。所以，对于应用了 window attention，并开启了对应的开关"use_sliding_window"的模型，比如 Mistral、Qwen1.5 等，在推理时，请选择 pytorch engine
* [2] 当模型的 head_dim 非 128 时，turbomind 不支持它的 kv cache 4/8 bit 量化和推理。比如，llama3.2-1B，qwen2-0.5B，internvl2-1B 等等
* [3] turbomind 目前暂不支持 Qwen3.5 系列的视觉编码器。
```

## PyTorchEngine CUDA 平台

|                    Model                     |      Size       | Type | FP16/BF16 | KV INT8 | KV INT4 | W8A8 | W4A16 |
| :------------------------------------------: | :-------------: | :--: | :-------: | :-----: | :-----: | :--: | :---: |
| [Intern-Decision](../llm/intern_decision.md) |  0.8B, 2B, 4B   | MLLM |   BF16    |    -    |    -    |  -   |   -   |
|                    Llama                     |    7B - 65B     | LLM  |    Yes    |   Yes   |   Yes   | Yes  |  Yes  |
|                    Llama2                    |    7B - 70B     | LLM  |    Yes    |   Yes   |   Yes   | Yes  |  Yes  |
|                    Llama3                    |     8B, 70B     | LLM  |    Yes    |   Yes   |   Yes   | Yes  |  Yes  |
|                   Llama3.1                   |     8B, 70B     | LLM  |    Yes    |   Yes   |   Yes   | Yes  |  Yes  |
|                   Llama3.2                   |     1B, 3B      | LLM  |    Yes    |   Yes   |   Yes   | Yes  |  Yes  |
|                    Llama4                    | Scout, Maverick | MLLM |    Yes    |   Yes   |   Yes   |  -   |   -   |
|                  InternLM2                   |    7B - 20B     | LLM  |    Yes    |   Yes   |   Yes   | Yes  |  Yes  |
|                 InternLM2.5                  |       7B        | LLM  |    Yes    |   Yes   |   Yes   | Yes  |  Yes  |
|                  InternLM3                   |       8B        | LLM  |    Yes    |   Yes   |   Yes   | Yes  |  Yes  |
|                  Intern-S1                   |      241B       | MLLM |    Yes    |   Yes   |   Yes   | Yes  |   -   |
|                Intern-S1-mini                |      8.3B       | MLLM |    Yes    |   Yes   |   Yes   | Yes  |   -   |
|                Intern-S1-Pro                 |       1TB       | MLLM |    Yes    |    -    |    -    |  -   |  No   |
|              Intern-S2-Preview               |  35B-A3B, 397B  | MLLM |    Yes    |   No    |   No    |  No  |  No   |
|               Intern-S2-Mobius               |       35B       | MLLM |    Yes    |   No    |   No    |  No  |  No   |
|                   ChatGLM2                   |       6B        | LLM  |    Yes    |   Yes   |   Yes   |  No  |  No   |
|                      YI                      |    6B - 34B     | LLM  |    Yes    |   Yes   |   Yes   | Yes  |  Yes  |
|                   Mistral                    |       7B        | LLM  |    Yes    |   Yes   |   Yes   | Yes  |  Yes  |
|                   Mixtral                    |   8x7B, 8x22B   | LLM  |    Yes    |   Yes   |   Yes   |  No  |  No   |
|                   QWen1.5                    |   0.5B - 110B   | LLM  |    Yes    |   Yes   |   Yes   | Yes  |  Yes  |
|                 QWen1.5-MoE                  |      A2.7B      | LLM  |    Yes    |   Yes   |   Yes   |  No  |  No   |
|                    QWen2                     |   0.5B - 72B    | LLM  |    Yes    |   Yes   |   No    | Yes  |  Yes  |
|                   Qwen2.5                    |   0.5B - 72B    | LLM  |    Yes    |   Yes   |   No    | Yes  |  Yes  |
|                    Qwen3                     |   0.6B - 235B   | LLM  |    Yes    |   Yes   |  Yes\*  |  -   |  Yes  |
|                Qwen4-35B-A3B                 |     35B-A3B     | MLLM |   BF16    |    -    |    -    | FP8  |   -   |
|                   QWen3.5                    |    0.8B-397B    | MLLM |    Yes    |   No    |   No    |  No  |  No   |
|                  Qwen3-Omni                  |     30B-A3B     | MLLM |    Yes    |   No    |   No    |  No  |  No   |
|                  QWen3-Next                  |       80B       | LLM  |    Yes    |   No    |   No    |  No  |  No   |
|                   QWen2-VL                   |     2B, 7B      | MLLM |    Yes    |   Yes   |   No    |  No  |  Yes  |
|                  QWen2.5-VL                  |    3B - 72B     | MLLM |    Yes    |   No    |   No    |  No  |  No   |
|                   QWen3-VL                   |    2B - 235B    | MLLM |    Yes    |   No    |   No    |  No  |  No   |
|                  Kimi-K2.6                   |     1T-A32B     | MLLM |    Yes    |   No    |   No    |  No  |  Yes  |
|                 DeepSeek-MoE                 |       16B       | LLM  |    Yes    |   No    |   No    |  No  |  No   |
|                 DeepSeek-V2                  |    16B, 236B    | LLM  |    Yes    |   No    |   No    |  No  |  No   |
|                DeepSeek-V2.5                 |      236B       | LLM  |    Yes    |   No    |   No    |  No  |  No   |
|                 DeepSeek-V3                  |      685B       | LLM  |    Yes    |   No    |   No    |  No  |  No   |
|                DeepSeek-V3.2                 |      685B       | LLM  |    Yes    |   No    |   No    |  No  |  No   |
|                 DeepSeek-V4                  |   284B, 1.6T    | LLM  |    Yes    |   No    |   No    |  No  |  No   |
|                     Hy3                      |    295B-A21B    | LLM  |    Yes    |   No    |   No    | Yes  |  No   |
|                 DeepSeek-VL2                 |    3B - 27B     | MLLM |    Yes    |   No    |   No    |  No  |  No   |
|                   MiniCPM3                   |       4B        | LLM  |    Yes    |   Yes   |   Yes   |  No  |  No   |
|                MiniCPM-V-2_6                 |       8B        | LLM  |    Yes    |   No    |   No    |  No  |  Yes  |
|                    Gemma                     |      2B-7B      | LLM  |    Yes    |   Yes   |   Yes   |  No  |  No   |
|                  Phi-3-mini                  |      3.8B       | LLM  |    Yes    |   Yes   |   Yes   | Yes  |  Yes  |
|                 Phi-3-vision                 |      4.2B       | MLLM |    Yes    |   Yes   |   Yes   |  -   |   -   |
|                  Phi-4-mini                  |      3.8B       | LLM  |    Yes    |   Yes   |   Yes   | Yes  |  Yes  |
|                 CogVLM-Chat                  |       17B       | MLLM |    Yes    |   Yes   |   Yes   |  -   |   -   |
|                 CogVLM2-Chat                 |       19B       | MLLM |    Yes    |   Yes   |   Yes   |  -   |   -   |
|        LLaVA(1.5,1.6)<sup>\[1\]</sup>        |     7B-34B      | MLLM |    No     |   No    |   No    |  No  |  No   |
|                InternVL(v1.5)                |     2B-26B      | MLLM |    Yes    |   Yes   |   Yes   |  No  |  Yes  |
|                  InternVL2                   |     1B-76B      | MLLM |    Yes    |   Yes   |   Yes   |  -   |   -   |
|               InternVL2.5(MPO)               |     1B-78B      | MLLM |    Yes    |   Yes   |   Yes   |  -   |   -   |
|                  InternVL3                   |     1B-78B      | MLLM |    Yes    |   Yes   |   Yes   |  -   |   -   |
|                 InternVL3.5                  |   1B-241BA28B   | MLLM |    Yes    |   Yes   |   Yes   |  No  |  No   |
|                   ChemVLM                    |     8B-26B      | MLLM |    Yes    |   Yes   |   No    |  -   |   -   |
|                    Gemma2                    |     9B-27B      | LLM  |    Yes    |   Yes   |   Yes   |  -   |   -   |
|                    Gemma3                    |     1B-27B      | MLLM |    Yes    |   Yes   |   Yes   |  -   |   -   |
|                    GLM-4                     |       9B        | LLM  |    Yes    |   Yes   |   Yes   |  No  |  No   |
|                  GLM-4-0414                  |       9B        | LLM  |    Yes    |   Yes   |   Yes   |  -   |   -   |
|                    GLM-4V                    |       9B        | MLLM |    Yes    |   Yes   |   Yes   |  No  |  Yes  |
|              GLM-4.1V-Thinking               |       9B        | MLLM |    Yes    |   Yes   |   Yes   |  -   |   -   |
|                   GLM-4.5                    |      355B       | LLM  |    Yes    |   Yes   |   Yes   |  -   |   -   |
|                 GLM-4.5-Air                  |      106B       | LLM  |    Yes    |   Yes   |   Yes   |  -   |   -   |
|                GLM-4.7-Flash                 |       30B       | LLM  |    Yes    |   No    |   No    |  No  |  No   |
|                    GLM-5                     |      754B       | LLM  |    Yes    |   No    |   No    |  No  |  No   |
|                   GLM-5.2                    |      754B       | LLM  |    Yes    |   No    |   No    |  No  |  No   |
|                  CodeGeeX4                   |       9B        | LLM  |    Yes    |   Yes   |   Yes   |  -   |   -   |
|                 Phi-3.5-mini                 |      3.8B       | LLM  |    Yes    |   Yes   |   No    |  -   |   -   |
|                 Phi-3.5-MoE                  |     16x3.8B     | LLM  |    Yes    |   Yes   |   No    |  -   |   -   |
|                Phi-3.5-vision                |      4.2B       | MLLM |    Yes    |   Yes   |   No    |  -   |   -   |
|                     SDAR                     |    1.7B-30B     | LLM  |    Yes    |   Yes   |   No    |  -   |   -   |

Qwen4-35B-A3B 在单卡 H200 的 PyTorch 后端接受文本和静态图像。BF16 与官方 FP8 权重均使用 BF16 视觉编码器。安装 `flashinfer-qsa` 扩展依赖以启用原生 NVFP4 KV Cache。聊天输入由权重目录中的 Python tokenizer 编码。

可通过 Python pipeline 和 chat 接口传入图片，也可向 `/v1/chat/completions` 提交 `image_url` 内容。服务启动参数为 `--backend pytorch --trust-remote-code --max-batch-size 4 --session-len 6144`，同一配置也可处理纯文本请求。在 `PytorchEngineConfig` 中设置 `language_model_only=True` 或启动时传入 `--language-model-only` 可仅加载文本解码器。[Python 图片输入](../multi_modal/vl_pipeline.md)

实测覆盖单张和双张静态图像、PNG 和 JPEG、最大 1920 × 1536 像素的横图及其高宽转置，以及图文请求和纯文本请求混批。分块 prefill 保持每张图像的占位段完整。本地 Prefix Cache 使用预处理后的图像内容和布局区分可复用前缀。视频和音频未验收。

使用 FlashInfer 0.7.6 时，实际 batch size 为 1 至 4 的单 token decode 可复用 CUDA Graph。超过 2,051 token 时使用竞争式稀疏选择，graph 桶上限为 4,096、8,192、12,288、16,384 和 20,480 token。引擎按需捕获额外桶，超出容量或捕获预算时使用 eager 执行。`--eager-mode` 可关闭图回放。引擎为稀疏打分预留工作显存（`LMDEPLOY_DSA_INDEXER_MAX_LOGITS_MB`，默认 512 MiB）。N-gram 嵌入表存放在 GPU 上。

Qwen4 在 Hopper 上处理长输入时，适用的负载可使用 Linux CUDA 构建提供的可选 CUB 选组算子。运行时先检查模块 ABI，临界分数相同的组优先选取较小的逻辑 ID，超出采样算子处理范围的行沿用已有的稳定选组路径。已安装的 FlashInfer 源码与支持版本匹配时，混合 split 的 NVFP4 读取路径可复用其原始计算实现。

LMDeploy 也可使用 FlashInfer 0.7.6 的稳定 top-k 算子。该路径支持已安装的 AOT 算子和本地编译的算子。在具有 Ninja、C++ 编译器、NVCC 和 cuRAND 头文件的 CUDA 开发镜像中，可在启动服务前编译 SM90a 算子。预编译和服务进程需使用相同的 FlashInfer 工作目录和软件版本。FlashInfer 0.7.6 在加载本地 JIT 产物时通过 Ninja 检查依赖，使用该产物的服务环境需保留 CUDA 编译工具链。

```bash
FLASHINFER_CUDA_ARCH_LIST=9.0a python -c 'from flashinfer.topk import get_topk_module; get_topk_module()'
```

首次遇到适用的长请求时，LMDeploy 会通过实际计算检查临界分数相同的组是否按约定选取。可选算子不可用时，长输入 prefill 使用已有的确定性选组实现。

Intern-Decision 需通过 `--task intern-decision` 启用，提供 OpenAI Decisions 子集和 Systemone HTTP 接口。该行描述决策评分能力，GPU 已测精度为 BF16，`-` 表示量化模式尚未验证。模型与验证范围见 [Intern-Decision 文档](../llm/intern_decision.md#支持的模型)。

```{note}
* [1] 自 0.6.4 之后，PyTorch 引擎移除了对 llava 模型原始格式的支持。我们建议使用它们对应的 transformers 格式的模型。这些模型可以在 https://huggingface.co/llava-hf 中找到
自 0.11.1 起，PytorchEngine 移除了 mllama 的支持
```

## PyTorchEngine 其他平台

|                |           |      |  Atlas 800T A2   |  Atlas 800T A2   | Atlas 800T A2 | Atlas 800T A2 | Atlas 300I Duo |  Atlas 800T A3   | Maca C500 | Cambricon |
| :------------: | :-------: | :--: | :--------------: | :--------------: | :-----------: | :-----------: | :------------: | :--------------: | :-------: | :-------: |
|     Model      |   Size    | Type | FP16/BF16(eager) | FP16/BF16(graph) |  W8A8(graph)  | W4A16(eager)  |  FP16(graph)   | FP16/BF16(eager) |  BF/FP16  |  BF/FP16  |
|     Llama2     | 7B - 70B  | LLM  |       Yes        |       Yes        |      Yes      |      Yes      |       -        |       Yes        |    Yes    |    Yes    |
|     Llama3     |    8B     | LLM  |       Yes        |       Yes        |      Yes      |      Yes      |      Yes       |       Yes        |    Yes    |    Yes    |
|    Llama3.1    |    8B     | LLM  |       Yes        |       Yes        |      Yes      |      Yes      |      Yes       |       Yes        |    Yes    |    Yes    |
|   InternLM2    | 7B - 20B  | LLM  |       Yes        |       Yes        |      Yes      |      Yes      |      Yes       |       Yes        |    Yes    |    Yes    |
|  InternLM2.5   | 7B - 20B  | LLM  |       Yes        |       Yes        |      Yes      |      Yes      |      Yes       |       Yes        |    Yes    |    Yes    |
|   InternLM3    |    8B     | LLM  |       Yes        |       Yes        |      Yes      |      Yes      |      Yes       |       Yes        |    Yes    |    Yes    |
|    Mixtral     |   8x7B    | LLM  |       Yes        |       Yes        |      No       |      No       |      Yes       |        -         |    Yes    |    Yes    |
|  QWen1.5-MoE   |   A2.7B   | LLM  |       Yes        |        -         |      No       |      No       |       -        |        -         |    Yes    |     -     |
|   QWen2(.5)    |    7B     | LLM  |       Yes        |       Yes        |      Yes      |      Yes      |      Yes       |        -         |    Yes    |    Yes    |
|    QWen2-VL    |  2B, 7B   | MLLM |       Yes        |       Yes        |       -       |       -       |       -        |        -         |    Yes    |    No     |
|   QWen2.5-VL   | 3B - 72B  | MLLM |       Yes        |       Yes        |       -       |       -       |      Yes       |        -         |    Yes    |    No     |
|   QWen2-MoE    |  A14.57B  | LLM  |       Yes        |        -         |      No       |      No       |       -        |        -         |    Yes    |     -     |
|     QWen3      | 0.6B-235B | LLM  |       Yes        |       Yes        |      No       |      No       |      Yes       |       Yes        |    Yes    |    Yes    |
|  DeepSeek-V2   |    16B    | LLM  |        No        |       Yes        |      No       |      No       |       -        |        -         |     -     |     -     |
| InternVL(v1.5) |  2B-26B   | MLLM |       Yes        |        -         |      Yes      |      Yes      |       -        |        -         |    Yes    |     -     |
|   InternVL2    |  1B-40B   | MLLM |       Yes        |       Yes        |      Yes      |      Yes      |      Yes       |        -         |    Yes    |    Yes    |
|  InternVL2.5   |  1B-78B   | MLLM |       Yes        |       Yes        |      Yes      |      Yes      |      Yes       |        -         |    Yes    |    Yes    |
|   InternVL3    |  1B-78B   | MLLM |       Yes        |       Yes        |      Yes      |      Yes      |      Yes       |        -         |    Yes    |    Yes    |
|  CogVLM2-chat  |    19B    | MLLM |       Yes        |        No        |       -       |       -       |       -        |        -         |    Yes    |     -     |
|     GLM4V      |    9B     | MLLM |       Yes        |        No        |       -       |       -       |       -        |        -         |     -     |     -     |
