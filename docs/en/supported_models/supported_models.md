# Supported Models

The following tables detail the models supported by LMDeploy's TurboMind engine and PyTorch engine across different platforms.

## TurboMind on CUDA Platform

|              Model               |       Size       | Type | FP16/BF16 | KV INT8 | KV INT4 | W4A16 |
| :------------------------------: | :--------------: | :--: | :-------: | :-----: | :-----: | :---: |
|              Llama               |     7B - 65B     | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|              Llama2              |     7B - 70B     | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|              Llama3              |     8B, 70B      | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|             Llama3.1             |     8B, 70B      | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|     Llama3.2<sup>\[2\]</sup>     |      1B, 3B      | LLM  |    Yes    |  Yes\*  |  Yes\*  |  Yes  |
|            InternLM2             |     7B - 20B     | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|           InternLM2.5            |        7B        | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|            InternLM3             |        8B        | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|            Intern-S1             |       241B       | MLLM |    Yes    |   Yes   |   Yes   |  No   |
|          Intern-S1-mini          |       8.3B       | MLLM |    Yes    |   Yes   |   Yes   |  No   |
|     Qwen1.5<sup>\[1\]</sup>      |   1.8B - 110B    | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|      Qwen2<sup>\[2\]</sup>       |    0.5B - 72B    | LLM  |    Yes    |  Yes\*  |  Yes\*  |  Yes  |
|            Qwen2-MoE             |     57BA14B      | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|     Qwen2.5<sup>\[2\]</sup>      |    0.5B - 72B    | LLM  |    Yes    |  Yes\*  |  Yes\*  |  Yes  |
|              Qwen3               |    0.6B-235B     | LLM  |    Yes    |   Yes   |  Yes\*  | Yes\* |
|     Qwen3.5<sup>\[3\]</sup>      |    0.8B-397B     | MLLM |    Yes    |   Yes   |   No    |  Yes  |
|     Mistral<sup>\[1\]</sup>      |        7B        | LLM  |    Yes    |   Yes   |   Yes   |  No   |
|             Mixtral              |   8x7B, 8x22B    | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|           DeepSeek-V2            |    16B, 236B     | LLM  |    Yes    |   Yes   |   Yes   |  No   |
|          DeepSeek-V2.5           |       236B       | LLM  |    Yes    |   Yes   |   Yes   |  No   |
|           DeepSeek-VL            |        7B        | MLLM |    Yes    |   Yes   |   Yes   |  Yes  |
|            Code Llama            |     7B - 34B     | LLM  |    Yes    |   Yes   |   Yes   |  No   |
|                YI                |     6B - 34B     | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|          LLaVA(1.5,1.6)          |     7B - 34B     | MLLM |    Yes    |   Yes   |   Yes   |  Yes  |
|             InternVL             |   v1.1 - v1.5    | MLLM |    Yes    |   Yes   |   Yes   |  Yes  |
|    InternVL2<sup>\[2\]</sup>     | 1 - 2B, 8B - 76B | MLLM |    Yes    |  Yes\*  |  Yes\*  |  Yes  |
| InternVL2.5(MPO)<sup>\[2\]</sup> |     1 - 78B      | MLLM |    Yes    |  Yes\*  |  Yes\*  |  Yes  |
|    InternVL3<sup>\[2\]</sup>     |     1 - 78B      | MLLM |    Yes    |  Yes\*  |  Yes\*  |  Yes  |
|   InternVL3.5<sup>\[3\]</sup>    |   1 - 241BA28B   | MLLM |    Yes    |  Yes\*  |  Yes\*  |  No   |
|             ChemVLM              |     8B - 26B     | MLLM |    Yes    |   Yes   |   Yes   |  Yes  |
|       MiniCPM-Llama3-V-2_5       |        -         | MLLM |    Yes    |   Yes   |   Yes   |  Yes  |
|          MiniCPM-V-2_6           |        -         | MLLM |    Yes    |   Yes   |   Yes   |  Yes  |
|               GLM4               |        9B        | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |
|          GLM-4.7-Flash           |       30B        | LLM  |    Yes    |   No    |   No    |  No   |
|            CodeGeeX4             |        9B        | LLM  |    Yes    |   Yes   |   Yes   |   -   |
|              Molmo               |     7B-D,72B     | MLLM |    Yes    |   Yes   |   Yes   |  No   |
|             gpt-oss              |     20B,120B     | LLM  |    Yes    |   Yes   |   Yes   |  Yes  |

"-" means not verified yet.

```{note}
* [1] The TurboMind engine doesn't support window attention. Therefore, for models that have applied window attention and have the corresponding switch "use_sliding_window" enabled, such as Mistral, Qwen1.5 and etc., please choose the PyTorch engine for inference.
* [2] When the head_dim of a model is not 128, such as llama3.2-1B, qwen2-0.5B and internvl2-1B, turbomind doesn't support its kv cache 4/8 bit quantization and inference
* [3] TurboMind does not currently support the vision encoder for the Qwen3.5 series.
```

## PyTorchEngine on CUDA Platform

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
|                    Qwen3                     |   0.6B - 235B   | LLM  |    Yes    |   Yes   |  Yes\*  |  -   | Yes\* |
|                Qwen4-35B-A3B                 |     35B-A3B     | MLLM |   BF16    |    -    |    -    | FP8  |   -   |
|                  QWen3-Next                  |       80B       | LLM  |    Yes    |   No    |   No    |  No  |  No   |
|                   QWen2-VL                   |     2B, 7B      | MLLM |    Yes    |   Yes   |   No    |  No  |  Yes  |
|                  QWen2.5-VL                  |    3B - 72B     | MLLM |    Yes    |   No    |   No    |  No  |  No   |
|                   QWen3-VL                   |    2B - 235B    | MLLM |    Yes    |   No    |   No    |  No  |  No   |
|                   QWen3.5                    |    0.8B-397B    | MLLM |    Yes    |   No    |   No    |  No  |  No   |
|                  Qwen3-Omni                  |     30B-A3B     | MLLM |    Yes    |   No    |   No    |  No  |  No   |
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
|                  CodeGeeX4                   |       9B        | LLM  |    Yes    |   Yes   |   Yes   |  -   |   -   |
|                 Phi-3.5-mini                 |      3.8B       | LLM  |    Yes    |   Yes   |   No    |  -   |   -   |
|                 Phi-3.5-MoE                  |     16x3.8B     | LLM  |    Yes    |   Yes   |   No    |  -   |   -   |
|                Phi-3.5-vision                |      4.2B       | MLLM |    Yes    |   Yes   |   No    |  -   |   -   |
|                     SDAR                     |    1.7B-30B     | LLM  |    Yes    |   Yes   |   No    |  -   |   -   |
|                GLM-4.7-Flash                 |       30B       | LLM  |    Yes    |   No    |   No    |  No  |  No   |
|                    GLM-5                     |      754B       | LLM  |    Yes    |   No    |   No    |  No  |  No   |
|                   GLM-5.2                    |      754B       | LLM  |    Yes    |   No    |   No    |  No  |  No   |

Qwen4-35B-A3B accepts text and still images on the PyTorch backend on a single Hopper H200. Both the BF16 and official FP8 checkpoints use a BF16 vision encoder. Install the `flashinfer-qsa` extra for the native NVFP4 KV cache. The tokenizer uses the checkpoint's Python chat encoder.

Pass images to the Python pipeline and chat APIs or send an `image_url` content part to `/v1/chat/completions`. Start the server with `--backend pytorch --trust-remote-code --max-batch-size 4 --session-len 6144`. The same configuration accepts text-only requests. Set `language_model_only=True` in `PytorchEngineConfig` or pass `--language-model-only` to load only the text decoder. See [Python image inputs](../multi_modal/vl_pipeline.md).

Validation covered prompts with one or two still images, including PNG and JPEG, rectangular images up to 1,920 × 1,536 pixels and the portrait transpose, and batches containing both images and text-only requests. Chunked prefill keeps each image span together. Local prefix caching uses the processed image content and layout to identify reusable spans. Video and audio are outside the validated scope.

With FlashInfer 0.7.6, single-token decode can replay CUDA graphs for exact batches of one through four requests. Contexts beyond 2,051 tokens use competitive sparse selection with graph buckets at 4,096, 8,192, 12,288, 16,384 and 20,480 tokens. The engine captures additional buckets on demand and uses eager execution when a capture exceeds its capacity or memory budget. Use `--eager-mode` to disable replay. The cache planner reserves the sparse score workspace (`LMDEPLOY_DSA_INDEXER_MAX_LOGITS_MB`, default 512 MiB). The N-gram embedding table resides on the GPU.

For long Qwen4 prefill, eligible Hopper workloads can use the optional CUB selector included by the Linux CUDA build. The runtime checks the module ABI, selects the lowest group IDs at a cutoff tie and retains the existing stable selection path for rows outside the sampled kernel’s range. A mixed-split NVFP4 reader can reuse the installed FlashInfer header when its source matches the supported revision.

LMDeploy can also use the stable top-k operator from FlashInfer 0.7.6. A supported AOT or locally built selector enables this path. For a CUDA development image with Ninja, a C++ compiler, NVCC and cuRAND headers, you can prepare the SM90a selector before starting the server. Use the same FlashInfer workspace and software versions for preparation and serving. FlashInfer 0.7.6 uses Ninja to check a local JIT build when it loads, so keep the CUDA build tools in that serving environment.

```bash
FLASHINFER_CUDA_ARCH_LIST=9.0a python -c 'from flashinfer.topk import get_topk_module; get_topk_module()'
```

On its first eligible request, LMDeploy checks cutoff ties with the loaded operator. If the optional operator is unavailable, long prefill uses the existing deterministic selector.

Intern-Decision requires `--task intern-decision` and exposes the OpenAI Decisions subset and Systemone HTTP APIs. Its row describes decision scoring; BF16 is the tested GPU precision, and `-` marks unvalidated quantization modes. See the [checkpoint and validation matrix](../llm/intern_decision.md#supported-checkpoints).

```{note}
* [1] PyTorch engine removes the support of original llava models after v0.6.4. Please use their corresponding transformers models instead, which can be found in https://huggingface.co/llava-hf
Starting from version 0.11.1, PytorchEngine no longer provides support for mllama.
```

## PyTorchEngine on Other Platforms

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
