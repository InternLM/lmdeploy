<div align="center">
  <img src="https://raw.githubusercontent.com/InternLM/lmdeploy/main/docs/en/_static/image/lmdeploy-logo.svg" width="450"/>

[![PyPI](https://img.shields.io/pypi/v/lmdeploy)](https://pypi.org/project/lmdeploy)
![PyPI - Downloads](https://img.shields.io/pypi/dm/lmdeploy)
[![license](https://img.shields.io/github/license/InternLM/lmdeploy.svg)](./LICENSE)
[![issue resolution](https://img.shields.io/github/issues-closed/InternLM/lmdeploy.svg)](https://github.com/InternLM/lmdeploy/issues?q=is%3Aissue%20is%3Aclosed)
[![open issues](https://img.shields.io/github/issues/InternLM/lmdeploy.svg)](https://github.com/InternLM/lmdeploy/issues?q=is%3Aissue%20is%3Aopen)

[📘Documentation](https://lmdeploy.readthedocs.io/en/latest/) |
[🛠️Quick Start](https://lmdeploy.readthedocs.io/en/latest/get_started/get_started.html) |
[🤔Reporting Issues](https://github.com/InternLM/lmdeploy/issues/new/choose)

English | [简体中文](README_zh-CN.md) | [日本語](https://github.com/InternLM/lmdeploy/blob/main/README_ja.md)

</div>

______________________________________________________________________

## Sage-NCP 9B inference

Use the checkpoint directory containing the weights, tokenizer and `config.json`. Sage-NCP checkpoints use `model_type` = `sage_ncp` and the `SageNCPForCausalLM` architecture. LMDeploy reads the context window and RoPE settings from the checkpoint. The examples below work with **Base** (8K, standard RoPE), **Base-Long** and **Base-Agentic** (256K, YaRN). Earlier checkpoints remain supported without edits.

On a single CUDA GPU, the PyTorch backend uses BF16 weights and stores the GDN recurrent state in FP32 by default.

1. In your CUDA environment, install LMDeploy from the root of this branch:

   ```bash
   DISABLE_TURBOMIND=1 python -m pip install .
   ```

2. On Hopper GPUs such as H200, we recommend installing both accelerators. The commands below were tested on Linux x86-64 with Python 3.12 and PyTorch 2.10.0+cu128. CuTe DSL enables optimized Self-MUDD kernels for supported shapes.

   ```bash
   python -m pip install 'nvidia-cutlass-dsl==4.5.2' 'cuda-python==12.9.4'
   ```

3. For compact KV caching on Hopper, install **NCP FlashMLA** from the same commit as LMDeploy. Use Git LFS to fetch the wheel and verify its checksum before installing. The standard `flash_mla` package does not provide the NCP operators.

   ```bash
   set -e
   wheel=artifacts/wheels/ncp_flash_mla-1.0.0-cp310-abi3-linux_x86_64.whl
   git lfs pull --include="$wheel" --exclude=""
   expected=$(git show "HEAD:$wheel" | sed -n 's/^oid sha256://p')
   printf '%s  %s\n' "$expected" "$wheel" | sha256sum --check
   python -m pip install --no-index --no-deps --force-reinstall "./$wheel"
   ```

4. Install missing FA3 and check all three imports. The script can install FA3 automatically for PyTorch CUDA 12.8 builds. For other builds, install a compatible FA3 first.

   ```bash
   python -m pip install ninja
   python scripts/install_ncp_dependencies.py
   ```

   By default, missing CuTe DSL or NCP FlashMLA triggers a warning. Without CuTe DSL, Self-MUDD uses the built-in kernels. Without NCP FlashMLA, the expanded KV cache uses more GPU memory. Add `--require-hopper-deps` to the script command to fail if either check fails. See the [NCP guide](docs/en/advance/ncp.md#cuda-dependencies) for offline installation and build instructions.

### Offline inference with Python

Set `model_path` to your local checkpoint directory. You can also run the [Python example](examples/ncp/generate.py) with that directory as its first argument.

```python
from lmdeploy import GenerationConfig, PytorchEngineConfig, pipeline

if __name__ == '__main__':
    model_path = '/path/to/Sage-NCP-Preview-9B-Base'
    backend = PytorchEngineConfig(dtype='bfloat16')
    with pipeline(model_path, backend_config=backend) as pipe:
        response = pipe(
            'The solar system consists of',
            gen_config=GenerationConfig(max_new_tokens=512, do_sample=False),
            do_preprocess=False,
        )
        print(response.text)
```

The pipeline loads the model once. Pass a plain text prompt with `do_preprocess=False` to continue it directly. Here generation is greedy, with up to 512 new tokens. Read the continuation from `response.text` and reuse `pipe` for subsequent requests.

### Serve an OpenAI-compatible API

Set `MODEL_PATH` to the same directory. The client uses `ncp-9b` as the service name defined by `--model-name`.

```bash
MODEL_PATH=/path/to/Sage-NCP-Preview-9B-Base
lmdeploy serve api_server "$MODEL_PATH" \
  --backend pytorch \
  --dtype bfloat16 \
  --model-name ncp-9b \
  --server-port 23333
```

In a second terminal, send a plain text prompt to the completions endpoint.

```bash
curl http://127.0.0.1:23333/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ncp-9b","prompt":"The solar system consists of","max_tokens":512,"temperature":0}'
```

Read the generated text from `choices[0].text`. A `finish_reason` of `"stop"` means generation reached a stopping condition.

See the [NCP guide](docs/en/advance/ncp.md) for supported checkpoints, precision settings and long-context memory requirements.

## Latest News 🎉

<details open>
<summary><b>2026</b></summary>

- \[2026/08\] Our paper, “[LMDeploy Accelerates Mixed-Precision LLM Inference with TurboMind](https://arxiv.org/pdf/2508.15601),” has been accepted to [EuroSys 2027](https://2027.eurosys.org/).
- \[2026/04\] PyPI has expanded the storage quota for LMDeploy and wheel uploads have resumed. `v0.12.3` is now available on PyPI, so you can install it directly via `pip install lmdeploy`.
- \[2026/02\] Support [Qwen3.5](https://huggingface.co/collections/Qwen/qwen35)
- \[2026/02\] Support [vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor) 4bit symmetric/asymmetric quantization. Refer [here](https://github.com/InternLM/lmdeploy/blob/main/docs/en/quantization/llm_compressor.md) for a detailed guide

</details>

<details close>
<summary><b>2025</b></summary>

- \[2025/09\] TurboMind supports MXFP4 on NVIDIA GPUs starting from V100, achieving 1.5x the performance of vLLM on H800 for openai gpt-oss models!
- \[2025/06\] Comprehensive inference optimization for FP8 MoE Models
- \[2025/06\] DeepSeek PD Disaggregation deployment is now supported through integration with [DLSlime](https://github.com/DeepLink-org/DLSlime) and [Mooncake](https://github.com/kvcache-ai/Mooncake). Huge thanks to both teams!
- \[2025/04\] Enhance DeepSeek inference performance by integrating deepseek-ai techniques: FlashMLA, DeepGemm, DeepEP, MicroBatch and eplb
- \[2025/01\] Support DeepSeek V3 and R1

</details>

<details close>
<summary><b>2024</b></summary>

- \[2024/11\] Support Mono-InternVL with PyTorch engine
- \[2024/10\] PyTorchEngine supports graph mode on ascend platform, doubling the inference speed
- \[2024/09\] LMDeploy PyTorchEngine adds support for [Huawei Ascend](https://github.com/InternLM/lmdeploy/blob/main/docs/en/get_started/ascend/get_started.md). See supported models [here](https://github.com/InternLM/lmdeploy/blob/main/docs/en/supported_models/supported_models.md)
- \[2024/09\] LMDeploy PyTorchEngine achieves 1.3x faster on Llama3-8B inference by introducing CUDA graph
- \[2024/08\] LMDeploy is integrated into [modelscope/swift](https://github.com/modelscope/swift) as the default accelerator for VLMs inference
- \[2024/07\] Support Llama3.1 8B, 70B and its TOOLS CALLING
- \[2024/07\] Support [InternVL2](https://github.com/InternLM/lmdeploy/blob/main/docs/en/multi_modal/internvl.md) full-series models, InternLM-XComposer2.5 and [function call](https://github.com/InternLM/lmdeploy/blob/main/docs/en/llm/api_server_tools.md) of InternLM2.5
- \[2024/06\] PyTorch engine support DeepSeek-V2 and several VLMs, such as CogVLM2, Mini-InternVL, LlaVA-Next
- \[2024/05\] Balance vision model when deploying VLMs with multiple GPUs
- \[2024/05\] Support 4-bit weight-only quantization and inference on VLMs, such as InternVL v1.5, LLaVa, InternLMXComposer2
- \[2024/04\] Support Llama3 and more VLMs, such as InternVL v1.1, v1.2, MiniGemini, InternLMXComposer2.
- \[2024/04\] TurboMind adds online int8/int4 KV cache quantization and inference for all supported devices. Refer [here](https://github.com/InternLM/lmdeploy/blob/main/docs/en/quantization/kv_quant.md) for detailed guide
- \[2024/04\] TurboMind latest upgrade boosts GQA, rocketing the [internlm2-20b](https://huggingface.co/internlm/internlm2-20b) model inference to 16+ RPS, about 1.8x faster than vLLM.
- \[2024/04\] Support Qwen1.5-MOE and dbrx.
- \[2024/03\] Support DeepSeek-VL offline inference pipeline and serving.
- \[2024/03\] Support VLM offline inference pipeline and serving.
- \[2024/02\] Support Qwen 1.5, Gemma, Mistral, Mixtral, Deepseek-MOE and so on.
- \[2024/01\] [OpenAOE](https://github.com/InternLM/OpenAOE) seamless integration with [LMDeploy Serving Service](https://github.com/InternLM/lmdeploy/blob/main/docs/en/llm/api_server.md).
- \[2024/01\] Support for multi-model, multi-machine, multi-card inference services. For usage instructions, please refer to [here](https://github.com/InternLM/lmdeploy/blob/main/docs/en/llm/proxy_server.md)
- \[2024/01\] Support [PyTorch inference engine](https://github.com/InternLM/lmdeploy/blob/main/docs/en/inference/pytorch.md), developed entirely in Python, helping to lower the barriers for developers and enable  rapid experimentation with new features and technologies.

</details>

<details close>
<summary><b>2023</b></summary>

- \[2023/12\] Turbomind supports multimodal input.
- \[2023/11\] Turbomind supports loading hf model directly. Click [here](https://github.com/InternLM/lmdeploy/blob/main/docs/en/inference/load_hf.md) for details.
- \[2023/11\] TurboMind major upgrades, including: Paged Attention, faster attention kernels without sequence length limitation, 2x faster KV8 kernels, Split-K decoding (Flash Decoding), and W4A16 inference for sm_75
- \[2023/09\] TurboMind supports Qwen-14B
- \[2023/09\] TurboMind supports InternLM-20B
- \[2023/09\] TurboMind supports all features of Code Llama: code completion, infilling, chat / instruct, and python specialist. Click [here](https://github.com/InternLM/lmdeploy/blob/main/docs/en/llm/codellama.md) for deployment guide
- \[2023/09\] TurboMind supports Baichuan2-7B
- \[2023/08\] TurboMind supports flash-attention2.
- \[2023/08\] TurboMind supports Qwen-7B, dynamic NTK-RoPE scaling and dynamic logN scaling
- \[2023/08\] TurboMind supports Windows (tp=1)
- \[2023/08\] TurboMind supports 4-bit inference, 2.4x faster than FP16, the fastest open-source implementation. Check [this](https://github.com/InternLM/lmdeploy/blob/main/docs/en/quantization/w4a16.md) guide for detailed info
- \[2023/08\] LMDeploy has launched on the [HuggingFace Hub](https://huggingface.co/lmdeploy), providing ready-to-use 4-bit models.
- \[2023/08\] LMDeploy supports 4-bit quantization using the [AWQ](https://arxiv.org/abs/2306.00978) algorithm.
- \[2023/07\] TurboMind supports Llama-2 70B with GQA.
- \[2023/07\] TurboMind supports Llama-2 7B/13B.
- \[2023/07\] TurboMind supports tensor-parallel inference of InternLM.

</details>

______________________________________________________________________

# Introduction

LMDeploy is a toolkit for compressing, deploying, and serving LLM, developed by the [MMRazor](https://github.com/open-mmlab/mmrazor) and [MMDeploy](https://github.com/open-mmlab/mmdeploy) teams. It has the following core features:

- **Efficient Inference**: LMDeploy delivers up to 1.8x higher request throughput than vLLM, by introducing key features like persistent batch(a.k.a. continuous batching), blocked KV cache, dynamic split&fuse, tensor parallelism, high-performance CUDA kernels and so on.

- **Effective Quantization**: LMDeploy supports weight-only and k/v quantization, and the 4-bit inference performance is 2.4x higher than FP16. The quantization quality has been confirmed via OpenCompass evaluation.

- **Effortless Distribution Server**: Leveraging the request distribution service, LMDeploy facilitates an easy and efficient deployment of multi-model services across multiple machines and cards.

- **Excellent Compatibility**: LMDeploy supports [KV Cache Quant](https://github.com/InternLM/lmdeploy/blob/main/docs/en/quantization/kv_quant.md), [AWQ](https://github.com/InternLM/lmdeploy/blob/main/docs/en/quantization/w4a16.md) and [Automatic Prefix Caching](https://github.com/InternLM/lmdeploy/blob/main/docs/en/inference/turbomind_config.md) to be used simultaneously.

# Performance

![v0 1 0-benchmark](https://github.com/InternLM/lmdeploy/assets/4560679/8e455cf1-a792-4fa8-91a2-75df96a2a5ba)

# Supported Models

<table>
<tbody>
<tr align="center" valign="middle">
<td>
  <b>LLMs</b>
</td>
<td>
  <b>VLMs</b>
</td>
<tr valign="top">
<td align="left" valign="top">
<ul>
  <li>Llama (7B - 65B)</li>
  <li>Llama2 (7B - 70B)</li>
  <li>Llama3 (8B, 70B)</li>
  <li>Llama3.1 (8B, 70B)</li>
  <li>Llama3.2 (1B, 3B)</li>
  <li>InternLM2 (7B - 20B)</li>
  <li>InternLM3 (8B)</li>
  <li>InternLM2.5 (7B)</li>
  <li>Qwen1.5 (0.5B - 110B)</li>
  <li>Qwen1.5 - MoE (0.5B - 72B)</li>
  <li>Qwen2 (0.5B - 72B)</li>
  <li>Qwen2-MoE (57BA14B)</li>
  <li>Qwen2.5 (0.5B - 32B)</li>
  <li>Qwen3, Qwen3-MoE</li>
  <li>Qwen3-Next(80B)</li>
  <li>Code Llama (7B - 34B)</li>
  <li>ChatGLM2 (6B)</li>
  <li>GLM-4 (9B)</li>
  <li>GLM-4-0414 (9B, 32B)</li>
  <li>CodeGeeX4 (9B)</li>
  <li>YI (6B-34B)</li>
  <li>Mistral (7B)</li>
  <li>DeepSeek-MoE (16B)</li>
  <li>DeepSeek-V2 (16B, 236B)</li>
  <li>DeepSeek-V2.5 (236B)</li>
  <li>DeepSeek-V3 (685B)</li>
  <li>DeepSeek-V3.2 (685B)</li>
  <li>DeepSeek-V4 (284B, 1.6T)</li>
  <li>Hy3 (295B-A21B)</li>
  <li>Mixtral (8x7B, 8x22B)</li>
  <li>Gemma (2B - 7B)</li>
  <li>Phi-3-mini (3.8B)</li>
  <li>Phi-3.5-mini (3.8B)</li>
  <li>Phi-3.5-MoE (16x3.8B)</li>
  <li>Phi-4-mini (3.8B)</li>
  <li>MiniCPM3 (4B)</li>
  <li>SDAR (1.7B-30B)</li>
  <li>gpt-oss (20B, 120B)</li>
  <li>GLM-4.7-Flash (30B)</li>
  <li>GLM-5 (754B)</li>
  <li>GLM-5.2 (754B)</li>
</ul>
</td>
<td>
<ul>
  <li>LLaVA(1.5,1.6) (7B-34B)</li>
  <li>Qwen2-VL (2B, 7B, 72B)</li>
  <li>Qwen2.5-VL (3B, 7B, 72B)</li>
  <li>Qwen3-VL (2B - 235B)</li>
  <li>Qwen3.5 (0.8B - 397B)</li>
  <li>Qwen3-Omni (30B-A3B)</li>
  <li>Kimi-K2.6 (1T-A32B)</li>
  <li>DeepSeek-VL (7B)</li>
  <li>DeepSeek-VL2 (3B, 16B, 27B)</li>
  <li>InternVL-Chat (v1.1-v1.5)</li>
  <li>InternVL2 (1B-76B)</li>
  <li>InternVL2.5(MPO) (1B-78B)</li>
  <li>InternVL3 (1B-78B)</li>
  <li>InternVL3.5 (1B-241BA28B)</li>
  <li>Intern-S1 (241B)</li>
  <li>Intern-S1-mini (8.3B)</li>
  <li>Intern-S1-Pro (1TB)</li>
  <li>Intern-S2-Preview (35B-A3B, 397B)</li>
  <li>Intern-S2-Mobius (35B)</li>
  <li>ChemVLM (8B-26B)</li>
  <li>CogVLM-Chat (17B)</li>
  <li>CogVLM2-Chat (19B)</li>
  <li>MiniCPM-Llama3-V-2_5</li>
  <li>MiniCPM-V-2_6</li>
  <li>Phi-3-vision (4.2B)</li>
  <li>Phi-3.5-vision (4.2B)</li>
  <li>GLM-4V (9B)</li>
  <li>GLM-4.1V-Thinking (9B)</li>
  <li>GLM-5.3-Flash (320B-A18B)</li>
  <li>Molmo (7B-D,72B)</li>
  <li>Gemma3 (1B - 27B)</li>
  <li>Llama4 (Scout, Maverick)</li>
</ul>
</td>
</tr>
</tbody>
</table>

LMDeploy has developed two inference engines - [TurboMind](https://github.com/InternLM/lmdeploy/blob/main/docs/en/inference/turbomind.md) and [PyTorch](https://github.com/InternLM/lmdeploy/blob/main/docs/en/inference/pytorch.md), each with a different focus. The former strives for ultimate optimization of inference performance, while the latter, developed purely in Python, aims to decrease the barriers for developers.

They differ in the types of supported models and the inference data type. Please refer to [this table](https://github.com/InternLM/lmdeploy/blob/main/docs/en/supported_models/supported_models.md) for each engine's capability and choose the proper one that best fits your actual needs.

# Quick Start [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Dh-YlSwg78ZO3AlleO441NF_QP2shs95#scrollTo=YALmXnwCG1pQ)

## Installation

It is recommended to install lmdeploy using pip in a conda environment (python 3.10 - 3.13):

```shell
conda create -n lmdeploy python=3.12 -y
conda activate lmdeploy
pip install lmdeploy
```

Starting from **v0.13.0**, the default prebuilt wheels published on **PyPI** are built against **CUDA 12.8**, so `pip install lmdeploy` is sufficient for typical setups including GeForce RTX 50 series.

## Offline Batch Inference

```python
import lmdeploy
with lmdeploy.pipeline("internlm/internlm3-8b-instruct") as pipe:
    response = pipe(["Hi, pls intro yourself", "Shanghai is"])
    print(response)
```

> \[!NOTE\]
> By default, LMDeploy downloads model from HuggingFace. If you would like to use models from ModelScope, please install ModelScope by `pip install modelscope` and set the environment variable:
>
> `export LMDEPLOY_USE_MODELSCOPE=True`
>
> If you would like to use models from openMind Hub, please install openMind Hub by `pip install openmind_hub` and set the environment variable:
>
> `export LMDEPLOY_USE_OPENMIND_HUB=True`

For more information about inference pipeline, please refer to [here](https://github.com/InternLM/lmdeploy/blob/main/docs/en/llm/pipeline.md).

# Tutorials

Please review [getting_started](https://github.com/InternLM/lmdeploy/blob/main/docs/en/get_started/get_started.md) section for the basic usage of LMDeploy.

For detailed user guides and advanced guides, please refer to our [tutorials](https://lmdeploy.readthedocs.io/en/latest/):

- User Guide
  - [LLM Inference pipeline](https://github.com/InternLM/lmdeploy/blob/main/docs/en/llm/pipeline.md) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1Dh-YlSwg78ZO3AlleO441NF_QP2shs95#scrollTo=YALmXnwCG1pQ)
  - [VLM Inference pipeline](https://github.com/InternLM/lmdeploy/blob/main/docs/en/multi_modal/vl_pipeline.md) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1nKLfnPeDA3p-FMNw2NhI-KOpk7-nlNjF?usp=sharing)
  - [LLM Serving](https://github.com/InternLM/lmdeploy/blob/main/docs/en/llm/api_server.md)
  - [VLM Serving](https://github.com/InternLM/lmdeploy/blob/main/docs/en/multi_modal/api_server_vl.md)
  - [Quantization](https://github.com/InternLM/lmdeploy/blob/main/docs/en/quantization)
- Advanced Guide
  - [Inference Engine - TurboMind](https://github.com/InternLM/lmdeploy/blob/main/docs/en/inference/turbomind.md)
  - [Inference Engine - PyTorch](https://github.com/InternLM/lmdeploy/blob/main/docs/en/inference/pytorch.md)
  - [Customize chat templates](https://github.com/InternLM/lmdeploy/blob/main/docs/en/advance/chat_template.md)
  - [Add a new model](https://github.com/InternLM/lmdeploy/blob/main/docs/en/advance/pytorch_new_model.md)
  - gemm tuning
  - [Long context inference](https://github.com/InternLM/lmdeploy/blob/main/docs/en/advance/long_context.md)
  - [Multi-model inference service](https://github.com/InternLM/lmdeploy/blob/main/docs/en/llm/proxy_server.md)

# Third-party projects

- Deploying LLMs offline on the NVIDIA Jetson platform by LMDeploy: [LMDeploy-Jetson](https://github.com/BestAnHongjun/LMDeploy-Jetson)

- Example project for deploying LLMs using LMDeploy and BentoML: [BentoLMDeploy](https://github.com/bentoml/BentoLMDeploy)

# Contributing

We appreciate all contributions to LMDeploy. Please refer to [CONTRIBUTING.md](https://github.com/InternLM/lmdeploy/blob/main/.github/CONTRIBUTING.md) for the contributing guideline.

# Acknowledgement

- [FasterTransformer](https://github.com/NVIDIA/FasterTransformer)
- [llm-awq](https://github.com/mit-han-lab/llm-awq)
- [vLLM](https://github.com/vllm-project/vllm)
- [DeepSpeed-MII](https://github.com/microsoft/DeepSpeed-MII)

# Citation

```bibtex
@misc{2023lmdeploy,
    title={LMDeploy: A Toolkit for Compressing, Deploying, and Serving LLM},
    author={LMDeploy Contributors},
    howpublished = {\url{https://github.com/InternLM/lmdeploy}},
    year={2023}
}
```

```bibtex
@article{zhang2025lmdeploy,
  title={LMDeploy Accelerates Mixed-Precision LLM Inference with TurboMind},
  author={Zhang, Li and Jiang, Youhe and He, Guoliang and Chen, Xin and Lv, Han and Yao, Qian and Ma, Ningsheng and Fu, Fangcheng and Chen, Kai},
  journal={arXiv preprint arXiv:2508.15601},
  year={2025}
}
```

# License

This project is released under the [Apache 2.0 license](https://github.com/InternLM/lmdeploy/blob/main/LICENSE).
