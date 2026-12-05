# Get Started with Intel XPU

LMDeploy's PyTorch engine runs on Intel GPUs through PyTorch's XPU device. It uses the engine's Triton kernels,
compiled for Intel GPUs by triton-xpu, so the usage is the same as on CUDA with `device_type='xpu'`.
It has been verified on an Intel Arc Pro B70 with Qwen3-0.6B and Llama-3.2-1B-Instruct in bfloat16.
Please read the original [Get Started](../get_started.md) guide before reading this tutorial.

## Installation

Install PyTorch for XPU first. It brings `triton-xpu`.

```shell
pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
```

LMDeploy depends on xgrammar, which requires a distribution named `triton`. On x86-64 that resolves to the CUDA-only
PyPI wheel, which overwrites `triton-xpu`. Install the Triton XPU compatibility shim first. It is an empty package
named `triton` that depends on `triton-xpu`; pick the version that matches `pip show triton-xpu`.

```shell
pip install "triton==3.8.0+xpu" --extra-index-url https://wheels.vllm.ai/xpu/
```

Then install LMDeploy from source. TurboMind is not built for XPU.

```shell
git clone https://github.com/InternLM/lmdeploy.git
cd lmdeploy
LMDEPLOY_TARGET_DEVICE=xpu pip install -e .
```

## Offline batch inference

```python
from lmdeploy import pipeline, PytorchEngineConfig

if __name__ == '__main__':
    pipe = pipeline('Qwen/Qwen3-0.6B', backend_config=PytorchEngineConfig(device_type='xpu'))
    print(pipe(['Hi, please introduce yourself', 'Shanghai is']))
```

## Serving

```shell
lmdeploy serve api_server Qwen/Qwen3-0.6B --backend pytorch --device xpu
```

Use `ZE_AFFINITY_MASK` to select the GPU, for example `ZE_AFFINITY_MASK=1`.

## Limitations

- One GPU per engine: tensor parallelism is not supported yet.
- Graph capture is not supported yet; the model runs eagerly.
- Quantized weights and KV cache quantization are not supported.
