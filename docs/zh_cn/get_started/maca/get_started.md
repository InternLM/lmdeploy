# 沐曦 MACA

LMDeploy 已在原生 PyTorch 后端中内置支持沐曦 GPU（如 MetaX C500 / C550），无需依赖 `dlinfer`。使用方式与在 NVIDIA GPU 上使用 `PytorchEngine` 基本一致。在阅读本教程之前，请先阅读原版的[快速开始](../get_started.md)。

## 推荐环境（`mc3.10.3.1` + PyTorch 2.13 + Python 3.12）

推荐使用沐曦 MACA `mc3.10.3.1+` 容器与驱动，配合 Python 3.12 安装官方适配 wheel：

```bash
pip install --extra-index-url https://repos.metax-tech.com/r/maca-pypi/simple \
    -c requirements/maca_mc3_10_3_constraints.txt \
    torch torchvision triton mcoplib flash_attn flash-linear-attention causal_conv1d
LMDEPLOY_TARGET_DEVICE=maca pip install --no-build-isolation --no-deps -e .
```

## 离线批处理

### LLM / Qwen3.5 推理

将 `device_type="maca"` 加入 `PytorchEngineConfig` 的参数中（脚本入口请放在 `if __name__ == "__main__":` 中，因为环境检查使用 `spawn` 子进程以避免父进程提前占用 GPU 上下文）：

```python
from lmdeploy import pipeline, PytorchEngineConfig

if __name__ == "__main__":
    pipe = pipeline(
        "Qwen/Qwen3.5-4B",
        backend_config=PytorchEngineConfig(tp=1, device_type="maca"),
    )
    response = pipe(["Shanghai is", "Please introduce China", "How are you?"])
    print(response)
```

对于 `Qwen/Qwen3.5-35B-A3B` 等 MoE 模型，可使用多卡张量并行（如 `tp=2` 或 `tp=4`）：

```python
if __name__ == "__main__":
    pipe = pipeline(
        "Qwen/Qwen3.5-35B-A3B",
        backend_config=PytorchEngineConfig(tp=2, device_type="maca"),
    )
```

> **提示（外部 Ray 集群）：** 单机多卡推理时，LMDeploy 会自动按本机可见沐曦 GPU 数量初始化本地 Ray 集群。如连接已启动的外部 Ray 集群（设置 `RAY_ADDRESS`），请在启动节点时显式声明卡数并保留设备可见性：
> `RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 ray start --head --num-gpus=8`

### VLM 推理

```python
from lmdeploy import pipeline, PytorchEngineConfig
from lmdeploy.vl import load_image

if __name__ == "__main__":
    pipe = pipeline(
        "Qwen/Qwen3.5-4B",
        backend_config=PytorchEngineConfig(tp=1, device_type="maca"),
    )
    image = load_image("https://raw.githubusercontent.com/open-mmlab/mmdeploy/main/tests/data/tiger.jpeg")
    response = pipe(("describe this image", image))
    print(response)
```

## 在线服务

### LLM / VLM 模型服务

```bash
lmdeploy serve api_server --backend pytorch --device maca Qwen/Qwen3.5-4B
```

### Intern-Decision-1.5 模型服务

```bash
lmdeploy serve api_server --backend pytorch --device maca --task intern-decision internlm/Sage-Decision-1.5-4B
```

## 使用命令行对话

```bash
lmdeploy chat Qwen/Qwen3.5-4B --backend pytorch --device maca
```
