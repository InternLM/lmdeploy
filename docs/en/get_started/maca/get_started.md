# MetaX MACA

LMDeploy supports MetaX GPUs (e.g., MetaX C500 / C550) natively through the PyTorch engine (`device_type="maca"`), without requiring `dlinfer`.
Please read the original [Get Started](../get_started.md) guide before reading this tutorial.

## Recommended Environment (`mc3.10.3.1` + PyTorch 2.13 + Python 3.12)

Use a MetaX MACA `mc3.10.3.1+` container/driver stack with Python 3.12 and install the pinned MetaX wheel set:

```bash
pip install --extra-index-url https://repos.metax-tech.com/r/maca-pypi/simple \
    -c requirements/maca_mc3_10_3_constraints.txt \
    torch torchvision triton mcoplib flash_attn flash-linear-attention causal_conv1d
LMDEPLOY_TARGET_DEVICE=maca pip install --no-build-isolation --no-deps -e .
```

## Offline batch inference

### LLM & Qwen3.5 inference

Set `device_type="maca"` in `PytorchEngineConfig` (wrap scripts in `if __name__ == "__main__":` because LMDeploy's environment checker uses `spawn` to avoid holding a parent GPU context before multi-GPU TP initialization):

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

For large MoE models such as `Qwen/Qwen3.5-35B-A3B`, set `tp=2` or `tp=4`:

```python
if __name__ == "__main__":
    pipe = pipeline(
        "Qwen/Qwen3.5-35B-A3B",
        backend_config=PytorchEngineConfig(tp=2, device_type="maca"),
    )
```

> **Note (External Ray Cluster):** For standalone single-node TP runs, LMDeploy starts a local Ray cluster automatically with detected MetaX GPUs. If connecting to an externally started Ray cluster (`RAY_ADDRESS=...`), start Ray with explicit GPU counts and device visibility preservation:
> `RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 ray start --head --num-gpus=8`

### VLM inference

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

## Online serving

### Serve an LLM / VLM model

```bash
lmdeploy serve api_server --backend pytorch --device maca Qwen/Qwen3.5-4B
```

### Serve Intern-Decision-1.5

```bash
lmdeploy serve api_server --backend pytorch --device maca --task intern-decision internlm/Sage-Decision-1.5-4B
```

## Inference with Command line Interface

```bash
lmdeploy chat Qwen/Qwen3.5-4B --backend pytorch --device maca
```
