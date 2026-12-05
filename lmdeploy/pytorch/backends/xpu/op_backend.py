# Copyright (c) OpenMMLab. All rights reserved.
import torch

from lmdeploy.pytorch.config import BackendConfig, CacheConfig, ModelConfig

from ..cuda import CudaOpsBackend


class XpuOpsBackend(CudaOpsBackend):
    """Intel XPU backend.

    XPU runs the CUDA backend's Triton kernels through triton-xpu. The CUDA-only libraries that backend can use
    (FlashAttention-3, FlashMLA, DeepGEMM) are unavailable on XPU, so it selects its Triton implementations.
    """

    @staticmethod
    def get_name() -> str:
        """Backend name."""
        return 'xpu'

    @staticmethod
    def build_graph_runner(model: torch.nn.Module, model_config: ModelConfig, cache_config: CacheConfig,
                           backend_config: BackendConfig, device: torch.device):
        """Build graph runner.

        Graph capture is not supported on XPU yet, so the model runs eagerly.
        """
        from ..graph_runner import GraphRunner
        return GraphRunner(model, model_config, cache_config, backend_config, device)

    @staticmethod
    def device_count():
        """Get num available devices."""
        return torch.xpu.device_count()

    @staticmethod
    def support_ray():
        """Support ray."""
        return False
