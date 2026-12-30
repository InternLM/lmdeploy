# Copyright (c) OpenMMLab. All rights reserved.
# modify from:
# https://github.com/vllm-project/vllm/blob/main/vllm/attention/backends/abstract.py
import contextlib
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

import torch

from lmdeploy.pytorch.config import BackendConfig, CacheConfig, ModelConfig

from .cache import CacheBackend

ImplT = TypeVar('ImplT')


class BuildSpec(Generic[ImplT]):
    """Build request whose type parameter is the result interface."""


class OpsBackend(ABC):
    """Layer backend abstract."""

    @staticmethod
    @abstractmethod
    def get_name() -> str:
        """Get backend name."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def build_op(cls, spec: BuildSpec[ImplT], *, enable_deterministic: bool = False) -> ImplT:
        """Build a typed operator implementation."""
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_attention_metadata_cls():
        """Get attention metadata class."""
        raise NotImplementedError

    @staticmethod
    def get_v4_attention_metadata_cls():
        """Get V4 attention metadata class.

        Returns ``V4AttentionMetadata`` by default; backends with V4-specific
        pre-computation should override this to return their subclass.
        """
        from lmdeploy.pytorch.backends.attention import V4AttentionMetadata
        return V4AttentionMetadata

    @staticmethod
    @abstractmethod
    def get_k_block_shape(
        block_size: int,
        num_heads: int,
        head_size: int,
        dtype: torch.dtype,
    ) -> tuple[int, ...]:
        """Get block shape of k."""
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_v_block_shape(
        block_size: int,
        num_heads: int,
        head_size: int,
        dtype: torch.dtype,
    ) -> tuple[int, ...]:
        """Get block shape of v."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def get_cache_backend(cls) -> type[CacheBackend]:
        """Get the cache backend provider."""
        raise NotImplementedError

    @classmethod
    def update_step_context(cls, step_context):
        """Update StepContext for inference.

        attention meta should be built here.
        """
        return step_context

    @staticmethod
    @contextlib.contextmanager
    def model_build_context(ctx_mgr):
        """Open an optional backend-owned scope around model construction."""
        yield

    @classmethod
    def build_communicator(cls, cpu_group, device_group, dist_config, *, group_name='tp'):
        """Build a device communicator."""
        from .communicator import build_communicator
        return build_communicator(
            cpu_group=cpu_group,
            device_group=device_group,
            dist_config=dist_config,
            group_name=group_name,
        )

    @staticmethod
    def build_graph_runner(model: torch.nn.Module, model_config: ModelConfig, cache_config: CacheConfig,
                           backend_config: BackendConfig, device: torch.device):
        """Build graph runner."""
        from .graph_runner import GraphRunner
        return GraphRunner(model, model_config, cache_config, backend_config, device)

    @staticmethod
    def device_count():
        """Get num available devices."""
        return None

    @staticmethod
    def support_ray():
        """Support ray."""
        return False

    @staticmethod
    def build_moe_forward_dptp(gemm_func):
        from lmdeploy.pytorch.nn.moe.base import MoEForwardDPTP
        return MoEForwardDPTP(gemm_func)

    @staticmethod
    def apply_backend_policy(backend_config: BackendConfig, validate_device: bool = False):
        """Apply backend-specific runtime policy."""
        if backend_config.enable_batch_invariant:
            raise RuntimeError('Selected backend does not support enable_batch_invariant.')
