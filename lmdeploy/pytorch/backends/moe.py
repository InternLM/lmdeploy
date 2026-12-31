# Copyright (c) OpenMMLab. All rights reserved.
import functools
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from .base import BuildSpec


class SoftmaxTopKImpl(ABC):
    """Softmax topk implementation api."""

    @staticmethod
    @functools.lru_cache
    def get_group_offsets(n_groups: int, group_size: int, device: str):
        group_offsets = (torch.arange(n_groups, device=device) * group_size).view(1, -1, 1)  # [1, n_groups, 1]
        return group_offsets

    def route_scores(self, scores: torch.Tensor):
        """Route pre-softmaxed scores to ``(topk_weights, topk_ids)``."""
        raise NotImplementedError

    def forward_logits(self, logits: torch.Tensor):
        """Compute FP32 softmax scores and route to ``(scores, topk_weights,
        topk_ids)``."""
        scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
        weights, ids = self.route_scores(scores)
        return scores, weights, ids

    @abstractmethod
    def forward(self, x: torch.Tensor):
        """forward."""
        raise NotImplementedError


@dataclass(frozen=True)
class SoftmaxTopKBuildSpec(BuildSpec[SoftmaxTopKImpl]):
    """Immutable requirements for constructing softmax top-k routing."""

    top_k: int
    dim: int = -1
    n_groups: int = -1
    renormalize: bool = False
    deterministic_tie_break: bool = False


class FusedMoEImpl(ABC):
    """Fused moe implementation."""

    def update_weights(self, gate_up_weights: torch.Tensor, down_weights: torch.Tensor):
        """Update weights."""
        return gate_up_weights, down_weights

    def ep_expert_list(self, world_size: int, rank: int):
        """Experts list of current rank."""
        raise NotImplementedError('Not Implemented.')

    @abstractmethod
    def forward(self,
                hidden_states: torch.Tensor,
                topk_weights: torch.Tensor,
                topk_ids: torch.LongTensor,
                gate_up_weights: torch.Tensor,
                down_weights: torch.Tensor,
                gate_up_bias: torch.Tensor = None,
                down_bias: torch.Tensor = None,
                expert_list: list[int] = None,
                act_func: Callable = None):
        """forward."""
        raise NotImplementedError


@dataclass(frozen=True)
class FusedMoEBuildSpec(BuildSpec[FusedMoEImpl]):
    """Immutable requirements for constructing a fused MoE operator."""

    top_k: int
    num_experts: int
    renormalize: bool
    hidden_dim: int
    ep_size: int
    ep_group: dist.ProcessGroup | None
    layer_idx: int
    output_dtype: torch.dtype
    num_max_dispatch_tokens_per_rank: int
    output_scale: float = 1.0
    fp32_acc: bool = False
    ffn_dim: int = 0
    gate_up_layout: str = 'gate_up'


class FusedMoEW8A8Impl(ABC):
    """Fused moe w8a8 implementation."""

    def update_weights(self, gate_up_weights: torch.Tensor, down_weights: torch.Tensor, gate_up_scale: torch.Tensor,
                       down_scale: torch.Tensor):
        """Update weights."""
        return gate_up_weights, down_weights, gate_up_scale, down_scale

    def ep_expert_list(self, world_size: int, rank: int):
        """Experts list of current rank."""
        raise NotImplementedError('Not Implemented.')

    @abstractmethod
    def forward(self,
                hidden_states: torch.Tensor,
                input_scale: torch.Tensor,
                topk_weights: torch.Tensor,
                topk_ids: torch.LongTensor,
                gate_up_weights: torch.Tensor,
                gate_up_scale: torch.Tensor,
                down_weights: torch.Tensor,
                down_scale: torch.Tensor,
                expert_list: list[int] = None):
        """forward."""
        raise NotImplementedError


@dataclass(frozen=True)
class FusedMoEW8A8BuildSpec(BuildSpec[FusedMoEW8A8Impl]):
    """Immutable requirements for constructing a W8A8 fused MoE operator."""

    top_k: int
    num_experts: int
    renormalize: bool
    output_dtype: torch.dtype
    quant_dtype: torch.dtype | None
    ep_size: int
    ep_group: dist.ProcessGroup | None
    act_func: Callable | None = None
    output_scale: float = 1.0

class FusedMoEStaticF8Impl(ABC):
    """Fused MoE static FP8 implementation."""

    def update_weights(
        self,
        gate_up_weights: torch.Tensor,
        gate_up_weight_scale: torch.Tensor,
        gate_up_input_scale: torch.Tensor,
        down_weights: torch.Tensor,
        down_weight_scale: torch.Tensor,
        down_input_scale: torch.Tensor,
    ):
        """Update weights and scales."""
        return (
            gate_up_weights,
            gate_up_weight_scale,
            gate_up_input_scale,
            down_weights,
            down_weight_scale,
            down_input_scale,
        )

    @abstractmethod
    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
        gate_up_weights: torch.Tensor,
        gate_up_weight_scale: torch.Tensor,
        gate_up_input_scale: torch.Tensor,
        down_weights: torch.Tensor,
        down_weight_scale: torch.Tensor,
        down_input_scale: torch.Tensor,
        expert_list: list[int] = None,
    ):
        """Forward."""
        raise NotImplementedError


@dataclass(frozen=True)
class FusedMoEStaticF8BuildSpec(BuildSpec[FusedMoEStaticF8Impl]):
    """Immutable requirements for constructing a static-FP8 fused MoE
    operator."""

    top_k: int
    num_experts: int
    renormalize: bool
    output_dtype: torch.dtype
    quant_dtype: torch.dtype


class FusedMoEW4A16Impl(ABC):
    """Compressed-tensors fused MoE W4A16 implementation."""

    @abstractmethod
    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
        gate_up_packed: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_packed: torch.Tensor,
        down_scale: torch.Tensor,
    ):
        """Run eager routed experts from packed INT4 weights."""
        raise NotImplementedError


@dataclass(frozen=True)
class FusedMoEW4A16BuildSpec(BuildSpec[FusedMoEW4A16Impl]):
    """Requirements for constructing compressed-tensors W4A16 MoE."""

    top_k: int
    num_experts: int
    renormalize: bool
    num_bits: int
    group_size: int
    hidden_dim: int
    ep_size: int
    ep_group: dist.ProcessGroup | None
    output_dtype: torch.dtype
    num_max_dispatch_tokens_per_rank: int
    layer_idx: int


class FusedMoEBlockedF8Impl(ABC):
    """Fused moe blocked f8 implementation."""

    def __init__(self):
        self.scale_fmt: str | None = None

    def update_weights(self, gate_up_weights: torch.Tensor, down_weights: torch.Tensor, gate_up_scale: torch.Tensor,
                       down_scale: torch.Tensor):
        """Update weights."""
        return gate_up_weights, down_weights, gate_up_scale, down_scale

    def ep_expert_list(self, world_size: int, rank: int):
        """Experts list of current rank."""
        raise NotImplementedError('Not Implemented.')

    def set_scale_fmt(self, scale_fmt: str | None):
        """Set scale fmt."""
        self.scale_fmt = scale_fmt

    @abstractmethod
    def forward(self,
                hidden_states: torch.Tensor,
                input_scale: torch.Tensor,
                topk_weights: torch.Tensor,
                topk_ids: torch.LongTensor,
                gate_up_weights: torch.Tensor,
                gate_up_scale: torch.Tensor,
                down_weights: torch.Tensor,
                down_scale: torch.Tensor,
                gate_up_bias: torch.Tensor = None,
                down_bias: torch.Tensor = None,
                expert_list: list[int] = None,
                act_func: Callable = None):
        """forward."""
        raise NotImplementedError


@dataclass(frozen=True)
class FusedMoEBlockedF8BuildSpec(BuildSpec[FusedMoEBlockedF8Impl]):
    """Immutable requirements for constructing a blocked-FP8 fused MoE
    operator."""

    top_k: int
    num_experts: int
    hidden_dim: int
    renormalize: bool
    block_size: int
    ep_size: int
    ep_group: dist.ProcessGroup | None
    output_dtype: torch.dtype
    fp8_dtype: torch.dtype
    num_max_dispatch_tokens_per_rank: int
    layer_idx: int
    act_func: Callable | None
    scale_fmt: str | None
    output_scale: float = 1.0
    fp32_acc: bool = False
    act_scale_fmt: str | None = None


class SharedMoECombineImpl(ABC):
    """Shared-expert combine with optional backend-fused routing and side-
    stream overlap."""

    @abstractmethod
    def combine(self, routed: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Combine routed and sigmoid-gated shared expert outputs in FP32."""
        raise NotImplementedError

    def combine_routes(self, down: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Reduce unreduced route outputs and combine with sigmoid-gated shared
        output in FP32."""
        routed = down.float().sum(dim=1).to(down.dtype)
        return self.combine(routed, shared, gate)

    def forward_routes(
        self,
        hidden_states: torch.Tensor,
        *,
        router_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        shared_expert_fn: Callable[[torch.Tensor], torch.Tensor],
        shared_gate_fn: Callable[[torch.Tensor], torch.Tensor],
        experts_impl: Any = None,
        gate_up_weight: torch.Tensor | None = None,
        gate_up_scale: torch.Tensor | None = None,
        down_weight: torch.Tensor | None = None,
        down_scale: torch.Tensor | None = None,
        router_weight: torch.Tensor | None = None,
        shared_gate_up_weight: torch.Tensor | None = None,
        shared_down_weight: torch.Tensor | None = None,
        shared_gate_weight: torch.Tensor | None = None,
        shared_down_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Run fused/side-stream routed+shared execution returning ``(down,
        shared, gate)``, or ``None``."""
        return None

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        router_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        experts_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        shared_expert_fn: Callable[[torch.Tensor], torch.Tensor],
        shared_gate_fn: Callable[[torch.Tensor], torch.Tensor],
        experts_impl: Any = None,
        gate_up_weight: torch.Tensor | None = None,
        gate_up_scale: torch.Tensor | None = None,
        down_weight: torch.Tensor | None = None,
        down_scale: torch.Tensor | None = None,
        router_weight: torch.Tensor | None = None,
        shared_gate_up_weight: torch.Tensor | None = None,
        shared_down_weight: torch.Tensor | None = None,
        shared_gate_weight: torch.Tensor | None = None,
        shared_down_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run routed + shared experts and combine into an FP32 tensor."""
        routes = self.forward_routes(
            hidden_states,
            router_fn=router_fn,
            shared_expert_fn=shared_expert_fn,
            shared_gate_fn=shared_gate_fn,
            experts_impl=experts_impl,
            gate_up_weight=gate_up_weight,
            gate_up_scale=gate_up_scale,
            down_weight=down_weight,
            down_scale=down_scale,
            router_weight=router_weight,
            shared_gate_up_weight=shared_gate_up_weight,
            shared_down_weight=shared_down_weight,
            shared_gate_weight=shared_gate_weight,
            shared_down_fn=shared_down_fn,
        )
        if routes is not None:
            down, shared, gate = routes
            return self.combine_routes(down, shared, gate)
        _, topk_weights, topk_ids = router_fn(hidden_states)
        routed = experts_fn(hidden_states, topk_weights, topk_ids)
        shared = shared_expert_fn(hidden_states)
        gate = shared_gate_fn(hidden_states)
        return self.combine(routed, shared, gate)

    def update_weights(
        self,
        router_w: torch.Tensor | None,
        shared_gu_w: torch.Tensor | None,
        shared_g_w: torch.Tensor | None,
        *,
        enable_pack: bool = True,
    ) -> None:
        """Pre-allocate or refresh optional packed projection buffers after
        weight loading."""

    def warm_streams(self, device: torch.device) -> None:
        """Pre-create any backend execution streams prior to CUDA graph
        capture."""

    def invalidate_packed_cache(self) -> None:
        """Drop any cached packed projection buffers owned by this
        implementation."""

    def release_graph_resources(self) -> None:
        """Release transient execution streams while preserving packed
        weights."""

    def release_resources(self) -> None:
        """Release any cached buffers and execution streams owned by this
        implementation."""
        self.invalidate_packed_cache()


@dataclass(frozen=True)
class SharedMoECombineBuildSpec(BuildSpec[SharedMoECombineImpl]):
    """Immutable requirements for constructing a shared-expert MoE combine
    operator."""

    num_experts: int
    top_k: int
    hidden_dim: int
    shared_ffn_dim: int


class FusedMoEV4FP4Impl(ABC):
    """DeepSeek-V4 FP4 fused MoE implementation API."""

    prefers_int32_topk_ids: bool = False

    @abstractmethod
    def update_weights(
        self,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
    ):
        """Update weights and scales."""
        raise NotImplementedError

    @abstractmethod
    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
    ):
        """Forward."""
        raise NotImplementedError


@dataclass(frozen=True)
class FusedMoEV4FP4BuildSpec(BuildSpec[FusedMoEV4FP4Impl]):
    """Immutable requirements for constructing a V4 FP4 fused MoE operator."""

    top_k: int
    num_experts: int
    hidden_dim: int
    ffn_dim: int
    expert_offset: int
    swiglu_limit: float
    scale_fmt: str | None
    ep_size: int
    ep_group: dist.ProcessGroup | None
    num_max_dispatch_tokens_per_rank: int
    enable_v41_mxfp4: bool = False
