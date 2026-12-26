# Copyright (c) OpenMMLab. All rights reserved.
"""Native MACA Mixture-of-Experts operator implementations."""

from collections.abc import Callable

import torch

from ..default.moe import DefaultSoftmaxTopKImpl
from ..moe import FusedMoEBuildSpec, FusedMoEImpl


class MacaSoftmaxTopKImpl(DefaultSoftmaxTopKImpl):
    """MACA softmax top-k router using mcoplib fast path for single-group
    routing."""

    def forward(self, x: torch.Tensor):
        if self.n_groups > 0 or self.dim not in (-1, x.dim() - 1) or not x.is_cuda:
            return super().forward(x)

        from lmdeploy.pytorch.kernels.maca.moe_gating_topk_softmax import moe_gating_topk_softmax

        return moe_gating_topk_softmax(x, self.top_k, renormalize=False)


class MacaFusedMoEImpl(FusedMoEImpl):
    """Native MACA Triton + mcoplib fused MoE implementation."""

    def __init__(
        self,
        top_k: int,
        num_experts: int,
        renormalize: bool = False,
        output_scale: float = 1.0,
        fp32_acc: bool = False,
    ):
        self.top_k = top_k
        self.num_experts = num_experts
        self.renormalize = renormalize
        self.output_scale = output_scale
        self.fp32_acc = fp32_acc

    def update_weights(self, gate_up_weights: torch.Tensor, down_weights: torch.Tensor):
        return gate_up_weights.contiguous(), down_weights.contiguous()

    def ep_expert_list(self, world_size: int, rank: int):
        """Experts list owned by the current EP rank."""
        num_experts = self.num_experts
        expert_per_rank = (num_experts + world_size - 1) // world_size
        first_expert = rank * expert_per_rank
        last_expert = min(first_expert + expert_per_rank, num_experts)
        return list(range(first_expert, last_expert))

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
        gate_up_weights: torch.Tensor,
        down_weights: torch.Tensor,
        gate_up_bias: torch.Tensor | None = None,
        down_bias: torch.Tensor | None = None,
        expert_list: list[int] | None = None,
        act_func: Callable | None = None,
    ) -> torch.Tensor:
        from lmdeploy.pytorch.kernels.maca.fused_moe import fused_moe

        expert_offset = 0
        num_experts = None
        if expert_list is not None and len(expert_list) != self.num_experts:
            expert_offset = expert_list[0]
            num_experts = self.num_experts

        return fused_moe(
            hidden_states=hidden_states,
            w1=gate_up_weights,
            w2=down_weights,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            topk=self.top_k,
            w1_bias=gate_up_bias,
            w2_bias=down_bias,
            expert_offset=expert_offset,
            num_experts=num_experts,
            renormalize=self.renormalize,
            act_func=act_func,
            output_scale=self.output_scale,
            fp32_acc=self.fp32_acc,
        )


def _build_fused_moe(spec: FusedMoEBuildSpec) -> FusedMoEImpl:
    """Build a native MACA fused MoE implementation."""
    if spec.ep_size > 1:
        raise NotImplementedError('MACA FusedMoE does not support expert parallelism (ep_size > 1) yet.')
    return MacaFusedMoEImpl(
        top_k=spec.top_k,
        num_experts=spec.num_experts,
        renormalize=spec.renormalize,
        output_scale=spec.output_scale,
        fp32_acc=spec.fp32_acc,
    )
