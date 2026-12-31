# Copyright (c) OpenMMLab. All rights reserved.
from collections.abc import Callable

import torch
import torch.nn.functional as F

from ..moe import (
    FusedMoEBlockedF8Impl,
    FusedMoEImpl,
    SharedMoECombineImpl,
    SoftmaxTopKImpl,
)


class DefaultSoftmaxTopKImpl(SoftmaxTopKImpl):
    """Pure-PyTorch softmax top-k routing implementation."""

    def __init__(
        self,
        top_k: int,
        dim: int = -1,
        n_groups: int = -1,
        renormalize: bool = False,
        deterministic_tie_break: bool = False,
    ):
        self.top_k = top_k
        self.dim = dim
        self.n_groups = n_groups
        self.renormalize = renormalize
        self.deterministic_tie_break = deterministic_tie_break
        assert self.top_k % self.n_groups == 0, f'{self.top_k} cannot be divided by {self.n_groups}'

    def route_scores(self, scores: torch.Tensor):
        """Route pre-softmaxed FP32 scores to ``(topk_weights, topk_ids)``."""
        if self.n_groups > 0:
            assert scores.shape[
                self.
                dim] % self.n_groups == 0, f'{scores.shape[self.dim]} cannot be divided by {self.n_groups}'
            per_group_top_k = self.top_k // self.n_groups
            group_size = scores.shape[self.dim] // self.n_groups
            group_offsets = self.get_group_offsets(self.n_groups, group_size, scores.device)
            grouped = scores.unflatten(self.dim, (self.n_groups, group_size))
            if self.deterministic_tie_break:
                sorted_w, sorted_i = grouped.sort(dim=-1, descending=True, stable=True)
                topk_weights = sorted_w[..., :per_group_top_k]
                topk_ids = sorted_i[..., :per_group_top_k]
            else:
                topk_weights, topk_ids = torch.topk(grouped, per_group_top_k, dim=-1)
            topk_ids = (topk_ids + group_offsets).flatten(-2, -1)
            topk_weights = topk_weights.flatten(-2, -1)
        elif self.deterministic_tie_break:
            weights, indices = scores.sort(dim=self.dim, descending=True, stable=True)
            topk_weights = weights.narrow(self.dim, 0, self.top_k)
            topk_ids = indices.narrow(self.dim, 0, self.top_k)
        else:
            topk_weights, topk_ids = torch.topk(scores, self.top_k, dim=self.dim)
        if self.renormalize:
            topk_weights = topk_weights / topk_weights.sum(dim=self.dim, keepdim=True)
        return topk_weights, topk_ids

    def forward_logits(self, logits: torch.Tensor):
        """Compute FP32 softmax scores and route to ``(scores, topk_weights,
        topk_ids)``."""
        scores = torch.softmax(logits, dim=self.dim, dtype=torch.float32)
        topk_weights, topk_ids = self.route_scores(scores)
        return scores, topk_weights, topk_ids

    def forward(self, x: torch.Tensor):
        """Apply softmax and route logits to ``(topk_weights, topk_ids)``."""
        routing_weights = torch.softmax(x, dim=self.dim, dtype=torch.float32)
        return self.route_scores(routing_weights)


class DefaultSharedMoECombineImpl(SharedMoECombineImpl):
    """Pure-PyTorch FP32 shared-expert combine implementation."""

    def __init__(self, num_experts: int, top_k: int, hidden_dim: int, shared_ffn_dim: int):
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_dim = hidden_dim
        self.shared_ffn_dim = shared_ffn_dim

    def combine(self, routed: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Keep the sigmoid and shared/routed sum in FP32."""
        return torch.addcmul(routed.float(), shared.float(), gate.float().sigmoid())


def _ep_expert_list(num_experts: int, world_size: int, rank: int) -> list[int]:
    expert_per_rank = (num_experts + world_size - 1) // world_size
    first_expert = rank * expert_per_rank
    last_expert = min(first_expert + expert_per_rank, num_experts)
    return list(range(first_expert, last_expert))


class DefaultFusedMoEImpl(FusedMoEImpl):
    """Pure-PyTorch reference fused MoE implementation."""

    def __init__(
        self,
        top_k: int,
        num_experts: int,
        renormalize: bool = False,
        output_scale: float = 1.0,
        fp32_acc: bool = False,
        gate_up_layout: str = 'gate_up',
    ):
        self.top_k = top_k
        self.num_experts = num_experts
        self.renormalize = renormalize
        self.output_scale = output_scale
        self.fp32_acc = fp32_acc
        self.gate_up_layout = gate_up_layout

    def ep_expert_list(self, world_size: int, rank: int):
        """Experts list of current rank."""
        return _ep_expert_list(self.num_experts, world_size, rank)

    def load_gate_up(self, param: torch.Tensor, loaded_weight: torch.Tensor):
        """Load fused gate/up weights, applying 32-row up/gate interleave when
        configured."""
        if self.gate_up_layout != 'interleaved_up_gate_32' or param.shape[1] % 64 != 0:
            from lmdeploy.pytorch.weight_loader.model_weight_loader import default_weight_loader

            return default_weight_loader(param, loaded_weight)
        if param.shape != loaded_weight.shape:
            raise ValueError(f'Expected gate/up weight {tuple(param.shape)}, got {tuple(loaded_weight.shape)}')
        experts, width, hidden = param.shape
        groups = width // 64
        target = param.data.view(experts, groups, 2, 32, hidden)
        gate, up = loaded_weight.chunk(2, dim=1)
        target[:, :, 0].copy_(up.unflatten(1, (groups, 32)))
        target[:, :, 1].copy_(gate.unflatten(1, (groups, 32)))

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
        gate_up_weights: torch.Tensor,
        down_weights: torch.Tensor,
        gate_up_bias: torch.Tensor = None,
        down_bias: torch.Tensor = None,
        expert_list: list[int] = None,
        act_func: Callable = None,
    ):
        """Evaluate routed experts in pure PyTorch."""
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, orig_shape[-1])
        tokens = x.size(0)
        if tokens == 0:
            return torch.empty_like(hidden_states)

        weights = topk_weights.float()
        if self.renormalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        expert_offset = 0
        if expert_list is not None and len(expert_list) != self.num_experts:
            expert_offset = expert_list[0]
        num_local = gate_up_weights.shape[0]

        out = torch.zeros((tokens, down_weights.shape[1]), device=x.device, dtype=torch.float32)
        for expert_id in topk_ids.reshape(-1).unique().tolist():
            local_id = int(expert_id) - expert_offset
            if local_id < 0 or local_id >= num_local:
                continue
            tok_idx, slot_idx = torch.where(topk_ids == expert_id)
            if tok_idx.numel() == 0:
                continue
            x_e = x.index_select(0, tok_idx)
            b1 = None if gate_up_bias is None else gate_up_bias[local_id]
            gu = F.linear(x_e, gate_up_weights[local_id], b1)
            if act_func is not None:
                act = act_func(gu)
            elif self.gate_up_layout == 'interleaved_up_gate_32' and gu.size(-1) % 64 == 0:
                unpacked = gu.unflatten(-1, (-1, 2, 32))
                up = unpacked[..., 0, :].flatten(-2)
                gate = unpacked[..., 1, :].flatten(-2)
                act = F.silu(gate.float()).to(up.dtype) * up
            else:
                gate, up = gu.chunk(2, dim=-1)
                act = F.silu(gate.float()).to(up.dtype) * up
            b2 = None if down_bias is None else down_bias[local_id]
            down = F.linear(act, down_weights[local_id], b2)
            out.index_add_(0, tok_idx, down.float() * weights[tok_idx, slot_idx].unsqueeze(-1))

        if self.output_scale != 1.0:
            out = out * self.output_scale
        return out.to(hidden_states.dtype).reshape(*orig_shape[:-1], down_weights.shape[1])


def _dequant_blocked_fp8(weight: torch.Tensor, scale: torch.Tensor, block_size: int) -> torch.Tensor:
    out_features, in_features = weight.shape
    expanded = scale.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)
    return weight.float() * expanded[:out_features, :in_features].float()


class DefaultFusedMoEBlockedF8Impl(FusedMoEBlockedF8Impl):
    """Pure-PyTorch reference blocked-FP8 fused MoE implementation."""

    def __init__(
        self,
        top_k: int,
        num_experts: int,
        renormalize: bool = False,
        block_size: int = 128,
        out_dtype: torch.dtype = torch.float16,
        output_scale: float = 1.0,
        fp32_acc: bool = False,
        act_scale_fmt: str | None = None,
    ):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.renormalize = renormalize
        self.block_size = block_size
        self.out_dtype = out_dtype
        self.output_scale = output_scale
        self.fp32_acc = fp32_acc
        self.act_scale_fmt = act_scale_fmt

    def ep_expert_list(self, world_size: int, rank: int):
        """Experts list of current rank."""
        return _ep_expert_list(self.num_experts, world_size, rank)

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
        gate_up_weights: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weights: torch.Tensor,
        down_scale: torch.Tensor,
        gate_up_bias: torch.Tensor = None,
        down_bias: torch.Tensor = None,
        expert_list: list[int] = None,
        act_func: Callable = None,
    ):
        """Dequantize touched experts in FP32 and evaluate routed MoE in pure
        PyTorch."""
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, orig_shape[-1])
        tokens = x.size(0)
        if tokens == 0:
            return torch.empty_like(hidden_states)

        weights = topk_weights.float()
        if self.renormalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        expert_offset = 0
        if expert_list is not None and len(expert_list) != self.num_experts:
            expert_offset = expert_list[0]
        num_local = gate_up_weights.shape[0]

        out = torch.zeros((tokens, down_weights.shape[1]), device=x.device, dtype=torch.float32)
        for expert_id in topk_ids.reshape(-1).unique().tolist():
            local_id = int(expert_id) - expert_offset
            if local_id < 0 or local_id >= num_local:
                continue
            tok_idx, slot_idx = torch.where(topk_ids == expert_id)
            if tok_idx.numel() == 0:
                continue
            x_e = x.index_select(0, tok_idx).float()
            w1 = _dequant_blocked_fp8(gate_up_weights[local_id], gate_up_scale[local_id], self.block_size)
            b1 = None if gate_up_bias is None else gate_up_bias[local_id].float()
            gu = F.linear(x_e, w1, b1)
            if act_func is not None:
                act = act_func(gu.to(hidden_states.dtype)).float()
            else:
                gate, up = gu.chunk(2, dim=-1)
                act = F.silu(gate) * up
            w2 = _dequant_blocked_fp8(down_weights[local_id], down_scale[local_id], self.block_size)
            b2 = None if down_bias is None else down_bias[local_id].float()
            down = F.linear(act, w2, b2)
            out.index_add_(0, tok_idx, down * weights[tok_idx, slot_idx].unsqueeze(-1))

        if self.output_scale != 1.0:
            out = out * self.output_scale
        return out.to(hidden_states.dtype).reshape(*orig_shape[:-1], down_weights.shape[1])
