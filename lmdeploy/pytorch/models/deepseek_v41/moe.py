# Copyright (c) 2023 DeepSeek. MIT License; adapted from
# DeepSeek-V4.1-Flash-1017/inference/model.py (Gate).
"""V4.1 expert routing, including image-span correction bias."""

import torch
import torch.nn.functional as F
from torch import nn

from lmdeploy.pytorch.models.deepseek_v4 import Expert
from lmdeploy.pytorch.nn.moe import FusedMoEV4FP4


class V41Gate(nn.Module):
    """Select experts with VL-specific bias, weight with unbiased scores."""

    def __init__(self, dim: int, n_experts: int, topk: int,
                 score_func: str, route_scale: float,
                 norm_topk_prob: bool = True, gate_temp: float = 1.0,
                 vision_enabled: bool = True, device=None):
        super().__init__()
        if not 0 < topk <= n_experts or gate_temp <= 0:
            raise ValueError('Invalid V4.1 expert router geometry.')
        self.topk = topk
        self.score_func = score_func
        self.route_scale = route_scale
        self.norm_topk_prob = norm_topk_prob
        self.gate_temp = gate_temp
        self.weight = nn.Parameter(torch.empty(n_experts, dim, device=device),
                                   requires_grad=False)
        self.bias = nn.Parameter(torch.empty(n_experts, dtype=torch.float32,
                                              device=device), requires_grad=False)
        self.bias_vl = (nn.Parameter(torch.empty(n_experts, dtype=torch.float32,
                                                 device=device), requires_grad=False)
                        if vision_enabled else None)

    def forward(self, x: torch.Tensor, image_mask: torch.Tensor | None = None):
        if x.ndim != 2 or (image_mask is not None and image_mask.shape != x.shape[:1]):
            raise ValueError('V4.1 gate expects flat tokens and an optional token mask.')
        scores = F.linear(x.float(), self.weight.float()) / self.gate_temp
        if self.score_func == 'softmax':
            scores = scores.softmax(dim=-1)
        elif self.score_func == 'sigmoid':
            scores = scores.sigmoid()
        elif self.score_func == 'sqrtsoftplus':
            scores = F.softplus(scores).sqrt()
        else:
            raise ValueError(f'Unsupported V4.1 router score function: {self.score_func}.')
        bias = self.bias
        if image_mask is not None and self.bias_vl is not None:
            bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl, bias)
        indices = (scores + bias).topk(self.topk, dim=-1).indices
        weights = scores.gather(-1, indices)
        if self.norm_topk_prob and self.topk > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return weights * self.route_scale, indices


class V41MoE(nn.Module):
    """FP4 routed experts plus the checkpoint's shared expert."""

    def __init__(self, config, n_experts: int | None = None,
                 topk: int | None = None, dtype=torch.bfloat16, device=None):
        super().__init__()
        n_experts = n_experts or config.n_routed_experts
        topk = topk or config.num_experts_per_tok
        self.dim = config.hidden_size
        self.gate = V41Gate(self.dim, n_experts, topk,
                             config.scoring_func, config.routed_scaling_factor,
                             norm_topk_prob=config.norm_topk_prob,
                             gate_temp=getattr(config, 'gate_temp', 1.),
                             vision_enabled=True, device=device)
        self.experts = FusedMoEV4FP4(self.dim, config.moe_intermediate_size,
                                     n_experts, topk, swiglu_limit=config.swiglu_limit,
                                     device=device)
        self.shared_experts = Expert(config, self.dim, config.moe_intermediate_size,
                                     swiglu_limit=config.swiglu_limit,
                                     dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, image_mask: torch.Tensor | None = None):
        shape = x.shape
        tokens = x.reshape(-1, self.dim)
        mask = None if image_mask is None else image_mask.reshape(-1)
        weights, indices = self.gate(tokens, mask)
        return (self.experts(tokens, weights, indices) + self.shared_experts(tokens)).reshape(shape)
