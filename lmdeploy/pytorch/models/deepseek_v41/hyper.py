# Copyright (c) 2023 DeepSeek. MIT License; adapted from
# DeepSeek-V4.1-Flash-1017/inference/kernel.py and inference/model.py.
"""V4.1 delayed hyper-connection coefficients and Sinkhorn mixing."""

import torch
import torch.nn.functional as F
from torch import nn


def split_sinkhorn(mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
                   hc_mult: int, iterations: int, eps: float):
    if mixes.size(-1) != (2 + hc_mult) * hc_mult or scale.shape != (3,):
        raise ValueError('Invalid V4.1 hyper-connection coefficient shapes.')
    values = mixes.float() * torch.cat((scale[:1].expand(hc_mult),
                                       scale[1:2].expand(hc_mult),
                                       scale[2:3].expand(hc_mult * hc_mult))) + base.float()
    pre = values[..., :hc_mult].sigmoid() + eps
    post = 2 * values[..., hc_mult:2 * hc_mult].sigmoid()
    comb = values[..., 2 * hc_mult:].unflatten(-1, (hc_mult, hc_mult))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


class V41HyperConnection(nn.Module):
    """Produce a sublayer's coefficients for the following sublayer."""

    def __init__(self, dim: int, hc_mult: int, iterations: int, eps: float,
                 norm_eps: float, device=None):
        super().__init__()
        self.hc_mult = hc_mult
        self.iterations = iterations
        self.eps = eps
        self.norm_eps = norm_eps
        width = (2 + hc_mult) * hc_mult
        self.fn = nn.Parameter(torch.empty(width, hc_mult * dim,
                                            dtype=torch.float32, device=device),
                               requires_grad=False)
        self.base = nn.Parameter(torch.empty(width, dtype=torch.float32,
                                              device=device), requires_grad=False)
        self.scale = nn.Parameter(torch.empty(3, dtype=torch.float32,
                                               device=device), requires_grad=False)

    def coefficients(self, x: torch.Tensor):
        flat = x.flatten(-2).float()
        inv = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(flat, self.fn) * inv
        return split_sinkhorn(mixes, self.scale, self.base,
                              self.hc_mult, self.iterations, self.eps)

    @staticmethod
    def pre(x: torch.Tensor, weights: torch.Tensor):
        return (x.float() * weights.unsqueeze(-1)).sum(dim=-2).to(x.dtype)

    @staticmethod
    def post(x: torch.Tensor, residual: torch.Tensor,
             post: torch.Tensor, comb: torch.Tensor):
        mixed = torch.einsum('...ij,...id->...jd', comb, residual.float())
        return (mixed + post.unsqueeze(-1) * x.float().unsqueeze(-2)).to(x.dtype)


def identity_pre(x: torch.Tensor, hc_mult: int):
    weights = torch.zeros((*x.shape[:-2], hc_mult), dtype=torch.float32,
                          device=x.device)
    weights[..., 0] = 1
    return weights
