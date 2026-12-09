# Copyright (c) OpenMMLab. All rights reserved.
"""Numerically stable V4.1 sparse attention reference with learned sink."""

import torch


def sparse_attention(query: torch.Tensor, kv: torch.Tensor,
                     valid: torch.Tensor, sink: torch.Tensor, scale: float) -> torch.Tensor:
    """Attend over gathered KV and an implicit zero-valued sink position.

    query: [N,H,D], kv: [N,K,D], valid: [N,K], sink: [H].
    """
    if query.ndim != 3 or kv.ndim != 3 or valid.shape != kv.shape[:2]:
        raise ValueError('Invalid sparse attention query, KV or mask shape.')
    if query.size(0) != kv.size(0) or query.size(2) != kv.size(2) or sink.shape != (query.size(1),):
        raise ValueError('Sparse attention head dimensions differ.')
    if kv.size(1) == 0:
        return torch.zeros_like(query)
    logits = torch.einsum('nhd,nkd->nhk', query.float(), kv.float()) * scale
    logits = logits.masked_fill(~valid.unsqueeze(1), -torch.inf)
    maximum = torch.maximum(logits.amax(dim=-1), sink.float().unsqueeze(0))
    weights = torch.exp(logits - maximum.unsqueeze(-1))
    denominator = weights.sum(dim=-1) + torch.exp(sink.float().unsqueeze(0) - maximum)
    output = torch.einsum('nhk,nkd->nhd', weights, kv.float()) / denominator.unsqueeze(-1)
    return output.to(query.dtype)
