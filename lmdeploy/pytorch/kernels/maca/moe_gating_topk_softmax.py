# Copyright (c) OpenMMLab. All rights reserved.
"""MoE gating top-k softmax kernel for MACA."""

from functools import lru_cache

import torch

from .utils import has_mcoplib


@lru_cache(maxsize=1)
def _mcoplib_topk_softmax_arity() -> int:
    schema = torch.ops._moe_C.topk_softmax._schemas.get('')
    if schema is None:
        return 4
    return len(schema.arguments)


def moe_gating_topk_softmax(
    router_logits: torch.Tensor,
    topk: int,
    renormalize: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute top-k softmax routing weights and expert indices."""
    orig_shape = router_logits.shape[:-1]
    logits_2d = router_logits.reshape(-1, router_logits.size(-1))
    num_tokens = logits_2d.size(0)

    if num_tokens == 0:
        empty_w = torch.empty((*orig_shape, topk), dtype=torch.float32, device=router_logits.device)
        empty_i = torch.empty((*orig_shape, topk), dtype=torch.int64, device=router_logits.device)
        return empty_w, empty_i

    if has_mcoplib() and logits_2d.size(-1) <= 256:
        topk_weights = torch.empty((num_tokens, topk), dtype=torch.float32, device=router_logits.device)
        topk_ids = torch.empty((num_tokens, topk), dtype=torch.int32, device=router_logits.device)
        token_expert_indices = torch.empty_like(topk_ids)
        arity = _mcoplib_topk_softmax_arity()
        logits_f32 = logits_2d.float().contiguous()
        if arity >= 7:
            torch.ops._moe_C.topk_softmax(
                topk_weights, topk_ids, token_expert_indices, logits_f32, renormalize, None, None
            )
        elif arity >= 5:
            torch.ops._moe_C.topk_softmax(
                topk_weights, topk_ids, token_expert_indices, logits_f32, renormalize
            )
        else:
            torch.ops._moe_C.topk_softmax(topk_weights, topk_ids, token_expert_indices, logits_f32)
            if renormalize:
                topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        return topk_weights.reshape(*orig_shape, topk), topk_ids.to(torch.int64).reshape(*orig_shape, topk)

    probs = torch.softmax(logits_2d.float(), dim=-1)
    topk_weights, topk_ids = torch.topk(probs, k=topk, dim=-1)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_weights.reshape(*orig_shape, topk), topk_ids.reshape(*orig_shape, topk)
