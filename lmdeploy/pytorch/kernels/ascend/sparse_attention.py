# Copyright (c) OpenMMLab. All rights reserved.
from functools import lru_cache

import torch
from torch import Tensor

from . import ops as ext_ops


@lru_cache(maxsize=1)
def _zero_rope_cache(shape, dtype, device):
    # Sparse MLA expects a 64-wide RoPE operand even on a NoPE model.
    return torch.zeros((*shape, 64), dtype=dtype, device=device)


def sparse_attention_fwd(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    sparse_indices: Tensor,
    block_table: Tensor,
    actual_seq_lengths_q: Tensor,
    kv_seqlens: Tensor,
    value_head_size: int,
    softmax_scale: float,
    attn_output: Tensor = None,
) -> Tensor:
    """Run Ascend sparse MLA attention over split noPE and RoPE caches."""
    if query.size(-1) < value_head_size:
        raise ValueError('sparse MLA query is narrower than its latent dimension')
    if sparse_indices.dim() == 2:
        sparse_indices = sparse_indices.unsqueeze(1)
    if sparse_indices.dim() != 3 or sparse_indices.size(1) != 1:
        raise ValueError(f"sparse indices must have shape [tokens, 1, topk], got {tuple(sparse_indices.shape)}")

    q_nope = query[..., :value_head_size].contiguous()
    if query.size(-1) == value_head_size:
        q_rope = query.new_zeros((*query.shape[:-1], 64))
        key_rope = _zero_rope_cache(key_cache.shape[:-1], key_cache.dtype, key_cache.device)
    else:
        q_rope = query[..., value_head_size:].contiguous()
        key_rope = key_cache

    output = ext_ops.sparse_flash_attention(
        q_nope,
        value_cache,
        value_cache,
        sparse_indices,
        softmax_scale,
        block_table=block_table,
        actual_seq_lengths_query=actual_seq_lengths_q,
        kv_seqlens=kv_seqlens,
        query_rope=q_rope,
        key_rope=key_rope,
    )
    if attn_output is not None:
        attn_output.copy_(output)
        return attn_output
    return output
