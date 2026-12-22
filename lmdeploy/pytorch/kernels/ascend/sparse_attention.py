# Copyright (c) OpenMMLab. All rights reserved.
import os

from torch import Tensor

from . import ops as ext_ops


def _zero_rope_cache(key_cache: Tensor) -> Tensor:
    # NoPE layers share the KV allocation. Keep the graph operand alive for
    # that allocation's lifetime, including when another engine is started.
    storage = key_cache.untyped_storage()
    shape = (*key_cache.shape[:-1], 64)
    buffers = getattr(storage, '_lmdeploy_zero_rope', None)
    if buffers is None:
        buffers = storage._lmdeploy_zero_rope = {}
    key = (shape, key_cache.dtype)
    if key not in buffers:
        buffers[key] = key_cache.new_zeros(shape)
    return buffers[key]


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
    *,
    sparse_block_size: int = 1,
) -> Tensor:
    """Run Ascend sparse MLA attention over split noPE and RoPE caches."""
    if query.size(-1) < value_head_size:
        raise ValueError('sparse MLA query is narrower than its latent dimension')
    if sparse_indices.dim() == 2:
        sparse_indices = sparse_indices.unsqueeze(1)
    if sparse_indices.dim() != 3 or sparse_indices.size(1) != 1:
        raise ValueError(f"sparse indices must have shape [tokens, 1, topk], got {tuple(sparse_indices.shape)}")

    q_nope = query[..., :value_head_size].contiguous()
    if query.size(-1) == value_head_size and os.getenv('LMDEPLOY_ASCEND_NOPE_SFA') == '1':
        q_rope = key_rope = None
    elif query.size(-1) == value_head_size:
        q_rope = query.new_zeros((*query.shape[:-1], 64))
        key_rope = _zero_rope_cache(key_cache)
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
        sparse_block_size=sparse_block_size,
    )
    if attn_output is not None:
        attn_output.copy_(output)
        return attn_output
    return output
