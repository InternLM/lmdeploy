# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend prefill and decode selection for GLM's BF16 KPool indexer."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class KPoolPrefill:
    query_ends: torch.Tensor
    pool_counts: torch.Tensor
    tails: torch.Tensor
    block_table: torch.Tensor
    visible: torch.Tensor

    @classmethod
    def build(cls, metadata, pool_size, tokens):
        # CANN versions on A3 may overrun the TND output on zero-work input.
        # Choose the portable path once per step if any request has no pool.
        q_lens = metadata.q_seqlens.tolist()
        kv_lens = metadata.kv_seqlens.tolist()
        if (not q_lens or tokens != sum(q_lens) or len(q_lens) != len(kv_lens)
                or any(q <= 0 or k < max(q, pool_size) for q, k in zip(q_lens, kv_lens))):
            return None
        lengths = metadata.kv_seqlens.to(torch.int64)
        query_ends = metadata.q_seqlens.cumsum(0, dtype=torch.int64)
        request = torch.arange(len(q_lens), dtype=torch.int32, device=lengths.device)
        request = request.repeat_interleave(metadata.q_seqlens, output_size=tokens)
        visible = (lengths - query_ends).to(torch.int32)[request.long()]
        visible = visible + torch.arange(1, tokens + 1, dtype=torch.int32, device=lengths.device)
        return cls(
            query_ends,
            torch.div(lengths, pool_size, rounding_mode='floor'),
            lengths.remainder(pool_size),
            metadata.block_offsets.to(torch.int32).contiguous(),
            visible,
        )

    @classmethod
    def build_decode(cls, kv_lengths, block_table, width, pool_size):
        """Keep MTP visibility live during graph replay, including padding."""
        lengths = kv_lengths.to(torch.int64)
        safe_lengths = lengths.clamp_min(pool_size)
        requests = lengths.numel()
        offsets = torch.arange(1, width + 1, device=lengths.device, dtype=torch.int64)
        visible = (lengths[:, None] - width + offsets).clamp_min(0).to(torch.int32).flatten()
        # CANN needs a valid pool even for padded graph rows. The final pack
        # uses the actual causal positions, so empty rows still yield all -1.
        safe_table = block_table.masked_fill(lengths[:, None] < pool_size, 0).to(torch.int32)
        return cls(
            torch.arange(width, width * (requests + 1), width, device=lengths.device, dtype=torch.int64),
            safe_lengths // pool_size,
            safe_lengths % pool_size,
            safe_table,
            visible,
        )


@triton.jit
def _pack_causal_tail(indices, visible, output, TOPK: tl.constexpr, POOL: tl.constexpr,
                      TILE: tl.constexpr, pool_output=None):
    # PoolKeyIndexer returns closed pools. Fill each row's unfinished pool
    # immediately after selected history, using the original query positions.
    row = tl.program_id(0)
    cols = tl.arange(0, TILE)
    length = tl.load(visible + row)
    tail_start = length // POOL * POOL
    history = tl.minimum(tail_start, TOPK)
    width = TOPK + POOL - 1
    offset = row * width + cols
    selected = tl.load(indices + offset, cols < history, other=-1)
    tail_offset = cols - history
    value = tl.where((tail_offset >= 0) & (tail_offset < length - tail_start),
                     tail_start + tail_offset, selected)
    tl.store(output + offset, value, cols < width)
    if pool_output is not None:
        pool_cols = tl.arange(0, TILE // POOL)
        pool_width: tl.constexpr = TOPK // POOL + 1
        first_token = tl.gather(value, pool_cols * POOL, axis=0)
        pools = tl.where(first_token >= 0, first_token // POOL, -1)
        tl.store(pool_output + row * pool_width + pool_cols, pools, pool_cols < pool_width)


@triton.jit(do_not_specialize=['rows'])
def _pack_sfa_pool_ids(indices, output, rows, TOKEN_WIDTH: tl.constexpr,
                      POOL_WIDTH: tl.constexpr, POOL_SIZE: tl.constexpr, TILE: tl.constexpr):
    offsets = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row = offsets // POOL_WIDTH
    column = offsets % POOL_WIDTH
    first_token = tl.load(indices + row * TOKEN_WIDTH + column * POOL_SIZE,
                          row < rows, other=-1)
    pool = tl.where(first_token >= 0, first_token // POOL_SIZE, -1)
    tl.store(output + offsets, pool, row < rows)


def pack_sfa_pool_ids(token_indices: torch.Tensor, pool_size: int) -> torch.Tensor:
    """Convert packed KPool indices to SFA's logical block IDs.

    The KPool path emits complete aligned pools followed by at most one
    partial, causal tail and -1 padding. SFA applies the per-row causal mask.
    """
    rows, token_width = token_indices.shape
    pool_width = triton.cdiv(token_width, pool_size)
    output = token_indices.new_empty((rows, pool_width))
    tile = 1024
    _pack_sfa_pool_ids[(triton.cdiv(rows * pool_width, tile),)](
        token_indices, output, rows, token_width, pool_width, pool_size, tile)
    return output


def select_bf16(query, head_gate, cache, metadata, topk, pool_size, softmax_scale, *,
                pool_output=None):
    """Select from rank-local replicated pools without inter-rank broadcast."""
    import cann_ops_transformer  # noqa: F401

    # CANN scales the dot product by head_dim**-0.5 before applying
    # per-head ReLU. Keep all query heads through that operation.
    scale = softmax_scale * query.size(-1)**0.5
    weights = (head_gate.float() * scale).to(cache.dtype).contiguous()
    query = query.to(cache.dtype).contiguous()

    indices, _ = torch.ops.cann_ops_transformer.pool_key_indexer(
        query,
        cache,
        weights,
        metadata.tails,
        actual_seq_q=metadata.query_ends,
        actual_seq_k=metadata.pool_counts,
        block_table=metadata.block_table,
        layout_q='TND',
        layout_k='PA_BBND',
        topk=topk,
        pool_size=pool_size,
        mask_mode=3,
    )
    width = topk + pool_size - 1
    output = indices.new_empty((query.size(0), width))
    _pack_causal_tail[(query.size(0),)](indices, metadata.visible, output, topk, pool_size,
                                        triton.next_power_of_2(width), pool_output=pool_output)
    return output
