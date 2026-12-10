# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend prefill selection for GLM's signed BF16 KPool indexer."""

import os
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
def _pack_causal_tail(indices, visible, output, TOPK: tl.constexpr, POOL: tl.constexpr, TILE: tl.constexpr):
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


@triton.jit
def _encode_signed_query(query, gates, output, weights, tokens,
                         heads: tl.constexpr, dim: tl.constexpr, scale: tl.constexpr,
                         rows_per_tile: tl.constexpr, dim_per_tile: tl.constexpr):
    feature_tile = tl.program_id(1)
    rows = tl.program_id(0) * rows_per_tile + tl.arange(0, rows_per_tile)
    h = tl.arange(0, heads)
    d = feature_tile * dim_per_tile + tl.arange(0, dim_per_tile)
    source = (rows[:, None, None] * heads + h[None, :, None]) * dim + d[None, None, :]
    values = tl.load(query + source, rows[:, None, None] < tokens, 0).to(tl.float32)
    gate = tl.load(gates + rows[:, None] * heads + h[None, :], rows[:, None] < tokens, 0).to(tl.float32)
    reduced = tl.sum(values * (gate * scale)[:, :, None], axis=1)
    high = reduced.to(tl.bfloat16)
    low = (reduced - high.to(tl.float32)).to(tl.bfloat16)
    dest = output + rows[:, None] * (4 * dim) + d[None, :]
    active = rows[:, None] < tokens
    tl.store(dest, high, active)
    tl.store(dest + dim, -high, active)
    tl.store(dest + 2 * dim, low, active)
    tl.store(dest + 3 * dim, -low, active)
    if feature_tile == 0:
        weight = weights + rows * 4
        tl.store(weight, 1, rows < tokens)
        tl.store(weight + 1, -1, rows < tokens)
        tl.store(weight + 2, 1, rows < tokens)
        tl.store(weight + 3, -1, rows < tokens)


def encode_signed_query(query, head_gate, softmax_scale):
    tokens, heads, dim = query.shape
    if (os.getenv('LMD_GLM53_KPOOL_FUSED_QUERY') == '1' and heads == 32 and dim == 128
            and query.is_contiguous() and head_gate.is_contiguous()):
        signed = query.new_empty((tokens, 4, dim))
        weights = query.new_empty((tokens, 4))
        rows_per_tile, dim_per_tile = 4, 32
        _encode_signed_query[(triton.cdiv(tokens, rows_per_tile), dim // dim_per_tile)](
            query, head_gate, signed, weights, tokens, heads, dim, softmax_scale, rows_per_tile, dim_per_tile)
        return signed, weights

    head_weight = head_gate.float() * softmax_scale
    reduced = torch.bmm(head_weight.unsqueeze(1), query.float()).squeeze(1)
    hi = reduced.to(torch.bfloat16)
    lo = (reduced - hi.float()).to(torch.bfloat16)
    signed_query = torch.stack((hi, -hi, lo, -lo), dim=1)
    signed_weights = query.new_tensor((1, -1, 1, -1)).expand(tokens, 4).contiguous()
    return signed_query, signed_weights


def select_signed_bf16(query, head_gate, cache, metadata, topk, pool_size, softmax_scale):
    """Select from rank-local replicated pools without inter-rank broadcast."""
    import cann_ops_transformer  # noqa: F401

    # PoolKeyIndexer applies ReLU to each dot product. Encode the signed
    # LMDeploy score using ReLU(s)-ReLU(-s). Two BF16 parts retain more of
    # the precision of the head-reduced FP32 query near the TopK cutoff.
    signed_query, signed_weights = encode_signed_query(query, head_gate, softmax_scale)

    indices, _ = torch.ops.cann_ops_transformer.pool_key_indexer(
        signed_query,
        cache,
        signed_weights,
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
                                        triton.next_power_of_2(width))
    return output
