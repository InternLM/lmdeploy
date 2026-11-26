# Copyright (c) OpenMMLab. All rights reserved.
"""Write single-query MLA projections directly into FlashMLA and paged KV
layouts."""
import torch
import triton
import triton.language as tl

from . import mla_normalization as norm


@triton.jit
def _rotate(ptr, d, theta, factor: tl.constexpr):
    x = tl.load(ptr + d).to(tl.float32)
    other = tl.load(ptr + (d + 32) % 64).to(tl.float32)
    other = tl.where(d < 32, -other, other)
    # Match the reference RoPE contraction before rounding to BF16.
    return tl.fma(x, tl.cos(theta), other * tl.sin(theta)) * factor


@triton.jit
def _write_decode_rope(QPos, KPos, Positions, Freq, Latent, Query, Pages, Table, Lengths,
                       table_stride: tl.constexpr, width: tl.constexpr, factor: tl.constexpr,
                       HEADS: tl.constexpr):
    row = tl.program_id(0)
    group = tl.program_id(1)
    heads = group * HEADS + tl.arange(0, HEADS)
    d = tl.arange(0, 64)
    theta = tl.load(Positions + row).to(tl.float32) * tl.load(Freq + d % 32)
    q = _rotate(QPos + (row * 24 + heads[:, None]) * 64, d[None, :], theta[None, :], factor)
    tl.store(Query + (row * 24 + heads[:, None]) * 576 + 512 + d[None, :], q)
    if group == 0:
        length = tl.load(Lengths + row)
        if length > 0:
            pos = length - 1
            page = tl.load(Table + row * table_stride + pos // width).to(tl.int64)
            dst = Pages + (page * width + pos % width) * 576
            k = _rotate(KPos + row * 64, d, theta, factor)
            tl.store(dst + 512 + d, k)
            latent = tl.arange(0, 512)
            tl.store(dst + latent, tl.load(Latent + row * 512 + latent))


def project_decode_query(qup, kv_down, latent, kup, positions, inv_freq, factor, weights, key_weight,
                         pages, scale_pages, meta):
    """Append the compact K and its per-head scales, and form the absorbed
    query in FlashMLA order."""
    rows = qup.size(0)
    content = qup.new_empty((rows, 24, 192))
    qpos = qup.new_empty((rows, 24, 64))
    kpos = qup.new_empty((rows, 64))
    query = qup.new_empty((rows, 24, 576))
    norm.qpos[(triton.cdiv(rows * 24, 8),)](qup, weights.q_pos_norm, qpos, rows * 24, 64, XBLOCK=8, num_warps=4)
    norm.kpos[(triton.cdiv(rows, 8),)](kv_down, weights.k_pos_norm, kpos, rows, 64, XBLOCK=8, num_warps=4)
    norm.qcontent[(triton.cdiv(rows * 24, 64),)](
        qup, weights.q_content_norm, content, rows * 24, 192, XBLOCK=64, R0_BLOCK=64, num_warps=16,
        gain=weights.k_content_norm)
    norm.kcontent[(triton.cdiv(rows * 24, 64),)](
        kup, weights.k_content_norm, None, rows * 24, 192, scale_ptr=scale_pages, KEY_STRIDE=192,
        WRITE_KEY=False, XBLOCK=64, R0_BLOCK=64, num_warps=16, table=meta.block_offsets, totals=meta.kv_seqlens,
        table_stride=meta.block_offsets.stride(0), page_size=pages.size(1))
    _write_decode_rope[(rows, 3)](
        qpos, kpos, positions.contiguous(), inv_freq, latent, query, pages, meta.block_offsets, meta.kv_seqlens,
        meta.block_offsets.stride(0), pages.size(1), factor, 8)
    torch.bmm(content.transpose(0, 1), key_weight, out=query[:, :, :512].transpose(0, 1))
    return query


@triton.jit
def _restore_decode_value(Latent, Weight, Lengths, Output, rows, heads: tl.constexpr, rank: tl.constexpr,
                          value_dim: tl.constexpr, input_row: tl.constexpr, input_head: tl.constexpr,
                          input_col: tl.constexpr, weight_head: tl.constexpr, weight_row: tl.constexpr,
                          weight_col: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    head = tl.program_id(0)
    row = tl.program_id(1) * 16 + tl.arange(0, 16)
    col = tl.program_id(2) * BN + tl.arange(0, BN)
    k0 = tl.arange(0, BK)
    acc = tl.full((16, BN), 0, tl.float32)
    for tile in range(triton.cdiv(rank, BK)):
        k = tile * BK + k0
        x = tl.load(Latent + row[:, None] * input_row + head * input_head + k[None, :] * input_col,
                    (row[:, None] < rows) & (k[None, :] < rank), 0)
        w = tl.load(Weight + head * weight_head + k[:, None] * weight_col + col[None, :] * weight_row,
                    (k[:, None] < rank) & (col[None, :] < value_dim), 0)
        acc = tl.dot(x, w, acc)
    lengths = tl.load(Lengths + row, row < rows, 0)
    acc = tl.where(lengths[:, None] > 0, acc, 0)
    tl.store(Output + (row[:, None] * heads + head) * value_dim + col[None, :], acc,
             (row[:, None] < rows) & (col[None, :] < value_dim))


def restore_decode_value(latent, weight, lengths):
    """Restore per-head V into token-major storage and clear graph padding."""
    rows, heads, rank = latent.shape
    value_dim = weight.size(1)
    out = latent.new_empty((rows, heads, value_dim))
    if rows <= 32:
        _restore_decode_value[(heads, triton.cdiv(rows, 16), triton.cdiv(value_dim, 64))](
            latent, weight, lengths, out, rows, heads, rank, value_dim, *latent.stride(), *weight.stride(), 64, 64)
        return out
    torch.bmm(latent.transpose(0, 1), weight.transpose(1, 2), out=out.transpose(0, 1))
    return out.masked_fill_(lengths[:, None, None] <= 0, 0)
