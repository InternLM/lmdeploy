# Copyright (c) OpenMMLab. All rights reserved.
"""Write single-query MLA projections directly into FlashMLA and paged KV
layouts."""
import math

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


@triton.jit
def _paged_decode_split_params(length, tile_size: tl.constexpr, num_splits,
                               base_splits: tl.constexpr, max_tiles_per_split: tl.constexpr):
    tiles = (length + tile_size - 1) // tile_size
    # Spread each request across base_splits (batch * base_splits <= SM count) to avoid tail waves.
    tps = tl.maximum((tiles + base_splits - 1) // base_splits, 1)
    # Cap per-split work so a lone long sequence in a skewed batch fans out across idle SMs.
    tps = tl.minimum(tps, max_tiles_per_split)
    min_tps = (tiles + num_splits - 1) // num_splits
    tps = tl.maximum(tps, min_tps)
    split_size = tps * tile_size
    active = tl.where(length > 0, (length + split_size - 1) // split_size, 0)
    return split_size, active


# Width and the number of allocated splits grow with the page table. They
# affect scalar addressing, not the shape of the per-program tile.
@triton.jit(do_not_specialize=['table_stride', 'num_splits'],
            do_not_specialize_on_alignment=['table_stride', 'num_splits'])
def _paged_decode_scan(
    q, kv, scales, table, tiled_lengths, partial, split_lse, content_desc, position_desc,
    q_batch_stride: tl.constexpr, q_head_stride: tl.constexpr, table_stride,
    page_size: tl.constexpr, tile_size: tl.constexpr, base_splits: tl.constexpr,
    max_tiles_per_split: tl.constexpr, num_splits, log2_scale: tl.constexpr,
    use_tma: tl.constexpr, wide_offsets: tl.constexpr,
):
    split = tl.program_id(0)
    batch = tl.program_id(1)
    tiled = tl.load(tiled_lengths + batch)
    if page_size == 64:
        length = tiled
    else:
        last = tl.maximum(tiled - 1, 0)
        length = tl.where(tiled > 0, (last // 64) * page_size + last % 64 + 1, 0)
    split_size, active_splits = _paged_decode_split_params(
        length, tile_size, num_splits, base_splits, max_tiles_per_split)
    if split >= active_splits:
        return

    start = split * split_size
    end = tl.minimum(start + split_size, length)
    heads = tl.arange(0, 32)
    content = tl.arange(0, 512)
    position = tl.arange(0, 64)
    slots = tl.arange(0, tile_size)
    q_row = q + batch * q_batch_stride + heads[:, None] * q_head_stride
    q_content = tl.load(q_row + content[None, :], heads[:, None] < 24, 0)
    q_position = tl.load(q_row + 512 + position[None, :], heads[:, None] < 24, 0)
    maximum = tl.full((32,), -float('inf'), tl.float32)
    denominator = tl.full((32,), 0, tl.float32)
    if page_size == 64:
        accum = tl.full((512, 32), 0, tl.float32)
    else:
        accum = tl.full((32, 512), 0, tl.float32)

    if page_size == 64:
        # Peel any partial tail page so full pages keep direct SMEM TMA WGMMA operands
        # while invalid tail rows are never multiplied into accum (avoiding 0 * NaN / Inf).
        full_end = end - (end % tile_size)
        for base in range(start, full_end, tile_size):
            page = tl.load(table + batch * table_stride + base // page_size)
            first_slot = page * page_size
            if use_tma:
                k_content = content_desc.load([first_slot, 0])
                k_position = position_desc.load([first_slot, 512])
            else:
                if wide_offsets:
                    first_slot = first_slot.to(tl.int64)
                k_row = kv + (first_slot + slots[:, None]) * 576
                k_content = tl.load(k_row + content[None, :])
                k_position = tl.load(k_row + 512 + position[None, :])
            scale = tl.load(
                scales + (first_slot + slots[None, :]) * 24 + heads[:, None],
                heads[:, None] < 24, 0,
            )
            score = tl.dot(k_content, tl.trans(q_content))
            score = tl.dot(k_position, tl.trans(q_position), score * tl.trans(scale)) * log2_scale
            next_max = tl.maximum(maximum, tl.max(score, 0))
            p = tl.exp2(score - next_max[None, :])
            correction = tl.exp2(maximum - next_max)
            denominator = denominator * correction + tl.sum(p, 0)
            accum = tl.dot(tl.trans(k_content), p.to(tl.bfloat16), accum * correction[None, :])
            maximum = next_max

        if full_end < end:
            # Keep all three tail dots at M=32 (synchronous mma.sync on SM90) to avoid a
            # Triton 3.6.0 Hopper WGMMA miscompile on transposed non-TMA tail loads.
            valid = (full_end + slots) < end
            page = tl.load(table + batch * table_stride + full_end // page_size)
            first_slot = page.to(tl.int64) * page_size
            k_row = kv + (first_slot + slots[:, None]) * 576
            k_content = tl.load(k_row + content[None, :], valid[:, None], 0)
            k_position = tl.load(k_row + 512 + position[None, :], valid[:, None], 0)
            scale = tl.load(
                scales + (first_slot + slots[None, :]) * 24 + heads[:, None],
                valid[None, :] & (heads[:, None] < 24), 0,
            )
            score = tl.dot(q_content, tl.trans(k_content)) * scale
            score = tl.trans(tl.dot(q_position, tl.trans(k_position), score)) * log2_scale
            score = tl.where(valid[:, None], score, -float('inf'))
            next_max = tl.maximum(maximum, tl.max(score, 0))
            p = tl.exp2(score - next_max[None, :])
            correction = tl.exp2(maximum - next_max)
            denominator = denominator * correction + tl.sum(p, 0)
            tail = tl.dot(tl.trans(p).to(tl.bfloat16), k_content)
            accum = accum * correction[None, :] + tl.trans(tail)
            maximum = next_max
    else:
        for base in range(start, end, tile_size):
            logical_slot = base + slots
            valid = logical_slot < end
            page = tl.load(table + batch * table_stride + logical_slot // page_size, valid, 0)
            physical_slot = page * page_size + logical_slot % page_size
            if wide_offsets:
                physical_slot = physical_slot.to(tl.int64)
            k_row = kv + physical_slot[:, None] * 576
            k_content = tl.load(k_row + content[None, :], valid[:, None], 0)
            k_position = tl.load(k_row + 512 + position[None, :], valid[:, None], 0)
            scale = tl.load(
                scales + physical_slot[None, :] * 24 + heads[:, None],
                valid[None, :] & (heads[:, None] < 24), 0,
            )
            score = tl.dot(q_content, tl.trans(k_content)) * scale
            score = tl.trans(tl.dot(q_position, tl.trans(k_position), score)) * log2_scale
            score = tl.where(valid[:, None], score, -float('inf'))
            next_max = tl.maximum(maximum, tl.max(score, 0))
            p = tl.exp2(score - next_max[None, :])
            correction = tl.exp2(maximum - next_max)
            denominator = denominator * correction + tl.sum(p, 0)
            accum = tl.dot(tl.trans(p).to(tl.bfloat16), k_content, accum * correction[:, None])
            maximum = next_max

    if page_size == 64:
        accum = tl.trans(accum)
    output_row = (batch * num_splits + split) * 24 + heads
    tl.store(partial + output_row[:, None] * 512 + content[None, :], accum, heads[:, None] < 24)
    tl.store(split_lse + output_row, maximum + tl.log2(denominator), heads < 24)
    tl.store(split_lse + tl.num_programs(1) * num_splits * 24 + output_row, denominator, heads < 24)


@triton.jit(do_not_specialize=['num_splits', 'batch_size'],
            do_not_specialize_on_alignment=['num_splits', 'batch_size'])
def _paged_decode_merge(
    partial, split_lse, tiled_lengths, out, lse,
    batch_size, page_size: tl.constexpr, tile_size: tl.constexpr,
    base_splits: tl.constexpr, max_tiles_per_split: tl.constexpr,
    num_splits, chunk: tl.constexpr,
):
    batch_head = tl.program_id(0)
    batch = batch_head // 24
    head = batch_head % 24
    feature_tile = tl.program_id(1)
    features = feature_tile * 64 + tl.arange(0, 64)
    tiled = tl.load(tiled_lengths + batch)
    if page_size == 64:
        length = tiled
    else:
        last = tl.maximum(tiled - 1, 0)
        length = tl.where(tiled > 0, (last // 64) * page_size + last % 64 + 1, 0)
    _, active_splits = _paged_decode_split_params(
        length, tile_size, num_splits, base_splits, max_tiles_per_split)
    if active_splits == 0:
        tl.store(out + batch_head * 512 + features, tl.zeros((64,), tl.float32))
        if feature_tile == 0:
            tl.store(lse + batch_head, -float('inf'))
        return
    if active_splits == 1:
        row0 = (batch * num_splits) * 24 + head
        z0 = tl.load(split_lse + row0)
        s0 = tl.load(split_lse + batch_size * num_splits * 24 + row0)
        v0 = tl.load(partial + row0 * 512 + features)
        tl.store(out + batch_head * 512 + features, v0 / tl.where(s0 > 0, s0, 1.0))
        if feature_tile == 0:
            tl.store(lse + batch_head, z0 * 0.6931471805599453)
        return
    offs = tl.arange(0, chunk)
    sum_base = batch_size * num_splits * 24
    acc_max = -float('inf')
    acc_den = 0.0
    acc_val = tl.zeros((64,), tl.float32)
    for s0 in range(0, active_splits, chunk):
        splits = s0 + offs
        live = splits < active_splits
        row = (batch * num_splits + splits) * 24 + head
        z = tl.load(split_lse + row, live, -float('inf'))
        local_sum = tl.load(split_lse + sum_base + row, live, 0.0)
        c_max = tl.max(z, 0)
        next_max = tl.maximum(acc_max, c_max)
        pivot = tl.where(next_max == -float('inf'), 0.0, next_max)
        prev_scale = tl.where(acc_max == -float('inf'), 0.0, tl.exp2(acc_max - pivot))
        weights = tl.exp2(z - pivot)
        values = tl.load(partial + row[:, None] * 512 + features[None, :], live[:, None], 0.0)
        scale = weights / tl.where(local_sum > 0, local_sum, 1.0)
        acc_val = acc_val * prev_scale + tl.sum(values * scale[:, None], 0)
        acc_den = acc_den * prev_scale + tl.sum(weights, 0)
        acc_max = next_max
    tl.store(out + batch_head * 512 + features, acc_val / tl.where(acc_den > 0, acc_den, 1.0))
    if feature_tile == 0:
        pivot = tl.where(acc_max == -float('inf'), 0.0, acc_max)
        tl.store(lse + batch_head, (pivot + tl.log2(acc_den)) * 0.6931471805599453)


def paged_decode_hopper(q, kv, scales, table, tiled_lengths, softmax_scale, out=None):
    """Wave-aware split-K decode with empty-split early exit for 24-head NCP
    MLA on Hopper."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    batch = q.size(0)
    page_size = kv.size(1)
    tile_size = 64 if page_size == 64 else 32
    cap_tiles = triton.cdiv(table.size(1) * page_size, tile_size)
    sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
    base_splits = max(1, min(128, sm_count // batch))
    max_tps = (8 if page_size == 64 else 4) if batch == 1 else (64 if page_size == 64 else 16)
    max_splits = min(128, max(base_splits, 1024 // batch))
    num_splits = min(max_splits, max(base_splits, triton.cdiv(cap_tiles, max_tps)), cap_tiles)

    partial = torch.empty((batch, num_splits, 24, 512), device=q.device, dtype=torch.float32)
    split_lse = torch.empty((2, batch, num_splits, 24), device=q.device, dtype=torch.float32)
    if out is None:
        out = q.new_empty((batch, 1, 24, 512))
    lse = torch.empty((batch, 24, 1), device=q.device, dtype=torch.float32)

    use_tma = page_size == 64 and batch > 1
    wide_offsets = not use_tma and kv.numel() > (1 << 31)
    content_desc = position_desc = None
    if use_tma:
        flat = kv.view(-1, 576)
        content_desc = TensorDescriptor.from_tensor(flat, [tile_size, 512])
        position_desc = TensorDescriptor.from_tensor(flat, [tile_size, 64])

    chunk = min(64 if batch <= 4 else 8, triton.next_power_of_2(num_splits))
    with torch.cuda.device(q.device):
        _paged_decode_scan[(num_splits, batch)](
            q, kv, scales, table, tiled_lengths, partial, split_lse, content_desc, position_desc,
            q.stride(0), q.stride(2), table.stride(0), page_size, tile_size, base_splits, max_tps, num_splits,
            softmax_scale * math.log2(math.e), use_tma, wide_offsets, num_warps=4, num_stages=2)
        _paged_decode_merge[(batch * 24, 8)](
            partial, split_lse, tiled_lengths, out, lse, batch, page_size, tile_size,
            base_splits, max_tps, num_splits, chunk, num_warps=4)
    return out, lse
