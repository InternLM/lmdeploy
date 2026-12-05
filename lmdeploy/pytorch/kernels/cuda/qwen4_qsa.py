# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged Qwen Sparse Attention kernels.

The QAT NVFP4 writer and FP8 index scoring follow vLLM's Qwen4 implementation
in vllm/models/qwen4_exp/nvidia/ops/{qsa_nvfp4,qsa_indexer}.py.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fill_decode_coordinates(BlockTable, KVLengths, Positions, Slots, VisibleGroups, table_stride,
                             PAGE_SIZE: tl.constexpr, RATIO: tl.constexpr, BATCH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.arange(0, BLOCK)
    position = tl.load(KVLengths + row, mask=row < BATCH, other=0) - 1
    page = tl.load(BlockTable + row * table_stride + position // PAGE_SIZE,
                   mask=(row < BATCH) & (position >= 0), other=-1)
    slot = tl.where(page >= 0, page * PAGE_SIZE + position % PAGE_SIZE, -1)
    tl.store(Positions + row, position, mask=row < BATCH)
    tl.store(Slots + row, slot, mask=row < BATCH)
    if VisibleGroups is not None:
        tl.store(VisibleGroups + row, (position + 1) // RATIO, mask=row < BATCH)


def fill_qsa_decode_coordinates(block_table: torch.Tensor, kv_lengths: torch.Tensor, positions: torch.Tensor,
                                slots: torch.Tensor, page_size: int, visible_groups: torch.Tensor | None,
                                ratio: int) -> None:
    """Stage one live position and physical slot per request for replay."""
    batch = kv_lengths.numel()
    _fill_decode_coordinates[(1,)](block_table, kv_lengths, positions, slots, visible_groups, block_table.stride(0),
                                   page_size, ratio, batch, triton.next_power_of_2(batch), num_warps=1)


@triton.jit
def _store_nvfp4(cache, slots, rows, stride_row, stride_head, num_pages,
                 PAGE_SIZE: tl.constexpr, KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    slot = tl.load(slots + row).to(tl.int64)
    if slot < 0 or slot >= num_pages * PAGE_SIZE:
        return

    dims = tl.arange(0, HEAD_DIM)
    values = tl.load(rows + row * stride_row + head * stride_head + dims).to(tl.float32)
    groups = tl.reshape(values, (HEAD_DIM // 16, 16))
    magnitude = tl.abs(groups)
    amax = tl.max(tl.where(magnitude == magnitude, magnitude, float('inf')), axis=1)
    scale = tl.clamp(amax * (1.0 / 6.0), 2.0**-9, 448.0).to(tl.float8e4nv)
    scale_bytes = tl.where(amax < float('inf'), scale.to(tl.uint8, bitcast=True), 0x7f)

    # E2M1 is rounded to nearest, with even codes winning at ties. Compare
    # scaled midpoints in FP32 to avoid rounding error in division by scale.
    s = scale.to(tl.float32)[:, None]
    code = (
        (magnitude > 0.25 * s).to(tl.int32)
        + (magnitude >= 0.75 * s).to(tl.int32)
        + (magnitude > 1.25 * s).to(tl.int32)
        + (magnitude >= 1.75 * s).to(tl.int32)
        + (magnitude > 2.5 * s).to(tl.int32)
        + (magnitude >= 3.5 * s).to(tl.int32)
        + (magnitude > 5.0 * s).to(tl.int32)
    )
    sign = (groups.to(tl.int32, bitcast=True) >> 31) & 1
    lo, hi = tl.split(tl.reshape(code | (sign << 3), (HEAD_DIM // 2, 2)))
    dst = cache + (slot * KV_HEADS + head) * (HEAD_DIM // 2 + HEAD_DIM // 16)
    tl.store(dst + tl.arange(0, HEAD_DIM // 2), (lo | (hi << 4)).to(tl.uint8))
    tl.store(dst + HEAD_DIM // 2 + tl.arange(0, HEAD_DIM // 16), scale_bytes)


def store_qsa_nvfp4(cache: torch.Tensor, slots: torch.Tensor, rows: torch.Tensor) -> None:
    """Write packed E2M1 data and its per-16-element E4M3 scales."""
    _store_nvfp4[(rows.size(0), rows.size(1))](cache, slots, rows, rows.stride(0), rows.stride(1),
                                             cache.size(0), cache.size(1), rows.size(1), rows.size(2))


@triton.jit
def _update_index_cache(
    Raw, Cos, Sin, Scale, Slots, TokenToRequest, QueryStarts, Pending, Compressed,
    stride_raw, stride_cos, stride_sin, eps,
    PAGES: tl.constexpr, PAGE_SIZE: tl.constexpr, RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr, ROPE_HALF: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row).to(tl.int64)
    if slot < 0 or slot >= PAGES * PAGE_SIZE:
        return

    group = slot // RATIO
    member = slot % RATIO
    pending = Pending + group * ((RATIO - 1) * HEAD_DIM + 2 * ROPE_HALF)
    rope = pending + (RATIO - 1) * HEAD_DIM
    dims = tl.arange(0, HEAD_DIM)
    rotary_dims = tl.arange(0, ROPE_HALF)
    if member < RATIO - 1:
        raw_key = tl.load(Raw + row.to(tl.int64) * stride_raw + dims)
        tl.store(pending + member * HEAD_DIM + dims, raw_key)
        if member == 0:
            raw_cos = tl.load(Cos + row.to(tl.int64) * stride_cos + rotary_dims)
            raw_sin = tl.load(Sin + row.to(tl.int64) * stride_sin + rotary_dims)
            tl.store(rope + rotary_dims, raw_cos)
            tl.store(rope + ROPE_HALF + rotary_dims, raw_sin)
    else:
        request = tl.load(TokenToRequest + row)
        query_start = tl.load(QueryStarts + request)
        group_start = row - (RATIO - 1)
        members = tl.arange(0, RATIO)
        input_rows = group_start + members
        # Read newly projected members directly. Only reads from earlier
        # forwards may use the pending page, so the stores above cannot race.
        source = tl.where(input_rows >= query_start,
                          Raw + input_rows.to(tl.int64) * stride_raw,
                          pending + members * HEAD_DIM)
        keys = tl.load(source[:, None] + dims[None, :]).to(tl.float32)
        pooled = (tl.sum(keys, axis=0) / RATIO).to(tl.bfloat16).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(pooled * pooled, axis=0) / HEAD_DIM + eps)
        scale = tl.load(Scale + dims).to(tl.float32)
        normalized = (pooled * inv_rms * scale).to(tl.bfloat16).to(tl.float32)

        if group_start >= query_start:
            cos_base = Cos + group_start.to(tl.int64) * stride_cos
            sin_base = Sin + group_start.to(tl.int64) * stride_sin
        else:
            cos_base = rope
            sin_base = rope + ROPE_HALF
        cos = tl.load(cos_base + dims % ROPE_HALF).to(tl.float32)
        sin = tl.load(sin_base + dims % ROPE_HALF).to(tl.float32)
        rotated = tl.gather(normalized, (dims + ROPE_HALF) % (2 * ROPE_HALF), axis=0)
        rotated = tl.where(dims < ROPE_HALF, -rotated, rotated)
        key = tl.where(dims < 2 * ROPE_HALF, normalized * cos + rotated * sin, normalized)
        # The unfused reference rounds RoPE to BF16 before casting to E4M3.
        key = key.to(tl.bfloat16).to(Compressed.dtype.element_ty)
        tl.store(Compressed + group * HEAD_DIM + dims, key)


def update_qsa_index_cache(
    pending: torch.Tensor,
    compressed: torch.Tensor,
    raw: torch.Tensor,
    rotary_pos_emb: tuple[torch.Tensor, torch.Tensor],
    norm_scale: torch.Tensor,
    eps: float,
    slots: torch.Tensor,
    token_to_request: torch.Tensor,
    query_starts: torch.Tensor,
    page_size: int,
    ratio: int,
) -> None:
    """Save raw keys and publish each newly completed group's pooled key."""
    cos, sin = rotary_pos_emb
    _update_index_cache[(raw.size(0),)](
        raw, cos, sin, norm_scale, slots, token_to_request, query_starts, pending, compressed,
        raw.stride(0), cos.stride(0), sin.stride(0), eps,
        compressed.size(0), page_size, ratio, raw.size(1), cos.size(1) // 2,
        num_warps=4, enable_fp_fusion=False,
    )


@triton.jit(do_not_specialize=['row_begin', 'row_end', 'num_columns'])
def _score_index(
    Query, Keys, BlockTable, QueryStarts, Visible, Scores,
    stride_query_row, stride_query_head, stride_table_row, stride_scores_row,
    row_begin, row_end, num_columns,
    GROUPS_PER_PAGE: tl.constexpr, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
    TOPK: tl.constexpr, TILE_ROWS: tl.constexpr, TILE_COLUMNS: tl.constexpr,
):
    request = tl.program_id(0)
    request_begin = tl.maximum(tl.load(QueryStarts + request), row_begin)
    request_end = tl.minimum(tl.load(QueryStarts + request + 1), row_end)
    rows = request_begin + tl.program_id(1) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    visible = tl.load(Visible + rows, mask=rows < request_end, other=0)
    max_visible = tl.max(visible, axis=0)
    first_column = tl.program_id(2) * TILE_COLUMNS
    if max_visible <= TOPK or first_column >= max_visible:
        return

    dims = tl.arange(0, HEAD_DIM)
    columns = first_column + tl.arange(0, TILE_COLUMNS)
    live = (columns < max_visible) & (columns < num_columns)
    page = tl.load(BlockTable + request * stride_table_row + columns // GROUPS_PER_PAGE,
                   mask=live, other=0)
    key = tl.load(
        Keys + (page.to(tl.int64) * GROUPS_PER_PAGE + columns % GROUPS_PER_PAGE)[:, None] * HEAD_DIM
        + dims[None, :],
        mask=live[:, None],
        other=0.0,
    )
    lanes = tl.arange(0, TILE_ROWS * HEADS)
    q_rows = request_begin + tl.program_id(1) * TILE_ROWS + lanes // HEADS
    q = tl.load(
        Query + q_rows[None, :].to(tl.int64) * stride_query_row + (lanes % HEADS)[None, :] * stride_query_head
        + dims[:, None],
        mask=q_rows[None, :] < request_end,
        other=0.0,
    )
    dot = tl.dot(key, q, out_dtype=tl.float32)
    score = tl.sum(tl.reshape(tl.maximum(dot, 0.0), (TILE_COLUMNS, TILE_ROWS, HEADS)), axis=2)
    tl.store(
        Scores + (rows - row_begin)[None, :] * stride_scores_row + columns[:, None],
        score,
        mask=(visible[None, :] > TOPK) & (columns[:, None] < visible[None, :]) & live[:, None],
    )


def score_qsa_index(query: torch.Tensor, keys: torch.Tensor, block_table: torch.Tensor, query_starts: torch.Tensor,
                    visible: torch.Tensor, row_begin: int, row_end: int, max_query_len: int, num_columns: int,
                    topk: int, out: torch.Tensor | None = None) -> torch.Tensor:
    """Score only causal groups in rows that need top-k selection."""
    shape = (row_end - row_begin, num_columns)
    if out is None:
        out = torch.empty(shape, device=query.device, dtype=torch.float32)
    elif out.shape != shape:
        raise ValueError('Qwen4 QSA score buffer does not match the score tile geometry.')
    tile_rows, tile_columns = 4, 64
    grid = (block_table.size(0), triton.cdiv(min(row_end - row_begin, max_query_len), tile_rows),
            triton.cdiv(num_columns, tile_columns))
    _score_index[grid](
        query, keys, block_table, query_starts, visible, out, *query.stride()[:2],
        block_table.stride(0), out.stride(0), row_begin, row_end, num_columns,
        keys.size(1), query.size(1), query.size(2), topk, tile_rows, tile_columns, num_warps=4,
    )
    return out


@triton.jit
def _expand_selection(Positions, Groups, Output, stride_out,
                      TOPK: tl.constexpr, RATIO: tl.constexpr, WIDTH: tl.constexpr, HAS_TOPK: tl.constexpr):
    row = tl.program_id(0)
    length = tl.load(Positions + row) + 1
    visible = length // RATIO
    selected = tl.minimum(visible, TOPK) * RATIO
    count = selected + length % RATIO
    columns = tl.arange(0, triton.next_power_of_2(WIDTH))
    if HAS_TOPK:
        group = tl.load(Groups + row.to(tl.int64) * TOPK + columns // RATIO, mask=columns < selected, other=0)
        from_group = group * RATIO + columns % RATIO
        from_tail = visible * RATIO + columns - selected
        logical = tl.where(columns < selected, from_group, from_tail)
    else:
        logical = columns
    out = Output + row.to(tl.int64) * stride_out
    tl.store(out + columns, tl.where(columns < count, logical, -1), mask=columns < WIDTH)
    tl.store(out + WIDTH, count)


def expand_qsa_selection(positions: torch.Tensor, groups: torch.Tensor | None, topk: int, ratio: int,
                         width: int) -> torch.Tensor:
    """Expand selected groups and the causal tail into FlashInfer's row
    format."""
    rows = positions.numel()
    out = torch.empty((rows, width + 1), dtype=torch.int32, device=positions.device)
    _expand_selection[(rows,)](positions, groups, out, out.stride(0), topk, ratio, width, groups is not None)
    return out
