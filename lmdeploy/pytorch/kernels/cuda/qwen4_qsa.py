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
    """Pack ``[tokens, kv_heads, head_dim]`` into the paged K or V cache.

    Each uint8 head row stores ``head_dim // 2`` E2M1 data bytes followed by ``head_dim // 16`` E4M3 scale bytes.
    The E2M1 codes use round-to-nearest-even against the rounded scales. Invalid physical slots are skipped.
    """
    _store_nvfp4[(rows.size(0), rows.size(1))](cache, slots, rows, rows.stride(0), rows.stride(1),
                                             cache.size(0), cache.size(1), rows.size(1), rows.size(2))


@triton.jit
def _index_rope_bf16_fma(x, cos, sin, dims, HALF: tl.constexpr):
    # The two halves lower to different BF16 FMA operand orders in the
    # packaged SM90 QSA preparation. Round the standalone product first.
    lower = dims < HALF
    partner = tl.gather(x, (dims + HALF) % (2 * HALF), axis=0)
    a = tl.where(lower, x, partner)
    b = tl.where(lower, cos, sin)
    c = tl.where(lower, partner, x)
    d = tl.where(lower, sin, cos)
    product = (c.to(tl.float32) * d.to(tl.float32)).to(tl.bfloat16)
    addend = tl.where(lower, -product, product)
    return tl.where(dims < 2 * HALF, tl.fma(a, b, addend), x)


@triton.jit
def _rotate_qsa_index_query(Query, Cos, Sin, Out, stride_q, stride_h, stride_cos, stride_sin,
                            D: tl.constexpr, HALF: tl.constexpr, HEADS: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    dims = tl.arange(0, D)
    values = tl.load(Query + row * stride_q + head * stride_h + dims)
    cos = tl.load(Cos + row * stride_cos + dims % HALF)
    sin = tl.load(Sin + row * stride_sin + dims % HALF)
    result = _index_rope_bf16_fma(values, cos, sin, dims, HALF)
    tl.store(Out + (row * HEADS + head) * D + dims, result)


def rotate_qsa_index_query(query: torch.Tensor, rotary_pos_emb: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Rotate the first 64 of 128 BF16 query features and return E4M3.

    Cosine and sine use split-half RoPE tables of shape [rows, 64]. Rows and heads may be padded, with a unit stride
    across features.
    """
    cos, sin = rotary_pos_emb
    if (query.ndim != 3 or query.numel() == 0 or query.size(-1) != 128
            or cos.shape != (query.size(0), 64) or sin.shape != cos.shape):
        raise ValueError('Qwen4 index-query RoPE requires nonempty [rows, heads, 128] queries and [rows, 64] tables.')
    if not query.is_cuda or any(t.device != query.device or t.dtype != torch.bfloat16 or t.layout != torch.strided
                                or t.stride(-1) != 1 for t in (query, cos, sin)):
        raise ValueError('Qwen4 index-query RoPE requires BF16 tensors on one CUDA device with unit feature strides.')
    rows, heads, dims = query.shape
    result = torch.empty(query.shape, dtype=torch.float8_e4m3fn, device=query.device)
    _rotate_qsa_index_query[(rows, heads)](
        query, cos, sin, result, *query.stride()[:2], cos.stride(0), sin.stride(0),
        dims, cos.size(1) // 2, heads, num_warps=1)
    return result


@triton.jit
def _store_index_group_rope(Rope, Cos, Sin, row, stride_cos, stride_sin, ROPE_HALF: tl.constexpr):
    dims = tl.arange(0, ROPE_HALF)
    row = row.to(tl.int64)
    cos = tl.load(Cos + row * stride_cos + dims)
    sin = tl.load(Sin + row * stride_sin + dims)
    tl.store(Rope + dims, cos)
    tl.store(Rope + ROPE_HALF + dims, sin)


@triton.jit
def _update_index_cache(
    Raw, Cos, Sin, Scale, Slots, TokenToRequest, QueryStarts, Pending, Compressed,
    stride_raw, stride_cos, stride_sin, stride_pending, eps,
    PAGES: tl.constexpr, PAGE_SIZE: tl.constexpr, RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr, ROPE_HALF: tl.constexpr, BF16_INDEX_ROPE: tl.constexpr, DECODE: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(Slots + row).to(tl.int64)
    if slot < 0 or slot >= PAGES * PAGE_SIZE:
        return

    group = slot // RATIO
    member = slot % RATIO
    pending = Pending + (slot // PAGE_SIZE) * stride_pending
    rope = pending + (RATIO - 1) * HEAD_DIM
    dims = tl.arange(0, HEAD_DIM)
    if member < RATIO - 1:
        if DECODE:
            raw_key = tl.load(Raw + row.to(tl.int64) * stride_raw + dims)
            tl.store(pending + member * HEAD_DIM + dims, raw_key)
            if member == 0:
                _store_index_group_rope(rope, Cos, Sin, row, stride_cos, stride_sin, ROPE_HALF)
    else:
        request = tl.load(TokenToRequest + row)
        query_start = tl.load(QueryStarts + request)
        group_start = row - (RATIO - 1)
        members = tl.arange(0, RATIO)
        input_rows = group_start + members
        # Read current members from raw. During prefill the older partial
        # group is still in the page scratch until the tail writer runs.
        source = tl.where(input_rows >= query_start,
                          Raw + input_rows.to(tl.int64) * stride_raw,
                          pending + members * HEAD_DIM)
        keys = tl.load(source[:, None] + dims[None, :]).to(tl.float32)
        pooled = (tl.sum(keys, axis=0) / RATIO).to(tl.bfloat16).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(pooled * pooled, axis=0) / HEAD_DIM + eps)
        scale = tl.load(Scale + dims).to(tl.float32)
        normalized = (pooled * inv_rms * scale).to(tl.bfloat16)

        if group_start >= query_start:
            cos_base = Cos + group_start.to(tl.int64) * stride_cos
            sin_base = Sin + group_start.to(tl.int64) * stride_sin
        else:
            cos_base = rope
            sin_base = rope + ROPE_HALF
        cos = tl.load(cos_base + dims % ROPE_HALF)
        sin = tl.load(sin_base + dims % ROPE_HALF)
        if BF16_INDEX_ROPE:
            key = _index_rope_bf16_fma(normalized, cos, sin, dims, ROPE_HALF)
        else:
            normalized = normalized.to(tl.float32)
            rotated = tl.gather(normalized, (dims + ROPE_HALF) % (2 * ROPE_HALF), axis=0)
            rotated = tl.where(dims < ROPE_HALF, -rotated, rotated)
            key = tl.where(dims < 2 * ROPE_HALF,
                           normalized * cos.to(tl.float32) + rotated * sin.to(tl.float32), normalized)
        key = key.to(tl.bfloat16).to(Compressed.dtype.element_ty)
        tl.store(Compressed + group * HEAD_DIM + dims, key)


@triton.jit
def _write_index_pending_tail(
    Raw, Cos, Sin, Slots, QueryStarts, Pending,
    stride_raw, stride_cos, stride_sin, stride_pending,
    PAGES: tl.constexpr, PAGE_SIZE: tl.constexpr, RATIO: tl.constexpr, HEAD_DIM: tl.constexpr, ROPE_HALF: tl.constexpr,
):
    request = tl.program_id(0)
    first = tl.load(QueryStarts + request)
    last = tl.load(QueryStarts + request + 1) - 1
    if last < first:
        return
    slot = tl.load(Slots + last).to(tl.int64)
    if slot < 0 or slot >= PAGES * PAGE_SIZE:
        return
    last_member = slot % RATIO
    if last_member == RATIO - 1:
        return

    page = slot // PAGE_SIZE
    pending = Pending + page * stride_pending
    group_start = last - last_member
    members = tl.arange(0, RATIO)
    rows = group_start + members
    live = (rows >= first) & (members <= last_member)
    tail_slots = tl.load(Slots + rows, mask=live, other=-1)
    live &= tail_slots == slot - last_member + members
    dims = tl.arange(0, HEAD_DIM)
    raw = tl.load(Raw + rows[:, None] * stride_raw + dims[None, :], mask=live[:, None], other=0)
    tl.store(pending + members[:, None] * HEAD_DIM + dims[None, :], raw, mask=live[:, None])
    first_slot = tl.load(Slots + group_start, mask=group_start >= first, other=-1)
    if first_slot == slot - last_member:
        rope = pending + (RATIO - 1) * HEAD_DIM
        _store_index_group_rope(rope, Cos, Sin, group_start, stride_cos, stride_sin, ROPE_HALF)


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
    *,
    bf16_index_rope: bool = False,
    is_decoding: bool = False,
) -> None:
    """Maintain one open-group BF16 scratch per page and E4M3 complete groups.

    Decode executes a single token per request and either updates scratch or closes the group. Prefill first closes
    groups, then publishes its tail on the same stream. A chunk can read an old partial group and leave a new one in the
    same physical page. Ordering the launches keeps the old raw keys live through that read.
    """
    cos, sin = rotary_pos_emb
    rope_half = cos.size(1) // 2
    pending_width = (ratio - 1) * raw.size(1) + 2 * rope_half
    if pending.shape != (compressed.size(0), 1, pending_width):
        raise ValueError('Qwen4 index cache requires one pending group per page.')
    _update_index_cache[(raw.size(0),)](
        raw, cos, sin, norm_scale, slots, token_to_request, query_starts, pending, compressed,
        raw.stride(0), cos.stride(0), sin.stride(0), pending.stride(0), eps,
        compressed.size(0), page_size, ratio, raw.size(1), rope_half, bf16_index_rope, is_decoding,
        num_warps=4, enable_fp_fusion=False,
    )
    if not is_decoding:
        _write_index_pending_tail[(query_starts.numel() - 1,)](
            raw, cos, sin, slots, query_starts, pending, raw.stride(0), cos.stride(0), sin.stride(0), pending.stride(0),
            compressed.size(0), page_size, ratio, raw.size(1), rope_half, num_warps=4,
        )


@triton.jit(do_not_specialize=['row_begin', 'row_end', 'num_columns'])
def _score_index(
    Query, Keys, BlockTable, QueryStarts, Visible, Scores,
    stride_query_row, stride_query_head, stride_table_row, stride_scores_row,
    row_begin, row_end, num_columns,
    GROUPS_PER_PAGE: tl.constexpr, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
    TOPK: tl.constexpr, TILE_ROWS: tl.constexpr, TILE_COLUMNS: tl.constexpr, FP16_DECODE: tl.constexpr,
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
    if FP16_DECODE:
        # E4M3 is exactly representable in FP16. One warp uses the same
        # mma.sync FP16-input, FP32-accumulator path as native SM90 decode.
        dot = tl.dot(key.to(tl.float16), q.to(tl.float16), out_dtype=tl.float32)
    else:
        dot = tl.dot(key, q, out_dtype=tl.float32)
    # E4M3FN has no infinities. Even at its maximum magnitude 448,
    # the 128 products per head and the four-head sum fit in FP32.
    # Keep the default non-propagating maximum explicit: a NaN dot
    # contributes zero instead of reaching the finite-score selector.
    relu = tl.maximum(dot, 0.0, propagate_nan=tl.PropagateNan.NONE)
    score = tl.sum(tl.reshape(relu, (TILE_COLUMNS, TILE_ROWS, HEADS)), axis=2)
    tl.store(
        Scores + (rows - row_begin)[None, :] * stride_scores_row + columns[:, None],
        score,
        mask=(visible[None, :] > TOPK) & (columns[:, None] < visible[None, :]) & live[:, None],
    )


def score_qsa_index(query: torch.Tensor, keys: torch.Tensor, block_table: torch.Tensor, query_starts: torch.Tensor,
                    visible: torch.Tensor, row_begin: int, row_end: int, max_query_len: int, num_columns: int,
                    topk: int, out: torch.Tensor | None = None, *,
                    fp16_decode: bool = False) -> torch.Tensor:
    """Write an FP32 score tile of shape ``[row_end - row_begin, num_columns]``.

    Only rows with ``visible > topk`` have scores, and only their leading ``visible`` columns are written.
    Reference decode converts E4M3 inputs exactly to FP16 for FP32-accumulating MMA.
    """
    shape = (row_end - row_begin, num_columns)
    if out is None:
        out = torch.empty(shape, device=query.device, dtype=torch.float32)
    elif out.shape != shape:
        raise ValueError('Qwen4 QSA score buffer does not match the score tile geometry.')
    query_rows = min(row_end - row_begin, max_query_len)
    # A wider FP8 WGMMA tile reuses the same 64 index keys across eight
    # times as many query rows, without changing the reduction dimensions.
    long_hopper_prefill = (not fp16_decode and query_rows >= 128 and num_columns >= 4096
                           and query.is_cuda and torch.version.cuda is not None
                           and torch.cuda.get_device_capability(query.device) == (9, 0))
    tile_rows = 32 if long_hopper_prefill else 4
    tile_columns = 64
    grid = (block_table.size(0), triton.cdiv(query_rows, tile_rows), triton.cdiv(num_columns, tile_columns))
    _score_index[grid](
        query, keys, block_table, query_starts, visible, out, *query.stride()[:2],
        block_table.stride(0), out.stride(0), row_begin, row_end, num_columns,
        keys.size(1), query.size(1), query.size(2), topk, tile_rows, tile_columns, fp16_decode,
        num_warps=1 if fp16_decode else 4,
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
