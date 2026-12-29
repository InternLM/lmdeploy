# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged Qwen Sparse Attention kernels.

The QAT NVFP4 writer and FP8 index scoring follow vLLM's Qwen4 implementation
in vllm/models/qwen4_exp/nvidia/ops/{qsa_nvfp4,qsa_indexer}.py.
"""

from functools import cache

import torch
import triton
import triton.language as tl


@cache
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@triton.jit
def _fill_decode_coordinates(BlockTable, KVLengths, Positions, Slots, VisibleGroups, table_stride,
                             PAGE_SIZE: tl.constexpr, RATIO: tl.constexpr, REAL_BATCH,
                             OUT_BATCH, BLOCK: tl.constexpr):
    row = tl.arange(0, BLOCK)
    live = row < REAL_BATCH
    out_mask = row < OUT_BATCH
    position = tl.load(KVLengths + row, mask=live, other=0) - 1
    page = tl.load(BlockTable + row * table_stride + position // PAGE_SIZE,
                   mask=live & (position >= 0), other=-1)
    slot = tl.where(page >= 0, page * PAGE_SIZE + position % PAGE_SIZE, -1)
    tl.store(Positions + row, position, mask=out_mask)
    tl.store(Slots + row, slot, mask=out_mask)
    if VisibleGroups is not None:
        tl.store(VisibleGroups + row, (position + 1) // RATIO, mask=out_mask)


def fill_qsa_decode_coordinates(block_table: torch.Tensor, kv_lengths: torch.Tensor, positions: torch.Tensor,
                                slots: torch.Tensor, page_size: int, visible_groups: torch.Tensor | None,
                                ratio: int, *, real_batch: int | None = None) -> None:
    """Stage one live position and physical slot per request for replay."""
    out_batch = kv_lengths.numel()
    active_batch = out_batch if real_batch is None else max(0, min(real_batch, out_batch))
    _fill_decode_coordinates[(1,)](block_table, kv_lengths, positions, slots, visible_groups, block_table.stride(0),
                                   page_size, ratio, active_batch, out_batch, triton.next_power_of_2(out_batch),
                                   num_warps=1)


@triton.jit
def _quantize_nvfp4_store(dst, values, HEAD_DIM: tl.constexpr):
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
    tl.store(dst + tl.arange(0, HEAD_DIM // 2), (lo | (hi << 4)).to(tl.uint8))
    tl.store(dst + HEAD_DIM // 2 + tl.arange(0, HEAD_DIM // 16), scale_bytes)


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
    dst = cache + (slot * KV_HEADS + head) * (HEAD_DIM // 2 + HEAD_DIM // 16)
    _quantize_nvfp4_store(dst, values, HEAD_DIM)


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
    col_block_start = tl.program_id(2)
    if max_visible <= TOPK or col_block_start * TILE_COLUMNS >= max_visible:
        return

    dims = tl.arange(0, HEAD_DIM)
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
        q = q.to(tl.float16)

    limit = tl.cdiv(tl.minimum(max_visible, num_columns), TILE_COLUMNS)
    num_z = tl.num_programs(2)
    for col_block in tl.range(col_block_start, limit, num_z):
        first_column = col_block * TILE_COLUMNS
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
        if FP16_DECODE:
            dot = tl.dot(key.to(tl.float16), q, out_dtype=tl.float32)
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
    long_hopper_prefill = (not fp16_decode and query_rows >= 128 and num_columns >= 512
                           and query.is_cuda and torch.version.cuda is not None
                           and torch.cuda.get_device_capability(query.device) == (9, 0))
    tile_rows = (64 if query_rows >= 256 else 32) if long_hopper_prefill else 4
    tile_columns = 128 if long_hopper_prefill else 64
    num_col_blocks = triton.cdiv(num_columns, tile_columns)
    if long_hopper_prefill:
        row_blocks = triton.cdiv(query_rows, tile_rows) * max(1, block_table.size(0))
        sm_count = _sm_count(query.device.index if query.device.index is not None else torch.cuda.current_device())
        grid_z = min(num_col_blocks, max(16, (2 * sm_count) // max(1, row_blocks)))
    elif fp16_decode and num_col_blocks > 128 and block_table.size(0) * num_col_blocks >= 8192:
        grid_z = min(num_col_blocks, 128)
    else:
        grid_z = num_col_blocks
    grid = (block_table.size(0), triton.cdiv(query_rows, tile_rows), grid_z)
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


@triton.jit
def _main_rmsnorm_256(x_bf16, weight, EPS: tl.constexpr):
    x = x_bf16.to(tl.float32)
    even, odd = tl.split(x.reshape(32, 4, 2))
    pairs = tl.fma(even, even, odd * odd)
    first, second = tl.split(pairs.reshape(32, 2, 2))
    lo, hi = tl.split(first + second)
    inv_rms = tl.rsqrt(tl.sum(lo + hi) / 256 + EPS)
    return (x * inv_rms) * weight


@triton.jit
def _qsa_main_rms_norm_kernel(X, W, Y, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, 256)
    x = tl.load(X + row * 256 + cols)
    weight = tl.load(W + cols)
    tl.store(Y + row * 256 + cols, _main_rmsnorm_256(x, weight, EPS))


def try_qsa_main_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor | None:
    """Apply the SM90 BF16 main Q/K RMSNorm for contiguous 256-dim heads."""
    if (x.ndim not in (2, 3) or x.shape[-1] != 256 or weight.shape != (256,) or x.numel() == 0
            or x.dtype != torch.bfloat16 or weight.dtype != torch.float32 or not x.is_cuda
            or torch.version.cuda is None or torch.is_grad_enabled() or weight.device != x.device
            or not x.is_contiguous() or not weight.is_contiguous()
            or torch.cuda.get_device_capability(x.device) != (9, 0)):
        return None
    out = torch.empty_like(x)
    _qsa_main_rms_norm_kernel[(x.numel() // 256,)](x, weight, out, eps, num_warps=1)
    return out


@triton.jit
def _main_norm_rope_256(x_bf16, weight, cos, sin, dims, EPS: tl.constexpr):
    normed = _main_rmsnorm_256(x_bf16, weight, EPS).to(tl.bfloat16).to(tl.float32)
    partner = tl.gather(normed, (dims + 32) % 64, axis=0)
    signed = tl.where(dims < 32, -partner, partner)
    rotated = normed * cos + signed * sin
    return tl.where(dims < 64, rotated, normed).to(tl.bfloat16)


@triton.jit
def _fused_qsa_prepare_kernel(
    Proj, QNormW, KNormW, IdxQNormW, Cos, Sin, Slots,
    QOut, GateOut, KCache, VCache, IdxQOut,
    IdxKPending, IdxKCache, IdxKNormW,
    stride_proj, stride_cos, stride_sin, stride_pending, num_pages,
    main_eps: tl.constexpr, idx_eps: tl.constexpr, idx_k_eps: tl.constexpr,
    PAGE_SIZE: tl.constexpr, NEED_IDX_Q: tl.constexpr, FUSE_DECODE_IDX_K: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    pid1 = tl.program_id(1)
    row_proj = Proj + token * stride_proj

    if pid1 < 16:
        dims256 = tl.arange(0, 256)
        q_raw = tl.load(row_proj + pid1 * 512 + dims256)
        gate_raw = tl.load(row_proj + pid1 * 512 + 256 + dims256)
        q_w = tl.load(QNormW + dims256)
        cos_q = tl.load(Cos + token * stride_cos + dims256 % 64).to(tl.float32)
        sin_q = tl.load(Sin + token * stride_sin + dims256 % 64).to(tl.float32)
        q_rot = _main_norm_rope_256(q_raw, q_w, cos_q, sin_q, dims256, main_eps)
        out_off = (token * 16 + pid1) * 256 + dims256
        tl.store(QOut + out_off, q_rot)
        tl.store(GateOut + out_off, gate_raw)
    elif pid1 < 18:
        kv_head = pid1 - 16
        slot = tl.load(Slots + token).to(tl.int64)
        if slot < 0 or slot >= num_pages * PAGE_SIZE:
            return
        dims256_kv = tl.arange(0, 256)
        k_raw = tl.load(row_proj + 8192 + kv_head * 256 + dims256_kv)
        v_raw = tl.load(row_proj + 8704 + kv_head * 256 + dims256_kv)
        k_w = tl.load(KNormW + dims256_kv)
        cos_k = tl.load(Cos + token * stride_cos + dims256_kv % 64).to(tl.float32)
        sin_k = tl.load(Sin + token * stride_sin + dims256_kv % 64).to(tl.float32)
        k_rot = _main_norm_rope_256(k_raw, k_w, cos_k, sin_k, dims256_kv, main_eps)
        cache_off = (slot * 2 + kv_head) * 144
        _quantize_nvfp4_store(KCache + cache_off, k_rot.to(tl.float32), 256)
        _quantize_nvfp4_store(VCache + cache_off, v_raw.to(tl.float32), 256)
    elif pid1 < 22:
        if not NEED_IDX_Q:
            return
        ih = pid1 - 18
        dims128 = tl.arange(0, 128)
        x_i = tl.load(row_proj + 9216 + ih * 128 + dims128).to(tl.float32)
        w_i = tl.load(IdxQNormW + dims128)
        var_i = tl.sum(x_i * x_i, axis=0) * float(1.0 / 128)
        normed_i = (w_i * (x_i * tl.math.rsqrt(var_i + idx_eps))).to(tl.bfloat16)
        cos_i = tl.load(Cos + token * stride_cos + dims128 % 32)
        sin_i = tl.load(Sin + token * stride_sin + dims128 % 32)
        res_i = _index_rope_bf16_fma(normed_i, cos_i, sin_i, dims128, 32)
        tl.store(IdxQOut + (token * 4 + ih) * 128 + dims128, res_i)
    else:
        if not FUSE_DECODE_IDX_K:
            return
        slot = tl.load(Slots + token).to(tl.int64)
        if slot < 0 or slot >= num_pages * PAGE_SIZE:
            return
        group = slot // 4
        member = slot % 4
        pending_base = IdxKPending + (slot // PAGE_SIZE) * stride_pending
        rope = pending_base + 3 * 128
        dims128 = tl.arange(0, 128)
        if member < 3:
            raw_key = tl.load(row_proj + 9728 + dims128)
            tl.store(pending_base + member * 128 + dims128, raw_key)
            if member == 0:
                _store_index_group_rope(rope, Cos, Sin, token, stride_cos, stride_sin, 32)
        else:
            k0 = tl.load(pending_base + dims128).to(tl.float32)
            k1 = tl.load(pending_base + 128 + dims128).to(tl.float32)
            k2 = tl.load(pending_base + 256 + dims128).to(tl.float32)
            k3 = tl.load(row_proj + 9728 + dims128).to(tl.float32)
            pooled = (((k0 + k1) + (k2 + k3)) * 0.25).to(tl.bfloat16).to(tl.float32)
            inv_rms = tl.rsqrt(tl.sum(pooled * pooled, axis=0) / 128 + idx_k_eps)
            scale = tl.load(IdxKNormW + dims128).to(tl.float32)
            normalized = (pooled * inv_rms * scale).to(tl.bfloat16)
            cos_k = tl.load(rope + dims128 % 32)
            sin_k = tl.load(rope + 32 + dims128 % 32)
            key = _index_rope_bf16_fma(normalized, cos_k, sin_k, dims128, 32)
            key = key.to(tl.bfloat16).to(IdxKCache.dtype.element_ty)
            tl.store(IdxKCache + group * 128 + dims128, key)


def fused_qsa_prepare(
    proj: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    idx_q_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slots: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    main_eps: float,
    idx_eps: float,
    need_idx_q: bool,
    idx_k_pending: torch.Tensor | None = None,
    idx_k_cache: torch.Tensor | None = None,
    idx_k_norm_w: torch.Tensor | None = None,
    idx_k_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused Q/gate/K/V/index-Q (and single-token decode index-K) norm, RoPE,
    E4M3 quant, and NVFP4 KV store."""
    tokens = proj.size(0)
    q_out = torch.empty((tokens, 16, 256), dtype=torch.bfloat16, device=proj.device)
    gate_out = torch.empty((tokens, 16, 256), dtype=torch.bfloat16, device=proj.device)
    idx_q_out = torch.empty((tokens, 4, 128), dtype=torch.float8_e4m3fn, device=proj.device) if need_idx_q else None
    dummy_idx = idx_q_out if idx_q_out is not None else torch.empty((0,), dtype=torch.float8_e4m3fn, device=proj.device)
    fuse_decode_idx_k = idx_k_pending is not None and idx_k_cache is not None and idx_k_norm_w is not None
    grid_y = 23 if fuse_decode_idx_k else 22
    pend_arg = idx_k_pending if fuse_decode_idx_k else q_out
    cache_arg = idx_k_cache if fuse_decode_idx_k else dummy_idx
    norm_arg = idx_k_norm_w if fuse_decode_idx_k else q_norm_w
    pend_stride = idx_k_pending.stride(0) if fuse_decode_idx_k else 0
    _fused_qsa_prepare_kernel[(tokens, grid_y)](
        proj, q_norm_w, k_norm_w, idx_q_norm_w, cos, sin, slots,
        q_out, gate_out, key_cache, value_cache, dummy_idx,
        pend_arg, cache_arg, norm_arg,
        proj.stride(0), cos.stride(0), sin.stride(0), pend_stride, key_cache.size(0),
        main_eps, idx_eps, idx_k_eps, key_cache.size(1), need_idx_q, fuse_decode_idx_k,
        num_warps=1,
    )
    return q_out, gate_out, idx_q_out
