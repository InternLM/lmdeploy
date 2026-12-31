# Copyright (c) OpenMMLab. All rights reserved.
"""Packed FP32 four-tap KDA short convolution for Ascend Prefill."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prefill_conv(x, weights, out, tokens, channels, x_stride, ROWS: tl.constexpr, FEATURES: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    col = tl.program_id(1) * FEATURES + tl.arange(0, FEATURES)
    # The first three outputs of each request are replaced below. The
    # remaining rows need only the packed input and never read the cache.
    valid = (row[:, None] < tokens) & (col[None, :] < channels)
    acc = tl.full((ROWS, FEATURES), 0, tl.float32)
    for tap in tl.static_range(4):
        pos = row - (3 - tap)
        value = tl.load(x + pos[:, None] * x_stride + col[None, :],
                        valid & (pos[:, None] >= 0), other=0).to(tl.float32)
        weight = tl.load(weights + tap * channels + col, col < channels, other=0)
        acc = acc + value * weight[None, :]
    activated = acc / (1.0 + tl.exp(-acc))
    tl.store(out + row[:, None] * channels + col[None, :], activated, valid)


@triton.jit
def _repair_heads(x, weights, state, cu, state_ids, initials, read, out, channels,
                  x_stride, state_row, state_time, RING: tl.constexpr, FEATURES: tl.constexpr):
    req = tl.program_id(0)
    pos = tl.arange(0, 4)
    col = tl.program_id(1) * FEATURES + tl.arange(0, FEATURES)
    start = tl.load(cu + req).to(tl.int64)
    end = tl.load(cu + req + 1).to(tl.int64)
    cache = tl.load(state_ids + req).to(tl.int64)
    has_initial = (tl.load(initials + req) != 0) & (cache >= 0)
    # Never borrow a token from an adjacent request, even for short chunks.
    rows_ok = (pos < 3) & (start + pos < end)
    cols_ok = col < channels
    acc = tl.full((4, FEATURES), 0, tl.float32)
    for tap in tl.static_range(4):
        relative = pos - (3 - tap)
        from_input = rows_ok & (relative >= 0)
        value = tl.load(x + (start + relative[:, None]) * x_stride + col[None, :],
                        from_input[:, None] & cols_ok[None, :], other=0).to(tl.float32)
        if tap < 3:
            from_history = rows_ok & (relative < 0) & has_initial
            history_pos = relative + 3
            if RING:
                history_pos = tl.load(read + req * 3 + history_pos, from_history, other=0).to(tl.int32)
            history = tl.load(state + cache * state_row + history_pos[:, None] * state_time + col[None, :],
                              from_history[:, None] & cols_ok[None, :], other=0).to(tl.float32)
            value = tl.where(from_input[:, None], value, history)
        weight = tl.load(weights + tap * channels + col, cols_ok, other=0)
        acc = acc + value * weight[None, :]
    activated = acc / (1.0 + tl.exp(-acc))
    tl.store(out + (start + pos[:, None]) * channels + col[None, :], activated,
             rows_ok[:, None] & cols_ok[None, :])


@triton.jit
def _write_tail(x, state, cu, state_ids, output_ids, initials, read, write, channels,
                x_stride, state_row, state_time,
                RING: tl.constexpr, TAIL: tl.constexpr, FEATURES: tl.constexpr):
    req = tl.program_id(0)
    col = tl.program_id(1) * FEATURES + tl.arange(0, FEATURES)
    tail = tl.arange(0, 4)
    start = tl.load(cu + req).to(tl.int64)
    end = tl.load(cu + req + 1).to(tl.int64)
    cache = tl.load(state_ids + req).to(tl.int64)
    has_initial = tl.load(initials + req) != 0
    pos = end - TAIL + tail
    target = tl.load(output_ids + req).to(tl.int64)
    valid = (tail < TAIL) & (end > start) & (target >= 0)
    from_input = valid & (pos >= start)
    # Read the old tail before overwriting any of this request's ring.
    from_history = valid & (pos < start) & has_initial
    history_pos = tl.maximum(pos - start + 3, 0)
    if RING:
        history_pos = tl.load(read + req * 3 + history_pos, from_history, other=0).to(tl.int32)
        destination = tl.load(write + req * 4 + tail).to(tl.int32)
    else:
        destination = tail
    new_value = tl.load(x + pos[:, None] * x_stride + col[None, :],
                        from_input[:, None] & (col[None, :] < channels), other=0)
    old_value = tl.load(state + cache * state_row + history_pos[:, None] * state_time + col[None, :],
                        from_history[:, None] & (col[None, :] < channels), other=0)
    value = tl.where(from_input[:, None], new_value, old_value)
    tl.store(state + target * state_row + destination[:, None] * state_time + col[None, :],
             value, valid[:, None] & (col[None, :] < channels))


def causal_conv1d_prefill(x, weights, state, cu_seqlens, state_ids, initials, read_offsets, write_offsets,
                          output_ids=None):
    """Execute packed QKV convolution, then commit each request's raw tail."""
    tokens, channels = x.shape
    result = torch.empty_like(x, memory_format=torch.contiguous_format)
    ring = read_offsets is not None
    requests = state_ids.numel()
    if cu_seqlens.numel() != requests + 1 or initials.numel() != requests:
        raise ValueError('KDA prefill requires one state ID and history flag per sequence.')
    if ring and (read_offsets.shape != (requests, 3) or write_offsets.shape != (requests, 4)):
        raise ValueError('Four-tap KDA requires three read offsets and four write offsets per sequence.')
    state_ids = state_ids.contiguous()
    cu_seqlens = cu_seqlens.contiguous()
    initials = initials.contiguous()
    read = read_offsets.contiguous() if ring else state_ids
    write = write_offsets.contiguous() if ring else state_ids
    feature_tiles = triton.cdiv(channels, 512)
    _prefill_conv[(triton.cdiv(tokens, 16), feature_tiles)](
        x, weights, result, tokens, channels, x.stride(0), 16, 512)
    request_grid = (requests, feature_tiles)
    _repair_heads[request_grid](
        x, weights, state, cu_seqlens, state_ids, initials, read, result,
        channels, x.stride(0), state.stride(0), state.stride(1), ring, 512)
    targets = state_ids if output_ids is None else output_ids.contiguous()
    _write_tail[request_grid](
        x, state, cu_seqlens, state_ids, targets, initials, read, write, channels, x.stride(0),
        state.stride(0), state.stride(1), ring, 4 if ring else 3, 512,
    )
    return result


@triton.jit
def _indexed_update(x, weights, state, src, dst, out, channels, x_stride, state_stride,
                    WIDTH: tl.constexpr, FEATURES: tl.constexpr):
    req = tl.program_id(0)
    col = tl.program_id(1) * FEATURES + tl.arange(0, FEATURES)
    mask = col < channels
    source = tl.load(src + req).to(tl.int64)
    # One program owns the entire verification window for these channels.
    # Read first: the last writable unit may also be the input.
    ptr = state + source * state_stride + col
    valid = mask & (source > 0)
    a = tl.load(ptr, valid, other=0).to(tl.float32)
    b = tl.load(ptr + channels, valid, other=0).to(tl.float32)
    c = tl.load(ptr + 2 * channels, valid, other=0).to(tl.float32)
    w0 = tl.load(weights + col, mask, other=0).to(tl.float32)
    w1 = tl.load(weights + channels + col, mask, other=0).to(tl.float32)
    w2 = tl.load(weights + 2 * channels + col, mask, other=0).to(tl.float32)
    w3 = tl.load(weights + 3 * channels + col, mask, other=0).to(tl.float32)
    for step in tl.static_range(WIDTH):
        row = req * WIDTH + step
        d = tl.load(x + row * x_stride + col, mask, other=0).to(tl.float32)
        acc = a * w0 + b * w1 + c * w2 + d * w3
        tl.store(out + row * channels + col, acc / (1.0 + tl.exp(-acc)), mask)
        unit = tl.load(dst + row).to(tl.int64)
        target = state + unit * state_stride + col
        write = mask & (unit > 0)
        tl.store(target, b, write)
        tl.store(target + channels, c, write)
        tl.store(target + 2 * channels, d, write)
        a, b, c = b, c, d


def indexed_conv(x, weight, state, meta):
    """Four-tap GLM convolution with independent input and output units."""
    ids = meta.ssm_state_meta
    src, dst = ids.input_state_ids, ids.output_state_ids
    batch, width = dst.shape
    channels = x.size(-1)
    weights = weight.t().contiguous().float()
    if x.stride(-1) != 1 or state.shape[1:] != (3, channels) or weights.shape != (4, channels):
        raise ValueError('Expected token-major four-tap indexed KDA convolution.')
    if not (meta.is_decoding or meta.is_multi_token_decoding):
        return causal_conv1d_prefill(x, weights, state, meta.cu_seqlens, src, src > 0, None, None,
                                     output_ids=dst[:, 0].masked_fill(dst[:, 0] <= 0, -1))
    if x.size(0) != batch * width:
        raise ValueError('Indexed KDA verification requires a complete window per request.')
    result = torch.empty_like(x, memory_format=torch.contiguous_format)
    _indexed_update[(batch, triton.cdiv(channels, 512))](
        x, weights, state, src, dst, result, channels, x.stride(0), state.stride(0), width, 512)
    return result
