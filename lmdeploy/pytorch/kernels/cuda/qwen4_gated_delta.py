# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
#
# The packed decode follows vLLM's integration of Flash Linear Attention.
# The original Flash Linear Attention code is provided under the MIT License.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Qwen4 SM90 convolution, gate preparation and packed GDN decode.

The rounding boundaries follow the Qwen4 release: native prefill convolution
and Q/K normalization keep FP32 intermediates, while decode rounds each
convolution product and uses pairs for the FP32 recurrence dot products.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .gated_delta_preprocess import gated_delta_beta_decay


@triton.jit
def _prefill_channel(X, W, State, token, start, channel, slot, ROW_STRIDE: tl.constexpr,
                     UNIT_STRIDE: tl.constexpr, CHANNEL_STRIDE: tl.constexpr, TAP_STRIDE: tl.constexpr,
                     UNITS: tl.constexpr):
    row = token * ROW_STRIDE + channel
    step = token - start
    x0 = tl.load(X + row - 3 * ROW_STRIDE, step >= 3, 0).to(tl.float32)
    x1 = tl.load(X + row - 2 * ROW_STRIDE, step >= 2, 0).to(tl.float32)
    x2 = tl.load(X + row - ROW_STRIDE, step >= 1, 0).to(tl.float32)
    x3 = tl.load(X + row).to(tl.float32)
    history = State + slot * UNIT_STRIDE + channel * CHANNEL_STRIDE + step * TAP_STRIDE
    valid = (slot > 0) & (slot < UNITS)
    x0 += tl.load(history, valid & (step < 3), 0).to(tl.float32)
    x1 += tl.load(history + TAP_STRIDE, valid & (step < 2), 0).to(tl.float32)
    x2 += tl.load(history + 2 * TAP_STRIDE, valid & (step < 1), 0).to(tl.float32)
    w0 = tl.load(W + channel * 4).to(tl.float32)
    w1 = tl.load(W + channel * 4 + 1).to(tl.float32)
    w2 = tl.load(W + channel * 4 + 2).to(tl.float32)
    w3 = tl.load(W + channel * 4 + 3).to(tl.float32)
    acc = tl.fma(x2, w2, x3 * w3)
    acc = tl.fma(x1, w1, acc)
    acc = tl.fma(x0, w0, acc)
    half = acc * 0.5
    tanh = tl.inline_asm_elementwise('tanh.approx.f32 $0, $1;', '=f,f', [half], dtype=tl.float32,
                                    is_pure=True, pack=1)
    return tl.fma(half, tanh, half)


@triton.jit
def _prefill_qkv(X, W, State, Lengths, SeqIdx, Sources, Q, K, V, ROW_STRIDE: tl.constexpr,
                 UNIT_STRIDE: tl.constexpr, CHANNEL_STRIDE: tl.constexpr, TAP_STRIDE: tl.constexpr,
                 UNITS: tl.constexpr, KEY_HEADS: tl.constexpr, VALUE_HEADS: tl.constexpr):
    token, head = tl.program_id(0), tl.program_id(1)
    sequence = tl.load(SeqIdx + token)
    start = tl.load(Lengths + sequence).to(tl.int32)
    slot = tl.load(Sources + sequence)
    offset = tl.arange(0, 32) * 4
    channel = head * 128 + offset
    y0 = _prefill_channel(X, W, State, token, start, channel, slot, ROW_STRIDE,
                          UNIT_STRIDE, CHANNEL_STRIDE, TAP_STRIDE, UNITS)
    y1 = _prefill_channel(X, W, State, token, start, channel + 1, slot, ROW_STRIDE,
                          UNIT_STRIDE, CHANNEL_STRIDE, TAP_STRIDE, UNITS)
    y2 = _prefill_channel(X, W, State, token, start, channel + 2, slot, ROW_STRIDE,
                          UNIT_STRIDE, CHANNEL_STRIDE, TAP_STRIDE, UNITS)
    y3 = _prefill_channel(X, W, State, token, start, channel + 3, slot, ROW_STRIDE,
                          UNIT_STRIDE, CHANNEL_STRIDE, TAP_STRIDE, UNITS)
    if head < 2 * KEY_HEADS:
        # The first contracted pair rounds channel 1's square before adding
        # channel 0's product. Reversing the pair changes BF16 midpoint ties.
        local = tl.fma(y0, y0, y1 * y1)
        local = tl.fma(y2, y2, local)
        local = tl.fma(y3, y3, local)
        inv = tl.rsqrt(tl.sum(local, 0) + 1e-6)
        y0, y1, y2, y3 = y0 * inv, y1 * inv, y2 * inv, y3 * inv
        if head < KEY_HEADS:
            out = Q + (token * KEY_HEADS + head) * 128 + offset
        else:
            out = K + (token * KEY_HEADS + head - KEY_HEADS) * 128 + offset
    else:
        out = V + (token * VALUE_HEADS + head - 2 * KEY_HEADS) * 128 + offset
    tl.store(out, y0)
    tl.store(out + 1, y1)
    tl.store(out + 2, y2)
    tl.store(out + 3, y3)


def prefill_qkv(x, weight, conv, cu_seqlens, seq_idx, source, key_heads, value_heads):
    """Apply the width-four convolution and normalize Q/K before BF16
    storage."""
    rows = x.shape[0]
    q = x.new_empty((rows, key_heads, 128))
    k = torch.empty_like(q)
    v = x.new_empty((rows, value_heads, 128))
    _prefill_qkv[(rows, 2 * key_heads + value_heads)](
        x, weight, conv, cu_seqlens, seq_idx, source, q, k, v, x.stride(0), *conv.stride(), conv.shape[0],
        key_heads, value_heads, num_warps=1)
    return q, k, v


@triton.jit
def _prefill_gates(A, B, LogA, Bias, Decay, Beta, N: tl.constexpr, HEADS: tl.constexpr,
                   A_STRIDE: tl.constexpr, B_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, head = index // HEADS, index % HEADS
    a = tl.load(A + row * A_STRIDE + head, index < N, 0).to(tl.float32)
    b = tl.load(B + row * B_STRIDE + head, index < N, 0).to(tl.float32)
    dt = a + tl.load(Bias + head).to(tl.float32)
    log_a = tl.load(LogA + head).to(tl.float32)
    tail = libdevice.fast_logf(1.0 + libdevice.fast_expf(-tl.abs(dt)))
    softplus = tl.where(dt <= 20, tl.where(dt > 0, dt + tail, tail), dt)
    g = -libdevice.fast_expf(log_a) * softplus
    beta = tl.div_rn(1.0, 1.0 + libdevice.fast_expf(-b))
    tl.store(Decay + index, libdevice.fast_expf(g), index < N)
    tl.store(Beta + index, beta, index < N)


def prefill_gates(a, b, a_log, dt_bias):
    """Return FP32 exp(g) and beta for FlashInfer's Hopper chunk operator."""
    decay = a.new_empty(a.shape, dtype=torch.float32)
    beta = torch.empty_like(decay)
    _prefill_gates[(triton.cdiv(a.numel(), 128), )](
        a, b, a_log, dt_bias, decay, beta, a.numel(), a.shape[-1], a.stride(0), b.stride(0), 128)
    return decay, beta


@triton.jit
def _indexed_prefill_conv_qkv(X, Weight, History, Source, Out, TOKENS: tl.constexpr, SLOTS: tl.constexpr,
                             X_STRIDE: tl.constexpr, SLOT_STRIDE: tl.constexpr, CHANNEL_STRIDE: tl.constexpr,
                             TAP_STRIDE: tl.constexpr, FIRST_CHANNEL: tl.constexpr, VALUE: tl.constexpr,
                             GROUPED_QK: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    token_tile, head = tl.program_id(0), tl.program_id(1)
    row = token_tile * BT + tl.arange(0, BT)
    feature = tl.arange(0, BC)
    channel = FIRST_CHANNEL + head * BC + feature
    mask = row[:, None] < TOKENS
    acc = tl.full((BT, BC), 0, tl.float32)
    slot = tl.load(Source, token_tile == 0, other=-1).to(tl.int64)
    for tap in tl.static_range(4):
        position = row + tap - 3
        weight = tl.load(Weight + channel * 4 + tap).to(tl.float32)
        current = tl.load(X + position[:, None] * X_STRIDE + channel[None, :],
                          mask & (position[:, None] >= 0), other=0)
        if tap < 3:
            previous = tl.load(History + slot * SLOT_STRIDE + channel[None, :] * CHANNEL_STRIDE
                               + (row + tap)[:, None] * TAP_STRIDE,
                               (position[:, None] < 0) & (slot >= 0) & (slot < SLOTS), other=0)
            current = tl.where(position[:, None] >= 0, current, previous)
        acc = tl.fma(weight[None, :], current.to(tl.float32), acc)

    # TileLang compiles the continuation's SiLU with CUDA fast math. Its
    # BF16 convolution output is the input to the subsequent Q/K normalization.
    sigmoid = libdevice.fast_dividef(1.0, 1.0 + libdevice.fast_expf(-acc))
    conv = (sigmoid * acc).to(tl.bfloat16)
    if VALUE:
        tl.store(Out + row[:, None] * 4096 + head * BC + feature[None, :], conv, mask)
    else:
        x = conv.to(tl.float32)
        inverse_norm = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) + 1e-6)
        x = x * inverse_norm[:, None]
        if GROUPED_QK:
            offset = row[:, None] * 2048 + head * BC + feature[None, :]
            tl.store(Out + offset, x, mask)
        else:
            offset = row[:, None] * 4096 + (2 * head) * BC + feature[None, :]
            tl.store(Out + offset, x, mask)
            tl.store(Out + offset + BC, x, mask)


@triton.jit
def _indexed_prefill_gates(A, B, LogScale, Bias, G, Beta, N: tl.constexpr,
                           A_STRIDE: tl.constexpr, B_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, head = index // 32, index % 32
    mask = index < N
    a = tl.load(A + row * A_STRIDE + head, mask, other=0).to(tl.float32)
    b = tl.load(B + row * B_STRIDE + head, mask, other=0).to(tl.float32)
    dt = tl.load(Bias + head).to(tl.float32)
    log_scale = tl.load(LogScale + head).to(tl.float32)
    beta, g = gated_delta_beta_decay(b, a, dt, log_scale)
    tl.store(G + index, g, mask)
    tl.store(Beta + index, beta, mask)


def indexed_prefill_inputs(x, weight, conv, source, a, b, a_log_exp, dt_bias, *, grouped_qk=False):
    """Prepare one indexed Qwen4 prefill with the existing BF16 and FP32
    boundaries."""
    rows = x.size(0)
    q_heads = 16 if grouped_qk else 32
    q, k = (x.new_empty((1, rows, q_heads, 128)) for _ in range(2))
    v = x.new_empty((1, rows, 32, 128))
    bt = 16
    for output, first_channel in ((q, 0), (k, 2048), (v, 4096)):
        value = first_channel == 4096
        bc = 512 if value else 128
        blocks = (4096 if value else 2048) // bc
        _indexed_prefill_conv_qkv[(triton.cdiv(rows, bt), blocks)](
            x, weight, conv, source, output, rows, conv.size(0), x.stride(0), *conv.stride(),
            first_channel, value, grouped_qk, bt, bc, num_warps=4)
    log_decay = a.new_empty((1, rows, 32), dtype=torch.float32)
    beta = b.new_empty((1, rows, 32))
    _indexed_prefill_gates[(triton.cdiv(a.numel(), 256),)](
        a, b, a_log_exp, dt_bias, log_decay, beta, a.numel(), a.stride(0), b.stride(0), 256)
    return q, k, v, log_decay, beta


@triton.jit
def _decode_conv(X, W, State, Sources, Targets, Out, CHANNELS: tl.constexpr, ROW_STRIDE: tl.constexpr,
                 UNIT_STRIDE: tl.constexpr, CHANNEL_STRIDE: tl.constexpr, TAP_STRIDE: tl.constexpr,
                 UNITS: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    channel = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    source, dest = tl.load(Sources + token), tl.load(Targets + token)
    read = (source >= 0) & (source < UNITS) & (channel < CHANNELS)
    write = read & (dest > 0) & (dest < UNITS)
    old = State + source * UNIT_STRIDE + channel * CHANNEL_STRIDE
    new = State + dest * UNIT_STRIDE + channel * CHANNEL_STRIDE
    x0 = tl.load(old, read, 0)
    x1 = tl.load(old + TAP_STRIDE, read, 0)
    x2 = tl.load(old + 2 * TAP_STRIDE, read, 0)
    x3 = tl.load(X + token * ROW_STRIDE + channel, channel < CHANNELS, 0)
    w0 = tl.load(W + channel * 4, channel < CHANNELS, 0)
    w1 = tl.load(W + channel * 4 + 1, channel < CHANNELS, 0)
    w2 = tl.load(W + channel * 4 + 2, channel < CHANNELS, 0)
    w3 = tl.load(W + channel * 4 + 3, channel < CHANNELS, 0)
    acc = (x0 * w0).to(tl.bfloat16).to(tl.float32)
    acc += (x1 * w1).to(tl.bfloat16).to(tl.float32)
    acc += (x2 * w2).to(tl.bfloat16).to(tl.float32)
    acc += (x3 * w3).to(tl.bfloat16).to(tl.float32)
    out = acc / (1.0 + tl.exp(-acc))
    tl.store(Out + token * CHANNELS + channel, tl.where(read, out, 0), channel < CHANNELS)
    tl.store(new, x1, write)
    tl.store(new + TAP_STRIDE, x2, write)
    tl.store(new + 2 * TAP_STRIDE, x3, write)


def decode_conv(x, weight, conv, source, dest):
    """Filter BF16 projections and shift three cached inputs per channel.

    Round each of the four convolution products to BF16 before summing in FP32 and applying SiLU. Return a BF16
    tensor shaped like ``x`` and save the shifted history to valid nonzero destination slots.
    """
    channels = x.shape[-1]
    out = x.new_empty(x.shape)
    _decode_conv[(x.shape[0], triton.cdiv(channels, 256))](
        x, weight, conv, source, dest, out, channels, x.stride(0), *conv.stride(), conv.shape[0], 256)
    return out


@triton.jit
def _paired_dot(x, y, ROWS: tl.constexpr):
    even_x, odd_x = tl.split(tl.reshape(x, (ROWS, 32, 2, 2)))
    even_y, odd_y = tl.split(tl.reshape(y, (ROWS, 32, 2, 2)))
    x0, x2 = tl.split(even_x)
    x1, x3 = tl.split(odd_x)
    y0, y2 = tl.split(even_y)
    y1, y3 = tl.split(odd_y)
    low = tl.fma(x0, y0, x1 * y1)
    high = tl.fma(x2, y2, x3 * y3)
    return tl.sum(low + high, axis=1)


@triton.jit
def _decode_recurrent(X, A, B, LogA, Bias, State, Sources, Targets, Out, X_STRIDE: tl.constexpr,
                      A_STRIDE: tl.constexpr, B_STRIDE: tl.constexpr, UNIT_STRIDE: tl.constexpr,
                      KEY_HEADS: tl.constexpr, VALUE_HEADS: tl.constexpr, UNITS: tl.constexpr,
                      SCALE: tl.constexpr, TILE_V: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    token, v_head = row // VALUE_HEADS, row % VALUE_HEADS
    k_head = v_head // (VALUE_HEADS // KEY_HEADS)
    j = tl.arange(0, 128)
    v_index = tile * TILE_V + tl.arange(0, TILE_V)
    source, dest = tl.load(Sources + token), tl.load(Targets + token)
    out = Out + row * 128 + v_index
    if (source < 0) | (source >= UNITS):
        tl.store(out, 0)
        return

    offset = v_head * 128 * 128 + v_index[:, None] * 128 + j[None, :]
    state = tl.load(State + source * UNIT_STRIDE + offset).to(tl.float32)
    x = X + token * X_STRIDE
    q = tl.load(x + k_head * 128 + j).to(tl.float32)
    k = tl.load(x + (KEY_HEADS + k_head) * 128 + j).to(tl.float32)
    v = tl.load(x + 2 * KEY_HEADS * 128 + v_head * 128 + v_index).to(tl.float32)
    q_row = tl.reshape(q, (1, 128))
    k_row = tl.reshape(k, (1, 128))
    q = q / tl.sqrt(tl.sum(_paired_dot(q_row, q_row, 1)) + 1e-6)
    k = k / tl.sqrt(tl.sum(_paired_dot(k_row, k_row, 1)) + 1e-6)
    q = q * SCALE
    a = tl.load(A + token * A_STRIDE + v_head).to(tl.float32)
    b = tl.load(B + token * B_STRIDE + v_head).to(tl.float32)
    dt = a + tl.load(Bias + v_head).to(tl.float32)
    softplus = tl.where(dt <= 20.0, tl.log(1.0 + tl.exp(dt)), dt)
    g = -tl.exp(tl.load(LogA + v_head).to(tl.float32)) * softplus
    state *= tl.exp(g)
    v -= _paired_dot(state, tl.broadcast_to(k[None, :], (TILE_V, 128)), TILE_V)
    v *= tl.sigmoid(b)
    state += v[:, None] * k[None, :]
    tl.store(out, _paired_dot(state, tl.broadcast_to(q[None, :], (TILE_V, 128)), TILE_V))
    if (dest > 0) & (dest < UNITS):
        tl.store(State + dest * UNIT_STRIDE + offset, state)


def decode_recurrent(x, a, b, a_log, dt_bias, state, source, dest, key_heads, value_heads):
    """Run one recurrent update from each packed Q/K/V projection row.

    Q/K normalization and recurrent contractions use paired FP32 dot products. Return BF16 with shape
    ``[tokens, value_heads, 128]`` and write FP32 state to valid nonzero destination slots.
    """
    out = x.new_empty((x.shape[0], value_heads, 128))
    _decode_recurrent[(32, x.shape[0] * value_heads)](
        x, a, b, a_log, dt_bias, state, source, dest, out, x.stride(0), a.stride(0), b.stride(0), state.stride(0),
        key_heads, value_heads, state.shape[0], 128**-0.5, 4, num_warps=1, num_stages=3)
    return out
