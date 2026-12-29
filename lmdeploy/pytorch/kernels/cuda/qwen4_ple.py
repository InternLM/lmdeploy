# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 PLE convolution-input RMSNorm with the f247de72 SM90 reduction
order."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _ple_conv_rmsnorm(X, W, Y, EPS: tl.constexpr, STREAMS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    feature = tl.arange(0, 2048)
    x = tl.load(X + row * 2048 + feature).to(tl.float32)

    # Four warps process eight contiguous values per lane in each 1024-value
    # half. The reference sums adjacent square pairs, then joins the halves.
    even, odd = tl.split(x.reshape((2, 128, 4, 2)))
    pairs = tl.fma(even, even, odd * odd)
    lo, hi = tl.split(pairs.reshape((2, 128, 2, 2)))
    lo, hi = tl.split(lo + hi)
    first, second = tl.split((lo + hi).trans())
    inv_rms = tl.rsqrt(tl.sum(first + second) / 2048 + EPS)

    weight = tl.load(W + (row % STREAMS) * 2048 + feature).to(tl.float32)
    tl.store(Y + row * 2048 + feature, (x * inv_rms) * (1.0 + weight))


def ple_conv_rmsnorm(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply the observed Hopper RMSNorm to contiguous BF16 PLE stream rows."""
    out = torch.empty_like(hidden_states)
    _ple_conv_rmsnorm[(hidden_states.numel() // 2048,)](hidden_states,
                                                     weight,
                                                     out,
                                                     eps,
                                                     weight.numel() // 2048,
                                                     num_warps=4)
    return out


def try_ple_conv_rmsnorm(hidden_states: torch.Tensor, weight: torch.Tensor, hidden_size: int,
                         eps: float) -> torch.Tensor | None:
    """Select the measured inference path for the supported PLE geometry."""
    if (hidden_size != 2048 or not hidden_states.is_cuda or torch.version.cuda is None
            or torch.is_grad_enabled() or hidden_states.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16 or hidden_states.numel() == 0
            or hidden_states.shape[-1] != weight.numel() or weight.numel() % hidden_size
            or weight.device != hidden_states.device or not hidden_states.is_contiguous()
            or not weight.is_contiguous() or torch.cuda.get_device_capability(hidden_states.device) != (9, 0)):
        return None
    return ple_conv_rmsnorm(hidden_states, weight, eps)


@triton.jit
def _ple_prefill_conv_residual(Current, Hidden, Gated, Weight, History, Source, HasHistory, Out,
                               TOKENS: tl.constexpr, SLOT_STRIDE: tl.constexpr, TIME_STRIDE: tl.constexpr,
                               BT: tl.constexpr, BC: tl.constexpr):
    tile = tl.program_id(1)
    row = tile * BT + tl.arange(0, BT)
    feature = tl.program_id(0) * BC + tl.arange(0, BC)
    offset = row[:, None] * 8192 + feature[None, :]
    mask = row[:, None] < TOKENS
    acc = tl.full((BT, BC), 0, tl.float32)
    # Four oldest-to-newest taps. Only the first tile can see the saved window.
    has_history = tl.load(HasHistory, tile == 0, other=False)
    slot = tl.load(Source, tile == 0, other=0).to(tl.int64)
    for tap in tl.static_range(4):
        delay = (3 - tap) * 3
        value = tl.load(Current + offset - delay * 8192, mask & (row[:, None] >= delay), other=0)
        if delay > 0:
            if tile == 0:
                old = tl.load(History + slot * SLOT_STRIDE + (row + 9 - delay)[:, None] * TIME_STRIDE
                              + feature[None, :], has_history & (row[:, None] < delay), other=0)
                value = tl.where(row[:, None] < delay, old, value)
        w = tl.load(Weight + feature * 4 + tap).to(tl.float32)
        acc = tl.fma(value.to(tl.float32), w[None, :], acc)

    # Keep the three BF16 materialization points from the eager operations.
    conv = acc.to(tl.bfloat16).to(tl.float32)
    silu = tl.div_rn(conv, 1.0 + libdevice.exp(-conv)).to(tl.bfloat16).to(tl.float32)
    gated = tl.load(Gated + offset, mask, other=0).to(tl.float32)
    residual = tl.load(Hidden + offset, mask, other=0).to(tl.float32)
    update = (gated + silu).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + offset, residual + update, mask)


def try_ple_prefill_conv_residual(current: torch.Tensor, hidden: torch.Tensor, gated: torch.Tensor,
                                  weight: torch.Tensor, history: torch.Tensor, source: torch.Tensor,
                                  has_history: torch.Tensor) -> torch.Tensor | None:
    """Apply the width-four PLE update for a single packed Hopper prefill."""
    if (not hidden.is_cuda or torch.is_grad_enabled() or hidden.shape[-1] != 8192 or weight.shape != (8192, 4)
            or history.shape[1:] != (9, 8192) or history.stride(-1) != 1 or source.numel() != 1
            or torch.cuda.get_device_capability(hidden.device) != (9, 0)
            or any(x.dtype != torch.bfloat16 or x.device != hidden.device for x in
                   (current, hidden, gated, weight, history))
            or not all(x.is_contiguous() for x in (current, hidden, gated, weight))):
        return None
    out = torch.empty_like(hidden)
    bt, bc = 16, 256
    _ple_prefill_conv_residual[(8192 // bc, triton.cdiv(hidden.size(0), bt))](
        current, hidden, gated, weight, history, source, has_history, out, hidden.size(0), *history.stride()[:2],
        bt, bc, num_warps=4)
    return out


@triton.jit
def _ple_grouped_gemma_rmsnorm(X, W, Y, EPS: tl.constexpr, HIDDEN: tl.constexpr,
                               STREAMS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = (pid // STREAMS).to(tl.int64)
    stream = pid % STREAMS
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN
    off = row * (STREAMS * HIDDEN) + stream * HIDDEN + cols
    x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + stream * HIDDEN + cols, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / HIDDEN + EPS)
    y = (x * inv_rms) * (1.0 + w)
    tl.store(Y + off, y, mask=mask)


def try_ple_grouped_gemma_rmsnorm(hidden_states: torch.Tensor, weight: torch.Tensor, hidden_size: int,
                                  eps: float) -> torch.Tensor | None:
    """Fused GroupedGemmaRMSNorm for Qwen4 PLE key/query projections."""
    if (not hidden_states.is_cuda or torch.is_grad_enabled() or hidden_states.numel() == 0
            or not hidden_states.is_contiguous() or not weight.is_contiguous()
            or weight.device != hidden_states.device or weight.dtype != hidden_states.dtype
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.shape[-1] != weight.numel() or weight.numel() % hidden_size
            or hidden_size > 4096):
        return None
    streams = weight.numel() // hidden_size
    rows = hidden_states.numel() // weight.numel()
    out = torch.empty_like(hidden_states)
    block_size = triton.next_power_of_2(hidden_size)
    num_warps = 4 if block_size >= 1024 else 2
    _ple_grouped_gemma_rmsnorm[(rows * streams, )](
        hidden_states, weight, out, eps, hidden_size, streams, block_size, num_warps=num_warps)
    return out


@triton.jit
def _ple_ngram_embed_fp8(InputIds, PrevIds, Mult, Offsets, VocabSizes, Weight, Scale, Out,
                         prev_stride, w_stride, out_stride,
                         EOS_ID: tl.constexpr, NUM_HEADS: tl.constexpr, HEADS_PER_NGRAM: tl.constexpr,
                         HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr, HAS_SCALE: tl.constexpr):
    pid = tl.program_id(0)
    tok_idx = (pid // NUM_HEADS).to(tl.int64)
    head_idx = pid % NUM_HEADS

    tok = tl.load(InputIds + tok_idx).to(tl.int64)
    p0 = tl.load(PrevIds + tok_idx * prev_stride + 0).to(tl.int64)
    p1 = tl.load(PrevIds + tok_idx * prev_stride + 1).to(tl.int64)
    p1 = tl.where(p0 == EOS_ID, tl.full((), EOS_ID, tl.int64), p1)

    m0 = tl.load(Mult + 0).to(tl.int64)
    m1 = tl.load(Mult + 1).to(tl.int64)
    m2 = tl.load(Mult + 2).to(tl.int64)
    mixed0 = (tok * m0) ^ (p0 * m1)
    mixed = tl.where(head_idx < HEADS_PER_NGRAM, mixed0, mixed0 ^ (p1 * m2))

    vs = tl.load(VocabSizes + head_idx).to(tl.int64)
    off = tl.load(Offsets + head_idx).to(tl.int64)
    rem = mixed % vs
    rem = tl.where(rem < 0, rem + vs, rem)
    row_id = rem + off

    cols = tl.arange(0, BLOCK_D)
    mask = cols < HEAD_DIM
    row = tl.load(Weight + row_id * w_stride + cols, mask=mask, other=0.0)
    val = row.to(tl.bfloat16)
    if HAS_SCALE:
        scale = tl.load(Scale).to(tl.bfloat16)
        val = val * scale
    tl.store(Out + tok_idx * out_stride + head_idx * HEAD_DIM + cols, val, mask=mask)


def try_ple_ngram_embed(input_ids: torch.Tensor, previous_ids: torch.Tensor,
                        layer_multipliers: torch.Tensor, offsets: torch.Tensor,
                        vocab_sizes: torch.Tensor, weight: torch.Tensor,
                        weight_scale: torch.Tensor | None, eos_token_id: int,
                        heads_per_ngram: int, out_dtype: torch.dtype) -> torch.Tensor | None:
    """Fused N-gram hash and FP8/BF16 table gather for Qwen4 PLE."""
    num_tokens = input_ids.numel()
    num_heads = offsets.numel()
    head_dim = weight.shape[1]
    if (not input_ids.is_cuda or torch.is_grad_enabled() or num_tokens == 0
            or previous_ids.ndim != 2 or previous_ids.shape != (num_tokens, 2)
            or previous_ids.stride(1) != 1
            or layer_multipliers.numel() != 3 or vocab_sizes.numel() != num_heads
            or out_dtype != torch.bfloat16
            or weight.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
            or not input_ids.is_contiguous() or not weight.is_contiguous()
            or weight.stride(1) != 1 or head_dim > 512):
        return None
    has_scale = weight.dtype == torch.float8_e4m3fn and weight_scale is not None
    if weight.dtype == torch.float8_e4m3fn and weight_scale is None:
        return None
    scale_arg = weight_scale if has_scale else input_ids
    out = torch.empty((num_tokens, num_heads * head_dim), dtype=out_dtype, device=input_ids.device)
    block_d = triton.next_power_of_2(head_dim)
    num_warps = 2 if block_d <= 128 else 4
    _ple_ngram_embed_fp8[(num_tokens * num_heads, )](
        input_ids, previous_ids, layer_multipliers, offsets, vocab_sizes, weight, scale_arg, out,
        previous_ids.stride(0), weight.stride(0), out.stride(0),
        eos_token_id, num_heads, heads_per_ngram, head_dim, block_d, has_scale, num_warps=num_warps)
    return out


@triton.jit
def _ple_gate_dot_scale(K, Q, V, Out, INV_SQRT_H: tl.constexpr, HIDDEN: tl.constexpr,
                        STREAMS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = (pid // STREAMS).to(tl.int64)
    stream = pid % STREAMS
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN
    kq_off = row * (STREAMS * HIDDEN) + stream * HIDDEN + cols
    k = tl.load(K + kq_off, mask=mask, other=0.0)
    q = tl.load(Q + kq_off, mask=mask, other=0.0)
    prod = (k * q).to(tl.float32)
    dot_sum = tl.sum(prod, axis=0).to(tl.bfloat16).to(tl.float32)
    dot = (dot_sum * INV_SQRT_H).to(tl.bfloat16).to(tl.float32)
    abs_dot = tl.maximum(tl.abs(dot), 1e-6)
    sign_dot = tl.where(dot > 0.0, 1.0, tl.where(dot < 0.0, -1.0, 0.0))
    sqrt_arg = (sign_dot * tl.sqrt(abs_dot).to(tl.bfloat16).to(tl.float32))
    gate = tl.sigmoid(sqrt_arg).to(tl.bfloat16)
    v = tl.load(V + row * HIDDEN + cols, mask=mask, other=0.0)
    out = gate * v
    tl.store(Out + kq_off, out, mask=mask)


def try_ple_gate_dot_scale(key: torch.Tensor, query: torch.Tensor, value: torch.Tensor,
                           hidden_size: int, hc_count: int) -> torch.Tensor | None:
    """Fused dot-product gating and value scaling for Qwen4 PLE."""
    if (not key.is_cuda or torch.is_grad_enabled() or key.numel() == 0
            or key.dtype != torch.bfloat16 or query.dtype != torch.bfloat16 or value.dtype != torch.bfloat16
            or not key.is_contiguous() or not query.is_contiguous() or not value.is_contiguous()
            or key.shape != query.shape or key.shape[-1] != hc_count * hidden_size
            or value.shape[:-1] != key.shape[:-1] or value.shape[-1] != hidden_size
            or hidden_size > 4096):
        return None
    rows = key.numel() // (hc_count * hidden_size)
    out = torch.empty_like(key)
    block_size = triton.next_power_of_2(hidden_size)
    num_warps = 4 if block_size >= 1024 else 2
    _ple_gate_dot_scale[(rows * hc_count, )](
        key, query, value, out, hidden_size**-0.5, hidden_size, hc_count, block_size, num_warps=num_warps)
    return out


@triton.jit
def _ple_decode_token_read(InputIds, TokenCache, InputStates, HasHistory, OutPast,
                           CACHE_SLOT_STRIDE: tl.constexpr, EOS_ID: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    in_slot = tl.load(InputStates + r).to(tl.int64)
    has_hist = tl.load(HasHistory + r)
    use_hist = has_hist & (in_slot > 0)
    # TokenCache stores [oldest (t-2), newest (t-1)]; past_ids expects [t-1, t-2].
    t_m1 = tl.load(TokenCache + in_slot * CACHE_SLOT_STRIDE + 1, mask=use_hist, other=EOS_ID)
    t_m2 = tl.load(TokenCache + in_slot * CACHE_SLOT_STRIDE + 0, mask=use_hist, other=EOS_ID)
    tl.store(OutPast + r * 2 + 0, t_m1)
    tl.store(OutPast + r * 2 + 1, t_m2)


@triton.jit
def _ple_decode_token_save(InputIds, PastIds, TokenCache, OutputStates, Lengths, InputStates,
                           CACHE_SLOT_STRIDE: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    out_slot = tl.load(OutputStates + r).to(tl.int64)
    length = tl.load(Lengths + r)
    in_slot = tl.load(InputStates + r).to(tl.int64)
    if (out_slot > 0) & (length > 0) & (in_slot >= 0):
        t_m1 = tl.load(PastIds + r * 2 + 0)
        t_cur = tl.load(InputIds + r)
        tl.store(TokenCache + out_slot * CACHE_SLOT_STRIDE + 0, t_m1)
        tl.store(TokenCache + out_slot * CACHE_SLOT_STRIDE + 1, t_cur)


def try_ple_decode_token_read(input_ids: torch.Tensor, token_cache: torch.Tensor,
                              input_states: torch.Tensor, has_history: torch.Tensor,
                              eos_token_id: int) -> torch.Tensor | None:
    """Read [t-1, t-2] token lookback rows directly for single-token decode."""
    num_tokens = input_ids.numel()
    if (not input_ids.is_cuda or torch.is_grad_enabled() or num_tokens == 0
            or token_cache.ndim != 2 or token_cache.shape[1] != 2 or token_cache.stride(1) != 1
            or token_cache.dtype != torch.int64 or input_ids.dtype != torch.int64
            or input_states.numel() != num_tokens or has_history.numel() != num_tokens):
        return None
    past_ids = torch.empty((num_tokens, 2), dtype=torch.int64, device=input_ids.device)
    _ple_decode_token_read[(num_tokens, )](
        input_ids, token_cache, input_states, has_history, past_ids,
        token_cache.stride(0), eos_token_id, num_warps=1)
    return past_ids


def ple_decode_token_save(input_ids: torch.Tensor, past_ids: torch.Tensor, token_cache: torch.Tensor,
                          output_states: torch.Tensor, lengths: torch.Tensor, input_states: torch.Tensor) -> None:
    """Write [t-1, t] to output slots without intermediate history buffers."""
    _ple_decode_token_save[(input_ids.numel(), )](
        input_ids, past_ids, token_cache, output_states, lengths, input_states,
        token_cache.stride(0), num_warps=1)


@triton.jit
def _ple_decode_conv_stage_and_residual(
    ConvInput, Hidden, Gated, Weight, ConvCache, InputStates, HasHistory, Lengths,
    Out, HistStage,
    C: tl.constexpr, SLOT_STRIDE: tl.constexpr, TIME_STRIDE: tl.constexpr, BC: tl.constexpr,
):
    r = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0) * BC + tl.arange(0, BC)
    valid = tl.load(Lengths + r) > 0
    h = tl.load(Hidden + r * C + cols).to(tl.float32)
    if not valid:
        tl.store(Out + r * C + cols, h.to(tl.bfloat16))
        return

    in_slot = tl.load(InputStates + r).to(tl.int64)
    has_hist = tl.load(HasHistory + r)
    use_hist = has_hist & (in_slot > 0)

    # Read 9 history positions once: taps use {0, 3, 6}, and {1..8} stage for next-step save.
    t0 = tl.load(ConvCache + in_slot * SLOT_STRIDE + 0 * TIME_STRIDE + cols, mask=use_hist, other=0.0)
    t3 = tl.load(ConvCache + in_slot * SLOT_STRIDE + 3 * TIME_STRIDE + cols, mask=use_hist, other=0.0)
    t6 = tl.load(ConvCache + in_slot * SLOT_STRIDE + 6 * TIME_STRIDE + cols, mask=use_hist, other=0.0)
    for step in tl.static_range(8):
        src_t = step + 1
        if src_t == 3:
            v = t3
        elif src_t == 6:
            v = t6
        else:
            v = tl.load(ConvCache + in_slot * SLOT_STRIDE + src_t * TIME_STRIDE + cols, mask=use_hist, other=0.0)
        tl.store(HistStage + r * (8 * C) + step * C + cols, v)

    curr = tl.load(ConvInput + r * C + cols).to(tl.float32)
    w0 = tl.load(Weight + cols * 4 + 0).to(tl.float32)
    w1 = tl.load(Weight + cols * 4 + 1).to(tl.float32)
    w2 = tl.load(Weight + cols * 4 + 2).to(tl.float32)
    w3 = tl.load(Weight + cols * 4 + 3).to(tl.float32)
    acc = tl.fma(t0.to(tl.float32), w0, 0.0)
    acc = tl.fma(t3.to(tl.float32), w1, acc)
    acc = tl.fma(t6.to(tl.float32), w2, acc)
    acc = tl.fma(curr, w3, acc)

    conv = acc.to(tl.bfloat16).to(tl.float32)
    silu = tl.div_rn(conv, 1.0 + libdevice.exp(-conv)).to(tl.bfloat16).to(tl.float32)
    gated = tl.load(Gated + r * C + cols).to(tl.float32)
    update = (gated + silu).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + r * C + cols, (h + update).to(tl.bfloat16))


@triton.jit
def _ple_decode_conv_save(ConvInput, HistStage, ConvCache, OutputStates, Lengths, InputStates,
                          C: tl.constexpr, SLOT_STRIDE: tl.constexpr, TIME_STRIDE: tl.constexpr, BC: tl.constexpr):
    r = tl.program_id(1).to(tl.int64)
    out_slot = tl.load(OutputStates + r).to(tl.int64)
    length = tl.load(Lengths + r)
    in_slot = tl.load(InputStates + r).to(tl.int64)
    if (out_slot > 0) & (length > 0) & (in_slot >= 0):
        cols = tl.program_id(0) * BC + tl.arange(0, BC)
        for step in tl.static_range(8):
            v = tl.load(HistStage + r * (8 * C) + step * C + cols)
            tl.store(ConvCache + out_slot * SLOT_STRIDE + step * TIME_STRIDE + cols, v)
        curr = tl.load(ConvInput + r * C + cols)
        tl.store(ConvCache + out_slot * SLOT_STRIDE + 8 * TIME_STRIDE + cols, curr)


def try_ple_decode_conv_residual(conv_input: torch.Tensor, hidden: torch.Tensor, gated_value: torch.Tensor,
                                 weight: torch.Tensor, conv_cache: torch.Tensor,
                                 input_states: torch.Tensor, has_history: torch.Tensor,
                                 lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Single-token decode PLE convolution, residual update, and history
    staging."""
    channels = hidden.shape[-1]
    num_tokens = hidden.shape[0]
    if (not hidden.is_cuda or torch.is_grad_enabled() or num_tokens == 0
            or channels % 256 != 0 or weight.shape != (channels, 4)
            or conv_cache.ndim != 3 or conv_cache.shape[1:] != (9, channels) or conv_cache.stride(2) != 1
            or lengths.numel() != num_tokens or input_states.numel() != num_tokens
            or has_history.numel() != num_tokens
            or any(x.dtype != torch.bfloat16 or x.device != hidden.device for x in
                   (conv_input, hidden, gated_value, weight, conv_cache))
            or not all(x.is_contiguous() for x in (conv_input, hidden, gated_value, weight))):
        return None
    out = torch.empty_like(hidden)
    hist_stage = torch.empty((num_tokens, 8, channels), dtype=torch.bfloat16, device=hidden.device)
    bc = 256
    _ple_decode_conv_stage_and_residual[(channels // bc, num_tokens)](
        conv_input, hidden, gated_value, weight, conv_cache, input_states, has_history, lengths,
        out, hist_stage, channels, conv_cache.stride(0), conv_cache.stride(1), bc, num_warps=4)
    return out, hist_stage


def ple_decode_conv_save(conv_input: torch.Tensor, hist_stage: torch.Tensor, conv_cache: torch.Tensor,
                         output_states: torch.Tensor, lengths: torch.Tensor, input_states: torch.Tensor) -> None:
    """Commit staged conv history + current row to output slots."""
    channels = conv_input.shape[-1]
    num_tokens = conv_input.shape[0]
    bc = 256
    _ple_decode_conv_save[(channels // bc, num_tokens)](
        conv_input, hist_stage, conv_cache, output_states, lengths, input_states,
        channels, conv_cache.stride(0), conv_cache.stride(1), bc, num_warps=4)
