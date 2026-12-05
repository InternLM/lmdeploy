# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# Copyright (c) 2026, NCP evaluation contributors
# SPDX-License-Identifier: MIT
#
# Adapted from FLA 0.5.1 fla/ops/common/chunk_o.py.
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""Chunk-boundary GDN CUDA primitives with explicit BF16/FP32 boundaries.

The output uses fma(state, scale, rounded(local * scale)). Do not replace this with generic fused recurrent decode or
change the state orientation.
"""
from functools import cache

import torch
import triton
import triton.language as tl
from fla.ops.utils.op import exp2


@triton.jit
def _mul_rn(x, y):
    # PTX round-to-nearest multiplication cannot be reassociated into the
    # following explicit FMA by LLVM's floating-point contraction pass.
    return tl.inline_asm_elementwise(
        'mul.rn.f32 $0, $1, $2;',
        constraints='=f,f,f',
        args=[x, y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit(do_not_specialize=['T'])
def _chunk_output_kernel(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
    else:
        i_tg = i_b * tl.cdiv(T, BT) + i_t
        bos = i_b * T
    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    v += (bos * HV + i_h) * V
    o += (bos * HV + i_h) * V
    h += (i_tg * HV + i_h).to(tl.int64) * K * V
    state = tl.zeros([BT, BV], dtype=tl.float32)
    scores = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(
            q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        p_k = tl.make_block_ptr(
            k, (K, T), (1, H * K), (i_k * BK, i_t * BT), (BK, BT), (0, 1)
        )
        if STATE_V_FIRST:
            p_h = tl.make_block_ptr(
                h, (V, K), (K, 1), (i_v * BV, i_k * BK), (BV, BK), (1, 0)
            )
        else:
            p_h = tl.make_block_ptr(
                h, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0)
            )
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_h = tl.load(p_h, boundary_check=(0, 1))
        state += tl.dot(b_q, tl.trans(b_h)) if STATE_V_FIRST else tl.dot(b_q, b_h)
        scores += tl.dot(b_q, b_k)
    g += bos * HV + i_h
    p_g = tl.make_block_ptr(g, (T,), (HV,), (i_t * BT,), (BT,), (0,))
    b_g = tl.load(p_g, boundary_check=(0,))
    state = state * exp2(b_g)[:, None]
    scores = scores * exp2(b_g[:, None] - b_g[None, :])
    rows = i_t * BT + tl.arange(0, BT)
    valid = rows < T
    causal = (rows[:, None] >= rows[None, :]) & (valid[:, None] & valid[None, :])
    scores = tl.where(causal, scores, 0)
    p_v = tl.make_block_ptr(
        v, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
    )
    p_o = tl.make_block_ptr(
        o, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
    )
    b_v = tl.load(p_v, boundary_check=(0, 1))
    local = tl.dot(scores.to(b_v.dtype), b_v)
    output = tl.fma(state, scale, _mul_rn(local, scale))
    tl.store(p_o, output.to(p_o.dtype.element_ty), boundary_check=(0, 1))


@cache
def _output_launcher():
    """Retain source tile choices with an explicit final rounding boundary."""
    return triton.autotune(
        configs=[
            triton.Config({'BK': 128, 'BV': 128}, num_warps=8, num_stages=3),
            triton.Config({'BK': 64, 'BV': 64}, num_warps=4, num_stages=3),
            triton.Config({'BK': 32, 'BV': 32}, num_warps=2, num_stages=3),
        ],
        key=['H', 'HV', 'K', 'V', 'BT', 'STATE_V_FIRST'],
    )(_chunk_output_kernel)


@triton.jit
def _conv_append_kernel(x, weight, state, slots, cu, chunks, out, CHANNELS: tl.constexpr,
                        SLOT_STRIDE: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
    block = tl.program_id(1)
    request = tl.load(chunks + 2 * block)
    chunk = tl.load(chunks + 2 * block + 1)
    start = tl.load(cu + request)
    length = tl.load(cu + request + 1) - start
    channel = tl.program_id(0) * COLS + tl.arange(0, COLS)
    row = chunk * ROWS + tl.arange(0, ROWS)
    offset = (start + row[:, None]).to(tl.int64) * CHANNELS + channel[None, :]
    slot = tl.load(slots + request).to(tl.int64)
    history = state + slot * SLOT_STRIDE + 3 * channel
    acc = tl.full((ROWS, COLS), 0, tl.float32)
    for tap in tl.static_range(4):
        pos = row + tap - 3
        raw = x + offset + (tap - 3) * CHANNELS
        valid = (pos[:, None] < length) & (channel[None, :] < CHANNELS)
        if chunk == 0:
            value = tl.load(raw, valid & (pos[:, None] >= 0), 0)
            if tap < 3:
                past = tl.load(history[None, :] + (row + tap)[:, None], valid & (pos[:, None] < 0), 0)
                value = tl.where(pos[:, None] < 0, past, value)
        else:
            value = tl.load(raw, valid, 0)
        w = tl.load(weight + 4 * channel + tap, channel < CHANNELS, 0)
        acc = tl.fma(value.to(tl.float32), w[None, :].to(tl.float32), acc)
    tl.store(out + offset, acc * tl.sigmoid(acc), (row[:, None] < length) & (channel[None, :] < CHANNELS))
    # Only the first tile reads prior history for these channels. It can publish
    # the last three raw inputs even when the other tiles are still running.
    if chunk == 0:
        tl.debug_barrier()
        for j in tl.static_range(3):
            tail_pos = length - 3 + j
            if tail_pos < 0:
                tail = tl.load(history + length + j, channel < CHANNELS, 0)
            else:
                tail = tl.load(x + (start + tail_pos).to(tl.int64) * CHANNELS + channel, channel < CHANNELS, 0)
            tl.store(history + j, tail, channel < CHANNELS)


def conv_append(x, state, weight, group):
    """Append packed multi-token spans to distinct live slots holding three raw
    rows per channel."""
    channels = x.size(-1)
    out = torch.empty_like(x)
    grid = (triton.cdiv(channels, 128), group.conv_chunks.size(0))
    _conv_append_kernel[grid](x, weight, state, group.slots, group.cu_seqlens, group.conv_chunks, out,
                              channels, state.stride(0), group.conv_chunk_size, 128, num_warps=4)
    return out


@triton.jit
def _conv_update_kernel(x, k, val, state, weight, output, slots, SLOT_STRIDE: tl.constexpr,
                        KEY_WIDTH: tl.constexpr, VALUE_WIDTH: tl.constexpr,
                        D: tl.constexpr, INDEXED: tl.constexpr, BLOCK: tl.constexpr):
    d = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    batch = tl.program_id(1)
    mask = d < D
    slot = tl.load(slots + batch) if INDEXED else batch
    p = state + slot.to(tl.int64) * SLOT_STRIDE + d * 3
    writable = mask & (slot > 0) if INDEXED else mask
    a = tl.load(p, mask, 0).to(tl.float32)
    b = tl.load(p + 1, mask, 0).to(tl.float32)
    c = tl.load(p + 2, mask, 0).to(tl.float32)
    if KEY_WIDTH:
        # Projected heads are block aligned, so each program reads one of Q/K/V.
        tile = tl.program_id(0)
        if tile < KEY_WIDTH // BLOCK:
            v = tl.load(x + batch * KEY_WIDTH + d)
        elif tile < 2 * KEY_WIDTH // BLOCK:
            v = tl.load(k + batch * KEY_WIDTH + d - KEY_WIDTH)
        else:
            v = tl.load(val + batch * VALUE_WIDTH + d - 2 * KEY_WIDTH)
        v = v.to(tl.float32)
    else:
        v = tl.load(x + batch * D + d, mask, 0).to(tl.float32)
    w0 = tl.load(weight + d * 4, mask, 0).to(tl.float32)
    w1 = tl.load(weight + d * 4 + 1, mask, 0).to(tl.float32)
    w2 = tl.load(weight + d * 4 + 2, mask, 0).to(tl.float32)
    w3 = tl.load(weight + d * 4 + 3, mask, 0).to(tl.float32)
    result = a * w0
    result = tl.fma(b, w1, result)
    result = tl.fma(c, w2, result)
    result = tl.fma(v, w3, result)
    result = result * tl.sigmoid(result)
    tl.store(output + batch * D + d, result, mask)
    tl.store(p, b, writable)
    tl.store(p + 1, c, writable)
    tl.store(p + 2, v, writable)



def conv_update(x, state, weight, slots=None, *, key=None, value=None):
    """Append one row per request.

    Indexed updates leave padding slot zero untouched.
    """
    batch, _, channels = x.shape
    key_width = value_width = 0
    if key is not None or value is not None:
        if (key is None or value is None or key.shape != (batch, channels) or value.ndim != 2
                or value.size(0) != batch or channels % 128 or value.size(1) % 128
                or not all(t.is_contiguous() and t.dtype == x.dtype and t.device == x.device for t in (key, value))):
            raise ValueError('Separated convolution inputs require contiguous, head-aligned Q, K, V projections.')
        key_width, value_width = channels, value.size(1)
        channels = 2 * key_width + value_width
    if x.shape[1] != 1 or state.shape[1:] != (channels, 3) or weight.shape != (channels, 4):
        raise ValueError('Chunk GDN convolution requires three history rows, four taps and one new row per request.')
    if not all(t.device == x.device and t.is_cuda and t.dtype == torch.bfloat16 for t in (x, state, weight)):
        raise ValueError('GDN convolution requires BF16 CUDA inputs on the same device.')
    if not x.is_contiguous() or not weight.is_contiguous() or state.stride()[1:] != (3, 1):
        raise ValueError('GDN convolution requires contiguous input rows, filters and state channels.')
    if slots is None:
        if state.size(0) != batch:
            raise ValueError('Unindexed GDN convolution needs one state per input row.')
    elif (slots.shape != (batch,) or slots.dtype not in (torch.int32, torch.int64)
          or not slots.is_contiguous() or slots.device != x.device):
        raise ValueError('Indexed GDN convolution needs one device slot per input row.')
    output = x.new_empty(batch, 1, channels)
    if batch == 0:
        return output, state
    _conv_update_kernel[(triton.cdiv(channels, 128), batch)](
        x, key, value, state, weight, output, slots, state.stride(0), key_width, value_width,
        channels, slots is not None, 128,
        num_warps=4, enable_fp_fusion=False)
    return output, state


@triton.jit(do_not_specialize=['total_rows', 'gate_stride'])
def _gated_rms_norm_kernel(x, gate, weight, output, total_rows, gate_stride, EPS: tl.constexpr,
                           HEADS: tl.constexpr, WIDTH: tl.constexpr, ROW_BLOCK: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROW_BLOCK + tl.arange(0, ROW_BLOCK).to(tl.int64)
    cols = tl.arange(0, WIDTH).to(tl.int64)
    mask = rows[:, None] < total_rows
    offsets = rows[:, None] * WIDTH + cols[None, :]
    values = tl.load(x + offsets, mask, 0.).to(tl.float32)
    gain = 1. + tl.load(weight + cols).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(values * values, axis=1) / WIDTH + EPS)
    # TE emits a BF16 normalized activation before the FP32 SiLU multiply.
    norm = (values * inv_rms[:, None] * gain[None, :]).to(tl.bfloat16).to(tl.float32)
    gate_rows = (rows // HEADS) * gate_stride.to(tl.int64) + (rows % HEADS) * WIDTH
    z = tl.load(gate + gate_rows[:, None] + cols[None, :], mask, 0.).to(tl.float32)
    tl.store(output + offsets, norm * (z * tl.sigmoid(z)), mask)


def gated_rms_norm(x, gate, weight, eps):
    """Apply NCP zero-centered RMSNorm and the routed SiLU gate to GDN rows."""
    tokens, heads, width = x.shape
    if (not x.is_cuda or x.dtype != torch.bfloat16 or gate.dtype != x.dtype
            or weight.dtype not in (torch.bfloat16, torch.float32) or gate.device != x.device
            or weight.device != x.device):
        raise ValueError('GDN gate needs BF16 activations and BF16 or FP32 weights on the same CUDA device.')
    if (not x.is_contiguous() or gate.shape != (tokens, heads * width) or gate.stride(-1) != 1
            or width != 128 or weight.shape != (width,) or not weight.is_contiguous()):
        raise ValueError('Expected contiguous 128-wide GDN heads and a gate row per token.')
    output = torch.empty_like(x)
    rows = tokens * heads
    if rows:
        _gated_rms_norm_kernel[(triton.cdiv(rows, 4),)](
            x, gate, weight, output, rows, gate.stride(0), eps, heads, width, 4,
            num_warps=4, enable_fp_fusion=False)
    return output


@triton.jit
def _shfl_xor_f32(x, mask: tl.constexpr):
    return tl.inline_asm_elementwise(
        f'shfl.sync.bfly.b32 $0, $1, {mask}, 0x1f, 0xffffffff;',
        '=f,f',
        [x],
        dtype=tl.float32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _unpack_bf16x4(u64):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b32 lo, hi;
            mov.b64 {lo, hi}, $4;
            shl.b32 $0, lo, 16;
            and.b32 $1, lo, 0xffff0000;
            shl.b32 $2, hi, 16;
            and.b32 $3, hi, 0xffff0000;
        }
        """,
        '=f,=f,=f,=f,l',
        [u64],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _zero_centered_rms_norm_128_bf16_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rows,
    eps,
    BLOCK_ROWS: tl.constexpr,
):
    """Match Transformer Engine rmsnorm_fwd_general_kernel (N=128, BF16,
    zero_centered_gamma=True) bit-for-bit: 1 warp per row, 4 contiguous BF16
    per lane via 64-bit loads, sequential FMA sum-of-squares, ascending XOR
    butterfly warp reduction, non-FTZ rsqrt.approx.f32, and FP32 (weight +
    1)."""
    pid = tl.program_id(0)
    r = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]
    lane = tl.arange(0, 32)[None, :]
    mask = r < rows
    offsets = r.to(tl.int64) * 32 + lane
    x_u64 = tl.load(x_ptr.to(tl.pointer_type(tl.uint64)) + offsets, mask=mask, other=0)
    w_u64 = tl.load(w_ptr.to(tl.pointer_type(tl.uint64)) + lane)
    x0, x1, x2, x3 = _unpack_bf16x4(x_u64)
    acc = x0 * x0
    acc = tl.fma(x1, x1, acc)
    acc = tl.fma(x2, x2, acc)
    acc = tl.fma(x3, x3, acc)
    acc = acc + _shfl_xor_f32(acc, 1)
    acc = acc + _shfl_xor_f32(acc, 2)
    acc = acc + _shfl_xor_f32(acc, 4)
    acc = acc + _shfl_xor_f32(acc, 8)
    acc = acc + _shfl_xor_f32(acc, 16)
    inv = tl.inline_asm_elementwise(
        'rsqrt.approx.f32 $0, $1;',
        '=f,f',
        [tl.fma(acc, 1.0 / 128.0, eps)],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    w0, w1, w2, w3 = _unpack_bf16x4(w_u64)
    o0 = (x0 * inv) * (w0 + 1.0)
    o1 = (x1 * inv) * (w1 + 1.0)
    o2 = (x2 * inv) * (w2 + 1.0)
    o3 = (x3 * inv) * (w3 + 1.0)
    out_u64 = tl.inline_asm_elementwise(
        """
        {
            .reg .b32 lo, hi;
            cvt.rn.bf16x2.f32 lo, $2, $1;
            cvt.rn.bf16x2.f32 hi, $4, $3;
            mov.b64 $0, {lo, hi};
        }
        """,
        '=l,f,f,f,f',
        [o0, o1, o2, o3],
        dtype=tl.uint64,
        is_pure=True,
        pack=1,
    )
    tl.store(y_ptr.to(tl.pointer_type(tl.uint64)) + offsets, out_u64, mask=mask)


def zero_centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Zero-centered RMSNorm keeping (weight + 1) in FP32.

    For aligned 128-wide CUDA BF16 tensors, uses a warp-per-row Triton kernel bitwise-identical to Transformer Engine
    2.14 rmsnorm_fwd without requiring transformer_engine.
    """
    matrix = x.contiguous().view(-1, x.shape[-1])
    w = weight.contiguous().view(-1)
    rows, width = matrix.shape
    if w.shape != (width,):
        raise ValueError(f'Expected RMSNorm weight shape ({width},), got {tuple(w.shape)}.')
    if not rows:
        return torch.empty_like(x)
    eps_f = float(eps)
    if (matrix.is_cuda and w.device == matrix.device and matrix.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16 and width == 128
            and matrix.data_ptr() % 8 == 0 and w.data_ptr() % 8 == 0):
        output = torch.empty_like(matrix)
        _zero_centered_rms_norm_128_bf16_kernel[(triton.cdiv(rows, 8),)](
            matrix, w, output, rows, eps_f, BLOCK_ROWS=8, num_warps=8, enable_fp_fusion=False)
        return output.view(x.shape)
    xf = matrix.float()
    inv = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps_f)
    return ((xf * inv) * (w.float() + 1.0)).to(matrix.dtype).view(x.shape)


def unit_l2(x):
    """Use the validated fixed L2 launch, without changing FLA global state."""
    from fla.modules.l2norm import l2norm_fwd_kernel
    matrix = x.contiguous().view(-1, x.shape[-1])
    rows, width = matrix.shape
    if width != 128:
        raise ValueError('Chunk GDN currently requires 128-wide key heads.')
    output = torch.empty_like(matrix)
    rstd = torch.empty(rows, dtype=torch.float32, device=x.device)
    l2norm_fwd_kernel.fn[(triton.cdiv(rows, 32),)](
        x=matrix, y=output, rstd=rstd, eps=1e-6, T=rows, D=width, BD=128,
        NB=triton.cdiv(rows, 2048 * 32), BT=32, num_warps=4, num_stages=3)
    return output.view(x.shape)


def _chunk_state(k, w, u, g, initial, cu, chunk_offsets, chunks):
    """Launch the same FLA state kernel with graph-owned chunk offsets."""
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64
    batch, tokens, heads, width = k.shape
    rows, value_heads, value_width = len(cu) - 1, u.shape[2], u.shape[-1]
    h = k.new_empty(batch, chunks, value_heads, width, value_width)
    if initial is None:
        final = k.new_empty((rows, value_heads, width, value_width), dtype=torch.float32)
    else:
        final = torch.empty_like(initial)
    v_new = torch.empty_like(u)
    def grid(meta):
        return triton.cdiv(value_width, meta['BV']), rows * value_heads
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k, v=u, w=w, v_new=v_new, g=g, gk=None, h=h, h0=initial, ht=final, cu_seqlens=cu,
        chunk_offsets=chunk_offsets, T=tokens, H=heads, HV=value_heads, K=width, V=value_width,
        BT=64, STATE_V_FIRST=False)
    return h, v_new, final


def chunk_delta_rule(q, k, v, g, beta, initial_state, cu_seqlens, cu_seqlens_cpu,
                     chunk_indices=None, chunk_offsets=None, *, state_pool=None, input_slots=None, output_slots=None,
                     checkpoint_ids=None, checkpoint_offsets=None, partial_checkpoint=False):
    """Explicit forward orchestration over FLA primitives; no method
    patching."""
    from fla.ops.gated_delta_rule.chunk import (
        chunk_gated_delta_rule_fwd_h,
        chunk_gated_delta_rule_fwd_intra,
        chunk_local_cumsum,
    )
    from fla.ops.utils import prepare_chunk_indices
    from fla.ops.utils.constant import RCP_LN2
    if q.shape[-1] != 128 or v.shape[-1] != 128:
        raise ValueError('Chunk GDN currently requires 128-wide key and value heads.')
    if chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, 64, cu_seqlens_cpu=cu_seqlens_cpu)
    g = chunk_local_cumsum(g, chunk_size=64, scale=RCP_LN2,
                          cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
    w, u, _ = chunk_gated_delta_rule_fwd_intra(k=k, v=v, g=g, beta=beta,
                                              cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, chunk_size=64)
    if state_pool is not None:
        from .indexed_chunk_state import indexed_chunk_state_fwd
        # The pool is strided [K,V]; all chunk intermediates keep their original orientation.
        h, v_new = indexed_chunk_state_fwd(
            k, w, u, state_pool, input_slots, output_slots, g=g, zero_initial_slot=True,
            checkpoint_ids=checkpoint_ids, checkpoint_offsets=checkpoint_offsets, partial_checkpoint=partial_checkpoint,
            cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, chunk_offsets=chunk_offsets)
        final = None
    elif chunk_offsets is None:
        h, v_new, final = chunk_gated_delta_rule_fwd_h(
            k=k, w=w, u=u, g=g, initial_state=initial_state, output_final_state=True,
            cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, state_v_first=False, chunk_size=64)
    else:
        h, v_new, final = _chunk_state(k, w, u, g, initial_state, cu_seqlens, chunk_offsets, len(chunk_indices))
    output = torch.empty_like(v)
    batch, tokens, heads, kd = q.shape
    vh, vd = v.shape[-2:]
    def grid(meta):
        return (triton.cdiv(vd, meta['BV']), len(chunk_indices), batch * vh)
    _output_launcher()[grid](q=q, k=k, v=v_new, h=h, g=g, o=output, cu_seqlens=cu_seqlens,
                             chunk_indices=chunk_indices, scale=kd ** -0.5, T=tokens, H=heads,
                             HV=vh, K=kd, V=vd, BT=64, STATE_V_FIRST=False, IS_VARLEN=True,
                             enable_fp_fusion=False)
    return output, final


@triton.jit
def _store_packed_cold_states(raw, final, cu, slots, conv, state, C: tl.constexpr, W: tl.constexpr,
                              K: tl.constexpr, V: tl.constexpr,
                              cs: tl.constexpr, ss: tl.constexpr, fs: tl.constexpr):
    tile, seq = tl.program_id(0), tl.program_id(1)
    slot = tl.load(slots + seq)
    if slot < 0:
        return
    conv_tiles: tl.constexpr = triton.cdiv(C, 128)
    if tile < conv_tiles:
        channels = tile * 128 + tl.arange(0, 128)
        taps = tl.arange(0, triton.next_power_of_2(W))
        start = tl.load(cu + seq)
        end = tl.load(cu + seq + 1)
        pos = end - W + taps
        conv_values = tl.load(raw + pos[:, None] * C + channels[None, :],
                         (taps[:, None] < W) & (pos[:, None] >= start) & (channels[None, :] < C), other=0.)
        tl.store(conv + slot.to(tl.int64) * cs[0] + taps[:, None] * cs[2] + channels[None, :] * cs[1],
                 conv_values, (channels[None, :] < C) & (taps[:, None] < W))
    else:
        tile -= conv_tiles
        head = tile // (triton.cdiv(K, 32) * triton.cdiv(V, 32))
        k = tile // triton.cdiv(V, 32) % triton.cdiv(K, 32) * 32 + tl.arange(0, 32)
        v = tile % triton.cdiv(V, 32) * 32 + tl.arange(0, 32)
        mask = (k[:, None] < K) & (v[None, :] < V)
        src = final + seq.to(tl.int64) * fs[0] + head * fs[1]
        dst = state + slot.to(tl.int64) * ss[0] + head * ss[1]
        values = tl.load(src + k[:, None] * fs[2] + v[None, :] * fs[3], mask=mask, other=0.)
        tl.store(dst + k[:, None] * ss[3] + v[None, :] * ss[2], values, mask=mask)


def store_packed_cold_states(raw, final, cu, slots, conv, state):
    """Publish the convolution tail and transposed recurrent state for live
    requests only."""
    channels, taps = conv.shape[-2:]
    heads, keys, values = final.shape[-3:]
    tiles = triton.cdiv(channels, 128) + heads * triton.cdiv(keys, 32) * triton.cdiv(values, 32)
    _store_packed_cold_states[(tiles, len(slots))](raw, final, cu, slots, conv, state, channels, taps,
                                                   keys, values, conv.stride(), state.stride(), final.stride())
