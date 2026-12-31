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

import os
from functools import cache

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from lmdeploy.utils import get_logger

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


_PREFILL_QKV_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <c10/cuda/CUDAStream.h>

__device__ __forceinline__ float ptx_tanh_approx(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template<int BT>
__global__ void prefill_qkv_cuda_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ State,
    const int64_t* __restrict__ Lengths,
    const int32_t* __restrict__ SeqIdx,
    const int64_t* __restrict__ Sources,
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    __nv_bfloat16* __restrict__ V,
    int32_t rows,
    int64_t row_stride,
    int64_t unit_stride,
    int64_t channel_stride,
    int64_t tap_stride,
    int32_t units,
    int32_t key_heads,
    int32_t value_heads)
{
    const int tile_t = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t0 = tile_t * BT;
    const int ch0 = head * 128;

    __shared__ __nv_bfloat16 smem_x[BT + 3][128];
    __shared__ __nv_bfloat16 smem_w[128][4];

    if (tid < 64) {
        *reinterpret_cast<uint4*>(&smem_w[tid * 2][0]) =
            *reinterpret_cast<const uint4*>(W + (ch0 + tid * 2) * 4);
    }

    #pragma unroll
    for (int row_base = 0; row_base < BT; row_base += 8) {
        int r = row_base + (tid >> 4);
        int c = (tid & 15) * 8;
        int tok = t0 + r;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (tok < rows) {
            val = *reinterpret_cast<const uint4*>(X + int64_t(tok) * row_stride + ch0 + c);
        }
        *reinterpret_cast<uint4*>(&smem_x[r + 3][c]) = val;
    }
    if (tid < 48) {
        int r = tid >> 4;
        int c = (tid & 15) * 8;
        int tok = t0 - 3 + r;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (tok >= 0 && tok < rows) {
            val = *reinterpret_cast<const uint4*>(X + int64_t(tok) * row_stride + ch0 + c);
        }
        *reinterpret_cast<uint4*>(&smem_x[r][c]) = val;
    }
    __syncthreads();

    float w0[4], w1[4], w2[4], w3[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = lane * 4 + i;
        w0[i] = __bfloat162float(smem_w[c][0]);
        w1[i] = __bfloat162float(smem_w[c][1]);
        w2[i] = __bfloat162float(smem_w[c][2]);
        w3[i] = __bfloat162float(smem_w[c][3]);
    }

    #pragma unroll
    for (int r = warp; r < BT; r += 4) {
        int tok = t0 + r;
        if (tok >= rows) continue;
        int seq = SeqIdx[tok];
        int32_t start = static_cast<int32_t>(Lengths[seq]);
        int64_t slot = Sources[seq];
        int32_t step = tok - start;
        bool valid_slot = (slot > 0) && (slot < units);

        uint2 u0 = *reinterpret_cast<const uint2*>(&smem_x[r + 0][lane * 4]);
        uint2 u1 = *reinterpret_cast<const uint2*>(&smem_x[r + 1][lane * 4]);
        uint2 u2 = *reinterpret_cast<const uint2*>(&smem_x[r + 2][lane * 4]);
        uint2 u3 = *reinterpret_cast<const uint2*>(&smem_x[r + 3][lane * 4]);
        const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&u0);
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
        const __nv_bfloat16* b3 = reinterpret_cast<const __nv_bfloat16*>(&u3);

        float y[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float x0 = (step >= 3) ? __bfloat162float(b0[i]) : 0.0f;
            float x1 = (step >= 2) ? __bfloat162float(b1[i]) : 0.0f;
            float x2 = (step >= 1) ? __bfloat162float(b2[i]) : 0.0f;
            float x3 = __bfloat162float(b3[i]);
            if (valid_slot && step >= 0 && step < 3) {
                const __nv_bfloat16* hp = State + slot * unit_stride
                    + (ch0 + lane * 4 + i) * channel_stride + step * tap_stride;
                x0 += __bfloat162float(hp[0]);
                if (step < 2) x1 += __bfloat162float(hp[tap_stride]);
                if (step < 1) x2 += __bfloat162float(hp[2 * tap_stride]);
            }
            float acc = __fmaf_rn(x2, w2[i], x3 * w3[i]);
            acc = __fmaf_rn(x1, w1[i], acc);
            acc = __fmaf_rn(x0, w0[i], acc);
            float half = acc * 0.5f;
            float th = ptx_tanh_approx(half);
            y[i] = __fmaf_rn(half, th, half);
        }

        __nv_bfloat16* out_ptr;
        if (head < 2 * key_heads) {
            float local = __fmaf_rn(y[0], y[0], y[1] * y[1]);
            local = __fmaf_rn(y[2], y[2], local);
            local = __fmaf_rn(y[3], y[3], local);
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                local += __shfl_xor_sync(0xffffffffu, local, m);
            }
            float inv;
            asm("rsqrt.approx.f32 %0, %1;" : "=f"(inv) : "f"(local + 1e-6f));
            #pragma unroll
            for (int i = 0; i < 4; ++i) y[i] *= inv;
            if (head < key_heads) {
                out_ptr = Q + (int64_t(tok) * key_heads + head) * 128 + lane * 4;
            } else {
                out_ptr = K + (int64_t(tok) * key_heads + (head - key_heads)) * 128 + lane * 4;
            }
        } else {
            out_ptr = V + (int64_t(tok) * value_heads + (head - 2 * key_heads)) * 128 + lane * 4;
        }
        uint2 out_u2;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_u2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16_rn(y[i]);
        *reinterpret_cast<uint2*>(out_ptr) = out_u2;
    }
}

void launch_prefill_qkv_cuda(
    torch::Tensor X, torch::Tensor W, torch::Tensor State,
    torch::Tensor Lengths, torch::Tensor SeqIdx, torch::Tensor Sources,
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    int64_t key_heads, int64_t value_heads)
{
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(X.device().index()).stream();
    int32_t rows = X.size(0);
    int32_t total_heads = 2 * key_heads + value_heads;
    dim3 grid((rows + 31) / 32, total_heads);
    prefill_qkv_cuda_kernel<32><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(State.data_ptr()),
        Lengths.data_ptr<int64_t>(), SeqIdx.data_ptr<int32_t>(), Sources.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16*>(Q.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(K.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(V.data_ptr()),
        rows, X.stride(0), State.stride(0), State.stride(1), State.stride(2),
        State.size(0), key_heads, value_heads);
}
"""


@cache
def _compile_prefill_qkv_cuda():
    from torch.utils.cpp_extension import load_inline

    ext_name = 'lmdeploy_qwen4_prefill_qkv_v1'
    build_root = os.environ.get('TORCH_EXTENSIONS_DIR')
    if not build_root:
        base = (os.environ.get('TILELANG_CACHE_DIR') or os.environ.get('XDG_CACHE_HOME')
                or os.path.expanduser('~/.cache/lmdeploy'))
        build_root = os.path.join(base, 'torch_extensions')
    major, minor = torch.cuda.get_device_capability() if torch.cuda.is_available() else (9, 0)
    cu_tag = (torch.version.cuda or 'nocuda').replace('.', '_')
    build_dir = os.path.join(build_root, f'u{os.getuid()}_{ext_name}_sm{major}{minor}_cu{cu_tag}')
    os.makedirs(build_dir, exist_ok=True)
    return load_inline(
        name=ext_name,
        cpp_sources=(
            'void launch_prefill_qkv_cuda('
            'torch::Tensor X, torch::Tensor W, torch::Tensor State,'
            'torch::Tensor Lengths, torch::Tensor SeqIdx, torch::Tensor Sources,'
            'torch::Tensor Q, torch::Tensor K, torch::Tensor V,'
            'int64_t key_heads, int64_t value_heads);'
        ),
        cuda_sources=_PREFILL_QKV_CUDA_SRC,
        functions=['launch_prefill_qkv_cuda'],
        extra_cuda_cflags=['-O3'],
        build_directory=build_dir,
        verbose=False,
    )


@cache
def _get_prefill_qkv_cuda():
    try:
        return _compile_prefill_qkv_cuda()
    except Exception as exc:
        get_logger('lmdeploy').warning(
            'Failed to compile qwen4_prefill_qkv CUDA kernel, falling back to Triton: %s', exc)
        return None


def prefill_qkv_cuda_supported(x, weight, conv, cu_seqlens, seq_idx, source, key_heads, value_heads) -> bool:
    """Return True when the CUDA prefill QKV kernel supports these inputs."""
    rows = x.shape[0]
    return (
        rows >= 32
        and x.is_cuda
        and torch.version.cuda is not None
        and not torch.is_grad_enabled()
        and x.dtype == weight.dtype == conv.dtype == torch.bfloat16
        and x.ndim == 2
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and weight.ndim == 2
        and weight.shape == (x.shape[1], 4)
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and conv.ndim == 3
        and cu_seqlens.dtype == torch.int64
        and cu_seqlens.is_contiguous()
        and seq_idx.dtype == torch.int32
        and seq_idx.is_contiguous()
        and source.dtype == torch.int64
        and source.is_contiguous()
        and x.shape[1] == (2 * key_heads + value_heads) * 128
        and _get_prefill_qkv_cuda() is not None
    )


def prefill_qkv(x, weight, conv, cu_seqlens, seq_idx, source, key_heads, value_heads):
    """Apply the width-four convolution and normalize Q/K before BF16
    storage."""
    rows = x.shape[0]
    q = x.new_empty((rows, key_heads, 128))
    k = torch.empty_like(q)
    v = x.new_empty((rows, value_heads, 128))
    if prefill_qkv_cuda_supported(x, weight, conv, cu_seqlens, seq_idx, source, key_heads, value_heads):
        _get_prefill_qkv_cuda().launch_prefill_qkv_cuda(
            x, weight, conv, cu_seqlens, seq_idx, source, q, k, v, key_heads, value_heads)
        return q, k, v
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
    _decode_conv[(x.shape[0], triton.cdiv(channels, 128))](
        x, weight, conv, source, dest, out, channels, x.stride(0), *conv.stride(), conv.shape[0], 128)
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
    tokens = x.shape[0]
    tile_v, num_warps = 4, 1
    _decode_recurrent[(128 // tile_v, tokens * value_heads)](
        x, a, b, a_log, dt_bias, state, source, dest, out, x.stride(0), a.stride(0), b.stride(0), state.stride(0),
        key_heads, value_heads, state.shape[0], 128**-0.5, tile_v, num_warps=num_warps, num_stages=3)
    return out
