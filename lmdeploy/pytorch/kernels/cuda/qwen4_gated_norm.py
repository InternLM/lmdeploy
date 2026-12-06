# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2024, Tri Dao
#
# MIT License
#
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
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
"""Sigmoid-gated RMSNorm for Qwen4 GDN on Hopper.

Adapted from vLLM's third_party/flash_linear_attention/ops/layernorm_guard.py
(f247de72), originally based on Tri Dao's MIT-licensed FLA normalization.
"""
import torch
import triton
import triton.language as tl

from .utils import get_device_props


@triton.jit
def _sigmoid_rms_norm_kernel(X, Z, W, Y, x_stride, z_stride, eps: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, WIDTH)
    x = tl.load(X + row * x_stride + cols).to(tl.float32)
    gate = tl.load(Z + row * z_stride + cols).to(tl.float32)
    weight = tl.load(W + cols).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + eps)
    y = x * inv_rms * weight
    tl.store(Y + row * WIDTH + cols, y * tl.sigmoid(gate))


def sigmoid_rms_norm(x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor, eps: float) -> torch.Tensor:
    """Use one warp per head so additional batch rows cannot change its reduction order."""
    num_rows, width = x.shape
    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _sigmoid_rms_norm_kernel[(num_rows,)](
        x, gate, weight, output, x.stride(0), gate.stride(0), eps, width, num_warps=1)
    return output


@triton.jit
def _prefill_sigmoid_rms_norm(X, Z, W, Y, SeqIdx, CumulativeLengths, Sources, nrows, x_stride, z_stride,
                              eps: tl.constexpr, HEADS: tl.constexpr, WIDTH: tl.constexpr, ROWS: tl.constexpr,
                              LOWER: tl.constexpr, UPPER: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, WIDTH)
    valid = rows < nrows
    seq = tl.load(SeqIdx + rows // HEADS, valid, 0)
    start = tl.load(CumulativeLengths + seq)
    end = tl.load(CumulativeLengths + seq + 1)
    # Use the complete fresh request's length for its reduction geometry.
    # Decode, continuation and the immutable zero slot all retain their own
    # scheduler semantics when requests are packed in a different order.
    head_rows = (end - start) * HEADS
    valid = valid & (tl.load(Sources + seq) == 0) & (head_rows > LOWER) & (head_rows <= UPPER)
    x = tl.load(X + rows[:, None] * x_stride + cols[None, :], valid[:, None], 0.).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    z = tl.load(Z + rows[:, None] * z_stride + cols[None, :], valid[:, None], 0.).to(tl.float32)
    var = tl.sum(x * x, axis=1) / WIDTH
    y = x * tl.rsqrt(var + eps)[:, None]
    y = (y * w[None, :]) * tl.sigmoid(z)
    tl.store(Y + rows[:, None] * WIDTH + cols[None, :], y, valid[:, None])


def prefill_sigmoid_rms_norm(x, weight, gate, eps, seq_idx, cu_seqlens, source, heads):
    """Apply the Hopper prefill reduction chosen by each fresh request's geometry."""
    output = sigmoid_rms_norm(x, weight, gate, eps)
    num_rows, width = x.shape
    cutoff = 2 * get_device_props(x.device.index)['multi_processor_count']
    for rows, lower, upper in ((2, cutoff, 2 * cutoff), (4, 2 * cutoff, num_rows)):
        if num_rows > lower:
            _prefill_sigmoid_rms_norm[(triton.cdiv(num_rows, rows), )](
                x, gate, weight, output, seq_idx, cu_seqlens, source, num_rows, x.stride(0), gate.stride(0),
                eps, heads, width, rows, lower, upper, num_warps=1)
    return output
