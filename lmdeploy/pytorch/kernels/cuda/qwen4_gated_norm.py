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
def _sigmoid_rms_norm_kernel(X, Z, W, Y, num_rows, x_stride, z_stride, eps: tl.constexpr,
                             ROWS: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, WIDTH)
    mask = row[:, None] < num_rows
    x = tl.load(X + row[:, None] * x_stride + col[None, :], mask, other=0.).to(tl.float32)
    gate = tl.load(Z + row[:, None] * z_stride + col[None, :], mask, other=0.).to(tl.float32)
    weight = tl.load(W + col).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) / WIDTH + eps)
    y = (x * inv_rms[:, None]) * weight[None, :]
    tl.store(Y + row[:, None] * WIDTH + col[None, :], y * tl.sigmoid(gate), mask)


def sigmoid_rms_norm(x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize independent heads and apply the checkpoint's sigmoid output gate."""
    num_rows, width = x.shape
    sm_count = get_device_props(x.device.index)['multi_processor_count']
    rows = min(4, triton.next_power_of_2(triton.cdiv(num_rows, 2 * sm_count)))
    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _sigmoid_rms_norm_kernel[(triton.cdiv(num_rows, rows),)](
        x, gate, weight, output, num_rows, x.stride(0), gate.stride(0), eps, rows, width, num_warps=1)
    return output
