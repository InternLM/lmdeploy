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
