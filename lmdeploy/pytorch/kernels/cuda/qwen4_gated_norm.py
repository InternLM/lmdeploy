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
"""Single-launch sigmoid-gated RMSNorm kernels for Qwen4 GDN on CUDA."""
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


@triton.jit
def _sigmoid_rms_norm_strided_z_kernel(X, Z, W, Y, x_stride, z_tok_stride, HEADS: tl.constexpr,
                                       eps: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, WIDTH)
    tok = row // HEADS
    head = row % HEADS
    x = tl.load(X + row * x_stride + cols).to(tl.float32)
    gate = tl.load(Z + tok * z_tok_stride + head * WIDTH + cols).to(tl.float32)
    weight = tl.load(W + cols).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + eps)
    y = x * inv_rms * weight
    tl.store(Y + row * WIDTH + cols, y * tl.sigmoid(gate))


def _input_error(x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor) -> str | None:
    if not (isinstance(x, torch.Tensor) and isinstance(gate, torch.Tensor) and isinstance(weight, torch.Tensor)):
        return 'x, gate and weight must be torch.Tensor instances.'
    if x.ndim != 2 or x.size(1) != 128 or x.size(0) == 0:
        return 'x must have shape (rows, 128) with at least one row.'
    if gate.shape != x.shape:
        return 'gate must have the same shape as x.'
    if x.stride(1) != 1 or gate.stride(1) != 1:
        return 'x and gate must have unit inner stride.'
    if weight.shape != (128,) or not weight.is_contiguous():
        return 'weight must be a contiguous tensor of shape (128,).'
    if not (x.dtype == gate.dtype == weight.dtype == torch.bfloat16):
        return 'x, gate and weight must have dtype torch.bfloat16.'
    if not x.is_cuda or not (x.device == gate.device == weight.device):
        return 'x, gate and weight must be on the same CUDA device.'
    return None


def sigmoid_rms_norm(x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply single-launch batch-invariant sigmoid-gated RMSNorm to BF16 rows."""
    error = _input_error(x, weight, gate)
    if error is not None:
        raise ValueError(error)
    num_rows, width = x.shape
    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _sigmoid_rms_norm_kernel[(num_rows,)](
        x, gate, weight, output, x.stride(0), gate.stride(0), eps, width, num_warps=1)
    return output


def try_sigmoid_rms_norm(x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor | None, eps: float,
                         *, prefill_layout=None, hopper_reference: bool = False) -> torch.Tensor | None:
    """Use the single-launch Triton sigmoid-gated RMSNorm when shapes match."""
    if _input_error(x, weight, gate) is not None:
        return None
    num_rows, width = x.shape
    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _sigmoid_rms_norm_kernel[(num_rows,)](
        x, gate, weight, output, x.stride(0), gate.stride(0), eps, width, num_warps=1)
    return output


def try_sigmoid_rms_norm_strided_z(x: torch.Tensor, weight: torch.Tensor, gate_3d: torch.Tensor, eps: float,
                                   *, hopper_reference: bool = False) -> torch.Tensor | None:
    """Zero-copy single-launch gated RMSNorm for `(tokens, heads, 128)` strided gate."""
    if (x.ndim != 2 or x.size(1) != 128 or x.size(0) == 0 or gate_3d.ndim != 3
            or gate_3d.size(2) != 128 or gate_3d.size(0) * gate_3d.size(1) != x.size(0)
            or x.stride(1) != 1 or gate_3d.stride(1) != 128 or gate_3d.stride(2) != 1
            or weight.shape != (128,) or not weight.is_contiguous()
            or not (x.dtype == gate_3d.dtype == weight.dtype == torch.bfloat16)
            or not x.is_cuda or not (x.device == gate_3d.device == weight.device)):
        return None
    num_rows, width = x.shape
    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _sigmoid_rms_norm_strided_z_kernel[(num_rows,)](
        x, gate_3d, weight, output, x.stride(0), gate_3d.stride(0),
        gate_3d.size(1), eps, width, num_warps=1)
    return output
