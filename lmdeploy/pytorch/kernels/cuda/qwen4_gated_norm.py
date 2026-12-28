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

from ...qwen4_prefill import qwen4_prefill_tokens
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


def _input_error(x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor) -> str | None:
    tensors = (x, gate, weight)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        return 'x, gate and weight must be torch.Tensor instances.'
    if any(tensor.layout != torch.strided or tensor.is_nested or tensor.is_neg() for tensor in tensors):
        return 'x, gate and weight must be strided tensors without nested or lazy negative views.'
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
    if torch.is_grad_enabled() and any(tensor.requires_grad for tensor in tensors):
        return 'sigmoid_rms_norm has no autograd support. Use it under torch.no_grad().'
    if not x.is_cuda or torch.version.cuda is None or not (x.device == gate.device == weight.device):
        return 'x, gate and weight must be on the same NVIDIA CUDA device.'
    if x.device.index != torch.cuda.current_device():
        return 'x, gate and weight must be on the current CUDA device.'
    if torch.cuda.get_device_capability(x.device) != (9, 0):
        return 'sigmoid_rms_norm requires CUDA compute capability 9.0 (Hopper).'
    return None


def _launch_sigmoid_rms_norm(x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor, eps: float) -> torch.Tensor:
    num_rows, width = x.shape
    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _sigmoid_rms_norm_kernel[(num_rows,)](
        x, gate, weight, output, x.stride(0), gate.stride(0), eps, width, num_warps=1)
    return output


def sigmoid_rms_norm(x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply sigmoid-gated RMSNorm to BF16 rows on Hopper.

    Each row corresponds to one head. One warp per row keeps the reduction order independent of the batch size.
    ``x`` and ``gate`` have matching nonempty shapes ``(rows, 128)`` and unit inner strides. ``weight`` is
    contiguous with shape ``(128,)``. All inputs use BF16 on the current CUDA device. The result is a newly
    allocated contiguous tensor with the shape, dtype and device of ``x``. Unsupported inputs raise ``ValueError``
    before launch. Call under ``torch.no_grad()`` when using tensors that require gradients.
    """
    error = _input_error(x, weight, gate)
    if error is not None:
        raise ValueError(error)
    return _launch_sigmoid_rms_norm(x, weight, gate, eps)


@triton.jit
def _prefill_sigmoid_rms_norm(X, Z, W, Y, SeqIdx, CumulativeLengths, Sources, nrows, x_stride, z_stride,
                              eps: tl.constexpr, HEADS: tl.constexpr, WIDTH: tl.constexpr, ROWS: tl.constexpr,
                              LOWER: tl.constexpr, UPPER: tl.constexpr, PAIR_SQUARES: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, WIDTH)
    valid = rows < nrows
    seq = tl.load(SeqIdx + rows // HEADS, valid, 0)
    start = tl.load(CumulativeLengths + seq)
    end = tl.load(CumulativeLengths + seq + 1)
    # The zero source slot identifies a fresh request, so its length covers
    # its complete prefill even when packed with other requests.
    head_rows = (end - start) * HEADS
    valid = valid & (tl.load(Sources + seq) == 0) & (head_rows > LOWER) & (head_rows <= UPPER)
    x = tl.load(X + rows[:, None] * x_stride + cols[None, :], valid[:, None], 0.).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    z = tl.load(Z + rows[:, None] * z_stride + cols[None, :], valid[:, None], 0.).to(tl.float32)
    if PAIR_SQUARES:
        # The release's four-row SM90 layout forms four adjacent square
        # pairs per lane and sums them as a balanced tree before shuffling.
        left, right = tl.split(tl.reshape(x, (ROWS, 16, 4, 2)))
        pairs = tl.fma(left, left, right * right)
        even, odd = tl.split(tl.reshape(pairs, (ROWS, 16, 2, 2)))
        lo, hi = tl.split(even + odd)
        square_sum = tl.sum(lo + hi, axis=1)
    else:
        square_sum = tl.sum(x * x, axis=1)
    var = square_sum / WIDTH
    y = x * tl.rsqrt(var + eps)[:, None]
    y = (y * w[None, :]) * tl.sigmoid(z)
    tl.store(Y + rows[:, None] * WIDTH + cols[None, :], y, valid[:, None])


def _launch_prefill_sigmoid_rms_norm(x, weight, gate, eps, seq_idx, cu_seqlens, source, heads):
    output = _launch_sigmoid_rms_norm(x, weight, gate, eps)
    num_rows, width = x.shape
    cutoff = 2 * get_device_props(x.device.index)['multi_processor_count']
    long_cutoff = num_rows
    prefill_tokens = qwen4_prefill_tokens()
    if heads == 32 and num_rows // heads in prefill_tokens:
        long_cutoff = prefill_tokens.start * heads - 1
    # Keep the original short rounding even when a short sequence shares
    # this launch with a long one. The order is chosen per fresh request.
    for rows, lower, upper, pair_squares in ((2, cutoff, 2 * cutoff, False),
                                             (4, 2 * cutoff, long_cutoff, False),
                                             (4, long_cutoff, num_rows, True)):
        if num_rows > lower and upper > lower:
            _prefill_sigmoid_rms_norm[(triton.cdiv(num_rows, rows), )](
                x, gate, weight, output, seq_idx, cu_seqlens, source, num_rows, x.stride(0), gate.stride(0),
                eps, heads, width, rows, lower, upper, pair_squares, num_warps=1)
    return output


def prefill_sigmoid_rms_norm(x, weight, gate, eps, seq_idx, cu_seqlens, source, heads):
    """Apply per-request prefill geometry using the scheduler's packed
    metadata."""
    error = _input_error(x, weight, gate)
    if error is not None:
        raise ValueError(error)
    return _launch_prefill_sigmoid_rms_norm(x, weight, gate, eps, seq_idx, cu_seqlens, source, heads)


@triton.jit
def _hopper_reference_norm(X, Z, W, Y, M, SX, SZ, EPS: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, 128)
    mask = rows[:, None] < M
    x = tl.load(X + rows[:, None] * SX + cols[None, :], mask, 0.).to(tl.float32)
    z = tl.load(Z + rows[:, None] * SZ + cols[None, :], mask, 0.).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    # Changing the physical batch changes the reference's lane layout and
    # the number of adjacent square pairs reduced by a lane.
    if ROWS == 1:
        left, right = tl.split(tl.reshape(x, (1, 32, 2, 2)))
        lo, hi = tl.split(tl.fma(left, left, right * right))
    else:
        left, right = tl.split(tl.reshape(x, (ROWS, 16, 4, 2)))
        pairs = tl.fma(left, left, right * right)
        even, odd = tl.split(tl.reshape(pairs, (ROWS, 16, 2, 2)))
        lo, hi = tl.split(even + odd)
    inv = tl.rsqrt(tl.sum(lo + hi, axis=1) / 128.0 + EPS)
    output = ((x * inv[:, None]) * w[None, :]) * tl.sigmoid(z)
    tl.store(Y + rows[:, None] * 128 + cols[None, :], output, mask)


def _launch_hopper_reference_norm(x, weight, gate, eps):
    num_rows = x.shape[0]
    sms = get_device_props(x.device.index)['multi_processor_count']
    rows = min(4, triton.next_power_of_2(triton.cdiv(num_rows, 2 * sms)))
    out = x.new_empty(x.shape)
    _hopper_reference_norm[(triton.cdiv(num_rows, rows), )](
        x, gate, weight, out, num_rows, x.stride(0), gate.stride(0), eps, rows, num_warps=1)
    return out


def try_sigmoid_rms_norm(x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor | None, eps: float,
                         *, prefill_layout=None, hopper_reference: bool = False) -> torch.Tensor | None:
    """Use the Hopper kernel when supported, otherwise return None."""
    if _input_error(x, weight, gate) is not None:
        return None
    if hopper_reference:
        return _launch_hopper_reference_norm(x, weight, gate, eps)
    if prefill_layout is not None:
        return _launch_prefill_sigmoid_rms_norm(x, weight, gate, eps, *prefill_layout)
    return _launch_sigmoid_rms_norm(x, weight, gate, eps)


@triton.jit
def _hopper_reference_norm_strided_z(X, Z, W, Y, M, SX, SZ_TOK, HEADS: tl.constexpr, EPS: tl.constexpr,
                                     ROWS: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, 128)
    mask = rows[:, None] < M
    x = tl.load(X + rows[:, None] * SX + cols[None, :], mask, 0.).to(tl.float32)
    tok = rows // HEADS
    head = rows % HEADS
    z = tl.load(Z + tok[:, None] * SZ_TOK + head[:, None] * 128 + cols[None, :], mask, 0.).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    if ROWS == 1:
        left, right = tl.split(tl.reshape(x, (1, 32, 2, 2)))
        lo, hi = tl.split(tl.fma(left, left, right * right))
    else:
        left, right = tl.split(tl.reshape(x, (ROWS, 16, 4, 2)))
        pairs = tl.fma(left, left, right * right)
        even, odd = tl.split(tl.reshape(pairs, (ROWS, 16, 2, 2)))
        lo, hi = tl.split(even + odd)
    inv = tl.rsqrt(tl.sum(lo + hi, axis=1) / 128.0 + EPS)
    output = ((x * inv[:, None]) * w[None, :]) * tl.sigmoid(z)
    tl.store(Y + rows[:, None] * 128 + cols[None, :], output, mask)


def try_sigmoid_rms_norm_strided_z(x: torch.Tensor, weight: torch.Tensor, gate_3d: torch.Tensor, eps: float,
                                   *, hopper_reference: bool = False) -> torch.Tensor | None:
    """Zero-copy gated RMSNorm for `(tokens, heads, 128)` gate with token stride."""
    if not hopper_reference:
        return None
    if (not isinstance(x, torch.Tensor) or not isinstance(gate_3d, torch.Tensor)
            or not isinstance(weight, torch.Tensor)):
        return None
    if (x.ndim != 2 or x.size(1) != 128 or x.size(0) == 0 or gate_3d.ndim != 3
            or gate_3d.size(2) != 128 or gate_3d.size(0) * gate_3d.size(1) != x.size(0)
            or x.stride(1) != 1 or gate_3d.stride(1) != 128 or gate_3d.stride(2) != 1
            or weight.shape != (128, ) or not weight.is_contiguous()
            or not (x.dtype == gate_3d.dtype == weight.dtype == torch.bfloat16)
            or torch.is_grad_enabled()
            or not x.is_cuda or torch.version.cuda is None
            or not (x.device == gate_3d.device == weight.device)
            or x.device.index != torch.cuda.current_device()
            or torch.cuda.get_device_capability(x.device) != (9, 0)):
        return None
    num_rows = x.shape[0]
    sms = get_device_props(x.device.index)['multi_processor_count']
    rows = min(4, triton.next_power_of_2(triton.cdiv(num_rows, 2 * sms)))
    out = x.new_empty(x.shape)
    _hopper_reference_norm_strided_z[(triton.cdiv(num_rows, rows), )](
        x, gate_3d, weight, out, num_rows, x.stride(0), gate_3d.stride(0),
        gate_3d.size(1), eps, rows, num_warps=1)
    return out
