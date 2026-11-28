# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cross-MUDD mixing over already normalized stage sources."""
import math

import torch
import triton
import triton.language as tl
from torch import Tensor

_MAX_CROSS_MUDD_SOURCES = 25


@triton.jit
def _cross_mudd_mul(a, b, bf16: tl.constexpr, fp16: tl.constexpr):
    value = a.to(tl.float32) * b.to(tl.float32)
    if bf16:
        value = value.to(tl.bfloat16).to(tl.float32)
    elif fp16:
        value = value.to(tl.float16).to(tl.float32)
    return value


@triton.jit
def _cross_mudd_scaled_fwd(
    weights,
    scale,
    sources,
    source_rows,
    out0,
    out1,
    out2,
    out3,
    nsrc: tl.constexpr,
    hidden: tl.constexpr,
    block: tl.constexpr,
    bf16: tl.constexpr,
    fp16: tl.constexpr,
):
    """Training-identical scaled four-role Cross-MUDD read."""
    row = tl.program_id(0)
    hidden_block = tl.program_id(1)
    offsets = hidden_block * block + tl.arange(0, block)
    mask = offsets < hidden
    pointer = row * hidden + offsets
    source_row = row if source_rows is None else tl.load(source_rows + row)
    source_pointer = source_row * hidden + offsets
    weight_pointer = row * 4 * nsrc
    learned_scale = tl.load(scale + offsets, mask=mask, other=0)
    value0 = tl.zeros((block,), dtype=tl.float32)
    value1 = tl.zeros((block,), dtype=tl.float32)
    value2 = tl.zeros((block,), dtype=tl.float32)
    value3 = tl.zeros((block,), dtype=tl.float32)
    for source_index in tl.static_range(0, nsrc):
        if nsrc > source_index:
            source = tl.load(sources[source_index] + source_pointer, mask=mask, other=0)
            scaled = _cross_mudd_mul(source, learned_scale, bf16, fp16)
            value0 += _cross_mudd_mul(
                scaled,
                tl.load(weights + weight_pointer + source_index),
                bf16,
                fp16,
            )
            value1 += _cross_mudd_mul(
                scaled,
                tl.load(weights + weight_pointer + nsrc + source_index),
                bf16,
                fp16,
            )
            value2 += _cross_mudd_mul(
                scaled,
                tl.load(weights + weight_pointer + 2 * nsrc + source_index),
                bf16,
                fp16,
            )
            value3 += _cross_mudd_mul(
                scaled,
                tl.load(weights + weight_pointer + 3 * nsrc + source_index),
                bf16,
                fp16,
            )
    tl.store(out0 + pointer, value0, mask=mask)
    tl.store(out1 + pointer, value1, mask=mask)
    tl.store(out2 + pointer, value2, mask=mask)
    tl.store(out3 + pointer, value3, mask=mask)


@triton.jit
def _cross_mudd_post_gate_residual_fwd(
    update,
    current,
    post_scale,
    gate,
    output,
    hidden: tl.constexpr,
    block: tl.constexpr,
    eps: tl.constexpr,
    bf16: tl.constexpr,
    fp16: tl.constexpr,
):
    """Training-identical PostNorm, scalar gate, and residual update."""
    row = tl.program_id(0)
    offsets = tl.arange(0, block)
    mask = offsets < hidden
    pointer = row * hidden + offsets
    value = tl.load(update + pointer, mask=mask, other=0).to(tl.float32)
    current_value = tl.load(current + pointer, mask=mask, other=0).to(tl.float32)
    gamma = tl.load(post_scale + offsets, mask=mask, other=0)
    gate_value = tl.load(gate)
    inverse_rms = tl.rsqrt(tl.sum(value * value, axis=0) / hidden + eps)
    normalized = _cross_mudd_mul(value * inverse_rms, gamma, bf16, fp16)
    gated = _cross_mudd_mul(normalized, gate_value, bf16, fp16)
    tl.store(output + pointer, current_value + gated, mask=mask)


def cross_mudd_streams(
    weights: Tensor,
    unit_sources: tuple[Tensor, ...],
    source_scale: Tensor,
    post_scale: Tensor,
    gates: Tensor,
    streams: tuple[Tensor, Tensor, Tensor, Tensor],
    eps: float,
    *,
    output_shape: torch.Size | tuple[int, ...] | None = None,
    source_rows: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Fuse Cross-MUDD mix/post after source normalization is complete.

    This boundary is useful for serving batches: the source RMS reduction can
    retain each request's accepted row shape, while the row-independent Triton
    mix/post kernels consume a packed same-width batch.  The public wrapper
    above keeps its original behavior by normalizing first and delegating here.
    """
    if triton is None or not weights.is_cuda:
        raise RuntimeError('Triton Cross-MUDD parity requires CUDA and triton')
    if not 2 <= len(unit_sources) <= _MAX_CROSS_MUDD_SOURCES:
        raise ValueError('unsupported Cross-MUDD source count')
    shape = tuple(output_shape or streams[0].shape)
    hidden = shape[-1]
    nsrc = len(unit_sources)
    expected_values = math.prod(shape)
    for source in unit_sources:
        if source.shape != unit_sources[0].shape or (source_rows is None and source.numel() != expected_values):
            raise ValueError('normalized Cross-MUDD source shapes differ')
    if any(stream.numel() != expected_values for stream in streams):
        raise ValueError('Cross-MUDD stream shapes differ')
    unit_sources = tuple(
        source.reshape(-1, hidden).contiguous() for source in unit_sources
    )
    weight_matrix = weights.reshape(-1, 4, nsrc).contiguous()
    if weight_matrix.shape[0] * hidden != expected_values:
        raise ValueError('Cross-MUDD weights do not match packed rows')
    mixed = tuple(weights.new_empty((weight_matrix.shape[0], hidden)) for _ in range(4))
    mix_block = min(256, triton.next_power_of_2(hidden))
    _cross_mudd_scaled_fwd[(weight_matrix.shape[0], triton.cdiv(hidden, mix_block))](
        weight_matrix,
        source_scale.contiguous(),
        unit_sources,
        source_rows,
        *mixed,
        nsrc=nsrc,
        hidden=hidden,
        block=mix_block,
        bf16=weights.dtype == torch.bfloat16,
        fp16=weights.dtype == torch.float16,
        num_warps=4,
    )
    stream_matrices = tuple(
        stream.reshape(-1, hidden).contiguous() for stream in streams
    )
    outputs = tuple(weights.new_empty((weight_matrix.shape[0], hidden)) for _ in range(4))
    post_block = triton.next_power_of_2(hidden)
    for role in range(4):
        _cross_mudd_post_gate_residual_fwd[(weight_matrix.shape[0],)](
            mixed[role],
            stream_matrices[role],
            post_scale[role].contiguous(),
            gates[role].contiguous(),
            outputs[role],
            hidden=hidden,
            block=post_block,
            eps=eps,
            bf16=weights.dtype == torch.bfloat16,
            fp16=weights.dtype == torch.float16,
            num_warps=8,
        )
    return tuple(output.reshape(shape) for output in outputs)  # type: ignore[return-value]
