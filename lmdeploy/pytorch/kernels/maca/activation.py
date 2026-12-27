# Copyright (c) OpenMMLab. All rights reserved.
"""SiLU-and-mul activation kernel for MACA (mcoplib fast path + Triton)."""

import torch
import triton
import triton.language as tl

from .utils import get_maca_device_props, has_mcoplib


@triton.jit
def _silu_and_mul_kernel(
    gateup_ptr,
    out_ptr,
    N: tl.constexpr,
    M,
    stride_gum: tl.constexpr,
    stride_gun: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    GATE_UP_INTERLEAVE: tl.constexpr,
):
    """Fused SiLU(gate) * up kernel safe for in-place aliasing of gate half."""
    n_block_id = tl.program_id(0)
    m_id_start = tl.program_id(1)
    m_id_stride = tl.num_programs(1)

    offs_n = n_block_id * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask = None if (N % BLOCK_SIZE_N == 0) else (offs_n < N)

    if GATE_UP_INTERLEAVE:
        weight_col = offs_n // GATE_UP_INTERLEAVE * (2 * GATE_UP_INTERLEAVE) + offs_n % GATE_UP_INTERLEAVE
        up_offset = GATE_UP_INTERLEAVE
    else:
        weight_col = offs_n
        up_offset = N

    gate_ptrs = gateup_ptr + m_id_start.to(tl.int64) * stride_gum + weight_col * stride_gun
    up_ptrs = gate_ptrs + up_offset * stride_gun
    out_ptrs = out_ptr + m_id_start.to(tl.int64) * stride_om + offs_n * stride_on

    for _ in tl.range(m_id_start, M, m_id_stride):
        gate = tl.load(gate_ptrs, mask=mask)
        up = tl.load(up_ptrs, mask=mask)
        if SWIGLU_LIMIT is not None:
            gate = tl.minimum(gate, SWIGLU_LIMIT)
            up = tl.maximum(tl.minimum(up, SWIGLU_LIMIT), -SWIGLU_LIMIT)
        gate_f32 = gate.to(tl.float32)
        silu_gate = gate_f32 / (1.0 + tl.math.exp(-gate_f32))
        out = silu_gate.to(gateup_ptr.dtype.element_ty) * up
        tl.store(out_ptrs, out, mask=mask)

        gate_ptrs += m_id_stride * stride_gum
        up_ptrs += m_id_stride * stride_gum
        out_ptrs += m_id_stride * stride_om


def _tensors_alias(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def silu_and_mul(
    gate_up: torch.Tensor,
    out: torch.Tensor | None = None,
    swiglu_limit: float | None = None,
    gate_up_interleave: int = 0,
) -> torch.Tensor:
    """Compute silu(gate) * up for 2D tensor [M, 2*N]."""
    assert gate_up.dim() == 2
    m_rows = gate_up.size(0)
    n_cols = gate_up.size(-1) // 2
    if out is None:
        out = gate_up.new_empty((m_rows, n_cols))
    if m_rows == 0 or n_cols == 0:
        return out

    # Use mcoplib C++ op only when non-aliasing and standard contiguous layout.
    if (
        has_mcoplib()
        and swiglu_limit is None
        and gate_up_interleave == 0
        and gate_up.is_contiguous()
        and out.is_contiguous()
        and not _tensors_alias(gate_up, out)
    ):
        torch.ops._C.silu_and_mul(out, gate_up)
        return out

    block_size_n = min(triton.next_power_of_2(n_cols), 512)
    num_warps = 4
    props = get_maca_device_props(gate_up.device.index)
    num_sm = props['multi_processor_count']
    warps_per_sm = props['warps_per_sm']
    grid_size0 = triton.cdiv(n_cols, block_size_n)
    grid_size1 = min(m_rows, max(1, num_sm * warps_per_sm // num_warps))
    assert grid_size0 < 65536 and grid_size1 < 65536

    with torch.cuda.device(gate_up.device):
        _silu_and_mul_kernel[(grid_size0, grid_size1)](
            gate_up,
            out,
            n_cols,
            m_rows,
            stride_gum=gate_up.stride(0),
            stride_gun=gate_up.stride(1),
            stride_om=out.stride(0),
            stride_on=out.stride(1),
            BLOCK_SIZE_N=block_size_n,
            SWIGLU_LIMIT=swiglu_limit,
            GATE_UP_INTERLEAVE=gate_up_interleave,
            num_warps=num_warps,
            num_stages=1,
        )
    return out
