# Copyright (c) OpenMMLab. All rights reserved.
"""Fused Triton epilogues for the NCP MUDD / ResidualMLP row chains.

Three bit-exact elementwise chains collapse into one kernel each:

1. Self-MUDD / ResidualMLP epilogue (``DefaultSelfMuddImpl.forward`` tail and
   ``DefaultResidualMLPImpl._forward_npu`` tail)::

       out_r = bf16(base_f32[row, :] + mixed[row, r, :] * gain[r, :])

   eager previously launched mul + add + cast over the [rows, R, D] fp32 mix
   and then R ``.contiguous()`` copies of the sliced bf16 [rows, D] outputs.
   Same fp32 op order per element => bit-exact.

2. Cross-MUDD epilogue (``DefaultCrossMuddImpl.forward`` small-row path)::

       out_r = bf16(base_r[row, :] + gate[r] * (mixed[row, r, :] * gain[r, :]))

   eager previously built ``stack(streams).float().permute(1, 0, 2)`` (4 copies
   + 1 cast), then mul + mul + add + cast over [rows, 4, D], then 4
   ``.contiguous()`` copies. Bit-exact: base bf16 -> fp32 is exact and the
   mul/mul/add order per element is unchanged.

All kernels write each bf16 output element exactly once, take strides so the
fp32 mix may be a [rows, R, D] block or a [rows, D] slice (R == 1), and use
shape-only grids (graph-capture safe, no host sync).
"""
import torch
import triton
import triton.language as tl

MAX_EPILOGUE_ROLES = tl.constexpr(8)


@triton.jit(do_not_specialize=['rows', 'R', 'width', 'stride_t', 'stride_r'])
def mudd_self_epilogue_kernel(
    mixed_ptr,
    base_ptr,
    gain_ptr,
    inv_ptr,
    out_ptr,
    rows,
    R,
    width,
    stride_t,
    stride_r,
    BLOCK_D: tl.constexpr,
    HAS_INV: tl.constexpr,
):
    """out[r, row, :] = bf16(base[row, :] + ((mixed[row, r, :]*inv) * gain[r, :])).

    ``out`` is one contiguous [R, rows, width] bf16 buffer; every role writes
    its own slice at (r * rows + row) * width + d.  No runtime pointer
    selection/merging across roles or output arguments (triton_ascend 3.2.2
    crashes on merged pointer sources).
    """
    pid_d = tl.program_id(0)
    row = tl.program_id(1)
    r = tl.program_id(2)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = d < width
    acc = tl.load(mixed_ptr + row * stride_t + r * stride_r + d, mask=dmask, other=0.0).to(tl.float32)
    if HAS_INV:
        inv = tl.load(inv_ptr + row * R + r)
        acc = acc * inv.to(tl.float32)
    gain = tl.load(gain_ptr + r * width + d, mask=dmask, other=0.0)
    upd = acc * gain.to(tl.float32)
    base = tl.load(base_ptr + row * width + d, mask=dmask, other=0.0).to(tl.float32)
    out = base + upd
    out_off = (r * rows + row) * width + d
    tl.store(out_ptr + out_off, out.to(tl.bfloat16), mask=dmask)


@triton.jit(do_not_specialize=['rows', 'R', 'width', 'stride_t', 'stride_r'])
def mudd_cross_epilogue_kernel(
    mixed_ptr,
    base_ptr,
    gain_ptr,
    gate_ptr,
    out_ptr,
    rows,
    R,
    width,
    stride_t,
    stride_r,
    BLOCK_D: tl.constexpr,
):
    """out[r, row, :] = bf16(base[r, row, :] + gate[r] * (mixed[row, r, :] * gain[r, :])).

    ``base`` and ``out`` are contiguous [R, rows, width] tensors (the caller
    stacks the role bases once), so no runtime pointer merge is emitted.
    """
    pid_d = tl.program_id(0)
    row = tl.program_id(1)
    r = tl.program_id(2)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = d < width
    mixed = tl.load(mixed_ptr + row * stride_t + r * stride_r + d, mask=dmask, other=0.0).to(tl.float32)
    gain = tl.load(gain_ptr + r * width + d, mask=dmask, other=0.0)
    upd = mixed * gain.to(tl.float32)
    gate = tl.load(gate_ptr + r)
    upd = gate.to(tl.float32) * upd
    out_off = (r * rows + row) * width + d
    base = tl.load(base_ptr + out_off, mask=dmask, other=0.0).to(tl.float32)
    out = base + upd
    tl.store(out_ptr + out_off, out.to(tl.bfloat16), mask=dmask)


def _block_d(width: int) -> int:
    return 1024 if width >= 1024 else triton.next_power_of_2(max(width, 1))


def _contig_rows(x: torch.Tensor, width: int) -> torch.Tensor:
    rows = x.reshape(-1, width)
    return rows if rows.is_contiguous() else rows.contiguous()


def fused_self_mudd_epilogue(mixed: torch.Tensor, base: torch.Tensor, gain: torch.Tensor, inv=None):
    """R bf16 [rows, D] outputs from fp32 mixed ([rows, R, D] or [rows, D]),
    fp32 base [rows, D], fp32 gain [R, D] and optional fp32 inv [rows, R]."""
    if base.ndim < 1 or base.shape[-1] <= 0 or gain.ndim != 2:
        return None
    width = base.shape[-1]
    if gain.shape[1] != width:
        return None
    R = gain.shape[0]
    if R < 1 or R > MAX_EPILOGUE_ROLES.value:
        return None
    rows = base.numel() // width
    if base.numel() != rows * width:
        return None
    if rows == 0:
        return None
    # Validate geometry before compacting; reject a 2D mix with R != 1
    # (mixed.shape[-2] would otherwise be the row count, not R).
    if mixed.ndim == 2:
        if R != 1 or mixed.shape != (rows, width):
            return None
    elif mixed.ndim == 3:
        if tuple(mixed.shape) != (rows, R, width):
            return None
    else:
        return None
    # Extract strides only AFTER compacting non-contiguous inputs.
    if not mixed.is_contiguous():
        mixed = mixed.contiguous()
    if mixed.ndim == 3:
        stride_t, stride_r = mixed.stride(0), mixed.stride(1)
    else:
        stride_t, stride_r = mixed.stride(0), 0
    if not base.is_contiguous():
        return None
    base = base.reshape(rows, width)
    if not gain.is_contiguous():
        gain = gain.contiguous()
    if inv is not None:
        if inv.ndim != 2 or tuple(inv.shape) != (rows, R):
            return None
        if not inv.is_contiguous():
            inv = inv.contiguous()
    out = torch.empty((R, rows, width), dtype=torch.bfloat16, device=base.device)
    block_d = _block_d(width)
    grid = (triton.cdiv(width, block_d), rows, R)
    mudd_self_epilogue_kernel[grid](
        mixed,
        base,
        gain,
        inv if inv is not None else gain,
        out,
        rows,
        R,
        width,
        stride_t,
        stride_r,
        BLOCK_D=block_d,
        HAS_INV=inv is not None,
        num_warps=4,
    )
    return tuple(out[r] for r in range(R))


def fused_cross_mudd_epilogue(mixed: torch.Tensor, bases: list[torch.Tensor], gain: torch.Tensor,
                              gate: torch.Tensor):
    """R bf16 outputs shaped like ``bases`` from fp32 mixed [rows, R, D], bf16
    bases (one per role), fp32 gain [R, D] and fp32 gate [R]."""
    if mixed.ndim != 3 or gain.ndim != 2:
        return None
    width = mixed.shape[-1]
    rows, R, m_width = tuple(mixed.shape)
    if m_width != width or width <= 0 or rows == 0:
        return None
    if gain.shape != (R, width) or R < 2 or R > MAX_EPILOGUE_ROLES.value:
        return None
    if not isinstance(bases, (list, tuple)) or len(bases) != R:
        return None
    if gate.ndim != 1 or gate.shape[0] != R:
        return None
    if not mixed.is_contiguous():
        mixed = mixed.contiguous()
    rows_bases = [_contig_rows(b, width) for b in bases]
    if any(b.shape != (rows, width) for b in rows_bases):
        return None
    if not gain.is_contiguous():
        gain = gain.contiguous()
    if not gate.is_contiguous():
        gate = gate.contiguous()
    # One contiguous [R, rows, width] base buffer avoids runtime pointer
    # merging across role arguments inside the kernel.
    base = torch.stack(rows_bases, dim=0)
    out = torch.empty((R, rows, width), dtype=torch.bfloat16, device=mixed.device)
    block_d = _block_d(width)
    grid = (triton.cdiv(width, block_d), rows, R)
    mudd_cross_epilogue_kernel[grid](
        mixed,
        base,
        gain,
        gate,
        out,
        rows,
        R,
        width,
        mixed.stride(0),
        mixed.stride(1),
        BLOCK_D=block_d,
        num_warps=4,
    )
    return tuple(out[r].reshape(bases[r].shape) for r in range(R))
