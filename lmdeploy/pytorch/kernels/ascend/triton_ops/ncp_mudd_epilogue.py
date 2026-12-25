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
    o0_ptr,
    o1_ptr,
    o2_ptr,
    o3_ptr,
    o4_ptr,
    o5_ptr,
    o6_ptr,
    o7_ptr,
    rows,
    R,
    width,
    stride_t,
    stride_r,
    BLOCK_D: tl.constexpr,
    HAS_INV: tl.constexpr,
):
    """out_r[row, :] = bf16(base[row, :] + ((mixed[row, r, :]*inv) * gain[r, :]))."""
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
    if r == 0:
        ptr = o0_ptr
    elif r == 1:
        ptr = o1_ptr
    elif r == 2:
        ptr = o2_ptr
    elif r == 3:
        ptr = o3_ptr
    elif r == 4:
        ptr = o4_ptr
    elif r == 5:
        ptr = o5_ptr
    elif r == 6:
        ptr = o6_ptr
    else:
        ptr = o7_ptr
    tl.store(ptr + row * width + d, out.to(tl.bfloat16), mask=dmask)


@triton.jit(do_not_specialize=['rows', 'R', 'width', 'stride_t', 'stride_r'])
def mudd_cross_epilogue_kernel(
    mixed_ptr,
    b0_ptr,
    b1_ptr,
    b2_ptr,
    b3_ptr,
    b4_ptr,
    b5_ptr,
    b6_ptr,
    b7_ptr,
    gain_ptr,
    gate_ptr,
    o0_ptr,
    o1_ptr,
    o2_ptr,
    o3_ptr,
    o4_ptr,
    o5_ptr,
    o6_ptr,
    o7_ptr,
    rows,
    R,
    width,
    stride_t,
    stride_r,
    BLOCK_D: tl.constexpr,
):
    """out_r[row, :] = bf16(base_r[row, :] + gate[r] * (mixed[row, r, :] * gain[r, :]))."""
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
    if r == 0:
        bptr = b0_ptr
        optr = o0_ptr
    elif r == 1:
        bptr = b1_ptr
        optr = o1_ptr
    elif r == 2:
        bptr = b2_ptr
        optr = o2_ptr
    elif r == 3:
        bptr = b3_ptr
        optr = o3_ptr
    elif r == 4:
        bptr = b4_ptr
        optr = o4_ptr
    elif r == 5:
        bptr = b5_ptr
        optr = o5_ptr
    elif r == 6:
        bptr = b6_ptr
        optr = o6_ptr
    else:
        bptr = b7_ptr
        optr = o7_ptr

    base = tl.load(bptr + row * width + d, mask=dmask, other=0.0).to(tl.float32)
    out = base + upd
    tl.store(optr + row * width + d, out.to(tl.bfloat16), mask=dmask)


def _block_d(width: int) -> int:
    return 1024 if width >= 1024 else triton.next_power_of_2(max(width, 1))


def _contig_rows(x: torch.Tensor, width: int) -> torch.Tensor:
    rows = x.reshape(-1, width)
    return rows if rows.is_contiguous() else rows.contiguous()


def fused_self_mudd_epilogue(mixed: torch.Tensor, base: torch.Tensor, gain: torch.Tensor, inv=None):
    """R bf16 [rows, D] outputs from fp32 mixed ([rows, R, D] or [rows, D]),
    fp32 base [rows, D], fp32 gain [R, D] and optional fp32 inv [rows, R]."""
    width = base.shape[-1]
    rows = base.numel() // width
    R = gain.shape[0]
    if R > MAX_EPILOGUE_ROLES.value:
        return None
    if mixed.ndim >= 2 and mixed.ndim <= 3 and mixed.shape[-1] == width and mixed.shape[-2] == R:
        # [rows, R, width]: row stride is stride(0), role stride is stride(1).
        stride_t, stride_r = (mixed.stride(0), mixed.stride(1)) if mixed.ndim == 3 else (mixed.stride(0), 0)
        if mixed.ndim == 2 and R != 1:
            return None
    else:
        return None
    if not mixed.is_contiguous():
        mixed = mixed.contiguous()
    if base.numel() != rows * width or not base.is_contiguous():
        return None
    base = base.reshape(rows, width)
    if inv is not None and (inv.ndim != 2 or inv.shape != (rows, R) or not inv.is_contiguous()):
        return None
    outs = [torch.empty((rows, width), dtype=torch.bfloat16, device=base.device) for _ in range(R)]
    dummies = [outs[0]] * (MAX_EPILOGUE_ROLES.value - R)
    block_d = _block_d(width)
    grid = (triton.cdiv(width, block_d), rows, R)
    mudd_self_epilogue_kernel[grid](
        mixed,
        base,
        gain,
        inv if inv is not None else gain,
        *outs,
        *dummies,
        rows,
        R,
        width,
        stride_t,
        stride_r,
        BLOCK_D=block_d,
        HAS_INV=inv is not None,
        num_warps=4,
    )
    return tuple(outs)


def fused_cross_mudd_epilogue(mixed: torch.Tensor, bases: list[torch.Tensor], gain: torch.Tensor,
                              gate: torch.Tensor):
    """R bf16 outputs shaped like ``bases`` from fp32 mixed [rows, R, D], bf16
    bases (one per role), fp32 gain [R, D] and fp32 gate [R]."""
    width = mixed.shape[-1]
    R = gain.shape[0]
    if R > MAX_EPILOGUE_ROLES.value or R < 2 or mixed.ndim != 3:
        return None
    rows = mixed.shape[0]
    if not mixed.is_contiguous():
        mixed = mixed.contiguous()
    bases = [_contig_rows(b, width) for b in bases]
    if any(b.shape != (rows, width) for b in bases):
        return None
    outs = [torch.empty(bases[r].shape, dtype=torch.bfloat16, device=mixed.device) for r in range(R)]
    pad = [bases[0]] * (MAX_EPILOGUE_ROLES.value - R)
    opad = [outs[0]] * (MAX_EPILOGUE_ROLES.value - R)
    block_d = _block_d(width)
    grid = (triton.cdiv(width, block_d), rows, R)
    mudd_cross_epilogue_kernel[grid](
        mixed,
        *bases,
        *pad,
        gain,
        gate,
        *outs,
        *opad,
        rows,
        R,
        width,
        mixed.stride(0),
        mixed.stride(1),
        BLOCK_D=block_d,
        num_warps=4,
    )
    return tuple(o.reshape(bases[r].shape) for r, o in enumerate(outs))
