# Copyright (c) OpenMMLab. All rights reserved.
"""Fused Triton gather/scatter for GDN decode state IO.

Replaces the per-layer decode-capture chain in
``backends/default/gated_delta_chunk.py::_decode_capturing``:

- ``conv_state[idx]`` + ``torch.where(row_mask, ., 0)``        (2 kernels)
- ``recurrent_state[idx]`` + ``torch.where(state_mask, ., 0)``  (2 kernels)
- ``torch.where(row_mask, new_hist, gathered)`` + ``conv_state.index_copy_``
- ``torch.where(state_mask, new_rec, gathered)`` + ``recurrent_state.index_copy_``

by two masked-gather and two masked-scatter kernels (one per state tensor).
The kernels are pure data movement: values are copied verbatim, slot-0 rows
read as zeros (gather) / are skipped (scatter), so results are bit-exact vs
the eager chain. Slot 0 (the reserved zero state) is never written, which is
strictly safer than the baseline (it rewrote the gathered slot-0 originals).

No host-side data-dependent control flow; grid depends only on shapes, so
the kernels are ACLGraph/NPUGraph capture safe.
"""
import torch
import triton
import triton.language as tl

_BLOCK = 1024


@triton.jit(do_not_specialize=['row_elems', 'src_row_stride'])
def gather_masked_kernel(
    src_ptr,
    idx_ptr,
    out_ptr,
    row_elems,
    src_row_stride,
    BLOCK: tl.constexpr,
):
    """out[r, :] = idx[r] != 0 ? src[idx[r], :] : 0."""
    pid_e = tl.program_id(0)
    pid_r = tl.program_id(1)
    offs = pid_e * BLOCK + tl.arange(0, BLOCK)
    emask = offs < row_elems
    slot = tl.load(idx_ptr + pid_r).to(tl.int64)
    row64 = pid_r.to(tl.int64)
    if slot != 0:
        v = tl.load(src_ptr + slot * src_row_stride + offs, mask=emask, other=0.0)
        tl.store(out_ptr + row64 * row_elems + offs, v, mask=emask)
    else:
        z = tl.zeros([BLOCK], dtype=tl.float32).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row64 * row_elems + offs, z, mask=emask)


@triton.jit(do_not_specialize=['row_elems', 'dst_row_stride', 'src_row_stride'])
def scatter_masked_kernel(
    dst_ptr,
    idx_ptr,
    src_ptr,
    row_elems,
    dst_row_stride,
    src_row_stride,
    BLOCK: tl.constexpr,
):
    """dst[idx[r], :] = src[r, :]; rows with idx[r] == 0 are skipped.

    Sources must be contiguous per row (unit-stride last dim).
    """
    pid_e = tl.program_id(0)
    pid_r = tl.program_id(1)
    offs = pid_e * BLOCK + tl.arange(0, BLOCK)
    emask = offs < row_elems
    slot = tl.load(idx_ptr + pid_r).to(tl.int64)
    row64 = pid_r.to(tl.int64)
    if slot != 0:
        v = tl.load(src_ptr + row64 * src_row_stride + offs, mask=emask, other=0.0)
        tl.store(dst_ptr + slot * dst_row_stride + offs, v, mask=emask)


def gather_masked_rows(state: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather whole slot rows from a contiguous state bank, zeroing rows
    whose slot id is 0. ``state``: [slots, ...] contiguous, ``idx``: [rows].
    Returns [rows, *state.shape[1:]] contiguous, same dtype as ``state``."""
    flat = state.reshape(state.shape[0], -1)
    row_elems = flat.shape[1]
    num_rows = idx.shape[0]
    out = torch.empty((num_rows, row_elems), dtype=flat.dtype, device=flat.device)
    grid = (triton.cdiv(row_elems, _BLOCK), num_rows)
    gather_masked_kernel[grid](flat, idx, out, row_elems, flat.stride(0), BLOCK=_BLOCK, num_warps=4)
    return out.reshape((num_rows, ) + tuple(state.shape[1:]))


def scatter_masked_rows(state: torch.Tensor, idx: torch.Tensor, rows: torch.Tensor) -> None:
    """Scatter whole rows into a contiguous state bank; rows whose slot id is
    0 are skipped. ``rows``: [num_rows, *state.shape[1:]], contiguous or a
    strided view (innermost dim must stay unit-stride)."""
    flat = state.reshape(state.shape[0], -1)
    row_elems = flat.shape[1]
    num_rows = idx.shape[0]
    if not rows.is_contiguous():
        # strided source (e.g. window[:, :, 1:]) is materialized once here;
        # still net fewer kernels than the eager where+index_copy_ chain.
        rows = rows.contiguous()
    src_row_stride = rows.reshape(num_rows, -1).stride(0)
    src_col_stride = 0
    inner = 1
    grid = (triton.cdiv(row_elems, _BLOCK), num_rows)
    scatter_masked_kernel[grid](flat, idx, rows, row_elems, flat.stride(0), src_row_stride,
                                BLOCK=_BLOCK, num_warps=4)
