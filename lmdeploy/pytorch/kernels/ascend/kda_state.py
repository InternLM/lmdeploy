# Copyright (c) OpenMMLab. All rights reserved.
"""Row copy inside the flat KDA spec-window state view on Ascend.

The spec-window path stages each request's entry state one ring slot ahead
before the fused ``recurrent_kda`` launch.  Doing that as
``flat[dst] = flat.index_select(0, src)`` costs two aclnn launches
(IndexSelect + IndexPutV2, plus an IndexCheck) per layer; at 8 heads a row
is 256 KB and the pair measured ~88 us per layer versus ~1.6 TB/s for the
same bytes through one flat kernel.
"""

from __future__ import annotations

import logging

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:  # pragma: no cover - non-Ascend deployments
    _HAS_TRITON = False

logger = logging.getLogger(__name__)

_disabled = False

if _HAS_TRITON:

    @triton.jit(do_not_specialize=['row_elems'])
    def _state_row_copy_kernel(src_ptr, dst_ptr, flat_ptr, row_elems,
                               BLOCK: tl.constexpr):
        """``flat[dst[r]] = flat[src[r]]`` for every row r, in one launch."""
        r = tl.program_id(0)
        off = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = off < row_elems
        s = tl.load(src_ptr + r).to(tl.int64) * row_elems + off
        d = tl.load(dst_ptr + r).to(tl.int64) * row_elems + off
        tl.store(flat_ptr + d, tl.load(flat_ptr + s, mask=m, other=0), mask=m)

    @triton.jit(do_not_specialize=['row_elems'])
    def _state_row_gather_kernel(rows_ptr, flat_ptr, out_ptr, row_elems,
                                 BLOCK: tl.constexpr):
        """``out[r] = flat[rows[r]]`` for a contiguous ``out``."""
        r = tl.program_id(0)
        off = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = off < row_elems
        s = tl.load(rows_ptr + r).to(tl.int64) * row_elems + off
        d = r.to(tl.int64) * row_elems + off
        tl.store(out_ptr + d, tl.load(flat_ptr + s, mask=m, other=0), mask=m)

    @triton.jit(do_not_specialize=['row_elems'])
    def _state_row_scatter_kernel(rows_ptr, src_ptr, flat_ptr, row_elems,
                                  BLOCK: tl.constexpr):
        """``flat[rows[r]] = src[r]`` for a contiguous ``src``."""
        r = tl.program_id(0)
        off = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = off < row_elems
        d = tl.load(rows_ptr + r).to(tl.int64) * row_elems + off
        s = r.to(tl.int64) * row_elems + off
        tl.store(flat_ptr + d, tl.load(src_ptr + s, mask=m, other=0), mask=m)


BLOCK = 8192


def copy_state_rows(flat: torch.Tensor, src: torch.Tensor,
                    dst: torch.Tensor) -> bool:
    """Copy ``flat`` rows ``src -> dst`` in place; False if unsupported."""
    global _disabled
    if not _HAS_TRITON or _disabled:
        return False
    if flat.device.type != 'npu' or src.numel() == 0:
        return False
    row_elems = flat[0].numel()
    if flat.stride(0) != row_elems or not flat.is_contiguous():
        return False
    try:
        _state_row_copy_kernel[(src.numel(), triton.cdiv(row_elems, BLOCK))](
            src, dst, flat.view(-1), row_elems, BLOCK=BLOCK)
        return True
    except Exception as exc:  # noqa: BLE001 - fall back to the torch path
        _disabled = True
        logger.warning('Ascend KDA state row copy disabled (%r); falling '
                       'back to index_select/index_put.', exc)
        return False


def _row_buffers_ok(flat: torch.Tensor, rows: torch.Tensor,
                    dense: torch.Tensor) -> bool:
    row_elems = dense[0].numel()
    return (flat.device.type == 'npu' and rows.numel() > 0
            and flat.stride(0) == row_elems and flat.is_contiguous()
            and dense.is_contiguous()
            and dense.numel() == rows.numel() * row_elems)


def gather_state_rows(flat: torch.Tensor, rows: torch.Tensor,
                      out: torch.Tensor) -> bool:
    """``out[r] = flat[rows[r]]`` in one launch; False if unsupported."""
    global _disabled
    if not _HAS_TRITON or _disabled:
        return False
    if not _row_buffers_ok(flat, rows, out):
        return False
    row_elems = out[0].numel()
    try:
        _state_row_gather_kernel[(rows.numel(),
                                  triton.cdiv(row_elems, BLOCK))](
            rows, flat.view(-1), out.view(-1), row_elems, BLOCK=BLOCK)
        return True
    except Exception as exc:  # noqa: BLE001 - fall back to the torch path
        _disabled = True
        logger.warning('Ascend KDA state row gather disabled (%r); falling '
                       'back to index_select.', exc)
        return False


def scatter_state_rows(flat: torch.Tensor, src: torch.Tensor,
                       rows: torch.Tensor) -> bool:
    """``flat[rows[r]] = src[r]`` in one launch; False if unsupported."""
    global _disabled
    if not _HAS_TRITON or _disabled:
        return False
    if not _row_buffers_ok(flat, rows, src):
        return False
    row_elems = src[0].numel()
    try:
        _state_row_scatter_kernel[(rows.numel(),
                                   triton.cdiv(row_elems, BLOCK))](
            rows, src.view(-1), flat.view(-1), row_elems, BLOCK=BLOCK)
        return True
    except Exception as exc:  # noqa: BLE001 - fall back to the torch path
        _disabled = True
        logger.warning('Ascend KDA state row scatter disabled (%r); falling '
                       'back to the batched setitem.', exc)
        return False
