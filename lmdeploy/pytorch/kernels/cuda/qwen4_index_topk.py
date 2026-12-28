# Copyright (c) OpenMMLab. All rights reserved.
"""Stable Hopper selection of complete Qwen4 prefill index groups."""

import os
import shutil
from functools import cache

import torch
import triton
import triton.language as tl

from lmdeploy.utils import get_logger

_MIN_COLUMNS = 16384
_MAX_COLUMNS = 262144
_TOPK = 512


def _has_local_topk(spec) -> bool:
    """Check whether FlashInfer can load its selector without a cold build."""
    if spec.is_aot:
        return True
    if (os.environ.get('FLASHINFER_DISABLE_JIT') or not spec.is_compiled or shutil.which('ninja') is None
            or shutil.which(os.environ.get('CXX', 'c++')) is None):
        return False
    cuda_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    nvcc = os.environ.get('FLASHINFER_NVCC')
    if nvcc is None:
        nvcc = os.path.join(cuda_home, 'bin', 'nvcc') if cuda_home else shutil.which('nvcc')
    return shutil.which(nvcc or '/usr/local/cuda/bin/nvcc') is not None


@cache
def _prepare_flashinfer_topk(device: torch.device):
    """Load and qualify the optional public operator on the first eligible
    prefill."""
    try:
        import flashinfer

        if flashinfer.__version__ != '0.7.6':
            return None
        from flashinfer.jit.topk import gen_topk_module
        from flashinfer.topk import TopKTieBreak, top_k_ragged_transform

        spec = gen_topk_module()
        if not _has_local_topk(spec):
            return None

        # Exercise cutoff ties with a real call before trusting the cached binary.
        # As on the model path, every emitted index is relative to offset zero.
        scores = torch.zeros((1, _TOPK + 1), dtype=torch.float32, device=device)
        offsets = torch.zeros(1, dtype=torch.int32, device=device)
        lengths = torch.full_like(offsets, _TOPK + 1)
        small = TopKTieBreak.SMALL
        indices = top_k_ragged_transform(scores, offsets, lengths, _TOPK, tie_break=small)
        if sorted(indices[0].tolist()) != list(range(_TOPK)):
            return None
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        get_logger('lmdeploy').warning('Qwen4 prefill FlashInfer selector setup failed: %s', exc)
        return None

    get_logger('lmdeploy').info('Qwen4 long prefill uses FlashInfer stable index selection on %s.', device)
    return top_k_ragged_transform, small


@triton.jit
def _finish_group_order(Scores, Visible, Groups, width, K: tl.constexpr, SCAN: tl.constexpr):
    """Emit ascending logical IDs and canonicalize +/-0 at the cutoff."""
    row = tl.program_id(0).to(tl.int64)
    length = tl.load(Visible + row)
    lane = tl.arange(0, K)
    groups = Groups + row * K
    if length <= K:
        tl.store(groups + lane, tl.where(lane < length, lane, -1))
        return

    ids = tl.load(groups + lane)
    valid = (ids >= 0) & (ids < length)
    inp = Scores + row * width
    bits = tl.load(inp + ids, mask=valid, other=0).to(tl.uint32, bitcast=True)
    zero = (bits & 0x7fffffff) == 0
    negative = (bits >> 31) != 0
    # FlashInfer orders the two encodings of zero separately. The old
    # selector treats them as equal. They can change the selected set only
    # at a zero cutoff, where all strictly higher keys already belong to K.
    if tl.sum((valid & zero).to(tl.int32)) > 0 and tl.sum((valid & negative & ~zero).to(tl.int32)) == 0:
        above = valid & ~zero
        num_above = tl.sum(above.to(tl.int32))
        packed = tl.sort(tl.where(above, ids, 2147483647), descending=False)
        tl.store(groups + lane, packed, lane < num_above)
        tile = tl.arange(0, SCAN)
        start, seen = 0, 0
        needs = K - num_above
        while start < length and seen < needs:
            cols = start + tile
            raw = tl.load(inp + cols, mask=cols < length, other=1).to(tl.uint32, bitcast=True)
            match = (cols < length) & ((raw & 0x7fffffff) == 0)
            offset = tl.cumsum(match.to(tl.int32), axis=0) + seen - 1
            tl.store(groups + num_above + offset, cols, mask=match & (offset < needs))
            seen += tl.sum(match.to(tl.int32))
            start += SCAN
        tl.debug_barrier()
        ids = tl.load(groups + lane)
        valid = (ids >= 0) & (ids < length)

    ordered = tl.sort(tl.where(valid, ids, 2147483647), descending=False)
    tl.store(groups + lane, tl.where(ordered == 2147483647, -1, ordered))


@triton.jit
def _prepare_failed_groups(Flags, Visible, Lengths, Offsets, rows, width, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mode = tl.load(Flags + row, row < rows, other=0)
    visible = tl.load(Visible + row, row < rows, other=0)
    failed = (mode >= 1) & (mode <= 3)
    tl.store(Lengths + row, tl.where(failed, tl.minimum(tl.maximum(visible, 0), width), 0), row < rows)
    tl.store(Offsets + row, 0, row < rows)


@triton.jit
def _finish_failed_groups(Scores, Lengths, Fallback, Groups, width, K: tl.constexpr):
    """Only the rows sent to the mature selector need order repair."""
    row = tl.program_id(0).to(tl.int64)
    if tl.load(Lengths + row) > 0:
        col = row * K + tl.arange(0, K)
        tl.store(Groups + col, tl.load(Fallback + col))
        tl.debug_barrier()
        _finish_group_order(Scores, Lengths, Groups, width, K, 1024)


@cache
def _prepare_sampled_topk(device: torch.device):
    """Resolve the optional native library on the first eligible prefill."""
    try:
        from .qwen4_sampled_topk import load_qwen4_sampled_topk

        run = load_qwen4_sampled_topk()
        if run is None:
            return None
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        get_logger('lmdeploy').warning('Qwen4 sampled selector setup failed: %s', str(exc).partition('\n')[0])
        return None
    get_logger('lmdeploy').info('Qwen4 long prefill uses CUB selection with stable fallback on %s.', device)
    return run


def _min_prefill_selector_rows(width: int) -> int:
    """Conservative Hopper crossover for the measured score and select
    chain."""
    if width >= 131072:
        return 128
    if width >= 65536:
        return 256
    if width >= 32768:
        return 512
    return 2048


def _prefill_topk_vendor_eligible(scores: torch.Tensor, k: int) -> bool:
    rows, width = scores.shape
    return (k == _TOPK and rows >= _min_prefill_selector_rows(width) and _MIN_COLUMNS <= width <= _MAX_COLUMNS
            and scores.is_cuda and scores.is_contiguous() and scores.data_ptr() % 16 == 0
            and torch.version.cuda is not None and torch.cuda.get_device_capability(scores.device) == (9, 0)
            and os.environ.get('FLASHINFER_TOPK_ALGO') in (None, 'default'))


def _try_sampled_qwen4_topk(scores: torch.Tensor, visible: torch.Tensor, k: int) -> torch.Tensor | None:
    rows, width = scores.shape
    if width < 98304 or not _prefill_topk_vendor_eligible(scores, k):
        return None
    with torch.cuda.device(scores.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        backend = _prepare_flashinfer_topk(scores.device)
        sample = _prepare_sampled_topk(scores.device) if backend is not None else None
        if sample is None:
            return None
        visible = visible.contiguous()
        groups, flags = sample(scores, visible)
        lengths, offsets = torch.empty_like(visible), torch.empty_like(visible)
        _prepare_failed_groups[(triton.cdiv(rows, 256), )](flags, visible, lengths, offsets, rows, width, 256)
        select, small = backend
        # Successful CUB rows have zero fallback length. Slow rows use the same
        # score storage and stable tie policy as the established selector.
        fallback = select(scores, offsets, lengths, k, tie_break=small)
        _finish_failed_groups[(rows, )](scores, lengths, fallback, groups, width, k, num_warps=4)
        return groups


def _try_flashinfer_qwen4_topk(scores: torch.Tensor, visible: torch.Tensor, k: int) -> torch.Tensor | None:
    """Use only the audited eager, contiguous long-prefill geometry."""
    if not _prefill_topk_vendor_eligible(scores, k):
        return None
    rows, width = scores.shape
    with torch.cuda.device(scores.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        backend = _prepare_flashinfer_topk(scores.device)
        if backend is None:
            return None
        select, small = backend
        lengths = visible.clamp(0, width).contiguous()
        groups = select(scores, torch.zeros_like(lengths), lengths, k, tie_break=small)
        _finish_group_order[(rows, )](scores, lengths, groups, width, k, 1024, num_warps=4)
        return groups


def qwen4_finite_prefill_index_topk(scores: torch.Tensor, visible: torch.Tensor, k: int) -> torch.Tensor:
    """Select finite FP8 QSA scores, preferring the smallest IDs at ties.

    Only call with scores from the native E4M3FN prefill writer, which applies a non-propagating maximum to each bounded
    FP32 dot product.
    """
    if (scores.ndim != 2 or scores.dtype != torch.float32 or scores.stride(1) != 1
            or visible.shape != (scores.size(0), ) or visible.dtype != torch.int32
            or visible.device != scores.device):
        raise ValueError('Qwen4 prefill top-k requires FP32 rows and one int32 visible count per row.')

    groups = _try_sampled_qwen4_topk(scores, visible, k)
    if groups is None:
        groups = _try_flashinfer_qwen4_topk(scores, visible, k)
    if groups is not None:
        return groups

    from lmdeploy.pytorch.kernels.cuda.sparse_index_topk import sparse_index_topk

    return sparse_index_topk(scores, visible, visible, k, deterministic=True)
