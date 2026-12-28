# Copyright (c) OpenMMLab. All rights reserved.
"""SM90+ Hopper FP8 WGMMA paged MQA logits kernels for DeepSeek-V4.1.

Computes ``sum_h ReLU(q[h] @ k^T) * (q_scale[h] * w[h]) * k_scale`` directly
over LMDeploy's packed 132 B ``uint8`` index-K cache (128 FP8 + 4 FP32 scale
per entry, page-end scales) using transposed ``K[N, 128] @ Q^T[128, H]`` with
``N = 128`` (or ``64``) to engage Hopper FP8 WGMMA:

  - ``candidate_fp8_paged_mqa_logits``: scores only the ``<= 2048`` level-1
    candidate blocks (``candidate_block_size=8`` entries each, contiguous inside
    a single ``entries_per_block=64`` KV page) directly into compact
    ``[T, K_b * 8]`` FP32 scores and INT32 logical positions. Matches
    ``deep_gemm.fp8_paged_mqa_logits`` + gather within 1--2 FP32 ULPs on SM90
    (identical FP8 WGMMA accumulation and exact ``cand_pos``; tiny rounding
    differences come only from the FP32 head-reduction order).
  - ``r2_fp8_paged_mqa_logits``: stacks 4 (or 2) 32-entry ``compress_ratio=2``
    pages into ``BLOCK_N = 128`` (or ``64``) tiles, replacing non-WGMMA
    ``ds_index.fp8_index`` on SM90 where ``deep_gemm`` rejects ``block_kv=32``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from lmdeploy.pytorch.backends.cuda.v4_compressor import _get_v4_packed_index_cache_views
from lmdeploy.pytorch.kernels.cuda.utils import get_device_props


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    """Return half-open ``[start, end)`` byte span touched by a tensor."""
    start = t.data_ptr()
    if t.numel() == 0:
        return start, start
    max_off = sum((s - 1) * st for s, st in zip(t.shape, t.stride()) if s > 1 and st > 0)
    min_off = sum((s - 1) * st for s, st in zip(t.shape, t.stride()) if s > 1 and st < 0)
    esize = t.element_size()
    return start + min_off * esize, start + (max_off + 1) * esize


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return whether two tensors overlap in memory (pure Python, zero
    sync)."""
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a_lo, a_hi = _tensor_byte_span(a)
    b_lo, b_hi = _tensor_byte_span(b)
    return a_lo < b_hi and b_lo < a_hi


def sm90_wgmma_mqa_supported(device: torch.device | int,
                             head_dim: int = 128,
                             num_heads: int = 32) -> bool:
    """Return whether the Hopper FP8 WGMMA transposed MQA kernels apply."""
    if head_dim != 128 or num_heads not in (32, 64):
        return False
    if isinstance(device, torch.device):
        if device.type != 'cuda':
            return False
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    else:
        dev_idx = device
    return get_device_props(dev_idx)['compute_capability'][0] >= 9


@triton.jit(do_not_specialize=[
    'num_cand_blocks',
    'max_pages',
    'num_pages',
    'effective_max_k',
    'stride_q_t',
    'stride_qw_t',
    'stride_pt_t',
    'stride_cb_t',
    'stride_os_t',
    'stride_op_t',
])
def _candidate_fp8_paged_mqa_logits_kernel(
    q_ptr,          # [T, H, 128] float8_e4m3fn
    qw_ptr,         # [T, H] float32 (q_scale * weights)
    k_ptr,          # [num_pages, EPB, 128] float8_e4m3fn
    ks_ptr,         # [num_pages, EPB] float32
    pt_ptr,         # [T, max_pages] int32
    cb_ptr,         # [T, K_b] int32 (-1 = invalid)
    cl_ptr,         # [T] int32
    out_s_ptr,      # [T, K_b * CAND_B] float32
    out_p_ptr,      # [T, K_b * CAND_B] int32
    stride_q_t,
    stride_q_h: tl.constexpr,
    stride_qw_t,
    stride_k_p: tl.constexpr,
    stride_k_e: tl.constexpr,
    stride_ks_p: tl.constexpr,
    stride_pt_t,
    stride_cb_t,
    stride_os_t,
    stride_op_t,
    num_cand_blocks,
    max_pages,
    num_pages,
    effective_max_k,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAND_B: tl.constexpr,
    CB_PER_TILE: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    BLOCKS_PER_PAGE: tl.constexpr,
):
    """Score only level-1 candidate blocks via transposed ``K[N, D] @ Q^T``."""
    row = tl.program_id(0).to(tl.int64)
    cta_tile = tl.program_id(1)
    BLOCK_N: tl.constexpr = CB_PER_TILE * CAND_B

    cl = tl.load(cl_ptr + row).to(tl.int32)
    cl = tl.minimum(tl.maximum(cl, 0), effective_max_k)

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_sub = tl.arange(0, CAND_B)
    offs_cb = tl.arange(0, CB_PER_TILE)

    q_t = tl.load(q_ptr + row * stride_q_t + offs_h[None, :] * stride_q_h + offs_d[:, None])
    qw = tl.load(qw_ptr + row * stride_qw_t + offs_h).to(tl.float32)

    base_tile = cta_tile * TILES_PER_CTA
    for step in tl.static_range(TILES_PER_CTA):
        cb_idx = (base_tile + step) * CB_PER_TILE + offs_cb
        cb_in = cb_idx < num_cand_blocks
        blk = tl.load(cb_ptr + row * stride_cb_t + cb_idx, mask=cb_in, other=-1).to(tl.int32)

        blk_valid = cb_in & (blk >= 0) & (blk * CAND_B < cl)
        page_id = tl.where(blk_valid, blk // BLOCKS_PER_PAGE, 0)
        page_ok = blk_valid & (page_id < max_pages)
        safe_pid = tl.where(page_ok, page_id, 0)
        phys_raw = tl.load(pt_ptr + row * stride_pt_t + safe_pid, mask=page_ok, other=-1).to(tl.int32)
        phys_ok = page_ok & (phys_raw >= 0) & (phys_raw < num_pages)
        phys = tl.where(phys_ok, phys_raw, 0).to(tl.int64)
        page_off = tl.where(phys_ok, (blk % BLOCKS_PER_PAGE) * CAND_B, 0)

        pos = tl.reshape(blk[:, None] * CAND_B + offs_sub[None, :], (BLOCK_N, ))
        valid = tl.reshape(phys_ok[:, None] & (blk[:, None] * CAND_B + offs_sub[None, :] < cl), (BLOCK_N, ))
        out_col = tl.reshape(cb_idx[:, None] * CAND_B + offs_sub[None, :], (BLOCK_N, ))
        out_mask = tl.reshape(tl.broadcast_to(cb_in[:, None], (CB_PER_TILE, CAND_B)), (BLOCK_N, ))

        if tl.sum(valid.to(tl.int32)) == 0:
            tl.store(out_s_ptr + row * stride_os_t + out_col,
                     tl.full((BLOCK_N, ), float('-inf'), tl.float32), mask=out_mask)
            tl.store(out_p_ptr + row * stride_op_t + out_col,
                     tl.full((BLOCK_N, ), -1, tl.int32), mask=out_mask)
        else:
            phys_n = tl.reshape(tl.broadcast_to(phys[:, None], (CB_PER_TILE, CAND_B)), (BLOCK_N, ))
            eoff_n = tl.reshape(page_off[:, None] + offs_sub[None, :], (BLOCK_N, ))
            k_mat = tl.load(
                k_ptr + phys_n[:, None] * stride_k_p + eoff_n[:, None] * stride_k_e + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            ks = tl.load(ks_ptr + phys_n * stride_ks_p + eoff_n, mask=valid, other=0.0).to(tl.float32)
            logits = tl.dot(k_mat, q_t, out_dtype=tl.float32)
            logits = tl.maximum(logits, 0.0) * qw[None, :]
            s = tl.sum(logits, axis=1) * ks
            tl.store(out_s_ptr + row * stride_os_t + out_col, tl.where(valid, s, float('-inf')), mask=out_mask)
            tl.store(out_p_ptr + row * stride_op_t + out_col, tl.where(valid, pos, -1).to(tl.int32), mask=out_mask)


@triton.jit(do_not_specialize=[
    'max_pages',
    'num_pages',
    'effective_max_k',
    'stride_q_t',
    'stride_qw_t',
    'stride_pt_t',
    'stride_o_t',
])
def _r2_fp8_paged_mqa_logits_grid_kernel(
    q_ptr,          # [T, H, 128] float8_e4m3fn
    qw_ptr,         # [T, H] float32
    k_ptr,          # [num_pages, EPB, 128] float8_e4m3fn
    ks_ptr,         # [num_pages, EPB] float32
    pt_ptr,         # [T, max_pages] int32
    cl_ptr,         # [T] int32
    out_ptr,        # [T, max_k_seqlen] float32
    stride_q_t,
    stride_q_h: tl.constexpr,
    stride_qw_t,
    stride_k_p: tl.constexpr,
    stride_k_e: tl.constexpr,
    stride_ks_p: tl.constexpr,
    stride_pt_t,
    stride_o_t,
    max_pages,
    num_pages,
    effective_max_k,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPB: tl.constexpr,
    PAGES_PER_TILE: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
):
    """Stacked-page FP8 MQA logits (grid-tiled along N, optimal for decode)."""
    row = tl.program_id(0).to(tl.int64)
    cta_tile = tl.program_id(1)
    BLOCK_N: tl.constexpr = PAGES_PER_TILE * EPB

    cl = tl.load(cl_ptr + row).to(tl.int32)
    cl = tl.minimum(tl.maximum(cl, 0), effective_max_k)
    base_tile = cta_tile * TILES_PER_CTA
    if base_tile * BLOCK_N >= cl:
        return

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_p = tl.arange(0, PAGES_PER_TILE)
    offs_e = tl.arange(0, EPB)

    q_t = tl.load(q_ptr + row * stride_q_t + offs_h[None, :] * stride_q_h + offs_d[:, None])
    qw = tl.load(qw_ptr + row * stride_qw_t + offs_h).to(tl.float32)

    for step in tl.static_range(TILES_PER_CTA):
        tile = base_tile + step
        if tile * BLOCK_N < cl:
            pids = tile * PAGES_PER_TILE + offs_p
            p_valid = (pids < max_pages) & (pids * EPB < cl)
            safe_pids = tl.where(p_valid, pids, 0)
            phys_raw = tl.load(pt_ptr + row * stride_pt_t + safe_pids, mask=p_valid, other=-1).to(tl.int32)
            phys_ok = p_valid & (phys_raw >= 0) & (phys_raw < num_pages)
            phys = tl.where(phys_ok, phys_raw, 0).to(tl.int64)

            pos = tl.reshape(pids[:, None] * EPB + offs_e[None, :], (BLOCK_N, ))
            in_range = pos < cl
            valid = tl.reshape(phys_ok[:, None] & (pids[:, None] * EPB + offs_e[None, :] < cl), (BLOCK_N, ))
            phys_n = tl.reshape(tl.broadcast_to(phys[:, None], (PAGES_PER_TILE, EPB)), (BLOCK_N, ))
            eoff_n = tl.reshape(tl.broadcast_to(offs_e[None, :], (PAGES_PER_TILE, EPB)), (BLOCK_N, ))

            k_mat = tl.load(
                k_ptr + phys_n[:, None] * stride_k_p + eoff_n[:, None] * stride_k_e + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            ks = tl.load(ks_ptr + phys_n * stride_ks_p + eoff_n, mask=valid, other=0.0).to(tl.float32)
            logits = tl.dot(k_mat, q_t, out_dtype=tl.float32)
            logits = tl.maximum(logits, 0.0) * qw[None, :]
            s = tl.sum(logits, axis=1) * ks
            tl.store(out_ptr + row * stride_o_t + pos, tl.where(valid, s, float('-inf')), mask=in_range)


@triton.jit(do_not_specialize=[
    'max_pages',
    'num_pages',
    'effective_max_k',
    'stride_q_t',
    'stride_qw_t',
    'stride_pt_t',
    'stride_o_t',
])
def _r2_fp8_paged_mqa_logits_split_kernel(
    q_ptr,          # [T, H, 128] float8_e4m3fn
    qw_ptr,         # [T, H] float32
    k_ptr,          # [num_pages, EPB, 128] float8_e4m3fn
    ks_ptr,         # [num_pages, EPB] float32
    pt_ptr,         # [T, max_pages] int32
    cl_ptr,         # [T] int32
    out_ptr,        # [T, max_k_seqlen] float32
    stride_q_t,
    stride_q_h: tl.constexpr,
    stride_qw_t,
    stride_k_p: tl.constexpr,
    stride_k_e: tl.constexpr,
    stride_ks_p: tl.constexpr,
    stride_pt_t,
    stride_o_t,
    max_pages,
    num_pages,
    effective_max_k,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPB: tl.constexpr,
    PAGES_PER_TILE: tl.constexpr,
):
    """Stacked-page FP8 MQA logits (dynamic split-N, optimal for prefill)."""
    row = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1)
    num_splits = tl.num_programs(1)
    BLOCK_N: tl.constexpr = PAGES_PER_TILE * EPB

    cl = tl.load(cl_ptr + row).to(tl.int32)
    cl = tl.minimum(tl.maximum(cl, 0), effective_max_k)
    n_tiles = tl.cdiv(cl, BLOCK_N)
    if split_id >= n_tiles:
        return

    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    offs_p = tl.arange(0, PAGES_PER_TILE)
    offs_e = tl.arange(0, EPB)

    q_t = tl.load(q_ptr + row * stride_q_t + offs_h[None, :] * stride_q_h + offs_d[:, None])
    qw = tl.load(qw_ptr + row * stride_qw_t + offs_h).to(tl.float32)

    for tile in tl.range(split_id, n_tiles, num_splits, num_stages=2):
        pids = tile * PAGES_PER_TILE + offs_p
        p_valid = (pids < max_pages) & (pids * EPB < cl)
        safe_pids = tl.where(p_valid, pids, 0)
        phys_raw = tl.load(pt_ptr + row * stride_pt_t + safe_pids, mask=p_valid, other=-1).to(tl.int32)
        phys_ok = p_valid & (phys_raw >= 0) & (phys_raw < num_pages)
        phys = tl.where(phys_ok, phys_raw, 0).to(tl.int64)

        pos = tl.reshape(pids[:, None] * EPB + offs_e[None, :], (BLOCK_N, ))
        in_range = pos < cl
        valid = tl.reshape(phys_ok[:, None] & (pids[:, None] * EPB + offs_e[None, :] < cl), (BLOCK_N, ))
        phys_n = tl.reshape(tl.broadcast_to(phys[:, None], (PAGES_PER_TILE, EPB)), (BLOCK_N, ))
        eoff_n = tl.reshape(tl.broadcast_to(offs_e[None, :], (PAGES_PER_TILE, EPB)), (BLOCK_N, ))

        k_mat = tl.load(
            k_ptr + phys_n[:, None] * stride_k_p + eoff_n[:, None] * stride_k_e + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        ks = tl.load(ks_ptr + phys_n * stride_ks_p + eoff_n, mask=valid, other=0.0).to(tl.float32)
        logits = tl.dot(k_mat, q_t, out_dtype=tl.float32)
        logits = tl.maximum(logits, 0.0) * qw[None, :]
        s = tl.sum(logits, axis=1) * ks
        tl.store(out_ptr + row * stride_o_t + pos, tl.where(valid, s, float('-inf')), mask=in_range)


def candidate_fp8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    q_scale_w: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    candidate_blocks: torch.Tensor,
    compress_lens: torch.Tensor,
    candidate_block_size: int = 8,
    *,
    is_decoding: bool = False,
    max_k_seqlen: int | None = None,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score only ``candidate_blocks`` from packed 132 B FP8 index-K cache.

    Args:
        q_fp8: ``[T, H, 128]`` ``float8_e4m3fn`` queries (``H in (32, 64)``).
        q_scale_w: ``[T, H]`` ``float32`` (``q_scale * weights``).
        index_k_cache: ``[num_pages, epb, 1, 132]`` packed ``uint8`` cache.
        page_table: ``[T, max_pages]`` ``int32`` logical-to-physical mapping.
        candidate_blocks: ``[T, K_b]`` ``int32`` candidate block IDs (``-1`` = invalid).
        compress_lens: ``[T]`` ``int32`` visible compressed entries per row.
        candidate_block_size: Entries per candidate block (must divide ``epb`` and 128).
        is_decoding: Selects ``tiles_per_cta=1`` (decode) vs ``2`` (long prefill).
        max_k_seqlen: Optional upper bound clamped against ``compress_lens``.
        out: Optional preallocated ``(out_scores, out_pos)`` tuple of shapes
            ``[T, K_b * candidate_block_size]`` (``float32`` and ``int32``,
            last-dim stride 1).

    Returns:
        ``(cand_scores, cand_pos)`` of shape ``[T, K_b * candidate_block_size]``,
        ``float32`` and ``int32`` (invalid / out-of-range entries set to ``-inf`` / ``-1``).
    """
    if q_fp8.ndim != 3:
        raise ValueError(f'candidate_fp8_paged_mqa_logits expects 3D q_fp8 [T, H, 128], got {tuple(q_fp8.shape)}.')
    total_tokens, num_heads, head_dim = q_fp8.shape
    device = q_fp8.device

    if head_dim != 128 or num_heads not in (32, 64):
        raise ValueError(f'candidate_fp8_paged_mqa_logits requires H in (32, 64) and D=128, got ({num_heads}, '
                         f'{head_dim}).')
    if q_scale_w.ndim != 2 or q_scale_w.shape != (total_tokens, num_heads):
        raise ValueError(f'q_scale_w shape {tuple(q_scale_w.shape)} != ({total_tokens}, {num_heads}).')
    if index_k_cache.ndim != 4 or index_k_cache.dtype != torch.uint8 or index_k_cache.size(-1) != head_dim + 4:
        raise ValueError(f'index_k_cache must be 4D uint8 [..., {head_dim + 4}], got {index_k_cache.dtype} '
                         f'{tuple(index_k_cache.shape)}.')
    if page_table.ndim != 2 or page_table.size(0) != total_tokens:
        raise ValueError(f'page_table must be 2D with {total_tokens} rows, got {tuple(page_table.shape)}.')
    if candidate_blocks.ndim != 2 or candidate_blocks.size(0) != total_tokens:
        raise ValueError(f'candidate_blocks must be 2D with {total_tokens} rows, got {tuple(candidate_blocks.shape)}.')
    if compress_lens.ndim != 1 or compress_lens.size(0) != total_tokens:
        raise ValueError(f'compress_lens must be 1D with {total_tokens} elements, got {tuple(compress_lens.shape)}.')
    if (q_scale_w.device != device or index_k_cache.device != device or page_table.device != device
            or candidate_blocks.device != device or compress_lens.device != device):
        raise ValueError(f'All inputs to candidate_fp8_paged_mqa_logits must be on device {device}.')

    num_cand_blocks = candidate_blocks.size(1)
    cand_width = num_cand_blocks * candidate_block_size
    epb = index_k_cache.size(1)
    if candidate_block_size <= 0 or epb % candidate_block_size != 0 or 128 % candidate_block_size != 0:
        raise ValueError(f'candidate_block_size={candidate_block_size} must divide epb={epb} and 128.')

    if out is not None:
        if not isinstance(out, tuple) or len(out) != 2:
            raise ValueError('candidate_fp8_paged_mqa_logits expects out=(out_scores, out_pos) tuple.')
        out_s, out_p = out
        if out_s.ndim != 2 or out_s.shape != (total_tokens, cand_width):
            raise ValueError(
                f'out_scores shape {tuple(out_s.shape)} != ({total_tokens}, {cand_width}).'
            )
        if out_s.dtype != torch.float32:
            raise ValueError(f'out_scores must be float32, got {out_s.dtype}.')
        if out_s.device != device:
            raise ValueError(f'out_scores device {out_s.device} != q_fp8 device {device}.')
        if out_s.stride(-1) != 1:
            raise ValueError(f'out_scores must have stride(-1) == 1, got {out_s.stride(-1)}.')
        if total_tokens > 1 and out_s.stride(0) < cand_width:
            raise ValueError(f'out_scores row stride {out_s.stride(0)} < width {cand_width} (overlapping rows).')
        if out_p.ndim != 2 or out_p.shape != (total_tokens, cand_width):
            raise ValueError(
                f'out_pos shape {tuple(out_p.shape)} != ({total_tokens}, {cand_width}).'
            )
        if out_p.dtype != torch.int32:
            raise ValueError(f'out_pos must be int32, got {out_p.dtype}.')
        if out_p.device != device:
            raise ValueError(f'out_pos device {out_p.device} != q_fp8 device {device}.')
        if out_p.stride(-1) != 1:
            raise ValueError(f'out_pos must have stride(-1) == 1, got {out_p.stride(-1)}.')
        if total_tokens > 1 and out_p.stride(0) < cand_width:
            raise ValueError(f'out_pos row stride {out_p.stride(0)} < width {cand_width} (overlapping rows).')
        if _tensors_overlap(out_s, out_p):
            raise ValueError('out_scores and out_pos must not overlap in memory.')
        for inp_name, inp in (
            ('q_fp8', q_fp8),
            ('q_scale_w', q_scale_w),
            ('index_k_cache', index_k_cache),
            ('page_table', page_table),
            ('candidate_blocks', candidate_blocks),
            ('compress_lens', compress_lens),
        ):
            if _tensors_overlap(out_s, inp) or _tensors_overlap(out_p, inp):
                raise ValueError(f'out buffers must not alias input {inp_name}.')
    else:
        out_s = out_p = None

    if total_tokens == 0 or num_cand_blocks == 0:
        if out_s is not None and out_p is not None:
            return out_s, out_p
        return (
            torch.empty((total_tokens, cand_width), dtype=torch.float32, device=device),
            torch.empty((total_tokens, cand_width), dtype=torch.int32, device=device),
        )

    max_pages = page_table.size(1)
    num_pages = index_k_cache.size(0)
    effective_max_k = max_pages * epb
    if max_k_seqlen is not None:
        effective_max_k = min(effective_max_k, max(max_k_seqlen, 0))
    if effective_max_k == 0 or num_pages == 0:
        if out_s is not None and out_p is not None:
            out_s.fill_(float('-inf'))
            out_p.fill_(-1)
            return out_s, out_p
        return (
            torch.full((total_tokens, cand_width), float('-inf'), dtype=torch.float32, device=device),
            torch.full((total_tokens, cand_width), -1, dtype=torch.int32, device=device),
        )

    if q_fp8.stride(-1) != 1:
        q_fp8 = q_fp8.contiguous()
    if q_scale_w.stride(-1) != 1:
        q_scale_w = q_scale_w.contiguous()
    if page_table.stride(-1) != 1:
        page_table = page_table.contiguous()
    if candidate_blocks.stride(-1) != 1:
        candidate_blocks = candidate_blocks.contiguous()
    if not compress_lens.is_contiguous():
        compress_lens = compress_lens.contiguous()

    k_vals, k_scales = _get_v4_packed_index_cache_views(index_k_cache, head_dim)
    k_scales_2d = k_scales.squeeze(-1)

    if out_s is None or out_p is None:
        out_s = torch.empty((total_tokens, cand_width), dtype=torch.float32, device=device)
        out_p = torch.empty((total_tokens, cand_width), dtype=torch.int32, device=device)

    cb_per_tile = 128 // candidate_block_size  # 16 for candidate_block_size=8 -> BLOCK_N=128
    total_tiles = triton.cdiv(num_cand_blocks, cb_per_tile)
    tiles_per_cta = 2 if (not is_decoding and total_tokens >= 1024 and total_tiles >= 32) else 1
    grid = (total_tokens, triton.cdiv(total_tiles, tiles_per_cta))

    _candidate_fp8_paged_mqa_logits_kernel[grid](
        q_fp8,
        q_scale_w,
        k_vals,
        k_scales_2d,
        page_table,
        candidate_blocks,
        compress_lens,
        out_s,
        out_p,
        q_fp8.stride(0),
        q_fp8.stride(1),
        q_scale_w.stride(0),
        k_vals.stride(0),
        k_vals.stride(1),
        k_scales_2d.stride(0),
        page_table.stride(0),
        candidate_blocks.stride(0),
        out_s.stride(0),
        out_p.stride(0),
        num_cand_blocks,
        max_pages,
        num_pages,
        effective_max_k,
        BLOCK_H=num_heads,
        BLOCK_D=head_dim,
        CAND_B=candidate_block_size,
        CB_PER_TILE=cb_per_tile,
        TILES_PER_CTA=tiles_per_cta,
        BLOCKS_PER_PAGE=epb // candidate_block_size,
        num_warps=4,
        num_stages=2,
    )
    return out_s, out_p


def r2_fp8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    q_scale_w: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    compress_lens: torch.Tensor,
    max_k_seqlen: int,
    *,
    is_decoding: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute paged FP8 MQA logits for ``entries_per_block=32`` (``r=2``).

    Stacks 4 pages (``BLOCK_N=128``; 2 pages for tiny decode ``T <= 2`` and
    ``max_k_seqlen <= 32768``) and evaluates transposed ``K @ Q^T`` via Hopper
    FP8 WGMMA. Entries ``>= min(compress_lens, max_k_seqlen)`` are left
    untouched (matching ``deep_gemm(..., clean_logits=False)``).

    Args:
        q_fp8: ``[T, H, 128]`` ``float8_e4m3fn`` queries (``H in (32, 64)``).
        q_scale_w: ``[T, H]`` ``float32`` (``q_scale * weights``).
        index_k_cache: ``[num_pages, 32, 1, 132]`` packed ``uint8`` cache.
        page_table: ``[T, max_pages]`` ``int32`` logical-to-physical mapping.
        compress_lens: ``[T]`` ``int32`` visible compressed entries per row.
        max_k_seqlen: Output score width.
        is_decoding: Selects grid-tiled decode kernel vs split-N prefill kernel.
        out: Optional preallocated ``[T, max_k_seqlen]`` ``float32`` output.

    Returns:
        ``[T, max_k_seqlen]`` ``float32`` logits tensor.
    """
    if q_fp8.ndim != 3:
        raise ValueError(f'r2_fp8_paged_mqa_logits expects 3D q_fp8 [T, H, 128], got {tuple(q_fp8.shape)}.')
    total_tokens, num_heads, head_dim = q_fp8.shape
    device = q_fp8.device
    if head_dim != 128 or num_heads not in (32, 64):
        raise ValueError(f'r2_fp8_paged_mqa_logits requires H in (32, 64) and D=128, got ({num_heads}, {head_dim}).')
    if index_k_cache.ndim != 4 or index_k_cache.dtype != torch.uint8 or index_k_cache.size(-1) != head_dim + 4:
        raise ValueError(f'index_k_cache must be 4D uint8 [..., {head_dim + 4}], got {index_k_cache.dtype} '
                         f'{tuple(index_k_cache.shape)}.')
    epb = index_k_cache.size(1)
    if epb != 32:
        raise ValueError(f'r2_fp8_paged_mqa_logits requires entries_per_block=32, got {epb}.')
    if q_scale_w.ndim != 2 or q_scale_w.shape != (total_tokens, num_heads):
        raise ValueError(f'q_scale_w shape {tuple(q_scale_w.shape)} != ({total_tokens}, {num_heads}).')
    if page_table.ndim != 2 or page_table.size(0) != total_tokens:
        raise ValueError(f'page_table must be 2D with {total_tokens} rows, got {tuple(page_table.shape)}.')
    if compress_lens.ndim != 1 or compress_lens.size(0) != total_tokens:
        raise ValueError(f'compress_lens must be 1D with {total_tokens} elements, got {tuple(compress_lens.shape)}.')
    if (q_scale_w.device != device or index_k_cache.device != device or page_table.device != device
            or compress_lens.device != device):
        raise ValueError(f'All inputs to r2_fp8_paged_mqa_logits must be on device {device}.')

    expected_w = max(max_k_seqlen, 0)
    if out is None:
        out = torch.empty((total_tokens, expected_w), dtype=torch.float32, device=device)
    else:
        if out.ndim != 2 or out.shape != (total_tokens, expected_w):
            raise ValueError(
                f'r2_fp8_paged_mqa_logits expected out shape ({total_tokens}, {expected_w}), '
                f'got {tuple(out.shape)}.'
            )
        if out.dtype != torch.float32:
            raise ValueError(f'r2_fp8_paged_mqa_logits requires float32 out, got {out.dtype}.')
        if out.device != device:
            raise ValueError(f'out device {out.device} != q_fp8 device {device}.')
        if out.stride(-1) != 1:
            raise ValueError(f'r2_fp8_paged_mqa_logits requires out.stride(-1) == 1, got {out.stride(-1)}.')
        if total_tokens > 1 and out.stride(0) < expected_w:
            raise ValueError(
                f'r2_fp8_paged_mqa_logits out row stride {out.stride(0)} < width {expected_w} (overlapping rows).'
            )
        for inp_name, inp in (
            ('q_fp8', q_fp8),
            ('q_scale_w', q_scale_w),
            ('index_k_cache', index_k_cache),
            ('page_table', page_table),
            ('compress_lens', compress_lens),
        ):
            if _tensors_overlap(out, inp):
                raise ValueError(f'r2_fp8_paged_mqa_logits out must not alias input {inp_name}.')
    max_pages = page_table.size(1)
    num_pages = index_k_cache.size(0)
    effective_max_k = min(max(max_k_seqlen, 0), max_pages * epb)
    if total_tokens == 0 or effective_max_k == 0:
        return out
    if num_pages == 0:
        cl_clamped = compress_lens.clamp(min=0, max=effective_max_k).unsqueeze(1)
        pos_row = torch.arange(effective_max_k, device=device, dtype=cl_clamped.dtype).unsqueeze(0)
        out[:, :effective_max_k].masked_fill_(pos_row < cl_clamped, float('-inf'))
        return out

    if q_fp8.stride(-1) != 1:
        q_fp8 = q_fp8.contiguous()
    if q_scale_w.stride(-1) != 1:
        q_scale_w = q_scale_w.contiguous()
    if page_table.stride(-1) != 1:
        page_table = page_table.contiguous()
    if not compress_lens.is_contiguous():
        compress_lens = compress_lens.contiguous()

    k_vals, k_scales = _get_v4_packed_index_cache_views(index_k_cache, head_dim)
    k_scales_2d = k_scales.squeeze(-1)

    if is_decoding:
        pages_per_tile = 2 if (total_tokens <= 2 and effective_max_k <= 32768) else 4
        total_tiles = triton.cdiv(effective_max_k, pages_per_tile * epb)
        tiles_per_cta = 2 if (pages_per_tile == 4 and total_tokens * total_tiles >= 2048 and total_tiles >= 64) else 1
        grid = (total_tokens, triton.cdiv(total_tiles, tiles_per_cta))
        _r2_fp8_paged_mqa_logits_grid_kernel[grid](
            q_fp8,
            q_scale_w,
            k_vals,
            k_scales_2d,
            page_table,
            compress_lens,
            out,
            q_fp8.stride(0),
            q_fp8.stride(1),
            q_scale_w.stride(0),
            k_vals.stride(0),
            k_vals.stride(1),
            k_scales_2d.stride(0),
            page_table.stride(0),
            out.stride(0),
            max_pages,
            num_pages,
            effective_max_k,
            BLOCK_H=num_heads,
            BLOCK_D=head_dim,
            EPB=epb,
            PAGES_PER_TILE=pages_per_tile,
            TILES_PER_CTA=tiles_per_cta,
            num_warps=4,
            num_stages=2,
        )
    else:
        pages_per_tile = 4
        total_tiles = triton.cdiv(effective_max_k, pages_per_tile * epb)
        dev_idx = q_fp8.device.index if q_fp8.device.index is not None else 0
        target_ctas = get_device_props(dev_idx)['multi_processor_count'] * 4
        splits = max(1, min(total_tiles, target_ctas // max(total_tokens, 1)))
        _r2_fp8_paged_mqa_logits_split_kernel[(total_tokens, splits)](
            q_fp8,
            q_scale_w,
            k_vals,
            k_scales_2d,
            page_table,
            compress_lens,
            out,
            q_fp8.stride(0),
            q_fp8.stride(1),
            q_scale_w.stride(0),
            k_vals.stride(0),
            k_vals.stride(1),
            k_scales_2d.stride(0),
            page_table.stride(0),
            out.stride(0),
            max_pages,
            num_pages,
            effective_max_k,
            BLOCK_H=num_heads,
            BLOCK_D=head_dim,
            EPB=epb,
            PAGES_PER_TILE=pages_per_tile,
            num_warps=4,
        )
    return out
