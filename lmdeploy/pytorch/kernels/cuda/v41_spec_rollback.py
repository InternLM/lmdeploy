# Copyright (c) OpenMMLab. All rights reserved.
"""Zero-sync, CUDA-graph-safe checkpoint and speculative rollback kernels for
DeepSeek-V4.1.

Covers all three stateful per-sequence caches mutated during speculative
target verification (and prefill checkpoint snapshots):
  1. ``v41_window_kv_fp8``: ``[L, S, ring_cap, 584]`` (or single-layer ``[S, ring_cap, 584]``)
     split-layout ring buffer ``[ring_cap * 576 payload | ring_cap * 8 scales]``.
     Both partitions and wrap-around across ``ring_cap`` are snapshotted before
     ``pack_window_tokens_fp8`` and selectively restored for rejected suffix
     offsets ``k >= accepted_lengths[b]``.
  2. ``v41_compress_state_r2``: ``[L_r2, S, 2, 2, D]`` (or ``[S, 2, 2, D]``)
     FP32 ratio-2 compressor pair state. Reconstructed bit-identically at
     ``start_pos[b] + accepted_lengths[b]`` from pre-verify state and captured
     per-token ``(kv, score)``.
  3. ``v41_engram_history``: ``[1, S, hist_w]`` (or ``[S, hist_w]``) trailing
     compressed token IDs. Reconstructed bit-identically at
     ``start_pos[b] + accepted_lengths[b]`` matching ``engram.py``.

Paged ``main_kv`` and ``index_k`` blocks require no rollback because subsequent
steps overwrite positions at ``start_pos + accepted_lengths``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from lmdeploy.pytorch.consts import V41_PACKED_TOKEN_DIM as _V41_RECORD_BYTES
from lmdeploy.pytorch.consts import V41_PAYLOAD_BYTES as _V41_PAYLOAD_BYTES
from lmdeploy.pytorch.consts import V41_SCALE_BYTES as _V41_SCALES_BYTES

_V41_PAYLOAD_I32 = _V41_PAYLOAD_BYTES // 4  # 144
_V41_SCALES_I32 = _V41_SCALES_BYTES // 4    # 2


def _split_window_views_i32(window_state_fp8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    """Return ``(payload_i32 [L, S, R, 144], scales_i32 [L, S, R, 2], L, S,
    R)``."""
    w = window_state_fp8
    if w.dim() == 3:
        w = w.unsqueeze(0)
    elif w.dim() != 4:
        raise ValueError(
            f'window_state_fp8 must be 3D [S, R, 584] or 4D [L, S, R, 584], got {tuple(window_state_fp8.shape)}.'
        )
    num_layers, num_slots, ring_cap, rec_bytes = w.shape
    if rec_bytes != _V41_RECORD_BYTES:
        raise ValueError(f'Expected record width {_V41_RECORD_BYTES}, got {rec_bytes}.')
    if w.dtype == torch.float8_e4m3fn:
        u8 = w.view(torch.uint8)
    elif w.dtype == torch.uint8:
        u8 = w
    else:
        raise TypeError(f'window_state_fp8 must be float8_e4m3fn or uint8, got {w.dtype}.')
    if u8.stride(3) != 1 or (ring_cap > 1 and u8.stride(2) != _V41_RECORD_BYTES):
        raise ValueError(
            'window_state_fp8 inner (ring_cap, 584) dimensions must be contiguous to address '
            'split [R*576 | R*8] partitions.'
        )
    s0 = 0 if num_layers <= 1 else u8.stride(0)
    s1 = 0 if num_slots <= 1 else u8.stride(1)
    if s0 % 4 != 0 or s1 % 4 != 0 or u8.storage_offset() % 4 != 0 or (u8.data_ptr() & 3) != 0:
        raise ValueError(
            'window_state_fp8 outer strides and storage offset must be 4-byte aligned for int32 views.'
        )

    # Preserve arbitrary 4-byte-aligned outer (L, S) strides (e.g. PackedStateCacheLayout
    # permuted [L, S, R, 584] views) while addressing contiguous inner [R*576 | R*8] partitions.
    flat_u8 = u8.as_strided(
        (num_layers, num_slots, ring_cap * _V41_RECORD_BYTES),
        (s0, s1, 1),
        u8.storage_offset(),
    )
    flat_i32 = flat_u8.view(torch.int32)
    payload_i32 = flat_i32[:, :, :ring_cap * _V41_PAYLOAD_I32].view(
        num_layers, num_slots, ring_cap, _V41_PAYLOAD_I32)
    scales_i32 = flat_i32[:, :, ring_cap * _V41_PAYLOAD_I32:].view(
        num_layers, num_slots, ring_cap, _V41_SCALES_I32)
    return payload_i32, scales_i32, num_layers, num_slots, ring_cap


@triton.jit(do_not_specialize=[
    'stride_p_l', 'stride_p_s', 'stride_p_r',
    'stride_c_l', 'stride_c_s', 'stride_c_r',
    'stride_sp_l', 'stride_sp_b', 'stride_sp_k',
    'stride_sc_l', 'stride_sc_b', 'stride_sc_k',
])
def _snapshot_window_slots_fp8_kernel(
    payload_ptr,
    scales_ptr,
    snap_p_ptr,
    snap_c_ptr,
    slot_ptr,
    start_pos_ptr,
    q_seqlens_ptr,
    stride_p_l: tl.int64,
    stride_p_s: tl.int64,
    stride_p_r: tl.int64,
    stride_c_l: tl.int64,
    stride_c_s: tl.int64,
    stride_c_r: tl.int64,
    stride_sp_l: tl.int64,
    stride_sp_b: tl.int64,
    stride_sp_k: tl.int64,
    stride_sc_l: tl.int64,
    stride_sc_b: tl.int64,
    stride_sc_k: tl.int64,
    RING_CAP: tl.constexpr,
    HAS_Q_SEQLENS: tl.constexpr,
    PAYLOAD_I32: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Triton kernel snapshotting FP8 SWA ring entries before speculative
    verify."""
    b = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    layer = tl.program_id(2).to(tl.int64)

    sid = tl.load(slot_ptr + b).to(tl.int64)
    if sid < 0:
        return
    if HAS_Q_SEQLENS:
        ql = tl.load(q_seqlens_ptr + b).to(tl.int64)
        if k >= ql:
            return

    sp = tl.load(start_pos_ptr + b).to(tl.int64)
    r = (sp + k) % RING_CAP

    offs = tl.arange(0, BLOCK_P)
    mask = offs < PAYLOAD_I32
    src_p = payload_ptr + layer * stride_p_l + sid * stride_p_s + r * stride_p_r + offs
    dst_p = snap_p_ptr + layer * stride_sp_l + b * stride_sp_b + k * stride_sp_k + offs
    tl.store(dst_p, tl.load(src_p, mask=mask, other=0), mask=mask)

    src_c = scales_ptr + layer * stride_c_l + sid * stride_c_s + r * stride_c_r
    dst_c = snap_c_ptr + layer * stride_sc_l + b * stride_sc_b + k * stride_sc_k
    tl.store(dst_c, tl.load(src_c))
    tl.store(dst_c + 1, tl.load(src_c + 1))


@triton.jit(do_not_specialize=[
    'stride_p_l', 'stride_p_s', 'stride_p_r',
    'stride_c_l', 'stride_c_s', 'stride_c_r',
    'stride_sp_l', 'stride_sp_b', 'stride_sp_k',
    'stride_sc_l', 'stride_sc_b', 'stride_sc_k',
])
def _restore_window_slots_fp8_kernel(
    payload_ptr,
    scales_ptr,
    snap_p_ptr,
    snap_c_ptr,
    slot_ptr,
    start_pos_ptr,
    accepted_ptr,
    q_seqlens_ptr,
    stride_p_l: tl.int64,
    stride_p_s: tl.int64,
    stride_p_r: tl.int64,
    stride_c_l: tl.int64,
    stride_c_s: tl.int64,
    stride_c_r: tl.int64,
    stride_sp_l: tl.int64,
    stride_sp_b: tl.int64,
    stride_sp_k: tl.int64,
    stride_sc_l: tl.int64,
    stride_sc_b: tl.int64,
    stride_sc_k: tl.int64,
    RING_CAP: tl.constexpr,
    HAS_Q_SEQLENS: tl.constexpr,
    PAYLOAD_I32: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Triton kernel restoring rejected FP8 SWA ring entries after verify."""
    b = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    layer = tl.program_id(2).to(tl.int64)

    sid = tl.load(slot_ptr + b).to(tl.int64)
    if sid < 0:
        return
    acc = tl.load(accepted_ptr + b).to(tl.int64)
    if k < acc:
        return
    if HAS_Q_SEQLENS:
        ql = tl.load(q_seqlens_ptr + b).to(tl.int64)
        if k >= ql:
            return

    sp = tl.load(start_pos_ptr + b).to(tl.int64)
    r = (sp + k) % RING_CAP

    offs = tl.arange(0, BLOCK_P)
    mask = offs < PAYLOAD_I32
    src_p = snap_p_ptr + layer * stride_sp_l + b * stride_sp_b + k * stride_sp_k + offs
    dst_p = payload_ptr + layer * stride_p_l + sid * stride_p_s + r * stride_p_r + offs
    tl.store(dst_p, tl.load(src_p, mask=mask, other=0), mask=mask)

    src_c = snap_c_ptr + layer * stride_sc_l + b * stride_sc_b + k * stride_sc_k
    dst_c = scales_ptr + layer * stride_c_l + sid * stride_c_s + r * stride_c_r
    tl.store(dst_c, tl.load(src_c))
    tl.store(dst_c + 1, tl.load(src_c + 1))


def snapshot_window_slots_fp8(
    window_state_fp8: torch.Tensor,
    slot: torch.Tensor,
    start_pos: torch.Tensor,
    num_rows: int,
    *,
    q_seqlens: torch.Tensor | None = None,
    out_payload: torch.Tensor | None = None,
    out_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Snapshot both split partitions ``[R*576 | R*8]`` of
    ``window_state_fp8``.

    Saves rows ``(start_pos[b] + k) % ring_cap`` for ``0 <= k < num_rows``
    (skipping ``slot[b] < 0`` and ``k >= q_seqlens[b]`` when provided).
    Works for both single-layer ``[S, R, 584]`` and multi-layer ``[L, S, R, 584]``
    caches with zero host synchronization (CUDA-graph safe).

    Returns:
        ``(snap_payload, snap_scales)`` with shapes ``[L, B, num_rows, 576]`` and
        ``[L, B, num_rows, 8]`` (``uint8``), or ``[B, num_rows, ...]`` when input
        was 3D.
    """
    is_3d = window_state_fp8.dim() == 3
    payload_i32, scales_i32, num_layers, _, ring_cap = _split_window_views_i32(window_state_fp8)
    bsz = slot.numel()
    device = window_state_fp8.device

    if num_rows < 0 or num_rows > ring_cap:
        raise ValueError(f'num_rows must be in [0, ring_cap={ring_cap}], got {num_rows}.')

    shape_p = (bsz, num_rows, _V41_PAYLOAD_BYTES) if is_3d else (num_layers, bsz, num_rows, _V41_PAYLOAD_BYTES)
    shape_c = (bsz, num_rows, _V41_SCALES_BYTES) if is_3d else (num_layers, bsz, num_rows, _V41_SCALES_BYTES)
    if out_payload is None:
        snap_p_u8 = torch.empty(shape_p, dtype=torch.uint8, device=device)
    else:
        if tuple(out_payload.shape) != shape_p or out_payload.dtype != torch.uint8 or not out_payload.is_contiguous():
            raise ValueError(f'out_payload must be contiguous uint8 {shape_p}, got {tuple(out_payload.shape)}.')
        snap_p_u8 = out_payload
    if out_scales is None:
        snap_c_u8 = torch.empty(shape_c, dtype=torch.uint8, device=device)
    else:
        if tuple(out_scales.shape) != shape_c or out_scales.dtype != torch.uint8 or not out_scales.is_contiguous():
            raise ValueError(f'out_scales must be contiguous uint8 {shape_c}, got {tuple(out_scales.shape)}.')
        snap_c_u8 = out_scales

    if num_layers == 0 or bsz == 0 or num_rows == 0:
        return snap_p_u8, snap_c_u8

    snap_p_i32 = snap_p_u8.view(torch.int32).view(num_layers, bsz, num_rows, _V41_PAYLOAD_I32)
    snap_c_i32 = snap_c_u8.view(torch.int32).view(num_layers, bsz, num_rows, _V41_SCALES_I32)
    slot_c = slot.reshape(-1).contiguous()
    sp_c = start_pos.reshape(-1).contiguous()
    has_q = q_seqlens is not None
    q_c = q_seqlens.reshape(-1).contiguous() if has_q else sp_c

    if window_state_fp8.is_cuda:
        _snapshot_window_slots_fp8_kernel[(bsz, num_rows, num_layers)](
            payload_i32,
            scales_i32,
            snap_p_i32,
            snap_c_i32,
            slot_c,
            sp_c,
            q_c,
            payload_i32.stride(0),
            payload_i32.stride(1),
            payload_i32.stride(2),
            scales_i32.stride(0),
            scales_i32.stride(1),
            scales_i32.stride(2),
            snap_p_i32.stride(0),
            snap_p_i32.stride(1),
            snap_p_i32.stride(2),
            snap_c_i32.stride(0),
            snap_c_i32.stride(1),
            snap_c_i32.stride(2),
            RING_CAP=ring_cap,
            HAS_Q_SEQLENS=has_q,
            PAYLOAD_I32=_V41_PAYLOAD_I32,
            BLOCK_P=256,
            num_warps=4,
        )
    else:
        for b in range(bsz):
            sid = int(slot_c[b].item())
            if sid < 0:
                continue
            lim = min(num_rows, int(q_c[b].item())) if has_q else num_rows
            sp = int(sp_c[b].item())
            for k in range(lim):
                r = (sp + k) % ring_cap
                snap_p_i32[:, b, k, :].copy_(payload_i32[:, sid, r, :])
                snap_c_i32[:, b, k, :].copy_(scales_i32[:, sid, r, :])

    return snap_p_u8, snap_c_u8


@triton.jit(do_not_specialize=[
    'stride_sp_s', 'stride_sp_r',
    'stride_sc_s', 'stride_sc_r',
    'stride_dp_b', 'stride_dp_r',
    'stride_dc_b', 'stride_dc_r',
])
def _copy_window_ring_to_scratch_fp8_kernel(
    src_p_ptr,
    src_c_ptr,
    dst_p_ptr,
    dst_c_ptr,
    slot_ptr,
    start_pos_ptr,
    stride_sp_s: tl.int64,
    stride_sp_r: tl.int64,
    stride_sc_s: tl.int64,
    stride_sc_r: tl.int64,
    stride_dp_b: tl.int64,
    stride_dp_r: tl.int64,
    stride_dc_b: tl.int64,
    stride_dc_r: tl.int64,
    SRC_RING_CAP: tl.constexpr,
    DST_RING_CAP: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    PAYLOAD_I32: tl.constexpr,
    BLOCK_P: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    """Copy pre-verify window rows ``[max(start_pos - W + 1, 0), start_pos)``
    from ``[S, SRC_RING_CAP, 584]`` into ``[B, DST_RING_CAP, 584]`` at
    ``abs_pos % DST_RING_CAP`` across both split partitions."""
    b = tl.program_id(0).to(tl.int64)
    k_base = tl.program_id(1).to(tl.int64) * ROWS_PER_CTA

    sid = tl.load(slot_ptr + b).to(tl.int64)
    if sid < 0:
        return
    sp = tl.load(start_pos_ptr + b).to(tl.int64)
    prev_len = tl.minimum(tl.maximum(sp, 0), WINDOW_SIZE - 1)
    if k_base >= prev_len:
        return

    offs = tl.arange(0, BLOCK_P)
    mask = offs < PAYLOAD_I32
    src_p_row = src_p_ptr + sid * stride_sp_s
    dst_p_row = dst_p_ptr + b * stride_dp_b
    src_c_row = src_c_ptr + sid * stride_sc_s
    dst_c_row = dst_c_ptr + b * stride_dc_b
    for step in tl.static_range(ROWS_PER_CTA):
        k = k_base + step
        if k < prev_len:
            abs_pos = sp - prev_len + k
            src_r = abs_pos % SRC_RING_CAP
            dst_r = abs_pos % DST_RING_CAP

            src_p = src_p_row + src_r * stride_sp_r + offs
            dst_p = dst_p_row + dst_r * stride_dp_r + offs
            tl.store(dst_p, tl.load(src_p, mask=mask, other=0), mask=mask)

            src_c = src_c_row + src_r * stride_sc_r
            dst_c = dst_c_row + dst_r * stride_dc_r
            tl.store(dst_c, tl.load(src_c))
            tl.store(dst_c + 1, tl.load(src_c + 1))


def copy_window_ring_to_scratch_fp8(
    window_state_fp8: torch.Tensor,
    slot: torch.Tensor,
    start_pos: torch.Tensor,
    window_size: int,
    scratch_ring_cap: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Copy pre-verify window rows into a collision-free ``[B,
    scratch_ring_cap, 584]`` ring.

    Used when ``window_state_fp8.size(1) < window_size + max_q_seqlen - 1`` so
    multi-token verify writes never overwrite older window rows still needed by
    earlier tokens in the same verification step. Zero host sync (CUDA-graph safe).
    """
    if window_state_fp8.dim() != 3:
        raise ValueError(
            f'copy_window_ring_to_scratch_fp8 expects 3D [S, R, 584], got {tuple(window_state_fp8.shape)}.'
        )
    src_p, src_c, _, _, src_ring_cap = _split_window_views_i32(window_state_fp8)
    bsz = slot.numel()
    device = window_state_fp8.device
    if out is None:
        scratch = torch.empty((bsz, scratch_ring_cap, _V41_RECORD_BYTES),
                              dtype=window_state_fp8.dtype, device=device)
    else:
        if tuple(out.shape) != (bsz, scratch_ring_cap, _V41_RECORD_BYTES):
            raise ValueError(f'out must have shape ({bsz}, {scratch_ring_cap}, {_V41_RECORD_BYTES}).')
        scratch = out

    prev_cap = max(window_size - 1, 0)
    if bsz == 0 or prev_cap == 0:
        return scratch

    dst_p, dst_c, _, _, _ = _split_window_views_i32(scratch)
    slot_c = slot.reshape(-1).contiguous()
    sp_c = start_pos.reshape(-1).contiguous()
    if window_state_fp8.is_cuda:
        rows_per_cta = 4 if bsz >= 16 else 1
        _copy_window_ring_to_scratch_fp8_kernel[(bsz, triton.cdiv(prev_cap, rows_per_cta))](
            src_p[0],
            src_c[0],
            dst_p[0],
            dst_c[0],
            slot_c,
            sp_c,
            src_p.stride(1),
            src_p.stride(2),
            src_c.stride(1),
            src_c.stride(2),
            dst_p.stride(1),
            dst_p.stride(2),
            dst_c.stride(1),
            dst_c.stride(2),
            SRC_RING_CAP=src_ring_cap,
            DST_RING_CAP=scratch_ring_cap,
            WINDOW_SIZE=window_size,
            PAYLOAD_I32=_V41_PAYLOAD_I32,
            BLOCK_P=256,
            ROWS_PER_CTA=rows_per_cta,
            num_warps=4,
        )
    else:
        for b in range(bsz):
            sid = int(slot_c[b].item())
            if sid < 0:
                continue
            sp = int(sp_c[b].item())
            prev_len = min(max(sp, 0), prev_cap)
            for k in range(prev_len):
                abs_pos = sp - prev_len + k
                dst_p[0, b, abs_pos % scratch_ring_cap].copy_(src_p[0, sid, abs_pos % src_ring_cap])
                dst_c[0, b, abs_pos % scratch_ring_cap].copy_(src_c[0, sid, abs_pos % src_ring_cap])
    return scratch


def restore_window_slots_fp8(
    window_state_fp8: torch.Tensor,
    slot: torch.Tensor,
    start_pos: torch.Tensor,
    accepted_lengths: torch.Tensor,
    snap_payload: torch.Tensor,
    snap_scales: torch.Tensor,
    *,
    q_seqlens: torch.Tensor | None = None,
) -> None:
    """Restore rejected suffix rows ``k >= accepted_lengths[b]`` across both
    partitions."""
    payload_i32, scales_i32, num_layers, _, ring_cap = _split_window_views_i32(window_state_fp8)
    bsz = slot.numel()
    sp_u8 = snap_payload.unsqueeze(0) if snap_payload.dim() == 3 else snap_payload
    sc_u8 = snap_scales.unsqueeze(0) if snap_scales.dim() == 3 else snap_scales
    if sp_u8.dim() != 4 or sc_u8.dim() != 4:
        raise ValueError('snap_payload and snap_scales must be 3D or 4D uint8 tensors.')
    num_rows = sp_u8.size(2)
    if (sp_u8.size(0) != num_layers or sp_u8.size(1) != bsz or sp_u8.size(3) != _V41_PAYLOAD_BYTES
            or sc_u8.size(0) != num_layers or sc_u8.size(1) != bsz or sc_u8.size(2) != num_rows
            or sc_u8.size(3) != _V41_SCALES_BYTES):
        raise ValueError('Snapshot tensor shapes do not match window_state_fp8 / batch size.')
    if num_layers == 0 or bsz == 0 or num_rows == 0:
        return

    snap_p_i32 = sp_u8.contiguous().view(torch.int32).view(num_layers, bsz, num_rows, _V41_PAYLOAD_I32)
    snap_c_i32 = sc_u8.contiguous().view(torch.int32).view(num_layers, bsz, num_rows, _V41_SCALES_I32)
    slot_c = slot.reshape(-1).contiguous()
    sp_c = start_pos.reshape(-1).contiguous()
    acc_c = accepted_lengths.reshape(-1).contiguous()
    has_q = q_seqlens is not None
    q_c = q_seqlens.reshape(-1).contiguous() if has_q else sp_c

    if window_state_fp8.is_cuda:
        _restore_window_slots_fp8_kernel[(bsz, num_rows, num_layers)](
            payload_i32,
            scales_i32,
            snap_p_i32,
            snap_c_i32,
            slot_c,
            sp_c,
            acc_c,
            q_c,
            payload_i32.stride(0),
            payload_i32.stride(1),
            payload_i32.stride(2),
            scales_i32.stride(0),
            scales_i32.stride(1),
            scales_i32.stride(2),
            snap_p_i32.stride(0),
            snap_p_i32.stride(1),
            snap_p_i32.stride(2),
            snap_c_i32.stride(0),
            snap_c_i32.stride(1),
            snap_c_i32.stride(2),
            RING_CAP=ring_cap,
            HAS_Q_SEQLENS=has_q,
            PAYLOAD_I32=_V41_PAYLOAD_I32,
            BLOCK_P=256,
            num_warps=4,
        )
    else:
        for b in range(bsz):
            sid = int(slot_c[b].item())
            if sid < 0:
                continue
            acc = max(int(acc_c[b].item()), 0)
            lim = min(num_rows, int(q_c[b].item())) if has_q else num_rows
            sp = int(sp_c[b].item())
            for k in range(acc, lim):
                r = (sp + k) % ring_cap
                payload_i32[:, sid, r, :].copy_(snap_p_i32[:, b, k, :])
                scales_i32[:, sid, r, :].copy_(snap_c_i32[:, b, k, :])


@triton.jit(do_not_specialize=['stride_s_l', 'stride_s_s', 'stride_o_l', 'stride_o_b'])
def _snapshot_r2_state_kernel(
    state_ptr,
    out_ptr,
    slot_ptr,
    stride_s_l: tl.int64,
    stride_s_s: tl.int64,
    stride_s_k: tl.constexpr,
    stride_s_r: tl.constexpr,
    stride_o_l: tl.int64,
    stride_o_b: tl.int64,
    stride_o_k: tl.constexpr,
    stride_o_r: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Triton kernel snapshotting ratio-2 compressor carry state before
    verify."""
    b = tl.program_id(0).to(tl.int64)
    d_tile = tl.program_id(1)
    layer = tl.program_id(2).to(tl.int64)

    sid = tl.load(slot_ptr + b).to(tl.int64)
    if sid < 0:
        return

    offs_d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    src_base = state_ptr + layer * stride_s_l + sid * stride_s_s + offs_d
    dst_base = out_ptr + layer * stride_o_l + b * stride_o_b + offs_d

    for k in tl.static_range(2):
        for r in tl.static_range(2):
            v = tl.load(src_base + k * stride_s_k + r * stride_s_r, mask=mask_d, other=0.0)
            tl.store(dst_base + k * stride_o_k + r * stride_o_r, v, mask=mask_d)


@triton.jit(do_not_specialize=[
    'stride_s_l', 'stride_s_s',
    'stride_b_l', 'stride_b_b',
    'stride_v_l', 'stride_v_t',
    'stride_vs_l', 'stride_vs_t',
])
def _commit_r2_state_kernel(
    state_ptr,
    before_ptr,
    vkv_ptr,
    vsc_ptr,
    slot_ptr,
    start_pos_ptr,
    cu_q_ptr,
    accepted_ptr,
    stride_s_l: tl.int64,
    stride_s_s: tl.int64,
    stride_s_k: tl.constexpr,
    stride_s_r: tl.constexpr,
    stride_b_l: tl.int64,
    stride_b_b: tl.int64,
    stride_b_k: tl.constexpr,
    stride_b_r: tl.constexpr,
    stride_v_l: tl.int64,
    stride_v_t: tl.int64,
    stride_vs_l: tl.int64,
    stride_vs_t: tl.int64,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Triton kernel committing accepted ratio-2 compressor state after
    verify."""
    b = tl.program_id(0).to(tl.int64)
    d_tile = tl.program_id(1)
    layer = tl.program_id(2).to(tl.int64)

    sid = tl.load(slot_ptr + b).to(tl.int64)
    if sid < 0:
        return

    seq_start = tl.load(cu_q_ptr + b).to(tl.int64)
    seq_end = tl.load(cu_q_ptr + b + 1).to(tl.int64)
    q_len = tl.maximum(seq_end - seq_start, 0)
    acc = tl.minimum(tl.maximum(tl.load(accepted_ptr + b).to(tl.int64), 0), q_len)
    sp = tl.load(start_pos_ptr + b).to(tl.int64)

    offs_d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    st_base = state_ptr + layer * stride_s_l + sid * stride_s_s + offs_d
    bf_base = before_ptr + layer * stride_b_l + b * stride_b_b + offs_d

    if acc == 0:
        for k in tl.static_range(2):
            for r in tl.static_range(2):
                v = tl.load(bf_base + k * stride_b_k + r * stride_b_r, mask=mask_d, other=0.0)
                tl.store(st_base + k * stride_s_k + r * stride_s_r, v, mask=mask_d)
    elif acc == 1:
        p0 = sp & 1
        p_other = 1 - p0
        kv0 = tl.load(vkv_ptr + layer * stride_v_l + seq_start * stride_v_t + offs_d, mask=mask_d, other=0.0).to(
            tl.float32)
        sc0 = tl.load(vsc_ptr + layer * stride_vs_l + seq_start * stride_vs_t + offs_d, mask=mask_d, other=0.0).to(
            tl.float32)
        tl.store(st_base + p0 * stride_s_r, kv0, mask=mask_d)
        tl.store(st_base + stride_s_k + p0 * stride_s_r, sc0, mask=mask_d)
        b_kv = tl.load(bf_base + p_other * stride_b_r, mask=mask_d, other=0.0)
        b_sc = tl.load(bf_base + stride_b_k + p_other * stride_b_r, mask=mask_d, other=0.0)
        tl.store(st_base + p_other * stride_s_r, b_kv, mask=mask_d)
        tl.store(st_base + stride_s_k + p_other * stride_s_r, b_sc, mask=mask_d)
    else:
        last_tok = seq_start + acc - 1
        prev_tok = last_tok - 1
        last_p = (sp + acc - 1) & 1
        prev_p = 1 - last_p
        kv_last = tl.load(vkv_ptr + layer * stride_v_l + last_tok * stride_v_t + offs_d, mask=mask_d, other=0.0).to(
            tl.float32)
        sc_last = tl.load(vsc_ptr + layer * stride_vs_l + last_tok * stride_vs_t + offs_d, mask=mask_d, other=0.0).to(
            tl.float32)
        kv_prev = tl.load(vkv_ptr + layer * stride_v_l + prev_tok * stride_v_t + offs_d, mask=mask_d, other=0.0).to(
            tl.float32)
        sc_prev = tl.load(vsc_ptr + layer * stride_vs_l + prev_tok * stride_vs_t + offs_d, mask=mask_d, other=0.0).to(
            tl.float32)
        tl.store(st_base + last_p * stride_s_r, kv_last, mask=mask_d)
        tl.store(st_base + stride_s_k + last_p * stride_s_r, sc_last, mask=mask_d)
        tl.store(st_base + prev_p * stride_s_r, kv_prev, mask=mask_d)
        tl.store(st_base + stride_s_k + prev_p * stride_s_r, sc_prev, mask=mask_d)


def snapshot_r2_compress_state(
    r2_state: torch.Tensor,
    slot: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Snapshot ``v41_compress_state_r2`` for ``slot`` (``slot < 0`` safe, zero
    sync)."""
    is_4d = r2_state.dim() == 4
    st = r2_state.unsqueeze(0) if is_4d else r2_state
    if st.dim() != 5 or st.size(2) != 2 or st.size(3) != 2:
        raise ValueError(f'r2_state must be [S, 2, 2, D] or [L, S, 2, 2, D], got {tuple(r2_state.shape)}.')
    num_layers, _, _, _, dim = st.shape
    bsz = slot.numel()
    out_shape = (bsz, 2, 2, dim) if is_4d else (num_layers, bsz, 2, 2, dim)
    if out is None:
        snap = torch.empty(out_shape, dtype=st.dtype, device=st.device)
    else:
        if tuple(out.shape) != out_shape or out.dtype != st.dtype:
            raise ValueError(f'out must match {out_shape}/{st.dtype}, got {tuple(out.shape)}/{out.dtype}.')
        snap = out
    if num_layers == 0 or bsz == 0:
        return snap

    snap_5d = snap.unsqueeze(0) if is_4d else snap
    slot_c = slot.reshape(-1).contiguous()
    if st.is_cuda:
        block_d = 128
        _snapshot_r2_state_kernel[(bsz, triton.cdiv(dim, block_d), num_layers)](
            st,
            snap_5d,
            slot_c,
            st.stride(0),
            st.stride(1),
            st.stride(2),
            st.stride(3),
            snap_5d.stride(0),
            snap_5d.stride(1),
            snap_5d.stride(2),
            snap_5d.stride(3),
            D=dim,
            BLOCK_D=block_d,
            num_warps=4,
        )
    else:
        for b in range(bsz):
            sid = int(slot_c[b].item())
            if sid >= 0:
                snap_5d[:, b].copy_(st[:, sid])
    return snap


def commit_r2_compress_state(
    r2_state: torch.Tensor,
    slot: torch.Tensor,
    start_pos: torch.Tensor,
    cu_q_seqlens: torch.Tensor,
    accepted_lengths: torch.Tensor,
    before_state: torch.Tensor,
    verify_kv: torch.Tensor,
    verify_score: torch.Tensor,
) -> None:
    """Commit ``v41_compress_state_r2`` to the exact post-accepted state (zero
    sync)."""
    st = r2_state.unsqueeze(0) if r2_state.dim() == 4 else r2_state
    bf = before_state.unsqueeze(0) if before_state.dim() == 4 else before_state
    vkv = verify_kv.unsqueeze(0) if verify_kv.dim() == 2 else verify_kv
    vsc = verify_score.unsqueeze(0) if verify_score.dim() == 2 else verify_score
    if st.dim() != 5 or bf.dim() != 5 or vkv.dim() != 3 or vsc.dim() != 3:
        raise ValueError('Invalid tensor ranks for commit_r2_compress_state.')
    num_layers, _, _, _, dim = st.shape
    bsz = slot.numel()
    if num_layers == 0 or bsz == 0:
        return
    if bf.size(0) != num_layers or bf.size(1) != bsz or vkv.size(0) != num_layers or vsc.size(0) != num_layers:
        raise ValueError('Mismatched layer/batch dimensions in commit_r2_compress_state.')

    slot_c = slot.reshape(-1).contiguous()
    sp_c = start_pos.reshape(-1).contiguous()
    cu_c = cu_q_seqlens.reshape(-1).contiguous()
    acc_c = accepted_lengths.reshape(-1).contiguous()
    if st.is_cuda:
        block_d = 128
        _commit_r2_state_kernel[(bsz, triton.cdiv(dim, block_d), num_layers)](
            st,
            bf,
            vkv,
            vsc,
            slot_c,
            sp_c,
            cu_c,
            acc_c,
            st.stride(0),
            st.stride(1),
            st.stride(2),
            st.stride(3),
            bf.stride(0),
            bf.stride(1),
            bf.stride(2),
            bf.stride(3),
            vkv.stride(0),
            vkv.stride(1),
            vsc.stride(0),
            vsc.stride(1),
            D=dim,
            BLOCK_D=block_d,
            num_warps=4,
        )
    else:
        for b in range(bsz):
            sid = int(slot_c[b].item())
            if sid < 0:
                continue
            s0 = int(cu_c[b].item())
            s1 = int(cu_c[b + 1].item())
            acc = max(0, min(int(acc_c[b].item()), max(s1 - s0, 0)))
            sp = int(sp_c[b].item())
            if acc == 0:
                st[:, sid].copy_(bf[:, b])
            elif acc == 1:
                p0 = sp & 1
                st[:, sid, 0, p0].copy_(vkv[:, s0].float())
                st[:, sid, 1, p0].copy_(vsc[:, s0].float())
                st[:, sid, :, 1 - p0].copy_(bf[:, b, :, 1 - p0])
            else:
                last_p = (sp + acc - 1) & 1
                prev_p = 1 - last_p
                st[:, sid, 0, last_p].copy_(vkv[:, s0 + acc - 1].float())
                st[:, sid, 1, last_p].copy_(vsc[:, s0 + acc - 1].float())
                st[:, sid, 0, prev_p].copy_(vkv[:, s0 + acc - 2].float())
                st[:, sid, 1, prev_p].copy_(vsc[:, s0 + acc - 2].float())


@triton.jit(do_not_specialize=['stride_cs', 'stride_ob'])
def _snapshot_engram_history_kernel(
    cache_ptr,
    out_ptr,
    slot_ptr,
    stride_cs: tl.int64,
    stride_ch: tl.constexpr,
    stride_ob: tl.int64,
    stride_oh: tl.constexpr,
    HIST_WIDTH: tl.constexpr,
):
    """Triton kernel snapshotting Engram token history slots before verify."""
    b = tl.program_id(0).to(tl.int64)
    sid = tl.load(slot_ptr + b).to(tl.int64)
    if sid < 0:
        return
    for k in tl.static_range(HIST_WIDTH):
        val = tl.load(cache_ptr + sid * stride_cs + k * stride_ch)
        tl.store(out_ptr + b * stride_ob + k * stride_oh, val)


@triton.jit(do_not_specialize=['stride_cs', 'stride_bb'])
def _commit_engram_history_kernel(
    cache_ptr,
    before_ptr,
    verify_ids_ptr,
    slot_ptr,
    start_pos_ptr,
    cu_q_ptr,
    accepted_ptr,
    stride_cs: tl.int64,
    stride_ch: tl.constexpr,
    stride_bb: tl.int64,
    stride_bh: tl.constexpr,
    DEAD_ID: tl.constexpr,
    HAS_VERIFY_IDS: tl.constexpr,
    HIST_WIDTH: tl.constexpr,
):
    """Triton kernel committing accepted Engram token history after verify."""
    b = tl.program_id(0).to(tl.int64)
    sid = tl.load(slot_ptr + b).to(tl.int64)
    if sid < 0:
        return

    seq_start = tl.load(cu_q_ptr + b).to(tl.int64)
    seq_end = tl.load(cu_q_ptr + b + 1).to(tl.int64)
    q_len = tl.maximum(seq_end - seq_start, 0)
    acc = tl.minimum(tl.maximum(tl.load(accepted_ptr + b).to(tl.int64), 0), q_len)
    sp = tl.load(start_pos_ptr + b).to(tl.int64)

    for k in tl.static_range(HIST_WIDTH):
        offset_from_end = HIST_WIDTH - k
        if HAS_VERIFY_IDS and acc >= offset_from_end:
            val = tl.load(verify_ids_ptr + seq_start + acc - offset_from_end).to(tl.int64)
        elif sp + acc >= offset_from_end:
            old_col = tl.minimum(k + acc, HIST_WIDTH - 1)
            val = tl.load(before_ptr + b * stride_bb + old_col * stride_bh).to(tl.int64)
        else:
            val = tl.full((), DEAD_ID, tl.int64)
        tl.store(cache_ptr + sid * stride_cs + k * stride_ch, val.to(cache_ptr.dtype.element_ty))


def _normalize_engram_history(history_cache: torch.Tensor) -> torch.Tensor:
    """Normalize Engram history cache tensor shape to 2D [num_slots, width]."""
    if history_cache.dim() == 3 and history_cache.size(0) == 1:
        return history_cache.squeeze(0)
    if history_cache.dim() != 2:
        raise ValueError(
            f'engram_history must have shape [S, hist_w] or [1, S, hist_w], got {tuple(history_cache.shape)}.'
        )
    return history_cache


def snapshot_engram_history(
    engram_history: torch.Tensor,
    slot: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Snapshot ``v41_engram_history`` for ``slot`` (``slot < 0`` safe, zero
    sync)."""
    hc = _normalize_engram_history(engram_history)
    bsz = slot.numel()
    hist_w = hc.size(1)
    if out is None:
        snap = torch.empty((bsz, hist_w), dtype=hc.dtype, device=hc.device)
    else:
        if tuple(out.shape) != (bsz, hist_w) or out.dtype != hc.dtype:
            raise ValueError(f'out must match ({bsz}, {hist_w})/{hc.dtype}.')
        snap = out
    if bsz == 0 or hist_w == 0:
        return snap

    slot_c = slot.reshape(-1).contiguous()
    if hc.is_cuda:
        _snapshot_engram_history_kernel[(bsz, )](
            hc,
            snap,
            slot_c,
            hc.stride(0),
            hc.stride(1),
            snap.stride(0),
            snap.stride(1),
            HIST_WIDTH=hist_w,
        )
    else:
        for b in range(bsz):
            sid = int(slot_c[b].item())
            if sid >= 0:
                snap[b].copy_(hc[sid])
    return snap


def commit_engram_history(
    engram_history: torch.Tensor,
    slot: torch.Tensor,
    start_pos: torch.Tensor,
    cu_q_seqlens: torch.Tensor,
    accepted_lengths: torch.Tensor,
    before_history: torch.Tensor,
    verify_compressed_ids: torch.Tensor | None = None,
    *,
    dead_token_id: int = -1,
) -> None:
    """Commit ``v41_engram_history`` to the exact post-accepted state (zero
    sync)."""
    hc = _normalize_engram_history(engram_history)
    bsz = slot.numel()
    hist_w = hc.size(1)
    if bsz == 0 or hist_w == 0:
        return
    if tuple(before_history.shape) != (bsz, hist_w):
        raise ValueError(f'before_history shape {tuple(before_history.shape)} != ({bsz}, {hist_w}).')

    slot_c = slot.reshape(-1).contiguous()
    sp_c = start_pos.reshape(-1).contiguous()
    cu_c = cu_q_seqlens.reshape(-1).contiguous()
    acc_c = accepted_lengths.reshape(-1).contiguous()
    has_vids = verify_compressed_ids is not None
    vids_c = verify_compressed_ids.reshape(-1).contiguous() if has_vids else sp_c

    if hc.is_cuda:
        _commit_engram_history_kernel[(bsz, )](
            hc,
            before_history,
            vids_c,
            slot_c,
            sp_c,
            cu_c,
            acc_c,
            hc.stride(0),
            hc.stride(1),
            before_history.stride(0),
            before_history.stride(1),
            DEAD_ID=int(dead_token_id),
            HAS_VERIFY_IDS=has_vids,
            HIST_WIDTH=hist_w,
        )
    else:
        for b in range(bsz):
            sid = int(slot_c[b].item())
            if sid < 0:
                continue
            s0 = int(cu_c[b].item())
            s1 = int(cu_c[b + 1].item())
            acc = max(0, min(int(acc_c[b].item()), max(s1 - s0, 0)))
            sp = int(sp_c[b].item())
            for k in range(hist_w):
                off = hist_w - k
                if has_vids and acc >= off:
                    val = int(vids_c[s0 + acc - off].item())
                elif sp + acc >= off:
                    val = int(before_history[b, min(k + acc, hist_w - 1)].item())
                else:
                    val = int(dead_token_id)
                hc[sid, k] = val


@dataclass
class V41SpecTransaction:
    """Captured pre-verify snapshots and scratch buffers for atomic
    rollback/commit."""

    slot: torch.Tensor
    start_pos: torch.Tensor
    cu_q_seqlens: torch.Tensor
    q_seqlens: torch.Tensor | None
    max_q_seqlen: int
    window_payload_snap: torch.Tensor | None = None
    window_scales_snap: torch.Tensor | None = None
    r2_before_state: torch.Tensor | None = None
    r2_verify_kv: torch.Tensor | None = None
    r2_verify_score: torch.Tensor | None = None
    engram_before_history: torch.Tensor | None = None

    def r2_layer_capture(self, r2_layer_idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return ``(cap_kv, cap_score)`` slice for one ratio-2 compressor
        layer."""
        if self.r2_verify_kv is None or self.r2_verify_score is None:
            return None
        return self.r2_verify_kv[r2_layer_idx], self.r2_verify_score[r2_layer_idx]


def begin_v41_spec_transaction(
    slot: torch.Tensor,
    start_pos: torch.Tensor,
    max_q_seqlen: int,
    *,
    cu_q_seqlens: torch.Tensor | None = None,
    q_seqlens: torch.Tensor | None = None,
    total_tokens: int | None = None,
    window_state_fp8: torch.Tensor | None = None,
    r2_state: torch.Tensor | None = None,
    engram_history: torch.Tensor | None = None,
    window_payload_buf: torch.Tensor | None = None,
    window_scales_buf: torch.Tensor | None = None,
    r2_before_buf: torch.Tensor | None = None,
    r2_verify_kv_buf: torch.Tensor | None = None,
    r2_verify_score_buf: torch.Tensor | None = None,
    engram_before_buf: torch.Tensor | None = None,
) -> V41SpecTransaction:
    """Snapshot all stateful V4.1 caches before a speculative verification
    step.

    Zero host sync and CUDA-graph safe when ``cu_q_seqlens`` (or uniform
    ``max_q_seqlen``) and ``total_tokens`` are provided.
    """
    bsz = slot.numel()
    device = slot.device
    if cu_q_seqlens is None:
        if q_seqlens is not None:
            cu_q = torch.zeros((bsz + 1, ), dtype=torch.int32, device=device)
            if bsz > 0:
                torch.cumsum(q_seqlens.to(torch.int32), dim=0, out=cu_q[1:])
        else:
            cu_q = torch.arange(bsz + 1, dtype=torch.int32, device=device) * int(max_q_seqlen)
    else:
        cu_q = cu_q_seqlens

    win_p = win_c = None
    if window_state_fp8 is not None:
        win_p, win_c = snapshot_window_slots_fp8(
            window_state_fp8,
            slot,
            start_pos,
            max_q_seqlen,
            q_seqlens=q_seqlens,
            out_payload=window_payload_buf,
            out_scales=window_scales_buf,
        )

    r2_before = r2_vkv = r2_vsc = None
    if r2_state is not None:
        r2_before = snapshot_r2_compress_state(r2_state, slot, out=r2_before_buf)
        n_r2 = 1 if r2_state.dim() == 4 else r2_state.size(0)
        dim = r2_state.size(-1)
        t_cap = int(total_tokens) if total_tokens is not None else bsz * int(max_q_seqlen)
        r2_vkv = (r2_verify_kv_buf if r2_verify_kv_buf is not None
                  else torch.empty((n_r2, t_cap, dim), dtype=torch.float32, device=r2_state.device))
        r2_vsc = (r2_verify_score_buf if r2_verify_score_buf is not None
                  else torch.empty((n_r2, t_cap, dim), dtype=torch.float32, device=r2_state.device))

    eng_before = None
    if engram_history is not None:
        eng_before = snapshot_engram_history(engram_history, slot, out=engram_before_buf)

    return V41SpecTransaction(
        slot=slot,
        start_pos=start_pos,
        cu_q_seqlens=cu_q,
        q_seqlens=q_seqlens,
        max_q_seqlen=int(max_q_seqlen),
        window_payload_snap=win_p,
        window_scales_snap=win_c,
        r2_before_state=r2_before,
        r2_verify_kv=r2_vkv,
        r2_verify_score=r2_vsc,
        engram_before_history=eng_before,
    )


def commit_v41_spec_state(
    accepted_lengths: torch.Tensor,
    tx: V41SpecTransaction,
    *,
    window_state_fp8: torch.Tensor | None = None,
    r2_state: torch.Tensor | None = None,
    engram_history: torch.Tensor | None = None,
    verify_compressed_ids: torch.Tensor | None = None,
    dead_token_id: int = -1,
) -> None:
    """Atomically commit/rollback all stateful V4.1 caches for
    ``accepted_lengths``.

    Handles per-request ``accepted_lengths[b] in 0..q_len[b]``, ``slot[b] < 0``
    padded rows, wrap-around across ``ring_cap``, split ``[R*576 | R*8]`` FP8
    window layout, ratio-2 compressor pair state, and Engram history with zero
    host synchronization (CUDA-graph safe).
    """
    if window_state_fp8 is not None and tx.window_payload_snap is not None and tx.window_scales_snap is not None:
        restore_window_slots_fp8(
            window_state_fp8,
            tx.slot,
            tx.start_pos,
            accepted_lengths,
            tx.window_payload_snap,
            tx.window_scales_snap,
            q_seqlens=tx.q_seqlens,
        )
    if (r2_state is not None and tx.r2_before_state is not None
            and tx.r2_verify_kv is not None and tx.r2_verify_score is not None):
        commit_r2_compress_state(
            r2_state,
            tx.slot,
            tx.start_pos,
            tx.cu_q_seqlens,
            accepted_lengths,
            tx.r2_before_state,
            tx.r2_verify_kv,
            tx.r2_verify_score,
        )
    if engram_history is not None and tx.engram_before_history is not None:
        commit_engram_history(
            engram_history,
            tx.slot,
            tx.start_pos,
            tx.cu_q_seqlens,
            accepted_lengths,
            tx.engram_before_history,
            verify_compressed_ids=verify_compressed_ids,
            dead_token_id=dead_token_id,
        )
