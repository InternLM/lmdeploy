# Copyright (c) OpenMMLab. All rights reserved.
"""Triton kernels for DeepSeek-V4.1 ratio-2 KV compression.

DeepSeek-V4.1 uses ratio-2 softmax pooling without additive positional
encoding (APE) and without overlap. Pooling runs in FP32 and the completed
pair is cast to BF16 **before** ``RMSNorm`` (which runs in the model module).

State layout: ``state[slot, kind, pos_mod_2, dim]`` with shape ``[S, 2, 2, D]``
and dtype ``float32``:
  - ``kind == 0``: raw FP32 projected KV (``wkv(x.float())``)
  - ``kind == 1``: raw FP32 gate score (``wgate(x.float())``)
  - ``pos_mod_2 == 0``: even token (``abs_pos = 2j``)
  - ``pos_mod_2 == 1``: odd token (``abs_pos = 2j + 1``)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata


@triton.jit
def _pair_softmax_pool(kv0, s0, kv1, s1):
    """Compute numerically stable FP32 2-way softmax-weighted sum."""
    m = tl.maximum(s0, s1)
    e0 = tl.exp(s0 - m)
    e1 = tl.exp(s1 - m)
    inv_sum = 1.0 / (e0 + e1)
    return kv0 * (e0 * inv_sum) + kv1 * (e1 * inv_sum)


@triton.jit(do_not_specialize=['stride_kv_t', 'stride_sc_t', 'stride_st_s', 'stride_o_t'])
def _c2_decode_kernel(
    kv_ptr,
    score_ptr,
    state_ptr,
    state_ids_ptr,
    cu_q_seqlens_ptr,
    kv_seqlens_ptr,
    out_ptr,
    stride_kv_t,
    stride_kv_d: tl.constexpr,
    stride_sc_t,
    stride_sc_d: tl.constexpr,
    stride_st_s,
    stride_st_k: tl.constexpr,
    stride_st_r: tl.constexpr,
    stride_st_d: tl.constexpr,
    stride_o_t,
    stride_o_d: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused ratio-2 compress + state update for decode (1 token/sequence).

    Grid: ``(cdiv(D, BLOCK_D), B)``. Race-free because odd steps read slot 0
    and write slot 1, while even steps only write slot 0.
    """
    d_tile = tl.program_id(0)
    batch_id = tl.program_id(1)

    sid = tl.load(state_ids_ptr + batch_id).to(tl.int64)
    if sid < 0:
        return

    seq_start = tl.load(cu_q_seqlens_ptr + batch_id).to(tl.int64)
    seq_end = tl.load(cu_q_seqlens_ptr + batch_id + 1).to(tl.int64)
    seqlen = seq_end - seq_start
    if seqlen <= 0:
        return

    kvlen = tl.load(kv_seqlens_ptr + batch_id).to(tl.int64)
    start_pos = kvlen - seqlen
    if start_pos < 0:
        return

    offs_d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    cur_kv = tl.load(kv_ptr + seq_start * stride_kv_t + offs_d * stride_kv_d, mask=mask_d, other=0.0).to(tl.float32)
    cur_sc = tl.load(score_ptr + seq_start * stride_sc_t + offs_d * stride_sc_d, mask=mask_d, other=0.0).to(tl.float32)

    st_base = state_ptr + sid * stride_st_s + offs_d * stride_st_d
    if (start_pos & 1) == 1:
        prev_kv = tl.load(st_base, mask=mask_d, other=0.0).to(tl.float32)
        prev_sc = tl.load(st_base + stride_st_k, mask=mask_d, other=0.0).to(tl.float32)
        pooled = _pair_softmax_pool(prev_kv, prev_sc, cur_kv, cur_sc)
        tl.store(out_ptr + seq_start * stride_o_t + offs_d * stride_o_d, pooled.to(out_ptr.dtype.element_ty),
                 mask=mask_d)
        tl.store(st_base + stride_st_r, cur_kv, mask=mask_d)
        tl.store(st_base + stride_st_k + stride_st_r, cur_sc, mask=mask_d)
    else:
        tl.store(st_base, cur_kv, mask=mask_d)
        tl.store(st_base + stride_st_k, cur_sc, mask=mask_d)


@triton.jit(do_not_specialize=['stride_kv_t', 'stride_sc_t', 'stride_st_s', 'stride_o_t'])
def _c2_prefill_compress_kernel(
    kv_ptr,
    score_ptr,
    state_ptr,
    state_ids_ptr,
    cu_q_seqlens_ptr,
    kv_seqlens_ptr,
    out_ptr,
    stride_kv_t,
    stride_kv_d: tl.constexpr,
    stride_sc_t,
    stride_sc_d: tl.constexpr,
    stride_st_s,
    stride_st_k: tl.constexpr,
    stride_st_d: tl.constexpr,
    stride_o_t,
    stride_o_d: tl.constexpr,
    D: tl.constexpr,
    N_TILES: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Ratio-2 prefill/chunked-prefill pair pooling (read-only on ``state``).

    Grid: ``(max_groups * N_TILES, B)``. Must execute before
    ``_c2_prefill_update_state_kernel`` so odd-``start_pos`` chunks read the
    prior even token from ``state[sid, :, 0, :]`` before it is overwritten.
    """
    flat_id = tl.program_id(0)
    batch_id = tl.program_id(1)
    group_id = (flat_id // N_TILES).to(tl.int64)
    d_tile = flat_id % N_TILES

    sid = tl.load(state_ids_ptr + batch_id).to(tl.int64)
    if sid < 0:
        return

    seq_start = tl.load(cu_q_seqlens_ptr + batch_id).to(tl.int64)
    seq_end = tl.load(cu_q_seqlens_ptr + batch_id + 1).to(tl.int64)
    seqlen = seq_end - seq_start
    if seqlen <= 0:
        return

    kvlen = tl.load(kv_seqlens_ptr + batch_id).to(tl.int64)
    start_pos = kvlen - seqlen
    if start_pos < 0:
        return

    first_odd = start_pos | 1
    last_pos = start_pos + seqlen - 1
    odd_abs = first_odd + group_id * 2
    if odd_abs > last_pos:
        return

    local_odd = odd_abs - start_pos
    tok1 = seq_start + local_odd

    offs_d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    kv1 = tl.load(kv_ptr + tok1 * stride_kv_t + offs_d * stride_kv_d, mask=mask_d, other=0.0).to(tl.float32)
    sc1 = tl.load(score_ptr + tok1 * stride_sc_t + offs_d * stride_sc_d, mask=mask_d, other=0.0).to(tl.float32)

    if local_odd == 0:
        st_base = state_ptr + sid * stride_st_s + offs_d * stride_st_d
        kv0 = tl.load(st_base, mask=mask_d, other=0.0).to(tl.float32)
        sc0 = tl.load(st_base + stride_st_k, mask=mask_d, other=0.0).to(tl.float32)
    else:
        tok0 = tok1 - 1
        kv0 = tl.load(kv_ptr + tok0 * stride_kv_t + offs_d * stride_kv_d, mask=mask_d, other=0.0).to(tl.float32)
        sc0 = tl.load(score_ptr + tok0 * stride_sc_t + offs_d * stride_sc_d, mask=mask_d, other=0.0).to(tl.float32)

    pooled = _pair_softmax_pool(kv0, sc0, kv1, sc1)
    tl.store(out_ptr + tok1 * stride_o_t + offs_d * stride_o_d, pooled.to(out_ptr.dtype.element_ty), mask=mask_d)


@triton.jit(do_not_specialize=['stride_kv_t', 'stride_sc_t', 'stride_st_s'])
def _c2_prefill_update_state_kernel(
    kv_ptr,
    score_ptr,
    state_ptr,
    state_ids_ptr,
    cu_q_seqlens_ptr,
    kv_seqlens_ptr,
    stride_kv_t,
    stride_kv_d: tl.constexpr,
    stride_sc_t,
    stride_sc_d: tl.constexpr,
    stride_st_s,
    stride_st_k: tl.constexpr,
    stride_st_r: tl.constexpr,
    stride_st_d: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Save the trailing 1 or 2 tokens of each prefill chunk into ``state``.

    Grid: ``(cdiv(D, BLOCK_D), B)``.
    """
    d_tile = tl.program_id(0)
    batch_id = tl.program_id(1)

    sid = tl.load(state_ids_ptr + batch_id).to(tl.int64)
    if sid < 0:
        return

    seq_start = tl.load(cu_q_seqlens_ptr + batch_id).to(tl.int64)
    seq_end = tl.load(cu_q_seqlens_ptr + batch_id + 1).to(tl.int64)
    seqlen = seq_end - seq_start
    if seqlen <= 0:
        return

    kvlen = tl.load(kv_seqlens_ptr + batch_id).to(tl.int64)
    last_abs = kvlen - 1
    if last_abs < 0:
        return

    offs_d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    st_base = state_ptr + sid * stride_st_s + offs_d * stride_st_d

    last_tok = seq_end - 1
    last_slot = last_abs & 1
    last_kv = tl.load(kv_ptr + last_tok * stride_kv_t + offs_d * stride_kv_d, mask=mask_d, other=0.0).to(tl.float32)
    last_sc = tl.load(score_ptr + last_tok * stride_sc_t + offs_d * stride_sc_d, mask=mask_d, other=0.0).to(tl.float32)
    tl.store(st_base + last_slot * stride_st_r, last_kv, mask=mask_d)
    tl.store(st_base + stride_st_k + last_slot * stride_st_r, last_sc, mask=mask_d)

    if seqlen >= 2:
        prev_tok = seq_end - 2
        prev_slot = 1 - last_slot
        prev_kv = tl.load(kv_ptr + prev_tok * stride_kv_t + offs_d * stride_kv_d, mask=mask_d, other=0.0).to(
            tl.float32)
        prev_sc = tl.load(score_ptr + prev_tok * stride_sc_t + offs_d * stride_sc_d, mask=mask_d, other=0.0).to(
            tl.float32)
        tl.store(st_base + prev_slot * stride_st_r, prev_kv, mask=mask_d)
        tl.store(st_base + stride_st_k + prev_slot * stride_st_r, prev_sc, mask=mask_d)


def c2_compress_and_update_state(
    kv: torch.Tensor,
    score: torch.Tensor,
    state: torch.Tensor,
    state_ids: torch.Tensor,
    meta: V41AttentionMetadata,
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    rollback_capture: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Pool consecutive token pairs in FP32 and update per-sequence state.

    Writes each completed pair ``(2j, 2j + 1)`` (cast to ``out_dtype`` prior
    to ``RMSNorm``) into the odd-position slot ``pos = 2j + 1`` of the output
    tensor. Even/incomplete slots are zero-initialized and ignored by
    ``fill_compressed_kv``.

    Supports single-token decode (``is_decoding=True, max_q_seqlen == 1``),
    multi-token speculative decode verify (``is_decoding=True, max_q_seqlen > 1``),
    and arbitrary chunked prefill.

    Args:
        kv: ``[T, D]`` FP32 projected KV tensor (``wkv(x.float())``).
        score: ``[T, D]`` FP32 gate logits (``wgate(x.float())``).
        state: ``[S, 2, 2, D]`` FP32 per-sequence state cache
            (``state[:, 0]`` = KV, ``state[:, 1]`` = score).
        state_ids: ``[B]`` slot indices (negative entries are padded/skipped).
        meta: ``V41AttentionMetadata`` carrying ``is_decoding``,
            ``cu_q_seqlens``, ``kv_seqlens``, and ``max_q_seqlen``.
        out_dtype: Output tensor dtype (default ``torch.bfloat16``).
        rollback_capture: Optional ``(cap_kv, cap_score)`` pair of FP32
            ``[>=T, D]`` scratch buffers populated before ``state`` is mutated
            so :func:`commit_r2_compress_state` can reconstruct exact
            post-accepted state with zero host sync.

    Returns:
        ``[T, D]`` tensor of ``out_dtype`` with completed pairs at odd positions.
    """
    if kv.dim() != 2 or score.shape != kv.shape:
        raise ValueError(f'kv and score must be matching 2D tensors [T, D], got {tuple(kv.shape)} and '
                         f'{tuple(score.shape)}.')
    if state.dim() != 4 or state.size(1) != 2 or state.size(2) != 2 or state.size(3) != kv.size(1):
        raise ValueError(f'state must have shape [S, 2, 2, {kv.size(1)}], got {tuple(state.shape)}.')
    if out_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f'c2_compress_and_update_state supports bfloat16/float16/float32 out_dtype, got {out_dtype}.')
    if score.device != kv.device or state.device != kv.device or state_ids.device != kv.device:
        raise ValueError(f'All inputs to c2_compress_and_update_state must be on device {kv.device}.')

    total_tokens, dim = kv.shape
    out = torch.zeros((total_tokens, dim), dtype=out_dtype, device=kv.device)
    batch_size = state_ids.numel()
    if total_tokens == 0 or batch_size == 0:
        return out

    if rollback_capture is not None:
        cap_kv, cap_score = rollback_capture
        if cap_kv.size(0) < total_tokens or cap_score.size(0) < total_tokens:
            raise ValueError(
                f'rollback_capture capacity ({cap_kv.size(0)}, {cap_score.size(0)}) < total_tokens {total_tokens}.'
            )
        if cap_kv.size(0) == total_tokens:
            cap_kv.copy_(kv)
        else:
            cap_kv[:total_tokens].copy_(kv)
        if cap_score.size(0) == total_tokens:
            cap_score.copy_(score)
        else:
            cap_score[:total_tokens].copy_(score)

    cu_q_seqlens = meta.cu_q_seqlens
    kv_seqlens = meta.kv_seqlens
    assert state_ids.is_contiguous()
    assert cu_q_seqlens.is_contiguous()
    assert kv_seqlens.is_contiguous()

    block_d = 128
    n_tiles = triton.cdiv(dim, block_d)

    is_single_decode = meta.is_decoding and (meta.max_q_seqlen is None or meta.max_q_seqlen == 1)
    if is_single_decode:
        _c2_decode_kernel[(n_tiles, batch_size)](
            kv,
            score,
            state,
            state_ids,
            cu_q_seqlens,
            kv_seqlens,
            out,
            kv.stride(0),
            kv.stride(1),
            score.stride(0),
            score.stride(1),
            state.stride(0),
            state.stride(1),
            state.stride(2),
            state.stride(3),
            out.stride(0),
            out.stride(1),
            D=dim,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out

    max_q = meta.max_q_seqlen if meta.max_q_seqlen is not None else total_tokens
    max_groups = (max_q + 1) // 2
    if max_groups > 0:
        _c2_prefill_compress_kernel[(max_groups * n_tiles, batch_size)](
            kv,
            score,
            state,
            state_ids,
            cu_q_seqlens,
            kv_seqlens,
            out,
            kv.stride(0),
            kv.stride(1),
            score.stride(0),
            score.stride(1),
            state.stride(0),
            state.stride(1),
            state.stride(3),
            out.stride(0),
            out.stride(1),
            D=dim,
            N_TILES=n_tiles,
            BLOCK_D=block_d,
            num_warps=2,
        )

    _c2_prefill_update_state_kernel[(n_tiles, batch_size)](
        kv,
        score,
        state,
        state_ids,
        cu_q_seqlens,
        kv_seqlens,
        kv.stride(0),
        kv.stride(1),
        score.stride(0),
        score.stride(1),
        state.stride(0),
        state.stride(1),
        state.stride(2),
        state.stride(3),
        D=dim,
        BLOCK_D=block_d,
        num_warps=2,
    )
    return out


@triton.jit(do_not_specialize=['stride_kv_t', 'stride_sc_t', 'stride_st_s'])
def _v41_c2_internal_save_kernel(
    kv_ptr,
    score_ptr,
    state_ptr,
    dst_slots_ptr,
    save_offsets_ptr,
    cu_q_seqlens_ptr,
    start_pos_ptr,
    stride_kv_t,
    stride_kv_d: tl.constexpr,
    stride_sc_t,
    stride_sc_d: tl.constexpr,
    stride_st_s,
    stride_st_k: tl.constexpr,
    stride_st_r: tl.constexpr,
    stride_st_d: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Export exact ratio-2 parity state at ``start_pos + save_off`` into
    ``dst_slot``."""
    d_tile = tl.program_id(0)
    b = tl.program_id(1)
    dst = tl.load(dst_slots_ptr + b).to(tl.int64)
    save_off = tl.load(save_offsets_ptr + b).to(tl.int64)
    if dst < 0 or save_off <= 0:
        return
    seq_start = tl.load(cu_q_seqlens_ptr + b).to(tl.int64)
    sp = tl.load(start_pos_ptr + b).to(tl.int64)
    last_abs = sp + save_off - 1
    if last_abs < 0:
        return
    offs_d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    st_base = state_ptr + dst * stride_st_s + offs_d * stride_st_d
    last_tok = seq_start + save_off - 1
    last_slot = last_abs & 1
    last_kv = tl.load(kv_ptr + last_tok * stride_kv_t + offs_d * stride_kv_d, mask=mask_d, other=0.0).to(
        tl.float32
    )
    last_sc = tl.load(score_ptr + last_tok * stride_sc_t + offs_d * stride_sc_d, mask=mask_d, other=0.0).to(
        tl.float32
    )
    tl.store(st_base + last_slot * stride_st_r, last_kv, mask=mask_d)
    tl.store(st_base + stride_st_k + last_slot * stride_st_r, last_sc, mask=mask_d)
    if save_off >= 2:
        prev_tok = last_tok - 1
        prev_slot = 1 - last_slot
        prev_kv = tl.load(kv_ptr + prev_tok * stride_kv_t + offs_d * stride_kv_d, mask=mask_d, other=0.0).to(
            tl.float32
        )
        prev_sc = tl.load(score_ptr + prev_tok * stride_sc_t + offs_d * stride_sc_d, mask=mask_d, other=0.0).to(
            tl.float32
        )
        tl.store(st_base + prev_slot * stride_st_r, prev_kv, mask=mask_d)
        tl.store(st_base + stride_st_k + prev_slot * stride_st_r, prev_sc, mask=mask_d)


def _v41_c2_internal_save(
    kv: torch.Tensor,
    score: torch.Tensor,
    state: torch.Tensor,
    dst_slots: torch.Tensor,
    save_offsets: torch.Tensor,
    cu_q_seqlens: torch.Tensor,
    start_pos: torch.Tensor,
) -> None:
    """Write ratio-2 compressor state at internal prefill boundary ``start_pos
    + save_offsets``."""
    bsz = dst_slots.numel()
    if bsz == 0 or kv.size(0) == 0:
        return
    dim = kv.size(1)
    if kv.is_cuda:
        block_d = 128
        n_tiles = triton.cdiv(dim, block_d)
        _v41_c2_internal_save_kernel[(n_tiles, bsz)](
            kv,
            score,
            state,
            dst_slots.contiguous(),
            save_offsets.contiguous(),
            cu_q_seqlens.contiguous(),
            start_pos.contiguous(),
            kv.stride(0),
            kv.stride(1),
            score.stride(0),
            score.stride(1),
            state.stride(0),
            state.stride(1),
            state.stride(2),
            state.stride(3),
            D=dim,
            BLOCK_D=block_d,
        )
        return
    for b in range(bsz):
        dst = int(dst_slots[b].item())
        save_off = int(save_offsets[b].item())
        if dst < 0 or save_off <= 0:
            continue
        seq_start = int(cu_q_seqlens[b].item())
        sp = int(start_pos[b].item())
        last_abs = sp + save_off - 1
        if last_abs < 0:
            continue
        last_tok = seq_start + save_off - 1
        last_slot = last_abs & 1
        state[dst, 0, last_slot].copy_(kv[last_tok].float())
        state[dst, 1, last_slot].copy_(score[last_tok].float())
        if save_off >= 2:
            prev_slot = 1 - last_slot
            state[dst, 0, prev_slot].copy_(kv[last_tok - 1].float())
            state[dst, 1, prev_slot].copy_(score[last_tok - 1].float())
