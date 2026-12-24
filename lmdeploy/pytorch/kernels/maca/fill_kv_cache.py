# Copyright (c) OpenMMLab. All rights reserved.
"""Triton KV-cache fill and flatten kernels for native MACA backend."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _fill_kv_cache_kernel(
    KStates,
    VStates,
    KCaches,
    VCaches,
    QStartLoc,
    QSeqLens,
    KVSeqLens,
    BlockOffsets,
    is_decoding: tl.constexpr,
    head_dim: tl.constexpr,
    head_dim_v: tl.constexpr,
    stride_kss,
    stride_ksh,
    stride_ksd,
    stride_vss,
    stride_vsh,
    stride_vsd,
    stride_kcn: tl.constexpr,
    stride_kcb: tl.constexpr,
    stride_kch: tl.constexpr,
    stride_kcd: tl.constexpr,
    stride_vcn: tl.constexpr,
    stride_vcb: tl.constexpr,
    stride_vch: tl.constexpr,
    stride_vcd: tl.constexpr,
    stride_boff,
    BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    batch_id = tl.program_id(2)
    head_id = tl.program_id(0)
    block_id = tl.program_id(1)

    q_startloc = tl.load(QStartLoc + batch_id)
    q_seqlen = tl.load(QSeqLens + batch_id)
    kv_seqlen = tl.load(KVSeqLens + batch_id)
    history_seqlen = kv_seqlen - q_seqlen

    if kv_seqlen <= 0 or q_seqlen <= 0:
        return

    kv_block_id = history_seqlen // BLOCK + block_id
    if kv_block_id * BLOCK >= kv_seqlen:
        return

    if is_decoding:
        page_offs = tl.full((1, ), history_seqlen % BLOCK, dtype=tl.int32)
        kv_mask = tl.full((1, ), True, dtype=tl.int1)
        q_offs = tl.full((1, ), q_startloc, dtype=tl.int32)
    else:
        page_offs = tl.arange(0, BLOCK)
        kv_offs = kv_block_id * BLOCK + page_offs
        kv_mask = (kv_offs >= history_seqlen) & (kv_offs < kv_seqlen)
        q_offs = q_startloc + kv_offs - history_seqlen

    block_off = tl.load(BlockOffsets + batch_id * stride_boff + kv_block_id).to(tl.int64)

    d_off = tl.arange(0, BLOCK_D)
    mask_kc = kv_mask[:, None] & (d_off[None, :] < head_dim)
    d_off_safe = d_off % head_dim

    ks_ptrs = (
        KStates
        + head_id * stride_ksh
        + q_offs[:, None].to(tl.int64) * stride_kss
        + d_off_safe[None, :] * stride_ksd
    )
    kc_ptrs = (
        KCaches
        + block_off * stride_kcn
        + head_id * stride_kch
        + page_offs[:, None].to(tl.int64) * stride_kcb
        + d_off_safe[None, :] * stride_kcd
    )
    k = tl.load(ks_ptrs, mask=mask_kc, other=0.0)
    tl.store(kc_ptrs, k, mask=mask_kc)

    if BLOCK_DV > 0:
        dv_off = tl.arange(0, BLOCK_DV)
        mask_vc = kv_mask[:, None] & (dv_off[None, :] < head_dim_v)
        dv_off_safe = dv_off % head_dim_v
        vs_ptrs = (
            VStates
            + head_id * stride_vsh
            + q_offs[:, None].to(tl.int64) * stride_vss
            + dv_off_safe[None, :] * stride_vsd
        )
        vc_ptrs = (
            VCaches
            + block_off * stride_vcn
            + head_id * stride_vch
            + page_offs[:, None].to(tl.int64) * stride_vcb
            + dv_off_safe[None, :] * stride_vcd
        )
        v = tl.load(vs_ptrs, mask=mask_vc, other=0.0)
        tl.store(vc_ptrs, v, mask=mask_vc)


def fill_kv_cache(
    k_states: Tensor,
    v_states: Tensor | None,
    k_caches: Tensor,
    v_caches: Tensor | None,
    q_start_loc: Tensor,
    q_seq_length: Tensor,
    kv_seq_length: Tensor,
    max_q_seq_length: int,
    block_offsets: Tensor,
    k_scales_zeros: Tensor | None = None,
    v_scales_zeros: Tensor | None = None,
    quant_policy: int = 0,
    **kwargs,
) -> None:
    """Fill paged KV cache `[num_blocks, block_size, num_kv_heads,
    head_dim]`."""
    if quant_policy != 0:
        raise NotImplementedError(f'MACA fill_kv_cache does not support quant_policy={quant_policy} yet.')

    batch_size = block_offsets.size(0)
    if batch_size == 0 or max_q_seq_length <= 0:
        return

    block_size = k_caches.size(1)
    num_heads = k_caches.size(2)
    head_dim = k_caches.size(3)
    head_dim_v = v_caches.size(3) if (v_states is not None and v_caches is not None) else 0

    block_d = triton.next_power_of_2(head_dim)
    block_dv = triton.next_power_of_2(head_dim_v) if head_dim_v > 0 else 0
    is_decoding = max_q_seq_length == 1
    max_num_blocks = 1 if is_decoding else (triton.cdiv(max_q_seq_length, block_size) + 1)

    num_warps = 4 if (not is_decoding and max(block_d, block_dv) >= 128) else 2
    grid = (num_heads, max_num_blocks, batch_size)

    with torch.cuda.device(k_states.device):
        _fill_kv_cache_kernel[grid](
            k_states,
            v_states if v_states is not None else k_states,
            k_caches,
            v_caches if v_caches is not None else k_caches,
            q_start_loc,
            q_seq_length,
            kv_seq_length,
            block_offsets,
            is_decoding=is_decoding,
            head_dim=head_dim,
            head_dim_v=head_dim_v,
            stride_kss=k_states.stride(-3),
            stride_ksh=k_states.stride(-2),
            stride_ksd=k_states.stride(-1),
            stride_vss=v_states.stride(-3) if v_states is not None else 0,
            stride_vsh=v_states.stride(-2) if v_states is not None else 0,
            stride_vsd=v_states.stride(-1) if v_states is not None else 0,
            stride_kcn=k_caches.stride(0),
            stride_kcb=k_caches.stride(1),
            stride_kch=k_caches.stride(2),
            stride_kcd=k_caches.stride(3),
            stride_vcn=v_caches.stride(0) if v_caches is not None else 0,
            stride_vcb=v_caches.stride(1) if v_caches is not None else 0,
            stride_vch=v_caches.stride(2) if v_caches is not None else 0,
            stride_vcd=v_caches.stride(3) if v_caches is not None else 0,
            stride_boff=block_offsets.stride(0),
            BLOCK=block_size,
            BLOCK_D=block_d,
            BLOCK_DV=block_dv,
            num_warps=num_warps,
            num_stages=1,
        )


@triton.jit
def _flatten_kv_cache_shd_kernel(
    kc_ptr,
    vc_ptr,
    ko_ptr,
    vo_ptr,
    start_loc_ptr,
    seqlens_ptr,
    block_offsets_ptr,
    stride_kcb: tl.constexpr,
    stride_kcs: tl.constexpr,
    stride_kch: tl.constexpr,
    stride_kcd: tl.constexpr,
    stride_vcb: tl.constexpr,
    stride_vcs: tl.constexpr,
    stride_vch: tl.constexpr,
    stride_vcd: tl.constexpr,
    stride_kos: tl.constexpr,
    stride_koh: tl.constexpr,
    stride_kod: tl.constexpr,
    stride_vos: tl.constexpr,
    stride_voh: tl.constexpr,
    stride_vod: tl.constexpr,
    stride_boff,
    HEAD_DIM_K: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    BLOCK_BS: tl.constexpr,
    BLOCK_DK: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    page_id = tl.program_id(0)
    batch_id = tl.program_id(1)
    head_id = tl.program_id(2)

    seqlen = tl.load(seqlens_ptr + batch_id)
    if page_id * BLOCK_BS >= seqlen:
        return

    start_loc = tl.load(start_loc_ptr + batch_id)
    b_off = tl.load(block_offsets_ptr + batch_id * stride_boff + page_id).to(tl.int64)
    offs_bs = tl.arange(0, BLOCK_BS)
    offs_obs = page_id * BLOCK_BS + offs_bs
    mask_bs = offs_obs < seqlen

    offs_dk = tl.arange(0, BLOCK_DK)
    mask_dk = offs_dk < HEAD_DIM_K
    offs_dk_safe = offs_dk % HEAD_DIM_K

    kc_ptrs = (
        kc_ptr
        + b_off * stride_kcb
        + offs_bs[:, None].to(tl.int64) * stride_kcs
        + head_id * stride_kch
        + offs_dk_safe[None, :] * stride_kcd
    )
    ko_ptrs = (
        ko_ptr
        + (start_loc + offs_obs[:, None]).to(tl.int64) * stride_kos
        + head_id * stride_koh
        + offs_dk_safe[None, :] * stride_kod
    )
    mask_k = mask_bs[:, None] & mask_dk[None, :]
    kc = tl.load(kc_ptrs, mask=mask_k, other=0.0)
    tl.store(ko_ptrs, kc, mask=mask_k)

    if HEAD_DIM_V > 0:
        offs_dv = tl.arange(0, BLOCK_DV)
        mask_dv = offs_dv < HEAD_DIM_V
        offs_dv_safe = offs_dv % HEAD_DIM_V
        vc_ptrs = (
            vc_ptr
            + b_off * stride_vcb
            + offs_bs[:, None].to(tl.int64) * stride_vcs
            + head_id * stride_vch
            + offs_dv_safe[None, :] * stride_vcd
        )
        vo_ptrs = (
            vo_ptr
            + (start_loc + offs_obs[:, None]).to(tl.int64) * stride_vos
            + head_id * stride_voh
            + offs_dv_safe[None, :] * stride_vod
        )
        mask_v = mask_bs[:, None] & mask_dv[None, :]
        vc = tl.load(vc_ptrs, mask=mask_v, other=0.0)
        tl.store(vo_ptrs, vc, mask=mask_v)


def flatten_kv_cache(
    k_caches: Tensor,
    v_caches: Tensor | None,
    seqlens: Tensor,
    block_offsets: Tensor,
    start_loc: Tensor,
    out_size: int,
    out_dtype: torch.dtype | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Gather paged KV cache into contiguous `[out_size, num_kv_heads,
    head_dim]` (`shd`)."""
    if out_dtype is None:
        out_dtype = k_caches.dtype
    block_size = k_caches.size(1)
    num_heads = k_caches.size(2)
    head_dim_k = k_caches.size(3)
    head_dim_v = v_caches.size(3) if v_caches is not None else 0

    k_out = torch.empty((out_size, num_heads, head_dim_k), dtype=out_dtype, device=k_caches.device)
    v_out = (
        torch.empty((out_size, num_heads, head_dim_v), dtype=out_dtype, device=k_caches.device)
        if v_caches is not None
        else None
    )

    batch_size = seqlens.size(0)
    num_pages = block_offsets.size(1)
    if batch_size == 0 or num_pages == 0 or out_size == 0:
        return k_out, v_out

    block_dk = triton.next_power_of_2(head_dim_k)
    block_dv = triton.next_power_of_2(head_dim_v) if head_dim_v > 0 else 0
    grid = (num_pages, batch_size, num_heads)

    with torch.cuda.device(k_caches.device):
        _flatten_kv_cache_shd_kernel[grid](
            k_caches,
            v_caches if v_caches is not None else k_caches,
            k_out,
            v_out if v_out is not None else k_out,
            start_loc,
            seqlens,
            block_offsets,
            stride_kcb=k_caches.stride(0),
            stride_kcs=k_caches.stride(1),
            stride_kch=k_caches.stride(2),
            stride_kcd=k_caches.stride(3),
            stride_vcb=v_caches.stride(0) if v_caches is not None else 0,
            stride_vcs=v_caches.stride(1) if v_caches is not None else 0,
            stride_vch=v_caches.stride(2) if v_caches is not None else 0,
            stride_vcd=v_caches.stride(3) if v_caches is not None else 0,
            stride_kos=k_out.stride(0),
            stride_koh=k_out.stride(1),
            stride_kod=k_out.stride(2),
            stride_vos=v_out.stride(0) if v_out is not None else 0,
            stride_voh=v_out.stride(1) if v_out is not None else 0,
            stride_vod=v_out.stride(2) if v_out is not None else 0,
            stride_boff=block_offsets.stride(0),
            HEAD_DIM_K=head_dim_k,
            HEAD_DIM_V=head_dim_v,
            BLOCK_BS=block_size,
            BLOCK_DK=block_dk,
            BLOCK_DV=block_dv,
            num_warps=4,
            num_stages=1,
        )
    return k_out, v_out
