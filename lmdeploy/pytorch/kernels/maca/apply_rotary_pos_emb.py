# Copyright (c) OpenMMLab. All rights reserved.
"""Triton rotary positional embedding kernel for MACA.

Supports full RoPE, partial RoPE (e.g., Qwen3.5 partial_rotary_factor=0.25 with head_dim=256 and rope_dim=64),
interleaved/complex mode, GQA, and FP32 compute.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _apply_rotary_impl(x_l, x_h, cos_l, cos_h, sin_l, sin_h, ENABLE_FP32_COMPUTE: tl.constexpr = False):
    if ENABLE_FP32_COMPUTE:
        return x_l * cos_l - x_h * sin_l, x_h * cos_h + x_l * sin_h

    # Expand products to avoid FMA drift across Triton versions.
    x_l_new0 = x_l * cos_l + 0
    x_l_new1 = x_h * sin_l + 0
    x_h_new0 = x_h * cos_h + 0
    x_h_new1 = x_l * sin_h + 0
    return x_l_new0 - x_l_new1, x_h_new0 + x_h_new1


@triton.jit(do_not_specialize=('seq_len', ))
def _apply_rotary_pos_emb_qk_kernel(
    Q,
    K,
    COS,
    SIN,
    Q_EMB,
    K_EMB,
    seq_len,
    stride_qs: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_ks: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_qes: tl.constexpr,
    stride_qeh: tl.constexpr,
    stride_qed: tl.constexpr,
    stride_kes: tl.constexpr,
    stride_keh: tl.constexpr,
    stride_ked: tl.constexpr,
    half_size: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_QH: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COMPLEX: tl.constexpr = False,
    ENABLE_FP32_COMPUTE: tl.constexpr = False,
):
    seq_block_id = tl.program_id(1)
    head_id = tl.program_id(0)

    pos_offset = seq_block_id * BLOCK + tl.arange(0, BLOCK)
    pos_mask = pos_offset < seq_len
    pos_offset = tl.max_contiguous(tl.multiple_of(pos_offset % seq_len, BLOCK), BLOCK)

    feat_size = half_size * 2
    feat_offset_l = tl.arange(0, BLOCK_N)
    feat_mask = feat_offset_l < half_size
    feat_offset_l = feat_offset_l % half_size
    if COMPLEX:
        cs_stride = half_size
        feat_offset_h = feat_offset_l
        data_offset_l = feat_offset_l * 2
        data_offset_h = feat_offset_l * 2 + 1
    else:
        cs_stride = feat_size
        feat_offset_h = half_size + feat_offset_l
        data_offset_l = feat_offset_l
        data_offset_h = feat_offset_h

    seq_mask = pos_mask[:, None] & feat_mask[None, :]
    cs_offset_l = pos_offset[:, None].to(tl.int64) * cs_stride + feat_offset_l[None, :]
    cs_offset_h = pos_offset[:, None].to(tl.int64) * cs_stride + feat_offset_h[None, :]
    q_elem_type = tl.float32 if ENABLE_FP32_COMPUTE else Q.dtype.element_ty
    cos_l = tl.load(COS + cs_offset_l).to(q_elem_type)
    cos_h = tl.load(COS + cs_offset_h).to(q_elem_type)
    sin_l = tl.load(SIN + cs_offset_l).to(q_elem_type)
    sin_h = tl.load(SIN + cs_offset_h).to(q_elem_type)

    if head_id < BLOCK_QH:
        q_ptr = Q + pos_offset.to(tl.int64) * stride_qs
        qe_ptr = Q_EMB + pos_offset.to(tl.int64) * stride_qes
        ql_ptrs = q_ptr[:, None] + data_offset_l[None, :] * stride_qd + head_id * stride_qh
        qh_ptrs = q_ptr[:, None] + data_offset_h[None, :] * stride_qd + head_id * stride_qh
        qel_ptrs = qe_ptr[:, None] + data_offset_l[None, :] * stride_qed + head_id * stride_qeh
        qeh_ptrs = qe_ptr[:, None] + data_offset_h[None, :] * stride_qed + head_id * stride_qeh

        q_l = tl.load(ql_ptrs, mask=seq_mask, other=0.0)
        q_h = tl.load(qh_ptrs, mask=seq_mask, other=0.0)
        if ENABLE_FP32_COMPUTE:
            q_l, q_h = q_l.to(tl.float32), q_h.to(tl.float32)

        qe_l, qe_h = _apply_rotary_impl(q_l, q_h, cos_l, cos_h, sin_l, sin_h, ENABLE_FP32_COMPUTE)
        tl.store(qel_ptrs, qe_l.to(Q_EMB.dtype.element_ty), mask=seq_mask)
        tl.store(qeh_ptrs, qe_h.to(Q_EMB.dtype.element_ty), mask=seq_mask)
    else:
        k_head_id = head_id - BLOCK_QH
        k_ptr = K + pos_offset.to(tl.int64) * stride_ks
        ke_ptr = K_EMB + pos_offset.to(tl.int64) * stride_kes
        kl_ptrs = k_ptr[:, None] + data_offset_l[None, :] * stride_kd + k_head_id * stride_kh
        kh_ptrs = k_ptr[:, None] + data_offset_h[None, :] * stride_kd + k_head_id * stride_kh
        kel_ptrs = ke_ptr[:, None] + data_offset_l[None, :] * stride_ked + k_head_id * stride_keh
        keh_ptrs = ke_ptr[:, None] + data_offset_h[None, :] * stride_ked + k_head_id * stride_keh

        k_l = tl.load(kl_ptrs, mask=seq_mask, other=0.0)
        k_h = tl.load(kh_ptrs, mask=seq_mask, other=0.0)
        if ENABLE_FP32_COMPUTE:
            k_l, k_h = k_l.to(tl.float32), k_h.to(tl.float32)

        ke_l, ke_h = _apply_rotary_impl(k_l, k_h, cos_l, cos_h, sin_l, sin_h, ENABLE_FP32_COMPUTE)
        tl.store(kel_ptrs, ke_l.to(K_EMB.dtype.element_ty), mask=seq_mask)
        tl.store(keh_ptrs, ke_h.to(K_EMB.dtype.element_ty), mask=seq_mask)


def apply_rotary_pos_emb(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
    q_embed: Tensor | None = None,
    k_embed: Tensor | None = None,
    complex_mode: bool = False,
    enable_fp32_compute: bool = False,
) -> tuple[Tensor, Tensor]:
    """Apply rotary positional embedding on query and key on MACA."""
    if cos.device != q.device:
        cos = cos.to(device=q.device)
    if sin.device != q.device:
        sin = sin.to(device=q.device)
    cos = cos.contiguous()
    sin = sin.contiguous()

    if complex_mode:
        half_size = cos.size(-1)
    elif q.size(-1) == cos.size(-1):
        half_size = q.size(-1) // 2
    elif q.size(-1) > cos.size(-1):
        half_size = cos.size(-1) // 2
    else:
        raise ValueError(
            f'Not support head_dim < rope_dim, but given head_dim={q.size(-1)} rope_dim={cos.size(-1)}'
        )

    rope_dim = half_size * 2
    if q_embed is None:
        q_embed = torch.empty_like(q)
    if k_embed is None:
        k_embed = torch.empty_like(k)

    # Preserve unrotated tail dimensions when out-of-place partial RoPE is used.
    if rope_dim < q.size(-1) and q_embed.data_ptr() != q.data_ptr():
        q_embed[..., rope_dim:].copy_(q[..., rope_dim:])
    if rope_dim < k.size(-1) and k_embed.data_ptr() != k.data_ptr():
        k_embed[..., rope_dim:].copy_(k[..., rope_dim:])

    seq_len = cos.numel() // cos.size(-1)
    if seq_len == 0:
        return q_embed, k_embed

    block_n = triton.next_power_of_2(half_size)
    num_heads_q = q.size(-2)
    num_heads_k = k.size(-2)
    num_warps = 2
    num_stages = 1

    elem_size = q.dtype.itemsize
    elem_per_vec = max(1, 16 // elem_size)
    block = max(1, (num_warps * 32 * elem_per_vec) // block_n)

    grid = (
        num_heads_q + num_heads_k,
        triton.cdiv(seq_len, block),
    )
    with torch.cuda.device(q.device):
        _apply_rotary_pos_emb_qk_kernel[grid](
            q,
            k,
            cos,
            sin,
            q_embed,
            k_embed,
            seq_len=seq_len,
            stride_qs=q.stride(-3),
            stride_qh=q.stride(-2),
            stride_qd=q.stride(-1),
            stride_ks=k.stride(-3),
            stride_kh=k.stride(-2),
            stride_kd=k.stride(-1),
            stride_qes=q_embed.stride(-3),
            stride_qeh=q_embed.stride(-2),
            stride_qed=q_embed.stride(-1),
            stride_kes=k_embed.stride(-3),
            stride_keh=k_embed.stride(-2),
            stride_ked=k_embed.stride(-1),
            half_size=half_size,
            BLOCK=block,
            BLOCK_QH=num_heads_q,
            BLOCK_N=block_n,
            COMPLEX=complex_mode,
            ENABLE_FP32_COMPUTE=enable_fp32_compute,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    return q_embed, k_embed
