# Copyright (c) OpenMMLab. All rights reserved.
import math

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _apply_rotary_impl(x_l, x_h, cos_l, cos_h, sin_l, sin_h, ENABLE_FP32_COMPUTE: tl.constexpr = False):
    """Apply rotary positional embedding implementation."""
    # x_l, x_h: [BLOCK, BLOCK_N]
    # cos_l, cos_h, sin_l, sin_h: [BLOCK, BLOCK_N]

    if ENABLE_FP32_COMPUTE:
        # Match FlashAttention RoPE's FP32 multiply-add path.
        return x_l * cos_l - x_h * sin_l, x_h * cos_h + x_l * sin_h

    # triton 3.4 would do fma 3 times to perform the above computation,
    # which causes higher numerical error. So we manually expand the
    # computation to avoid fma.
    x_l_new0 = x_l * cos_l + 0
    x_l_new1 = x_h * sin_l + 0
    x_h_new0 = x_h * cos_h + 0
    x_h_new1 = x_l * sin_h + 0
    return x_l_new0 - x_l_new1, x_h_new0 + x_h_new1


@triton.jit(do_not_specialize=('seq_len', ))
def apply_rotary_pos_emb_qk_kernel(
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
    """Apply rotary on key AND query kernel."""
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
        # Complex mode: adjacent element pairs (x_{2i}, x_{2i+1})
        # x_l = even indices, x_h = odd indices
        # cos/sin are [seq_len, half_size] (not duplicated)
        cs_stride = half_size  # cos/sin row stride is half_size, not feat_size
        feat_offset_h = feat_offset_l  # same frequency index for the pair
        data_offset_l = feat_offset_l * 2      # even indices: 0, 2, 4, ...
        data_offset_h = feat_offset_l * 2 + 1  # odd indices:  1, 3, 5, ...
    else:
        # rotate_half mode: front/back halves (x_i, x_{i+d/2})
        cs_stride = feat_size
        feat_offset_h = half_size + feat_offset_l
        data_offset_l = feat_offset_l
        data_offset_h = feat_offset_h
    seq_mask = pos_mask[:, None] & feat_mask[None, :]
    cs_offset_l = pos_offset[:, None] * cs_stride + feat_offset_l[None, :]
    cs_offset_h = pos_offset[:, None] * cs_stride + feat_offset_h[None, :]
    q_elem_type = tl.float32 if ENABLE_FP32_COMPUTE else Q.dtype.element_ty
    cos_l = tl.load(COS + cs_offset_l).to(q_elem_type)
    cos_h = tl.load(COS + cs_offset_h).to(q_elem_type)
    sin_l = tl.load(SIN + cs_offset_l).to(q_elem_type)
    sin_h = tl.load(SIN + cs_offset_h).to(q_elem_type)

    if head_id < BLOCK_QH:
        q_ptr = Q + pos_offset * stride_qs
        qe_ptr = Q_EMB + pos_offset * stride_qes
        ql_ptrs = q_ptr[:, None] + data_offset_l[None, :] * stride_qd
        qh_ptrs = q_ptr[:, None] + data_offset_h[None, :] * stride_qd
        qel_ptrs = qe_ptr[:, None] + data_offset_l[None, :] * stride_qed
        qeh_ptrs = qe_ptr[:, None] + data_offset_h[None, :] * stride_qed
        ql_ptrs += head_id * stride_qh
        qh_ptrs += head_id * stride_qh
        qel_ptrs += head_id * stride_qeh
        qeh_ptrs += head_id * stride_qeh

        q_l = tl.load(ql_ptrs)
        q_h = tl.load(qh_ptrs)
        if ENABLE_FP32_COMPUTE:
            q_l, q_h = q_l.to(tl.float32), q_h.to(tl.float32)

        qe_l, qe_h = _apply_rotary_impl(q_l, q_h, cos_l, cos_h, sin_l, sin_h, ENABLE_FP32_COMPUTE)

        tl.store(qel_ptrs, qe_l, mask=seq_mask)
        tl.store(qeh_ptrs, qe_h, mask=seq_mask)
    else:
        head_id = head_id - BLOCK_QH
        k_ptr = K + pos_offset * stride_ks
        ke_ptr = K_EMB + pos_offset * stride_kes
        kl_ptrs = k_ptr[:, None] + data_offset_l[None, :] * stride_kd
        kh_ptrs = k_ptr[:, None] + data_offset_h[None, :] * stride_kd
        kel_ptrs = ke_ptr[:, None] + data_offset_l[None, :] * stride_ked
        keh_ptrs = ke_ptr[:, None] + data_offset_h[None, :] * stride_ked
        kl_ptrs += head_id * stride_kh
        kh_ptrs += head_id * stride_kh
        kel_ptrs += head_id * stride_keh
        keh_ptrs += head_id * stride_keh
        k_l = tl.load(kl_ptrs)
        k_h = tl.load(kh_ptrs)
        if ENABLE_FP32_COMPUTE:
            k_l, k_h = k_l.to(tl.float32), k_h.to(tl.float32)

        ke_l, ke_h = _apply_rotary_impl(k_l, k_h, cos_l, cos_h, sin_l, sin_h, ENABLE_FP32_COMPUTE)

        tl.store(kel_ptrs, ke_l, mask=seq_mask)
        tl.store(keh_ptrs, ke_h, mask=seq_mask)


def apply_rotary_pos_emb(q: Tensor,
                         k: Tensor,
                         cos: Tensor,
                         sin: Tensor,
                         q_embed: Tensor = None,
                         k_embed: Tensor = None,
                         complex_mode: bool = False,
                         enable_fp32_compute: bool = False):
    """Apply rotary positional embedding on query and key.

    Args:
        q (Tensor): Query state.
        k (Tensor): Key state.
        cos (Tensor): cosine matrix.
        sin (Tensor): sine matrix.
        q_embed (Tensor): output q, can be same as q
        k_embed (Tensor): output k, can be same as k
        complex_mode (bool): if True, use complex-number rotation where
            adjacent element pairs (x_{2i}, x_{2i+1}) are rotated together.
            cos/sin should be (seq_len, dim//2). If False (default), use
            rotate_half style where front/back halves are paired.
            cos/sin should be (seq_len, dim).
        enable_fp32_compute (bool): Compute Q/K and table products in FP32,
            then cast on store. Defaults to False.

    Returns:
        tuple[Tensor, Tensor]: Embedded query and key.
    """
    if q.dim() < 3 or k.dim() < 3:
        raise ValueError(
            f'Expected q and k with at least 3 dims, got q.shape={tuple(q.shape)}, k.shape={tuple(k.shape)}'
        )
    if q_embed is None:
        q_embed = torch.empty_like(q)
    elif q_embed.shape != q.shape:
        raise ValueError(f'Expected q_embed.shape == q.shape ({tuple(q.shape)}), got {tuple(q_embed.shape)}')
    if k_embed is None:
        k_embed = torch.empty_like(k)
    elif k_embed.shape != k.shape:
        raise ValueError(f'Expected k_embed.shape == k.shape ({tuple(k.shape)}), got {tuple(k_embed.shape)}')

    if q.numel() == 0 and k.numel() == 0:
        return q_embed, k_embed

    if cos.numel() == 0 or sin.numel() == 0:
        raise ValueError(
            f'cos and sin must be non-empty when q or k is non-empty, '
            f'got cos.shape={tuple(cos.shape)}, sin.shape={tuple(sin.shape)}'
        )
    if cos.size(-1) != sin.size(-1) or cos.numel() != sin.numel():
        raise ValueError(
            f'Expected matching cos and sin shapes, got cos.shape={tuple(cos.shape)}, sin.shape={tuple(sin.shape)}'
        )

    seq_len = cos.numel() // cos.size(-1)
    q_active = q.numel() > 0
    k_active = k.numel() > 0
    if not q_active and q.size(-2) > 0:
        raise ValueError(
            f'Empty q with non-zero heads cannot pair with non-empty k: '
            f'q.shape={tuple(q.shape)}, k.shape={tuple(k.shape)}'
        )
    if not k_active and k.size(-2) > 0:
        raise ValueError(
            f'Empty k with non-zero heads cannot pair with non-empty q: '
            f'q.shape={tuple(q.shape)}, k.shape={tuple(k.shape)}'
        )
    if q_active and math.prod(q.shape[:-2]) != seq_len:
        raise ValueError(
            f'Mismatched q token count and cos/sin seq_len: q.shape={tuple(q.shape)}, seq_len={seq_len}'
        )
    if k_active and math.prod(k.shape[:-2]) != seq_len:
        raise ValueError(
            f'Mismatched k token count and cos/sin seq_len: k.shape={tuple(k.shape)}, seq_len={seq_len}'
        )

    active = q if q_active else k
    if cos.device != active.device:
        cos = cos.to(device=active.device)
    if sin.device != active.device:
        sin = sin.to(device=active.device)
    # Kernel uses flat offset indexing, so cos/sin must be contiguous
    cos = cos.contiguous()
    sin = sin.contiguous()

    if complex_mode:
        half_size = cos.size(-1)
        min_head_dim = half_size * 2
    else:
        if cos.size(-1) % 2 != 0:
            raise ValueError(f'Expected even rope_dim in rotate_half mode, got {cos.size(-1)}')
        half_size = cos.size(-1) // 2
        min_head_dim = cos.size(-1)
    for tensor, is_active in ((q, q_active), (k, k_active)):
        if is_active and tensor.size(-1) < min_head_dim:
            raise ValueError('Not support head_dim < rope_dim, '
                             f'but given head_dim={tensor.size(-1)} '
                             f'rope_dim={min_head_dim}')

    BLOCK_N = triton.next_power_of_2(half_size)
    num_heads_q = q.size(-2) if q_active else 0
    num_heads_k = k.size(-2) if k_active else 0
    num_warps = 2
    num_stages = 1

    # compute best BLOCK size
    num_threads = num_warps * 32
    elem_size = active.dtype.itemsize
    elem_per_ldgv4 = 16 // elem_size
    BLOCK = num_threads * elem_per_ldgv4 // BLOCK_N
    BLOCK = max(1, BLOCK)

    q_arg = q if q_active else k
    k_arg = k if k_active else q
    qe_arg = q_embed if q_active else k_embed
    ke_arg = k_embed if k_active else q_embed

    grid = (
        num_heads_q + num_heads_k,
        triton.cdiv(seq_len, BLOCK),
    )
    apply_rotary_pos_emb_qk_kernel[grid](q_arg,
                                         k_arg,
                                         cos,
                                         sin,
                                         qe_arg,
                                         ke_arg,
                                         seq_len=seq_len,
                                         stride_qs=q_arg.stride(-3),
                                         stride_qh=q_arg.stride(-2),
                                         stride_qd=q_arg.stride(-1),
                                         stride_ks=k_arg.stride(-3),
                                         stride_kh=k_arg.stride(-2),
                                         stride_kd=k_arg.stride(-1),
                                         stride_qes=qe_arg.stride(-3),
                                         stride_qeh=qe_arg.stride(-2),
                                         stride_qed=qe_arg.stride(-1),
                                         stride_kes=ke_arg.stride(-3),
                                         stride_keh=ke_arg.stride(-2),
                                         stride_ked=ke_arg.stride(-1),
                                         half_size=half_size,
                                         BLOCK=BLOCK,
                                         BLOCK_QH=num_heads_q,
                                         BLOCK_N=BLOCK_N,
                                         COMPLEX=complex_mode,
                                         ENABLE_FP32_COMPUTE=enable_fp32_compute,
                                         num_warps=num_warps,
                                         num_stages=num_stages)

    return q_embed, k_embed
