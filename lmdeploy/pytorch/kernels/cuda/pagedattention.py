# Copyright (c) OpenMMLab. All rights reserved.
# modify from: https://github.com/ModelTC/lightllm
import math
from collections.abc import Sequence

import torch
import triton
import triton.language as tl
from torch import Tensor

from lmdeploy.messages import QuantPolicy
from lmdeploy.utils import get_logger

from .turbo_quant import hadamard_rotate
from .utils import get_device_props, is_cuda

logger = get_logger('lmdeploy')

# Triton-compatible quantization policy constants
# Python Enum cannot be used in Triton kernels, so we define these as module-level
# constants which Triton will inline at compile time.
Q_POLICY_NONE = tl.constexpr(0)
Q_POLICY_INT4 = tl.constexpr(4)
Q_POLICY_INT8 = tl.constexpr(8)
Q_POLICY_FP8 = tl.constexpr(16)
Q_POLICY_TURBO = tl.constexpr(42)

# TODO: fast op might not work on non-nv device
tanh = tl.extra.cuda.libdevice.tanh
fast_dividef = tl.extra.cuda.libdevice.fast_dividef
tl_log2 = tl.log2
tl_exp2 = tl.exp2


@triton.jit
def _fwd_grouped_split_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    sm_scale: tl.constexpr,
    cache_seqlens_ptr,
    page_table_ptr,
    acc_out_ptr,
    alibi_slopes_ptr,
    stride_qbs: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kp: tl.constexpr,
    stride_kbs: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vp: tl.constexpr,
    stride_vbs: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_ok: tl.constexpr,
    stride_obs: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_od: tl.constexpr,
    stride_boffb,
    kv_group_num: tl.constexpr,
    seq_len: tl.constexpr,
    window_size: tl.constexpr,
    head_size: tl.constexpr,
    head_size_v: tl.constexpr,
    num_heads_q: tl.constexpr,
    logit_softcapping: tl.constexpr,
    shared_kv: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_DMODEL1: tl.constexpr,
    USE_PDL: tl.constexpr,
    CAUSAL: tl.constexpr = False,
    SUB_BLOCKS_PER_PAGE: tl.constexpr = 1,
):
    """First step kernel of split k attention."""
    cur_batch = tl.program_id(2)
    tile_id = tl.program_id(0)
    split_k_id = tl.program_id(1)

    HEADS_PER_REQ: tl.constexpr = kv_group_num * seq_len
    TILES_PER_GROUP: tl.constexpr = tl.cdiv(HEADS_PER_REQ, BLOCK_H)
    subtile_id = tile_id % TILES_PER_GROUP
    cur_kv_head = tile_id // TILES_PER_GROUP
    offs_h = subtile_id * BLOCK_H + tl.arange(0, BLOCK_H)
    cur_head = cur_kv_head * kv_group_num + offs_h % kv_group_num
    q_pos = offs_h // kv_group_num
    cur_token = cur_batch * seq_len + q_pos

    mask_h = cur_head < cur_kv_head * kv_group_num + kv_group_num
    mask_h = mask_h & (cur_token < cur_batch * seq_len + seq_len)
    mask_h = mask_h & (cur_head < num_heads_q)

    q_seqlen = 1
    kv_seqlen = tl.load(cache_seqlens_ptr + cur_batch)
    if kv_seqlen <= 0:
        return
    history_len = kv_seqlen - q_seqlen
    if alibi_slopes_ptr is not None:
        alibi_slopes = tl.load(alibi_slopes_ptr + cur_head, mask=mask_h, other=1.0) * tl_log2(math.e)
    else:
        alibi_slopes = None

    # initialize offsets
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    mask_d = offs_d < head_size
    offs_d = offs_d % head_size
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_dv = offs_dv < head_size_v
    offs_dv = offs_dv % head_size_v
    off_k = (cur_kv_head * stride_kh + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_kbs)
    off_v = (cur_kv_head * stride_vh + offs_dv[None, :] * stride_vd + offs_n[:, None] * stride_vbs)

    off_q = (cur_token[:, None] * stride_qbs + cur_head[:, None] * stride_qh + offs_d[None, :] * stride_qd)
    q = tl.load(q_ptr + off_q, mask=mask_h[:, None] & mask_d[None, :], other=0)

    k_ptrs = k_ptr + off_k
    v_ptrs = v_ptr + off_v

    if BLOCK_DMODEL1 != 0:
        offs_d1 = BLOCK_DMODEL + tl.arange(0, BLOCK_DMODEL1)
        mask_d1 = offs_d1 < head_size
        offs_d1 = offs_d1 % head_size
        off_q1 = (cur_token[:, None] * stride_qbs + cur_head[:, None] * stride_qh + offs_d1[None, :] * stride_qd)
        q1 = tl.load(q_ptr + off_q1, mask=mask_h[:, None] & mask_d1[None, :], other=0)
        off_k1 = (cur_kv_head * stride_kh + offs_d1[:, None] * stride_kd + offs_n[None, :] * stride_kbs)
        k1_ptrs = k_ptr + off_k1

    block_offset_ptrs = page_table_ptr + cur_batch * stride_boffb

    # initialize pointer to m and l
    m_i = tl.zeros([BLOCK_H], dtype=tl.float32) - float('inf')
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_DV], dtype=tl.float32)

    num_total_blocks = tl.cdiv(kv_seqlen, BLOCK_N)
    BLOCK_PER_CTA = tl.cdiv(num_total_blocks, SPLIT_K)
    kv_len_per_prog = BLOCK_PER_CTA * BLOCK_N
    loop_start = kv_len_per_prog * split_k_id
    loop_end = tl.minimum(loop_start + kv_len_per_prog, kv_seqlen)

    # load block offset
    # dirty
    start_block_id = loop_start // BLOCK_N
    if CAUSAL and seq_len > 1:
        q_kv_end = kv_seqlen - seq_len + q_pos
        mask_start = kv_seqlen - seq_len
        if window_size > 0:
            start_block_id = tl.maximum(mask_start - window_size, loop_start) // BLOCK_N
            kv_min_loc = tl.maximum(q_kv_end - window_size, 0)
    elif window_size > 0:
        start_block_id = tl.maximum(history_len - window_size, loop_start) // BLOCK_N
        kv_min_loc = tl.maximum(history_len - window_size, 0)

    loop_start = start_block_id * BLOCK_N
    if SUB_BLOCKS_PER_PAGE == 1:
        block_offset_ptrs += start_block_id
    for start_n in range(loop_start, loop_end, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        if SUB_BLOCKS_PER_PAGE == 1:
            b_offset = tl.load(block_offset_ptrs).to(tl.int64)
            block_offset_ptrs += 1
            k_slot_off = 0
            v_slot_off = 0
        else:
            tile_n = start_n // BLOCK_N
            page_id = tile_n // SUB_BLOCKS_PER_PAGE
            slot_in_page = (tile_n % SUB_BLOCKS_PER_PAGE) * BLOCK_N
            b_offset = tl.load(block_offset_ptrs + page_id).to(tl.int64)
            k_slot_off = slot_in_page * stride_kbs
            v_slot_off = slot_in_page * stride_vbs

        # -- compute qk ----
        k = tl.load(k_ptrs + b_offset * stride_kp + k_slot_off)
        if BLOCK_DMODEL1 != 0:
            k1 = tl.load(k1_ptrs + b_offset * stride_kp + k_slot_off)

        if shared_kv:
            v = k.trans(1, 0)
        else:
            v = tl.load(v_ptrs + b_offset * stride_vp + v_slot_off)

        qk = tl.zeros([BLOCK_H, BLOCK_N], dtype=tl.float32)
        qk += tl.dot(q, k)
        if BLOCK_DMODEL1 != 0:
            qk += tl.dot(q1, k1)
        qk *= sm_scale
        if logit_softcapping > 0.0:
            qk = qk / logit_softcapping
            qk = tanh(qk)
            qk = qk * logit_softcapping
        qk = qk * tl_log2(math.e)
        # NOTE: inf - inf = nan, and nan will leads to error
        if CAUSAL and seq_len > 1:
            if start_n + BLOCK_N > mask_start or window_size > 0:
                kv_pos = start_n + offs_n[None, :]
                qk_mask = q_kv_end[:, None] >= kv_pos
                if window_size > 0:
                    qk_mask = qk_mask & (kv_pos >= kv_min_loc[:, None])
                qk = tl.where(qk_mask, qk, -float('inf'))
        elif start_n + BLOCK_N > history_len or window_size > 0:
            qk_mask = history_len >= (start_n + offs_n)
            if window_size > 0:
                qk_mask = qk_mask & ((start_n + offs_n) >= kv_min_loc)
            qk = tl.where(
                qk_mask[None, :],
                qk,
                -float('inf'),
            )

        if alibi_slopes_ptr is not None:
            if CAUSAL and seq_len > 1:
                relative_pos = (q_kv_end[:, None] + 1) - start_n - offs_n[None, :]
            else:
                relative_pos = kv_seqlen - start_n - offs_n[None, :]
            bias = -tl.abs(relative_pos).to(tl.float32) * alibi_slopes[:, None]
            qk += bias

        # -- compute p, m_i and l_i
        m_i_new = tl.maximum(m_i, tl.max(qk, 1))
        if (CAUSAL and seq_len > 1) or window_size > 0:
            m_safe = tl.where(m_i_new > -float('inf'), m_i_new, 0.0)
            p = tl_exp2(qk - m_safe[:, None])
            alpha = tl_exp2(m_i - m_safe)
            acc = tl.where((m_i > -float('inf'))[:, None], acc * alpha[:, None], 0.0)
        else:
            p = tl_exp2(qk - m_i_new[:, None])
            alpha = tl_exp2(m_i - m_i_new)
            acc = acc * alpha[:, None]
        l_i_new = alpha * l_i + tl.sum(p, 1)

        # update acc
        p, v = _convert_pv(p, v)
        acc += tl.dot(p, v)
        # update m_i and l_i
        l_i = l_i_new
        m_i = m_i_new

    # Let the reducer launch while this kernel retires its scratch stores. The
    # reducer waits for the whole producer grid before reading the scratch.
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    # initialize pointers to output
    if loop_end > loop_start:
        off_acc = (cur_token[:, None] * stride_obs + split_k_id * stride_ok + cur_head[:, None] * stride_oh +
                   offs_dv[None, :] * stride_od)
        tl.store(acc_out_ptr + off_acc, acc, mask=mask_h[:, None] & mask_dv[None, :])

    off_meta = (cur_token * stride_obs + split_k_id * stride_ok + cur_head * stride_oh + head_size_v)
    tl.store(acc_out_ptr + off_meta, m_i, mask=mask_h)
    tl.store(acc_out_ptr + off_meta + 1, l_i, mask=mask_h)




@triton.jit
def _k4v2_k_centroid(idx3, head_size: tl.constexpr):
    """QJL4 K centroid lookup: 8 entries, pure register."""
    # Lloyd-Max 3-bit centroids at sigma=1
    S0: tl.constexpr = -2.1519456
    S1: tl.constexpr = -1.3439093
    S2: tl.constexpr = -0.7560052
    S3: tl.constexpr = -0.2450942
    S4: tl.constexpr =  0.2450942
    S5: tl.constexpr =  0.7560052
    S6: tl.constexpr =  1.3439093
    S7: tl.constexpr =  2.1519456
    sigma: tl.constexpr = 1.0 / tl.math.sqrt(head_size * 2.0)
    c = tl.where(idx3 < 4,
            tl.where(idx3 < 2,
                tl.where(idx3 == 0, S0, S1),
                tl.where(idx3 == 2, S2, S3)),
            tl.where(idx3 < 6,
                tl.where(idx3 == 4, S4, S5),
                tl.where(idx3 == 6, S6, S7)))
    return c * sigma


@triton.jit
def _k4v2_v_centroid(idx2, head_size_v: tl.constexpr):
    """MSE int2 V centroid lookup: 4 entries, pure register."""
    # Lloyd-Max 2-bit centroids at sigma=1
    S0: tl.constexpr = -1.5104176
    S1: tl.constexpr = -0.4527808
    S2: tl.constexpr =  0.4527808
    S3: tl.constexpr =  1.5104176
    sigma: tl.constexpr = 1.0 / tl.math.sqrt(head_size_v * 4.0)
    c = tl.where(idx2 < 2,
            tl.where(idx2 == 0, S0, S1),
            tl.where(idx2 == 2, S2, S3))
    return c * sigma


@triton.jit
def _fwd_grouped_split_quant_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    KScalesZeros,
    VScalesZeros,
    sm_scale,
    cache_seqlens_ptr,
    page_table_ptr,
    acc_out_ptr,
    alibi_slopes_ptr,
    stride_qbs: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kp: tl.constexpr,
    stride_kbs: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_vp: tl.constexpr,
    stride_vbs: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vd: tl.constexpr,
    stride_kszp: tl.constexpr,
    stride_kszbs: tl.constexpr,
    stride_kszh: tl.constexpr,
    stride_kszd: tl.constexpr,
    stride_vszp: tl.constexpr,
    stride_vszbs: tl.constexpr,
    stride_vszh: tl.constexpr,
    stride_vszd: tl.constexpr,
    quant_policy: tl.constexpr,
    stride_ok: tl.constexpr,
    stride_obs: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_od: tl.constexpr,
    stride_boffb,
    kv_group_num: tl.constexpr,
    seq_len: tl.constexpr,
    window_size: tl.constexpr,
    head_size: tl.constexpr,
    head_size_v: tl.constexpr,
    num_heads_q: tl.constexpr,
    logit_softcapping: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_DMODEL1: tl.constexpr,
    USE_PDL: tl.constexpr,
    CAUSAL: tl.constexpr = False,
    SUB_BLOCKS_PER_PAGE: tl.constexpr = 1,
):
    """First step kernel of split k attention.

    Args:
        stride_xp: stride of page num dim
        stride_xbs: stride of block size dim
        stride_h: stride of head num dim
        stride_d: stride of head size dim
    """
    cur_batch = tl.program_id(2)
    tile_id = tl.program_id(0)
    split_k_id = tl.program_id(1)

    HEADS_PER_REQ: tl.constexpr = kv_group_num * seq_len
    TILES_PER_GROUP: tl.constexpr = tl.cdiv(HEADS_PER_REQ, BLOCK_H)
    subtile_id = tile_id % TILES_PER_GROUP
    cur_kv_head = tile_id // TILES_PER_GROUP
    offs_h = subtile_id * BLOCK_H + tl.arange(0, BLOCK_H)
    cur_head = cur_kv_head * kv_group_num + offs_h % kv_group_num
    q_pos = offs_h // kv_group_num
    cur_token = cur_batch * seq_len + q_pos

    mask_h = cur_head < cur_kv_head * kv_group_num + kv_group_num
    mask_h = mask_h & (cur_token < cur_batch * seq_len + seq_len)
    mask_h = mask_h & (cur_head < num_heads_q)

    q_seqlen = 1
    kv_seqlen = tl.load(cache_seqlens_ptr + cur_batch)
    if kv_seqlen <= 0:
        return
    history_len = kv_seqlen - q_seqlen
    if alibi_slopes_ptr is not None:
        alibi_slopes = tl.load(alibi_slopes_ptr + cur_head, mask=mask_h, other=1.0) * tl_log2(math.e)
    else:
        alibi_slopes = None

    # initialize offsets
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dsz = tl.arange(0, 1)
    mask_d = offs_d < head_size
    offs_d = offs_d % head_size
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_dv = offs_dv < head_size_v
    offs_dv = offs_dv % head_size_v
    off_k = (cur_kv_head * stride_kh + offs_d[:, None] * stride_kd + offs_n[None, :] * stride_kbs)
    off_v = (cur_kv_head * stride_vh + offs_dv[None, :] * stride_vd + offs_n[:, None] * stride_vbs)
    off_ksz = (cur_kv_head * stride_kszh + offs_dsz[:, None] * stride_kszd + offs_n[None, :] * stride_kszbs)
    off_vsz = (cur_kv_head * stride_vszh + offs_dsz[None, :] * stride_vszd + offs_n[:, None] * stride_vszbs)

    off_q = (cur_token[:, None] * stride_qbs + cur_head[:, None] * stride_qh + offs_d[None, :] * stride_qd)
    q = tl.load(q_ptr + off_q, mask=mask_h[:, None] & mask_d[None, :], other=0)

    ksz_ptrs = KScalesZeros + off_ksz
    vsz_ptrs = VScalesZeros + off_vsz

    if BLOCK_DMODEL1 != 0:
        offs_d1 = BLOCK_DMODEL + tl.arange(0, BLOCK_DMODEL1)
        mask_d1 = offs_d1 < head_size
        offs_d1 = offs_d1 % head_size
        off_q1 = (cur_token[:, None] * stride_qbs + cur_head[:, None] * stride_qh + offs_d1[None, :] * stride_qd)
        q1 = tl.load(q_ptr + off_q1, mask=mask_h[:, None] & mask_d1[None, :], other=0)
        off_k1 = (cur_kv_head * stride_kh + offs_d1[:, None] * stride_kd + offs_n[None, :] * stride_kbs)

    block_offset_ptrs = page_table_ptr + cur_batch * stride_boffb

    # initialize pointer to m and l
    m_i = tl.zeros([BLOCK_H], dtype=tl.float32) - float('inf')
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    if quant_policy == Q_POLICY_INT4 or quant_policy == Q_POLICY_TURBO:
        packed_k_dim: tl.constexpr = head_size // 2

        # K: raw dim -> packed dim (two halves packed into one byte)
        raw_offs_dk = tl.arange(0, BLOCK_DMODEL)
        packed_offs_dk = raw_offs_dk % packed_k_dim
        shift_kd = (raw_offs_dk // packed_k_dim * 4)[:, None]
        off_k = (cur_kv_head * stride_kh
                + packed_offs_dk[:, None] * stride_kd
                + offs_n[None, :] * stride_kbs)

        if BLOCK_DMODEL1 != 0:
            raw_offs_dk1 = BLOCK_DMODEL + tl.arange(0, BLOCK_DMODEL1)
            packed_offs_dk1 = raw_offs_dk1 % packed_k_dim
            shift_k1d = (raw_offs_dk1 // packed_k_dim * 4)[:, None]
            off_k1 = (cur_kv_head * stride_kh
                    + packed_offs_dk1[:, None] * stride_kd
                    + offs_n[None, :] * stride_kbs)

        if quant_policy == Q_POLICY_TURBO:
            # V: packed dim = head_size_v, raw dim = head_size_v * 4
            raw_offs_dv = tl.arange(0, BLOCK_DV * 4)
            packed_offs_dv = raw_offs_dv % head_size_v
            shift_vd = (raw_offs_dv // head_size_v) * 2
            off_v = (cur_kv_head * stride_vh
                    + packed_offs_dv[None, :] * stride_vd
                    + offs_n[:, None] * stride_vbs)
            mask_dv = raw_offs_dv < (head_size_v * 4)
            offs_dv = raw_offs_dv
            acc = tl.zeros([BLOCK_H, BLOCK_DV * 4], dtype=tl.float32)
        else:
            # quant_policy == Q_POLICY_INT4, V is 4-bit, packed dim = head_size_v, raw dim = head_size_v * 2
            raw_offs_dv = tl.arange(0, BLOCK_DV * 2)
            packed_offs_dv = raw_offs_dv % head_size_v
            shift_vd = (raw_offs_dv // head_size_v) * 4
            off_v = (cur_kv_head * stride_vh
                    + packed_offs_dv[None, :] * stride_vd
                    + offs_n[:, None] * stride_vbs)
            mask_dv = raw_offs_dv < (head_size_v * 2)
            offs_dv = raw_offs_dv
            acc = tl.zeros([BLOCK_H, BLOCK_DV * 2], dtype=tl.float32)
    else:
        acc = tl.zeros([BLOCK_H, BLOCK_DV], dtype=tl.float32)

    num_total_blocks = tl.cdiv(kv_seqlen, BLOCK_N)
    BLOCK_PER_CTA = tl.cdiv(num_total_blocks, SPLIT_K)
    kv_len_per_prog = BLOCK_PER_CTA * BLOCK_N
    loop_start = kv_len_per_prog * split_k_id
    loop_end = tl.minimum(loop_start + kv_len_per_prog, kv_seqlen)

    # load block offset
    # dirty
    start_block_id = loop_start // BLOCK_N
    if CAUSAL and seq_len > 1:
        q_kv_end = kv_seqlen - seq_len + q_pos
        mask_start = kv_seqlen - seq_len
        if window_size > 0:
            start_block_id = tl.maximum(mask_start - window_size, loop_start) // BLOCK_N
            kv_min_loc = tl.maximum(q_kv_end - window_size, 0)
    elif window_size > 0:
        start_block_id = tl.maximum(history_len - window_size, loop_start) // BLOCK_N
        kv_min_loc = tl.maximum(history_len - window_size, 0)

    loop_start = start_block_id * BLOCK_N
    for start_n in range(loop_start, loop_end, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        if SUB_BLOCKS_PER_PAGE == 1:
            b_offset = tl.load(block_offset_ptrs + start_n // BLOCK_N).to(tl.int64)
            k_slot_off = 0
            v_slot_off = 0
            ksz_slot_off = 0
            vsz_slot_off = 0
        else:
            tile_n = start_n // BLOCK_N
            page_id = tile_n // SUB_BLOCKS_PER_PAGE
            slot_in_page = (tile_n % SUB_BLOCKS_PER_PAGE) * BLOCK_N
            b_offset = tl.load(block_offset_ptrs + page_id).to(tl.int64)
            k_slot_off = slot_in_page * stride_kbs
            v_slot_off = slot_in_page * stride_vbs
            ksz_slot_off = slot_in_page * stride_kszbs
            vsz_slot_off = slot_in_page * stride_vszbs

        # -- compute qk ----
        # k = tl.load(k_ptrs + b_offset * stride_kp)
        k = tl.load(k_ptr + off_k + b_offset * stride_kp + k_slot_off)
        if quant_policy == Q_POLICY_INT4 or quant_policy == Q_POLICY_TURBO:
            k = (k >> shift_kd) & 0x0F

        if quant_policy == Q_POLICY_TURBO:
            kmse_norm = tl.load(ksz_ptrs + b_offset * stride_kszp + ksz_slot_off)
            kqjl_norm = tl.load(ksz_ptrs + b_offset * stride_kszp + ksz_slot_off + stride_kszd)

            # k is 4-bit nibble: low 3 = mse_idx, high 1 = sign
            k_cent = _k4v2_k_centroid((k & 0x7), head_size)
            k_sign = ((k >> 3) & 0x1).to(tl.float32) * 2.0 - 1.0
            k = (kmse_norm * (k_cent + kqjl_norm * k_sign)).to(q.dtype)
        elif quant_policy == Q_POLICY_FP8:
            ks = tl.load(KScalesZeros).to(tl.float32)
            k = k.to(q.dtype)
        else:
            ks = tl.load(ksz_ptrs + b_offset * stride_kszp + ksz_slot_off)
            kz = tl.load(ksz_ptrs + b_offset * stride_kszp + ksz_slot_off + 1)
            k = ((k - kz) * ks).to(q.dtype)

        if BLOCK_DMODEL1 != 0:
            k1 = tl.load(k_ptr + off_k1 + b_offset * stride_kp + k_slot_off)
            if quant_policy == Q_POLICY_INT4 or quant_policy == Q_POLICY_TURBO:
                k1 = (k1 >> shift_k1d) & 0x0F

            if quant_policy == Q_POLICY_TURBO:
                kmse_norm = tl.load(ksz_ptrs + b_offset * stride_kszp + ksz_slot_off)
                kqjl_norm = tl.load(ksz_ptrs + b_offset * stride_kszp + ksz_slot_off + stride_kszd)

                k1_cent = _k4v2_k_centroid((k1 & 0x7), head_size)
                k1_sign = ((k1 >> 3) & 0x1).to(tl.float32) * 2.0 - 1.0
                k1 = (kmse_norm * (k1_cent + kqjl_norm * k1_sign)).to(q.dtype)
            elif quant_policy == Q_POLICY_FP8:
                k1 = k1.to(q.dtype)
            else:
                k1 = ((k1 - kz) * ks).to(q.dtype)

        # -- load / dequant v ----
        if quant_policy == Q_POLICY_TURBO:
            v = tl.load(v_ptr + off_v + b_offset * stride_vp + v_slot_off)
            v = (v >> shift_vd[None, :]) & 0x03
        elif quant_policy == Q_POLICY_INT4:
            v = tl.load(v_ptr + off_v + b_offset * stride_vp + v_slot_off)
            v = (v >> shift_vd[None, :]) & 0x0F
        else:
            v = tl.load(v_ptr + off_v + b_offset * stride_vp + v_slot_off)

        if quant_policy == Q_POLICY_TURBO:
            vs = tl.load(vsz_ptrs + b_offset * stride_vszp + vsz_slot_off)
            v = _k4v2_v_centroid(v, head_size_v)
            v = (v * vs).to(q.dtype)
        elif quant_policy == Q_POLICY_FP8:
            vs = tl.load(VScalesZeros).to(tl.float32)
            v = v.to(q.dtype)
        else:
            vs = tl.load(vsz_ptrs + b_offset * stride_vszp + vsz_slot_off)
            vz = tl.load(vsz_ptrs + b_offset * stride_vszp + vsz_slot_off + 1)
            v = ((v - vz) * vs).to(q.dtype)

        # -- compute qk ----
        qk = tl.zeros([BLOCK_H, BLOCK_N], dtype=tl.float32)
        qk += tl.dot(q, k)
        if BLOCK_DMODEL1 != 0:
            qk += tl.dot(q1, k1)
        if quant_policy == Q_POLICY_FP8:
            qk *= ks
        qk *= sm_scale
        if logit_softcapping > 0.0:
            qk = qk / logit_softcapping
            qk = tanh(qk)
            qk = qk * logit_softcapping
        qk = qk * tl_log2(math.e)
        # NOTE: inf - inf = nan, and nan will leads to error
        if CAUSAL and seq_len > 1:
            if start_n + BLOCK_N > mask_start or window_size > 0:
                kv_pos = start_n + offs_n[None, :]
                qk_mask = q_kv_end[:, None] >= kv_pos
                if window_size > 0:
                    qk_mask = qk_mask & (kv_pos >= kv_min_loc[:, None])
                qk = tl.where(qk_mask, qk, -float('inf'))
        elif start_n + BLOCK_N > history_len or window_size > 0:
            qk_mask = history_len >= (start_n + offs_n)
            if window_size > 0:
                qk_mask = qk_mask & ((start_n + offs_n) >= kv_min_loc)
            qk = tl.where(
                qk_mask[None, :],
                qk,
                -float('inf'),
            )

        if alibi_slopes_ptr is not None:
            if CAUSAL and seq_len > 1:
                relative_pos = (q_kv_end[:, None] + 1) - start_n - offs_n[None, :]
            else:
                relative_pos = kv_seqlen - start_n - offs_n[None, :]
            bias = -tl.abs(relative_pos).to(tl.float32) * alibi_slopes[:, None]
            qk += bias

        # -- compute p, m_i and l_i
        m_i_new = tl.maximum(m_i, tl.max(qk, 1))
        if (CAUSAL and seq_len > 1) or window_size > 0:
            m_safe = tl.where(m_i_new > -float('inf'), m_i_new, 0.0)
            p = tl_exp2(qk - m_safe[:, None])
            alpha = tl_exp2(m_i - m_safe)
            acc = tl.where((m_i > -float('inf'))[:, None], acc * alpha[:, None], 0.0)
        else:
            p = tl_exp2(qk - m_i_new[:, None])
            alpha = tl_exp2(m_i - m_i_new)
            acc = acc * alpha[:, None]
        l_i_new = alpha * l_i + tl.sum(p, 1)

        # update acc
        if quant_policy == Q_POLICY_FP8:
            p = p * vs
        p, v = _convert_pv(p, v)
        acc += tl.dot(p, v)
        # update m_i and l_i
        l_i = l_i_new
        m_i = m_i_new

    # Let the reducer launch while this kernel retires its scratch stores. The
    # reducer waits for the whole producer grid before reading the scratch.
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()

    # initialize pointers to output
    if loop_end > loop_start:
        off_acc = (cur_token[:, None] * stride_obs + split_k_id * stride_ok + cur_head[:, None] * stride_oh +
                   offs_dv[None, :] * stride_od)
        tl.store(acc_out_ptr + off_acc, acc, mask=mask_h[:, None] & mask_dv[None, :])

    if quant_policy == Q_POLICY_INT4:
        off_meta = (cur_token * stride_obs + split_k_id * stride_ok + cur_head * stride_oh + head_size_v * 2)
    elif quant_policy == Q_POLICY_TURBO:
        off_meta = (cur_token * stride_obs + split_k_id * stride_ok + cur_head * stride_oh + head_size_v * 4)
    else:
        off_meta = (cur_token * stride_obs + split_k_id * stride_ok + cur_head * stride_oh + head_size_v)
    tl.store(acc_out_ptr + off_meta, m_i, mask=mask_h)
    tl.store(acc_out_ptr + off_meta + 1, l_i, mask=mask_h)


@triton.jit
def _reduce_split_kernel(
    acc_ptr,
    out_ptr,
    sinks_ptr,
    lse_ptr,
    cache_seqlens_ptr,
    stride_ak,
    stride_abs,
    stride_ah,
    stride_ad,
    stride_obs,
    stride_oh,
    stride_od,
    head_size_v: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    USE_PDL: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    SEQ_LEN: tl.constexpr,
):
    """Second step kernel of split k attention."""
    cur_batch = tl.program_id(1)
    cur_head = tl.program_id(0)

    # Apply the scalar batch/head offsets before constructing the K x DV
    # tensor offsets. Broadcasting the scalar base into that tensor can make
    # Triton miscompile 128 x 128 reductions when launched with two warps.
    acc_ptr += cur_batch * stride_abs + cur_head * stride_ah
    out_ptr += cur_batch * stride_obs + cur_head * stride_oh

    # initialize offsets
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_k = tl.arange(0, SPLIT_K)
    mask_dv = offs_dv < head_size_v

    offs_acc = offs_k[:, None] * stride_ak + offs_dv[None, :] * stride_ad
    offs_mi = stride_ak * offs_k + head_size_v

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    # Empty rows (e.g. padded CUDA-graph slots with kv_seqlen == 0 or empty
    # DCP shards) exit the producer before writing split scratch. Never read it.
    if tl.load(cache_seqlens_ptr + cur_batch // SEQ_LEN) <= 0:
        tl.store(out_ptr + offs_dv * stride_od, 0.0, mask=mask_dv)
        if lse_ptr is not None:
            tl.store(lse_ptr + cur_batch * NUM_HEADS + cur_head, -float('inf'))
        return

    m_k = tl.load(acc_ptr + offs_mi)
    l_k = tl.load(acc_ptr + offs_mi + 1)
    # (m_k[:, None] > -float('inf')) produce invalid mask for triton 3.5.1
    acc_k = tl.load(acc_ptr + offs_acc, mask=mask_dv[None, :] & (m_k > -float('inf'))[:, None], other=0.0)

    m_max = tl.max(m_k, 0)
    has_valid = m_max > -float('inf')
    m_max_safe = tl.where(has_valid, m_max, 0.0)
    alpha = tl_exp2(m_k - m_max_safe)
    acc_k = acc_k * alpha[:, None]
    l_k = l_k * alpha

    acc = tl.sum(acc_k, 0)
    l_sum = tl.sum(l_k, 0)

    if sinks_ptr is not None:
        sink = tl.load(sinks_ptr + cur_head).to(l_sum.dtype)
        l_sum = tl.where(has_valid, l_sum + tl.exp2(sink * tl_log2(math.e) - m_max_safe), l_sum)
    if lse_ptr is not None:
        # Split accumulators use log2; the DCP merge consumes natural-log LSE.
        lse = tl.where(has_valid, (m_max_safe + tl_log2(l_sum)) / tl_log2(math.e), -float('inf'))
        tl.store(lse_ptr + cur_batch * NUM_HEADS + cur_head, lse)
    acc = acc / (l_sum + 1e-10)

    out_offs = offs_dv * stride_od
    tl.store(out_ptr + out_offs, acc, mask=mask_dv)


@triton.jit
def _convert_pv(p, v):
    """Convert pv."""
    p = p.to(v.dtype)
    return p, v


def _kernel_meta_default(BLOCK_DMODEL: int, BLOCK_H: int, BLOCK_N: int = 64,
                         BLOCK_DMODEL1: int = 0, BLOCK_DV: int = 0):
    """Kernel meta default for pre-Ampere GPUs (SM70/SM75)."""
    # Estimate one FP16 K+K1+V stage in bytes (including split head dims such
    # as head_dim=192 -> 128+64 and BLOCK_DV=256). Keep num_stages=1 once a
    # single stage exceeds 16 KB so two stages stay within Turing's 48/64 KB cap.
    dv = BLOCK_DV if BLOCK_DV > 0 else BLOCK_DMODEL
    stage_bytes = (BLOCK_DMODEL + BLOCK_DMODEL1 + dv) * BLOCK_N * 2
    num_stages = 1 if stage_bytes > 16384 else 2
    return 4, num_stages


def _kernel_meta_sm8x(BLOCK_DMODEL: int, BLOCK_H: int):
    """Kernel meta for Ampere and Ada."""
    num_stages = 2
    if BLOCK_DMODEL * BLOCK_H > 8192:
        num_warps = 8
    else:
        num_warps = 4
    return num_warps, num_stages


def _kernel_meta_sm9x(BLOCK_DMODEL: int, BLOCK_H: int):
    """Kernel meta for Hopper and newer architectures."""
    num_warps = 4
    if BLOCK_DMODEL * BLOCK_H > 4096:
        num_stages = 2
    else:
        num_stages = 3
    return num_warps, num_stages


def _get_split_k(device_idx: int, head_grid: int, batch_size: int, num_warps: int):
    """Get split k."""
    props = get_device_props(device_idx)
    num_sm = props['multi_processor_count']
    # estimated occupancy 12.5%
    warps_per_sm = props['warps_per_sm'] // 8
    cta_per_sm = triton.cdiv(warps_per_sm, num_warps)
    cta_per_device = num_sm * cta_per_sm

    SPLIT_K = triton.cdiv(cta_per_device // head_grid, triton.next_power_of_2(batch_size))
    SPLIT_K = 1 << (SPLIT_K.bit_length() - 1)
    max_split = 1 << (num_sm.bit_length() - 1)
    SPLIT_K = max(min(SPLIT_K, max_split), 4)
    return SPLIT_K


def _get_block_d(head_dim_k: int, head_dim_v: int):
    """Get the padded K and V block dimensions."""
    block_dk = triton.next_power_of_2(head_dim_k)
    block_dk1 = 0
    if block_dk != head_dim_k:
        block_dk //= 2
        block_dk1 = max(16, triton.next_power_of_2(head_dim_k - block_dk))
    block_dv = triton.next_power_of_2(head_dim_v)
    return block_dk, block_dk1, block_dv


@triton.jit
def _bar_sync():
    """CTA-internal barrier (__syncthreads equivalent via PTX bar.sync 0)."""
    tl.inline_asm_elementwise(
        'bar.sync 0;', '=r', [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _fused_reduce_hadamard_kernel(
    acc_ptr,
    out_ptr,
    sinks_ptr,
    cache_seqlens_ptr,
    stride_ak,
    stride_abs,
    stride_ah,
    stride_ad,
    stride_obs,
    stride_oh,
    stride_od,
    head_size_v: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    LOG2_DV: tl.constexpr,
    USE_PDL: tl.constexpr,
    SEQ_LEN: tl.constexpr,
):
    """Fused split-K reduce + inverse Hadamard transform for TURBO_QUANT.

    Reuses acc_ptr[batch, head, 0, :BLOCK_DV] as float32 scratch for butterfly. Zero extra memory allocation.
    """
    cur_batch = tl.program_id(1)
    cur_head = tl.program_id(0)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_k = tl.arange(0, SPLIT_K)
    mask_dv = offs_dv < head_size_v

    offs_acc = (cur_batch * stride_abs + cur_head * stride_ah
                + offs_k[:, None] * stride_ak + offs_dv[None, :] * stride_ad)
    offs_mi = (cur_batch * stride_abs + cur_head * stride_ah
               + stride_ak * offs_k + head_size_v)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    if tl.load(cache_seqlens_ptr + cur_batch // SEQ_LEN) <= 0:
        tl.store(out_ptr + cur_batch * stride_obs + cur_head * stride_oh + offs_dv * stride_od, 0.0, mask=mask_dv)
        return

    m_k = tl.load(acc_ptr + offs_mi)
    l_k = tl.load(acc_ptr + offs_mi + 1)
    acc_k = tl.load(acc_ptr + offs_acc,
                    mask=mask_dv[None, :] & (m_k > -float('inf'))[:, None],
                    other=0.0)

    m_max = tl.max(m_k, 0)
    has_valid = m_max > -float('inf')
    m_max_safe = tl.where(has_valid, m_max, 0.0)
    alpha = tl_exp2(m_k - m_max_safe)
    acc_k = acc_k * alpha[:, None]
    l_k = l_k * alpha
    acc = tl.sum(acc_k, 0)
    l_sum = tl.sum(l_k, 0)

    if sinks_ptr is not None:
        sink = tl.load(sinks_ptr + cur_head).to(l_sum.dtype)
        l_sum = tl.where(has_valid, l_sum + tl.exp2(sink * tl_log2(math.e) - m_max_safe), l_sum)

    acc = acc / (l_sum + 1e-10)

    # Walsh-Hadamard butterfly via acc buffer as float32 scratch
    scratch_base = cur_batch * stride_abs + cur_head * stride_ah
    scratch_ptrs = acc_ptr + scratch_base + offs_dv * stride_ad

    for s in tl.static_range(LOG2_DV):
        tl.atomic_xchg(scratch_ptrs, acc, mask=mask_dv)
        _bar_sync()
        partner = offs_dv ^ (1 << s)
        partner_ptrs = acc_ptr + scratch_base + partner * stride_ad
        partner_val = tl.load(partner_ptrs, mask=mask_dv)
        is_even = (offs_dv & (1 << s)) == 0
        acc = tl.where(is_even, acc + partner_val, partner_val - acc)
        _bar_sync()

    INV_SQRT_D: tl.constexpr = 1.0 / (head_size_v ** 0.5)
    acc = acc * INV_SQRT_D

    out_offs = cur_batch * stride_obs + cur_head * stride_oh + offs_dv * stride_od
    tl.store(out_ptr + out_offs, acc, mask=mask_dv)


def flash_attn_with_kvcache(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    cache_seqlens: Tensor,
    page_table: Tensor,
    cu_seqlens_q: Tensor = None,  # not used, for align with fa
    max_seqlen_q: int = None,
    softmax_scale: float = None,
    causal: bool = False,
    window_size: int = None,
    softcap: float = None,
    scheduler_metadata: Tensor = None,  # not used, for align with fa
    # args not in fa
    alibi_slopes: Tensor = None,
    k_scales_zeros: Tensor = None,
    v_scales_zeros: Tensor = None,
    quant_policy: QuantPolicy = QuantPolicy.NONE,
    sinks: Tensor = None,
    kv_layout: str = 'bshd',
    return_lse: bool = False,
):
    """Paged Attention forward.

    Note that this kernel is decoding-only

    Args:
        k_scales_zeros: Per-token scale/zero metadata for int KV cache, or
            per-tensor key scale for per-tensor FP8 KV cache.
        v_scales_zeros: Per-token scale/zero metadata for int KV cache, or
            per-tensor value scale for per-tensor FP8 KV cache.
        return_lse: Return ``(output, lse)`` with natural-log FP32 LSE shaped
            [tokens, heads]. Empty cache rows return zero output and -inf LSE.
    """

    if return_lse and quant_policy == QuantPolicy.TURBO_QUANT:
        raise NotImplementedError('TurboQuant paged attention does not return LSE')
    if kv_layout == 'bshd':
        b_dim, s_dim, h_dim, d_dim = (0, 1, 2, 3)
    elif kv_layout == 'bhsd':
        b_dim, s_dim, h_dim, d_dim = (0, 2, 1, 3)
    else:
        raise RuntimeError('Unsupported layout.')

    if window_size is None:
        window_size = -1
    elif isinstance(window_size, Sequence):
        window_size = window_size[0]

    if softcap is None:
        softcap = -1.0

    shared_kv = k_cache.data_ptr() == v_cache.data_ptr()

    # quant42 K/V have different semantics and meta shape, should not share buffer
    if quant_policy == QuantPolicy.TURBO_QUANT:
        assert not shared_kv, 'quant_policy==42 does not support shared_kv'

    # shape constraints
    Lq, Lk, Lv = q.shape[-1], k_cache.shape[d_dim], v_cache.shape[d_dim]
    if quant_policy == QuantPolicy.INT4 or quant_policy == QuantPolicy.TURBO_QUANT:
        # K uses 4-bit: Lq == Lk * 2
        # For quant_policy==QuantPolicy.TURBO_QUANT, V uses 2-bit: raw V dim == Lv * 4
        assert Lq == Lk * 2
        if quant_policy == QuantPolicy.TURBO_QUANT:
            o = q.new_empty(q.shape[:-1] + (Lv * 4, ))
        else:
            o = q.new_empty(q.shape[:-1] + (Lv * 2, ))
    else:
        assert Lq == Lk
        o = q.new_empty(q.shape[:-1] + (Lv, ))

    # quant_policy == QuantPolicy.TURBO_QUANT: interpret as
    #   - K: QJL4 = 3bit MSE centroid + 1bit QJL sign
    #   - V: TurboQuant MSE int2
    # Implementation:
    #   - q rotated outside Triton
    #   - K dequant as mse_norm * (centroid[idx3] + qjl_norm * sign)
    #   - V dequant as norm * centroid[idx2]
    #   - output inverse-rotated because V is still rotated before caching
    if quant_policy == QuantPolicy.TURBO_QUANT:
        real_k_dim = Lq
        real_v_dim = Lv * 4
        if real_k_dim & (real_k_dim - 1) != 0:
            raise ValueError(f'TurboQuant requires power-of-2 K/Q head dim, got {real_k_dim}')
        if real_v_dim & (real_v_dim - 1) != 0:
            raise ValueError(f'TurboQuant requires power-of-2 V head dim, got {real_v_dim}')

        # Rotate query into the same domain as quantized K/V
        q = hadamard_rotate(q)

    if softmax_scale is None:
        softmax_scale = 1.0 / (Lq**0.5)
    batch, head = cache_seqlens.shape[0], q.shape[-2]
    num_tokens = q.shape[-3]
    num_kv_heads = k_cache.shape[h_dim]
    kv_group_num = head // num_kv_heads

    if sinks is not None:
        assert sinks.is_contiguous()
        assert sinks.numel() == head

    page_size = k_cache.size(s_dim)
    assert page_size >= 16
    if Lq > 512 and page_size > 32:
        logger.warning(f'`head_dim={Lq}` and `block_size={page_size}` '
                       'might leads to bad performance. '
                       'Please reduce `block_size`.')

    valid = num_tokens % batch == 0
    assert valid, 'we only support decoding paged attention.'
    seq_len = num_tokens // batch
    if max_seqlen_q is not None:
        assert max_seqlen_q == seq_len, 'we only support decoding paged attention.'

    device_props = get_device_props(q.device.index)
    nv_cap = device_props['compute_capability']

    BLOCK_DMODEL, BLOCK_DMODEL1, BLOCK_DV = _get_block_d(Lq, Lv)
    eff_dv = BLOCK_DV * (2 if quant_policy == QuantPolicy.INT4 else 4 if quant_policy == QuantPolicy.TURBO_QUANT else 1)
    total_d = max(BLOCK_DMODEL + BLOCK_DMODEL1, eff_dv)
    BLOCK = page_size
    if nv_cap[0] < 8:
        # Sub-tile large KV pages on pre-Ampere GPUs (SM70/SM75) so K+V+Q tiles
        # stay within the 48 KB default shared-memory limit (e.g. head_dim=256
        # with block_size=64 -> BLOCK=32; head_dim=128 with block_size=128 -> 64).
        while BLOCK > 32 and BLOCK % 2 == 0 and total_d * BLOCK >= 16384:
            BLOCK //= 2
    sub_blocks_per_page = page_size // BLOCK

    HEADS_PER_REQ = kv_group_num * seq_len
    BLOCK_H = max(16, min(BLOCK, triton.next_power_of_2(HEADS_PER_REQ)))
    if nv_cap[0] < 8 and total_d * BLOCK >= 8192:
        BLOCK_H = 16
    TILES_PER_GROUP = triton.cdiv(HEADS_PER_REQ, BLOCK_H)
    grid_1 = TILES_PER_GROUP * num_kv_heads
    if nv_cap[0] < 8:
        num_warps, num_stages = _kernel_meta_default(BLOCK_DMODEL, BLOCK_H, BLOCK, BLOCK_DMODEL1, eff_dv)
    elif nv_cap[0] < 9:
        num_warps, num_stages = _kernel_meta_sm8x(BLOCK_DMODEL, BLOCK_H)
    else:
        num_warps, num_stages = _kernel_meta_sm9x(BLOCK_DMODEL, BLOCK_H)

    is_fp8_scalar = quant_policy in (QuantPolicy.FP8, QuantPolicy.FP8_E5M2)
    SPLIT_K = _get_split_k(q.device.index, grid_1, batch, num_warps)
    use_pdl = is_cuda() and nv_cap[0] >= 9
    pdl_launch = {'launch_pdl': True} if use_pdl else {}

    if quant_policy == QuantPolicy.INT4 or quant_policy == QuantPolicy.TURBO_QUANT:
        acc = q.new_empty(num_tokens, head, SPLIT_K, o.shape[-1] + 2, dtype=torch.float32)
    else:
        acc = q.new_empty(num_tokens, head, SPLIT_K, Lv + 2, dtype=torch.float32)

    grid = (
        grid_1,
        SPLIT_K,
        batch,
    )

    if quant_policy != QuantPolicy.NONE:
        if is_fp8_scalar:
            assert k_scales_zeros is not None, 'FP8 KV cache requires k scale.'
            assert v_scales_zeros is not None, 'FP8 KV cache requires v scale.'
            k_scales_arg = k_scales_zeros
            v_scales_arg = v_scales_zeros
            stride_kszp = stride_kszbs = stride_kszh = stride_kszd = 0
            stride_vszp = stride_vszbs = stride_vszh = stride_vszd = 0
            triton_quant_policy = QuantPolicy.FP8
        else:
            k_scales_arg = k_scales_zeros
            v_scales_arg = v_scales_zeros
            stride_kszp = k_scales_zeros.stride(b_dim)
            stride_kszbs = k_scales_zeros.stride(s_dim)
            stride_kszh = k_scales_zeros.stride(h_dim)
            stride_kszd = k_scales_zeros.stride(d_dim)
            stride_vszp = v_scales_zeros.stride(b_dim)
            stride_vszbs = v_scales_zeros.stride(s_dim)
            stride_vszh = v_scales_zeros.stride(h_dim)
            stride_vszd = v_scales_zeros.stride(d_dim)
            triton_quant_policy = quant_policy
        _fwd_grouped_split_quant_kernel[grid](q,
                                              k_cache,
                                              v_cache,
                                              k_scales_arg,
                                              v_scales_arg,
                                              softmax_scale,
                                              cache_seqlens,
                                              page_table,
                                              acc,
                                              alibi_slopes,
                                              stride_qbs=q.stride(-3),
                                              stride_qh=q.stride(-2),
                                              stride_qd=q.stride(-1),
                                              stride_kp=k_cache.stride(b_dim),
                                              stride_kbs=k_cache.stride(s_dim),
                                              stride_kh=k_cache.stride(h_dim),
                                              stride_kd=k_cache.stride(d_dim),
                                              stride_vp=v_cache.stride(b_dim),
                                              stride_vbs=v_cache.stride(s_dim),
                                              stride_vh=v_cache.stride(h_dim),
                                              stride_vd=v_cache.stride(d_dim),
                                              stride_kszp=stride_kszp,
                                              stride_kszbs=stride_kszbs,
                                              stride_kszh=stride_kszh,
                                              stride_kszd=stride_kszd,
                                              stride_vszp=stride_vszp,
                                              stride_vszbs=stride_vszbs,
                                              stride_vszh=stride_vszh,
                                              stride_vszd=stride_vszd,
                                              quant_policy=triton_quant_policy,
                                              stride_ok=acc.stride(-2),
                                              stride_obs=acc.stride(-4),
                                              stride_oh=acc.stride(-3),
                                              stride_od=acc.stride(-1),
                                              stride_boffb=page_table.stride(0),
                                              kv_group_num=kv_group_num,
                                              seq_len=seq_len,
                                              window_size=window_size,
                                              head_size=Lq,
                                              head_size_v=Lv,
                                              num_heads_q=head,
                                              logit_softcapping=softcap,
                                              SPLIT_K=SPLIT_K,
                                              BLOCK_DMODEL=BLOCK_DMODEL,
                                              BLOCK_DV=BLOCK_DV,
                                              BLOCK_N=BLOCK,
                                              BLOCK_H=BLOCK_H,
                                              BLOCK_DMODEL1=BLOCK_DMODEL1,
                                              USE_PDL=use_pdl,
                                              CAUSAL=bool(causal and seq_len > 1),
                                              SUB_BLOCKS_PER_PAGE=sub_blocks_per_page,
                                              num_warps=num_warps,
                                              num_stages=num_stages)

    else:
        _fwd_grouped_split_kernel[grid](q,
                                        k_cache,
                                        v_cache,
                                        softmax_scale,
                                        cache_seqlens,
                                        page_table,
                                        acc,
                                        alibi_slopes,
                                        stride_qbs=q.stride(-3),
                                        stride_qh=q.stride(-2),
                                        stride_qd=q.stride(-1),
                                        stride_kp=k_cache.stride(b_dim),
                                        stride_kbs=k_cache.stride(s_dim),
                                        stride_kh=k_cache.stride(h_dim),
                                        stride_kd=k_cache.stride(d_dim),
                                        stride_vp=v_cache.stride(b_dim),
                                        stride_vbs=v_cache.stride(s_dim),
                                        stride_vh=v_cache.stride(h_dim),
                                        stride_vd=v_cache.stride(d_dim),
                                        stride_ok=acc.stride(-2),
                                        stride_obs=acc.stride(-4),
                                        stride_oh=acc.stride(-3),
                                        stride_od=acc.stride(-1),
                                        stride_boffb=page_table.stride(0),
                                        kv_group_num=kv_group_num,
                                        seq_len=seq_len,
                                        window_size=window_size,
                                        head_size=Lk,
                                        head_size_v=Lv,
                                        num_heads_q=head,
                                        logit_softcapping=softcap,
                                        shared_kv=shared_kv,
                                        SPLIT_K=SPLIT_K,
                                        BLOCK_DMODEL=BLOCK_DMODEL,
                                        BLOCK_DV=BLOCK_DV,
                                        BLOCK_N=BLOCK,
                                        BLOCK_H=BLOCK_H,
                                        BLOCK_DMODEL1=BLOCK_DMODEL1,
                                        USE_PDL=use_pdl,
                                        CAUSAL=bool(causal and seq_len > 1),
                                        SUB_BLOCKS_PER_PAGE=sub_blocks_per_page,
                                        num_warps=num_warps,
                                        num_stages=num_stages)

    num_warps = 2
    grid = (head, num_tokens)
    lse = torch.empty((num_tokens, head), device=q.device, dtype=torch.float32) if return_lse else None
    if quant_policy == QuantPolicy.INT4:
        Lv *= 2
        BLOCK_DV *= 2
    elif quant_policy == QuantPolicy.TURBO_QUANT:
        Lv *= 4
        BLOCK_DV *= 4

    if quant_policy == QuantPolicy.TURBO_QUANT:
        LOG2_DV = int(math.log2(BLOCK_DV))
        _fused_reduce_hadamard_kernel[grid](acc,
                                            o,
                                            sinks,
                                            cache_seqlens,
                                            stride_ak=acc.stride(2),
                                            stride_abs=acc.stride(0),
                                            stride_ah=acc.stride(1),
                                            stride_ad=acc.stride(3),
                                            stride_obs=o.stride(0),
                                            stride_oh=o.stride(1),
                                            stride_od=o.stride(2),
                                            SPLIT_K=SPLIT_K,
                                            head_size_v=Lv,
                                            BLOCK_DV=BLOCK_DV,
                                            LOG2_DV=LOG2_DV,
                                            USE_PDL=use_pdl,
                                            SEQ_LEN=seq_len,
                                            num_warps=num_warps,
                                            num_stages=1,
                                            **pdl_launch)
    else:
        _reduce_split_kernel[grid](acc,
                                   o,
                                   sinks,
                                   lse,
                                   cache_seqlens,
                                   stride_ak=acc.stride(2),
                                   stride_abs=acc.stride(0),
                                   stride_ah=acc.stride(1),
                                   stride_ad=acc.stride(3),
                                   stride_obs=o.stride(0),
                                   stride_oh=o.stride(1),
                                   stride_od=o.stride(2),
                                   SPLIT_K=SPLIT_K,
                                   head_size_v=Lv,
                                   BLOCK_DV=BLOCK_DV,
                                   USE_PDL=use_pdl,
                                   NUM_HEADS=head,
                                   SEQ_LEN=seq_len,
                                   num_warps=num_warps,
                                   num_stages=1,
                                   **pdl_launch)
    return (o, lse) if return_lse else o
