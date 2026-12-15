# Copyright (c) OpenMMLab. All rights reserved.
"""Fused width-four depthwise convolution and GDN prefill input preparation."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .causal_conv1d import _export_conv_history
from .indexed_chunk_gated_delta import indexed_chunk_gated_delta_rule


@triton.jit(do_not_specialize=['length', 'UNITS'])
def _conv_prepare(
    x,
    weight,
    history,
    row_ids,
    starts,
    input_ids,
    b,
    a,
    dt,
    a_scale,
    q_out,
    k_out,
    v_out,
    beta_out,
    g_out,
    length,
    SX: tl.constexpr,
    SH0: tl.constexpr,
    SH1: tl.constexpr,
    SH2: tl.constexpr,
    SB: tl.constexpr,
    SA: tl.constexpr,
    UNITS,
    H: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    EXPAND_QK: tl.constexpr = True,
):
    t_base = tl.program_id(0) * BT
    head = tl.program_id(1)
    t = t_base + tl.arange(0, BT)
    d = tl.arange(0, D)
    c = head * D + d

    in_bounds_tile = (t_base >= 3) & (t_base + BT <= length)
    r_lo = tl.load(row_ids + t_base - 3, mask=in_bounds_tile, other=-1)
    r_hi = tl.load(row_ids + t_base + BT - 1, mask=in_bounds_tile, other=-2)
    interior_unmasked = in_bounds_tile & (r_lo == r_hi)

    acc = tl.full((BT, D), 0, tl.float32)
    if interior_unmasked:
        for tap in tl.static_range(4):
            z = tl.load(x + (t + tap - 3)[:, None] * SX + c[None, :])
            w = tl.load(weight + 4 * c + tap)
            acc = tl.fma(z.to(tl.float32), w[None, :].to(tl.float32), acc)
        conv = (tl.sigmoid(acc) * acc).to(tl.bfloat16)
        if head < 2 * H:
            raw = conv.to(tl.float32)
            normalized = raw * (1.0 / tl.sqrt(tl.sum(raw * raw, 1) + 1e-6))[:, None]
            target = q_out if head < H else k_out
            src_head = head if head < H else head - H
            if EXPAND_QK:
                base = t[:, None] * (H * R * D) + src_head * (R * D) + d[None, :]
                for rep in tl.static_range(R):
                    tl.store(target + base + rep * D, normalized)
            else:
                base = t[:, None] * (H * D) + src_head * D + d[None, :]
                tl.store(target + base, normalized)
        else:
            v_head = head - 2 * H
            tl.store(v_out + t[:, None] * (H * R * D) + v_head * D + d[None, :], conv)
            gate = tl.load(a + t * SA + v_head).to(tl.float32)
            decay = gate + tl.load(dt + v_head).to(tl.float32)
            log_decay = tl.load(a_scale + v_head).to(tl.float32) * tl.where(
                decay > 20.0, decay, libdevice.log1p(libdevice.exp(decay)))
            beta = tl.sigmoid(tl.load(b + t * SB + v_head).to(tl.float32))
            tl.store(beta_out + t * (H * R) + v_head, beta)
            tl.store(g_out + t * (H * R) + v_head, log_decay)
    else:
        active = t < length
        row = tl.load(row_ids + t, active, other=0)
        start = tl.load(starts + row, active, other=0)
        distance = t - start
        slot = tl.load(input_ids + row, active, other=0)
        for tap in tl.static_range(4):
            from_x = distance + tap >= 3
            z = tl.load(x + (t + tap - 3)[:, None] * SX + c[None, :], (active & from_x)[:, None], other=0)
            if tap < 3:
                past = tl.load(
                    history + slot[:, None].to(tl.int64) * SH0 + c[None, :] * SH1 + (distance + tap)[:, None] * SH2,
                    (active & ~from_x & (slot >= 0) & (slot < UNITS))[:, None],
                    other=0,
                )
                z = tl.where(from_x[:, None], z, past)
            w = tl.load(weight + 4 * c + tap)
            acc = tl.fma(z.to(tl.float32), w[None, :].to(tl.float32), acc)
        conv = (tl.sigmoid(acc) * acc).to(tl.bfloat16)
        if head < 2 * H:
            raw = conv.to(tl.float32)
            normalized = raw * (1.0 / tl.sqrt(tl.sum(raw * raw, 1) + 1e-6))[:, None]
            target = q_out if head < H else k_out
            src_head = head if head < H else head - H
            if EXPAND_QK:
                base = t[:, None] * (H * R * D) + src_head * (R * D) + d[None, :]
                for rep in tl.static_range(R):
                    tl.store(target + base + rep * D, normalized, active[:, None])
            else:
                base = t[:, None] * (H * D) + src_head * D + d[None, :]
                tl.store(target + base, normalized, active[:, None])
        else:
            v_head = head - 2 * H
            tl.store(v_out + t[:, None] * (H * R * D) + v_head * D + d[None, :], conv, active[:, None])
            gate = tl.load(a + t * SA + v_head, active, other=0).to(tl.float32)
            decay = gate + tl.load(dt + v_head).to(tl.float32)
            log_decay = tl.load(a_scale + v_head).to(tl.float32) * tl.where(
                decay > 20.0, decay, libdevice.log1p(libdevice.exp(decay)))
            beta = tl.sigmoid(tl.load(b + t * SB + v_head, active, other=0).to(tl.float32))
            tl.store(beta_out + t * (H * R) + v_head, beta, active)
            tl.store(g_out + t * (H * R) + v_head, log_decay, active)


def conv_prepare(x, weight, history, row_ids, starts, input_ids, b, a, dt, a_scale, *, head_dim, ratio, expand_qk=True):
    """Return contiguous Q/K, V, beta and log-decay for one packed prefill."""
    _, length, channels = x.shape
    heads = channels // ((2 + ratio) * head_dim)
    qk_heads = heads * ratio if expand_qk else heads
    q = x.new_empty((1, length, qk_heads, head_dim))
    k = torch.empty_like(q)
    v = x.new_empty((1, length, heads * ratio, head_dim))
    beta = b.new_empty((1, length, heads * ratio))
    g = torch.empty_like(beta, dtype=torch.float32)
    block_t = 16
    _conv_prepare[(triton.cdiv(length, block_t), heads * (2 + ratio))](
        x,
        weight,
        history,
        row_ids,
        starts,
        input_ids,
        b,
        a,
        dt,
        a_scale,
        q,
        k,
        v,
        beta,
        g,
        length,
        x.stride(1),
        *history.stride(),
        b.stride(1),
        a.stride(1),
        history.size(0),
        heads,
        ratio,
        head_dim,
        block_t,
        EXPAND_QK=expand_qk,
        num_warps=2,
    )
    return q, k, v, beta, g


def indexed_gdn_prefill_tensors(x, conv_weight, b, a, dt_bias, a_log_exp, history, state, meta, *, head_dim, ratio):
    """Run fused width-4 conv + QK L2Norm + gate prep + indexed chunk GDN."""
    from lmdeploy.pytorch.consts import FAMILY_STATE_UNIT_CONV, FAMILY_STATE_UNIT_REC

    conv_ids = meta.ssm_state_meta.family(FAMILY_STATE_UNIT_CONV)
    conv_prefill = meta.ssm_prefill_meta.family(FAMILY_STATE_UNIT_CONV)
    rec_ids = meta.ssm_state_meta.family(FAMILY_STATE_UNIT_REC)
    rec_prefill = meta.ssm_prefill_meta.family(FAMILY_STATE_UNIT_REC)
    conv_input_ids, conv_final_ids = conv_ids.input_state_ids, conv_ids.output_state_ids[:, 0]
    rec_input_ids, rec_final_ids = rec_ids.input_state_ids, rec_ids.output_state_ids[:, 0]
    q, k, v, beta, g = conv_prepare(
        x,
        conv_weight,
        history,
        conv_prefill.seq_idx,
        conv_prefill.cu_seqlens,
        conv_input_ids,
        b,
        a,
        dt_bias,
        a_log_exp,
        head_dim=head_dim,
        ratio=ratio,
        expand_qk=False,
    )
    # An input slot can also be a final destination. Export only after all readers complete.
    export = _export_conv_history(
        x.size(-1), 4, x.dtype, x.stride(1), history.stride(), conv_input_ids.dtype,
        conv_prefill.checkpoint_ids is not None)
    export(x[0].T, history, conv_input_ids, conv_final_ids, conv_prefill.cu_seqlens,
           conv_prefill.checkpoint_ids, conv_prefill.checkpoint_offsets)
    return indexed_chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        state,
        rec_input_ids,
        rec_final_ids,
        state_v_first=True,
        cu_seqlens=rec_prefill.cu_seqlens,
        chunk_indices=rec_prefill.chunk_indices,
        chunk_offsets=rec_prefill.chunk_offsets,
        checkpoint_ids=rec_prefill.checkpoint_ids,
        checkpoint_offsets=rec_prefill.checkpoint_offsets,
    )


def can_use_indexed_gdn_prefill(
    x,
    conv_weight,
    conv_bias,
    conv_activation,
    b,
    a,
    history,
    meta,
    *,
    head_k_dim,
    head_v_dim,
    ratio,
    use_qk_l2norm_in_kernel=True,
    replay=False,
):
    """Return whether this packed prefill call satisfies fused kernel
    contracts."""
    state_meta = getattr(meta, 'ssm_state_meta', None)
    prefill_meta = getattr(meta, 'ssm_prefill_meta', None)
    seq_idx = getattr(prefill_meta, 'seq_idx', None)
    if (meta.is_decoding or not use_qk_l2norm_in_kernel or conv_bias is not None or conv_activation != 'silu'
            or prefill_meta is None or state_meta is None or not isinstance(seq_idx, torch.Tensor)
            or seq_idx.ndim != 1 or getattr(state_meta, 'runtime_is_auxiliary', False) != replay
            or not isinstance(history, torch.Tensor) or x.dtype != torch.bfloat16 or x.ndim != 3 or x.size(0) != 1
            or not 0 < x.size(1) <= 32768 or seq_idx.numel() != x.size(1)
            or x.stride(-1) != 1 or head_k_dim != head_v_dim or head_k_dim <= 0
            or (head_k_dim & (head_k_dim - 1)) != 0 or head_k_dim > 256 or ratio < 1
            or b.shape != a.shape or b.ndim != 3 or b.shape[:2] != x.shape[:2]
            or b.stride(-1) != 1 or a.stride(-1) != 1 or b.dtype != x.dtype or a.dtype != x.dtype
            or history.dtype != x.dtype or history.shape[1:] != (x.size(-1), 3)):
        return False
    channels = x.size(-1)
    unit = (2 + ratio) * head_k_dim
    if channels <= 0 or channels % unit != 0:
        return False
    heads = channels // unit
    if b.size(-1) != heads * ratio:
        return False
    return (conv_weight.dtype == x.dtype and conv_weight.is_contiguous()
            and conv_weight.shape in ((channels, 1, 4), (channels, 4)))


def indexed_gdn_prefill(layer, x, b, a, history, state, meta):
    """Run fused indexed GDN prefill using parameters from a GDN module."""
    return indexed_gdn_prefill_tensors(
        x,
        layer.conv1d.weight,
        b,
        a,
        layer.dt_bias,
        layer.get_A_log_exp(),
        history,
        state,
        meta,
        head_dim=layer.head_k_dim,
        ratio=layer.kv_ratio,
    )


def try_indexed_gdn_prefill(layer, x, b, a, history, state, meta):
    """Run fused indexed GDN prefill when inputs match contracts, else return
    None."""
    if not isinstance(state, torch.Tensor) or not can_use_indexed_gdn_prefill(
        x,
        layer.conv1d.weight,
        layer.conv1d.bias,
        layer.conv1d.causal_conv1d_func.activation,
        b,
        a,
        history,
        meta,
        head_k_dim=layer.head_k_dim,
        head_v_dim=layer.head_v_dim,
        ratio=layer.kv_ratio,
        use_qk_l2norm_in_kernel=layer.gated_delta.use_qk_l2norm_in_kernel,
    ):
        return None
    return indexed_gdn_prefill(layer, x, b, a, history, state, meta)
