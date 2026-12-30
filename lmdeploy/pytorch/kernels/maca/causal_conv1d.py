# Copyright (c) OpenMMLab. All rights reserved.
"""Native MACA causal_conv1d prefill and CUDAGraph-safe decode kernels.

Supports:
- Varlen packed prefill with per-sequence `has_initial_state`, short-prefill
  history preservation (`q_len < width - 1`), and circular ring offsets for MTP.
- Single-token and multi-token decode update with `pad_slot_id = -1` (required
  for CUDAGraph padded batch rows) and zero TileLang / 32-lane warp assumptions.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

PAD_SLOT_ID = -1


def _causal_conv1d_single_seq(
    x_seq: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    activation: str | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute causal conv1d for one sequence `[dim, seqlen]`.

    Returns `(out [dim, seqlen], final_state [dim, width - 1])`.
    """
    dtype_in = x_seq.dtype
    dim, width = weight.shape
    seqlen = x_seq.size(-1)
    state_w = width - 1

    x_w = x_seq.to(weight.dtype)
    if state_w == 0:
        x_cat = x_w
    elif initial_state is None:
        init_w = torch.zeros((dim, state_w), dtype=weight.dtype, device=x_seq.device)
        x_cat = torch.cat([init_w, x_w], dim=-1)
    else:
        init_w = initial_state.to(weight.dtype)
        x_cat = torch.cat([init_w, x_w], dim=-1)

    # Avoid MetaX mcDNN fp16 depthwise conv1d bias bug by adding bias explicitly in fp32.
    out = F.conv1d(x_cat.unsqueeze(0), weight.unsqueeze(1), None, padding=0, groups=dim).squeeze(0)
    out = out[..., :seqlen].float()
    if bias is not None:
        out = out + bias.float().unsqueeze(-1)
    if activation in ('silu', 'swish'):
        out = F.silu(out)
    elif activation is not None:
        raise NotImplementedError(f'Unsupported causal_conv1d activation: {activation}')

    final_state = x_cat[:, -state_w:].to(dtype_in) if state_w > 0 else x_cat[:, :0].to(dtype_in)
    return out.to(dtype_in), final_state


def causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = 'silu',
    conv_states: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    cache_indices: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    read_conv_offsets: torch.Tensor | None = None,
    write_conv_offsets: torch.Tensor | None = None,
    pad_slot_id: int = PAD_SLOT_ID,
) -> torch.Tensor:
    """Varlen prefill causal conv1d on MACA.

    Args:
        x: `[dim, total_tokens]` tensor.
        weight: `[dim, width]` tensor.
        bias: Optional `[dim]` tensor.
        activation: `'silu'`, `'swish'`, or `None`.
        conv_states: `[num_states, dim, state_len]` state pool.
            - Standard mode (`write_conv_offsets is None`): `state_len >= width - 1`,
              latest `width - 1` tokens are stored in `conv_states[slot, :, -(width - 1):]`.
            - Ring mode (`write_conv_offsets is not None`): circular buffer of length
              `state_len = width + num_spec_tokens`.
        has_initial_state: Optional `[batch]` bool tensor.
        cache_indices: Optional `[batch]` int32/int64 state slot IDs.
        query_start_loc: Optional `[batch + 1]` cumulative query lengths.
        read_conv_offsets: Optional `[batch, width - 1]` ring read slots.
        write_conv_offsets: Optional `[batch, width]` ring write slots.
    """
    dim, total_tokens = x.shape
    width = weight.size(-1)
    state_w = width - 1
    if total_tokens == 0:
        return torch.empty_like(x)

    if query_start_loc is None:
        out, final_state = _causal_conv1d_single_seq(x, weight, bias, None, activation)
        if conv_states is not None and cache_indices is not None and state_w > 0:
            slot = int(cache_indices[0].item())
            if slot != pad_slot_id:
                conv_states[slot, :, -state_w:].copy_(final_state)
        return out

    cu_list = query_start_loc.tolist()
    batch = len(cu_list) - 1
    cache_list = cache_indices.tolist() if cache_indices is not None else [pad_slot_id] * batch
    has_init_list = has_initial_state.tolist() if has_initial_state is not None else [False] * batch
    use_ring = write_conv_offsets is not None

    out = torch.empty_like(x)
    for i in range(batch):
        start, end = cu_list[i], cu_list[i + 1]
        if end <= start:
            continue
        slot = cache_list[i]
        init_state = None
        if conv_states is not None and slot != pad_slot_id and has_init_list[i] and state_w > 0:
            if use_ring and read_conv_offsets is not None:
                init_state = conv_states[slot, :, read_conv_offsets[i]]
            else:
                init_state = conv_states[slot, :, -state_w:]

        x_seq = x[:, start:end]
        out_seq, final_state = _causal_conv1d_single_seq(x_seq, weight, bias, init_state, activation)
        out[:, start:end] = out_seq

        if conv_states is not None and slot != pad_slot_id:
            if use_ring:
                # Ring write stores the last `width` tokens (history + current).
                if state_w == 0:
                    ring_cat = x_seq
                else:
                    init_for_ring = (
                        torch.zeros((dim, state_w), dtype=x.dtype, device=x.device)
                        if init_state is None
                        else init_state.to(x.dtype)
                    )
                    ring_cat = torch.cat([init_for_ring, x_seq], dim=-1)
                if ring_cat.size(-1) < width:
                    ring_cat = F.pad(ring_cat, (width - ring_cat.size(-1), 0))
                conv_states[slot, :, write_conv_offsets[i]] = ring_cat[:, -width:].to(conv_states.dtype)
            elif state_w > 0:
                conv_states[slot, :, -state_w:].copy_(final_state.to(conv_states.dtype))

    return out


@triton.jit
def _causal_conv1d_decode_update_kernel(
    x_ptr,
    conv_state_ptr,
    w_ptr,
    bias_ptr,
    out_ptr,
    state_indices_ptr,
    cache_seqlens_ptr,
    dim: tl.constexpr,
    q_len: tl.constexpr,
    state_len: tl.constexpr,
    stride_xb,
    stride_xd,
    stride_xt,
    stride_cs_s,
    stride_cs_d,
    stride_cs_t,
    stride_wd,
    stride_wt,
    stride_ob,
    stride_od,
    stride_ot,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    USE_RING: tl.constexpr,
    PAD_SLOT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """CUDAGraph-safe causal_conv1d decode update supporting
    `pad_slot_id=-1`."""
    batch_id = tl.program_id(0)
    d_block = tl.program_id(1)

    offs_d = d_block * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < dim
    o_base = out_ptr + batch_id.to(tl.int64) * stride_ob + offs_d.to(tl.int64) * stride_od

    slot = tl.load(state_indices_ptr + batch_id).to(tl.int64)
    if slot == PAD_SLOT or slot < 0:
        zeros = tl.zeros((BLOCK_D, ), dtype=tl.float32).to(out_ptr.dtype.element_ty)
        for t in range(q_len):
            tl.store(o_base + t * stride_ot, zeros, mask=mask_d)
        return

    cs_base = conv_state_ptr + slot * stride_cs_s + offs_d.to(tl.int64) * stride_cs_d
    w_base = w_ptr + offs_d.to(tl.int64) * stride_wd
    x_base = x_ptr + batch_id.to(tl.int64) * stride_xb + offs_d.to(tl.int64) * stride_xd

    if HAS_BIAS:
        b_val = tl.load(bias_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    else:
        b_val = tl.zeros((BLOCK_D, ), dtype=tl.float32)

    # Load weights for WIDTH <= 4 (Qwen3.5 uses linear_conv_kernel_dim == 4).
    w0 = tl.load(w_base + 0 * stride_wt, mask=mask_d, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1 * stride_wt, mask=mask_d, other=0.0).to(tl.float32) if WIDTH > 1 else 0.0
    w2 = tl.load(w_base + 2 * stride_wt, mask=mask_d, other=0.0).to(tl.float32) if WIDTH > 2 else 0.0
    w3 = tl.load(w_base + 3 * stride_wt, mask=mask_d, other=0.0).to(tl.float32) if WIDTH > 3 else 0.0

    if USE_RING:
        cache_seqlen = tl.load(cache_seqlens_ptr + batch_id).to(tl.int64)
        for t in range(q_len):
            cur_pos = cache_seqlen + t
            x_cur = tl.load(x_base + t * stride_xt, mask=mask_d, other=0.0).to(tl.float32)
            # Triton `%` compiles to signed remainder (remsi), so normalize to [0, state_len).
            write_pos = ((cur_pos % state_len) + state_len) % state_len
            tl.store(cs_base + write_pos * stride_cs_t, x_cur.to(conv_state_ptr.dtype.element_ty), mask=mask_d)

            acc = b_val
            if WIDTH == 4:
                p0 = (((cur_pos - 3) % state_len) + state_len) % state_len
                p1 = (((cur_pos - 2) % state_len) + state_len) % state_len
                p2 = (((cur_pos - 1) % state_len) + state_len) % state_len
                s0 = tl.load(cs_base + p0 * stride_cs_t, mask=mask_d, other=0.0).to(tl.float32)
                s1 = tl.load(cs_base + p1 * stride_cs_t, mask=mask_d, other=0.0).to(tl.float32)
                s2 = tl.load(cs_base + p2 * stride_cs_t, mask=mask_d, other=0.0).to(tl.float32)
                acc = acc + s0 * w0 + s1 * w1 + s2 * w2 + x_cur * w3
            elif WIDTH == 3:
                p0 = (((cur_pos - 2) % state_len) + state_len) % state_len
                p1 = (((cur_pos - 1) % state_len) + state_len) % state_len
                s0 = tl.load(cs_base + p0 * stride_cs_t, mask=mask_d, other=0.0).to(tl.float32)
                s1 = tl.load(cs_base + p1 * stride_cs_t, mask=mask_d, other=0.0).to(tl.float32)
                acc = acc + s0 * w0 + s1 * w1 + x_cur * w2
            elif WIDTH == 2:
                p0 = (((cur_pos - 1) % state_len) + state_len) % state_len
                s0 = tl.load(cs_base + p0 * stride_cs_t, mask=mask_d, other=0.0).to(tl.float32)
                acc = acc + s0 * w0 + x_cur * w1
            else:
                acc = acc + x_cur * w0

            if SILU_ACTIVATION:
                acc = acc * tl.sigmoid(acc)
            tl.store(o_base + t * stride_ot, acc.to(out_ptr.dtype.element_ty), mask=mask_d)
    else:
        # Linear state mode: last `WIDTH - 1` history tokens live at
        # `conv_state[slot, :, state_len - (WIDTH - 1) : state_len]`.
        # Keep loop-carried state in fp32 so mixed activation/cache dtypes
        # (e.g. fp16 activations with default bf16 conv_state) stay SSA-consistent.
        base_off = state_len - (WIDTH - 1)
        s0 = (tl.load(cs_base + (base_off + 0) * stride_cs_t, mask=mask_d, other=0.0).to(tl.float32)
              if WIDTH > 1 else 0.0)
        s1 = (tl.load(cs_base + (base_off + 1) * stride_cs_t, mask=mask_d, other=0.0).to(tl.float32)
              if WIDTH > 2 else 0.0)
        s2 = (tl.load(cs_base + (base_off + 2) * stride_cs_t, mask=mask_d, other=0.0).to(tl.float32)
              if WIDTH > 3 else 0.0)

        for t in range(q_len):
            x_cur = tl.load(x_base + t * stride_xt, mask=mask_d, other=0.0).to(tl.float32)
            if WIDTH == 4:
                acc = b_val + s0 * w0 + s1 * w1 + s2 * w2 + x_cur * w3
                s0 = s1
                s1 = s2
                s2 = x_cur
            elif WIDTH == 3:
                acc = b_val + s0 * w0 + s1 * w1 + x_cur * w2
                s0 = s1
                s1 = x_cur
            elif WIDTH == 2:
                acc = b_val + s0 * w0 + x_cur * w1
                s0 = x_cur
            else:
                acc = b_val + x_cur * w0

            if SILU_ACTIVATION:
                acc = acc * tl.sigmoid(acc)
            tl.store(o_base + t * stride_ot, acc.to(out_ptr.dtype.element_ty), mask=mask_d)

        if WIDTH > 1:
            tl.store(cs_base + (base_off + 0) * stride_cs_t, s0.to(conv_state_ptr.dtype.element_ty), mask=mask_d)
        if WIDTH > 2:
            tl.store(cs_base + (base_off + 1) * stride_cs_t, s1.to(conv_state_ptr.dtype.element_ty), mask=mask_d)
        if WIDTH > 3:
            tl.store(cs_base + (base_off + 2) * stride_cs_t, s2.to(conv_state_ptr.dtype.element_ty), mask=mask_d)


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = 'silu',
    conv_state_indices: torch.Tensor | None = None,
    cache_seqlens: torch.Tensor | None = None,
    pad_slot_id: int = PAD_SLOT_ID,
) -> torch.Tensor:
    """Decode-phase causal conv1d update on MACA (100% CUDAGraph-safe).

    Args:
        x: `[batch, dim]` or `[batch, dim, q_len]`.
        conv_state: `[num_states, dim, state_len]`.
        weight: `[dim, width]` (width in 1..4).
        bias: Optional `[dim]`.
        activation: `'silu'`, `'swish'`, or `None`.
        conv_state_indices: `[batch]` int32/int64 slot IDs (`-1` skips padded slots).
        cache_seqlens: Optional `[batch]` history lengths for MTP ring buffer mode.
    """
    squeeze_t = x.dim() == 2
    if squeeze_t:
        x_3d = x.unsqueeze(-1)
    else:
        x_3d = x

    batch, dim, q_len = x_3d.shape
    width = weight.size(-1)
    state_len = conv_state.size(-1)
    if width < 1 or width > 4:
        raise NotImplementedError(f'MACA causal_conv1d_update supports width in 1..4, got {width}')
    if activation not in (None, 'silu', 'swish'):
        raise NotImplementedError(f'Unsupported causal_conv1d activation: {activation}')

    if conv_state_indices is None:
        conv_state_indices = torch.arange(batch, dtype=torch.int32, device=x.device)

    out = torch.empty_like(x_3d)
    if batch == 0 or dim == 0 or q_len == 0:
        return out.squeeze(-1) if squeeze_t else out

    block_d = 128
    grid = (batch, triton.cdiv(dim, block_d))
    use_ring = cache_seqlens is not None

    with torch.cuda.device(x.device):
        _causal_conv1d_decode_update_kernel[grid](
            x_3d,
            conv_state,
            weight,
            bias if bias is not None else weight,
            out,
            conv_state_indices,
            cache_seqlens if use_ring else conv_state_indices,
            dim=dim,
            q_len=q_len,
            state_len=state_len,
            stride_xb=x_3d.stride(0),
            stride_xd=x_3d.stride(1),
            stride_xt=x_3d.stride(2),
            stride_cs_s=conv_state.stride(0),
            stride_cs_d=conv_state.stride(1),
            stride_cs_t=conv_state.stride(2),
            stride_wd=weight.stride(0),
            stride_wt=weight.stride(1),
            stride_ob=out.stride(0),
            stride_od=out.stride(1),
            stride_ot=out.stride(2),
            WIDTH=width,
            HAS_BIAS=bias is not None,
            SILU_ACTIVATION=activation in ('silu', 'swish'),
            USE_RING=use_ring,
            PAD_SLOT=pad_slot_id,
            BLOCK_D=block_d,
            num_warps=2,
            num_stages=1,
        )

    return out.squeeze(-1) if squeeze_t else out
