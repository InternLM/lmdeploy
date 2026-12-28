# Copyright (c) OpenMMLab. All rights reserved.
"""Engram hashing, table lookup and residual fusion kernels."""
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_engram_post_wkv_kernel(
    X, KV, QW, KW, Mask, Out, eps, clamp, inv_sqrt_d,
    HC: tl.constexpr, D: tl.constexpr, HAS_MASK: tl.constexpr, BLOCK: tl.constexpr,
):
    """Triton kernel fusing Engram RMSNorm, clamped gating, and residual
    add."""
    row = tl.program_id(0).to(tl.int64)
    tok = row // HC
    stream = row % HC
    offs = tl.arange(0, BLOCK)
    valid = offs < D
    h = tl.load(X + row * D + offs, valid, 0.).to(tl.float32)
    k = tl.load(KV + (tok * (HC + 1) + stream) * D + offs, valid, 0.).to(tl.float32)
    qw = tl.load(QW + stream * D + offs, valid, 0.).to(tl.float32)
    kw = tl.load(KW + stream * D + offs, valid, 0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(h * h, 0) / D + eps) * tl.rsqrt(tl.sum(k * k, 0) / D + eps)
    dot = tl.sum(h * (qw * kw) * k, 0) * inv * inv_sqrt_d
    root = tl.sqrt(tl.maximum(tl.abs(dot), clamp))
    gate = tl.sigmoid(tl.where(dot.to(tl.int32, bitcast=True) < 0, -root, root))
    if HAS_MASK:
        gate = tl.where(tl.load(Mask + tok) != 0, 0., gate)
    v = tl.load(KV + (tok * (HC + 1) + HC) * D + offs, valid, 0.).to(tl.float32)
    tl.store(Out + row * D + offs, h + gate * v, valid)


@triton.jit
def _engram_hash_kernel(
    Ids, Lens, HistLens, Slots, Cache, Image, Map, Mult, Primes, Offsets, Out, Next,
    stride_cs, stride_ch, vocab, pad,
    WIDTH: tl.constexpr, LAYERS: tl.constexpr, HEADS: tl.constexpr, HAS_MASK: tl.constexpr,
    BLOCK_B: tl.constexpr, BLOCK: tl.constexpr,
):
    """Triton kernel computing multi-head N-gram Engram hash IDs from
    history."""
    b = tl.program_id(1)
    seq = tl.arange(0, BLOCK_B)
    start = tl.sum(tl.load(Lens + seq, seq < b, 0).to(tl.int64), 0)
    length = tl.load(Lens + b).to(tl.int64)
    hist = tl.load(HistLens + b).to(tl.int64)
    slot = tl.load(Slots + b).to(tl.int64)
    cache = Cache + tl.maximum(slot, 0) * stride_cs
    # All tiles read the old cache. Only the first tile stages the next
    # history, committed after a kernel boundary to avoid cross-CTA races.
    if tl.program_id(0) == 0:
        for j in tl.static_range(WIDTH):
            pos = length + j - WIDTH
            idx = tl.load(Ids + start + pos, pos >= 0, 0).to(tl.int64)
            val = tl.load(Map + tl.minimum(tl.maximum(idx, 0), vocab - 1))
            if HAS_MASK:
                val = tl.where(tl.load(Image + start + pos, pos >= 0, 0) != 0, -1, val)
            old = tl.load(cache + (pos + WIDTH) * stride_ch,
                          (pos < 0) & (hist + pos >= 0) & (slot >= 0), -1)
            tl.store(Next + b * WIDTH + j, tl.where(pos >= 0, val, old))
    for base in range(tl.program_id(0) * BLOCK, length, tl.num_programs(0) * BLOCK):
        pos = base + tl.arange(0, BLOCK)
        valid = pos < length
        blocked = pos < 0
        tokens = ()
        for j in tl.static_range(WIDTH + 1):
            here = valid & (pos >= j)
            idx = tl.load(Ids + start + pos - j, here, 0).to(tl.int64)
            val = tl.load(Map + tl.minimum(tl.maximum(idx, 0), vocab - 1))
            if HAS_MASK:
                val = tl.where(tl.load(Image + start + pos - j, here, 0) != 0, -1, val)
            if j > 0:
                old = tl.load(cache + (pos + WIDTH - j) * stride_ch,
                              valid & (pos < j) & (slot >= 0), -1)
                val = tl.where(here, val, old)
            blocked = blocked | (hist + pos < j) | (val == -1)
            tokens += (tl.where(blocked, pad, val),)
        for layer in tl.static_range(LAYERS):
            m = Mult + layer * (WIDTH + 1)
            rolling = tokens[0] * tl.load(m)
            for j in tl.static_range(1, WIDTH + 1):
                rolling = rolling ^ (tokens[j] * tl.load(m + j))
                for head in tl.static_range(HEADS):
                    col = (layer * WIDTH + j - 1) * HEADS + head
                    value = rolling % tl.load(Primes + col) + tl.load(Offsets + col)
                    tl.store(Out + (start + pos) * (LAYERS * WIDTH * HEADS) + col, value, valid)


@triton.jit
def _seed_engram_history_kernel(
    cache, slots, ids, lengths, image_mask, token_map,
    stride_cs, stride_ch, stride_slot, stride_ib, stride_ih, stride_len, stride_mb, stride_mh,
    num_slots, vocab_size,
    HIST_WIDTH: tl.constexpr, BLOCK: tl.constexpr, HAS_IMAGE: tl.constexpr, DEAD: tl.constexpr,
):
    """Triton kernel seeding per-slot Engram history from prefix tokens."""
    b = tl.program_id(0)
    slot = tl.load(slots + b * stride_slot).to(tl.int64)
    length = tl.load(lengths + b * stride_len)
    if (slot < 0) | (slot >= num_slots) | (length < 0):
        return
    col = tl.arange(0, BLOCK)
    valid = (col < HIST_WIDTH) & (col >= HIST_WIDTH - length)
    if HAS_IMAGE:
        image = tl.load(image_mask + b * stride_mb + col * stride_mh, mask=valid, other=False)
        valid = valid & (image == 0)
    raw = tl.load(ids + b * stride_ib + col * stride_ih, mask=valid, other=0)
    mapped = tl.load(token_map + tl.minimum(tl.maximum(raw, 0), vocab_size - 1), mask=valid, other=DEAD)
    tl.store(cache + slot * stride_cs + col * stride_ch, mapped, mask=col < HIST_WIDTH)


@triton.jit(do_not_specialize=['stride_cs', 'stride_ch', 'stride_nb', 'stride_nh'])
def _update_engram_history_kernel(
    cache_ptr,
    new_hist_ptr,
    state_ids_ptr,
    seq_len_ptr,
    stride_cs,
    stride_ch,
    stride_nb,
    stride_nh,
    HIST_WIDTH: tl.constexpr,
):
    """Triton kernel updating per-slot Engram history after each step."""
    b = tl.program_id(0)
    slot = tl.load(state_ids_ptr + b).to(tl.int64)
    slen = tl.load(seq_len_ptr + b).to(tl.int64)
    if slot >= 0 and slen > 0:
        for k in tl.static_range(HIST_WIDTH):
            val = tl.load(new_hist_ptr + b * stride_nb + k * stride_nh)
            tl.store(cache_ptr + slot * stride_cs + k * stride_ch, val)


@triton.jit
def _e8m0_u8_to_fp32(s_u8):
    """Convert packed uint8 E8M0 exponent scales into float32 multipliers."""
    s_i32 = tl.where(
        s_u8 == 0,
        0x00400000,
        tl.where(s_u8 == 255, 0x7FC00000, s_u8.to(tl.int32) << 23),
    )
    return s_i32.to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=['stride_wm', 'stride_sm', 'stride_om'])
def _engram_dequant_fp8_kernel(
    w_ptr,
    s_ptr,
    out_ptr,
    stride_wm,
    stride_sm,
    stride_om,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Triton kernel dequantizing contiguous FP8 E8M0 Engram embedding rows."""
    row = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    w = tl.load(w_ptr + row * stride_wm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    s_u8 = tl.load(s_ptr + row * stride_sm + (offs_d // GROUP_SIZE), mask=mask_d, other=127)
    scale = _e8m0_u8_to_fp32(s_u8)
    out = (w * scale).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_om + offs_d, out, mask=mask_d)


@triton.jit(do_not_specialize=['vocab_start', 'valid_end', 'stride_wm', 'stride_sm', 'stride_om'])
def _engram_gather_dequant_fp8_kernel(
    idx_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    vocab_start,
    valid_end,
    stride_wm: tl.int64,
    stride_sm: tl.int64,
    stride_om: tl.int64,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Triton kernel gathering and dequantizing local-shard FP8 Engram rows."""
    row = tl.program_id(0).to(tl.int64)
    g_idx = tl.load(idx_ptr + row).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    in_bounds = (g_idx >= vocab_start) & (g_idx < valid_end)
    local_idx = tl.where(in_bounds, g_idx - vocab_start, 0)
    load_mask = mask_d & in_bounds
    w = tl.load(w_ptr + local_idx * stride_wm + offs_d.to(tl.int64), mask=load_mask, other=0.0).to(tl.float32)
    s_u8 = tl.load(
        s_ptr + local_idx * stride_sm + (offs_d // GROUP_SIZE).to(tl.int64),
        mask=load_mask,
        other=127,
    )
    scale = _e8m0_u8_to_fp32(s_u8)
    val = tl.where(in_bounds, w * scale, 0.0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_om + offs_d.to(tl.int64), val, mask=mask_d)


@triton.jit(do_not_specialize=['n'])
def _compact_engram_ids_kernel(sorted_ids, order, ranks, unique, inverse, n, BLOCK: tl.constexpr):
    """Triton kernel compacting sorted Engram IDs into unique indices and
    inverses."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < n
    rank = tl.load(ranks + i, live, 0)
    prev = tl.load(ranks + i - 1, live & (i > 0), 0)
    ids = tl.load(sorted_ids + i, live, 0)
    dst = tl.load(order + i, live, 0)
    tl.store(unique + rank - 1, ids, live & (rank != prev))
    tl.store(inverse + dst, rank - 1, live)


@triton.jit(do_not_specialize=['num_embeddings'])
def _engram_persistent_gather_dequant_fp8_kernel(
    ids, count, weight, scales, out, num_embeddings: tl.int64,
    D: tl.constexpr, GROUP_SIZE: tl.constexpr, ROWS: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Persistent Triton kernel gathering deduplicated UVA FP8 Engram rows."""
    n = tl.load(count)
    d = tl.arange(0, BLOCK_D)
    for start in range(tl.program_id(0) * ROWS, n, tl.num_programs(0) * ROWS):
        rows = start + tl.arange(0, ROWS)
        idx = tl.load(ids + rows, rows < n, -1).to(tl.int64)
        valid = (idx >= 0) & (idx < num_embeddings)
        idx = tl.where(valid, idx, 0)
        mask = valid[:, None] & (d[None, :] < D)
        w = tl.load(weight + idx[:, None] * D + d[None, :], mask, 0.).to(tl.float32)
        s = tl.load(scales + idx[:, None] * (D // GROUP_SIZE) + d[None, :] // GROUP_SIZE, mask, 127)
        tl.store(out + rows[:, None] * D + d[None, :], w * _e8m0_u8_to_fp32(s),
                 (rows[:, None] < n) & (d[None, :] < D))


@triton.jit(do_not_specialize=['num_embeddings', 'stride_wm', 'stride_sm', 'stride_om'])
def _engram_gather_dequant_peer_fp8_kernel(
    idx_ptr,
    w_ptrs_ptr,
    s_ptrs_ptr,
    starts_ptr,
    out_ptr,
    num_embeddings: tl.int64,
    stride_wm: tl.int64,
    stride_sm: tl.int64,
    stride_om: tl.int64,
    D: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOG2_WORLD: tl.constexpr,
):
    """Triton kernel gathering FP8 Engram rows from NVLink peer pointers."""
    row = tl.program_id(0).to(tl.int64)
    g_idx = tl.load(idx_ptr + row).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    in_bounds = (g_idx >= 0) & (g_idx < num_embeddings)
    safe_idx = tl.where(in_bounds, g_idx, 0)

    owner = tl.full([], 0, dtype=tl.int32)
    for step in tl.static_range(LOG2_WORLD):
        probe = owner + (1 << (LOG2_WORLD - 1 - step))
        probe_start = tl.load(starts_ptr + probe).to(tl.int64)
        owner = tl.where(probe_start <= safe_idx, probe, owner)

    owner_start = tl.load(starts_ptr + owner).to(tl.int64)
    local_idx = tl.where(in_bounds, safe_idx - owner_start, 0)
    w_base = tl.load(w_ptrs_ptr + owner).to(tl.pointer_type(tl.float8e4nv))
    s_base = tl.load(s_ptrs_ptr + owner).to(tl.pointer_type(tl.uint8))

    load_mask = mask_d & in_bounds
    w = tl.load(w_base + local_idx * stride_wm + offs_d.to(tl.int64), mask=load_mask, other=0.0).to(tl.float32)
    s_u8 = tl.load(
        s_base + local_idx * stride_sm + (offs_d // GROUP_SIZE).to(tl.int64),
        mask=load_mask,
        other=127,
    )
    scale = _e8m0_u8_to_fp32(s_u8)
    val = tl.where(in_bounds, w * scale, 0.0)
    val = tl.where(val == 0.0, 0.0, val).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_om + offs_d.to(tl.int64), val, mask=mask_d)


def _dedup_uva_ids(flat_ids):
    """Fixed-capacity unique + inverse.

    Keep the dynamic row count on the GPU.
    """
    keys, order = flat_ids.sort()
    starts = torch.empty_like(keys, dtype=torch.bool)
    starts[:1].fill_(True)
    torch.ne(keys[1:], keys[:-1], out=starts[1:])
    ranks = starts.cumsum(0, dtype=torch.int32)
    unique = torch.empty_like(keys)
    inverse = torch.empty_like(order)
    n = keys.numel()
    _compact_engram_ids_kernel[(triton.cdiv(n, 256),)](keys, order, ranks, unique, inverse, n, BLOCK=256)
    return unique, inverse, ranks[-1:]


def seed_history(history_state_cache, state_ids, prefix_ids, prefix_len, prefix_image_mask, token_map):
    """Launch the CUDA kernel to seed Engram history cache slots from
    prefixes."""
    batch, width = prefix_ids.shape
    mask = prefix_ids if prefix_image_mask is None else prefix_image_mask
    _seed_engram_history_kernel[(batch,)](
        history_state_cache, state_ids, prefix_ids, prefix_len, mask, token_map,
        *history_state_cache.stride(), state_ids.stride(0), *prefix_ids.stride(), prefix_len.stride(0),
        *mask.stride(), history_state_cache.size(0), token_map.numel(),
        HIST_WIDTH=width, BLOCK=triton.next_power_of_2(width), HAS_IMAGE=prefix_image_mask is not None,
        DEAD=-1, num_warps=1,
    )


def hash_ids(ids_1d, seq_length, history_lengths, state_ids, history_state_cache, image_mask,
             token_map, multipliers, primes, offsets, pad_id):
    """Launch the CUDA kernel to hash token sequences into Engram lookup
    IDs."""
    batch, hist_width = seq_length.numel(), history_state_cache.size(1)
    n_layers, n_cols = offsets.shape
    total_tokens, dev = ids_1d.numel(), ids_1d.device
    lens, hist, slots = (t.to(dev).reshape(-1).contiguous() for t in
                         (seq_length, history_lengths, state_ids))
    out = torch.empty((total_tokens, n_layers, n_cols), dtype=torch.int64, device=dev)
    new_hist = history_state_cache.new_empty((batch, hist_width))
    mask = image_mask.reshape(-1).contiguous() if image_mask is not None else ids_1d
    block = 64
    grid = (triton.cdiv(total_tokens, block * batch), batch)
    _engram_hash_kernel[grid](
        ids_1d.contiguous(), lens, hist, slots, history_state_cache, mask, token_map, multipliers,
        primes, offsets, out, new_hist, *history_state_cache.stride(), token_map.numel(), pad_id,
        WIDTH=hist_width, LAYERS=n_layers, HEADS=primes.size(-1), HAS_MASK=image_mask is not None,
        BLOCK_B=triton.next_power_of_2(batch), BLOCK=block, num_warps=2,
    )
    _update_engram_history_kernel[(batch,)](
        history_state_cache, new_hist, slots, lens, *history_state_cache.stride(), *new_hist.stride(),
        HIST_WIDTH=hist_width,
    )
    return out


def update_history(cache, new_hist, slots, lengths):
    """Launch the CUDA kernel to store updated Engram history slots."""
    _update_engram_history_kernel[(slots.numel(),)](
        cache, new_hist, slots, lengths, *cache.stride(), *new_hist.stride(), HIST_WIDTH=cache.size(1))


def gather_uva_dedup(flat_ids, weight, scale, num_embeddings, block_size, dtype):
    """Deduplicate IDs and gather FP8 Engram rows directly from UVA host
    memory."""
    head_dim = weight.size(-1)
    unique, inv, count = _dedup_uva_ids(flat_ids)
    ctas = max(1, int(os.environ.get('LMDEPLOY_ENGRAM_UVA_PERSISTENT_CTAS', '32')))
    out = torch.empty((flat_ids.numel(), head_dim), dtype=dtype, device=flat_ids.device)
    block_d = triton.next_power_of_2(head_dim)
    rows = max(1, 2048 // block_d)
    _engram_persistent_gather_dequant_fp8_kernel[(min(ctas, triton.cdiv(flat_ids.numel(), rows)),)](
        unique, count, weight, scale, out, num_embeddings,
        D=head_dim, GROUP_SIZE=block_size, ROWS=rows, BLOCK_D=block_d, num_warps=4)
    return out.index_select(0, inv)


def dequant(weight, scale, block_size, out_dtype):
    """Launch the CUDA kernel to dequantize FP8 E8M0 Engram rows."""
    n, dim = weight.shape
    out = torch.empty((n, dim), dtype=out_dtype, device=weight.device)
    _engram_dequant_fp8_kernel[(n,)](
        weight.view(torch.float8_e4m3fn), scale, out, weight.stride(0), scale.stride(0), out.stride(0),
        D=dim, GROUP_SIZE=block_size, BLOCK_D=triton.next_power_of_2(dim))
    return out


def gather(ids, weight, scale, start, end, block_size, out_dtype):
    """Launch the CUDA kernel to gather and dequantize local-shard Engram
    rows."""
    dim = weight.size(-1)
    out = torch.empty((ids.numel(), dim), dtype=out_dtype, device=ids.device)
    _engram_gather_dequant_fp8_kernel[(ids.numel(),)](
        ids, weight.view(torch.float8_e4m3fn), scale, out, start, end,
        weight.stride(0), scale.stride(0), out.stride(0),
        D=dim, GROUP_SIZE=block_size, BLOCK_D=triton.next_power_of_2(dim))
    return out


def gather_peer(ids, peer, num_embeddings, head_dim, block_size, out_dtype):
    """Launch the CUDA kernel to gather FP8 Engram rows across NVLink peers."""
    out = torch.empty((ids.numel(), head_dim), dtype=out_dtype, device=ids.device)
    _engram_gather_dequant_peer_fp8_kernel[(ids.numel(),)](
        ids, peer.w_ptrs, peer.s_ptrs, peer.starts, out, num_embeddings, head_dim,
        head_dim // block_size, out.stride(0), D=head_dim, GROUP_SIZE=block_size,
        BLOCK_D=triton.next_power_of_2(head_dim), LOG2_WORLD=max(0, (peer.peer_world_size - 1).bit_length()))
    return out


def post_wkv(x, kv, q_weight, k_weight, image_mask, norm_eps, clamp_value):
    """Launch the fused CUDA post-WKV normalization, gating, and residual
    kernel."""
    hc_mult, hidden_size = x.shape[-2:]
    x_3d = x.reshape(-1, hc_mult, hidden_size)
    total_tokens = x_3d.size(0)
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    mask = image_mask.reshape(-1).contiguous() if image_mask is not None else x
    _fused_engram_post_wkv_kernel[(total_tokens * hc_mult,)](
        x_3d.contiguous(), kv.contiguous(), q_weight.contiguous(), k_weight.contiguous(), mask, out,
        norm_eps, clamp_value, hidden_size**-0.5,
        HC=hc_mult, D=hidden_size, HAS_MASK=image_mask is not None,
        BLOCK=triton.next_power_of_2(hidden_size), num_warps=8,
    )
    return out
