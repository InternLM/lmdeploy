# Copyright (c) OpenMMLab. All rights reserved.
"""Triton kernel to flatten V4 window + compressed KV caches into a contiguous
BF16 tensor for ``flash_mla_sparse_fwd`` prefill.

The window cache and compressed KV cache are both in V4 FlashMLA sparse FP8 format. The kernel dequantizes in-place
(per-tile FP8→BF16 using e8m0fnu scales), avoiding the large intermediate BF16 allocation that a Python-side
dequantization would require.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _dequant_fp8_token(nope_ptr, rope_bf16_ptr, scale_ptr, out_ptr,
                       slot_val, pos_val,
                       stride_nope_slot, stride_nope_pos, stride_nope_d,
                       stride_rope_slot, stride_rope_pos, stride_rope_d,
                       stride_sc_slot, stride_sc_pos, stride_sc_d,
                       out_row, stride_out_s, stride_out_d,
                       D_NOPE: tl.constexpr, D_ROPE: tl.constexpr,
                       TILE_SIZE: tl.constexpr, NUM_TILES: tl.constexpr):
    """Dequantize one FP8 token (NoPE tiles + RoPE bf16) into the output row.

    Shared by both the window region and the compressed KV region.
    """
    slot64 = slot_val.to(tl.int64)
    pos64 = pos_val.to(tl.int64)
    out_row64 = out_row.to(tl.int64)

    # NoPE tiles: FP8 dequantize
    offs_tile = tl.arange(0, TILE_SIZE).to(tl.int64)
    for tile_idx in range(NUM_TILES):
        d_base = tile_idx * TILE_SIZE
        nope_ptrs = (nope_ptr
                     + slot64 * stride_nope_slot
                     + pos64 * stride_nope_pos
                     + (d_base + offs_tile) * stride_nope_d)
        nope_fp8 = tl.load(nope_ptrs)

        sc_ptr = (scale_ptr
                  + slot64 * stride_sc_slot
                  + pos64 * stride_sc_pos
                  + tile_idx * stride_sc_d)
        scale_byte = tl.load(sc_ptr).to(tl.int32)
        scale_bits = scale_byte << 23
        scale_f32 = tl.cast(scale_bits, tl.float32, bitcast=True)

        dequant = (nope_fp8.to(tl.float32) * scale_f32).to(tl.bfloat16)
        out_off_tile = (out_row64 * stride_out_s
                        + (d_base + offs_tile) * stride_out_d)
        tl.store(out_ptr + out_off_tile, dequant)

    # RoPE: direct bf16 copy
    rope_offs = tl.arange(0, D_ROPE).to(tl.int64)
    rope_ptrs = (rope_bf16_ptr
                 + slot64 * stride_rope_slot
                 + pos64 * stride_rope_pos
                 + rope_offs * stride_rope_d)
    rope_val = tl.load(rope_ptrs)
    out_off_rope = (out_row64 * stride_out_s
                    + (D_NOPE + rope_offs) * stride_out_d)
    tl.store(out_ptr + out_off_rope, rope_val)


@triton.jit(do_not_specialize=[
    'stride_out_s',
    'stride_out_d',
    'stride_boff',
    'fp8nr_stride_b',
    'fp8nr_stride_s',
    'fp8nr_stride_d',
    'fp8rbf16_stride_b',
    'fp8rbf16_stride_s',
    'fp8rbf16_stride_d',
    'fp8sc_stride_b',
    'fp8sc_stride_s',
    'fp8sc_stride_d',
    'stride_rkv_s',
    'stride_rkv_d',
    'win_nope_stride_slot',
    'win_nope_stride_pos',
    'win_nope_stride_d',
    'win_rope_bf16_stride_slot',
    'win_rope_bf16_stride_pos',
    'win_rope_bf16_stride_d',
    'win_scale_stride_slot',
    'win_scale_stride_pos',
    'win_scale_stride_d',
])
def _flatten_v4_kv_kernel(
    out_ptr,
    start_loc_ptr,
    flat_kv_lens_ptr,
    block_offsets_ptr,
    slot_ptr,
    stride_out_s,
    stride_out_d,
    stride_boff,
    fp8_nope_rope_ptr,
    fp8nr_stride_b,
    fp8nr_stride_s,
    fp8nr_stride_d,
    fp8_rope_bf16_ptr,
    fp8rbf16_stride_b,
    fp8rbf16_stride_s,
    fp8rbf16_stride_d,
    fp8_scales_u8_ptr,
    fp8sc_stride_b,
    fp8sc_stride_s,
    fp8sc_stride_d,
    raw_kv_ptr,
    stride_rkv_s,
    stride_rkv_d,
    cu_raw_kv_ptr,
    raw_kv_lens_ptr,
    start_pos_ptr,
    # FP8 window cache views
    win_nope_ptr,
    win_nope_stride_slot,
    win_nope_stride_pos,
    win_nope_stride_d,
    win_rope_bf16_ptr,
    win_rope_bf16_stride_slot,
    win_rope_bf16_stride_pos,
    win_rope_bf16_stride_d,
    win_scale_ptr,
    win_scale_stride_slot,
    win_scale_stride_pos,
    win_scale_stride_d,
    kv_floor_ptr,
    WINDOW_SIZE: tl.constexpr,
    RING_CAP: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_COMPRESS: tl.constexpr,
    HAS_SLOT: tl.constexpr,
    HAS_RAW_KV: tl.constexpr,
    HAS_KV_FLOOR: tl.constexpr = False,
):
    token_id = tl.program_id(0).to(tl.int64)
    batch_id = tl.program_id(1).to(tl.int64)

    flat_kv_len = tl.load(flat_kv_lens_ptr + batch_id).to(tl.int64)
    start_loc = tl.load(start_loc_ptr + batch_id).to(tl.int64)

    if token_id >= flat_kv_len:
        return

    # Ring buffer covers only the previous window (before current chunk).
    # For first-time prefill (start_pos=0), prev_window_len=0 and all tokens
    # come from raw_kv. For chunked prefill, prev_window_len=min(start_pos, WINDOW_SIZE).
    start_pos_val = tl.load(start_pos_ptr + batch_id).to(tl.int64)
    if HAS_KV_FLOOR:
        floor_val = tl.maximum(tl.load(kv_floor_ptr + batch_id).to(tl.int64), 0)
        window_start = tl.maximum(start_pos_val - WINDOW_SIZE, floor_val)
        prev_window_len = tl.maximum(start_pos_val - window_start, 0)
    else:
        prev_window_len = tl.minimum(start_pos_val, WINDOW_SIZE)
        window_start = tl.maximum(start_pos_val - WINDOW_SIZE, 0)
    offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)

    out_row = start_loc + token_id

    if token_id < prev_window_len:
        # ---- Previous window region (FP8 dequantize) ----
        actual_pos = window_start + token_id
        ring_pos = actual_pos % RING_CAP

        if HAS_SLOT:
            slot_val = tl.load(slot_ptr + batch_id).to(tl.int64)
            if slot_val < 0:
                # Padded slot: write zeros
                val = tl.zeros((HEAD_DIM,), dtype=out_ptr.dtype.element_ty)
                out_ptr_off = out_row * stride_out_s + offs_d * stride_out_d
                tl.store(out_ptr + out_ptr_off, val)
            else:
                _dequant_fp8_token(
                    win_nope_ptr, win_rope_bf16_ptr, win_scale_ptr, out_ptr,
                    slot_val, ring_pos,
                    win_nope_stride_slot, win_nope_stride_pos, win_nope_stride_d,
                    win_rope_bf16_stride_slot, win_rope_bf16_stride_pos, win_rope_bf16_stride_d,
                    win_scale_stride_slot, win_scale_stride_pos, win_scale_stride_d,
                    out_row, stride_out_s, stride_out_d,
                    D_NOPE=448, D_ROPE=64, TILE_SIZE=64, NUM_TILES=7)
        else:
            _dequant_fp8_token(
                win_nope_ptr, win_rope_bf16_ptr, win_scale_ptr, out_ptr,
                batch_id, ring_pos,
                win_nope_stride_slot, win_nope_stride_pos, win_nope_stride_d,
                win_rope_bf16_stride_slot, win_rope_bf16_stride_pos, win_rope_bf16_stride_d,
                win_scale_stride_slot, win_scale_stride_pos, win_scale_stride_d,
                out_row, stride_out_s, stride_out_d,
                D_NOPE=448, D_ROPE=64, TILE_SIZE=64, NUM_TILES=7)

    elif HAS_RAW_KV and token_id < prev_window_len + tl.load(raw_kv_lens_ptr + batch_id).to(tl.int64):
        # ---- Current chunk region (from raw KV input) ----
        local_pos = token_id - prev_window_len
        cu_raw_kv_val = tl.load(cu_raw_kv_ptr + batch_id).to(tl.int64)
        src_ptr = (raw_kv_ptr + (cu_raw_kv_val + local_pos) * stride_rkv_s
                   + offs_d * stride_rkv_d)
        val = tl.load(src_ptr)

        out_ptr_off = out_row * stride_out_s + offs_d * stride_out_d
        tl.store(out_ptr + out_ptr_off, val)

    elif HAS_COMPRESS:
        # ---- Compressed region: FP8 dequantize path ----
        raw_kv_len = tl.load(raw_kv_lens_ptr + batch_id).to(tl.int64) if HAS_RAW_KV else tl.full((), 0, tl.int64)
        comp_pos = token_id - prev_window_len - raw_kv_len
        page_id = comp_pos // BLOCK_SIZE
        page_off = comp_pos % BLOCK_SIZE
        phys_block = tl.load(block_offsets_ptr + batch_id * stride_boff + page_id).to(tl.int64)
        if phys_block < 0:
            # A replay can trim an entire compressed page from this row.
            tl.store(out_ptr + out_row * stride_out_s + offs_d * stride_out_d, 0.)
            return

        _dequant_fp8_token(
            fp8_nope_rope_ptr, fp8_rope_bf16_ptr, fp8_scales_u8_ptr, out_ptr,
            phys_block, page_off,
            fp8nr_stride_b, fp8nr_stride_s, fp8nr_stride_d,
            fp8rbf16_stride_b, fp8rbf16_stride_s, fp8rbf16_stride_d,
            fp8sc_stride_b, fp8sc_stride_s, fp8sc_stride_d,
            out_row, stride_out_s, stride_out_d,
            D_NOPE=448, D_ROPE=64, TILE_SIZE=64, NUM_TILES=7)

    else:
        # ---- No compressed region: write zeros ----
        val = tl.zeros((HEAD_DIM,), dtype=out_ptr.dtype.element_ty)
        out_ptr_off = out_row * stride_out_s + offs_d * stride_out_d
        tl.store(out_ptr + out_ptr_off, val)


def flatten_v4_kv(
    fp8_window_kv_cache: torch.Tensor,
    block_offsets: torch.Tensor,
    kv_seqlens: torch.Tensor,
    window_size: int,
    compress_ratio: int,
    total_kv_tokens: int,
    max_flat_kv_len: int,
    cu_seqlens_k: torch.Tensor | None = None,
    flat_kv_lens: torch.Tensor | None = None,
    cu_q_seqlens: torch.Tensor | None = None,
    fp8_compressed_kv_cache: torch.Tensor | None = None,
    slot: torch.Tensor | None = None,
    raw_kv: torch.Tensor | None = None,
    raw_kv_lens: torch.Tensor | None = None,
    start_pos: torch.Tensor | None = None,
    kv_floor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten V4 window + compressed KV caches into a contiguous BF16 tensor.

    Both the window cache and compressed KV cache are in V4 FlashMLA sparse
    FP8 format. The kernel dequantizes per-tile (e4m3fn + e8m0fnu scales → BF16)
    in-place, avoiding intermediate BF16 allocations.

    Flat KV layout per sequence:
        [prev_window (ring buffer) | raw_kv (current chunk) | compressed_kv]

    For first-time prefill (start_pos=0), prev_window is empty and all current
    tokens come from raw_kv. For chunked prefill (start_pos>0), prev_window
    contains the last min(start_pos, window_size) tokens from the ring buffer.

    Args:
        fp8_window_kv_cache: [num_total_slots, ring_cap, packed_dim]
            FP8 V4 FlashMLA sparse window cache.
        block_offsets: [bsz, num_blocks] page table.
        kv_seqlens: [bsz] total KV length per sequence.
        window_size: sliding window size.
        compress_ratio: compression ratio (4 or 128), 0 if no compression.
        total_kv_tokens: safe upper bound on the total number of flat KV
            tokens across all sequences. Used for output allocation; slight
            over-estimation is acceptable.
        max_flat_kv_len: safe upper bound on the maximum flat KV length
            across sequences. Used for Triton grid size; slight
            over-estimation is acceptable (excess programs exit immediately).
        cu_seqlens_k: optional [bsz+1] int32 cumulative KV sequence lengths.
            If None, computed from kv_seqlens.
        flat_kv_lens: optional [bsz] int32 per-sequence flat KV lengths.
            If None, computed from kv_seqlens, raw_kv_lens, and compress_ratio.
        fp8_compressed_kv_cache: optional [num_blocks, entries_per_block, 584]
            FP8 V4 FlashMLA sparse paged cache.
        slot: optional [bsz] int64 slot indices into the global
            ``fp8_window_kv_cache``.  When provided, the kernel uses
            ``slot[batch_id]`` instead of ``batch_id`` to index the window
            cache.  Negative slot values produce all-zero output for that
            sequence's window region (handles padded / unallocated slots).
        raw_kv: optional [total_q_tokens, head_dim] raw KV from the model's
            wkv projection for the current prefill chunk. When provided,
            the kernel reads current-chunk tokens from this tensor instead
            of the ring buffer, so the ring buffer's previous window is
            preserved for chunked prefill.
        raw_kv_lens: optional [bsz] per-sequence raw KV entry count
            (= q_seqlens). Required when raw_kv is provided.
        start_pos: optional [bsz] start positions per sequence. Required
            when raw_kv is provided. Used to compute prev_window_len =
            min(start_pos, window_size).
        kv_floor: optional [bsz] int32/int64 minimum absolute position allowed
            when reading the previous window ring buffer (default None -> 0).
            Sets prev_window_len = min(max(0, start_pos - kv_floor), window_size)
            so trimmed decoder-replay sequences skip stale ring-buffer rows.

    Returns:
        flat_kv: [total_kv_tokens, 1, head_dim] BF16 flat tensor.
        cu_seqlens_k: [bsz+1] int32 cumulative sequence lengths.
    """
    bsz = kv_seqlens.numel()
    device = kv_seqlens.device
    head_dim = 512  # V4 FlashMLA head_dim

    has_raw_kv = raw_kv is not None
    win_ws = fp8_window_kv_cache.size(1)
    if win_ws < window_size and (has_raw_kv or (bsz and max_flat_kv_len)):
        raise ValueError(f'Window ring capacity ({win_ws}) must be >= window_size ({window_size}).')
    has_kv_floor = kv_floor is not None
    if has_kv_floor and (kv_floor.device != device or not kv_floor.is_contiguous()):
        kv_floor = kv_floor.to(device=device).contiguous()
    raw_kv_lens_t = raw_kv_lens if has_raw_kv else kv_seqlens.new_zeros(bsz, dtype=kv_seqlens.dtype)

    if flat_kv_lens is None:
        base_pos = start_pos if has_raw_kv else kv_seqlens
        if has_kv_floor:
            prev_window_lens = (
                base_pos.to(torch.long) - kv_floor.to(torch.long).clamp_min(0)
            ).clamp(min=0, max=window_size).to(kv_seqlens.dtype)
        else:
            prev_window_lens = base_pos.clamp(max=window_size)

        if compress_ratio > 0:
            num_compressed = torch.div(kv_seqlens, compress_ratio, rounding_mode='floor')
        else:
            num_compressed = kv_seqlens.new_zeros(kv_seqlens.shape, dtype=kv_seqlens.dtype)
        flat_kv_lens = prev_window_lens + raw_kv_lens_t + num_compressed

    if cu_seqlens_k is None:
        cu_seqlens_k = torch.zeros(bsz + 1, dtype=flat_kv_lens.dtype, device=device)
        torch.cumsum(flat_kv_lens, dim=0, out=cu_seqlens_k[1:])

    flat_kv = torch.empty(total_kv_tokens, 1, head_dim, dtype=torch.bfloat16, device=device)

    has_compress = compress_ratio > 0 and fp8_compressed_kv_cache is not None
    block_size = fp8_compressed_kv_cache.size(1) if fp8_compressed_kv_cache is not None else 1
    has_slot = slot is not None

    if bsz == 0 or max_flat_kv_len == 0:
        return flat_kv, cu_seqlens_k
    if bsz > 65535:
        raise ValueError(f'flatten_v4_kv batch size {bsz} exceeds CUDA grid-Y limit 65535.')

    # Place token index along grid X (limit 2^31 - 1) so 64K+ prefills never hit the 65535 grid-Y cap.
    grid = (max_flat_kv_len, bsz)

    # Build FP8 compressed KV views
    if has_compress:
        num_blocks = fp8_compressed_kv_cache.size(0)
        entries_per_block = fp8_compressed_kv_cache.size(1)
        D_NOPE = 448
        D_ROPE_BF16 = 64
        NR_DIM = D_NOPE + 2 * D_ROPE_BF16  # 576 bytes per token

        fp8_flat = fp8_compressed_kv_cache.view(num_blocks, -1)
        fp8_nope_rope = fp8_flat[:, :entries_per_block * NR_DIM].view(
            num_blocks, entries_per_block, NR_DIM)

        fp8_nope_rope_bf16 = fp8_nope_rope.view(torch.bfloat16)
        fp8_rope_bf16 = fp8_nope_rope_bf16[:, :, D_NOPE // 2:]

        fp8_scales_u8 = fp8_flat[:, entries_per_block * NR_DIM:].view(
            num_blocks, entries_per_block, 8).view(torch.uint8)
    else:
        dummy = torch.empty(1, 1, 16, dtype=torch.bfloat16, device=device)
        fp8_nope_rope = dummy
        fp8_rope_bf16 = dummy.view(torch.bfloat16)
        fp8_scales_u8 = dummy.view(torch.uint8)

    # Build FP8 window cache views
    from lmdeploy.pytorch.consts import V4_FLASHMLA_D_NOPE, V4_FLASHMLA_D_ROPE, V4_FLASHMLA_NUM_TILES
    win_num_slots = fp8_window_kv_cache.size(0)
    win_NR_DIM = V4_FLASHMLA_D_NOPE + 2 * V4_FLASHMLA_D_ROPE  # 576

    win_flat = fp8_window_kv_cache.view(win_num_slots, -1)
    win_nope_rope = win_flat[:, :win_ws * win_NR_DIM].view(
        win_num_slots, win_ws, win_NR_DIM)
    win_nope_view = win_nope_rope[:, :, :V4_FLASHMLA_D_NOPE]
    win_rope_e4 = win_nope_rope[:, :, V4_FLASHMLA_D_NOPE:]
    win_rope_bf16_view = win_rope_e4.view(torch.bfloat16)
    win_scale_view = win_flat[:, win_ws * win_NR_DIM:].view(
        win_num_slots, win_ws, 8)[:, :, :V4_FLASHMLA_NUM_TILES].view(torch.uint8)

    # Build raw KV tensors — cu_raw_kv = cumsum(q_seqlens) = cu_q_seqlens
    if has_raw_kv:
        if cu_q_seqlens is not None:
            cu_raw_kv = cu_q_seqlens
        else:
            cu_raw_kv = torch.zeros(bsz + 1, dtype=raw_kv_lens_t.dtype, device=device)
            torch.cumsum(raw_kv_lens_t, dim=0, out=cu_raw_kv[1:])
    else:
        cu_raw_kv = kv_seqlens.new_zeros(bsz + 1, dtype=kv_seqlens.dtype)
        raw_kv = flat_kv  # placeholder, HAS_RAW_KV=False so it's never read

    _flatten_v4_kv_kernel[grid](
        flat_kv,
        cu_seqlens_k[:-1],  # start_loc
        flat_kv_lens,
        block_offsets,
        slot if has_slot else kv_seqlens,  # placeholder when no slot
        flat_kv.stride(0),
        flat_kv.stride(2),
        block_offsets.stride(0),
        fp8_nope_rope,
        fp8_nope_rope.stride(0),
        fp8_nope_rope.stride(1),
        fp8_nope_rope.stride(2),
        fp8_rope_bf16,
        fp8_rope_bf16.stride(0),
        fp8_rope_bf16.stride(1),
        fp8_rope_bf16.stride(2),
        fp8_scales_u8,
        fp8_scales_u8.stride(0),
        fp8_scales_u8.stride(1),
        fp8_scales_u8.stride(2),
        raw_kv,
        raw_kv.stride(0) if has_raw_kv else 0,
        raw_kv.stride(1) if has_raw_kv else 0,
        cu_raw_kv[:-1],
        raw_kv_lens_t,
        start_pos if has_raw_kv else kv_seqlens,
        # FP8 window cache views
        win_nope_view,
        win_nope_view.stride(0),
        win_nope_view.stride(1),
        win_nope_view.stride(2),
        win_rope_bf16_view,
        win_rope_bf16_view.stride(0),
        win_rope_bf16_view.stride(1),
        win_rope_bf16_view.stride(2),
        win_scale_view,
        win_scale_view.stride(0),
        win_scale_view.stride(1),
        win_scale_view.stride(2),
        kv_floor if has_kv_floor else kv_seqlens,  # never loaded when HAS_KV_FLOOR=False
        WINDOW_SIZE=window_size,
        RING_CAP=win_ws,
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=head_dim,
        BLOCK_SIZE=block_size,
        HAS_COMPRESS=has_compress,
        HAS_SLOT=has_slot,
        HAS_RAW_KV=has_raw_kv,
        HAS_KV_FLOOR=has_kv_floor,
    )

    return flat_kv, cu_seqlens_k
