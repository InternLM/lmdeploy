# Copyright (c) OpenMMLab. All rights reserved.
"""Triton kernel to pack BF16 tokens into V4 FlashMLA sparse FP8 flat- layout
window cache, replacing the per-token Python loop in _pack_window_state_tokens.

V4 FlashMLA flat layout per slot (viewed as flat bytes):
  [token_0 NoPE+RoPE | token_1 NoPE+RoPE | ... | token_0 scales | token_1 scales | ...]
  NoPE+RoPE per token = 576 bytes (448 e4m3fn + 128 bf16)
  Scales per token = 8 bytes (7 e8m0fnu + 1 padding)

We pass three view pointers of the same buffer with different dtypes (same pattern
as fill_compressed_kv in v4_compressor.py):
  - nope_ptr: e4m3fn view for NoPE region
  - rope_ptr: bf16 view for RoPE region (already at the RoPE offset)
  - scale_ptr: uint8 view for scales region
"""

import torch
import triton
import triton.language as tl

from lmdeploy.pytorch.consts import (
    V4_FLASHMLA_D_NOPE,
    V4_FLASHMLA_D_ROPE,
    V4_FLASHMLA_NUM_TILES,
    V4_FLASHMLA_TILE_SIZE,
    V4_PACKED_TOKEN_DIM,
    V41_HOT_SWA_LAYERS,
    V41_REPLICA_ROWS,
)
from lmdeploy.pytorch.kernels.cuda.v41_spec_rollback import _split_window_views_i32

SWA_PAGE_SIZE = 64


@triton.jit
def _quantize_window_nope(nope_vals):
    """Quantize per 64-element tile for both the persistent ring and paged
    prefill."""
    amax = tl.max(tl.abs(nope_vals.to(tl.float32)), axis=1)
    scale_inv = tl.maximum(amax / 448.0, 1e-4)
    ceil_log2 = tl.ceil(tl.log2(scale_inv))
    scale_inv = tl.exp2(ceil_log2)
    scale_bytes = (ceil_log2.to(tl.int32) + 127).to(tl.uint8)

    quantized = (nope_vals.to(tl.float32) / scale_inv[:, None]).to(tl.float8e4nv)
    return quantized, scale_bytes


@triton.jit(do_not_specialize=[
    'stride_kv_n',
    'stride_kv_d',
    'stride_nope_slot',
    'stride_nope_pos',
    'stride_rope_slot',
    'stride_rope_pos',
    'stride_scale_slot',
    'stride_scale_pos',
    'stride_slot',
    'stride_nope2_slot',
    'stride_nope2_pos',
    'stride_rope2_slot',
    'stride_rope2_pos',
    'stride_scale2_slot',
    'stride_scale2_pos',
    'stride_slot2',
    'num_slots',
    'ring_cap',
    'num_slots2',
    'ring_cap2',
])
def _pack_window_tokens_fp8_kernel(
    kv_ptr,
    nope_ptr,
    rope_ptr,
    scale_ptr,
    slot_ptr,
    pos_ptr,
    nope2_ptr,
    rope2_ptr,
    scale2_ptr,
    slot2_ptr,
    pos2_ptr,
    stride_kv_n,
    stride_kv_d,
    stride_nope_slot,
    stride_nope_pos,
    stride_rope_slot,
    stride_rope_pos,
    stride_scale_slot,
    stride_scale_pos,
    stride_slot,
    stride_nope2_slot,
    stride_nope2_pos,
    stride_rope2_slot,
    stride_rope2_pos,
    stride_scale2_slot,
    stride_scale2_pos,
    stride_slot2,
    num_slots,
    ring_cap,
    num_slots2,
    ring_cap2,
    D_NOPE: tl.constexpr,
    D_ROPE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    NUM_TILES: tl.constexpr,
    HAS_DST2: tl.constexpr = False,
):
    token_id = tl.program_id(0).to(tl.int64)

    cur_slot = tl.load(slot_ptr + token_id * stride_slot).to(tl.int64)
    cur_pos = tl.load(pos_ptr + token_id * stride_slot).to(tl.int64)
    valid1 = (cur_slot >= 0) & (cur_slot < num_slots) & (cur_pos >= 0) & (cur_pos < ring_cap)

    if HAS_DST2:
        cur_slot2 = tl.load(slot2_ptr + token_id * stride_slot2).to(tl.int64)
        cur_pos2 = tl.load(pos2_ptr + token_id * stride_slot2).to(tl.int64)
        valid2 = (cur_slot2 >= 0) & (cur_slot2 < num_slots2) & (cur_pos2 >= 0) & (cur_pos2 < ring_cap2)
        if not (valid1 | valid2):
            return
    else:
        if not valid1:
            return

    kv_row = kv_ptr + token_id * stride_kv_n

    # ---- RoPE region: direct bf16 copy ----
    rope_offs = tl.arange(0, D_ROPE)  # 0..63
    rope_vals = tl.load(kv_row + (D_NOPE + rope_offs) * stride_kv_d)

    # ---- NoPE region: vectorized 2D [NUM_TILES_PAD=8, TILE_SIZE=64] quantize ----
    tile_ids = tl.arange(0, 8)
    tile_mask = tile_ids < NUM_TILES
    col_offs = tl.arange(0, TILE_SIZE)
    d_offs = tile_ids[:, None] * TILE_SIZE + col_offs[None, :]
    nope_vals = tl.load(
        kv_row + d_offs * stride_kv_d,
        mask=tile_mask[:, None],
        other=0.0,
    )

    quantized, scale_bytes = _quantize_window_nope(nope_vals)

    if valid1:
        rope_base = rope_ptr + cur_slot * stride_rope_slot + cur_pos * stride_rope_pos
        tl.store(rope_base + rope_offs, rope_vals)
        nope_base = nope_ptr + cur_slot * stride_nope_slot + cur_pos * stride_nope_pos
        tl.store(nope_base + d_offs, quantized, mask=tile_mask[:, None])
        sc_base = scale_ptr + cur_slot * stride_scale_slot + cur_pos * stride_scale_pos
        tl.store(sc_base + tile_ids, scale_bytes, mask=tile_mask)

    if HAS_DST2:
        if valid2:
            rope2_base = rope2_ptr + cur_slot2 * stride_rope2_slot + cur_pos2 * stride_rope2_pos
            tl.store(rope2_base + rope_offs, rope_vals)
            nope2_base = nope2_ptr + cur_slot2 * stride_nope2_slot + cur_pos2 * stride_nope2_pos
            tl.store(nope2_base + d_offs, quantized, mask=tile_mask[:, None])
            sc2_base = scale2_ptr + cur_slot2 * stride_scale2_slot + cur_pos2 * stride_scale2_pos
            tl.store(sc2_base + tile_ids, scale_bytes, mask=tile_mask)


def _split_pack_window_views(
    window_state_fp8_cache: torch.Tensor,
    d_nope: int,
    d_rope: int,
    num_tiles: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Return split views preserving the outer slot stride (including packed
    state caches)."""
    cache = window_state_fp8_cache
    if cache.ndim != 3 or cache.size(2) != V4_PACKED_TOKEN_DIM:
        raise ValueError(f'Expected [slots, ring_cap, {V4_PACKED_TOKEN_DIM}], got {tuple(cache.shape)}.')
    if cache.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise TypeError(f'Expected float8_e4m3fn or uint8 window cache, got {cache.dtype}.')
    if cache.stride(1) != V4_PACKED_TOKEN_DIM or cache.stride(2) != 1:
        raise ValueError('Window cache inner (ring_cap, 584) dimensions must be contiguous.')
    if cache.size(0) > 1 and cache.stride(0) < cache.size(1) * V4_PACKED_TOKEN_DIM:
        raise ValueError('Window cache slots must not overlap.')
    if cache.stride(0) % 2 or cache.data_ptr() % 2:
        raise ValueError('Window cache must be 2-byte aligned for the BF16 RoPE view.')
    ring_cap = cache.size(1)
    nope_rope_stride = d_nope + 2 * d_rope  # 576 bytes per token in NoPE+RoPE region
    num_slots = cache.size(0)

    if cache.dtype == torch.uint8:
        cache = cache.view(torch.float8_e4m3fn)
    # replica[:, layer] skips the other layers between successive slots.
    flat = cache.as_strided((num_slots, ring_cap * V4_PACKED_TOKEN_DIM), (cache.stride(0), 1))
    nope_rope = flat[:, :ring_cap * nope_rope_stride].view(
        num_slots, ring_cap, nope_rope_stride)
    nope_view = nope_rope[:, :, :d_nope]
    rope_view = nope_rope[:, :, d_nope:].view(torch.bfloat16)
    scale_view = flat[:, ring_cap * nope_rope_stride:].view(
        num_slots, ring_cap, 8)[:, :, :num_tiles].view(torch.uint8)
    return nope_view, rope_view, scale_view, ring_cap


def _validate_pack_index(
    tensor: torch.Tensor,
    name: str,
    num_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    """Validate device, dtype, and length of a per-token slot/position
    tensor."""
    if tensor.device != device:
        raise ValueError(f'{name} must be on device {device}, got {tensor.device}.')
    if tensor.is_floating_point() or tensor.dtype == torch.bool:
        raise TypeError(f'{name} must be an integer tensor, got {tensor.dtype}.')
    if tensor.numel() != num_tokens:
        raise ValueError(f'{name} numel {tensor.numel()} != num_tokens {num_tokens}.')
    return tensor.reshape(-1).contiguous()


def pack_window_tokens_fp8(
    kv_tokens: torch.Tensor,
    window_state_fp8_cache: torch.Tensor,
    slot: torch.Tensor,
    positions: torch.Tensor,
    *,
    dst2_cache: torch.Tensor | None = None,
    slot2: torch.Tensor | None = None,
    positions2: torch.Tensor | None = None,
):
    """Pack BF16 tokens into V4 FlashMLA sparse FP8 window cache.

    When ``dst2_cache``, ``slot2``, and ``positions2`` are also provided,
    quantizes ``kv_tokens`` once and writes identical packed FP8 payloads to
    both caches in a single kernel launch (eliminating duplicate quantization
    during multi-token speculative verification with a scratch ring).

    Args:
        kv_tokens: [num_tokens, 512] BF16 tokens to pack.
        window_state_fp8_cache: [num_total_slots, ring_cap, packed_dim] FP8 cache.
        slot: [num_tokens] slot indices (which cache row to write to).
        positions: [num_tokens] absolute positions modulo the physical ring capacity.
        dst2_cache: Optional second [num_slots2, ring_cap2, packed_dim] FP8 cache.
        slot2: Optional [num_tokens] slot indices for ``dst2_cache``.
        positions2: Optional [num_tokens] ring-buffer positions for ``dst2_cache``.
    """
    if kv_tokens.dim() != 2:
        raise ValueError(f'kv_tokens must be 2D [num_tokens, 512], got {tuple(kv_tokens.shape)}.')
    expected_dim = V4_FLASHMLA_D_NOPE + V4_FLASHMLA_D_ROPE
    if kv_tokens.size(1) != expected_dim:
        raise ValueError(f'kv_tokens last dim must be {expected_dim}, got {kv_tokens.size(1)}.')
    num_tokens = kv_tokens.size(0)
    device = kv_tokens.device

    if window_state_fp8_cache.dim() != 3:
        raise ValueError(
            f'window_state_fp8_cache must be 3D [num_slots, ring_cap, packed_dim], '
            f'got {tuple(window_state_fp8_cache.shape)}.'
        )
    if window_state_fp8_cache.device != device:
        raise ValueError(
            f'window_state_fp8_cache must be on device {device}, got {window_state_fp8_cache.device}.'
        )
    slot_c = _validate_pack_index(slot, 'slot', num_tokens, device)
    pos_c = _validate_pack_index(positions, 'positions', num_tokens, device)

    has_dst2 = dst2_cache is not None
    if has_dst2:
        if slot2 is None or positions2 is None:
            raise ValueError('slot2 and positions2 are required when dst2_cache is provided.')
        if dst2_cache.dim() != 3:
            raise ValueError(
                f'dst2_cache must be 3D [num_slots, ring_cap, packed_dim], got {tuple(dst2_cache.shape)}.'
            )
        if dst2_cache.device != device:
            raise ValueError(f'dst2_cache must be on device {device}, got {dst2_cache.device}.')
        s2_ptr = _validate_pack_index(slot2, 'slot2', num_tokens, device)
        p2_ptr = _validate_pack_index(positions2, 'positions2', num_tokens, device)
    else:
        if slot2 is not None:
            _validate_pack_index(slot2, 'slot2', num_tokens, device)
        if positions2 is not None:
            _validate_pack_index(positions2, 'positions2', num_tokens, device)
        s2_ptr, p2_ptr = slot_c, pos_c

    nope_view, rope_view, scale_view, ring_cap = _split_pack_window_views(
        window_state_fp8_cache, V4_FLASHMLA_D_NOPE, V4_FLASHMLA_D_ROPE, V4_FLASHMLA_NUM_TILES)
    num_slots = window_state_fp8_cache.size(0)

    if has_dst2:
        nope2_view, rope2_view, scale2_view, ring_cap2 = _split_pack_window_views(
            dst2_cache, V4_FLASHMLA_D_NOPE, V4_FLASHMLA_D_ROPE, V4_FLASHMLA_NUM_TILES)
        num_slots2 = dst2_cache.size(0)
    else:
        nope2_view, rope2_view, scale2_view = nope_view, rope_view, scale_view
        num_slots2, ring_cap2 = num_slots, ring_cap

    if num_tokens == 0 or ((num_slots == 0 or ring_cap == 0) and (num_slots2 == 0 or ring_cap2 == 0)):
        return

    grid = (num_tokens,)
    _pack_window_tokens_fp8_kernel[grid](
        kv_tokens,
        nope_view,
        rope_view,
        scale_view,
        slot_c,
        pos_c,
        nope2_view,
        rope2_view,
        scale2_view,
        s2_ptr,
        p2_ptr,
        stride_kv_n=kv_tokens.stride(0),
        stride_kv_d=kv_tokens.stride(1),
        stride_nope_slot=nope_view.stride(0),
        stride_nope_pos=nope_view.stride(1),
        stride_rope_slot=rope_view.stride(0),
        stride_rope_pos=rope_view.stride(1),
        stride_scale_slot=scale_view.stride(0),
        stride_scale_pos=scale_view.stride(1),
        stride_slot=1,
        stride_nope2_slot=nope2_view.stride(0),
        stride_nope2_pos=nope2_view.stride(1),
        stride_rope2_slot=rope2_view.stride(0),
        stride_rope2_pos=rope2_view.stride(1),
        stride_scale2_slot=scale2_view.stride(0),
        stride_scale2_pos=scale2_view.stride(1),
        stride_slot2=1,
        num_slots=num_slots,
        ring_cap=ring_cap,
        num_slots2=num_slots2,
        ring_cap2=ring_cap2,
        D_NOPE=V4_FLASHMLA_D_NOPE,
        D_ROPE=V4_FLASHMLA_D_ROPE,
        TILE_SIZE=V4_FLASHMLA_TILE_SIZE,
        NUM_TILES=V4_FLASHMLA_NUM_TILES,
        HAS_DST2=has_dst2,
    )


@triton.jit
def _copy_split_window_kernel(
    src_p, src_c, dst_p, dst_c,
    src_slot, dst_slot, attach_pos, end_pos,
    stride_src_l, stride_src_s, stride_dst_l, stride_dst_s,
    stride_src_id, stride_dst_id, stride_attach, stride_end,
    num_src, num_dst,
    SRC_CAP: tl.constexpr, DST_CAP: tl.constexpr, WINDOW: tl.constexpr,
    PAYLOAD: tl.constexpr, SCALES: tl.constexpr, HAS_END: tl.constexpr,
):
    """Specialize capture and restore by swapping the source and destination
    capacities."""
    b = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1).to(tl.int64)
    j = tl.program_id(2)
    src = tl.load(src_slot + b * stride_src_id).to(tl.int64)
    dst = tl.load(dst_slot + b * stride_dst_id).to(tl.int64)
    attach = tl.load(attach_pos + b * stride_attach).to(tl.int64)
    if (src < 0) | (src >= num_src) | (dst < 0) | (dst >= num_dst) | (attach < WINDOW):
        return
    pos = attach - WINDOW + j
    if HAS_END:
        if pos >= tl.load(end_pos + b * stride_end):
            return

    # The two views of each page share outer strides, but have different
    # partition bases and different row sizes (144 and 2 int32 words).
    src_base = layer * stride_src_l + src * stride_src_s
    dst_base = layer * stride_dst_l + dst * stride_dst_s
    sr = pos % SRC_CAP
    dr = pos % DST_CAP
    cols = tl.arange(0, 256)
    payload = tl.load(src_p + src_base + sr * PAYLOAD + cols, mask=cols < PAYLOAD, other=0)
    sc = tl.arange(0, SCALES)
    scales = tl.load(src_c + src_base + sr * SCALES + sc)
    tl.store(dst_p + dst_base + dr * PAYLOAD + cols, payload, mask=cols < PAYLOAD)
    tl.store(dst_c + dst_base + dr * SCALES + sc, scales)


def _transfer_replica(
    ring: torch.Tensor,
    replica: torch.Tensor,
    src_slot: torch.Tensor,
    dst_slot: torch.Tensor,
    attach_pos: torch.Tensor,
    end_pos: torch.Tensor | None,
    num_layers: int,
    window_size: int,
    *,
    restore: bool,
) -> None:
    if ring.ndim != 4 or num_layers <= 0 or ring.size(0) < num_layers or ring.size(2) < window_size:
        raise ValueError('Expected ring [L >= num_layers, slots, R >= window_size, 584].')
    if (window_size <= 0 or replica.ndim != 4
            or replica.shape[1:] != (num_layers, window_size, V4_PACKED_TOKEN_DIM)):
        raise ValueError('Expected replica [slots, num_layers, window_size, 584].')
    page_bytes = window_size * V4_PACKED_TOKEN_DIM
    if ((num_layers > 1 and replica.stride(1) < page_bytes)
            or (replica.size(0) > 1 and replica.stride(0) < (num_layers - 1) * replica.stride(1) + page_bytes)):
        raise ValueError('Replica slots must contain non-overlapping layer pages.')
    if replica.device != ring.device:
        raise ValueError('Ring and replica must be on the same device.')
    # Transpose only the outer axes. Both layouts now expose [layer, slot, row, word].
    ring_views = _split_window_views_i32(ring)
    rep_views = _split_window_views_i32(replica.transpose(0, 1))
    src, dst = (rep_views, ring_views) if restore else (ring_views, rep_views)
    src_p, src_c, _, num_src, src_cap = src
    dst_p, dst_c, _, num_dst, dst_cap = dst
    batch = attach_pos.numel()
    stop = attach_pos if end_pos is None else end_pos
    for index in (src_slot, dst_slot, attach_pos, stop):
        if index.shape != (batch,) or index.device != ring.device or index.dtype not in (torch.int32, torch.int64):
            raise ValueError('Slots and positions must be int32/int64 [B] tensors on the ring device.')
    if batch == 0:
        return
    if ring.is_cuda:
        _copy_split_window_kernel[(batch, num_layers, window_size)](
            src_p, src_c, dst_p, dst_c, src_slot, dst_slot, attach_pos, stop,
            *src_p.stride()[:2], *dst_p.stride()[:2],
            src_slot.stride(0), dst_slot.stride(0), attach_pos.stride(0), stop.stride(0),
            num_src, num_dst,
            SRC_CAP=src_cap, DST_CAP=dst_cap, WINDOW=window_size,
            PAYLOAD=src_p.size(-1), SCALES=src_c.size(-1), HAS_END=end_pos is not None,
            num_warps=1,
        )
        return

    for b in range(batch):
        sid, did, attach = int(src_slot[b]), int(dst_slot[b]), int(attach_pos[b])
        if not (0 <= sid < num_src and 0 <= did < num_dst and attach >= window_size):
            continue
        first = attach - window_size
        last = min(attach, int(stop[b]))
        if first >= last:
            continue
        pos = torch.arange(first, last)
        sr, dr = pos % src_cap, pos % dst_cap
        dst_p[:num_layers, did, dr] = src_p[:num_layers, sid, sr]
        dst_c[:num_layers, did, dr] = src_c[:num_layers, sid, sr]


def copy_ring_to_replica_fp8(
    window_state_fp8: torch.Tensor,
    replica_buf: torch.Tensor,
    src_slot: torch.Tensor,
    dst_slot: torch.Tensor,
    attach_pos: torch.Tensor,
    *,
    num_layers: int = V41_HOT_SWA_LAYERS,
    window_size: int = V41_REPLICA_ROWS,
    end_pos: torch.Tensor | None = None,
) -> None:
    """Gather [attach_pos - W, attach_pos) from [L, S, R, 584] to [S_rep, L_hot, W, 584].

    For prefill, pass the chunk start as exclusive `end_pos` to seed only the
    restored prefix. The dual-destination pack kernel fills the remaining rows.
    """
    _transfer_replica(window_state_fp8, replica_buf, src_slot, dst_slot, attach_pos, end_pos,
                      num_layers, window_size, restore=False)


def restore_replica_to_ring_fp8(
    replica_buf: torch.Tensor,
    window_state_fp8: torch.Tensor,
    src_slot: torch.Tensor,
    dst_slot: torch.Tensor,
    attach_pos: torch.Tensor,
    *,
    num_layers: int = V41_HOT_SWA_LAYERS,
    window_size: int = V41_REPLICA_ROWS,
) -> None:
    """Scatter both canonical replica partitions into live rows at absolute
    position modulo R."""
    _transfer_replica(window_state_fp8, replica_buf, src_slot, dst_slot, attach_pos, None,
                      num_layers, window_size, restore=True)


@triton.jit(do_not_specialize=['stride_kv_n', 'stride_kv_d', 'stride_src_slot', 'stride_dst_page', 'num_slots'])
def _pack_prefill_swa_fp8_kernel(
    raw_kv, src_nope, src_rope, src_scales, dst_nope, dst_rope, dst_scales,
    slot, start_pos, cu_q, cu_swa, swa_lens, kv_floor,
    stride_kv_n, stride_kv_d, stride_src_slot, stride_dst_page, num_slots,
    WINDOW_SIZE: tl.constexpr, RING_CAP: tl.constexpr, PAGE_SIZE: tl.constexpr,
    D_NOPE: tl.constexpr, D_ROPE: tl.constexpr, TILE_SIZE: tl.constexpr, NUM_TILES: tl.constexpr,
    HAS_KV_FLOOR: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    if token >= tl.load(swa_lens + b).to(tl.int64):
        return

    start = tl.load(start_pos + b).to(tl.int64)
    floor = 0
    if HAS_KV_FLOOR:
        floor = tl.maximum(tl.load(kv_floor + b).to(tl.int64), 0)
    window_start = tl.minimum(tl.maximum(start - WINDOW_SIZE, floor), start)
    prev_len = tl.maximum(start - window_start, 0)

    row = tl.load(cu_swa + b).to(tl.int64) + token
    page = row // PAGE_SIZE
    pos = row % PAGE_SIZE
    # Both sides use split pages. The RoPE view has BF16 (two-byte) strides.
    PAYLOAD: tl.constexpr = D_NOPE + 2 * D_ROPE
    SCALE_BYTES: tl.constexpr = NUM_TILES + 1
    dst = page * stride_dst_page + pos * PAYLOAD
    dst_sc = page * stride_dst_page + pos * SCALE_BYTES
    tiles = tl.arange(0, 8)
    valid_tile = tiles < NUM_TILES
    cols = tiles[:, None] * TILE_SIZE + tl.arange(0, TILE_SIZE)[None, :]
    rope_cols = tl.arange(0, D_ROPE)
    if token < prev_len:
        sid = tl.load(slot + b).to(tl.int64)
        valid = (sid >= 0) & (sid < num_slots)
        ring_pos = (window_start + token) % RING_CAP
        src = sid * stride_src_slot + ring_pos * PAYLOAD
        src_sc = sid * stride_src_slot + ring_pos * SCALE_BYTES
        # Copy existing FP8 payloads as bytes, preserving even noncanonical encodings.
        nope = tl.load(src_nope + src + cols, mask=valid & valid_tile[:, None], other=0)
        rope = tl.load(src_rope + src // 2 + rope_cols, mask=valid, other=0.)
        scales = tl.load(src_scales + src_sc + tiles, mask=valid & valid_tile, other=0)
    else:
        raw_row = tl.load(cu_q + b).to(tl.int64) + token - prev_len
        kv = raw_kv + raw_row * stride_kv_n
        rope = tl.load(kv + (D_NOPE + rope_cols) * stride_kv_d).to(tl.bfloat16)
        values = tl.load(kv + cols * stride_kv_d, mask=valid_tile[:, None], other=0.)
        quantized, scales = _quantize_window_nope(values)
        nope = quantized.to(tl.uint8, bitcast=True)
    tl.store(dst_nope + dst + cols, nope, mask=valid_tile[:, None])
    tl.store(dst_rope + dst // 2 + rope_cols, rope)
    tl.store(dst_scales + dst_sc + tiles, tl.where(valid_tile, scales, 0))


def pack_prefill_swa_fp8(
    window_state_fp8: torch.Tensor,
    raw_kv: torch.Tensor,
    slot: torch.Tensor,
    start_pos: torch.Tensor,
    cu_q_seqlens: torch.Tensor,
    cu_swa: torch.Tensor,
    swa_lens: torch.Tensor,
    window_size: int,
    total_swa_tokens: int,
    max_swa_len: int,
    *,
    kv_floor: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack each sequence's prior ring window followed by its raw query rows.

    ``swa_lens`` counts both regions and ``cu_swa`` is its exclusive prefix sum.
    Allocation and launch bounds are host-side upper bounds, including during
    replay. Sequences can share a page, with all payloads preceding all scales.
    """
    device = raw_kv.device
    if raw_kv.ndim != 2 or raw_kv.size(1) != V4_FLASHMLA_D_NOPE + V4_FLASHMLA_D_ROPE:
        raise ValueError('raw_kv must have shape [T, 512].')
    if window_state_fp8.device != device:
        raise ValueError('window_state_fp8 and raw_kv must be on the same device.')
    bsz = start_pos.numel()
    slot = _validate_pack_index(slot, 'slot', bsz, device)
    start_pos = _validate_pack_index(start_pos, 'start_pos', bsz, device)
    cu_q_seqlens = _validate_pack_index(cu_q_seqlens, 'cu_q_seqlens', bsz + 1, device)
    cu_swa = _validate_pack_index(cu_swa, 'cu_swa', bsz + 1, device)
    swa_lens = _validate_pack_index(swa_lens, 'swa_lens', bsz, device)
    if kv_floor is not None:
        kv_floor = _validate_pack_index(kv_floor, 'kv_floor', bsz, device)

    pages = triton.cdiv(total_swa_tokens, SWA_PAGE_SIZE)
    shape = (SWA_PAGE_SIZE, 1, V4_PACKED_TOKEN_DIM)
    if out is None:
        out = torch.empty((pages, *shape), device=device, dtype=torch.float8_e4m3fn)
    elif (out.device != device or out.dtype != torch.float8_e4m3fn or out.shape[1:] != shape
          or out.size(0) < pages):
        raise ValueError(f'Expected FP8 out with shape [>= {pages}, 64, 1, 584] on {device}.')
    elif out.size(0) > pages:
        out = out[:pages]

    dims = (V4_FLASHMLA_D_NOPE, V4_FLASHMLA_D_ROPE, V4_FLASHMLA_NUM_TILES)
    src_nope, src_rope, src_scales, ring_cap = _split_pack_window_views(window_state_fp8, *dims)
    dst_nope, dst_rope, dst_scales, page_size = _split_pack_window_views(out.squeeze(2), *dims)
    if not bsz or not max_swa_len or not pages:
        return out
    if ring_cap < window_size or window_size <= 0:
        raise ValueError('Expected a positive window_size no larger than the physical ring.')
    _pack_prefill_swa_fp8_kernel[(max_swa_len, bsz)](
        raw_kv, src_nope.view(torch.uint8), src_rope, src_scales, dst_nope.view(torch.uint8), dst_rope, dst_scales,
        slot, start_pos, cu_q_seqlens, cu_swa, swa_lens, kv_floor,
        raw_kv.stride(0), raw_kv.stride(1), src_nope.stride(0), dst_nope.stride(0), window_state_fp8.size(0),
        WINDOW_SIZE=window_size, RING_CAP=ring_cap, PAGE_SIZE=page_size, D_NOPE=V4_FLASHMLA_D_NOPE,
        D_ROPE=V4_FLASHMLA_D_ROPE, TILE_SIZE=V4_FLASHMLA_TILE_SIZE, NUM_TILES=V4_FLASHMLA_NUM_TILES,
        HAS_KV_FLOOR=kv_floor is not None,
    )
    return out
