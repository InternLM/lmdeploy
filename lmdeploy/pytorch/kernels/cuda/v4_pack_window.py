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
    WINDOW_SIZE: tl.constexpr,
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

    amax = tl.max(tl.abs(nope_vals.to(tl.float32)), axis=1)
    scale_inv = tl.maximum(amax / 448.0, 1e-4)
    ceil_log2 = tl.ceil(tl.log2(scale_inv))
    scale_inv = tl.exp2(ceil_log2)
    scale_bytes = (ceil_log2.to(tl.int32) + 127).to(tl.uint8)

    quantized = (nope_vals.to(tl.float32) / scale_inv[:, None]).to(tl.float8e4nv)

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
    """Return ``(nope_view, rope_view, scale_view, window_size)`` for a split FP8 window cache."""
    window_size = window_state_fp8_cache.size(1)
    nope_rope_stride = d_nope + 2 * d_rope  # 576 bytes per token in NoPE+RoPE region
    num_slots = window_state_fp8_cache.size(0)

    flat = window_state_fp8_cache.view(num_slots, -1)
    nope_rope = flat[:, :window_size * nope_rope_stride].view(
        num_slots, window_size, nope_rope_stride)
    nope_view = nope_rope[:, :, :d_nope]
    rope_view = nope_rope[:, :, d_nope:].view(torch.bfloat16)
    scale_view = flat[:, window_size * nope_rope_stride:].view(
        num_slots, window_size, 8)[:, :, :num_tiles].view(torch.uint8)
    return nope_view, rope_view, scale_view, window_size


def _validate_pack_index(
    tensor: torch.Tensor,
    name: str,
    num_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    """Validate device, dtype, and length of a per-token slot/position tensor."""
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
        window_state_fp8_cache: [num_total_slots, window_size, packed_dim] FP8 cache.
        slot: [num_tokens] slot indices (which cache row to write to).
        positions: [num_tokens] ring-buffer positions within the window.
        dst2_cache: Optional second [num_slots2, window_size2, packed_dim] FP8 cache.
        slot2: Optional [num_tokens] slot indices for ``dst2_cache``.
        positions2: Optional [num_tokens] ring-buffer positions for ``dst2_cache``.
    """
    from lmdeploy.pytorch.consts import (
        V4_FLASHMLA_D_NOPE,
        V4_FLASHMLA_D_ROPE,
        V4_FLASHMLA_NUM_TILES,
        V4_FLASHMLA_TILE_SIZE,
    )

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

    if num_tokens == 0:
        return

    nope_view, rope_view, scale_view, window_size = _split_pack_window_views(
        window_state_fp8_cache, V4_FLASHMLA_D_NOPE, V4_FLASHMLA_D_ROPE, V4_FLASHMLA_NUM_TILES)
    num_slots = window_state_fp8_cache.size(0)
    ring_cap = window_size

    if has_dst2:
        nope2_view, rope2_view, scale2_view, ring_cap2 = _split_pack_window_views(
            dst2_cache, V4_FLASHMLA_D_NOPE, V4_FLASHMLA_D_ROPE, V4_FLASHMLA_NUM_TILES)
        num_slots2 = dst2_cache.size(0)
    else:
        nope2_view, rope2_view, scale2_view = nope_view, rope_view, scale_view
        num_slots2, ring_cap2 = num_slots, ring_cap

    if (num_slots == 0 or ring_cap == 0) and (not has_dst2 or num_slots2 == 0 or ring_cap2 == 0):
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
        WINDOW_SIZE=window_size,
        D_NOPE=V4_FLASHMLA_D_NOPE,
        D_ROPE=V4_FLASHMLA_D_ROPE,
        TILE_SIZE=V4_FLASHMLA_TILE_SIZE,
        NUM_TILES=V4_FLASHMLA_NUM_TILES,
        HAS_DST2=has_dst2,
    )
