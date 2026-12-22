# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend GLM-5.3 Decode projections with token-major activations."""

import torch
import triton
import triton.language as tl

# Larger tiles amortize input loads with 16 independent heads.
_TP4_TILES = {16: (16, 128, 256), 64: (64, 128, 256)}


@triton.jit(do_not_specialize=['rows'])
def _token_major_bmm(x, weight, out, rows, H: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                     M_TILE: tl.constexpr, N_TILE: tl.constexpr, K_TILE: tl.constexpr):
    head = tl.program_id(0)
    r = tl.program_id(1) * M_TILE + tl.arange(0, M_TILE)
    c = tl.program_id(2) * N_TILE + tl.arange(0, N_TILE)
    reduction = tl.arange(0, K_TILE)
    acc = tl.zeros((M_TILE, N_TILE), dtype=tl.float32)
    for tile in range(K // K_TILE):
        k = tile * K_TILE + reduction
        a = tl.load(x + (r[:, None] * H + head) * K + k[None, :], r[:, None] < rows, other=0)
        b = tl.load(weight + (head * K + k[:, None]) * N + c[None, :])
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
    tl.store(out + (r[:, None] * H + head) * N + c[None, :], acc, r[:, None] < rows)


def decode_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """Use the direct-stride Cube BMM for validated BF16 Decode graph
    shapes."""
    if (x.device.type != 'npu' or weight.device != x.device or x.dtype != torch.bfloat16 or weight.dtype != x.dtype
            or x.ndim != 3 or weight.ndim != 3 or not x.is_contiguous() or not weight.is_contiguous()):
        return None
    rows, heads, inner = x.shape
    outer = weight.size(-1)
    if weight.shape[:2] != (heads, inner) or (inner, outer) not in ((256, 512), (512, 256)):
        return None
    if heads == 8 and rows in (16, 32, 64):
        tiles = (32, 128, 256)
    elif heads == 16 and 1 <= rows <= 96:
        # TP4 with a 24-request graph and a four-token verification window.
        tiles = _TP4_TILES.get(rows, (32, 256, 256))
    else:
        return None
    # The direct-stride path is faster under graph replay. Eager continues
    # to use the native BMM, which has lower host-side dispatch overhead.
    is_capturing = getattr(torch.npu, 'is_current_stream_capturing', None)
    if is_capturing is None or not is_capturing():
        return None

    output = x.new_empty(rows, heads, outer)
    grid = (heads, triton.cdiv(rows, tiles[0]), triton.cdiv(outer, tiles[1]))
    _token_major_bmm[grid](x, weight, output, rows, heads, inner, outer, *tiles)
    return output
