# Copyright (c) OpenMMLab. All rights reserved.
"""Row-local scan whose arithmetic tree is independent of the row count."""
import torch
import triton
import triton.language as tl


@triton.jit
def _scan_tiles(Input, Local, Sums, N: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(Input + row * N + col, col < N, other=0.0).to(tl.float32)
    prefix = tl.cumsum(x, 0)
    tl.store(Local + row * N + col, prefix, col < N)
    # Inputs are nonnegative probabilities: the maximum is the final tile prefix.
    tl.store(Sums + row * TILES + tile, tl.max(prefix, 0))


@triton.jit
def _scan_offsets(Sums, Offsets, TILES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    acc = tl.full((), 0, tl.float32)
    for start in range(0, TILES, BLOCK):
        col = start + lane
        x = tl.load(Sums + row * TILES + col, col < TILES, other=0.0)
        prefix = tl.cumsum(x, 0)
        tl.store(Offsets + row * TILES + col, acc + (prefix - x), col < TILES)
        acc += tl.max(prefix, 0)


@triton.jit
def _add_offsets(Local, Offsets, Out, N: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    local = tl.load(Local + row * N + col, col < N, other=0.0)
    offset = tl.load(Offsets + row * TILES + tile)
    tl.store(Out + row * N + col, offset + local, col < N)


def fixed_probability_cumsum(probs: torch.Tensor):
    """Inclusive FP32 scan for nonnegative contiguous [rows, vocabulary]
    inputs."""
    assert probs.is_cuda and probs.ndim == 2 and probs.dtype == torch.float32 and probs.is_contiguous()
    rows, n = probs.shape
    tiles = triton.cdiv(n, 128)
    local = torch.empty_like(probs)
    result = torch.empty_like(probs)
    sums = torch.empty((rows, tiles), device=probs.device, dtype=torch.float32)
    offsets = torch.empty_like(sums)
    if rows and n:
        _scan_tiles[(rows, tiles)](probs, local, sums, n, tiles, 128, num_warps=4)
        _scan_offsets[(rows,)](sums, offsets, tiles, 128, num_warps=4)
        _add_offsets[(rows, tiles)](local, offsets, result, n, tiles, 128, num_warps=4)
    return result
