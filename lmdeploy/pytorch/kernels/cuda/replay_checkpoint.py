# Copyright (c) OpenMMLab. All rights reserved.
"""Checkpoint metadata and bit-preserving final-state copies for KDA replay."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['length', 'replay_start'])
def _replay_ids(CP, Offset, Destination, Out, length, replay_start,
                BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    destination = tl.load(Destination)
    value = tl.full((BLOCK,), -1, tl.int64)
    cp = tl.load(CP)
    offset = tl.load(Offset)
    value = tl.where(i + replay_start + 1 == offset, cp, value)
    value = tl.where(i == length - 1, destination, value)
    tl.store(Out + i, value, i < length)


def replay_output_ids(checkpoint, offset, destination, replay_start, length):
    """Build one contiguous row of IDs; final destination overrides
    checkpoint."""
    out = torch.empty((1, length), dtype=torch.int64, device=destination.device)
    _replay_ids[(triton.cdiv(length, 256),)](
        checkpoint, offset, destination, out, length, replay_start, 256, num_warps=4)
    return out


@triton.jit(do_not_specialize=['size', 'tile_end'])
def _copy_final_checkpoint(Pool, CP, Offset, Destination, size, tile_end,
                           V: tl.constexpr, K: tl.constexpr,
                           S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
                           BLOCK: tl.constexpr):
    cp = tl.load(CP)
    offset = tl.load(Offset)
    destination = tl.load(Destination)
    if (offset == tile_end) & (cp >= 0) & (cp != destination):
        source = tl.maximum(destination, 0)
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        address = i // (V * K) * S1 + i // K % V * S2 + i % K * S3
        value = tl.load(Pool + source * S0 + address, i < size, 0)
        tl.store(Pool + cp * S0 + address, value, i < size)


def copy_final_checkpoint(pool, checkpoint, offset, destination, tile_end):
    """Copy a due final checkpoint without dense gather or temporary states."""
    size = pool.shape[1] * pool.shape[2] * pool.shape[3]
    _copy_final_checkpoint[(triton.cdiv(size, 1024),)](
        pool, checkpoint, offset, destination, size, tile_end,
        pool.shape[2], pool.shape[3], *pool.stride(), 1024, num_warps=4)
