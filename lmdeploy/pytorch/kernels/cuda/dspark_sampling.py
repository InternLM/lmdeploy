# Copyright (c) OpenMMLab. All rights reserved.
"""Triton kernels for DeepSeek-V4.1 DSpark sharded Markov proposal sampling."""
import torch
import triton
import triton.language as tl


@triton.jit
def _row_max_kernel(Base, Bias, Out, base_stride, bias_stride, valid, BLOCK: tl.constexpr):
    """Compute per-row FP32 max of ``base + bias`` over ``[0, valid)``."""
    row = tl.program_id(0)
    acc = -float('inf')
    for off in range(0, valid, BLOCK):
        ids = off + tl.arange(0, BLOCK)
        live = ids < valid
        base = tl.load(Base + row * base_stride + ids, live, 0.).to(tl.float32)
        bias = tl.load(Bias + row * bias_stride + ids, live, 0.).to(tl.float32)
        raw = base + bias
        logits = tl.where(live & (raw == raw), raw, -float('inf'))
        acc = tl.maximum(acc, tl.max(logits, 0))
    tl.store(Out + row, acc)


@triton.jit(do_not_specialize=['counter', 'step', 'seed'])
def _gumbel_kernel(Base, Bias, Temp, Greedy, RowMax, Packed, Z, Max, Sum, seed, counter, step,
                   base_stride, bias_stride, start, valid, shard, steps, BLOCK: tl.constexpr):
    """Triton kernel fusing sharded Markov logits, Gumbel draw, and softmax
    stats."""
    row = tl.program_id(0)
    temp = tl.maximum(tl.load(Temp + row).to(tl.float32), 1.e-5)
    shift = tl.load(RowMax + row).to(tl.float32)
    shift = tl.where((shift == shift) & (tl.abs(shift) != float('inf')), shift, 0.)
    index = row * steps + step
    maximum = -float('inf')
    mass = 0.
    best = tl.full((), 0, tl.int64)
    for off in range(0, valid, BLOCK):
        ids = off + tl.arange(0, BLOCK)
        live = ids < valid
        base = tl.load(Base + row * base_stride + ids, live, 0.).to(tl.float32)
        bias = tl.load(Bias + row * bias_stride + ids, live, 0.).to(tl.float32)
        raw = base + bias
        valid_val = live & (raw == raw)
        logits = tl.where(valid_val, raw - shift, -float('inf'))
        z = tl.where(valid_val, logits / temp, -float('inf'))
        if Z is not None:
            tl.store(Z + index * shard + ids, z, live)
            # Online softmax statistics exclude noise, padding and masked tiles.
            new_max = tl.maximum(maximum, tl.max(z, 0))
            origin = tl.where(new_max == -float('inf'), 0., new_max)
            mass = mass * tl.exp(maximum - origin) + tl.sum(tl.exp(z - origin), 0)
            maximum = new_max

        # Counter space is disjoint from verification and AR. Global IDs make
        # the same draw independent of tensor-parallel partition boundaries.
        bits, _, _, _ = tl.philox(seed, (start + ids).to(tl.uint32), row.to(tl.uint32),
                                  counter.to(tl.uint32), (counter.to(tl.uint64) >> 32).to(tl.uint32))
        u = tl.minimum((bits.to(tl.float32) + .5) * 2.3283064365386963e-10, 1. - 5.960464477539063e-8)
        score = z - tl.log(-tl.log(u))
        if Greedy is not None:
            score = tl.where(tl.load(Greedy + row), logits, score)
        value, col = tl.max(tl.where(live, score, -float('inf')), 0, return_indices=True)
        # Monotone float ordering, including signed zeros. MAX breaks ties by
        # the lowest global ID, both within the shard and across TP ranks.
        i = tl.where(value == 0., 0., value).to(tl.int32, bitcast=True)
        ordered = tl.where(i < 0, (~i).to(tl.int64), i.to(tl.int64) + 0x80000000)
        packed = (ordered << 24) | (0xFFFFFF - (start + off + col)).to(tl.int64)
        best = tl.maximum(best, packed)
    tl.store(Packed + row, best)
    if Z is not None:
        tl.store(Max + index, maximum)
        tl.store(Sum + index, mass)


@triton.jit
def _normalize_kernel(Z, Max, Sum, shard, valid, BLOCK: tl.constexpr):
    """Triton kernel normalizing sharded draft probabilities with global
    stats."""
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ptr = Z + row * shard + cols
    z = tl.load(ptr, cols < valid, -float('inf'))
    # Keeping the normalizer split avoids losing log(sum) for large logits.
    p = tl.exp(z - tl.load(Max + row)) / tl.load(Sum + row)
    tl.store(ptr, tl.where(cols < valid, p, 0.), cols < shard)


def sharded_row_max(
    base: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
    valid: int,
) -> torch.Tensor:
    """Launch ``_row_max_kernel`` to compute per-row FP32 max over ``[0,
    valid)``."""
    batch = out.numel()
    if batch == 0:
        return out
    if valid <= 0:
        out.fill_(-torch.inf)
        return out
    _row_max_kernel[(batch,)](
        base, bias, out, base.stride(0), bias.stride(0), valid, BLOCK=4096, num_warps=8,
    )
    return out


def sharded_gumbel_draw(
    base: torch.Tensor,
    bias: torch.Tensor,
    temp: torch.Tensor,
    greedy: torch.Tensor | None,
    packed: torch.Tensor,
    z: torch.Tensor | None,
    maximum: torch.Tensor | None,
    mass: torch.Tensor | None,
    seed: int,
    counter: int,
    step: int,
    start: int,
    valid: int,
    shard: int,
    steps: int,
    row_max: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch ``_gumbel_kernel`` for one vocabulary-parallel Markov draw."""
    batch = packed.numel()
    if batch == 0:
        return packed
    if row_max is None:
        row_max = torch.empty((batch,), dtype=torch.float32, device=packed.device)
        sharded_row_max(base, bias, row_max, valid)
    _gumbel_kernel[(batch,)](
        base, bias, temp, greedy, row_max, packed, z, maximum, mass,
        seed, counter, step, base.stride(0), bias.stride(0), start, valid,
        shard, steps, BLOCK=4096, num_warps=8,
    )
    return packed


def sharded_normalize(
    z: torch.Tensor,
    maximum: torch.Tensor,
    mass: torch.Tensor,
    shard: int,
    valid: int,
    total_rows: int,
) -> None:
    """Launch ``_normalize_kernel`` across all ``batch * steps`` rows."""
    _normalize_kernel[(total_rows, triton.cdiv(shard, 1024))](
        z, maximum, mass, shard, valid, BLOCK=1024,
    )
