# Copyright (c) OpenMMLab. All rights reserved.
"""BI-MTP Philox4x32-10 v1, keyed by request identity and logical position."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _accept(Seeds, Positions, Out, S: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    seed = tl.load(Seeds + row).to(tl.uint64) & 0xffffffff
    pos = tl.load(Positions + row).to(tl.uint64) + col
    a, b, _, _ = tl.philox(seed, pos.to(tl.uint32), (pos >> 32).to(tl.uint32),
                           tl.full((BLOCK,), 1, tl.uint32), tl.full((BLOCK,), 0, tl.uint32), 10)
    # 53 bits, (0, 1]: p=0 never accepts, p=1 always accepts.
    bits = (a >> 5).to(tl.float64) * 67108864.0 + (b >> 6).to(tl.float64)
    value = (bits + 1.0) * (1.0 / 9007199254740992.0)
    tl.store(Out + row * S + col, value, col < S)


@triton.jit
def _recovery(Seeds, Positions, Out, V: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    group = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    seed = tl.load(Seeds + row).to(tl.uint64) & 0xffffffff
    pos = tl.load(Positions + row).to(tl.uint64)
    a, b, c, d = tl.philox(seed, pos.to(tl.uint32), (pos >> 32).to(tl.uint32),
                           tl.full((BLOCK,), 2, tl.uint32), group.to(tl.uint32), 10)
    for lane in tl.static_range(4):
        if lane == 0:
            word = a
        elif lane == 1:
            word = b
        elif lane == 2:
            word = c
        else:
            word = d
        # Open interval at FP64 precision keeps q and inv_q finite at both ends.
        u = (word.to(tl.float64) + 0.5) * (1.0 / 4294967296.0)
        q = (-libdevice.log(u)).to(tl.float32)
        inv_q = tl.div_rn(1.0, q)
        col = group * 4 + lane
        tl.store(Out + row * V + col, inv_q, col < V)


def rejection_noise(seeds: torch.Tensor, positions: torch.Tensor, spec: int, vocab: int):
    """One recovery vector per request, reused across speculative positions."""
    assert seeds.ndim == positions.ndim == 1 and seeds.shape == positions.shape
    assert seeds.is_cuda and seeds.device == positions.device
    assert seeds.dtype == positions.dtype == torch.int64
    assert spec >= 0 and vocab > 0
    assert seeds.is_contiguous() and positions.is_contiguous()
    uniform = torch.empty((seeds.numel(), spec), device=seeds.device, dtype=torch.float64)
    inv_q = torch.empty((seeds.numel(), vocab), device=seeds.device, dtype=torch.float32)
    if seeds.numel():
        if spec:
            _accept[(seeds.numel(),)](seeds, positions, uniform, spec, triton.next_power_of_2(spec))
        _recovery[(seeds.numel(), triton.cdiv(vocab, 1024))](seeds, positions, inv_q, vocab, 256, num_warps=4)
    return uniform, inv_q
