# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused Philox4x32-10 uniform generation for Ascend NPU.

The PyTorch reference in ``lmdeploy/pytorch/kernels/default/random.py`` runs
~80 elementwise int64 ops per output element and materialises every
intermediate; for the rejection sampler's ``[batch, vocab]`` draw that costs
~90 ms per step at batch 32. Fusing the permutation into one Triton program
keeps the whole state in registers and yields bit-identical values.
"""

import os

import torch

_ENV = 'LMDEPLOY_ASCEND_PHILOX'

# operand layouts, after broadcasting positions/lanes to [rows, vocab]
_FULL, _PER_ROW, _PER_COL = 0, 1, 2

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _mulhi(a, b_lo: tl.constexpr, b_hi: tl.constexpr):
        """High 32 bits of a uint32 * uint32, 16-bit schoolbook.

        ``libdevice.mulhi`` lowers to a path ~25x slower than the naive kernel
        on this stack, so it is not usable here.
        """
        a_lo = a & 0xFFFF
        a_hi = (a >> 16) & 0xFFFF
        t = a_lo * b_lo
        q = a_hi * b_lo + ((t >> 16) & 0xFFFF)
        r = a_lo * b_hi + (q & 0xFFFF)
        return a_hi * b_hi + ((q >> 16) & 0xFFFF) + ((r >> 16) & 0xFFFF)

    @triton.jit
    def _philox_kernel(out_ptr, seeds_ptr, pos_ptr, lane_ptr, stream, vocab,
                       POS_MODE: tl.constexpr, LANE_MODE: tl.constexpr,
                       BLOCK: tl.constexpr):
        row = tl.program_id(0)
        blk = tl.program_id(1)
        off = blk * BLOCK + tl.arange(0, BLOCK)
        mask = off < vocab

        if POS_MODE == 0:
            pos = tl.load(pos_ptr + row * vocab + off, mask=mask, other=0)
        else:
            pos = tl.load(pos_ptr + row)
        if LANE_MODE == 0:
            vec_c0 = tl.load(lane_ptr + row * vocab + off, mask=mask, other=0)
        else:
            vec_c0 = tl.load(lane_ptr + off, mask=mask, other=0)
        seed = tl.load(seeds_ptr + row)

        # Scalar broadcasts and 0-d state mis-compile here, so widen everything
        # to a vector before the loop.
        zero = tl.zeros((BLOCK, ), tl.uint32)
        c0 = zero + vec_c0.to(tl.uint32)
        c1 = zero + (pos & 0xFFFFFFFF).to(tl.uint32)
        c2 = zero + (pos >> 32).to(tl.uint32)
        c3 = zero + stream
        k0 = zero + (seed & 0xFFFFFFFF).to(tl.uint32)
        k1 = zero + (seed >> 32).to(tl.uint32)
        m0 = tl.full((BLOCK, ), 0xD2511F53, tl.uint32)
        m1 = tl.full((BLOCK, ), 0xCD9E8D57, tl.uint32)

        for _ in tl.static_range(10):
            h0 = _mulhi(c0, 0x1F53, 0xD251)
            h2 = _mulhi(c2, 0x8D57, 0xCD9E)
            l0 = c0 * m0
            l2 = c2 * m1
            c0, c1, c2, c3 = h2 ^ c1 ^ k0, l2, h0 ^ c3 ^ k1, l0
            k0 = k0 + 0x9E3779B9
            k1 = k1 + 0xBB67AE85

        # torch rounds (c0.to(fp32) + 0.5); uint32->fp32 is not lowered here, so
        # assemble the same correctly-rounded value from two exact 16-bit halves.
        f = ((c0 >> 16) & 0xFFFF).to(tl.int32).to(tl.float32) * 65536.0
        f = f + (c0 & 0xFFFF).to(tl.int32).to(tl.float32)
        uniform = (f + 0.5) * 2.3283064365386963e-10
        # tl.minimum lowers to an isnan-checking op BiSheng rejects on this CANN.
        limit = 1.0 - 5.9604644775390625e-08
        uniform = tl.where(uniform > limit, limit, uniform)
        tl.store(out_ptr + row * vocab + off, uniform, mask=mask)


def _prep(t: torch.Tensor, rows: int, vocab: int):
    """Map an operand to (mode, tensor) or (None, None) when unsupported."""
    # Classify by shape/numel, not broadcast stride: at rows==1 a 1-D [vocab]
    # vector broadcasts with stride (vocab, 1), colliding with the full layout.
    if not t.is_contiguous():
        return None, None
    if t.shape == (rows, vocab):
        return _FULL, t
    if t.numel() == rows:
        return _PER_ROW, t.reshape(rows)
    if t.numel() == vocab:
        return _PER_COL, t.reshape(vocab)
    return None, None


def philox_uniform(seeds: torch.Tensor,
                   positions: torch.Tensor,
                   lanes: torch.Tensor,
                   stream: int,
                   dtype: torch.dtype = torch.float64):
    """Drop-in replacement for ``kernels.default.random.rejection_uniform``.

    Returns ``None`` outside the fast path so the caller keeps the portable path.
    """
    if not _HAS_TRITON or os.environ.get(_ENV, '0') != '1':
        return None
    if dtype not in (torch.float32, torch.float64):
        return None
    if seeds.device.type != 'npu' or positions.device != seeds.device or lanes.device != seeds.device:
        return None
    if any(t.dtype != torch.int64 for t in (seeds, positions, lanes)):
        return None
    # Only the two layouts used by speculative sampling are supported.
    if seeds.ndim != 2 or seeds.size(1) != 1 or positions.ndim != 2:
        return None
    rows = seeds.size(0)
    if positions.size(0) != rows or lanes.ndim not in (1, 2):
        return None
    vocab = lanes.size(-1)
    if not rows or not vocab or rows * vocab >= 2**31:
        return None
    if positions.size(1) not in (1, vocab) or (lanes.ndim == 2 and lanes.size(0) != rows):
        return None
    pos_mode, pos = _prep(positions, rows, vocab)
    lane_mode, lane = _prep(lanes, rows, vocab)
    if pos_mode in (None, _PER_COL) or lane_mode in (None, _PER_ROW):
        return None

    out = torch.empty((rows, vocab),
                      dtype=torch.float32,
                      device=positions.device)
    BLOCK = 2048  # 4096 overflows the unified buffer
    _philox_kernel[(rows, triton.cdiv(vocab, BLOCK))](
        out,
        seeds.reshape(rows).contiguous(),
        pos,
        lane,
        int(stream),
        vocab,
        POS_MODE=pos_mode,
        LANE_MODE=lane_mode,
        BLOCK=BLOCK,
    )
    # torch_npu silently runs float64 as float32, so the reference already
    # produces these fp32 bits; casting just restores the requested dtype.
    return out if dtype == torch.float32 else out.to(dtype)
