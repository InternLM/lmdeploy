# Copyright (c) OpenMMLab. All rights reserved.
"""Grouped input projections for Hopper GDN decode."""
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

A_Q, A_K, A_V, A_G = 2048, 2048, 4096, 4160
_WIDTHS = (A_Q, A_K, A_V, A_G)
TOTAL_N = sum(_WIDTHS)


@triton.jit
def _grouped(Q, K, V, W, OUT, M, CK: tl.constexpr, A: tl.constexpr, C: tl.constexpr,
             G: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
             SQ: tl.constexpr, SK: tl.constexpr, SV: tl.constexpr):
    """Project independently routed inputs with a shared weight stream."""
    nt = tl.program_id(0)
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    ac: tl.constexpr = (A + BN - 1) // BN
    cc: tl.constexpr = (C + BN - 1) // BN
    if nt < ac:
        x, sx, off, width, tile = Q, SQ, 0, A, nt
    elif nt < 2 * ac:
        x, sx, off, width, tile = K, SK, A, A, nt - ac
    elif nt < 2 * ac + cc:
        x, sx, off, width, tile = V, SV, 2 * A, C, nt - 2 * ac
    else:
        x, sx, off, width, tile = Q, SQ, 2 * A + C, G, nt - 2 * ac - cc
    n = tile * BN + tl.arange(0, BN)
    z = tl.zeros((BM, BN), tl.float32)
    for i in range(CK // BK):
        k = i * BK + tl.arange(0, BK)
        xx = tl.load(x + m[:, None] * sx + k[None, :], m[:, None] < M, 0)
        ww = tl.load(W + (n[None, :] + off) * CK + k[:, None], n[None, :] < width, 0)
        z = tl.dot(xx, ww, z)
    address = off * M + m[:, None] * width + n[None, :]
    tl.store(OUT + address, z, (m[:, None] < M) & (n[None, :] < width))


@triton.jit
def _grouped_tma(WP, Q, K, V, OUT, M, CK: tl.constexpr, A: tl.constexpr, C: tl.constexpr,
                 G: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 SQ: tl.constexpr, SK: tl.constexpr, SV: tl.constexpr):
    """Same math, weight tile fetched by one TMA box per stage instead of 512
    cp.async ops.

    ``WP`` covers the whole [12352, 4096] weight; the four slices are addressed by ``off``.  A
    BN-wide tile at the end of the gate slice may run past row 12352 -- TMA zero-pads and the store
    mask drops those columns.  ``tl.trans`` turns the row-major [BN, BK] box into the [BK, BN]
    operand ``tl.dot`` wants; Triton lowers that to the MMA operand layout for free.
    """
    nt = tl.program_id(0)
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    ac: tl.constexpr = (A + BN - 1) // BN
    cc: tl.constexpr = (C + BN - 1) // BN
    if nt < ac:
        x, sx, off, width, tile = Q, SQ, 0, A, nt
    elif nt < 2 * ac:
        x, sx, off, width, tile = K, SK, A, A, nt - ac
    elif nt < 2 * ac + cc:
        x, sx, off, width, tile = V, SV, 2 * A, C, nt - 2 * ac
    else:
        x, sx, off, width, tile = Q, SQ, 2 * A + C, G, nt - 2 * ac - cc
    n = tile * BN + tl.arange(0, BN)
    z = tl.zeros((BM, BN), tl.float32)
    row0 = off + tile * BN
    for i in range(CK // BK):
        k = i * BK + tl.arange(0, BK)
        xx = tl.load(x + m[:, None] * sx + k[None, :], m[:, None] < M, 0)
        ww = tl.trans(tl.load_tensor_descriptor(WP, [row0, i * BK]))
        z = tl.dot(xx, ww, z)
    address = off * M + m[:, None] * width + n[None, :]
    tl.store(OUT + address, z, (m[:, None] < M) & (n[None, :] < width))


# (BM, BN, BK, num_warps, num_stages).  Measured on H200, 8 rotating weight sets, graph mode.
# contiguous: M=1 25.06, M=8 25.43, M=32 (TMA) 26.49 us.
_CP_CONTIG = {
    1: (8, 32, 128, 4, 4),
    8: (8, 32, 128, 4, 4),
    32: (32, 128, 128, 4, 4),
}
# strided: a 128 B activation tile wants the deeper BK=64/stages=6 pipeline at M=8.
_CP_STRIDED = {
    1: (8, 32, 128, 4, 4),
    8: (8, 32, 64, 4, 6),
    32: (32, 128, 128, 4, 4),
}
# BM=64 makes Triton emit HGMMA (async MMA) across 32 <= rows <= 64.
_TMA_CONFIG = (64, 128, 128, 4, 4)


def grouped_gdn_projection(q, k, v, weight):
    rows, hidden = q.shape
    strided = any(x.stride(0) != hidden for x in (q, k, v))
    table = _CP_STRIDED if strided else _CP_CONTIG
    tma = 32 <= rows <= 64 and torch.cuda.is_current_stream_capturing()
    default_cfg = (32, 128, 128, 4, 4) if rows > 32 else (max(8, triton.next_power_of_2(rows)), 32, 128, 4, 4)
    bm, bn, bk, warps, stages = _TMA_CONFIG if tma else table.get(rows, default_cfg)
    flat = q.new_empty(rows * TOTAL_N)
    grid = (sum(triton.cdiv(n, bn) for n in _WIDTHS), triton.cdiv(rows, bm))
    params = (flat, rows, hidden, A_Q, A_V, A_G, bm, bn, bk, q.stride(0), k.stride(0), v.stride(0))
    if tma:
        descriptor = TensorDescriptor.from_tensor(weight, [bn, bk])
        _grouped_tma[grid](descriptor, q, k, v, *params, num_warps=warps, num_stages=stages)
    else:
        _grouped[grid](q, k, v, weight, *params, num_warps=warps, num_stages=stages)
    return tuple(x.view(rows, width) for x, width in zip(flat.split([rows * w for w in _WIDTHS]), _WIDTHS))
