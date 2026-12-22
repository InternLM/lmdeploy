# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent NCP V2 sampling primitives."""

import torch
from torch import Tensor

from ..ncp_sampling import NCPSamplingImpl, filter_top_k_top_p_sort

_MASK32 = 0xFFFFFFFF
_PHILOX_KEY_A = 0x9E3779B9
_PHILOX_KEY_B = 0xBB67AE85
_PHILOX_ROUND_A = 0xD2511F53
_PHILOX_ROUND_B = 0xCD9E8D57
_UNIFORM_SCALE = 4.6566127342e-10


def _mul_low32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_lo, a_hi = a & 0xFFFF, (a >> 16) & 0xFFFF
    b_lo, b_hi = b & 0xFFFF, (b >> 16) & 0xFFFF
    low = a_lo * b_lo
    mid = a_hi * b_lo + a_lo * b_hi
    return (low + ((mid & 0xFFFF) << 16)) & _MASK32


def _umulhi32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_lo, a_hi = a & 0xFFFF, (a >> 16) & 0xFFFF
    b_lo, b_hi = b & 0xFFFF, (b >> 16) & 0xFFFF
    p0 = a_lo * b_lo
    p1 = a_hi * b_lo + a_lo * b_hi
    p2 = a_hi * b_hi
    return (p2 + ((p1 + (p0 >> 16)) >> 16)) & _MASK32


def _philox(c0, c1, c2, c3, k0, k1):
    for _ in range(10):
        _c0, _c2 = c0, c2
        c0 = (_umulhi32(torch.full_like(_c2, _PHILOX_ROUND_B), _c2) ^ c1 ^ k0) & _MASK32
        c2 = (_umulhi32(torch.full_like(_c0, _PHILOX_ROUND_A), _c0) ^ c3 ^ k1) & _MASK32
        c1 = _mul_low32(torch.full_like(_c2, _PHILOX_ROUND_B), _c2)
        c3 = _mul_low32(torch.full_like(_c0, _PHILOX_ROUND_A), _c0)
        k0 = (k0 + _PHILOX_KEY_A) & _MASK32
        k1 = (k1 + _PHILOX_KEY_B) & _MASK32
    return c0


def _uint_to_uniform(bits: torch.Tensor) -> torch.Tensor:
    signed = torch.where(bits >= 0x80000000, bits - 0x100000000, bits)
    magnitude = torch.where(signed < 0, -signed - 1, signed)
    return magnitude.to(torch.float32) * _UNIFORM_SCALE


def _gumbel_noise(seeds: Tensor, offsets: Tensor, vocab: int) -> Tensor:
    device = seeds.device
    seeds = seeds.to(torch.int64).reshape(-1, 1)
    offsets = offsets.to(torch.int64).reshape(-1, 1)
    pos = offsets - 1
    zero = torch.zeros_like(pos)
    seed_lo = seeds & _MASK32
    seed_hi = (seeds >> 32) & _MASK32
    pos_lo = pos & _MASK32
    pos_hi = (pos >> 32) & _MASK32
    inner_seed = _philox(pos_lo, pos_hi, zero, zero, seed_lo, seed_hi) & _MASK32
    ids = torch.arange(vocab, dtype=torch.int64, device=device).reshape(1, vocab)
    c0 = ids.expand(seeds.shape[0], vocab) & _MASK32
    c1 = torch.zeros_like(c0)
    c2 = torch.zeros_like(c0)
    c3 = torch.zeros_like(c0)
    k0 = inner_seed.expand_as(c0) & _MASK32
    k1 = torch.zeros_like(c0)
    bits = _philox(c0, c1, c2, c3, k0, k1)
    u = _uint_to_uniform(bits).clamp_min(_UNIFORM_SCALE)
    return -torch.log(-torch.log1p(-u))


class DefaultNCPSamplingImpl(NCPSamplingImpl):
    def apply_temperature(self, scores: Tensor, temperature: Tensor) -> Tensor:
        temp = temperature.to(scores.device)
        active = (temp != 0) & (temp != 1)
        if active.any():
            rows = active.nonzero(as_tuple=False).flatten()
            scaled = (scores.index_select(0, rows).float() / temp.index_select(0, rows).float().unsqueeze(-1))
            scores.index_copy_(0, rows, scaled.to(scores.dtype))
        return scores

    def filter_top_k_top_p(self, scores: Tensor, k: Tensor | None, p: Tensor | None) -> Tensor:
        return filter_top_k_top_p_sort(scores, k, p)

    def sample_gumbel(self, scores: Tensor, seeds: Tensor, offsets: Tensor) -> Tensor:
        noise = _gumbel_noise(seeds, offsets, scores.shape[1]).to(scores.device)
        return (scores.float() + noise).argmax(dim=-1)
