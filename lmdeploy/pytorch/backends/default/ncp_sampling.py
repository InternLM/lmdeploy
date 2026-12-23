# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent NCP V2 sampling primitives."""

import torch
from torch import Tensor

from ..ncp_sampling import NCPSamplingImpl, filter_top_k_top_p_sort

_MASK32 = 0xFFFFFFFF
_MURMUR_MUL_A = 0xCC9E2D51
_MURMUR_MUL_B = 0x1B873593
_MURMUR_MUL_C = 0x85EBCA6B
_MURMUR_MUL_D = 0xC2B2AE35
_MURMUR_ADD = 0xE6546B64
_TWO_POW_NEG16 = 1.52587890625e-05
_TWO_POW_NEG32 = 2.3283064365386963e-10
_U32_TO_F32_TAIL = 0.5
_LOG1P_DIRECT_MIN = 5.960464477539063e-08
# Bound transient [rows, chunk] integer tensors for large vocabularies.
_SAMPLING_CHUNK = 65536


def _mul_low32(a: torch.Tensor, b: torch.Tensor | int) -> torch.Tensor:
    a_lo, a_hi = a & 0xFFFF, (a >> 16) & 0xFFFF
    b_lo, b_hi = b & 0xFFFF, (b >> 16) & 0xFFFF
    low = a_lo * b_lo
    mid = a_hi * b_lo + a_lo * b_hi
    return (low + ((mid & 0xFFFF) << 16)) & _MASK32


def _rotl32(value: torch.Tensor, shift: int) -> torch.Tensor:
    return ((value << shift) | (value >> (32 - shift))) & _MASK32


def _murmur3_mix(state: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    key = _mul_low32(key, _MURMUR_MUL_A)
    key = _rotl32(key, 15)
    key = _mul_low32(key, _MURMUR_MUL_B)
    state = state ^ key
    state = _rotl32(state, 13)
    return (_mul_low32(state, 5) + _MURMUR_ADD) & _MASK32


def _murmur3_fmix32(value: torch.Tensor) -> torch.Tensor:
    value = value ^ (value >> 16)
    value = _mul_low32(value, _MURMUR_MUL_C)
    value = value ^ (value >> 13)
    value = _mul_low32(value, _MURMUR_MUL_D)
    return value ^ (value >> 16)


def _murmur3_hash32(seed: torch.Tensor, position: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Match the CUDA sampler's V2 Murmur3 draw keyed by seed, position and
    token id."""
    seed = seed.to(torch.int64)
    position = position.to(torch.int64)
    offset = offset.to(torch.int64)
    shape = torch.broadcast_shapes(seed.shape, position.shape, offset.shape)
    state = torch.zeros(shape, dtype=torch.int64, device=seed.device)
    # Keep the request-wide prefix scalar until the token offset is mixed in.
    state = _murmur3_mix(state, seed & _MASK32)
    state = _murmur3_mix(state, (seed >> 32) & _MASK32)
    state = _murmur3_mix(state, position & _MASK32)
    state = _murmur3_mix(state, offset & _MASK32)
    return _murmur3_fmix32(state ^ 16)


def _murmur3_uniform32(seed: torch.Tensor, position: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    random32 = _murmur3_hash32(seed, position, offset)
    # Convert the two 16-bit halves separately so the full 32-bit draw is
    # preserved and the fp32 rounding matches the CUDA kernel exactly.
    hi16 = (random32 >> 16).to(torch.float32)
    lo16 = (random32 & 0xFFFF).to(torch.float32)
    return hi16 * _TWO_POW_NEG16 + (lo16 + _U32_TO_F32_TAIL) * _TWO_POW_NEG32


def _log1p_neg_stable(value: torch.Tensor) -> torch.Tensor:
    """Stable log1p(-value) for the positive Gumbel tail (same polynomial as
    the CUDA kernel)."""
    polynomial = 1.0 / 8.0
    polynomial = 1.0 / 7.0 + value * polynomial
    polynomial = 1.0 / 6.0 + value * polynomial
    polynomial = 1.0 / 5.0 + value * polynomial
    polynomial = 1.0 / 4.0 + value * polynomial
    polynomial = 1.0 / 3.0 + value * polynomial
    polynomial = 1.0 / 2.0 + value * polynomial
    polynomial = 1.0 + value * polynomial
    series = -value * polynomial
    direct = torch.log(torch.clamp(1.0 - value, min=_LOG1P_DIRECT_MIN))
    return torch.where(value < 0.25, series, direct)


def _gumbel_noise(seeds: Tensor, offsets: Tensor, token_ids: Tensor) -> Tensor:
    position = offsets - 1
    uniform = _murmur3_uniform32(seeds, position, token_ids)
    return -torch.log(-_log1p_neg_stable(uniform))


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
        device = scores.device
        rows, vocab = scores.shape
        seeds = seeds.to(device=device, dtype=torch.int64).reshape(-1, 1)
        offsets = offsets.to(device=device, dtype=torch.int64).reshape(-1, 1)
        best_scores = None
        best_ids = None
        for start in range(0, vocab, _SAMPLING_CHUNK):
            end = min(start + _SAMPLING_CHUNK, vocab)
            token_ids = torch.arange(start, end, dtype=torch.int64, device=device).reshape(1, -1)
            noise = _gumbel_noise(seeds, offsets, token_ids)
            chunk_scores = scores[:, start:end].float() + noise
            chunk_max, chunk_ids = chunk_scores.max(dim=1)
            chunk_ids = chunk_ids + start
            if best_scores is None:
                best_scores, best_ids = chunk_max, chunk_ids
            else:
                better = chunk_max > best_scores
                best_scores = torch.where(better, chunk_max, best_scores)
                best_ids = torch.where(better, chunk_ids, best_ids)
        if best_ids is None:
            return torch.empty((rows, ), dtype=torch.long, device=device)
        return best_ids
