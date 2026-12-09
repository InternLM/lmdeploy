# Copyright (c) OpenMMLab. All rights reserved.
"""Interleaved complex RoPE for V4.1 latent query, KV and output tails."""

import math

import torch


def v41_rope_cos_sin(positions: torch.Tensor, rope_dim: int, base: float,
                      original_seq_len: int = 0, factor: float = 1.,
                      beta_fast: float = 32., beta_slow: float = 1.):
    """Match official plain/YaRN complex frequencies at arbitrary positions."""
    if rope_dim < 2 or rope_dim % 2 or base <= 0 or factor <= 0:
        raise ValueError('Invalid V4.1 RoPE dimensions or scaling.')
    dims = torch.arange(0, rope_dim, 2, device=positions.device, dtype=torch.float32)
    freq = base**(-dims / rope_dim)
    if original_seq_len > 0:
        def corrected(rotations):
            return rope_dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corrected(beta_fast)), 0)
        high = min(math.ceil(corrected(beta_slow)), rope_dim - 1)
        ramp = ((torch.arange(rope_dim // 2, device=positions.device) - low) /
                max(high - low, 1e-3)).clamp(0, 1)
        freq = freq * (1 - ramp) + freq / factor * ramp
    phase = positions.float().unsqueeze(-1) * freq
    return phase.cos(), phase.sin()


def apply_v41_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                      rope_dim: int, inverse: bool = False) -> torch.Tensor:
    """Rotate the last ``rope_dim`` values, preserving the other dimensions."""
    if rope_dim < 2 or rope_dim % 2 or x.size(-1) < rope_dim:
        raise ValueError('V4.1 RoPE width must be even and fit the head.')
    if cos.shape[-1] != rope_dim // 2 or sin.shape != cos.shape:
        raise ValueError('V4.1 RoPE cos/sin shapes do not match the head.')
    unrotated, tail = x[..., :-rope_dim], x[..., -rope_dim:]
    pairs = tail.float().reshape(*tail.shape[:-1], rope_dim // 2, 2)
    while cos.ndim < pairs.ndim - 1:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    sine = -sin if inverse else sin
    real = pairs[..., 0] * cos - pairs[..., 1] * sine
    imag = pairs[..., 1] * cos + pairs[..., 0] * sine
    rotated = torch.stack((real, imag), dim=-1).flatten(-2).to(x.dtype)
    return torch.cat((unrotated, rotated), dim=-1)
