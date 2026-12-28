# Copyright (c) Shanghai AI Lab. All rights reserved.
"""Canonical NVFP4 quantization/dequantization reference shared by tests.

Single source of truth for the compressed-tensors ``nvfp4-pack-quantized``
raw checkpoint layout used by both the TurboMind native tests and the
PyTorch PT-lane tests. Callers keep tiny adapters on top of these cores so
their local return contracts stay unchanged.
"""
from __future__ import annotations

import torch

_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _quantize_nvfp4_core(w_dense: torch.Tensor):
    """Quantize a [N, K] dense weight to the raw NVFP4 checkpoint bundle.

    Follows the compressed-tensors nvfp4-pack-quantized convention: the
    per-tensor ``weight_global_scale`` is the divisor ``2688 / amax_w`` and
    the e4m3 block scales are ``448 * amax_g / amax_w`` (<= 448), so the
    reconstruction is ``codes * scales / global_scale == codes * amax_g/6``.

    Returns ``(bits uint8 [N, K/2], scale float32 [N, K/16],
    global_scale float32)``. Two codes per byte: even k in the low nibble,
    odd k in the high nibble.
    """
    n, k = w_dense.shape
    groups = w_dense.view(n, k // 16, 16)
    amax_w = w_dense.abs().amax().clamp_min(1e-8)
    scale = (groups.abs().amax(dim=-1, keepdim=True) * (448.0 / amax_w)).clamp_max(448.0)
    scale = scale.to(torch.float8_e4m3fn).float()  # quantize the scale itself
    # codes = round(w * global_scale / scale): the fp4 grid covers [-6, 6]
    # regardless of the weight amplitude. Dividing by the raw scale alone
    # (the historical bug) collapses every magnitude code onto zero and
    # makes the reconstruction vacuous.
    scaled = groups * ((2688.0 / amax_w) / scale)

    grid = torch.tensor(_E2M1_VALUES, device=w_dense.device)
    # The grid stores magnitudes: quantize |scaled|, then apply the sign
    # bit. Matching the signed values against the non-negative grid pulled
    # every negative magnitude onto code 0 (-0.0 after the sign), silently
    # dropping the sign path from the roundtrip (review of #5173).
    mag = torch.argmin((scaled.abs().unsqueeze(-1) - grid).abs(), dim=-1)  # [N, K/16, 16]
    sign = (scaled < 0).to(torch.uint8)
    codes = ((mag.to(torch.uint8) & 0x7) | (sign << 3)).view(n, k)  # [N, K]
    # Two codes per byte: even k in the low nibble, odd k in the high nibble.
    bits = codes[..., 0::2] | (codes[..., 1::2] << 4)  # [N, K/2] uint8

    global_scale = (2688.0 / amax_w).float()
    return bits, scale.view(n, k // 16), global_scale


def _dequant_nvfp4_core(bits: torch.Tensor, scale: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """Fp32 reconstruction of a raw NVFP4 bundle -> [N, K].

    ``codes * scales / global_scale`` with the e4m3 table applied per nibble;
    ``scale`` is cast to float so both fp8 and float32 scales work.
    """
    n, k2 = bits.shape
    lo = (bits & 0xF).long()
    hi = (bits >> 4).long()
    table = torch.tensor(_E2M1_VALUES, device=bits.device)
    v_lo = table[lo & 0x7] * torch.where((lo & 8) > 0, -1.0, 1.0)
    v_hi = table[hi & 0x7] * torch.where((hi & 8) > 0, -1.0, 1.0)
    codes = torch.stack((v_lo, v_hi), dim=-1).view(n, k2 * 2)  # [N, K]
    expanded = scale.float().repeat_interleave(16, dim=-1)  # [N, K]
    return codes * expanded / global_scale
