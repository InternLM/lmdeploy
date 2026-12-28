# Copyright (c) OpenMMLab. All rights reserved.

import torch.nn.functional as F
from torch import nn

from ..activation import GeluAndMulImpl, SiluAndMulImpl


class DefaultSiluAndMulImpl(SiluAndMulImpl):
    """Silu + multiple residual fused implementation."""

    def __init__(self, inplace: bool, swiglu_limit: float | None = None):
        self.swiglu_limit = swiglu_limit if (swiglu_limit is not None and swiglu_limit > 0) else None
        self.inplace = inplace
        self.silu = nn.SiLU(inplace)

    def forward(self, x):
        """forward."""
        gate, up = x.chunk(2, -1)
        if self.swiglu_limit is not None:
            limit = self.swiglu_limit
            return (F.silu(gate.float().clamp(max=limit)) * up.float().clamp(-limit, limit)).to(x.dtype)
        return self.silu(gate) * up


class DefaultGeluAndMulImpl(GeluAndMulImpl):
    """Gelu + multiple residual fused implementation."""

    def __init__(self, approximate: str = 'none'):
        self.act = nn.GELU(approximate=approximate)

    def forward(self, x):
        """forward."""
        gate, up = x.chunk(2, -1)
        return self.act(gate) * up
