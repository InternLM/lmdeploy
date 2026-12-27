# Copyright (c) OpenMMLab. All rights reserved.
"""MACA activation operator implementations."""

from ..activation import SiluAndMulImpl


class MacaSiluAndMulImpl(SiluAndMulImpl):
    """Fused SiLU-and-mul activation on MACA."""

    def __init__(self, inplace: bool = False):
        self.inplace = inplace

    def forward(self, x):
        """Compute silu(gate) * up."""
        from lmdeploy.pytorch.kernels.maca.activation import silu_and_mul

        x_shape = None
        if x.dim() != 2:
            x_shape = x.shape
            x = x.flatten(0, -2)

        out = x.chunk(2, -1)[0] if self.inplace else None
        out = silu_and_mul(x, out)

        if x_shape is not None:
            out = out.unflatten(0, x_shape[:-1])
        return out
