# Copyright (c) OpenMMLab. All rights reserved.
from lmdeploy.pytorch.kernels.cuda.activation import silu_and_mul

from lmdeploy.pytorch.kernels.cuda.v41_router import v41_swiglu_clamp

from ..default.activation import DefaultSiluAndMulImpl


class TritonSiluAndMulImpl(DefaultSiluAndMulImpl):
    """Silu + multiple residual fused implementation."""

    def __init__(self, inplace: bool, swiglu_limit: float | None = None, enable_deterministic: bool = False):
        super().__init__(inplace, swiglu_limit)
        self.enable_deterministic = enable_deterministic

    def forward(self, x):
        """forward."""
        if not x.is_cuda:
            return super().forward(x)
        if self.swiglu_limit is not None:
            if not self.enable_deterministic:
                return v41_swiglu_clamp(x, limit=self.swiglu_limit)
            return super().forward(x)
        out = None
        x_shape = None
        if x.dim() != 2:
            x_shape = x.shape
            x = x.flatten(0, -2)
        if self.inplace:
            out = x.chunk(2, -1)[0]

        out = silu_and_mul(x, out)

        if x_shape is not None:
            out = out.unflatten(0, x_shape[:-1])
        return out
