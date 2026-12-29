# Copyright (c) OpenMMLab. All rights reserved.

import torch

import lmdeploy.pytorch.distributed as dist

from ..default.linear import DefaultLinearImpl


class CudaLinearImpl(DefaultLinearImpl):
    """CUDA unquantized linear implementation with SM90 small-M BF16 fast
    path."""

    def forward(self,
                x: torch.Tensor,
                weight: torch.Tensor,
                bias: torch.Tensor | None = None,
                all_reduce: bool = False,
                group: dist.ProcessGroup = None,
                rank: int = 0,
                scatter_size: list[int] = None):
        """forward."""
        if (bias is None and not all_reduce and x.ndim >= 2
                and x.is_cuda and x.dtype == weight.dtype == torch.bfloat16
                and not torch.is_grad_enabled()):
            flat = x.flatten(0, -2)
            if flat.size(0) <= 64:
                from lmdeploy.pytorch.kernels.cuda.qwen4_small_m_gemm import small_m_bf16_linear

                out = small_m_bf16_linear(flat, weight)
                if out is not None:
                    return out.view(*x.shape[:-1], -1)
        return super().forward(
            x,
            weight,
            bias=bias,
            all_reduce=all_reduce,
            group=group,
            rank=rank,
            scatter_size=scatter_size,
        )
