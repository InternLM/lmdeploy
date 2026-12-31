# Copyright (c) OpenMMLab. All rights reserved.
from functools import cache

import torch

from lmdeploy.pytorch.kernels.cuda import rms_norm

from ..default.norm import DefaultRMSNormGatedImpl, DefaultRMSNormImpl


@cache
def _is_sm90(device: torch.device) -> bool:
    return (device.type == 'cuda' and torch.version.cuda is not None
            and torch.cuda.get_device_capability(device) == (9, 0))


class CudaRMSNormGatedImpl(DefaultRMSNormGatedImpl):
    """Use single-launch CUDA sigmoid-gated RMSNorm or FLA for SiLU gating."""

    def forward(self,
                x: torch.Tensor,
                weight: torch.Tensor | None,
                z: torch.Tensor,
                residual: torch.Tensor | None = None,
                prenorm: bool = False,
                residual_in_fp32: bool = False):
        """Normalize and gate, dispatching single-launch Triton for sigmoid
        D=128."""
        if (self.activation == 'sigmoid' and x.is_cuda and torch.version.cuda is not None
                and not torch.is_grad_enabled() and self.hidden_size == 128 and weight is not None
                and residual is None and not prenorm and not residual_in_fp32):
            from lmdeploy.pytorch.kernels.cuda.qwen4_gated_norm import (
                try_sigmoid_rms_norm,
                try_sigmoid_rms_norm_strided_z,
            )

            z_3d = z[0] if z.ndim == 4 and z.size(0) == 1 else z
            if z_3d.ndim == 3 and not z_3d.is_contiguous():
                out = try_sigmoid_rms_norm_strided_z(x, weight, z_3d, self.eps)
                if out is not None:
                    return out
            z_2d = z if z.shape == x.shape else z.reshape(x.shape)
            out = try_sigmoid_rms_norm(x, weight, z_2d, self.eps)
            if out is not None:
                return out
        return super().forward(x, weight, z, residual, prenorm, residual_in_fp32)


class TritonRMSNormImpl(DefaultRMSNormImpl):
    """Triton RMS norm implementation supporting standard and grouped Qwen4
    variants."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        num_groups: int = 1,
        variant: str = 'standard',
        unfolded_offset: bool = False,
    ):
        super().__init__(
            hidden_size,
            eps=eps,
            num_groups=num_groups,
            variant=variant,
            unfolded_offset=unfolded_offset,
        )

    def forward(self, x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor = None):
        """forward."""
        if self.variant == 'qsa_main':
            if (residual is None and x.is_cuda and torch.version.cuda is not None
                    and self.num_groups == 1 and not self.unfolded_offset):
                from lmdeploy.pytorch.kernels.cuda.qwen4_qsa import try_qsa_main_rms_norm

                out = try_qsa_main_rms_norm(x, weight, self.eps)
                if out is not None:
                    return out
        elif self.variant == 'ple_conv':
            if residual is None and x.is_cuda and torch.version.cuda is not None and self.unfolded_offset:
                from lmdeploy.pytorch.kernels.cuda.qwen4_ple import try_ple_conv_rmsnorm

                out = try_ple_conv_rmsnorm(x, weight, self.hidden_size, self.eps)
                if out is not None:
                    return out
            return super().forward(x, weight, residual)
        elif self.variant == 'ple_grouped':
            if (residual is None and x.is_cuda and torch.version.cuda is not None
                    and not torch.is_grad_enabled() and self.unfolded_offset):
                from lmdeploy.pytorch.kernels.cuda.qwen4_ple import try_ple_grouped_gemma_rmsnorm

                out = try_ple_grouped_gemma_rmsnorm(x, weight, self.hidden_size, self.eps)
                if out is not None:
                    return out
            return super().forward(x, weight, residual)
        elif self.variant in ('gemma', 'gemma_tiled', 'gemma_untiled'):
            if (residual is None and self.unfolded_offset and x.is_cuda and torch.version.cuda is not None
                    and x.dtype == torch.bfloat16 and x.numel() > 0 and x.stride(-1) == 1
                    and not torch.is_grad_enabled()
                    and x.size(-1) == weight.numel() == self.num_groups * self.hidden_size
                    and weight.device == x.device and weight.is_contiguous()):
                from lmdeploy.pytorch.kernels.cuda.qwen4_hc import grouped_gemma_rmsnorm

                if self.variant == 'gemma_tiled':
                    tiled = True if _is_sm90(x.device) else None
                elif self.variant == 'gemma_untiled':
                    tiled = False if _is_sm90(x.device) else None
                else:
                    tiled = None
                return grouped_gemma_rmsnorm(x, weight, self.eps, self.num_groups, tiled=tiled)
            return super().forward(x, weight, residual)

        if self.num_groups > 1 or self.unfolded_offset:
            if (residual is None and self.unfolded_offset and x.is_cuda and torch.version.cuda is not None
                    and not torch.is_grad_enabled()):
                from lmdeploy.pytorch.kernels.cuda.qwen4_ple import try_ple_grouped_gemma_rmsnorm

                out = try_ple_grouped_gemma_rmsnorm(x, weight, self.hidden_size, self.eps)
                if out is not None:
                    return out
            return super().forward(x, weight, residual)

        if not x.is_cuda:
            return super().forward(x, weight, residual)
        if residual is None:
            return rms_norm(x, weight, self.eps)
        return rms_norm(x, weight, self.eps, residual=residual)
