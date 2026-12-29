# Copyright (c) OpenMMLab. All rights reserved.
import torch

from lmdeploy.utils import get_logger

from ..norm import LayerNormImpl, RMSNormGatedImpl, RMSNormImpl


class DefaultRMSNormImpl(RMSNormImpl):
    """RMS norm implementation api."""

    _UNFOLDED_VARIANTS = ('gemma', 'gemma_tiled', 'gemma_untiled', 'ple_grouped', 'ple_conv')

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        num_groups: int = 1,
        variant: str = 'standard',
        unfolded_offset: bool = False,
    ):
        self.hidden_size = hidden_size
        self.eps = eps
        self.num_groups = num_groups
        self.variant = variant
        self.unfolded_offset = unfolded_offset or variant in self._UNFOLDED_VARIANTS

    def forward(self, x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor = None):
        """forward."""
        input_dtype = x.dtype
        if residual is not None:
            x = x + residual
            residual = x
        x_f32 = x.to(torch.float32)
        if self.num_groups > 1:
            streams = x_f32.unflatten(-1, (self.num_groups, self.hidden_size))
            variance = streams.square().mean(-1, keepdim=True)
            normed = (streams * torch.rsqrt(variance + self.eps)).flatten(-2)
        else:
            variance = x_f32.square().mean(-1, keepdim=True)
            normed = x_f32 * torch.rsqrt(variance + self.eps)
        scale = weight.to(torch.float32)
        if self.unfolded_offset:
            scale = 1.0 + scale
        out = (normed * scale).to(input_dtype)
        if residual is None:
            return out
        return out, residual


class DefaultLayerNormImpl(LayerNormImpl):
    """RMS norm implementation api."""

    def __init__(self, normalized_shape: int, eps: float = 1e-6):
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape, )
        self.normalized_shape = normalized_shape
        self.eps = eps

    def forward(self,
                x: torch.Tensor,
                weight: torch.Tensor = None,
                bias: torch.Tensor = None,
                residual: torch.Tensor = None):
        """forward."""
        if residual is not None:
            x = x + residual
            residual = x
        x = torch.nn.functional.layer_norm(x, self.normalized_shape, weight=weight, bias=bias, eps=self.eps)
        if residual is None:
            return x
        return x, residual


class DefaultRMSNormGatedImpl(RMSNormGatedImpl):
    """FLA adapter shared with backends that previously used the FLA module.

    Keep vendor imports lazy and retain the existing autotuning workaround. The adapter owns no parameters; FLA receives
    the public layer's weight.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = 'silu'):
        self.hidden_size = hidden_size
        self.eps = eps
        self.activation = activation
        self._fla_forward = None

    def forward(self,
                x: torch.Tensor,
                weight: torch.Tensor | None,
                z: torch.Tensor,
                residual: torch.Tensor | None = None,
                prenorm: bool = False,
                residual_in_fp32: bool = False):
        """Call pure-PyTorch FP32 reference for sigmoid/CPU, or FLA for CUDA
        SiLU."""
        if (residual is None and not prenorm and not residual_in_fp32
                and (self.activation == 'sigmoid' or not x.is_cuda)):
            x_f32 = x.to(torch.float32)
            normed = x_f32 * torch.rsqrt(x_f32.square().mean(-1, keepdim=True) + self.eps)
            if weight is not None:
                normed = normed * weight.to(torch.float32)
            z_f32 = (z if z.shape == x.shape else z.reshape(x.shape)).to(torch.float32)
            gate = torch.sigmoid(z_f32) if self.activation == 'sigmoid' else torch.nn.functional.silu(z_f32)
            return (normed * gate).to(x.dtype)
        if self._fla_forward is None:
            from fla.modules.fused_norm_gate import rms_norm_gated
            try:
                # Preserve the old factory's avoidance of NB specialization.
                from fla.modules.fused_norm_gate import layer_norm_gated_fwd_kernel
                keys = layer_norm_gated_fwd_kernel.fn.keys
                if 'NB' in keys:
                    keys.remove('NB')
            except Exception:
                get_logger('lmdeploy').debug('patch layer_norm_gated_fwd_kernel autotuning failed.')
            self._fla_forward = rms_norm_gated
        return self._fla_forward(x,
                                 z,
                                 weight,
                                 None,
                                 self.activation,
                                 residual=residual,
                                 eps=self.eps,
                                 prenorm=prenorm,
                                 residual_in_fp32=residual_in_fp32)
