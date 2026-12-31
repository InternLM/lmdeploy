# Copyright (c) OpenMMLab. All rights reserved.

import torch
from torch import nn

from lmdeploy.pytorch.distributed import get_dist_group, get_tp_world_rank
from lmdeploy.pytorch.models.patch import get_build_model_context
from lmdeploy.pytorch.weight_loader.model_weight_loader import default_weight_loader

from ..backends import get_backend
from ..backends.norm import LayerNormBuildSpec, RMSNormBuildSpec, RMSNormGatedBuildSpec
from ..backends.qmodules import RMSNormW8A8BuildSpec
from .utils import chunk_aligned, get_distribute_size


@torch.compile(dynamic=True)
def rms_scale(a: torch.Tensor, b: torch.Tensor, dim: int = -1, eps: float = 1e-6,
              out_dtype: torch.dtype | None = None, use_fp32: bool = True) -> torch.Tensor:
    """A * rsqrt(B.square().mean(dim, keepdim=True) + eps).

    Computation is done in float32. Output dtype is out_dtype if given, else b.dtype.
    """
    result_dtype = out_dtype if out_dtype is not None else b.dtype
    if use_fp32:
        a = a.float()
        b = b.float()
    out = a * torch.rsqrt(b.square().mean(dim, keepdim=True) + eps)
    return out.to(result_dtype)


class RMSNormGated(nn.Module):
    """RMS normalization followed by a SiLU or sigmoid gate.

    Own the scale at ``weight`` so existing ``norm.weight`` and
    ``o_norm.weight`` checkpoint names remain unchanged. Backend
    implementations only perform computation and never register weights.
    """

    def __init__(self,
                 hidden_size: int,
                 eps: float = 1e-6,
                 activation: str = 'silu',
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None,
                 elementwise_affine: bool = True):
        super().__init__()
        spec = RMSNormGatedBuildSpec(hidden_size, eps, activation)
        self.hidden_size = hidden_size
        self.eps = eps
        self.activation = activation
        self.elementwise_affine = elementwise_affine
        weight = torch.ones(hidden_size, dtype=dtype, device=device) if elementwise_affine else None
        self.register_parameter('weight', nn.Parameter(weight, requires_grad=False) if weight is not None else None)
        self.register_parameter('bias', None)
        self.impl = get_backend().build_op(
            spec,
            enable_deterministic=get_build_model_context().enable_deterministic,
        )

    def reset_parameters(self):
        """Initialize the direct multiplicative scale to one."""
        if self.weight is not None:
            nn.init.ones_(self.weight)

    def forward(self,
                x: torch.Tensor,
                z: torch.Tensor,
                residual: torch.Tensor | None = None,
                prenorm: bool = False,
                residual_in_fp32: bool = False):
        """Apply normalization and gating with the selected backend."""
        return self.impl.forward(x, self.weight, z, residual, prenorm, residual_in_fp32)


class RMSNorm(nn.Module):
    """RMS Norm with add residual.

    Args:
        offset_weight: If True, the checkpoint stores the RMSNorm scale as an
            offset from 1. The loader folds and stores the scale in FP32.
            Ascend folds in the checkpoint dtype and stores the scale in the
            model dtype for its native RMSNorm operators.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        quant_config: dict | None = None,
        tp: bool = False,
        align: int = 1,
        prefix: str = '',
        all_reduce_group: str | None = None,
        offset_weight: bool = False,
        num_groups: int = 1,
        variant: str = 'standard',
        unfolded_offset: bool = False,
    ):
        super().__init__()
        backend = get_backend()
        unfolded_variants = ('gemma', 'gemma_tiled', 'gemma_untiled', 'ple_grouped', 'ple_conv')
        if variant in unfolded_variants:
            if offset_weight:
                raise ValueError(f'RMSNorm variant {variant!r} applies (1 + weight) at runtime; '
                                 'do not combine with offset_weight=True.')
            unfolded_offset = True

        quant_method = None
        if quant_config is not None:
            quant_config = get_build_model_context().quant_config
            quant_method = quant_config.get_quant_method(prefix, module_kind='norm')

        w8a8_flag = quant_method == 'smooth_quant'

        if tp:
            world_size, rank = get_tp_world_rank('attn')
            hidden_size = get_distribute_size(hidden_size, world_size, rank, align=align)

        # Ascend's fused residual RMSNorm requires the scale and activations to have the same dtype.
        self._fold_offset_in_fp32 = offset_weight and not unfolded_offset and backend.get_name() != 'ascend'
        if self._fold_offset_in_fp32:
            dtype = torch.float32
        self.register_parameter(
            'weight',
            self.create_weight(hidden_size, dtype, device, num_groups=num_groups, unfolded_offset=unfolded_offset),
        )
        if w8a8_flag:
            spec = RMSNormW8A8BuildSpec(hidden_size, eps, quant_dtype=quant_config.quant_dtype)
        else:
            spec = RMSNormBuildSpec(
                hidden_size,
                eps,
                num_groups=num_groups,
                variant=variant,
                unfolded_offset=unfolded_offset,
            )
        self.impl = backend.build_op(
            spec,
            enable_deterministic=get_build_model_context().enable_deterministic,
        )

        if tp or (offset_weight and not unfolded_offset):
            self.weight.weight_loader = self.weight_loader
        self.hidden_size = hidden_size
        self.num_groups = num_groups
        self.variant = variant
        self.unfolded_offset = unfolded_offset
        self.tp = tp
        self.offset_weight = offset_weight
        self.align = align
        self.eps = eps
        self._all_reduce_group = None
        self._fuse_all_reduce = False
        if all_reduce_group is not None and self.can_handle_all_reduce(all_reduce_group):
            group = get_dist_group(all_reduce_group)
            self._all_reduce_group = group
            self._fuse_all_reduce = group.supports_fused_all_reduce_residual_rms_norm()

    @staticmethod
    def can_handle_all_reduce(layer_type: str) -> bool:
        """Whether this norm can consume a pending all-reduce."""
        return get_dist_group(layer_type).supports_optimized_all_reduce()

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        """Weight loader."""
        if self.offset_weight and not self.unfolded_offset:
            if self._fold_offset_in_fp32:
                loaded_weight = loaded_weight.float()
            loaded_weight = loaded_weight + 1
        if self.tp:
            world_size, rank = get_tp_world_rank('attn')
            loaded_weight = chunk_aligned(loaded_weight, world_size, 0, self.align)[rank]
        default_weight_loader(param, loaded_weight)

    @staticmethod
    def create_weight(
        hidden_size: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        num_groups: int = 1,
        unfolded_offset: bool = False,
    ):
        """Create weight."""
        if dtype is None:
            dtype = torch.float16
        if device is None:
            device = 'cuda'
        weight_size = num_groups * hidden_size
        init = torch.zeros if unfolded_offset else torch.ones
        weight = torch.nn.Parameter(init(weight_size, dtype=dtype, device=device), requires_grad=False)
        return weight

    def forward(self, x: torch.Tensor, residual: torch.Tensor = None):
        """forward."""
        if residual is not None and self._all_reduce_group is not None:
            if self._fuse_all_reduce:
                output = self._all_reduce_group.try_fused_all_reduce_residual_rms_norm(
                    input=x,
                    residual=residual,
                    weight=self.weight,
                    eps=self.eps,
                )
                if output is not None:
                    return output
            self._all_reduce_group.all_reduce_(x)
        return self.impl.forward(x, self.weight, residual)


class LayerNorm(nn.Module):
    """Layer Norm with add residual."""

    def __init__(self,
                 hidden_size: int,
                 eps: float = 1e-6,
                 bias: bool = True,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None):
        super().__init__()
        weight, bias = self.create_weight(hidden_size, bias, dtype, device)
        self.register_parameter('weight', weight)
        self.register_parameter('bias', bias)
        self.impl = get_backend().build_op(
            LayerNormBuildSpec(hidden_size, eps),
            enable_deterministic=get_build_model_context().enable_deterministic,
        )

    @staticmethod
    def create_weight(hidden_size: int,
                      bias: bool = True,
                      dtype: torch.dtype | None = None,
                      device: torch.device | None = None):
        """Create weight."""
        if dtype is None:
            dtype = torch.float16
        if device is None:
            device = 'cuda'
        weight = torch.nn.Parameter(torch.ones(hidden_size, dtype=dtype, device=device), requires_grad=False)
        if bias:
            bias = torch.nn.Parameter(torch.ones(hidden_size, dtype=dtype, device=device), requires_grad=False)
        else:
            bias = None

        return weight, bias

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        """forward."""
        return self.impl.forward(x, self.weight, self.bias, residual)
