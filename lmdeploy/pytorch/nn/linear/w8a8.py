# Copyright (c) OpenMMLab. All rights reserved.
from typing import Any

import torch

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.qmodules import LinearW8A8BuildSpec
from lmdeploy.pytorch.models.patch import get_build_model_context
from lmdeploy.pytorch.weight_loader.model_weight_loader import default_weight_loader

from ..utils import get_distribute_size
from .base import LinearBase
from .utils import QKVMixin, check_qkv_split_layout


class W8A8Linear(LinearBase):
    """W8a8 linear."""

    backend_reduce_scatter = False

    def __init__(self,
                 in_features: int,
                 out_features: int,
                 bias: bool,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None,
                 colwise: bool = True,
                 is_tp: bool = False,
                 all_reduce: bool = True,
                 quant_dtype: torch.dtype | None = torch.int8,
                 layer_type: str = 'attn',
                 dp_gather: bool = False):
        super().__init__(dtype=dtype,
                         device=device,
                         colwise=colwise,
                         is_tp=is_tp,
                         all_reduce=all_reduce,
                         dp_gather=dp_gather,
                         layer_type=layer_type)
        if self.is_tp:
            in_features, out_features = self._get_io_features(in_features, out_features, colwise)
        backend = get_backend()
        self.quant_dtype = quant_dtype
        self.impl = backend.build_op(
            LinearW8A8BuildSpec(
                in_features=in_features,
                out_features=out_features,
                bias=bias,
                output_dtype=self.dtype,
                quant_dtype=quant_dtype,
            ),
            enable_deterministic=get_build_model_context().enable_deterministic,
        )
        weight, scale, bias = self.create_weights(in_features, out_features, bias, self.dtype, self.device)
        self.register_all_parameters(weight, scale, bias)

        self.in_features = in_features
        self.out_features = out_features

    def setup_loaders(self):
        """Setup weight loaders."""
        self.weight.weight_loader = self.weight_loader
        self.scale.weight_loader = self.weight_loader
        if self.bias is not None:
            self.bias.weight_loader = self.weight_loader

    def register_all_parameters(self, weight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None):
        """Register all parameters."""
        weight = torch.nn.Parameter(weight, requires_grad=False)
        scale = torch.nn.Parameter(scale, requires_grad=False)
        if bias is not None:
            bias = torch.nn.Parameter(bias, requires_grad=False)
        self.register_parameter('weight', weight)
        self.register_parameter('scale', scale)
        self.register_parameter('bias', bias)
        self.setup_loaders()

    def _get_io_features(self, in_features: int, out_features: int, colwise: bool):
        """Get io features."""
        world_size, rank = self.get_tp_world_rank()
        if colwise:
            out_features = get_distribute_size(out_features, world_size, rank)
        else:
            in_features = get_distribute_size(in_features, world_size, rank)
        return in_features, out_features

    def _weight_loader_tp_colwise(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, rank: int,
                                  world_size: int):
        """Weight loader for colwise linear."""
        weight = loaded_weight.tensor_split(world_size, 0)[rank]
        return default_weight_loader(param, weight)

    def _weight_loader_tp_rowwise(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, rank: int,
                                  world_size: int):
        """Weight loader for rowwise linear."""
        if loaded_weight.dim() == 2 and param.dtype in (torch.int8, torch.float8_e4m3fn, torch.float8_e5m2):
            loaded_weight = loaded_weight.to(param.device)
            weight = loaded_weight.tensor_split(world_size, 1)[rank]
            return default_weight_loader(param, weight)
        elif loaded_weight.dim() == 2 and loaded_weight.size(1) == 1:
            # scaling
            return default_weight_loader(param, loaded_weight)
        else:
            # bias
            if rank != 0:
                loaded_weight = torch.zeros_like(loaded_weight)
            return default_weight_loader(param, loaded_weight)

    def weight_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor):
        """Weight loader."""
        if not self.is_tp:
            return default_weight_loader(param, loaded_weight)

        world_size, rank = self.get_tp_world_rank()
        if self.colwise:
            return self._weight_loader_tp_colwise(param, loaded_weight, rank, world_size)
        else:
            return self._weight_loader_tp_rowwise(param, loaded_weight, rank, world_size)

    def create_weights(self, in_features: int, out_features: int, bias: bool, dtype: torch.dtype, device: torch.device):
        """Create weights."""
        weight = torch.empty((out_features, in_features), dtype=self.quant_dtype, device=device)
        scale = torch.empty((out_features, 1), dtype=torch.float32, device=device)
        if bias:
            bias = torch.empty((out_features, ), dtype=dtype, device=device)
        else:
            bias = None
        return weight, scale, bias

    def update_weights(self):
        """Update weights."""
        weight, scale, bias = self.impl.update_weights(self.weight, self.scale, self.bias)
        self.register_all_parameters(weight, scale, bias)

    def _gather_dp_input(self, x, tp_sizes):
        gather = super()._gather_dp_input
        if isinstance(x, torch.Tensor):
            return gather(x, tp_sizes)

        from lmdeploy.pytorch.models.q_modules import QTensor

        def gather_param(param):
            if param is None or param.ndim == 0:
                return param
            # Per-token parameters can omit the trailing singleton dimension.
            if param.ndim == x.tensor.ndim - 1:
                return gather(param.unsqueeze(-1), tp_sizes).squeeze(-1)
            return gather(param, tp_sizes)

        return QTensor(gather(x.tensor, tp_sizes), gather_param(x.scale), gather_param(x.zero_point))

    def _forward_default(self, x, all_reduce, tp_sizes):
        """Default forward implement."""
        return self.impl.forward(x, self.weight, self.scale, self.bias, all_reduce, group=self.tp_group)


class StaticW8A8Linear(W8A8Linear):
    """ModelSlim static activation / static weight W8A8 linear.

    The checkpoint stores a per-tensor activation scale/offset and a
    per-output-channel dequant scale/quant bias.  Dynamic ``W8A8Linear`` only
    owns a weight scale, so this class keeps the ModelSlim parameter names
    verbatim to make loading deterministic.
    """

    def __init__(self,
                 in_features: int,
                 out_features: int,
                 bias: bool,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None,
                 colwise: bool = True,
                 is_tp: bool = False,
                 all_reduce: bool = True,
                 quant_dtype: torch.dtype | None = torch.int8,
                 layer_type: str = 'attn',
                 dp_gather: bool = False):
        LinearBase.__init__(self,
                            dtype=dtype,
                            device=device,
                            colwise=colwise,
                            is_tp=is_tp,
                            all_reduce=all_reduce,
                            dp_gather=dp_gather,
                            layer_type=layer_type)
        if bias:
            raise ValueError('ModelSlim static W8A8 uses quant_bias and does not support a floating-point bias.')
        if self.is_tp:
            in_features, out_features = self._get_io_features(in_features, out_features, colwise)
        self.quant_dtype = quant_dtype
        self.impl = get_backend().build_op(
            LinearW8A8BuildSpec(
                in_features=in_features,
                out_features=out_features,
                bias=False,
                output_dtype=self.dtype,
                quant_dtype=quant_dtype,
            ),
            enable_deterministic=get_build_model_context().enable_deterministic,
        )

        self.register_parameter(
            'weight', torch.nn.Parameter(torch.empty((out_features, in_features), dtype=quant_dtype, device=device),
                                         requires_grad=False))
        self.register_parameter(
            'input_scale', torch.nn.Parameter(torch.empty((1, ), dtype=self.dtype, device=device),
                                              requires_grad=False))
        self.register_parameter(
            'input_offset',
            torch.nn.Parameter(torch.empty((1, ), dtype=torch.int8, device=device), requires_grad=False))
        self.register_parameter(
            'deq_scale', torch.nn.Parameter(torch.empty((out_features, ), dtype=torch.float32, device=device),
                                            requires_grad=False))
        self.register_parameter(
            'quant_bias', torch.nn.Parameter(torch.empty((out_features, ), dtype=torch.int32, device=device),
                                             requires_grad=False))
        self.bias = None
        for param in (self.weight, self.input_scale, self.input_offset, self.deq_scale, self.quant_bias):
            param.weight_loader = self.weight_loader

        self.in_features = in_features
        self.out_features = out_features

    def weight_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor):
        """Shard ModelSlim parameters along the same axis as their output."""
        if not self.is_tp:
            return default_weight_loader(param, loaded_weight)

        world_size, rank = self.get_tp_world_rank()
        if self.colwise:
            if param is self.input_scale or param is self.input_offset:
                return default_weight_loader(param, loaded_weight)
            return default_weight_loader(param, loaded_weight.tensor_split(world_size, 0)[rank])

        if param is self.weight:
            return default_weight_loader(param, loaded_weight.tensor_split(world_size, 1)[rank])
        if param is self.quant_bias and rank != 0:
            loaded_weight = torch.zeros_like(loaded_weight)
        return default_weight_loader(param, loaded_weight)

    def update_weights(self):
        """Static parameters are already in the layout consumed by dlinfer."""

    def _forward_default(self, x, all_reduce, tp_sizes):
        quant_bias = self.quant_bias
        _, rank = self.get_tp_world_rank()
        if self.is_tp and not self.colwise and rank != 0:
            quant_bias = None
        return self.impl.forward_static(x,
                                        self.weight,
                                        self.input_scale,
                                        self.input_offset,
                                        self.deq_scale,
                                        quant_bias,
                                        all_reduce,
                                        group=self.tp_group)


class MergedW8A8Linear(W8A8Linear):
    """Merged w8a8 linear."""

    def __init__(self,
                 in_features: int,
                 all_out_features: list[int],
                 bias: bool,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None,
                 is_tp: bool = True,
                 out_names: list[int] | None = None,
                 quant_dtype: torch.dtype = torch.int8,
                 layer_type: str = 'attn',
                 dp_gather: bool = False):
        self.init_tp_args(is_tp, all_reduce=False, colwise=True, layer_type=layer_type)
        self.split_section = all_out_features
        all_out_features = self._update_all_out_features(all_out_features)
        self.all_out_features = all_out_features
        if out_names is None:
            out_names = torch.arange(len(self.all_out_features)).tolist()
        assert len(out_names) == len(self.all_out_features)
        self.out_names_map = dict((name, idx) for idx, name in enumerate(out_names))
        out_features = sum(all_out_features)
        super().__init__(in_features,
                         out_features,
                         bias,
                         dtype,
                         device,
                         colwise=True,
                         is_tp=is_tp,
                         quant_dtype=quant_dtype,
                         dp_gather=dp_gather,
                         layer_type=layer_type)
        self.setup_loaders()

    def setup_loaders(self):
        """Setup weight loaders."""
        self.weight.weight_loader = self.weight_loader
        self.scale.weight_loader = self.weight_loader
        self.weight.weight_spliter = self.weight_spliter
        self.scale.weight_spliter = self.weight_spliter
        if self.bias is not None:
            self.bias.weight_loader = self.weight_loader
            self.bias.weight_spliter = self.weight_spliter

    def _get_io_features(self, in_features: int, out_features: int, colwise: bool):
        """Get io features."""
        return in_features, out_features

    def _update_all_out_features(self, all_out_features: list[int]):
        """Update all out features."""
        world_size, rank = self.get_tp_world_rank()
        new_all_out_features = []
        for out_feat in all_out_features:
            new_out_feat = get_distribute_size(out_feat, world_size, rank)
            new_all_out_features.append(new_out_feat)
        return new_all_out_features

    def weight_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, shard_id: Any):
        """Weight loader."""
        world_size, rank = self.get_tp_world_rank()
        shard_idx = self.out_names_map[shard_id]
        param_w = param.data.split(self.all_out_features, 0)[shard_idx]
        loaded_weight = loaded_weight.tensor_split(world_size, 0)[rank]
        param_w.copy_(loaded_weight)

    def weight_spliter(self, loaded_weight: torch.Tensor):
        """Weight spliter."""
        return loaded_weight.split(self.split_section, dim=0)

    def weight_spliter_lora_b(self, loaded_weight: torch.Tensor):
        return loaded_weight.split(self.split_section, dim=0)


class QKVW8A8Linear(MergedW8A8Linear, QKVMixin):
    """Qkv w8a8 linear."""

    def __init__(self,
                 in_features: int,
                 num_q_heads: int,
                 num_kv_heads: int,
                 head_size: int,
                 head_size_v: int,
                 bias: bool = False,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None,
                 is_tp: bool = True,
                 num_replicate_kv_heads: int = 1,
                 quant_dtype: torch.dtype = torch.int8):
        self.init_tp_args(is_tp, all_reduce=False, colwise=True, layer_type='attn')
        QKVMixin.__init__(self,
                          num_q_heads=num_q_heads,
                          num_kv_heads=num_kv_heads,
                          head_size=head_size,
                          head_size_v=head_size_v,
                          num_replicate_kv_heads=num_replicate_kv_heads,
                          is_tp=is_tp,
                          tp=self.tp,
                          tp_rank=self.tp_rank)

        all_out_features = self.get_qkv_out_feautures()
        out_names = ('q', 'k', 'v')
        super().__init__(in_features,
                         all_out_features,
                         bias=bias,
                         dtype=dtype,
                         device=device,
                         is_tp=is_tp,
                         out_names=out_names,
                         quant_dtype=quant_dtype,
                         layer_type='attn')

    def _update_all_out_features(self, all_out_features: list[int]):
        """Update all out features."""
        return all_out_features

    def weight_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, shard_id: Any):
        """Weight loader."""
        _, rank = self.get_tp_world_rank()
        shard_idx = self.out_names_map[shard_id]
        param_w = param.data.split(self.all_out_features, 0)[shard_idx]
        num_head = self.num_q_heads if shard_id == 'q' \
            else self.num_kv_heads
        head_dim = self.head_size if shard_id in ['q', 'k'] \
            else self.head_size_v
        # update to duplicate k/v for tp_size > num_kv_heads
        rank_idx = rank if shard_id == 'q' \
            else rank // self.num_replicate_kv_heads
        sec_start = rank_idx * num_head * head_dim
        sec_len = num_head * head_dim
        loaded_weight = loaded_weight.narrow(dim=0, start=sec_start, length=sec_len)
        param_w.copy_(loaded_weight)

    def weight_spliter(self, loaded_weight: torch.Tensor, layout: str = 'default'):
        """Weight spliter."""
        check_qkv_split_layout(layout)
        if layout == 'default':
            return loaded_weight.split(self.qkv_split_section, dim=0)
        elif layout == 'hgd':
            assert self.head_size == self.head_size_v
            heads = [sec // self.head_size for sec in self.qkv_split_section]
            kv_heads = heads[-1]
            loaded_weight = loaded_weight.unflatten(0, (kv_heads, -1, self.head_size))
            q = loaded_weight[:, :-2].flatten(0, 2)
            k = loaded_weight[:, -2].flatten(0, 1)
            v = loaded_weight[:, -1].flatten(0, 1)
            return q, k, v
        else:
            raise RuntimeError(f'Unsupported layout: {layout}')

    def weight_spliter_lora_b(self, loaded_weight: torch.Tensor):
        return loaded_weight.split(self.qkv_split_section, dim=0)
