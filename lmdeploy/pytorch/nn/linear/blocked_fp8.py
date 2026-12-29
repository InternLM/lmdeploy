# Copyright (c) OpenMMLab. All rights reserved.
from typing import Any

import torch

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.blockedf8_modules import LinearBlockedF8BuildSpec
from lmdeploy.pytorch.config import TPMode
from lmdeploy.pytorch.models.patch import get_build_model_context
from lmdeploy.pytorch.weight_loader.model_weight_loader import default_weight_loader

from ..quant_utils import quant_blocked_fp8
from ..utils import div_up, get_distribute_size
from .base import LinearBase
from .utils import QKVMixin, check_qkv_split_layout


def _decode_scale_to_fp32(tensor: torch.Tensor, scale_fmt: str | None) -> torch.Tensor:
    """Decode an FP32, E8M0, or uint8 UE8M0 scale tensor to float32."""
    e8m0_dtype = getattr(torch, 'float8_e8m0fnu', None)
    if e8m0_dtype is not None and tensor.dtype == e8m0_dtype:
        return tensor.float()
    if scale_fmt == 'ue8m0' and tensor.dtype == torch.uint8:
        codes = tensor.to(torch.int32)
        # E8M0: 0 -> 2^-127 (fp32 subnormal 0x00400000), 1..254 -> 2^(code-127), 255 -> NaN.
        bits = torch.where(
            codes == 255,
            torch.full_like(codes, 0x7FC00000),
            torch.where(codes == 0, torch.full_like(codes, 0x00400000), codes << 23),
        )
        return bits.view(torch.float32)
    return tensor.to(torch.float32)


class BlockedF8Linear(LinearBase):
    """Blocked f8 linear."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
        scale_fmt: str | None = None,
        colwise: bool = True,
        is_tp: bool = False,
        all_reduce: bool = True,
        dp_gather: bool = False,
        layer_type: str = 'attn',
        block_size: int = 128,
    ):
        super().__init__(dtype=dtype,
                         device=device,
                         colwise=colwise,
                         is_tp=is_tp,
                         all_reduce=all_reduce,
                         dp_gather=dp_gather,
                         layer_type=layer_type)
        self.checkpoint_shape = (out_features, in_features)
        self.block_size = block_size
        self.fp8_dtype = fp8_dtype
        self.scale_fmt = scale_fmt
        if self.is_tp:
            in_features, out_features = self._get_io_features(in_features, out_features, colwise)
        self.impl = get_backend().build_op(
            LinearBlockedF8BuildSpec(
                in_features=in_features,
                out_features=out_features,
                block_size=self.block_size,
                bias=bias,
                output_dtype=self.dtype,
                fp8_dtype=self.fp8_dtype,
                scale_fmt=scale_fmt,
            ),
            enable_deterministic=get_build_model_context().enable_deterministic,
        )
        weight, weight_scale_inv, bias = self.create_weights(in_features, out_features, bias, self.dtype, self.device)
        self.register_all_parameters(weight, weight_scale_inv, bias)

        self.in_features = in_features
        self.out_features = out_features

    def setup_loaders(self):
        """Setup weight loaders."""
        self.weight.weight_loader = self.weight_loader_with_quant
        self.weight_scale_inv.weight_loader = self.weight_loader
        if self.bias is not None:
            self.bias.weight_loader = self.weight_loader

    def register_all_parameters(self,
                                weight: torch.Tensor,
                                weight_scale_inv: torch.Tensor,
                                bias: torch.Tensor | None = None):
        """Register all parameters."""
        weight = torch.nn.Parameter(weight, requires_grad=False)
        weight_scale_inv = torch.nn.Parameter(weight_scale_inv, requires_grad=False)
        if bias is not None:
            bias = torch.nn.Parameter(bias, requires_grad=False)
        self.register_parameter('weight', weight)
        self.register_parameter('weight_scale_inv', weight_scale_inv)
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
        weight = loaded_weight.chunk(world_size, 0)[rank]
        return default_weight_loader(param, weight)

    def _weight_loader_tp_rowwise(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, rank: int,
                                  world_size: int):
        """Weight loader for rowwise linear."""
        if loaded_weight.dim() == 2:
            loaded_weight = loaded_weight.to(param.device)
            weight = loaded_weight.chunk(world_size, 1)[rank]
            return default_weight_loader(param, weight)
        else:
            # bias
            if rank != 0:
                loaded_weight = torch.zeros_like(loaded_weight)
            return default_weight_loader(param, loaded_weight)

    def validate_checkpoint_shape(self, param, weight, shard_id=None):
        """Validate both the global checkpoint and the local TP slice before
        quantization."""
        shape = self.checkpoint_shape
        if param is self.weight_scale_inv:
            shape = tuple(div_up(n, self.block_size) for n in shape)
        if param is self.bias:
            shape = shape[:1]
        if weight.shape != shape:
            raise ValueError(f'Shape mismatch: expected {shape}, got {tuple(weight.shape)}')
        if self.is_tp and (self.colwise or weight.ndim == 2):
            world, rank = self.get_tp_world_rank()
            weight = weight.chunk(world, 0 if self.colwise else 1)[rank]
        if param.shape != weight.shape:
            raise ValueError(f'TP shape mismatch: expected {tuple(param.shape)}, got {tuple(weight.shape)}')

    def weight_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor):
        """Weight loader."""
        if param.dtype == torch.float32 and loaded_weight.dtype != self.fp8_dtype:
            loaded_weight = _decode_scale_to_fp32(loaded_weight, self.scale_fmt)
        if not self.is_tp:
            return default_weight_loader(param, loaded_weight)

        world_size, rank = self.get_tp_world_rank()
        if self.colwise:
            return self._weight_loader_tp_colwise(param, loaded_weight, rank, world_size)
        else:
            return self._weight_loader_tp_rowwise(param, loaded_weight, rank, world_size)

    def generates_weight_scale(self, loaded_weight: torch.Tensor) -> bool:
        """Whether loading this weight also writes its block scales."""
        return loaded_weight.dtype != self.weight.dtype

    def weight_loader_with_quant(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor):
        """Weight loader with weight quant."""
        if self.generates_weight_scale(loaded_weight):
            # quant loaded weight
            quanted_weight, scaling = quant_blocked_fp8(loaded_weight.to(param.device),
                                                        param.dtype,
                                                        self.block_size,
                                                        scale_fmt=self.scale_fmt)
            self.weight_loader(self.weight, quanted_weight)
            self.weight_loader(self.weight_scale_inv, scaling)
        else:
            return self.weight_loader(param, loaded_weight)

    def create_weights(self, in_features: int, out_features: int, bias: bool, dtype: torch.dtype, device: torch.device):
        """Create weights."""
        weight = torch.empty((out_features, in_features), dtype=self.fp8_dtype, device=device)
        weight_scale_inv = torch.empty((div_up(out_features, self.block_size), div_up(in_features, self.block_size)),
                                       dtype=torch.float32,
                                       device=device)
        if bias:
            bias = torch.empty((out_features, ), dtype=dtype, device=device)
        else:
            bias = None
        return weight, weight_scale_inv, bias

    def update_weights(self):
        """Update weights."""
        weight, weight_scale_inv, bias = self.impl.update_weights(self.weight, self.weight_scale_inv, self.bias)
        self.register_all_parameters(weight, weight_scale_inv, bias)

    def _apply(self, fn, recurse=True):
        """Release cached derived weights when offloading off CUDA, and refresh
        on return."""
        weight = self._parameters.get('weight')
        was_cuda = weight is not None and weight.is_cuda
        result = super()._apply(fn, recurse=recurse)
        impl = getattr(self, 'impl', None)
        if impl is None:
            return result
        weight = self._parameters.get('weight')
        is_cuda = weight is not None and weight.is_cuda
        if was_cuda and not is_cuda:
            release = getattr(impl, 'release_weights', None)
            if release is not None:
                release()
        elif not was_cuda and is_cuda:
            cached = getattr(impl, '_bf16_weight', None)
            if getattr(impl, '_needs_refresh', False) or (cached is not None and cached.device != weight.device):
                impl.update_weights(weight, self._parameters.get('weight_scale_inv'), self._parameters.get('bias'))
        return result

    def get_unquantized_weight(self, out_dtype: torch.dtype) -> torch.Tensor:
        """Return the local dequantized weight."""
        out_features, in_features = self.weight.shape
        scale_rows, scale_cols = self.weight_scale_inv.shape
        aligned_shape = (scale_rows * self.block_size, scale_cols * self.block_size)
        weight = self.weight
        if weight.shape != aligned_shape:
            weight = weight.new_zeros(aligned_shape)
            weight[:out_features, :in_features].copy_(self.weight)
        weight = weight.reshape(scale_rows, self.block_size, scale_cols, self.block_size)
        scale = self.weight_scale_inv[:, None, :, None]
        weight = (weight.to(scale.dtype) * scale).to(out_dtype).reshape(aligned_shape)
        return weight[:out_features, :in_features]

    def _forward_default(self, x, all_reduce, tp_sizes):
        """Default forward implement."""
        if self.tp_mode == TPMode.DP_TP:
            rank = self.tp_rank
            return self.impl.forward(x,
                                     self.weight,
                                     self.weight_scale_inv,
                                     self.bias,
                                     all_reduce,
                                     group=self.tp_group,
                                     rank=rank,
                                     scatter_size=tp_sizes)
        else:
            return self.impl.forward(x, self.weight, self.weight_scale_inv, self.bias, all_reduce, group=self.tp_group)


class MergedBlockedF8Linear(BlockedF8Linear):
    """Merged blocked fp8 linear."""

    def __init__(self,
                 in_features: int,
                 all_out_features: list[int],
                 bias: bool,
                 fp8_dtype: torch.dtype = torch.float8_e4m3fn,
                 scale_fmt: str | None = None,
                 replicate: list[bool] | None = None,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None,
                 is_tp: bool = True,
                 out_names: list[int] | None = None,
                 dp_gather: bool = False,
                 layer_type: str = 'attn',
                 block_size: int = 128):
        self.init_tp_args(is_tp, all_reduce=False, colwise=True, layer_type=layer_type)
        if replicate is None:
            replicate = tuple(False for _ in all_out_features)
        self.block_size = block_size
        self.split_section = all_out_features
        self.scale_split_section = [div_up(section, self.block_size) for section in self.split_section]
        all_out_features = self._update_all_out_features(all_out_features, replicate)
        self.all_out_features = all_out_features
        self.replicate = replicate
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
                         fp8_dtype=fp8_dtype,
                         scale_fmt=scale_fmt,
                         colwise=True,
                         is_tp=is_tp,
                         dp_gather=dp_gather,
                         layer_type=layer_type,
                         block_size=block_size)
        self.setup_loaders()

    def setup_loaders(self):
        """Setup weight loaders."""
        self.weight.weight_loader = self.weight_loader_with_quant
        self.weight.weight_spliter = self.weight_spliter
        self.weight._weight_type = 'qweight'
        self.weight_scale_inv.weight_loader = self.weight_loader
        self.weight_scale_inv.weight_spliter = self.weight_spliter
        self.weight_scale_inv._weight_type = 'scales'
        if self.bias is not None:
            self.bias.weight_loader = self.weight_loader
            self.bias.weight_spliter = self.weight_spliter
            self.bias._weight_type = 'bias'

    def _get_io_features(self, in_features: int, out_features: int, colwise: bool):
        """Get io features."""
        return in_features, out_features

    def _update_all_out_features(self, all_out_features: list[int], replicate: list[bool] | None):
        """Update all out features."""
        world_size, rank = self.get_tp_world_rank()
        new_all_out_features = []
        for out_feat, rep in zip(all_out_features, replicate):
            if rep:
                new_all_out_features.append(out_feat)
                continue
            new_out_feat = get_distribute_size(out_feat, world_size, rank)
            new_all_out_features.append(new_out_feat)
        return new_all_out_features

    def _checkpoint_slices(self, param, loaded_weight, shard_id):
        """Validate and slice a merged projection shard against local TP
        storage."""
        world_size, rank = self.get_tp_world_rank()
        if shard_id not in self.out_names_map:
            raise ValueError(f'Unknown merged projection shard {shard_id!r}')
        shard_idx = self.out_names_map[shard_id]
        scales = param is self.weight_scale_inv
        global_sections = self.scale_split_section if scales else self.split_section
        sections = ([div_up(n, self.block_size) for n in self.all_out_features]
                    if scales else self.all_out_features)
        expected = (global_sections[shard_idx], *param.shape[1:])
        if loaded_weight.shape != expected:
            raise ValueError(f'Shape mismatch for shard {shard_id}: '
                             f'expected {expected}, got {tuple(loaded_weight.shape)}')
        param_w = param.data.split(sections, 0)[shard_idx]
        if not self.replicate[shard_idx]:
            loaded_weight = loaded_weight.chunk(world_size, 0)[rank]
        if param_w.shape != loaded_weight.shape:
            raise ValueError(f'TP shape mismatch for shard {shard_id}: '
                             f'expected {tuple(param_w.shape)}, got {tuple(loaded_weight.shape)}')
        return param_w, loaded_weight

    def validate_checkpoint_shape(self, param, weight, shard_id=None):
        """Validate a merged projection shard before quantization or copy."""
        self._checkpoint_slices(param, weight, shard_id)

    def weight_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, shard_id: Any):
        """Weight loader."""
        param_w, loaded_weight = self._checkpoint_slices(param, loaded_weight, shard_id)
        if param is self.weight_scale_inv:
            loaded_weight = _decode_scale_to_fp32(loaded_weight, self.scale_fmt)
        param_w.copy_(loaded_weight)

    def weight_loader_with_quant(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, shard_id: Any):
        """Weight loader with weight quant."""
        if loaded_weight.dtype != param.dtype:
            # quant loaded weight
            quanted_weight, scaling = quant_blocked_fp8(loaded_weight.to(param.device),
                                                        param.dtype,
                                                        self.block_size,
                                                        scale_fmt=self.scale_fmt)
            self.weight_loader(self.weight, quanted_weight, shard_id)
            self.weight_loader(self.weight_scale_inv, scaling, shard_id)
        else:
            return self.weight_loader(param, loaded_weight, shard_id)

    def weight_spliter(self, loaded_weight: torch.Tensor):
        """Weight spliter."""
        if loaded_weight.dim() == 2 and loaded_weight.dtype != self.fp8_dtype:
            return loaded_weight.split(self.scale_split_section, dim=0)
        return loaded_weight.split(self.split_section, dim=0)

    def weight_spliter_lora_b(self, loaded_weight: torch.Tensor):
        return loaded_weight.split(self.split_section, dim=0)


class QKVBlockedF8Linear(MergedBlockedF8Linear, QKVMixin):
    """Qkv blockedf8 linear."""

    def __init__(self,
                 in_features: int,
                 num_q_heads: int,
                 num_kv_heads: int,
                 head_size: int,
                 head_size_v: int,
                 bias: bool = False,
                 fp8_dtype: torch.dtype = torch.float8_e4m3fn,
                 scale_fmt: str | None = None,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None,
                 is_tp: bool = True,
                 dp_gather: bool = False,
                 num_replicate_kv_heads: int = 1,
                 block_size: int = 128):
        self.block_size = block_size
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
                         dtype=dtype,
                         fp8_dtype=fp8_dtype,
                         scale_fmt=scale_fmt,
                         bias=bias,
                         device=device,
                         is_tp=is_tp,
                         out_names=out_names,
                         dp_gather=dp_gather,
                         layer_type='attn',
                         block_size=block_size)

    def _update_all_out_features(self, all_out_features: list[int], replicate: list[bool] | None):
        """Update all out features."""
        return all_out_features

    def weight_loader(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, shard_id: Any):
        """Weight loader."""
        _, rank = self.get_tp_world_rank()
        shard_idx = self.out_names_map[shard_id]

        num_head = self.num_q_heads if shard_id == 'q' \
            else self.num_kv_heads
        head_dim = self.head_size if shard_id in ['q', 'k'] \
            else self.head_size_v
        # update to duplicate k/v for tp_size > num_kv_heads
        rank_idx = rank if shard_id == 'q' \
            else rank // self.num_replicate_kv_heads
        sec_len = num_head * head_dim
        all_out_features = self.all_out_features
        if param._weight_type == 'scales':
            loaded_weight = _decode_scale_to_fp32(loaded_weight, self.scale_fmt)
            all_out_features = [sec // self.block_size for sec in all_out_features]
            sec_len = sec_len // self.block_size

        sec_start = rank_idx * sec_len

        loaded_weight = loaded_weight.narrow(dim=0, start=sec_start, length=sec_len)
        param_w = param.data.split(all_out_features, 0)[shard_idx]
        if param_w.shape != loaded_weight.shape:
            raise ValueError(f'QKV shape mismatch: expected {tuple(param_w.shape)}, got {tuple(loaded_weight.shape)}')
        param_w.copy_(loaded_weight)

    def weight_loader_with_quant(self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, shard_id: Any):
        """Weight loader with weight quant."""
        if loaded_weight.dtype != param.dtype:
            # quant loaded weight
            quanted_weight, scaling = quant_blocked_fp8(loaded_weight.to(param.device),
                                                        param.dtype,
                                                        self.block_size,
                                                        scale_fmt=self.scale_fmt)
            self.weight_loader(self.weight, quanted_weight, shard_id)
            self.weight_loader(self.weight_scale_inv, scaling, shard_id)
        else:
            return self.weight_loader(param, loaded_weight, shard_id)

    def weight_spliter(self, loaded_weight: torch.Tensor, layout: str = 'default'):
        """Weight spliter."""
        check_qkv_split_layout(layout)
        assert layout == 'default'
        qkv_split_section = self.qkv_split_section
        if loaded_weight.dim() == 2 and loaded_weight.dtype != self.fp8_dtype:
            qkv_split_section = [sec // self.block_size for sec in qkv_split_section]
        return loaded_weight.split(qkv_split_section, dim=0)
