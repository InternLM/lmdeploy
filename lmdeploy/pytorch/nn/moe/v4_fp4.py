# Copyright (c) OpenMMLab. All rights reserved.

import contextvars
import os
from contextlib import contextmanager

import torch
from torch import nn

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.moe import FusedMoEV4FP4BuildSpec
from lmdeploy.pytorch.config import TPMode
from lmdeploy.pytorch.distributed import get_dist_manager, get_ep_world_rank, get_tp_world_rank
from lmdeploy.pytorch.models.patch import get_build_model_context
from lmdeploy.utils import get_logger

from .base import moe_gather_inputs, moe_reduce
from .base import split_size as _split_size

logger = get_logger('lmdeploy')

_BUILD_TARGET_DEVICE: contextvars.ContextVar[torch.device | None] = contextvars.ContextVar(
    '_v4_fp4_build_device', default=None
)


def get_v4_fp4_build_device() -> torch.device | None:
    """Return the active target device during FusedMoEV4FP4 construction, if
    any."""
    return _BUILD_TARGET_DEVICE.get()


@contextmanager
def _v4_fp4_build_device_ctx(device: torch.device):
    token = _BUILD_TARGET_DEVICE.set(device)
    try:
        yield
    finally:
        _BUILD_TARGET_DEVICE.reset(token)

_RAW_FP4_DTYPES = (torch.int8, torch.uint8)
if hasattr(torch, 'float4_e2m1fn_x2'):
    _RAW_FP4_DTYPES = (*_RAW_FP4_DTYPES, torch.float4_e2m1fn_x2)
_RAW_E8M0_DTYPES: tuple[torch.dtype, ...] = (torch.uint8,)
if hasattr(torch, 'float8_e8m0fnu'):
    _RAW_E8M0_DTYPES = (torch.float8_e8m0fnu, *_RAW_E8M0_DTYPES)

_SHARD_BIT_GATE = 1
_SHARD_BIT_UP = 2
_SHARD_BIT_DOWN = 1
_FULL_MASK_GATE_UP = _SHARD_BIT_GATE | _SHARD_BIT_UP
_FULL_MASK_DOWN = _SHARD_BIT_DOWN


def _require_e8m0_dtype() -> torch.dtype:
    dtype = getattr(torch, 'float8_e8m0fnu', None)
    if dtype is None:
        raise RuntimeError('DeepSeek-V4 FP4 MoE requires PyTorch with torch.float8_e8m0fnu support.')
    return dtype


def _shard_bit(weight_type: str, shard_id: str) -> int:
    if weight_type == 'gate_up':
        if shard_id == 'gate':
            return _SHARD_BIT_GATE
        if shard_id == 'up':
            return _SHARD_BIT_UP
    elif weight_type == 'down' and shard_id == 'down':
        return _SHARD_BIT_DOWN
    raise RuntimeError(f'Unsupported shard_id={shard_id} for weight_type={weight_type}')


def _copy_raw_or_cast(dst: torch.Tensor, src: torch.Tensor, raw_dtypes: tuple[torch.dtype, ...]):
    """Copy packed 1-byte tensors via uint8 views so raw bit patterns stay
    exact."""
    if dst.dtype not in raw_dtypes or src.dtype not in raw_dtypes:
        raise TypeError(
            f'Expected packed MXFP4/E8M0 dtype in {raw_dtypes}, got src={src.dtype}, dst={dst.dtype}.'
        )
    if dst.shape != src.shape:
        raise ValueError(f'Shape mismatch: target {tuple(dst.shape)}, loaded {tuple(src.shape)}')
    if src.ndim > 0 and src.stride(-1) != 1:
        src = src.contiguous()
    dst.view(torch.uint8).copy_(src.view(torch.uint8))


class V4ExpertWeights(nn.Module):
    """Local expert-sharded V4 expert weights.

    The checkpoint-native storage is packed FP4 and is consumed directly by the Triton V4 FP4 MoE kernel.
    """

    def __init__(self,
                 num_local_experts: int,
                 in_features: int,
                 out_features: int,
                 expert_offset: int,
                 weight_type: str,
                 device: torch.device):
        super().__init__()
        self.num_local_experts = num_local_experts
        self.in_features = in_features
        self.out_features = out_features
        self.expert_offset = expert_offset
        self.weight_type = weight_type
        self.half_out = out_features // 2

        e8m0_dtype = _require_e8m0_dtype()
        weight = torch.empty((num_local_experts, out_features, in_features // 2), dtype=torch.int8, device=device)
        scale = torch.empty((num_local_experts, out_features, in_features // 32),
                            dtype=e8m0_dtype,
                            device=device)
        self._canonical_weight_shape = tuple(weight.shape)
        self._canonical_scale_shape = tuple(scale.shape)
        self._full_shard_mask = _FULL_MASK_GATE_UP if weight_type == 'gate_up' else _FULL_MASK_DOWN
        self._weight_repacked = False
        self._scale_repacked = False
        self._layout_reset = False
        self._dirty_w: list[int] = [0] * num_local_experts
        self._dirty_s: list[int] = [0] * num_local_experts
        self._has_dirty = False
        self.register_parameter('weight', nn.Parameter(weight, requires_grad=False))
        self.register_parameter('scale', nn.Parameter(scale, requires_grad=False))

        self.weight.weight_loader = self.weight_loader
        self.scale.weight_loader = self.scale_loader

    @property
    def _repacked(self) -> bool:
        return self._weight_repacked and self._scale_repacked

    def _prepare_for_write(self, param: nn.Parameter, *, is_scale: bool):
        if is_scale:
            canon_shape, canon_dtype = self._canonical_scale_shape, _require_e8m0_dtype()
        else:
            canon_shape, canon_dtype = self._canonical_weight_shape, torch.int8
        if tuple(param.data.shape) != canon_shape or param.data.dtype != canon_dtype:
            param.data = torch.empty(canon_shape, dtype=canon_dtype, device=param.device)
            self._layout_reset = True

    def clear_dirty(self):
        self._dirty_w = [0] * self.num_local_experts
        self._dirty_s = [0] * self.num_local_experts
        self._has_dirty = False
        self._layout_reset = False

    def get_dirty_experts(self, *, require_all_if_dirty: bool = False) -> list[int] | None:
        """Return sorted local expert IDs with complete canonical reload, or
        None if clean."""
        full = self._full_shard_mask
        dirty: list[int] = []
        incomplete: list[tuple[int, int, int]] = []
        for local_id, (dw, ds) in enumerate(zip(self._dirty_w, self._dirty_s)):
            if dw == 0 and ds == 0:
                continue
            if dw == full and ds == full:
                dirty.append(local_id)
            else:
                incomplete.append((local_id, dw, ds))
        if incomplete:
            raise RuntimeError(
                f'Incomplete canonical reload for repacked {self.weight_type} expert weights '
                f'(expected w_mask={full}, s_mask={full}; incomplete (local_id, w_mask, s_mask)={incomplete[:4]}). '
                'Reload complete weight and scale shards for every modified expert before update_weights().'
            )
        if not dirty:
            return None
        if (require_all_if_dirty or self._layout_reset) and len(dirty) != self.num_local_experts:
            raise RuntimeError(
                f'Partial expert reload ({len(dirty)}/{self.num_local_experts} local experts) is not supported for '
                f'{self.weight_type} under full-tensor layout transform; reload all local experts.'
            )
        return dirty

    def _get_local_param(self, param: nn.Parameter, expert_id: int, shard_id: str):
        local_id = expert_id - self.expert_offset
        if local_id < 0 or local_id >= self.num_local_experts:
            return None
        if self.weight_type == 'gate_up':
            if shard_id == 'gate':
                return param.data[local_id, :self.half_out]
            if shard_id == 'up':
                return param.data[local_id, self.half_out:]
        elif self.weight_type == 'down' and shard_id == 'down':
            return param.data[local_id]
        raise RuntimeError(f'Unsupported shard_id={shard_id} for weight_type={self.weight_type}')

    def _validate_loaded_shard(self, loaded_weight: torch.Tensor, shard_id: str, *, is_scale: bool):
        raw_dtypes = _RAW_E8M0_DTYPES if is_scale else _RAW_FP4_DTYPES
        if loaded_weight.dtype not in raw_dtypes:
            raise TypeError(
                f'Expected packed MXFP4/E8M0 dtype in {raw_dtypes} for {self.weight_type}.{shard_id}, '
                f'got {loaded_weight.dtype}.'
            )
        rows = self.half_out if self.weight_type == 'gate_up' else self.out_features
        cols = self.in_features // (32 if is_scale else 2)
        expected_shape = (rows, cols)
        if tuple(loaded_weight.shape) != expected_shape:
            raise ValueError(
                f'Shape mismatch for {self.weight_type}.{shard_id}: '
                f'expected {expected_shape}, got {tuple(loaded_weight.shape)}'
            )

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, expert_id: int, shard_id: str):
        local_id = expert_id - self.expert_offset
        if local_id < 0 or local_id >= self.num_local_experts:
            return
        bit = _shard_bit(self.weight_type, shard_id)
        self._validate_loaded_shard(loaded_weight, shard_id, is_scale=False)
        self._prepare_for_write(param, is_scale=False)
        param_data = self._get_local_param(param, expert_id, shard_id)
        _copy_raw_or_cast(param_data, loaded_weight, _RAW_FP4_DTYPES)
        self._dirty_w[local_id] |= bit
        self._has_dirty = True

    def scale_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, expert_id: int, shard_id: str):
        local_id = expert_id - self.expert_offset
        if local_id < 0 or local_id >= self.num_local_experts:
            return
        bit = _shard_bit(self.weight_type, shard_id)
        self._validate_loaded_shard(loaded_weight, shard_id, is_scale=True)
        self._prepare_for_write(param, is_scale=True)
        param_data = self._get_local_param(param, expert_id, shard_id)
        _copy_raw_or_cast(param_data, loaded_weight, _RAW_E8M0_DTYPES)
        self._dirty_s[local_id] |= bit
        self._has_dirty = True

    def update(self, weight: torch.Tensor, scale: torch.Tensor, *, repacked: bool = False, clear_dirty: bool = True):
        if weight is not self.weight:
            weight_loader = self.weight.weight_loader
            weight = nn.Parameter(weight, requires_grad=False)
            weight.weight_loader = weight_loader
            self.register_parameter('weight', weight)
        if scale is not self.scale:
            scale_loader = self.scale.weight_loader
            scale = nn.Parameter(scale, requires_grad=False)
            scale.weight_loader = scale_loader
            self.register_parameter('scale', scale)
        self._weight_repacked = repacked
        self._scale_repacked = repacked
        if clear_dirty:
            self.clear_dirty()


class V4ExpertTPWeights(nn.Module):
    """Checkpoint-native V4 expert weights for TP-sharded fused MoE.

    Unlike the older experimental implementation, these tensors keep all routed experts and shard only the expert FFN
    dimension across TP ranks. That matches lmdeploy's generic fused-MoE runtime and the vLLM integration strategy we
    are aligning to.
    """

    def __init__(self,
                 num_experts: int,
                 hidden_dim: int,
                 ffn_dim: int,
                 weight_type: str,
                 device: torch.device,
                 uniform_pad_align: int | None = None):
        super().__init__()
        tp, rank = get_tp_world_rank('moe')
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.weight_type = weight_type
        self.tp = tp
        self.rank = rank
        if uniform_pad_align is not None:
            if uniform_pad_align <= 0 or (uniform_pad_align % 32) != 0:
                raise ValueError(f'uniform_pad_align must be a positive multiple of 32, got {uniform_pad_align}.')
            if ffn_dim % tp != 0:
                raise ValueError(f'uniform_pad_align requires ffn_dim ({ffn_dim}) divisible by tp ({tp}).')
            valid_local = ffn_dim // tp
            if valid_local <= 0 or (valid_local % 32) != 0:
                raise ValueError(
                    f'uniform_pad_align requires (ffn_dim // tp) % 32 == 0, got {valid_local} '
                    f'(ffn_dim={ffn_dim}, tp={tp}).'
                )
            self.ffn_split_sizes = [valid_local] * tp
            self.valid_local_ffn_dim = valid_local
            self.local_ffn_dim = ((valid_local + uniform_pad_align - 1) // uniform_pad_align) * uniform_pad_align
        else:
            self.ffn_split_sizes = _split_size(ffn_dim, tp, 128)
            self.local_ffn_dim = self.ffn_split_sizes[rank]
            self.valid_local_ffn_dim = self.local_ffn_dim
        self._is_padded = self.local_ffn_dim != self.valid_local_ffn_dim

        e8m0_dtype = _require_e8m0_dtype()
        alloc = torch.zeros if self._is_padded else torch.empty
        if weight_type == 'gate_up':
            weight = alloc((num_experts, self.local_ffn_dim * 2, hidden_dim // 2),
                           dtype=torch.int8, device=device)
            scale = alloc((num_experts, self.local_ffn_dim * 2, hidden_dim // 32),
                          dtype=e8m0_dtype,
                          device=device)
        elif weight_type == 'down':
            weight = alloc((num_experts, hidden_dim, self.local_ffn_dim // 2),
                           dtype=torch.int8, device=device)
            scale = alloc((num_experts, hidden_dim, self.local_ffn_dim // 32),
                          dtype=e8m0_dtype,
                          device=device)
        else:
            raise RuntimeError(f'Unsupported V4 expert weight_type: {weight_type}')

        self._canonical_weight_shape = tuple(weight.shape)
        self._canonical_scale_shape = tuple(scale.shape)
        self._full_shard_mask = _FULL_MASK_GATE_UP if weight_type == 'gate_up' else _FULL_MASK_DOWN
        self._weight_repacked = False
        self._scale_repacked = False
        self._layout_reset = False
        self._partial_staging = False
        self._staged_w: dict[int, torch.Tensor] = {}
        self._staged_s: dict[int, torch.Tensor] = {}
        self._dirty_w: list[int] = [0] * num_experts
        self._dirty_s: list[int] = [0] * num_experts
        self._has_dirty = False
        self.register_parameter('weight', nn.Parameter(weight, requires_grad=False))
        self.register_parameter('scale', nn.Parameter(scale, requires_grad=False))
        self.weight.weight_loader = self.weight_loader
        self.scale.weight_loader = self.scale_loader

    @property
    def _repacked(self) -> bool:
        return self._weight_repacked and self._scale_repacked

    def set_partial_repack_staging(self, enabled: bool):
        self._partial_staging = enabled

    def staged_pair(self, dirty: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather canonical expert rows in the exact order used for the packed
        scatter."""
        def gather(staged):
            values = [staged[i].view(torch.uint8) for i in dirty]
            return torch.stack(values).view(staged[dirty[0]].dtype)
        return gather(self._staged_w), gather(self._staged_s)

    def _prepare_for_write(self, param: nn.Parameter, expert_id: int, *, is_scale: bool):
        if is_scale:
            canon_shape, canon_dtype = self._canonical_scale_shape, _require_e8m0_dtype()
        else:
            canon_shape, canon_dtype = self._canonical_weight_shape, torch.int8
        # Stage both tensors even if a packed scale happens to have its canonical shape.
        if self._partial_staging and self._repacked:
            staged = self._staged_s if is_scale else self._staged_w
            if expert_id not in staged:
                cpu = os.getenv('LMDEPLOY_V41_MOE_STAGE_ON_CPU', '1').strip().lower() not in ('0', 'off', 'false', 'no')
                device = 'cpu' if cpu else param.device
                staged[expert_id] = torch.zeros(canon_shape[1:], dtype=canon_dtype, device=device)
            return staged[expert_id]
        if tuple(param.data.shape) != canon_shape or param.data.dtype != canon_dtype:
            alloc = torch.zeros if self._is_padded else torch.empty
            param.data = alloc(canon_shape, dtype=canon_dtype, device=param.device)
            self._layout_reset = True
        return param.data[expert_id]

    def clear_dirty(self):
        self._staged_w.clear()
        self._staged_s.clear()
        self._dirty_w = [0] * self.num_experts
        self._dirty_s = [0] * self.num_experts
        self._has_dirty = False
        self._layout_reset = False

    def get_dirty_experts(self, *, require_all_if_dirty: bool = False) -> list[int] | None:
        """Return sorted expert IDs with complete canonical reload, or None if
        clean."""
        full = self._full_shard_mask
        dirty: list[int] = []
        incomplete: list[tuple[int, int, int]] = []
        for expert_id, (dw, ds) in enumerate(zip(self._dirty_w, self._dirty_s)):
            if dw == 0 and ds == 0:
                continue
            if dw == full and ds == full:
                dirty.append(expert_id)
            else:
                incomplete.append((expert_id, dw, ds))
        if incomplete:
            raise RuntimeError(
                f'Incomplete canonical reload for {self.weight_type} expert weights '
                f'(expected w_mask={full}, s_mask={full}; incomplete (expert_id, w_mask, s_mask)={incomplete[:4]}). '
                'Reload complete weight and scale shards for every modified expert before update_weights().'
            )
        if not dirty:
            return None
        if (require_all_if_dirty or self._layout_reset) and len(dirty) != self.num_experts:
            raise RuntimeError(
                f'Partial expert reload ({len(dirty)}/{self.num_experts} experts) is not supported for '
                f'{self.weight_type} under full-tensor layout transform; reload all experts.'
            )
        return dirty

    def _split_loaded_weight(self, loaded_weight: torch.Tensor, dim: int, sizes: list[int]):
        return loaded_weight.split(sizes, dim=dim)[self.rank].contiguous()

    def _chunk_loaded_weight(self, loaded_weight: torch.Tensor, shard_id: str, is_scale: bool):
        if self.tp == 1:
            return loaded_weight
        if self.weight_type == 'gate_up':
            assert shard_id in ('gate', 'up')
            return self._split_loaded_weight(loaded_weight, dim=0, sizes=self.ffn_split_sizes)
        assert shard_id == 'down'
        if is_scale:
            sizes = [size // 32 for size in self.ffn_split_sizes]
        else:
            sizes = [size // 2 for size in self.ffn_split_sizes]
        return self._split_loaded_weight(loaded_weight, dim=1, sizes=sizes)

    def _get_target_slice(self, row: torch.Tensor, shard_id: str, *, is_scale: bool = False):
        if self.weight_type == 'gate_up':
            half_out = self.local_ffn_dim
            valid_out = self.valid_local_ffn_dim
            if shard_id == 'gate':
                return row[:valid_out]
            if shard_id == 'up':
                return row[half_out:half_out + valid_out]
        elif self.weight_type == 'down' and shard_id == 'down':
            if not self._is_padded:
                return row
            div = 32 if is_scale else 2
            return row[:, :self.valid_local_ffn_dim // div]
        raise RuntimeError(f'Unsupported shard_id={shard_id} for weight_type={self.weight_type}')

    def _zero_padding_tail(self, row: torch.Tensor, shard_id: str, *, is_scale: bool):
        if not self._is_padded:
            return
        if self.weight_type == 'gate_up':
            half_out = self.local_ffn_dim
            valid_out = self.valid_local_ffn_dim
            if shard_id == 'gate':
                row[valid_out:half_out].zero_()
            elif shard_id == 'up':
                row[half_out + valid_out:].zero_()
        elif self.weight_type == 'down' and shard_id == 'down':
            div = 32 if is_scale else 2
            row[:, self.valid_local_ffn_dim // div:].zero_()

    def _validate_loaded_shard(
        self, loaded_weight: torch.Tensor, expert_id: int, shard_id: str, *, is_scale: bool
    ):
        if expert_id < 0 or expert_id >= self.num_experts:
            raise ValueError(f'expert_id={expert_id} out of range [0, {self.num_experts})')
        raw_dtypes = _RAW_E8M0_DTYPES if is_scale else _RAW_FP4_DTYPES
        if loaded_weight.dtype not in raw_dtypes:
            raise TypeError(
                f'Expected packed MXFP4/E8M0 dtype in {raw_dtypes} for {self.weight_type}.{shard_id}, '
                f'got {loaded_weight.dtype}.'
            )
        div = 32 if is_scale else 2
        if self.weight_type == 'gate_up':
            expected_shape = (self.ffn_dim, self.hidden_dim // div)
        else:
            expected_shape = (self.hidden_dim, self.ffn_dim // div)
        if tuple(loaded_weight.shape) != expected_shape:
            raise ValueError(
                f'Shape mismatch for {self.weight_type}.{shard_id}: '
                f'expected {expected_shape}, got {tuple(loaded_weight.shape)}'
            )

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, expert_id: int, shard_id: str):
        bit = _shard_bit(self.weight_type, shard_id)
        self._validate_loaded_shard(loaded_weight, expert_id, shard_id, is_scale=False)
        loaded_weight = self._chunk_loaded_weight(loaded_weight, shard_id, is_scale=False)
        row = self._prepare_for_write(param, expert_id, is_scale=False)
        target = self._get_target_slice(row, shard_id, is_scale=False)
        _copy_raw_or_cast(target, loaded_weight, _RAW_FP4_DTYPES)
        self._zero_padding_tail(row, shard_id, is_scale=False)
        self._dirty_w[expert_id] |= bit
        self._has_dirty = True

    def scale_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, expert_id: int, shard_id: str):
        bit = _shard_bit(self.weight_type, shard_id)
        self._validate_loaded_shard(loaded_weight, expert_id, shard_id, is_scale=True)
        loaded_weight = self._chunk_loaded_weight(loaded_weight, shard_id, is_scale=True)
        row = self._prepare_for_write(param, expert_id, is_scale=True)
        target = self._get_target_slice(row, shard_id, is_scale=True)
        _copy_raw_or_cast(target, loaded_weight, _RAW_E8M0_DTYPES)
        self._zero_padding_tail(row, shard_id, is_scale=True)
        self._dirty_s[expert_id] |= bit
        self._has_dirty = True

    def update(self, weight: torch.Tensor, scale: torch.Tensor, *, repacked: bool = False, clear_dirty: bool = True):
        if weight is not self.weight:
            weight_loader = self.weight.weight_loader
            weight = nn.Parameter(weight, requires_grad=False)
            weight.weight_loader = weight_loader
            self.register_parameter('weight', weight)
        if scale is not self.scale:
            scale_loader = self.scale.weight_loader
            scale = nn.Parameter(scale, requires_grad=False)
            scale.weight_loader = scale_loader
            self.register_parameter('scale', scale)
        self._weight_repacked = repacked
        self._scale_repacked = repacked
        if clear_dirty:
            self.clear_dirty()


def _resolve_requested_v41_moe_backend(build_ctx) -> tuple[str, bool]:
    """Resolve the requested V4.1 MoE backend from ``build_ctx.moe_backend``
    and ``LMDEPLOY_V41_MOE_BACKEND``.

    Returns ``(normalized_backend, from_cli)``, mapping ``'deepgemm_mega_moe'``
    to ``'mega_moe'`` and deferring ``'default'`` to
    ``LMDEPLOY_V41_MOE_BACKEND`` / ``envs.v41_moe_backend``.
    """
    raw_cli = getattr(build_ctx, 'moe_backend', 'default')
    cli_backend = 'default' if raw_cli is None else str(raw_cli).strip().lower()
    raw_env = os.environ.get('LMDEPLOY_V41_MOE_BACKEND', envs.v41_moe_backend)
    env_backend = str(raw_env).strip().lower()
    if env_backend == 'deepgemm_mega_moe':
        env_backend = 'mega_moe'
    if cli_backend == 'default':
        return env_backend, False
    if cli_backend == 'deepgemm_mega_moe':
        if env_backend not in ('auto', 'mega_moe'):
            raise ValueError(
                "Conflicting MoE backend configuration: moe_backend='deepgemm_mega_moe' "
                f'is incompatible with LMDEPLOY_V41_MOE_BACKEND={env_backend!r}.'
            )
        return 'mega_moe', True
    raise ValueError(
        f'Unsupported moe_backend={cli_backend!r} for DeepSeek-V4.1 FP4 MoE '
        "(expected 'default' or 'deepgemm_mega_moe')."
    )


class FusedMoEV4FP4(nn.Module):
    """Fused MoE for DeepSeek-V4 routed experts with TP + EP support.

    Follows the same pattern as FusedMoEBlockedF8: one class handles both
    TP and EP modes internally. The weight attribute names (gate_up, down)
    are the same regardless of mode; the weight_loader on each parameter
    handles TP/EP sharding internally.

    - TP mode (ep_size == 1): V4ExpertTPWeights — all experts, FFN dim sharded by TP rank.
      Uses TritonFusedMoEV4TPImpl + moe_reduce all-reduce.
    - EP mode (ep_size > 1): V4ExpertWeights — subset of experts, full FFN dim.
      Uses TritonFusedMoEV4FP4EPImpl (handles dispatch/combine internally, no all-reduce).
    """

    def __init__(self,
                 hidden_dim: int,
                 ffn_dim: int,
                 num_experts: int,
                 top_k: int,
                 swiglu_limit: float = 0.0,
                 device: torch.device | None = None,
                 act_group_size: int = 128,
                 enable_v41_mxfp4: bool = False):
        super().__init__()
        if act_group_size not in (32, 128):
            raise ValueError(f'Unsupported act_group_size={act_group_size}; expected 32 or 128.')
        device = torch.device(device) if device is not None else torch.device('cpu')

        dist_ctx = get_dist_manager().current_context()
        dist_config = dist_ctx.dist_config

        self.ep_size, ep_rank = get_ep_world_rank()
        tp, tp_rank = get_tp_world_rank('moe')
        _, tp_mode = dist_config.get_tp_by_layer('moe')

        self.tp = tp
        self.tp_rank = tp_rank
        self.tp_mode = tp_mode
        self.tp_group = dist_ctx.moe_tp_group.gpu_group
        self.gather_group = getattr(dist_ctx.moe_tp_group, 'gpu_gather_group', None)
        self.attn_tp_group = getattr(dist_ctx, 'attn_tp_group', None)
        self.ep_group = getattr(dist_ctx, 'ep_gpu_group', None)
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.top_k = top_k
        self._aborted_gate_up = False
        self._aborted_down = False
        self._aborted_dirty = False

        if self.ep_size > 1 and dist_config.enable_eplb:
            raise NotImplementedError('DeepSeek-V4 FP4 EP does not support enable_eplb yet.')

        build_ctx = get_build_model_context()

        if self.ep_size > 1:
            # EP mode: each rank holds num_experts // ep_size experts.
            if num_experts % self.ep_size != 0:
                raise RuntimeError(f'Number of experts ({num_experts}) must be divisible by ep ({self.ep_size}).')
            num_local_experts = num_experts // self.ep_size
            expert_offset = ep_rank * num_local_experts
            self.expert_offset = expert_offset

            self.gate_up = V4ExpertWeights(num_local_experts,
                                           hidden_dim,
                                           ffn_dim * 2,
                                           expert_offset=expert_offset,
                                           weight_type='gate_up',
                                           device=device)
            self.down = V4ExpertWeights(num_local_experts,
                                        ffn_dim,
                                        hidden_dim,
                                        expert_offset=expert_offset,
                                        weight_type='down',
                                        device=device)

            use_mega_moe = False
            requested_backend, from_cli = (
                _resolve_requested_v41_moe_backend(build_ctx) if enable_v41_mxfp4 else ('auto', False)
            )
            if enable_v41_mxfp4:
                if requested_backend == 'humming_indexed':
                    logger.warning(
                        "LMDEPLOY_V41_MOE_BACKEND='humming_indexed' is incompatible with ep_size=%d "
                        '(requires ep_size=1); falling back to compatible MoE backend.',
                        self.ep_size,
                    )
                elif requested_backend == 'mega_moe' and build_ctx.enable_deterministic:
                    if from_cli:
                        raise ValueError(
                            "moe_backend='deepgemm_mega_moe' is incompatible with enable_deterministic=True."
                        )
                    logger.warning(
                        "LMDEPLOY_V41_MOE_BACKEND='mega_moe' is incompatible with enable_deterministic=True; "
                        'falling back to deterministic Triton MoE backend.'
                    )
                elif requested_backend == 'mega_moe' and device.type not in ('cuda', 'meta'):
                    if from_cli:
                        raise ValueError(
                            f"moe_backend='deepgemm_mega_moe' requires CUDA or meta device, got {device}."
                        )
                    logger.warning(
                        "LMDEPLOY_V41_MOE_BACKEND='mega_moe' is incompatible with device=%s; "
                        'falling back to compatible MoE backend.',
                        device,
                    )
            if enable_v41_mxfp4 and device.type in ('cuda', 'meta'):
                from lmdeploy.pytorch.backends.cuda.moe.v41_mega_moe_fp4 import (
                    build_v41_sm90_mega_moe_impl,
                    should_use_v41_mega_moe,
                )

                use_mega_moe = should_use_v41_mega_moe(
                    backend=requested_backend,
                    ep_size=self.ep_size,
                    ep_group=dist_ctx.ep_gpu_group,
                    dist_config=dist_config,
                    hidden_dim=hidden_dim,
                    ffn_dim=ffn_dim,
                    num_experts=num_experts,
                    top_k=top_k,
                    swiglu_limit=swiglu_limit,
                    enable_deterministic=build_ctx.enable_deterministic,
                    device=device,
                )

            if not enable_v41_mxfp4 and getattr(build_ctx, 'moe_backend', 'default') == 'deepgemm_mega_moe':
                self.impl = build_ctx.mega_moe
                if self.impl is None:
                    raise ValueError('Packed FP4 experts require a MegaMoE runner.')
                self.impl.validate(hidden_dim, ffn_dim, num_experts, top_k, swiglu_limit)
            elif use_mega_moe:
                prefill_cap = getattr(build_ctx, 'max_prefill_token_num', None)
                self.impl = build_v41_sm90_mega_moe_impl(
                    ep_size=self.ep_size,
                    ep_group=dist_ctx.ep_gpu_group,
                    dist_config=dist_config,
                    top_k=top_k,
                    num_experts=num_experts,
                    hidden_dim=hidden_dim,
                    ffn_dim=ffn_dim,
                    expert_offset=expert_offset,
                    swiglu_limit=swiglu_limit,
                    decode_capacity=build_ctx.deep_ep_max_tokens_per_rank,
                    prefill_capacity=prefill_cap,
                    max_decode_width=1 + max(0, int(getattr(build_ctx, 'num_spec_tokens', 0) or 0)),
                    act_group_size=act_group_size,
                )
            else:
                with _v4_fp4_build_device_ctx(device):
                    self.impl = get_backend().build_op(
                        FusedMoEV4FP4BuildSpec(
                            top_k=top_k,
                            num_experts=num_experts,
                            hidden_dim=hidden_dim,
                            ffn_dim=ffn_dim,
                            expert_offset=expert_offset,
                            swiglu_limit=swiglu_limit,
                            scale_fmt='ue8m0',
                            ep_size=self.ep_size,
                            ep_group=dist_ctx.ep_gpu_group,
                            num_max_dispatch_tokens_per_rank=build_ctx.deep_ep_max_tokens_per_rank,
                            enable_v41_mxfp4=enable_v41_mxfp4,
                        ),
                        enable_deterministic=build_ctx.enable_deterministic,
                    )
        else:
            # TP-only mode: all experts, FFN dim sharded by TP rank.
            self.expert_offset = 0
            use_humming_indexed = False
            requested_backend, from_cli = (
                _resolve_requested_v41_moe_backend(build_ctx) if enable_v41_mxfp4 else ('auto', False)
            )
            if enable_v41_mxfp4:
                if requested_backend == 'mega_moe':
                    if from_cli:
                        raise ValueError(
                            "moe_backend='deepgemm_mega_moe' is incompatible with ep_size=1 (requires ep_size > 1)."
                        )
                    logger.warning(
                        "LMDEPLOY_V41_MOE_BACKEND='mega_moe' is incompatible with ep_size=1 "
                        '(requires ep_size > 1); falling back to compatible MoE backend.'
                    )
                elif requested_backend == 'humming_indexed' and build_ctx.enable_deterministic:
                    logger.warning(
                        "LMDEPLOY_V41_MOE_BACKEND='humming_indexed' is incompatible with "
                        'enable_deterministic=True; falling back to deterministic Triton MoE backend.'
                    )
                elif requested_backend == 'humming_indexed' and device.type not in ('cuda', 'meta'):
                    logger.warning(
                        "LMDEPLOY_V41_MOE_BACKEND='humming_indexed' is incompatible with device=%s; "
                        'falling back to compatible MoE backend.',
                        device,
                    )
            if enable_v41_mxfp4 and device.type in ('cuda', 'meta'):
                from lmdeploy.pytorch.backends.cuda.moe.v41_mxfp4 import (
                    HummingIndexedV41MXFP4MoEImpl,
                    humming_w13_pad_align,
                    should_use_v41_humming_indexed,
                )

                use_humming_indexed, _, _ = should_use_v41_humming_indexed(
                    backend=requested_backend,
                    ep_size=1,
                    tp=tp,
                    hidden_dim=hidden_dim,
                    ffn_dim=ffn_dim,
                    enable_deterministic=build_ctx.enable_deterministic,
                    device=device,
                )

            uniform_pad_align = humming_w13_pad_align() if use_humming_indexed else None
            self.gate_up = V4ExpertTPWeights(num_experts,
                                             hidden_dim,
                                             ffn_dim,
                                             weight_type='gate_up',
                                             device=device,
                                             uniform_pad_align=uniform_pad_align)
            self.down = V4ExpertTPWeights(num_experts,
                                          hidden_dim,
                                          ffn_dim,
                                          weight_type='down',
                                          device=device,
                                          uniform_pad_align=uniform_pad_align)

            if use_humming_indexed:
                self.gate_up.set_partial_repack_staging(True)
                self.down.set_partial_repack_staging(True)
                self.impl = HummingIndexedV41MXFP4MoEImpl(
                    top_k=top_k,
                    num_experts=num_experts,
                    hidden_dim=hidden_dim,
                    ffn_dim=self.gate_up.local_ffn_dim,
                    valid_ffn_dim=self.gate_up.valid_local_ffn_dim,
                    swiglu_limit=swiglu_limit,
                    act_group_size=act_group_size,
                )
            else:
                local_ffn_dim = self.gate_up.local_ffn_dim
                with _v4_fp4_build_device_ctx(device):
                    self.impl = get_backend().build_op(
                        FusedMoEV4FP4BuildSpec(
                            top_k=top_k,
                            num_experts=num_experts,
                            hidden_dim=hidden_dim,
                            ffn_dim=local_ffn_dim,
                            expert_offset=0,
                            swiglu_limit=swiglu_limit,
                            scale_fmt='ue8m0',
                            ep_size=1,
                            ep_group=None,
                            num_max_dispatch_tokens_per_rank=build_ctx.deep_ep_max_tokens_per_rank,
                            enable_v41_mxfp4=enable_v41_mxfp4,
                        ),
                        enable_deterministic=build_ctx.enable_deterministic,
                    )

        self.act_group_size = act_group_size
        self._requires_ep_all_reduce = bool(getattr(self.impl, 'requires_ep_all_reduce', False))
        if hasattr(self.impl, 'set_act_group_size'):
            self.impl.set_act_group_size(act_group_size)

    @property
    def num_local_experts(self) -> int:
        """Number of routed experts owned by this EP rank."""
        return self.num_experts // self.ep_size

    def owns_expert(self, expert_id: int) -> bool:
        """Return whether ``expert_id`` belongs to this EP rank."""
        return 0 <= expert_id - self.expert_offset < self.num_local_experts

    def validate_checkpoint_shard(self, loaded_weight: torch.Tensor, expert_id: int, shard_id: str,
                                  *, is_scale: bool) -> None:
        """Validate the same logical slice the TP or EP loader will write."""
        if not 0 <= expert_id < self.num_experts:
            raise ValueError(f'expert_id={expert_id} out of range [0, {self.num_experts})')
        group = self.down if shard_id == 'down' else self.gate_up
        _shard_bit(group.weight_type, shard_id)
        if self.ep_size > 1:
            # EP loaders ignore globally valid experts owned by other ranks.
            if self.owns_expert(expert_id):
                group._validate_loaded_shard(loaded_weight, shard_id, is_scale=is_scale)
        else:
            group._validate_loaded_shard(loaded_weight, expert_id, shard_id, is_scale=is_scale)

    def abort_weight_update(self, *, force_poison: bool = False):
        """Abort an in-progress weight reload and poison forward() until full
        update_weights() succeeds."""
        gu_dirty = force_poison or bool(
            self.gate_up._has_dirty
            or self.gate_up._layout_reset
            or any(self.gate_up._dirty_w)
            or any(self.gate_up._dirty_s)
        )
        down_dirty = force_poison or bool(
            self.down._has_dirty
            or self.down._layout_reset
            or any(self.down._dirty_w)
            or any(self.down._dirty_s)
        )
        self.gate_up.clear_dirty()
        self.down.clear_dirty()
        if gu_dirty or down_dirty:
            if gu_dirty:
                self._aborted_gate_up = True
                self.gate_up._weight_repacked = False
                self.gate_up._scale_repacked = False
            if down_dirty:
                self._aborted_down = True
                self.down._weight_repacked = False
                self.down._scale_repacked = False
            self._aborted_dirty = self._aborted_gate_up or self._aborted_down
            mark_unrepacked = getattr(self.impl, 'mark_unrepacked', None)
            if mark_unrepacked is not None:
                mark_unrepacked(gate_up=gu_dirty, down=down_dirty)

    @property
    def has_pending_weight_update(self) -> bool:
        """Include incomplete writes, deferred layouts and previously aborted
        reloads."""
        return (self.gate_up._has_dirty or self.down._has_dirty or self._aborted_dirty
                or bool(getattr(self.impl, '_needs_repack', False)))

    def update_weights(self):
        supports_partial = bool(getattr(self.impl, 'supports_partial_expert_repack', False))
        if (getattr(self.gate_up, '_partial_staging', False) and not self._aborted_dirty
                and self.gate_up._repacked and self.down._repacked
                and not self.gate_up._has_dirty and not self.down._has_dirty
                and self.impl._repacked and not self.impl._needs_repack):
            return
        if self._aborted_gate_up:
            reloaded_gu = self.gate_up.get_dirty_experts(require_all_if_dirty=True)
            if reloaded_gu is None or len(reloaded_gu) != len(self.gate_up._dirty_w):
                raise RuntimeError(
                    'Cannot finalize aborted gate_up expert weights without reloading all local experts.'
                )
        if self._aborted_down:
            reloaded_d = self.down.get_dirty_experts(require_all_if_dirty=True)
            if reloaded_d is None or len(reloaded_d) != len(self.down._dirty_w):
                raise RuntimeError(
                    'Cannot finalize aborted down expert weights without reloading all local experts.'
                )
        gu_dirty = self.gate_up.get_dirty_experts(
            require_all_if_dirty=self.gate_up._repacked and not supports_partial
        )
        d_dirty = self.down.get_dirty_experts(
            require_all_if_dirty=self.down._repacked and not supports_partial
        )

        if supports_partial:
            mark_unrepacked = getattr(self.impl, 'mark_unrepacked', None)
            if mark_unrepacked is not None and (not self.gate_up._repacked or not self.down._repacked):
                mark_unrepacked(gate_up=not self.gate_up._repacked, down=not self.down._repacked)
            # Explicit [] tells impl "already repacked, 0 dirty experts"; None tells impl "full repack".
            gu_arg = None if not self.gate_up._repacked else ([] if gu_dirty is None else gu_dirty)
            d_arg = None if not self.down._repacked else ([] if d_dirty is None else d_dirty)
            staged = {}
            for name, pair, dirty in (('gate_up', self.gate_up, gu_arg), ('down', self.down, d_arg)):
                if dirty and getattr(pair, '_partial_staging', False):
                    staged[name + '_staged'] = pair.staged_pair(dirty)
            gate_up_weight, gate_up_scale, down_weight, down_scale = self.impl.update_weights(
                self.gate_up.weight,
                self.gate_up.scale,
                self.down.weight,
                self.down.scale,
                gate_up_dirty_experts=gu_arg,
                down_dirty_experts=d_arg,
                **staged,
            )
        else:
            mark_unrepacked = getattr(self.impl, 'mark_unrepacked', None)
            if mark_unrepacked is not None:
                mark_unrepacked(
                    gate_up=(not self.gate_up._repacked) or (gu_dirty is not None),
                    down=(not self.down._repacked) or (d_dirty is not None),
                )
            gate_up_weight, gate_up_scale, down_weight, down_scale = self.impl.update_weights(
                self.gate_up.weight, self.gate_up.scale, self.down.weight, self.down.scale)

        default_repacked = bool(getattr(self.impl, '_repacked', False))
        gate_up_repacked = bool(getattr(self.impl, '_gate_up_repacked', default_repacked))
        down_repacked = bool(getattr(self.impl, '_down_repacked', default_repacked))
        deferred = bool(getattr(self.impl, '_needs_repack', False))
        self.gate_up.update(gate_up_weight, gate_up_scale, repacked=gate_up_repacked, clear_dirty=not deferred)
        self.down.update(down_weight, down_scale, repacked=down_repacked, clear_dirty=not deferred)
        if not deferred:
            self._aborted_gate_up = False
            self._aborted_down = False
            self._aborted_dirty = False

    @property
    def needs_post_all_reduce(self) -> bool:
        """True when forward() sums partial outputs across TP ranks after
        MoE."""
        if self.ep_size > 1:
            return self._requires_ep_all_reduce
        return self.tp > 1 and self.tp_mode == TPMode.DEFAULT

    def release_weights(self, *, drop_residuals: bool = False):
        release = getattr(self.impl, 'release_weights', None)
        if release is not None:
            release(drop_residuals=drop_residuals)
        if drop_residuals:
            self._aborted_gate_up = False
            self._aborted_down = False
            self._aborted_dirty = False
            for mod in (self.gate_up, self.down):
                mod._weight_repacked = False
                mod._scale_repacked = False
                mod.clear_dirty()

    def release_workspaces(self):
        release_ws = getattr(self.impl, 'release_workspaces', None)
        if release_ws is not None:
            release_ws()

    def restore_workspaces(self):
        restore_ws = getattr(self.impl, 'restore_workspaces', None)
        if restore_ws is not None:
            restore_ws()

    def _apply(self, fn, recurse=True):
        """Release transient GPU buffers on offload and restore/repack on
        return to CUDA."""
        gate_up = self._modules.get('gate_up')
        weight = gate_up._parameters.get('weight') if gate_up is not None else None
        was_cuda = weight is not None and weight.is_cuda
        result = super()._apply(fn, recurse=recurse)
        impl = getattr(self, 'impl', None)
        if impl is None or gate_up is None:
            return result
        weight = gate_up._parameters.get('weight')
        if weight is None:
            return result
        is_cuda = weight.is_cuda
        if was_cuda and not is_cuda:
            if weight.device.type == 'meta':
                self.release_weights(drop_residuals=True)
            else:
                offload = getattr(impl, 'offload_residuals', None)
                if offload is not None:
                    offload(weight.device)
                self.release_weights(drop_residuals=False)
        elif not was_cuda and is_cuda:
            if getattr(impl, '_needs_repack', False):
                self.update_weights()
            elif getattr(impl, '_repacked', False):
                ensure = getattr(impl, 'ensure_buffers', None)
                if ensure is not None:
                    ensure(weight.device)
        elif was_cuda and is_cuda and getattr(impl, '_repacked', False):
            ensure = getattr(impl, 'ensure_buffers', None)
            if ensure is not None:
                ensure(weight.device)
        return result

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.LongTensor,
        shared_out: torch.Tensor | None = None,
        all_reduce: bool = True,
    ):
        if self._aborted_dirty:
            raise RuntimeError(
                'Expert weight update was aborted; reload weights and call update_weights() before forward().'
            )
        if (self.gate_up._repacked and self.gate_up._has_dirty) or (self.down._repacked and self.down._has_dirty):
            raise RuntimeError('Expert weights were modified after repack; call update_weights() before forward().')
        if (
            bool(getattr(self.impl, 'requires_weight_repack', False))
            and not getattr(self.impl, '_repacked', False)
            and (self.gate_up._has_dirty or self.down._has_dirty)
        ):
            raise RuntimeError('Expert weights were loaded but not finalized; call update_weights() before forward().')

        is_dp_tp = self.ep_size <= 1 and self.tp > 1 and self.tp_mode == TPMode.DP_TP
        if is_dp_tp:
            gather_group = self.gather_group if self.gather_group is not None else self.tp_group
            hidden_states, topk_weights, topk_ids = moe_gather_inputs(
                hidden_states, topk_weights, topk_ids, group=gather_group
            )

        fused_shared = (
            not is_dp_tp
            and shared_out is not None
            and getattr(self.impl, 'supports_fused_shared_out', False)
            and shared_out.shape == hidden_states.shape
            and shared_out.device == hidden_states.device
        )
        if fused_shared:
            out = self.impl.forward(hidden_states,
                                    topk_weights,
                                    topk_ids,
                                    self.gate_up.weight,
                                    self.gate_up.scale,
                                    self.down.weight,
                                    self.down.scale,
                                    shared_out=shared_out)
        else:
            out = self.impl.forward(hidden_states,
                                    topk_weights,
                                    topk_ids,
                                    self.gate_up.weight,
                                    self.gate_up.scale,
                                    self.down.weight,
                                    self.down.scale)
            if shared_out is not None and not is_dp_tp:
                if shared_out.dtype != out.dtype:
                    shared_out = shared_out.to(out.dtype)
                out.add_(shared_out)
        if not all_reduce:
            if is_dp_tp and shared_out is not None:
                if shared_out.shape != out.shape:
                    raise ValueError(
                        f'shared_out shape {tuple(shared_out.shape)} does not match gathered DP_TP output '
                        f'shape {tuple(out.shape)} when all_reduce=False.'
                    )
                if shared_out.dtype != out.dtype:
                    shared_out = shared_out.to(out.dtype)
                out.add_(shared_out)
            return out
        if self.ep_size > 1:
            if self._requires_ep_all_reduce:
                if self.attn_tp_group is not None and self.attn_tp_group.gpu_group is not None:
                    self.attn_tp_group.all_reduce_(out)
                elif self.ep_group is not None:
                    torch.distributed.all_reduce(out, group=self.ep_group)
            return out
        if (self.tp > 1 and self.tp_mode == TPMode.DEFAULT
                and self.attn_tp_group is not None
                and self.tp_group is self.attn_tp_group.gpu_group):
            self.attn_tp_group.all_reduce_(out)
            return out
        out = moe_reduce(out, rank=self.tp_rank, tp_mode=self.tp_mode, group=self.tp_group)
        if is_dp_tp and shared_out is not None:
            if shared_out.dtype != out.dtype:
                shared_out = shared_out.to(out.dtype)
            out.add_(shared_out)
        return out
