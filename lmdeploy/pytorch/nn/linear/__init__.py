# Copyright (c) Shanghai AI Laboratory. All rights reserved.
from typing import Any

import torch
from torch import nn

from lmdeploy.pytorch.config import TPMode
from lmdeploy.pytorch.devices import get_device_manager
from lmdeploy.pytorch.distributed import get_dist_manager, get_tp_world_rank
from lmdeploy.pytorch.models.patch import get_build_model_context

from .awq import AwqLinear, MergedAwqLinear, QKVAwqLinear
from .blocked_fp8 import BlockedF8Linear, MergedBlockedF8Linear, QKVBlockedF8Linear
from .default import BaseLinear, BatchedLinear, MergedBaseLinear, QKVBaseLinear
from .lora import LoRA  # noqa: F401
from .static_fp8 import (
    MergedStaticF8Linear,
    QKVStaticF8Linear,
    StaticF8Linear,
)
from .tm_gemm import MergedTmGemmLinear, QKVTmGemmLinear, TmGemmLinear
from .tm_quant import MergedTmQuantLinear, QKVTmQuantLinear, TmQuantLinear
from .w8a8 import MergedW8A8Linear, QKVW8A8Linear, StaticW8A8Linear, W8A8Linear


def build_batched_linear(*projections: nn.Module) -> nn.Module:
    """Batch projections already registered by their parent module."""
    if not projections:
        raise ValueError('At least one projection is required.')
    return BatchedLinear(projections)


def _prefer_tm_gemm() -> bool:
    """Whether AWQ W4A16 linears should take the TurboMind GEMM route.

    The env selects the backend family: ``auto`` and ``turbomind`` want the
    TurboMind channel, any other value keeps the historical AWQ Triton
    modules. Only the CUDA backend knows the TurboMind spec.
    """
    from lmdeploy.pytorch import envs as _envs

    if _envs.w4a16_gemm_backend not in ('auto', 'turbomind'):
        return False
    return get_device_manager().current_context().device_type == 'cuda'


def _is_static_per_tensor_fp8(quant_config):
    return (
        quant_config.activation_scheme == 'static'
        and quant_config.weight_block_size is None
    )


def _get_fp8_block_size(quant_config) -> int:
    weight_block_size = getattr(quant_config, 'weight_block_size', None)
    if not weight_block_size:
        return 128
    if len(weight_block_size) != 2 or weight_block_size[0] != weight_block_size[1]:
        raise ValueError(f'Unsupported weight_block_size: {weight_block_size}; expected square [b, b].')
    return int(weight_block_size[0])


def _build_tm_quant_linear(quant_config, lane, *, merged=False, qkv_args=None, **common):
    """Construct the TurboMind float-lane module family member.

    ``lane`` is the dispatch result (``'nvfp4'`` or ``'ct_fp8'``); the
    ct FP8 scale layout follows the parse outcome (group size 128 or a
    resolved weight_block_size = blocked).
    """
    fp8_blocked = quant_config.group_size == 128 or quant_config.weight_block_size is not None
    if qkv_args is not None:
        return QKVTmQuantLinear(lane=lane, fp8_blocked=fp8_blocked, **qkv_args)
    if merged:
        return MergedTmQuantLinear(lane=lane, fp8_blocked=fp8_blocked, **common)
    return TmQuantLinear(lane=lane, fp8_blocked=fp8_blocked, **common)


def build_linear(
    in_features: int,
    out_features: int,
    bias: bool,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    colwise: bool = True,
    is_tp: bool = False,
    quant_config: dict = None,
    all_reduce: bool = True,
    tp_align_size: int = 1,
    dp_gather: bool = False,
    layer_type: str = 'attn',
    prefix: str = '',
    cpu_resident: bool = True,
) -> nn.Module:
    """Build linear."""
    if layer_type is None:
        layer_type = 'attn'
    all_reduce = all_reduce if is_tp else False
    quant_method = None
    if quant_config is not None:
        quant_config = get_build_model_context().quant_config
        quant_method = quant_config.get_quant_method(prefix, module_kind='linear')

    if dp_gather and quant_method is not None:
        assert quant_method in ['fp8'], (f'Do not support dp_gather with quant_method={quant_method}')

    if quant_method is None:
        return BaseLinear(
            in_features,
            out_features,
            bias=bias,
            dtype=dtype,
            device=device,
            colwise=colwise,
            is_tp=is_tp,
            all_reduce=all_reduce,
            tp_align_size=tp_align_size,
            dp_gather=dp_gather,
            layer_type=layer_type,
        )

    if quant_method == 'awq':
        if _prefer_tm_gemm():
            return TmGemmLinear(
                in_features,
                out_features,
                w_bit=quant_config.bits,
                group_size=quant_config.group_size,
                bias=bias,
                device=device,
                colwise=colwise,
                is_tp=is_tp,
                all_reduce=all_reduce,
                layer_type=layer_type,
                prefix=prefix,
                cpu_resident=cpu_resident,
            )
        return AwqLinear(
            in_features,
            out_features,
            w_bit=quant_config.bits,
            group_size=quant_config.group_size,
            bias=bias,
            device=device,
            colwise=colwise,
            is_tp=is_tp,
            all_reduce=all_reduce,
            layer_type=layer_type,
        )
    if quant_method in ('nvfp4', 'ct_fp8'):
        return _build_tm_quant_linear(
            quant_config,
            quant_method,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            device=device,
            colwise=colwise,
            is_tp=is_tp,
            all_reduce=all_reduce,
            layer_type=layer_type,
            prefix=prefix,
            cpu_resident=cpu_resident,
        )
    if quant_method == 'smooth_quant':
        return W8A8Linear(in_features,
                          out_features,
                          bias=bias,
                          dtype=dtype,
                          device=device,
                          colwise=colwise,
                          is_tp=is_tp,
                          all_reduce=all_reduce,
                          quant_dtype=quant_config.quant_dtype,
                          layer_type=layer_type)
    if quant_method == 'modelslim_w8a8_static':
        return StaticW8A8Linear(in_features,
                                out_features,
                                bias=bias,
                                dtype=dtype,
                                device=device,
                                colwise=colwise,
                                is_tp=is_tp,
                                all_reduce=all_reduce,
                                quant_dtype=quant_config.quant_dtype,
                                layer_type=layer_type)
    elif quant_method == 'fp8':
        if _is_static_per_tensor_fp8(quant_config):
            return StaticF8Linear(
                in_features,
                out_features,
                bias=bias,
                fp8_dtype=quant_config.quant_dtype,
                dtype=dtype,
                device=device,
                colwise=colwise,
                is_tp=is_tp,
                all_reduce=all_reduce,
                dp_gather=dp_gather,
                layer_type=layer_type,
            )
        return BlockedF8Linear(
            in_features,
            out_features,
            bias=bias,
            fp8_dtype=quant_config.quant_dtype,
            scale_fmt=quant_config.scale_fmt,
            dtype=dtype,
            device=device,
            colwise=colwise,
            is_tp=is_tp,
            all_reduce=all_reduce,
            dp_gather=dp_gather,
            layer_type=layer_type,
            block_size=_get_fp8_block_size(quant_config),
        )
    else:
        raise RuntimeError(f'Unsupported quant method: {quant_method}')


def build_colwise_linear(
    in_features: int,
    out_features: int,
    bias: bool,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    is_tp: bool = False,
    tp_align_size: int = 1,
    quant_config: dict = None,
    dp_disable_tp: bool = False,
    dp_gather: bool = False,
    check_dist: bool = True,
    layer_type: str = 'attn',
    prefix: str = '',
    cpu_resident: bool = True,
) -> nn.Module:
    """Build columnwise parallel linear layer."""
    if check_dist:
        dist_config = get_dist_manager().current_config()
        tp, tp_mode = dist_config.get_tp_by_layer(layer_type)

        # check is_tp
        is_tp = is_tp if tp > 1 else False
        is_tp = False if (dp_disable_tp and dist_config.dp > 1) else is_tp

        # check dp_gather
        dp_gather = dp_gather if is_tp and tp_mode == TPMode.DP_TP else False

    return build_linear(
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        dtype=dtype,
        device=device,
        colwise=True,
        is_tp=is_tp,
        quant_config=quant_config,
        all_reduce=False,
        tp_align_size=tp_align_size,
        dp_gather=dp_gather,
        layer_type=layer_type,
        prefix=prefix,
        cpu_resident=cpu_resident,
    )


def build_rowwise_linear(
    in_features: int,
    out_features: int,
    bias: bool,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    is_tp: bool = False,
    tp_align_size: int = 1,
    quant_config: dict = None,
    all_reduce: bool = True,
    dp_disable_tp: bool = False,
    check_dist: bool = True,
    layer_type: str = 'attn',
    prefix: str = '',
) -> nn.Module:
    """Build rowwise parallel linear layer."""
    if check_dist:
        dist_config = get_dist_manager().current_config()
        tp, _ = dist_config.get_tp_by_layer(layer_type)
        is_tp = is_tp if tp > 1 else False
        is_tp = False if (dp_disable_tp and dist_config.dp > 1) else is_tp
    return build_linear(
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        dtype=dtype,
        device=device,
        colwise=False,
        is_tp=is_tp,
        quant_config=quant_config,
        all_reduce=all_reduce,
        tp_align_size=tp_align_size,
        layer_type=layer_type,
        prefix=prefix,
    )


def build_merged_colwise_linear(
    in_features: int,
    all_out_features: list[int],
    bias: bool,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    quant_config: dict = None,
    is_tp: bool = True,
    out_names: list[Any] = None,
    dp_gather: bool = False,
    check_dist: bool = True,
    layer_type: str = 'attn',
    prefix: str = '',
    cpu_resident: bool = True,
    source_suffixes: list[str] = None,
):
    """Merge linear."""
    if check_dist and is_tp:
        is_tp = get_tp_world_rank(layer_type)[0] > 1
    quant_method = None
    if quant_config is not None:
        quant_config = get_build_model_context().quant_config
        if source_suffixes and prefix:
            fused_suffix = prefix.rsplit('.', 1)[-1]
            source_decisions = _fused_source_decisions(quant_config, prefix, fused_suffix, source_suffixes)
            if source_decisions is not None and all(decision is None for decision in source_decisions):
                quant_config = None
    if quant_config is not None:
        quant_method = quant_config.get_quant_method(prefix, module_kind='linear')
    if dp_gather and quant_method is not None:
        assert quant_method in ['fp8'], (f'Do not support dp_gather with quant_method={quant_method}')

    if quant_method is None:
        return MergedBaseLinear(in_features=in_features,
                                all_out_features=all_out_features,
                                bias=bias,
                                dtype=dtype,
                                device=device,
                                is_tp=is_tp,
                                out_names=out_names,
                                dp_gather=dp_gather,
                                layer_type=layer_type)

    if quant_method == 'awq':
        if _prefer_tm_gemm():
            return MergedTmGemmLinear(
                in_features,
                all_out_features=all_out_features,
                w_bit=quant_config.bits,
                group_size=quant_config.group_size,
                bias=bias,
                device=device,
                is_tp=is_tp,
                layer_type=layer_type,
                prefix=prefix,
                cpu_resident=cpu_resident,
            )
        return MergedAwqLinear(
            in_features,
            all_out_features=all_out_features,
            w_bit=quant_config.bits,
            group_size=quant_config.group_size,
            bias=bias,
            device=device,
            is_tp=is_tp,
            layer_type=layer_type,
        )
    if quant_method in ('nvfp4', 'ct_fp8'):
        return _build_tm_quant_linear(
            quant_config,
            quant_method,
            merged=True,
            in_features=in_features,
            all_out_features=all_out_features,
            bias=bias,
            device=device,
            is_tp=is_tp,
            out_names=out_names,
            layer_type=layer_type,
            prefix=prefix,
            cpu_resident=cpu_resident,
        )
    if quant_method == 'smooth_quant':
        return MergedW8A8Linear(in_features=in_features,
                                all_out_features=all_out_features,
                                bias=bias,
                                dtype=dtype,
                                device=device,
                                is_tp=is_tp,
                                out_names=out_names,
                                quant_dtype=quant_config.quant_dtype,
                                layer_type=layer_type)
    elif quant_method == 'fp8':
        if _is_static_per_tensor_fp8(quant_config):
            return MergedStaticF8Linear(
                in_features=in_features,
                all_out_features=all_out_features,
                bias=bias,
                fp8_dtype=quant_config.quant_dtype,
                dtype=dtype,
                device=device,
                is_tp=is_tp,
                out_names=out_names,
                dp_gather=dp_gather,
                layer_type=layer_type,
            )
        return MergedBlockedF8Linear(
            in_features=in_features,
            all_out_features=all_out_features,
            bias=bias,
            fp8_dtype=quant_config.quant_dtype,
            scale_fmt=quant_config.scale_fmt,
            dtype=dtype,
            device=device,
            is_tp=is_tp,
            out_names=out_names,
            dp_gather=dp_gather,
            layer_type=layer_type,
            block_size=_get_fp8_block_size(quant_config),
        )
    else:
        raise RuntimeError(f'Unsupported quant method: {quant_method}')


def _fused_source_decisions(quant_config, prefix: str, fused_suffix: str,
                            source_suffixes: list[str]) -> list | None:
    """Resolve ignore rules per source projection name of a fused module.

    Returns None when ignore-rule resolution does not apply (no quant config, no ignore rules, or no usable prefix).
    Otherwise returns the per-source quant method decisions, raising ValueError on mixed outcomes (partial exclusion of
    a fused projection is unsupported).
    """
    if quant_config is None or not getattr(quant_config, 'ignored_layers', None):
        return None
    if not prefix or not fused_suffix:
        return None
    if prefix != fused_suffix and not prefix.endswith(f'.{fused_suffix}'):
        return None
    stem = prefix[:-len(fused_suffix)]
    decisions = [quant_config.get_quant_method(stem + suffix, module_kind='linear')
                 for suffix in source_suffixes]
    if any(decision is None for decision in decisions) and not all(decision is None
                                                                   for decision in decisions):
        ignored = [suffix for suffix, decision in zip(source_suffixes, decisions) if decision is None]
        raise ValueError(f'Fused module {prefix} mixes excluded and quantized source projections: '
                         f'excluded {ignored} while the rest stay quantized. '
                         'Partial exclusion of a fused projection is unsupported.')
    return decisions


def build_qkv_proj(in_features: int,
                   num_q_heads: int,
                   num_kv_heads: int,
                   head_size: int,
                   head_size_v: int = None,
                   bias: bool = False,
                   quant_config: dict = None,
                   dtype: torch.dtype | None = None,
                   device: torch.device | None = None,
                   is_tp: bool = True,
                   num_replicate_kv_heads: int = 1,
                   prefix: str = '',
                   cpu_resident: bool = True,
                   fused_source: bool = False):
    """Build qkv proj."""
    dist_config = get_dist_manager().current_config()
    is_tp = is_tp if dist_config.attn_tp > 1 else False
    quant_method = None
    if quant_config is not None:
        quant_config = get_build_model_context().quant_config
        source_decisions = (None if fused_source else _fused_source_decisions(
            quant_config, prefix, 'qkv_proj', ['q_proj', 'k_proj', 'v_proj']))
        if source_decisions is not None and all(decision is None for decision in source_decisions):
            quant_method = None
        else:
            quant_method = quant_config.get_quant_method(prefix, module_kind='linear')
    if head_size_v is None:
        head_size_v = head_size

    if quant_method is None:
        return QKVBaseLinear(in_features=in_features,
                             num_q_heads=num_q_heads,
                             num_kv_heads=num_kv_heads,
                             head_size=head_size,
                             head_size_v=head_size_v,
                             bias=bias,
                             dtype=dtype,
                             device=device,
                             is_tp=is_tp,
                             num_replicate_kv_heads=num_replicate_kv_heads)

    if quant_method == 'awq':
        if _prefer_tm_gemm():
            return QKVTmGemmLinear(in_features=in_features,
                                   num_q_heads=num_q_heads,
                                   num_kv_heads=num_kv_heads,
                                   head_size=head_size,
                                   head_size_v=head_size_v,
                                   w_bit=quant_config.bits,
                                   group_size=quant_config.group_size,
                                   bias=bias,
                                   device=device,
                                   is_tp=is_tp,
                                   num_replicate_kv_heads=num_replicate_kv_heads,
                                   prefix=prefix,
                                   cpu_resident=cpu_resident)
        return QKVAwqLinear(in_features=in_features,
                            num_q_heads=num_q_heads,
                            num_kv_heads=num_kv_heads,
                            head_size=head_size,
                            head_size_v=head_size_v,
                            w_bit=quant_config.bits,
                            group_size=quant_config.group_size,
                            bias=bias,
                            device=device,
                            is_tp=is_tp,
                            num_replicate_kv_heads=num_replicate_kv_heads)
    if quant_method in ('nvfp4', 'ct_fp8'):
        return _build_tm_quant_linear(
            quant_config,
            quant_method,
            qkv_args=dict(
                in_features=in_features,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                head_size_v=head_size_v,
                bias=bias,
                device=device,
                is_tp=is_tp,
                num_replicate_kv_heads=num_replicate_kv_heads,
                prefix=prefix,
                cpu_resident=cpu_resident,
            ),
        )
    if quant_method == 'smooth_quant':
        return QKVW8A8Linear(in_features=in_features,
                             num_q_heads=num_q_heads,
                             num_kv_heads=num_kv_heads,
                             head_size=head_size,
                             head_size_v=head_size_v,
                             bias=bias,
                             dtype=dtype,
                             device=device,
                             is_tp=is_tp,
                             num_replicate_kv_heads=num_replicate_kv_heads,
                             quant_dtype=quant_config.quant_dtype)
    if quant_method == 'fp8':
        if _is_static_per_tensor_fp8(quant_config):
            return QKVStaticF8Linear(
                in_features=in_features,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                head_size_v=head_size_v,
                bias=bias,
                fp8_dtype=quant_config.quant_dtype,
                dtype=dtype,
                device=device,
                is_tp=is_tp,
                num_replicate_kv_heads=num_replicate_kv_heads,
            )

        return QKVBlockedF8Linear(in_features=in_features,
                                  num_q_heads=num_q_heads,
                                  num_kv_heads=num_kv_heads,
                                  head_size=head_size,
                                  head_size_v=head_size_v,
                                  bias=bias,
                                  fp8_dtype=quant_config.quant_dtype,
                                  scale_fmt=quant_config.scale_fmt,
                                  dtype=dtype,
                                  device=device,
                                  is_tp=is_tp,
                                  dp_gather=False,
                                  num_replicate_kv_heads=num_replicate_kv_heads,
                                  block_size=_get_fp8_block_size(quant_config))
    else:
        raise RuntimeError(f'Unsupported quant method: {quant_method}')


def build_o_proj(
    in_features: int,
    out_features: int,
    bias: bool,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    is_tp: bool = False,
    tp_align_size: int = 1,
    quant_config: dict = None,
    all_reduce: bool = True,
    prefix: str = '',
) -> nn.Module:
    """Build down linear."""
    dist_config = get_dist_manager().current_config()
    is_tp = is_tp if dist_config.attn_tp > 1 else False

    return build_rowwise_linear(
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        dtype=dtype,
        device=device,
        is_tp=is_tp,
        tp_align_size=tp_align_size,
        quant_config=quant_config,
        all_reduce=all_reduce,
        check_dist=False,
        layer_type='attn',
        prefix=prefix,
    )


def build_gateup_linear(
    in_features: int,
    all_out_features: list[int],
    bias: bool,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    quant_config: dict = None,
    is_tp: bool = True,
    out_names: list[Any] = None,
    dp_gather: bool = True,
    prefix: str = '',
    fused_source: bool = False,
    source_suffixes: list[str] | None = None,
):
    """Build gate up linear."""
    dist_config = get_dist_manager().current_config()
    tp, tp_mode = dist_config.get_tp_by_layer('mlp')
    is_tp = is_tp if tp > 1 else False
    dp_gather = dp_gather if is_tp and tp_mode == TPMode.DP_TP else False

    if quant_config is not None and not fused_source and prefix:
        quant_config_obj = get_build_model_context().quant_config
        source_suffixes = source_suffixes or ['gate_proj', 'up_proj']
        source_decisions = _fused_source_decisions(quant_config_obj, prefix, prefix.rsplit('.', 1)[-1], source_suffixes)
        if source_decisions is not None and all(decision is None for decision in source_decisions):
            quant_config = None

    return build_merged_colwise_linear(
        in_features=in_features,
        all_out_features=all_out_features,
        bias=bias,
        dtype=dtype,
        device=device,
        quant_config=quant_config,
        is_tp=is_tp,
        out_names=out_names,
        dp_gather=dp_gather,
        check_dist=False,
        layer_type='mlp',
        prefix=prefix,
    )


def build_down_linear(
    in_features: int,
    out_features: int,
    bias: bool,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    is_tp: bool = False,
    tp_align_size: int = 1,
    quant_config: dict = None,
    all_reduce: bool = True,
    prefix: str = '',
) -> nn.Module:
    """Build down linear."""
    dist_config = get_dist_manager().current_config()
    is_tp = is_tp if dist_config.mlp_tp > 1 else False

    return build_rowwise_linear(
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        dtype=dtype,
        device=device,
        is_tp=is_tp,
        tp_align_size=tp_align_size,
        quant_config=quant_config,
        all_reduce=all_reduce,
        check_dist=False,
        layer_type='mlp',
        prefix=prefix,
    )
