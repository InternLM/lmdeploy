# Copyright (c) OpenMMLab. All rights reserved.

import torch

from lmdeploy.archs import get_model_arch, search_nested_config
from lmdeploy.messages import TurbomindEngineConfig
from lmdeploy.pytorch.config import (
    _parse_compressed_tensors_config,
    _resolve_ct_fp8_layout,
    override_hf_config,
)
from lmdeploy.utils import get_logger

from ..utils import _get_and_verify_max_len
from . import _tm
from .builders import _torch_dtype_to_cpp
from .models.base import INPUT_MODELS
from .models.utils import source_model_config
from .supported_models import SUPPORTED_ARCHS
from .weight_format import (
    AWQFormat,
    CompressedTensorFormat,
    FP8Format,
    GPTQFormat,
    MXFP4Format,
    NVFP4Format,
    TrivialFormat,
    WeightFormat,
    WeightFormatResolver,
)

logger = get_logger('lmdeploy')


def _build_quantized_formats(
    model_format: str | None,
    group_size: int | None,
    fp8_block_out: int | None = None,
) -> list[WeightFormat]:
    formats: list[WeightFormat] = []
    if model_format in (None, 'hf'):
        pass
    elif model_format == 'awq':
        formats.append(AWQFormat(block_in=group_size))
    elif model_format == 'gptq':
        formats.append(GPTQFormat(block_in=group_size))
    elif model_format == 'compressed-tensors':
        if fp8_block_out is not None:
            # float-quantized FP8 (per-channel / blocked), e.g. Ornith W8A8.
            # Gated on the ct_fp8 class in get_tm_config's float-quantized arm.
            formats.append(FP8Format(block_out=fp8_block_out))
        else:
            formats.append(CompressedTensorFormat(block_in=group_size))
    elif model_format == 'fp8':
        formats.append(FP8Format(block_out=128))
    elif model_format == 'mxfp4':
        formats.append(MXFP4Format())
    elif model_format == 'nvfp4':
        from lmdeploy.pytorch import envs as _pt_envs

        if _pt_envs.tm_kernel_state('nvfp4') == 'off':
            raise ValueError(
                'NVFP4 checkpoints require the TurboMind W4A16 channel and '
                'LMDEPLOY_TM_KERNELS sets the nvfp4 class to off; '
                'dequantize the checkpoint offline or re-enable the class.')
        formats.append(NVFP4Format(block_in=group_size or 16))
    else:
        raise ValueError(f'unknown model_format: {model_format!r}')
    return formats


def _get_executable_dtypes(
        formats: list[WeightFormat],
        device) -> set[str]:
    executable: set[str] = set()

    with torch.cuda.device(device):
        gemm = _tm.Gemm()
        for name in ('bfloat16', 'float16'):
            candidate = _torch_dtype_to_cpp(getattr(torch, name))
            candidate_formats = [
                *formats,
                TrivialFormat(weight_dtype=candidate),
            ]
            if all(
                    candidate in gemm.data_types(
                        fmt.make_data_format())
                    for fmt in candidate_formats):
                executable.add(name)

    return executable


def _deep_merge(base: dict, override: dict, path: str = '') -> dict:
    """Recursively merge override into base, mutating base in-place."""
    for k, v in override.items():
        key_path = f'{path}.{k}' if path else k
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            _deep_merge(base[k], v, key_path)
        else:
            if k not in base:
                logger.warning(f'hf_overrides key "{key_path}" not found in config, applying anyway')
            base[k] = v
    return base


def _apply_hf_overrides(cfg, override: dict):
    """Apply hf_overrides to a Transformers config object or nested dict."""
    override_hf_config(cfg, override)
    return cfg


_DEFAULT_GROUP_SIZES = {
    'awq': 128,
    'gptq': 128,
    'compressed-tensors': 128,
    'fp8': 128,
    'mxfp4': 32,
    'nvfp4': 16,
}

_SUPPORTED_GROUP_SIZES = {
    'awq': frozenset({128}),
    'gptq': frozenset({128}),
    'compressed-tensors': frozenset({32, 128}),
    'fp8': frozenset({128}),
    'mxfp4': frozenset({32}),
    'nvfp4': frozenset({16}),
}


def _validate_quant_group_size(model_format: str | None, group_size: int | None) -> int | None:
    """Normalize and validate quantized group sizes.

    The low-level int4 kernels can be shared across formats, but we only expose the format/group-size combinations that
    are verified end to end.
    """
    if group_size in (None, 0):
        group_size = _DEFAULT_GROUP_SIZES.get(model_format, group_size)

    supported_group_sizes = _SUPPORTED_GROUP_SIZES.get(model_format)
    if supported_group_sizes is not None and group_size not in supported_group_sizes:
        supported = ', '.join(map(str, sorted(supported_group_sizes)))
        raise ValueError(f'Unsupported group_size={group_size} for model_format="{model_format}". '
                         f'Supported group_size values: {supported}.')

    return group_size


def get_registered_name(model_path: str, arch: str = None):
    """Get the registered name of a model. The name will be used to access the
    INPUT_MODELS registry.

    Args:
        model_path (str): the path of the input model
        arch (str): optional architecture string, to avoid reloading config
    """
    if arch is None:
        arch = get_model_arch(model_path)[0]
    register_name = SUPPORTED_ARCHS[arch]
    return register_name


def _resolve_dtype(requested: str, hf_model_cfg,
                   executable: set[str]) -> str:
    """Resolve the request against publisher metadata and executable dtypes."""
    dtype = requested
    if dtype == 'auto':
        if getattr(hf_model_cfg, 'text_config', None):
            hf_model_cfg = hf_model_cfg.text_config
        elif getattr(hf_model_cfg, 'llm_config', None):
            hf_model_cfg = hf_model_cfg.llm_config
        config_dtype = getattr(hf_model_cfg, 'dtype', None)
        if config_dtype is None:
            config_dtype = getattr(hf_model_cfg, 'torch_dtype', None)
        TORCH_DTYPE_MAP = {torch.bfloat16: 'bfloat16', torch.float16: 'float16'}
        dtype = TORCH_DTYPE_MAP.get(config_dtype)
        if dtype not in executable:
            dtype = ('bfloat16' if 'bfloat16' in executable else 'float16')

    if dtype not in executable:
        if 'float16' not in executable:
            raise RuntimeError('no executable data type for this device')
        logger.warning('data type downgraded to float16')
        dtype = 'float16'
    return dtype


def _validate_model_format_request(requested: str | None,
                                   quant_method: str,
                                   ct_format: str | None = None) -> None:
    """Require a direct format match or the FP8/float-quantized alias."""
    if requested is None or requested == quant_method:
        return
    if (requested == 'fp8' and quant_method == 'compressed-tensors'
            and ct_format == 'float-quantized'):
        return
    raise ValueError(f'mismatched quant method: user input "{requested}" '
                     f'vs model quant_config "{quant_method}"')


def get_tm_config(model_path,
                  engine_config: TurbomindEngineConfig,
                  group_size: int = None,
                  trust_remote_code: bool = False):
    """Resolve dtype/model_format/group_size/session_len, mutate engine_config
    in place, build the model.

    Returns:
        tuple: (model, model_path, data_type)
    """
    # 1. Load HF config once; reused for quant_config, dtype, and session_len.
    arch, hf_model_cfg = get_model_arch(model_path, trust_remote_code=trust_remote_code)

    # 2. Reconcile quant_config (unchanged logic from the prior flow).
    quant_config = search_nested_config(
        hf_model_cfg.to_dict(), 'quantization_config')
    fp8_block_out = None
    if quant_config:
        quant_method = quant_config.get('quant_method')
        # `or 0` instead of a default: a top-level `group_size: null` would
        # otherwise crash int() with a TypeError instead of the validated
        # missing-group-size error downstream.
        _group_size = int(quant_config.get('group_size') or 0)
        version = quant_config.get('version')
        _fmt = engine_config.model_format
        _ct_group = None
        _ct_format = None
        if quant_method == 'compressed-tensors':
            groups = quant_config['config_groups']
            _ct_group = groups.get('group_0') or groups.get(sorted(groups)[0])
            _ct_format = _ct_group.get('format') or quant_config.get('format')
            if _ct_format is None:
                raise ValueError(
                    'compressed-tensors quant_config is missing `format`: '
                    f'expected in config_groups entries or at the top level, got {quant_config}')
        _validate_model_format_request(_fmt, quant_method, _ct_format)
        if group_size and group_size != _group_size:
            raise ValueError(f'mismatched quant group size: user input "{group_size}" '
                             f'vs model quant_config "{_group_size}"')

        _model_format = quant_method
        if quant_method == 'awq':
            if version != 'gemm':
                raise ValueError(f'unsupported quant config: {quant_config}')
        elif quant_method == 'gptq':
            if quant_config.get('desc_act', False) or not quant_config.get('sym', True):
                raise ValueError(f'unsupported quant config: {quant_config}')
            # gptq_v2 stores the raw zero point (8) where this engine's AWQ
            # repack assumes v1 semantics (stored = zero_point - 1): serving a
            # v2 checkpoint here would shift every zero point by one, silently.
            # The PyTorch engine and gptq_repack.convert_checkpoint handle v2.
            fmt = (quant_config.get('checkpoint_format') or quant_config.get('format')
                   or quant_config.get('quant_method'))
            if fmt == 'gptq_v2':
                raise ValueError(
                    'gptq_v2 checkpoints are not supported by the TurboMind engine: '
                    'its repack assumes gptq v1 zero-point semantics and would serve '
                    'wrong weights. Use the PyTorch engine or re-quantize without v2.')
        elif quant_method == 'fp8':
            pass
        elif quant_method == 'mxfp4':
            _group_size = 32
        elif quant_method == 'compressed-tensors':
            _, validated_group_size, _, validated_format = _parse_compressed_tensors_config(quant_config)
            if validated_format != _ct_format:
                raise ValueError(f'compressed-tensors format mismatch: {validated_format!r} vs {_ct_format!r}')
            if validated_group_size is not None:
                _group_size = validated_group_size
            # Group keys differ across tools: 'group_0' (compressed-tensors
            # reference) vs 'config_group_0' (e.g. Ornith).
            _first = _ct_group
            _format = _ct_format
            _weights = _first['weights']
            if _format == 'float-quantized':
                from lmdeploy.pytorch import envs as _pt_envs

                if _pt_envs.tm_kernel_state('ct_fp8') == 'off':
                    raise ValueError(
                        'float-quantized FP8 checkpoints require the '
                        'TurboMind FP8 channel and LMDEPLOY_TM_KERNELS sets '
                        'the ct_fp8 class to off; dequantize the checkpoint '
                        'offline or re-enable the class.')
                # FP8 float-quantized (W8A8): map onto the native FP8 path.
                # Blocked-ness comes from the shared layout resolver, never
                # from `group_size null => per-channel` (the canonical
                # llm-compressor blocked output has a null group_size).
                # block_out is the N-direction scale granularity:
                # per-channel -> 1, blocked -> 128.
                if not (_weights['num_bits'] == 8 and _weights['type'] == 'float'):
                    raise ValueError(
                        f'float-quantized expects 8-bit float weights, got '
                        f'{_weights["num_bits"]}-bit {_weights["type"]}')
                _, _layout_gs, _blocked, _ = _resolve_ct_fp8_layout(_weights)
                _group_size = _layout_gs if _layout_gs else 128  # K-direction group (128)
                fp8_block_out = 128 if _blocked else 1
            elif _format == 'pack-quantized':
                _group_size = _weights['group_size']
                _num_bits = _weights['num_bits']
                _type = _weights['type']
                if not (_num_bits == 4 and _type == 'int'):
                    raise ValueError(
                        'pack-quantized requires 4-bit int, '
                        f'but got {_num_bits}-bit {_type}')
            elif _format == 'nvfp4-pack-quantized':
                _group_size = _weights['group_size']
                _num_bits = _weights['num_bits']
                _type = _weights['type']
                if not (_num_bits == 4 and _type == 'float'):
                    raise ValueError(
                        'nvfp4-pack-quantized requires 4-bit float, '
                        f'but got {_num_bits}-bit {_type}')
                if _group_size != 16:
                    raise ValueError(
                        f'nvfp4-pack-quantized requires group_size 16, got {_group_size}')
                _model_format = 'nvfp4'
            else:
                raise ValueError(
                    'compressed-tensors only supports pack-quantized / '
                    f'nvfp4-pack-quantized / float-quantized format, but got {_format}')
        else:
            raise ValueError(f'unsupported quant_config: {quant_config}')

        engine_config.model_format = _model_format
        group_size = _group_size

    group_size = _validate_quant_group_size(engine_config.model_format, group_size)

    # 3. Resolve dtype and format overrides.
    requested_dtype = engine_config.dtype
    quantized_formats = _build_quantized_formats(
        engine_config.model_format, group_size, fp8_block_out=fp8_block_out
    )
    executable = _get_executable_dtypes(
        quantized_formats,
        engine_config.devices[0],
    )
    dtype_name = _resolve_dtype(
        requested_dtype,
        hf_model_cfg,
        executable,
    )
    dtype = getattr(torch, dtype_name)
    data_type = _torch_dtype_to_cpp(dtype)
    resolver = WeightFormatResolver(formats=[
        *quantized_formats,
        TrivialFormat(weight_dtype=data_type),
    ])

    engine_config.dtype = dtype_name

    # 4. Resolve session_len default.
    session_len_default = _get_and_verify_max_len(hf_model_cfg, None)

    # 5. Mutate engine_config with remaining resolved values.
    if engine_config.session_len is None:
        engine_config.session_len = session_len_default
    engine_config.attn_tp_size = engine_config.attn_tp_size or 1
    engine_config.attn_cp_size = engine_config.attn_cp_size or 1
    engine_config.mlp_tp_size = engine_config.mlp_tp_size or 1

    # 6. Build model.
    cfg = source_model_config(hf_model_cfg)
    if engine_config.hf_overrides:
        logger.warning(f'Overriding HF config with {engine_config.hf_overrides}')
        _apply_hf_overrides(cfg, engine_config.hf_overrides)
    registered_name = get_registered_name(model_path, arch=arch)
    model_cls = INPUT_MODELS.get(registered_name)

    # VL aggregate classes declare `_vision = True` to opt into the vision-
    # branch contract: receive `language_model_only` and a dedicated
    # `vision_resolver` (TrivialFormat only, vision-native dtype). Text-only
    # models leave the flag unset and keep the strict (cfg, *, resolver)
    # signature.
    init_kwargs = {}
    if getattr(model_cls, '_vision', False):
        init_kwargs['language_model_only'] = engine_config.language_model_only
        vision_config = getattr(hf_model_cfg, 'vision_config', None)
        if (not engine_config.language_model_only
                and vision_config is not None):
            vision_executable = _get_executable_dtypes(
                [],
                engine_config.devices[0],
            )
            vision_dtype_name = _resolve_dtype(
                requested_dtype,
                vision_config,
                vision_executable,
            )
            vision_dtype = getattr(torch, vision_dtype_name)
            vision_data_type = _torch_dtype_to_cpp(vision_dtype)
            vision_resolver = WeightFormatResolver(formats=[
                TrivialFormat(weight_dtype=vision_data_type),
            ])
            init_kwargs['vision_resolver'] = vision_resolver
            init_kwargs['vision_data_type'] = vision_data_type
    model = model_cls(cfg, resolver=resolver, **init_kwargs)

    return model, model_path, data_type
