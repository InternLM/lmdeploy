# Copyright (c) OpenMMLab. All rights reserved.
"""Server-side generation config resolution and sampling parameter merge
helpers."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

from pydantic import BaseModel

from lmdeploy.messages import GenerationConfig
from lmdeploy.utils import get_logger

from .exceptions import ErrorCode, RequestError

logger = get_logger('lmdeploy')
_GENERATION_CONFIG_FIELDS = {field.name for field in dataclasses.fields(GenerationConfig)}


_GLM5_FLASH_ARCH = 'Glm5NextForConditionalGeneration'
_DEEPSEEK_V41_ARCH = 'DeepseekV41ForCausalLM'
_GLM5_FLASH_EFFORT_ALIASES = {'medium': 'high', 'xhigh': 'max', 'ultra': 'max'}
_DEFAULT_REASONING_EFFORTS: tuple[str, ...] = ('low', 'medium', 'high', 'max')
_DEEPSEEK_V41_REASONING_EFFORTS: tuple[str, ...] = ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')
_SUPPORTED_REASONING_EFFORTS_BY_ARCH: dict[str, tuple[str, ...]] = {
    _GLM5_FLASH_ARCH: ('low', 'high', 'max'),
    _DEEPSEEK_V41_ARCH: _DEEPSEEK_V41_REASONING_EFFORTS,
}


def _format_supported_efforts(supported: tuple[str, ...]) -> str:
    return ', '.join(supported[:-1]) + f' and {supported[-1]}'


def resolve_reasoning_effort_alias(engine, effort: str | int | None) -> str | int | None:
    """Resolve API effort aliases for GLM-5.3-Flash."""
    if effort is not None and isinstance(effort, str) and getattr(engine, 'arch', None) == _GLM5_FLASH_ARCH:
        return _GLM5_FLASH_EFFORT_ALIASES.get(effort, effort)
    return effort


def validate_reasoning_effort(
    engine,
    effort: str | int | None,
    *,
    supported_by_arch: dict[str, tuple[str, ...]] | None = None,
) -> None:
    """Reject unsupported architecture-specific reasoning effort levels."""
    if effort is None:
        return
    arch = getattr(engine, 'arch', None)
    model_label = f' for {engine.model_name}' if getattr(engine, '_has_configured_model_name', False) else ''
    if supported_by_arch is not None:
        supported = supported_by_arch.get(arch)
        if supported is None or (isinstance(effort, str) and effort in supported):
            return
        expected = _format_supported_efforts(supported)
        raise RequestError(
            ErrorCode.INVALID_REQUEST,
            f'Unsupported reasoning_effort {effort!r}{model_label}. Supported efforts are {expected}.')

    if arch == _DEEPSEEK_V41_ARCH:
        if (type(effort) is int and 1 <= effort <= 100) or (
                isinstance(effort, str) and effort in _DEEPSEEK_V41_REASONING_EFFORTS):
            return
        expected = _format_supported_efforts(_DEEPSEEK_V41_REASONING_EFFORTS)
        raise RequestError(
            ErrorCode.INVALID_REQUEST,
            f'Unsupported reasoning_effort {effort!r}{model_label}. '
            f'Supported efforts are {expected}, or an integer in [1, 100].')

    supported = _SUPPORTED_REASONING_EFFORTS_BY_ARCH.get(arch, _DEFAULT_REASONING_EFFORTS)
    if isinstance(effort, str) and effort in supported:
        return
    expected = _format_supported_efforts(supported)
    raise RequestError(
        ErrorCode.INVALID_REQUEST,
        f'Unsupported reasoning_effort {effort!r}{model_label}. Supported efforts are {expected}.')


def _filter_gen_config(config: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in config.items() if key in _GENERATION_CONFIG_FIELDS and value is not None}


def _load_hf_generation_config(path: str, trust_remote_code: bool) -> dict[str, Any]:
    from transformers.utils import GENERATION_CONFIG_NAME, cached_file

    try:
        config_file = cached_file(path, GENERATION_CONFIG_NAME)
        # Keep explicit values, even when they match Transformers defaults.
        # Instantiating GenerationConfig also adds defaults for absent fields.
        with open(config_file, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}


def resolve_default_gen_config(
    generation_config: str,
    model_path: str,
    trust_remote_code: bool,
) -> dict[str, Any]:
    """Resolve server-side default generation config from CLI flags."""
    src = generation_config

    if src == 'lmdeploy':
        config: dict[str, Any] = {}
    elif src == 'auto':
        config = _load_hf_generation_config(model_path, trust_remote_code)
    else:
        config = _load_hf_generation_config(src, trust_remote_code)
    config = _filter_gen_config(config)

    if config and src != 'lmdeploy':
        source = "the model's `generation_config.json`" if src == 'auto' else src
        logger.info(
            f'Using default generation config from {source}: {config}. '
            'Use `--generation-config lmdeploy` to disable.')

    return config


def merge_gen_config(
    request_gen_config: dict[str, Any],
    default_gen_config: dict[str, Any],
) -> dict[str, Any]:
    """Merge generation config with request > default_gen_config priority."""
    merged: dict[str, Any] = {}
    for key in set(default_gen_config) | set(request_gen_config):
        if key in request_gen_config:
            merged[key] = request_gen_config[key]
        else:
            merged[key] = default_gen_config[key]
    return merged


def extract_request_gen_config(request: BaseModel) -> dict[str, Any]:
    """Extract explicit non-None GenerationConfig fields from a request."""
    # exclude_unset keeps client-supplied fields plus parser-updated fields,
    # while leaving plain Pydantic defaults available for server defaults.
    allowed_fields = set(type(request).model_fields)
    return {
        key: value
        for key, value in request.model_dump(exclude_unset=True).items()
        if key in allowed_fields and key in _GENERATION_CONFIG_FIELDS and value is not None
    }


def build_generation_config(
    request: BaseModel,
    default_gen_config: dict[str, Any],
    *,
    max_new_tokens: int | None = None,
    **extra_kwargs: Any,
) -> GenerationConfig:
    """Build ``GenerationConfig`` from merged sampling defaults and request
    values."""
    request_gen_config = extract_request_gen_config(request)
    merged = merge_gen_config(request_gen_config, _filter_gen_config(default_gen_config))
    merged.pop('max_new_tokens', None)
    merged.pop('do_sample', None)
    # Caller-supplied values win over both the request and the server
    # defaults, so drop any overlap before unpacking both dicts.
    for key in extra_kwargs:
        merged.pop(key, None)
    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        **merged,
        **extra_kwargs,
    )
