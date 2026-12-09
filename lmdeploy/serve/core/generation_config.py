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
_GLM5_FLASH_EFFORT_ALIASES = {'medium': 'high', 'xhigh': 'max', 'ultra': 'max'}
_SUPPORTED_REASONING_EFFORTS_BY_ARCH: dict[str, tuple[str, ...]] = {
    _GLM5_FLASH_ARCH: ('low', 'high', 'max'),
}


def resolve_reasoning_effort_alias(engine, effort: str | None) -> str | None:
    """Resolve API effort aliases for GLM-5.3-Flash."""
    if effort is not None and getattr(engine, 'arch', None) == _GLM5_FLASH_ARCH:
        return _GLM5_FLASH_EFFORT_ALIASES.get(effort, effort)
    return effort


def validate_reasoning_effort(
    engine,
    effort: str | None,
    *,
    supported_by_arch: dict[str, tuple[str, ...]] | None = None,
) -> None:
    """Reject unsupported architecture-specific reasoning effort levels."""
    if effort is None:
        return
    efforts_by_arch = _SUPPORTED_REASONING_EFFORTS_BY_ARCH if supported_by_arch is None else supported_by_arch
    supported = efforts_by_arch.get(engine.arch)
    if supported is None or effort in supported:
        return
    model_label = f' for {engine.model_name}' if engine._has_configured_model_name else ''
    expected = ', '.join(supported[:-1]) + f' and {supported[-1]}'
    raise RequestError(
        ErrorCode.INVALID_REQUEST,
        f'Unsupported reasoning_effort {effort!r}{model_label}. Supported efforts are {expected}.')


@dataclasses.dataclass(frozen=True)
class OutputTokenLimits:
    """Server limits for chat-like generation requests."""

    max_output_tokens: int | None = None
    default_max_output_tokens: int | None = None

    def __post_init__(self):
        for name in ('max_output_tokens', 'default_max_output_tokens'):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f'{name} must be a positive integer.')

    def resolve(self, requested: int | None, remaining_context: int) -> int:
        request_limit = requested if requested is not None else self.default_max_output_tokens
        return min(limit for limit in (request_limit, self.max_output_tokens, remaining_context) if limit is not None)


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
    for key in extra_kwargs:
        request_gen_config.pop(key, None)
    merged = merge_gen_config(request_gen_config, _filter_gen_config(default_gen_config))
    merged.pop('max_new_tokens', None)
    merged.pop('do_sample', None)
    return GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=True,
        **merged,
        **extra_kwargs,
    )
