# Copyright (c) OpenMMLab. All rights reserved.
"""Routed experts transport validation and HTTP encoding helpers."""

from __future__ import annotations

from typing import Any

from lmdeploy.messages import RoutedExpertsFormat

__all__ = [
    'encode_routed_experts_for_http',
    'supports_ray_routed_experts',
    'validate_routed_experts_format',
]


def supports_ray_routed_experts(engine_config) -> bool:
    """Return whether the configured engine can transfer routed experts via
    Ray."""
    return (getattr(engine_config, 'distributed_executor_backend', None) == 'ray'
            and bool(getattr(engine_config, 'enable_transfer_obj_ref', False)))


def validate_routed_experts_format(engine_config, routed_experts_format: RoutedExpertsFormat) -> str | None:
    """Return an error message for an unsupported explicit routed experts
    format."""
    if routed_experts_format == 'ray' and not supports_ray_routed_experts(engine_config):
        return ('routed_experts_format="ray" requires a Ray distributed executor with '
                'routed experts transfer enabled; start api_server with '
                '--enable-return-routed-experts on a Ray executor.')
    return None


def encode_routed_experts_for_http(value: Any, routed_experts_format: RoutedExpertsFormat) -> Any:
    """Encode base64 routed experts at the HTTP response boundary only."""
    if routed_experts_format != 'base64' or value is None:
        return value
    from lmdeploy.routed_experts import encode_routed_experts
    return encode_routed_experts(value)
