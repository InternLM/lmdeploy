# Copyright (c) OpenMMLab. All rights reserved.
"""Three-state unified block pool routing (DESIGN.md v8 §3.7).

``resolve_unified_pool_eligibility`` is the single router consulted by the
executor: it maps the ``LMDEPLOY_UNIFIED_POOL`` env (``off``/``auto``/``all``)
plus the hard eligibility matrix onto one ``(enabled, reason)`` verdict.
Off-mode behavior of every caller is unchanged: this module only runs on the
routing decision itself and never mutates configs.
"""
from __future__ import annotations

from collections.abc import Sequence

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.disagg.config import EngineRole

__all__ = ['ELIGIBLE_UNIFIED_POOL_MODELS', 'resolve_unified_pool_eligibility']

# DESIGN §3.7 auto predicate: exactly these model families may enter the
# unified pool in v1. Dense models, qwen3_5_moe, deepseek_v4 and friends are
# explicitly excluded.
ELIGIBLE_UNIFIED_POOL_MODELS = frozenset({'qwen3_5', 'qwen3_next', 'glm5_next'})

_UNIFIED_POOL_MODES = ('off', 'auto', 'all')
# ar_spec draft methods compatible with the unified pool (stateless draft
# matrix of DESIGN §3.7); 'deepseek_mtp' stays a glm5_next/PR-C3 concern.
_UNIFIED_SPEC_METHODS = frozenset({'qwen3_5_mtp', 'dflash', 'dspark'})


def _resolve_mode(mode: str | None) -> str:
    """Resolve the explicit mode or the three-state env, validating choices."""
    if mode is None:
        mode = envs.unified_pool_mode
    if mode not in _UNIFIED_POOL_MODES:
        raise ValueError(f'LMDEPLOY_UNIFIED_POOL mode must be one of {_UNIFIED_POOL_MODES}, got {mode!r}.')
    return mode


def _model_type(model_config) -> str | None:
    """Model family id from the HF (or LLM) config."""
    model_type = getattr(getattr(model_config, 'hf_config', None), 'model_type', None)
    if model_type is None:
        model_type = getattr(getattr(model_config, 'llm_config', None), 'model_type', None)
    return model_type


def _stateless_draft(specdecode_config) -> bool:
    """Whether the speculative draft owns no compact state of its own."""
    draft_config = getattr(specdecode_config, 'model_config', None)
    if draft_config is None:
        return True
    return not (getattr(draft_config, 'states_shapes', None) or getattr(draft_config, 'state_cache_specs', None))


def _check_spec_kernel_matrix(model_config, specdecode_config, cache_config=None) -> str | None:
    """2D (attention decode kernel x spec mode) eligibility of DESIGN §3.7.

    Returns ``None`` when the combination is eligible, else the reason.
    """
    model_type = _model_type(model_config)
    if model_type == 'glm5_next':
        # SM >= 9 may run the FlashMLA sparse decode; SM < 9 requires the
        # TileLang sparse backend. Only consult CUDA when it is available so
        # host-side unit tests stay device-independent.
        try:
            import torch

            if not torch.cuda.is_available():
                return None
            major, _minor = torch.cuda.get_device_capability()
        except Exception:
            return None
        if major < 9 and envs.sparse_mla_backend != 'tilelang':
            from lmdeploy.pytorch.configurations.glm5_next import sm80_sparse_backend_error
            return sm80_sparse_backend_error(major)
        if major < 9:
            # SM80 dense/prefill must select a buildable backend (FlashMLA is
            # unavailable below SM90); fail fast with a clear reason.
            from lmdeploy.pytorch.configurations.glm5_next import (
                assert_sm80_prefill_dense_buildable,
            )
            try:
                assert_sm80_prefill_dense_buildable(model_config, cache_config)
            except Exception as e:
                return f'glm5_next SM{major} prefill/dense attention not buildable: {e}'
        return None

    # Plain AR runs the full Triton chain. Speculative mode is active whenever
    # a specdecode config exists (MTP targets keep paradigm 'ar') or the
    # paradigm itself is ar_spec: FA3 decode plus Triton fill / Triton spec.
    if specdecode_config is None and model_config.model_paradigm != 'ar_spec':
        return None
    if specdecode_config is not None:
        method = getattr(specdecode_config, 'method', None)
        if method not in _UNIFIED_SPEC_METHODS:
            return (f'ar_spec draft method {method!r} is outside the unified pool spec matrix '
                    f'{sorted(_UNIFIED_SPEC_METHODS)}')
        if not _stateless_draft(specdecode_config):
            return 'unified pool requires a stateless spec draft'
    return None


def resolve_unified_pool_eligibility(model_config,
                                     cache_config,
                                     *,
                                     device_type: str = 'cuda',
                                     specdecode_config=None,
                                     memdecode_config=None,
                                     is_draft_model: bool = False,
                                     mode: str | None = None) -> tuple[bool, str]:
    """Route one engine onto (or off) the unified block pool.

    Returns ``(enabled, reason)``. With ``mode == 'all'`` an ineligible
    config raises instead of silently falling back to the legacy path.
    """
    mode = _resolve_mode(mode)
    if mode == 'off':
        return (False, 'LMDEPLOY_UNIFIED_POOL=off')

    reason = None
    if is_draft_model:
        reason = 'draft engine excluded'
    elif device_type != 'cuda':
        reason = f'device_type={device_type!r} requires cuda'
    elif memdecode_config is not None:
        reason = 'memdecode excluded'
    elif getattr(model_config, 'enable_replayssm', False) or getattr(cache_config, 'enable_replayssm', False):
        reason = 'ReplaySSM excluded in v1'
    else:
        window_size = getattr(cache_config, 'window_size', -1)
        if window_size is None:
            window_size = -1
        if window_size > 0:
            reason = 'sliding window (non-DefaultBlockManager) excluded'
        elif getattr(cache_config, 'num_cpu_blocks', 0) > 0:
            reason = 'CPU KV paging unsupported in unified mode'
        elif getattr(cache_config, 'num_gpu_blocks', 0) < 0:
            reason = 'negative num_gpu_blocks'
        elif getattr(cache_config, 'use_mooncake_store', False):
            reason = 'Mooncake Store temporarily excluded until PR-D'
        else:
            kv_transfer_config = getattr(cache_config, 'kv_transfer_config', None)
            if kv_transfer_config is not None and getattr(kv_transfer_config, 'is_kv_transfer_instance', False):
                reason = 'kv_transfer temporarily excluded until PR-D'
            elif getattr(cache_config, 'role', EngineRole.Hybrid) != EngineRole.Hybrid:
                reason = 'PD disaggregation temporarily excluded until PR-D'
    if reason is None:
        model_type = _model_type(model_config)
        if model_type not in ELIGIBLE_UNIFIED_POOL_MODELS:
            reason = f'model_type={model_type!r} not in v1 unified pool models'
        elif getattr(model_config, 'model_paradigm', 'ar') not in ('ar', 'ar_spec'):
            reason = f'paradigm={model_config.model_paradigm!r} excluded'
        elif not getattr(model_config, 'state_cache_is_indexed', False) or not getattr(
                model_config, 'state_cache_specs', None):
            reason = 'model does not declare indexed compact state specs'
        else:
            specs: Sequence = getattr(model_config, 'state_cache_specs')
            if any(getattr(spec, 'family', None) not in ('conv', 'rec', 'aux') for spec in specs):
                reason = 'state_cache_specs missing family declaration'
            elif getattr(cache_config, 'compact_state_capacity', None) is None:
                reason = 'compact_state_capacity required'
            else:
                reason = _check_spec_kernel_matrix(model_config, specdecode_config, cache_config)
    if reason is not None:
        if mode == 'all':
            raise ValueError(f'LMDEPLOY_UNIFIED_POOL=all cannot enable unified pool: {reason}')
        return (False, reason)
    return (True, f'eligible ({_model_type(model_config)}, mode={mode})')
