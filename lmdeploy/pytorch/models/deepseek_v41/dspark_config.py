# Copyright (c) OpenMMLab. All rights reserved.
"""Pure-Python / zero-CUDA configuration and validation helpers for
DeepSeek-V4.1 DSpark.

Kept free of Triton, TileLang, and CUDA kernel imports so CPU-only frontends,
config parsing, and ``SpeculativeConfig`` validation never trigger GPU or
compiler imports.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from typing import Any

import torch

from lmdeploy.pytorch.config import ModelConfig, StateCacheSpec
from lmdeploy.pytorch.configurations.builder import AutoModelConfigBuilder
from lmdeploy.pytorch.consts import V4_PACKED_TOKEN_DIM, V41_BLOCK_SIZE, V41_SWA_RING_CAPACITY

V41_DSPARK_WINDOW_KV_CACHE_NAME = 'v41_dspark_window_kv_fp8'
V41_DSPARK_DEFAULT_WINDOW_SIZE = 128
V41_DSPARK_MIN_SCRATCH_ROWS = 8
V41_DSPARK_RING_ALIGNMENT = 16


def _cfg_get(cfg: Any, name: str, default: Any = None) -> Any:
    """Read a field from a mapping or config object with a default fallback."""
    if isinstance(cfg, Mapping):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _cfg_set(cfg: Any, name: str, value: Any) -> None:
    """Write a field onto a mapping or config object."""
    if isinstance(cfg, dict):
        cfg[name] = value
    else:
        setattr(cfg, name, value)


def _cfg_to_dict(cfg: Any) -> dict[str, Any]:
    """Convert a config object or mapping into a plain dictionary."""
    if cfg is None:
        return {}
    if isinstance(cfg, dict):
        return dict(cfg)
    if hasattr(cfg, 'to_dict'):
        return dict(cfg.to_dict())
    return dict(vars(cfg))


def has_bundled_v41_dspark_config(
    target_model: str | None,
    *,
    trust_remote_code: bool = False,
    allow_remote: bool = True,
) -> bool:
    """Return whether ``target_model`` points to a bundled DeepSeek-V4.1 DSpark
    checkpoint."""
    if not target_model:
        return False
    cfg_path = os.path.join(target_model, 'config.json')
    if os.path.isfile(cfg_path):
        import json

        with open(cfg_path, encoding='utf-8') as f:
            return is_deepseek_v41_bundled_dspark(json.load(f))
    if not allow_remote:
        return False
    try:
        from lmdeploy.pytorch.transformers import config_from_pretrained

        return is_deepseek_v41_bundled_dspark(
            config_from_pretrained(target_model, trust_remote_code=trust_remote_code)
        )
    except Exception:
        return False


def compute_v41_dspark_ring_capacity(window_size: int = V41_DSPARK_DEFAULT_WINDOW_SIZE, block_size: int = 5) -> int:
    """Return two-region SWA draft ring row capacity (Region A + Region B).

    Region A occupies ``[0, window_size)`` (persistent committed context KV at
    ``abs_pos % window_size``). Region B occupies ``[window_size, capacity)``
    (ephemeral draft query KV with guard rows). For ``window_size=128`` and
    ``block_size=5``, this returns ``144``. Eight scratch rows are followed by
    eight unused alignment rows. Values align to 1 KiB and scales to 128 B.
    """
    window_size = int(window_size)
    block_size = int(block_size)
    if window_size < 1:
        raise ValueError(f'DSpark sliding_window must be positive, got {window_size}.')
    if block_size < 1:
        raise ValueError(f'DSpark block_size must be positive, got {block_size}.')
    scratch_rows = max(V41_DSPARK_MIN_SCRATCH_ROWS, block_size + 2)
    scratch_rows = ((scratch_rows + V41_DSPARK_RING_ALIGNMENT - 1) // V41_DSPARK_RING_ALIGNMENT) * (
        V41_DSPARK_RING_ALIGNMENT
    )
    return window_size + scratch_rows


def is_deepseek_v41_bundled_dspark(config: Any) -> bool:
    """Return whether ``config`` is a DeepSeek-V4.1 checkpoint bundling
    ``mtp.*`` DSpark."""
    model_type = _cfg_get(config, 'model_type', None)
    architectures = _cfg_get(config, 'architectures', None) or ()
    is_v41 = model_type in ('deepseek_v41', 'deepseek_v41_text', 'deepseek_v41_dspark') or any(
        arch in ('DeepseekV41ForCausalLM', 'DeepseekV41DSparkModel') for arch in architectures
    )
    if not is_v41:
        return False
    tc = _cfg_get(config, 'text_config', config) or config
    block_size = _cfg_get(tc, 'dspark_block_size', _cfg_get(config, 'dspark_block_size', 0))
    if not block_size:
        block_size = _cfg_get(config, 'block_size', 0)
    num_mtp = _cfg_get(tc, 'num_nextn_predict_layers', _cfg_get(config, 'num_nextn_predict_layers', 0))
    if not num_mtp and model_type == 'deepseek_v41_dspark':
        num_mtp = _cfg_get(config, 'num_hidden_layers', 0)
    return int(block_size or 0) > 0 and int(num_mtp or 0) > 0


def prepare_v41_dspark_hf_config(config: Any) -> Any:
    """Normalize a bundled DeepSeek-V4.1 HF config into a flat DSpark draft
    config."""
    tc = _cfg_get(config, 'text_config', None)
    if tc is not None:
        tc_dict = _cfg_to_dict(tc)
        for key, value in tc_dict.items():
            if key.startswith('_') or key in ('model_type', 'architectures'):
                continue
            if value is None and _cfg_get(config, key, None) is not None:
                continue
            _cfg_set(config, key, copy.deepcopy(value))
    if _cfg_get(config, 'dtype', None) is None and _cfg_get(config, 'torch_dtype', None) is None:
        _cfg_set(config, 'dtype', 'bfloat16')

    block_size = int(_cfg_get(config, 'dspark_block_size', _cfg_get(config, 'block_size', 0)) or 0)
    num_stages = int(_cfg_get(config, 'num_nextn_predict_layers', _cfg_get(config, 'num_hidden_layers', 0)) or 0)
    if block_size <= 0 or num_stages <= 0:
        raise ValueError(
            f'DeepSeek-V4.1 bundled DSpark requires positive dspark_block_size and num_nextn_predict_layers, '
            f'got block_size={block_size}, num_stages={num_stages}.'
        )

    target_layer_ids = _cfg_get(config, 'dspark_target_layer_ids', _cfg_get(config, 'target_layer_ids', None))
    if target_layer_ids is None:
        raise ValueError('DeepSeek-V4.1 bundled DSpark requires dspark_target_layer_ids.')
    # DeepSeek-V4.1 dspark_target_layer_ids ([37, 38, 39]) are already 0-based; never subtract 1.
    target_layer_ids = list(target_layer_ids)

    noise_token_id = _cfg_get(config, 'dspark_noise_token_id', _cfg_get(config, 'mask_token_id', None))
    markov_rank = _cfg_get(config, 'dspark_markov_rank', _cfg_get(config, 'markov_rank', None))
    markov_head_type = _cfg_get(config, 'dspark_markov_head_type', _cfg_get(config, 'markov_head_type', 'vanilla'))

    # Parse draft expert counts separately from target (128/3 vs 384/6).
    draft_experts = _cfg_get(config, 'dspark_n_routed_experts', None)
    if draft_experts is not None and int(draft_experts) > 0:
        _cfg_set(config, 'n_routed_experts', int(draft_experts))
    draft_topk = _cfg_get(
        config,
        'dspark_num_experts_per_tok',
        _cfg_get(config, 'dspark_n_activated_experts', None),
    )
    if draft_topk is not None and int(draft_topk) > 0:
        _cfg_set(config, 'num_experts_per_tok', int(draft_topk))

    sliding_window = int(_cfg_get(config, 'sliding_window', V41_DSPARK_DEFAULT_WINDOW_SIZE) or 128)
    ring_cap = compute_v41_dspark_ring_capacity(sliding_window, block_size)

    _cfg_set(config, 'architectures', ['DeepseekV41DSparkModel'])
    _cfg_set(config, 'model_type', 'deepseek_v41_dspark')
    _cfg_set(config, 'num_hidden_layers', num_stages)
    _cfg_set(config, 'num_nextn_predict_layers', num_stages)
    _cfg_set(config, 'block_size', block_size)
    _cfg_set(config, 'mask_token_id', noise_token_id)
    _cfg_set(config, 'target_layer_ids', target_layer_ids)
    _cfg_set(config, 'markov_rank', markov_rank)
    _cfg_set(config, 'markov_head_type', markov_head_type)
    _cfg_set(config, 'sample_from_anchor', bool(_cfg_get(config, 'sample_from_anchor', True)))
    draft_vocab = int(_cfg_get(config, 'draft_vocab_size', None) or _cfg_get(config, 'vocab_size'))
    _cfg_set(config, 'draft_vocab_size', draft_vocab)
    if _cfg_get(config, 'enable_confidence_head', None) is None:
        _cfg_set(config, 'enable_confidence_head', True)
    if _cfg_get(config, 'confidence_head_with_markov', None) is None:
        _cfg_set(config, 'confidence_head_with_markov', True)
    _cfg_set(config, 'v41_dspark_ring_capacity', ring_cap)
    _cfg_set(config, 'v4_ring_storage_capacity', ring_cap)
    _cfg_set(config, 'compress_ratios', [0] * num_stages)
    _cfg_set(config, 'kv_source_layer_ids', [])
    _cfg_set(config, 'index_source_layer_ids', [])
    _cfg_set(config, 'engram_layer_ids', [])
    return config


def build_v41_dspark_model_config(
    hf_config: Any,
    model_path: str | None = None,
    tp: int = 1,
    num_spec_tokens: int = 0,
    **kwargs,
) -> ModelConfig:
    """Build ``ModelConfig`` for bundled DeepSeek-V4.1 DSpark with an aligned
    two-region ring."""
    del tp, kwargs
    if model_path and not getattr(hf_config, '_model_path', None):
        hf_config._model_path = model_path

    num_stages = int(getattr(hf_config, 'num_nextn_predict_layers', getattr(hf_config, 'num_hidden_layers', 3)))
    head_dim = int(getattr(hf_config, 'head_dim', 512))
    sliding_window = int(getattr(hf_config, 'sliding_window', V41_DSPARK_DEFAULT_WINDOW_SIZE))
    block_size = max(int(getattr(hf_config, 'block_size', 5) or 5), int(num_spec_tokens or 0))
    ring_capacity = int(
        getattr(hf_config, 'v41_dspark_ring_capacity', None)
        or compute_v41_dspark_ring_capacity(sliding_window, block_size)
    )
    min_required = compute_v41_dspark_ring_capacity(sliding_window, block_size)
    if ring_capacity < min_required:
        ring_capacity = min_required
    hf_config.v41_dspark_ring_capacity = ring_capacity
    hf_config.v4_ring_storage_capacity = ring_capacity

    config = ModelConfig(
        hidden_size=int(hf_config.hidden_size),
        num_layers=num_stages,
        num_attention_heads=int(hf_config.num_attention_heads),
        num_key_value_heads=int(getattr(hf_config, 'num_key_value_heads', 1)),
        bos_token_id=getattr(hf_config, 'bos_token_id', None),
        eos_token_id=getattr(hf_config, 'eos_token_id', None),
        head_dim=head_dim,
        sliding_window=sliding_window,
        vocab_size=int(hf_config.vocab_size),
        model_paradigm='ar_spec',
        use_standard_kv_cache=False,
    )
    state_specs = [
        StateCacheSpec(
            V41_DSPARK_WINDOW_KV_CACHE_NAME,
            (ring_capacity, V4_PACKED_TOKEN_DIM),
            torch.float8_e4m3fn,
            layer_ids=list(range(num_stages)),
            prefix_checkpoint=True,
            store_cacheable=True,
        )
    ]
    config.state_cache_specs = state_specs
    config.states_shapes = [(tuple(spec.shape), spec.dtype) for spec in state_specs]
    config.block_size = V41_BLOCK_SIZE
    config.v4_ring_storage_capacity = ring_capacity
    config.hf_config = hf_config
    config.llm_config = hf_config
    return config


class DeepseekV41DSparkModelConfigBuilder(AutoModelConfigBuilder):
    """AutoModelConfigBuilder registration for bundled DeepSeek-V4.1 DSpark."""

    @classmethod
    def condition(cls, hf_config):
        """Match DeepSeek-V4.1 DSpark draft model configurations."""
        return getattr(hf_config, 'model_type', None) == 'deepseek_v41_dspark'

    @classmethod
    def build(cls, hf_config, model_path: str | None = None, tp: int = 1, **kwargs):
        """Build a LMDeploy ModelConfig for DeepSeek-V4.1 DSpark."""
        return build_v41_dspark_model_config(hf_config, model_path=model_path, tp=tp, **kwargs)


def validate_v41_dspark_prefix_config(
    model_config,
    cache_config,
    specdecode_config,
    dist_config,
    *,
    check_state_budget: bool = True,
) -> None:
    """Validate prefix-caching and Mooncake Store co-enablement for V4.1
    DSpark."""
    del dist_config
    from lmdeploy.pytorch.disagg.config import EngineRole

    draft = specdecode_config.model_config
    dspark_cfg = specdecode_config.dspark
    draft_names = {spec.name for spec in getattr(draft, 'state_cache_specs', ())}
    if (
        dspark_cfg is None
        or not dspark_cfg.bundled_draft
        or getattr(draft.hf_config, 'architectures', None) != ['DeepseekV41DSparkModel']
        or draft_names != {V41_DSPARK_WINDOW_KV_CACHE_NAME}
        or not model_config.states_shapes
        or cache_config.compact_state_capacity is not None
    ):
        raise ValueError(
            'DeepSeek-V4.1 DSpark prefix caching requires the bundled DeepseekV41DSparkModel '
            'two-region window state cache and non-compact target state checkpoints.'
        )
    # The last prompt window reconstructs the draft from target aux states.
    # Only exact reuse may resume with fewer than a window of uncached tokens.
    bounded = cache_config.bounded_swa
    if bounded and (cache_config.swa_window_size != V41_DSPARK_DEFAULT_WINDOW_SIZE
                    or cache_config.swa_alignment != V41_DSPARK_DEFAULT_WINDOW_SIZE
                    or draft.state_cache_specs[0].shape != (V41_SWA_RING_CAPACITY, V4_PACKED_TOKEN_DIM)
                    or cache_config.has_store_checkpoints):
        raise ValueError('Bounded DSpark requires a 128-token replay tail, 144-row rings and KV-only Store.')
    for state in draft.state_cache_specs:
        state.prefix_checkpoint = state.store_cacheable = not bounded
    draft_cache = getattr(specdecode_config, 'cache_config', None)
    if draft_cache is not None:
        draft_cache.bind_store_state_specs(draft.state_cache_specs)
        # Slot IDs are shared even when both pools are entirely runtime-only.
        draft_cache.prefix_cache_state_budget = 0 if bounded else cache_config.prefix_cache_state_budget
        draft_cache.num_state_caches = cache_config.num_state_caches
    if (
        not bounded and check_state_budget
        and cache_config.enable_prefix_caching
        and int(getattr(cache_config, 'prefix_cache_state_budget', 0) or 0) <= 0
    ):
        raise ValueError(
            'DeepSeek-V4.1 DSpark prefix caching requires prefix_cache_state_budget > 0 so '
            'target and draft SWA rings are checkpointed/restored atomically (never cold draft ring).'
        )
    transfer = cache_config.kv_transfer_config
    is_store = getattr(transfer, 'kv_connector', None) == 'MooncakeStoreConnector' and cache_config.use_mooncake_store
    if (
        cache_config.role != EngineRole.Hybrid
        or (transfer is not None and not is_store)
        or cache_config.num_cpu_blocks > 0
    ):
        raise ValueError(
            'DeepSeek-V4.1 DSpark prefix caching requires Hybrid GPU caches with local or Mooncake Store checkpoints.'
        )
    if is_store and model_config.num_replicate_key_value_heads != draft.num_replicate_key_value_heads:
        raise ValueError(
            'DeepSeek-V4.1 DSpark Mooncake Store requires matching target/draft KV replica counts: '
            f'target={model_config.num_replicate_key_value_heads}, draft={draft.num_replicate_key_value_heads}.'
        )
