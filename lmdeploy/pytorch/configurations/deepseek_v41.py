# Copyright (c) OpenMMLab. All rights reserved.
import importlib.util
import math
import os
from functools import partial

import torch

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.config import ModelCapabilities, ModelConfig, StateCacheSpec
from lmdeploy.pytorch.consts import (
    V4_PACKED_TOKEN_DIM,
    V41_BLOCK_SIZE,
    V41_COMPRESS_STATE_R2_CACHE_NAME,
    V41_DEFAULT_PREFIX_CACHE_STATE_BUDGET,
    V41_ENGRAM_HISTORY_CACHE_NAME,
    V41_HOT_SWA_LAYERS,
    V41_MAX_VERIFY_Q,
    V41_SWA_ALIGNMENT,
    V41_SWA_RING_CAPACITY,
    V41_WINDOW_KV_CACHE_NAME,
    V41_WINDOW_SIZE,
)
from lmdeploy.utils import get_logger

from .builder import AutoModelConfigBuilder

logger = get_logger('lmdeploy')

V41_SUPPORTED_COMPRESS_RATIOS = (0, 1, 2)


def get_v41_compress_ratios(hf_config) -> list[int]:
    """Return validated per-layer compression ratios for the backbone."""
    text_config = getattr(hf_config, 'text_config', hf_config)
    num_layers = text_config.num_hidden_layers
    raw_ratios = list(text_config.compress_ratios)
    if len(raw_ratios) < num_layers:
        raise ValueError(
            f'DeepSeek-V4.1 requires at least {num_layers} compress_ratios entries, got {len(raw_ratios)}.'
        )
    compress_ratios = raw_ratios[:num_layers]
    invalid_ratios = sorted({r for r in compress_ratios if r not in V41_SUPPORTED_COMPRESS_RATIOS})
    if invalid_ratios:
        raise ValueError(
            f'DeepSeek-V4.1 compression only supports ratios {V41_SUPPORTED_COMPRESS_RATIOS}, got {invalid_ratios}.'
        )
    return compress_ratios


def get_v41_kv_source_layer_ids(hf_config) -> list[int]:
    """Return sorted KV-source layer ids within the active backbone."""
    text_config = getattr(hf_config, 'text_config', hf_config)
    num_layers = text_config.num_hidden_layers
    compress_ratios = get_v41_compress_ratios(hf_config)
    source_ids = sorted(lid for lid in text_config.kv_source_layer_ids if lid < num_layers)
    if len(source_ids) != len(set(source_ids)):
        raise ValueError(f'Duplicate DeepSeek-V4.1 kv_source_layer_ids: {source_ids}.')
    for lid in source_ids:
        if lid < 0 or compress_ratios[lid] not in (1, 2):
            raise ValueError(
                f'DeepSeek-V4.1 KV source layer {lid} must have compress_ratio in (1, 2), got {compress_ratios[lid]}.'
            )
    return source_ids


def get_v41_index_source_layer_ids(hf_config) -> list[int]:
    """Return sorted index-source layer ids within the active backbone."""
    text_config = getattr(hf_config, 'text_config', hf_config)
    num_layers = text_config.num_hidden_layers
    compress_ratios = get_v41_compress_ratios(hf_config)
    kv_sources = set(get_v41_kv_source_layer_ids(hf_config))
    index_ids = sorted(lid for lid in text_config.index_source_layer_ids if lid < num_layers)
    if len(index_ids) != len(set(index_ids)):
        raise ValueError(f'Duplicate DeepSeek-V4.1 index_source_layer_ids: {index_ids}.')
    missing_kv = sorted(kv_sources.difference(index_ids))
    if missing_kv:
        raise ValueError(f'DeepSeek-V4.1 kv_source_layer_ids must also be index sources; missing {missing_kv}.')
    for lid in index_ids:
        if lid < 0 or compress_ratios[lid] not in (1, 2):
            raise ValueError(
                f'DeepSeek-V4.1 index source layer {lid} must have compress_ratio in (1, 2), '
                f'got {compress_ratios[lid]}.'
            )
    return index_ids


def _check_env_v41(device: str = 'cuda'):
    """Environment check for DeepSeek-V4.1."""
    if device == 'cuda':
        try:
            import flash_mla  # noqa: F401
        except ImportError as e:
            raise ImportError('DeepSeek-V4.1 requires <flash_mla> to be installed.') from e

        try:
            import deep_gemm  # noqa: F401
        except ImportError as e:
            raise ImportError('DeepSeek-V4.1 requires <deep_gemm> to be installed.') from e

        try:
            import tilelang  # noqa: F401
        except ImportError as e:
            raise ImportError('DeepSeek-V4.1 requires <tilelang> to be installed.') from e

    try:
        import tokenizers  # noqa: F401
    except ImportError as e:
        raise ImportError('DeepSeek-V4.1 requires <tokenizers> to be installed.') from e


def _option(cfg, name, default=None):
    """Read an optional configuration attribute with fallback to engine
    defaults."""
    explicit = getattr(cfg, name, None)
    if explicit is not None:
        return explicit
    value = os.getenv('LMDEPLOY_V41_' + name.upper(), getattr(envs, 'v41_' + name))
    return default if value is None else value


def exact_swa_on_logprobs(cfg) -> bool:
    """Resolve generation-logprob protection without changing the default
    replay policy."""
    transfer = getattr(cfg, 'kv_transfer_config', None)
    extra = getattr(transfer, 'kv_connector_extra_config', None) or {}
    return bool(getattr(cfg, 'swa_exact_on_logprobs', False) or getattr(cfg, 'rl_weight_versioning', False)
                or extra.get('swa_exact_on_logprobs') or extra.get('rl_weight_versioning')
                or envs.env_to_bool('LMDEPLOY_V41_EXACT_SWA_ON_LOGPROBS'))


def _policy(cfg, force_exact):
    """Resolve and validate the SWA recovery policy respecting exact-mode
    flags."""
    policy = _option(cfg, 'swa_recovery_policy', 'exact')
    if policy not in ('hot_swa_plus_bounded_replay', 'always_bounded_replay', 'exact'):
        raise ValueError(f'Invalid swa_recovery_policy={policy!r}.')
    override = envs.env_to_bool('LMDEPLOY_V41_ALLOW_APPROX_REPLAY_IN_EXACT', envs.v41_allow_approx_replay_in_exact)
    if force_exact and not override and policy != 'exact':
        logger.warning('Routed experts or deterministic execution requires exact SWA checkpoints. Disabling replay.')
        policy = 'exact'
    return policy, override


def update_cache_config(cache_config, *, state_specs=None, force_exact=False, hot_layers=V41_HOT_SWA_LAYERS,
                        sliding_window=V41_WINDOW_SIZE, replay_layout_ok=True):
    """Enforce DeepSeek-V4.1 SM90 block size and internal sliding-window
    mode."""
    cfg = cache_config
    force_exact = force_exact or any(getattr(cfg, key, False) for key in (
        'swa_require_exact', 'enable_deterministic', 'enable_return_routed_experts', 'store_routed_experts'))
    policy, override = _policy(cfg, force_exact)
    if not replay_layout_ok:
        logger.warning('DeepSeek-V4.1 KV source or Engram layout cannot restore a complete decoder prefix. '
                       'Forcing exact checkpoints and disabling Hot SWA and bounded replay.')
        policy = 'exact'
    if sliding_window != V41_WINDOW_SIZE:
        logger.warning('DeepSeek-V4.1 sliding_window=%s requires exact state checkpoints. Disabling bounded replay.',
                       sliding_window)
        policy = 'exact'
    cfg.swa_exact_on_logprobs = exact_swa_on_logprobs(cfg)
    cfg.swa_window_size = sliding_window
    exact = policy == 'exact'
    cfg.swa_alignment = V41_SWA_ALIGNMENT
    cfg.swa_allow_approx_in_exact = override
    cfg.swa_recovery_policy = policy
    if exact:
        # Exact exports may checkpoint inside the final decoder window.
        cfg.mixed_prefill_min_final_chunk_tokens = 0
    defaulted_decoder = getattr(cfg, '_decoder_swa_replay_defaulted', None)
    if defaulted_decoder is not None and getattr(cfg, 'decoder_swa_bounded_replay', None) == defaulted_decoder:
        cfg._decoder_swa_replay_explicit = (
            os.getenv('LMDEPLOY_V41_DECODER_SWA_BOUNDED_REPLAY', envs.v41_decoder_swa_bounded_replay) is not None
        )
    else:
        cfg._decoder_swa_replay_explicit = _option(cfg, 'decoder_swa_bounded_replay', None) is not None
    for side in ('encoder', 'decoder'):
        name = side + '_swa_bounded_replay'
        default = 'off' if exact else 'compact'
        if side == 'decoder' and not envs.env_to_bool('LMDEPLOY_V41_DECODER_REPLAY', envs.v41_decoder_replay):
            default = 'off'
        mode = _option(cfg, name, default)
        if mode not in ('off', 'mask', 'compact'):
            raise ValueError(f'Invalid {name}={mode!r}.')
        resolved = 'off' if exact else mode
        setattr(cfg, name, resolved)
        if side == 'decoder':
            cfg._decoder_swa_replay_defaulted = None if cfg._decoder_swa_replay_explicit else resolved

    backend = _option(cfg, 'hot_swa_pool_backend', 'host')
    if backend not in ('host', 'hbm'):
        raise ValueError(f'Invalid hot_swa_pool_backend={backend!r}.')
    cfg.hot_swa_pool_backend = backend
    slots = int(_option(cfg, 'hot_swa_pool_slots', 1024 if backend == 'host' else 256))
    ttl = getattr(cfg, 'hot_swa_ttl_sec', None)
    if ttl is None:
        ttl = envs.env_to_float('LMDEPLOY_V41_HOT_SWA_TTL_SEC', envs.v41_hot_swa_ttl_sec)
    else:
        ttl = float(ttl)
    if slots < 0 or not math.isfinite(ttl) or ttl < 0:
        raise ValueError('Hot SWA pool slots and TTL must be nonnegative and finite.')
    cfg.hot_swa_ttl_sec = ttl
    cfg.hot_swa_pool_slots = slots if policy == 'hot_swa_plus_bounded_replay' else 0
    cfg.hot_swa_layers = hot_layers
    if state_specs is not None:
        for spec in state_specs:
            spec.prefix_checkpoint = spec.store_cacheable = exact
        cfg.bind_store_state_specs(state_specs)
    elif not exact:
        cfg.store_state_specs = ()
    elif getattr(cfg, 'store_state_specs', None) == ():
        # Anonymous legacy layouts have no declarations to bind.
        cfg.store_state_specs = None
    unset_fields = getattr(cfg, '_unset_cache_fields', None)

    def _is_unset(field_name: str) -> bool:
        if unset_fields is not None:
            return field_name in unset_fields
        return field_name not in getattr(cfg, '__dict__', {})

    if not exact:
        cfg.prefix_cache_state_budget = 0
    prefill_align = getattr(cfg, 'prefill_save_alignment', None)
    if prefill_align is not None:
        if getattr(cfg, 'enable_prefix_caching', False) and _is_unset('prefill_save_alignment'):
            prefill_align = envs.env_to_int(
                'LMDEPLOY_V41_PREFILL_SAVE_ALIGNMENT', envs.v41_prefill_save_alignment)
            cfg.prefill_save_alignment = prefill_align
            if unset_fields is not None:
                unset_fields.add('prefill_save_alignment')
        if prefill_align <= 0 or prefill_align % V41_SWA_ALIGNMENT:
            raise ValueError('DeepSeek-V4.1 requires even prefill_save_alignment in blocks (multiple of 128 tokens).')
    if exact and getattr(cfg, 'prefix_cache_decode_state_interval', 0) % V41_SWA_ALIGNMENT:
        raise ValueError('Exact SWA decode checkpoints require a multiple of 128 tokens.')
    original_block_size = cache_config.block_size
    original_kernel_block_size = cache_config.kernel_block_size
    block_size = V41_BLOCK_SIZE
    if block_size != original_block_size:
        logger.warning(
            f'DeepSeek-V4.1 requires block_size={V41_BLOCK_SIZE}. '
            f'Adjusting block_size from {original_block_size} to {block_size}.'
        )
        cache_config.block_size = block_size
    if cache_config.kernel_block_size != block_size:
        logger.warning(
            'DeepSeek-V4.1 requires kernel_block_size to match block_size. '
            f'Adjusting kernel_block_size from {original_kernel_block_size} to {block_size}.'
        )
        cache_config.kernel_block_size = block_size
    # DeepSeek-V4.1 manages its sliding window via ring-buffer state caches internally.
    cache_config.window_size = -1
    cache_config.prefix_cache_block_aligned = True
    cache_config.internal_prefill_checkpoint_stride = V41_SWA_ALIGNMENT if exact else 0
    if cache_config.block_size % 2 != 0:
        raise ValueError(f'DeepSeek-V4.1 r2 state caches require even block_size, got {cache_config.block_size}.')
    if exact and getattr(cache_config, 'enable_prefix_caching', False):
        if _is_unset('prefix_cache_state_budget'):
            default_budget = (
                max(
                    0,
                    envs.env_to_int(
                        'LMDEPLOY_V41_PREFIX_CACHE_STATE_BUDGET', V41_DEFAULT_PREFIX_CACHE_STATE_BUDGET
                    ),
                )
                if 'LMDEPLOY_V41_PREFIX_CACHE_STATE_BUDGET' in os.environ
                else int(envs.v41_prefix_cache_state_budget)
            )
            if default_budget > 0:
                logger.info(
                    'DeepSeek-V4.1 prefix caching enabled without explicit prefix_cache_state_budget; '
                    'defaulting prefix_cache_state_budget=%d so SWA/r2/Engram state checkpoints remain active.',
                    default_budget,
                )
                cache_config.prefix_cache_state_budget = default_budget
                if unset_fields is not None:
                    unset_fields.add('prefix_cache_state_budget')
        if _is_unset('prefill_save_last_only'):
            default_last_only = (
                envs.env_to_bool('LMDEPLOY_V41_PREFILL_SAVE_LAST_ONLY', True)
                if 'LMDEPLOY_V41_PREFILL_SAVE_LAST_ONLY' in os.environ
                else bool(envs.v41_prefill_save_last_only)
            )
            cache_config.prefill_save_last_only = bool(default_last_only)
            if default_last_only:
                logger.info(
                    'DeepSeek-V4.1 prefix caching: defaulting prefill_save_last_only=True '
                    'to prevent multi-chunk state-checkpoint eviction thrashing.'
                )
            if unset_fields is not None:
                unset_fields.add('prefill_save_last_only')


class DeepseekV41ModelConfigBuilder(AutoModelConfigBuilder):
    """ModelConfig builder for DeepSeek-V4.1 hybrid Sparse MLA and SWA
    models."""
    @classmethod
    def condition(cls, hf_config):
        """Match DeepSeek-V4.1 HuggingFace configs."""
        return getattr(hf_config, 'model_type', None) in ('deepseek_v41', 'deepseek_v41_text')

    @classmethod
    def build(cls, hf_config, model_path: str | None = None, tp: int = 1, **kwargs):
        """Build model config with configuration-owned V4.1 state caches."""
        if model_path and not getattr(hf_config, '_model_path', None):
            hf_config._model_path = model_path

        text_config = getattr(hf_config, 'text_config', hf_config)
        num_layers = text_config.num_hidden_layers
        head_dim = getattr(text_config, 'head_dim', 512)
        sliding_window = getattr(text_config, 'sliding_window', V41_WINDOW_SIZE)
        # Each 16-row increment keeps both split partitions 128-byte aligned.
        ring_capacity = (V41_SWA_RING_CAPACITY if sliding_window == V41_WINDOW_SIZE else
                         ((sliding_window + V41_MAX_VERIFY_Q + 15) // 16) * 16)
        assert ring_capacity >= sliding_window + V41_MAX_VERIFY_Q - 1
        bos_token_id = getattr(hf_config, 'bos_token_id', getattr(text_config, 'bos_token_id', None))
        eos_token_id = getattr(hf_config, 'eos_token_id', getattr(text_config, 'eos_token_id', None))

        compress_ratios = get_v41_compress_ratios(hf_config)
        kv_source_layer_ids = get_v41_kv_source_layer_ids(hf_config)
        get_v41_index_source_layer_ids(hf_config)
        r2_source_layers = [lid for lid in kv_source_layer_ids if compress_ratios[lid] == 2]

        config = ModelConfig(
            hidden_size=text_config.hidden_size,
            num_layers=num_layers,
            num_attention_heads=text_config.num_attention_heads,
            num_key_value_heads=getattr(text_config, 'num_key_value_heads', 1),
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            head_dim=head_dim,
            sliding_window=sliding_window,
            vocab_size=text_config.vocab_size,
            model_paradigm='ar',
            use_standard_kv_cache=False,
        )

        state_specs = [
            StateCacheSpec(
                V41_WINDOW_KV_CACHE_NAME,
                (ring_capacity, V4_PACKED_TOKEN_DIM),
                torch.float8_e4m3fn,
                layer_ids=list(range(num_layers)),
                prefix_checkpoint=True,
            ),
        ]
        if r2_source_layers:
            state_specs.append(
                StateCacheSpec(
                    V41_COMPRESS_STATE_R2_CACHE_NAME,
                    (2, 2, head_dim),
                    torch.float32,
                    layer_ids=r2_source_layers,
                    prefix_checkpoint=True,
                )
            )
        raw_engram_layers = list(getattr(text_config, 'engram_layer_ids', ()))
        engram_layers = [lid for lid in raw_engram_layers if 0 <= lid < num_layers]
        engram_history_len = int(getattr(text_config, 'engram_max_ngram_size', 4)) - 1
        if engram_layers and engram_history_len > 0:
            config.engram_prefix_lookback = engram_history_len
            config.engram_prefix_pad_id = int(getattr(text_config, 'engram_pad_token_id', 2))
            state_specs.append(
                StateCacheSpec(
                    V41_ENGRAM_HISTORY_CACHE_NAME,
                    (engram_history_len, ),
                    torch.int32,
                    layer_ids=[0],
                    prefix_checkpoint=True,
                )
            )

        config.state_cache_specs = state_specs
        # Backward-compat bridge to keep scheduler.is_ssm enabled.
        config.states_shapes = [(tuple(spec.shape), spec.dtype) for spec in state_specs]
        config.block_size = V41_BLOCK_SIZE
        config.fp32_lm_head = bool(
            getattr(hf_config, 'fp32_lm_head', getattr(text_config, 'fp32_lm_head', False))
        )
        dist_config = kwargs.get('dist_config')
        device_type = kwargs.get('device_type') or 'cuda'
        if (
            dist_config is not None
            and device_type in ('cuda', 'auto')
            and not getattr(dist_config, 'enable_deterministic', False)
            and int(getattr(dist_config, 'dp', 1) or 1) == 1
            and int(getattr(dist_config, 'attn_tp', 1) or 1) in (2, 4, 8)
            and not getattr(dist_config, 'enable_microbatch', False)
            and 'LMDEPLOY_ENABLE_FLASHINFER_ALLREDUCE' not in os.environ
            and not envs.enable_symm_mem_allreduce
            and importlib.util.find_spec('flashinfer') is not None
        ):
            ep = int(getattr(dist_config, 'ep', 1) or 1)
            replicated_tp_ep = (
                ep > 1
                and int(getattr(dist_config, 'attn_tp', 1) or 1) == ep
                and getattr(dist_config, 'moe_tp', None) == 1
            )
            if ep == 1 or replicated_tp_ep:
                dist_config._v41_auto_flashinfer_allreduce = True

        config.check_env_func = _check_env_v41
        config.swa_alignment = V41_SWA_ALIGNMENT
        config.capabilities = ModelCapabilities(
            supports_mixed_prefill_decode=True,
            default_mixed_prefill_decode=False,
            supports_stateful_mixed_prefill_decode=True,
            mixed_prefill_min_final_chunk_tokens=V41_WINDOW_SIZE,
            mixed_prefill_chunk_alignment=V41_BLOCK_SIZE,
            mixed_prefill_reference_tokens=3584,
            mixed_prefill_sparse_kv_cap=4096,
        )
        force_exact = bool(kwargs.get('enable_deterministic') or kwargs.get('enable_return_routed_experts')
                           or getattr(dist_config, 'enable_deterministic', False))
        cache_config = kwargs.get('cache_config')
        cut = max(kv_source_layer_ids, default=0)
        replay_layout_ok = (0 < cut <= V41_HOT_SWA_LAYERS and cut + 1 < num_layers
                            and all(0 <= lid < cut for lid in raw_engram_layers)
                            and all(ratio == 1 for ratio in compress_ratios[cut:num_layers]))
        hot_layers = min(V41_HOT_SWA_LAYERS, cut)
        config.update_cache_config_func = partial(
            update_cache_config, state_specs=state_specs, force_exact=force_exact, hot_layers=hot_layers,
            sliding_window=sliding_window, replay_layout_ok=replay_layout_ok)
        if cache_config is not None:
            config.update_cache_config_func(cache_config)
        else:
            policy, _ = _policy(None, force_exact)
            for spec in state_specs:
                spec.prefix_checkpoint = spec.store_cacheable = (
                    policy == 'exact' or sliding_window != V41_WINDOW_SIZE or not replay_layout_ok)
        config.hf_config = hf_config
        config.llm_config = hf_config
        return config
