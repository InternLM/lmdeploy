# Copyright (c) OpenMMLab. All rights reserved.
"""Configuration helpers shared by LMDeploy DSpark implementations."""

from __future__ import annotations

from typing import Any

from ..config import DSparkConfig

_SUPPORTED_HEADS = ('vanilla', 'gated', 'rnn')


def _get(config: Any, name: str, default=None):
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _set(config: Any, name: str, value) -> None:
    if isinstance(config, dict):
        config[name] = value
    else:
        setattr(config, name, value)


def _as_dict(value: Any) -> dict:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, 'to_dict'):
        return value.to_dict()
    return dict(vars(value))


def checkpoint_bundles_dspark(config: Any) -> bool:
    """Return whether a target checkpoint advertises bundled DSpark stages."""
    if _get(config, 'model_type', None) != 'deepseek_v4':
        return False
    prefixed = any(
        _get(config, name, None) is not None
        for name in ('dspark_block_size', 'dspark_markov_rank',
                     'dspark_noise_token_id', 'dspark_target_layer_ids'))
    # A nested ``dspark_config`` is used by some native target checkpoints.
    # Do not classify raw Speculators draft configs this way: they carry the
    # explicit ``speculators_model_type=dspark`` marker.
    nested = _get(config, 'dspark_config', None)
    native_nested = (nested is not None and
                     _get(config, 'speculators_model_type', None) != 'dspark')
    return prefixed or native_nested


def prepare_dspark_hf_config(config: Any) -> Any:
    """Normalize known DSpark checkpoint schemas for LMDeploy model builders.

    Transformers' Speculators config keeps the Qwen draft backbone under
    ``transformer_layer_config``.  LMDeploy model builders consume a flat
    config, so copy that transformer metadata onto the outer config while
    retaining DSpark-specific fields.  Bundled DeepSeek-V4 checkpoints keep
    their target config; normalize nested DSpark metadata to the prefixed
    fields consumed by their model builder before overriding architecture.
    """
    if checkpoint_bundles_dspark(config):
        nested = _as_dict(_get(config, 'dspark_config', None))
        missing = object()
        for field, name in (
            ('block_size', 'dspark_block_size'),
            ('mask_token_id', 'dspark_noise_token_id'),
            ('target_layer_ids', 'dspark_target_layer_ids'),
            ('markov_rank', 'dspark_markov_rank'),
            ('markov_head_type', 'dspark_markov_head_type'),
            ('sample_from_anchor', 'sample_from_anchor'),
        ):
            if field in nested and _get(config, name, missing) is missing:
                _set(config, name, nested[field])
        _set(config, 'architectures', ['DeepseekV4ForCausalLMDSpark'])
        return config

    architectures = list(_get(config, 'architectures', None) or [])
    speculators_type = _get(config, 'speculators_model_type', None)
    is_raw = speculators_type == 'dspark' or 'DSparkDraftModel' in architectures
    nested = _get(config, 'transformer_layer_config', None)
    if is_raw and nested is not None:
        backbone_type = _get(nested, 'model_type', 'qwen3')
        if backbone_type != 'qwen3':
            raise ValueError(f'DSpark requires a nested Qwen3 draft backbone, got {backbone_type!r}.')
        outer_aux_ids = _get(config, 'aux_hidden_state_layer_ids', None)
        for name, value in _as_dict(nested).items():
            if name.startswith('_') or (name == 'aux_hidden_state_layer_ids' and outer_aux_ids is not None):
                continue
            _set(config, name, value)
        _set(config, 'architectures', ['Qwen3DSparkModel'])
        _set(config, 'model_type', backbone_type)
        # Standalone raw drafts can omit generation tokens. They do not
        # control stopping, but the shared model-config builder reads them.
        for name in ('bos_token_id', 'eos_token_id'):
            _set(config, name, _get(config, name, None))

        # Older raw checkpoints omit the flag and use a non-predicting anchor.
        if _get(config, 'sample_from_anchor', None) is None:
            _set(config, 'sample_from_anchor', False)
    aux_ids = _get(config, 'aux_hidden_state_layer_ids', None)
    if aux_ids is not None:
        if (not isinstance(aux_ids, (list, tuple))
                or any(isinstance(idx, bool) or not isinstance(idx, int) for idx in aux_ids)):
            raise ValueError('DSpark aux_hidden_state_layer_ids must contain integers.')
        _set(config, 'target_layer_ids', [idx - 1 for idx in aux_ids])
    if (is_raw and nested is not None) or _get(config, 'dflash_config', None) is None:
        # Native dense checkpoints such as deepseek-ai/dspark_qwen3_* expose
        # the draft attention metadata at the top level rather than under the
        # DFlash-compatible dictionary consumed by ``DFlashDraftModel``.
        # Their full-attention proposal block is non-causal by default.
        _set(config, 'dflash_config', {
            'mask_token_id': _get(config, 'mask_token_id', None),
            'target_layer_ids': _get(config, 'target_layer_ids', None),
            'causal': not bool(_get(config, 'sliding_window_non_causal', True)),
        })
    # Speculators GLM-5.3 (b9c51bc) anchors the history window at the
    # beginning of the proposal block, not at each causal query position.
    verifier = _get(_get(config, 'speculators_config'), 'verifier')
    if (is_raw and nested is not None and _get(config, 'sample_from_anchor', False)
            and 'Glm5NextForConditionalGeneration' in (_get(verifier, 'architectures') or ())
            and not _get(config, 'sliding_window_non_causal', True)):
        _get(config, 'dflash_config')['block_anchor_window'] = True
    dflash_config = _as_dict(_get(config, 'dflash_config'))
    window = dflash_config.get('swa_window_size')
    if (dflash_config.get('use_swa') is True and window is not None
            and 'sliding_attention' in (_get(config, 'layer_types') or ())):
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError(f'DSpark swa_window_size must be a positive integer, got {window!r}.')
        # HF Qwen3 clears the top-level window when use_sliding_window is omitted.
        _set(config, 'sliding_window', window)
        _set(config, 'use_sliding_window', True)
    return config


def _validate_layer_ids(layer_ids: Any, target_num_layers: int) -> tuple[int, ...]:
    if not isinstance(layer_ids, (list, tuple)) or not layer_ids:
        raise ValueError('DSpark requires a non-empty target-layer id list.')
    if any(isinstance(idx, bool) or not isinstance(idx, int) for idx in layer_ids):
        raise ValueError(f'DSpark target layer ids must contain integers, got {layer_ids!r}.')
    result = tuple(layer_ids)
    if tuple(sorted(set(result))) != result:
        raise ValueError(f'DSpark target layer ids must be strictly increasing and duplicate-free, got {result}.')
    for idx in result:
        if idx < 0 or idx >= target_num_layers:
            raise ValueError(f'DSpark target layer id {idx} is outside target depth {target_num_layers}.')
    return result


def parse_dspark_config(draft_hf_config: Any, num_speculative_tokens: int,
                        target_num_layers: int) -> DSparkConfig:
    """Parse external Speculators/dense and bundled DeepSeek-V4 DSpark."""
    if (isinstance(num_speculative_tokens, bool)
            or not isinstance(num_speculative_tokens, int)
            or num_speculative_tokens < 1):
        raise ValueError('DSpark num_speculative_tokens must be a positive integer.')

    bundled = checkpoint_bundles_dspark(draft_hf_config)
    architectures = list(_get(draft_hf_config, 'architectures', None) or [])
    raw_speculators = (not bundled and (
        _get(draft_hf_config, 'speculators_model_type', None) == 'dspark'
        or _get(draft_hf_config, 'transformer_layer_config', None) is not None
        or 'DSparkDraftModel' in architectures))
    nested_dspark = _as_dict(_get(draft_hf_config, 'dspark_config', None))
    if bundled:
        block_capacity = _get(draft_hf_config, 'dspark_block_size',
                              nested_dspark.get('block_size'))
        mask_token_id = _get(draft_hf_config, 'dspark_noise_token_id',
                             nested_dspark.get('mask_token_id'))
        layer_ids = _get(draft_hf_config, 'dspark_target_layer_ids',
                         nested_dspark.get('target_layer_ids'))
        markov_rank = _get(draft_hf_config, 'dspark_markov_rank',
                           nested_dspark.get('markov_rank'))
        markov_head_type = _get(draft_hf_config, 'dspark_markov_head_type',
                                nested_dspark.get('markov_head_type', 'vanilla'))
        sample_from_anchor = _get(draft_hf_config, 'sample_from_anchor', nested_dspark.get('sample_from_anchor', True))
    else:
        block_capacity = _get(draft_hf_config, 'block_size', None)
        mask_token_id = _get(draft_hf_config, 'mask_token_id',
                             nested_dspark.get('mask_token_id'))
        layer_ids = _get(draft_hf_config, 'target_layer_ids', None)
        markov_rank = _get(draft_hf_config, 'markov_rank',
                           nested_dspark.get('markov_rank'))
        markov_head_type = _get(draft_hf_config, 'markov_head_type',
                                nested_dspark.get('markov_head_type', 'vanilla'))
        sample_from_anchor = _get(draft_hf_config, 'sample_from_anchor', None)
    if sample_from_anchor is None:
        bonus_anchor = _get(draft_hf_config, 'dspark_bonus_anchor', False)
        if bonus_anchor is not None and not isinstance(bonus_anchor, bool):
            raise ValueError('DSpark dspark_bonus_anchor must be a boolean.')
        sample_from_anchor = not bonus_anchor
    elif not isinstance(sample_from_anchor, bool):
        raise ValueError('DSpark sample_from_anchor must be a boolean.')

    if (isinstance(block_capacity, bool)
            or not isinstance(block_capacity, int)
            or block_capacity < 1):
        raise ValueError(f'DSpark checkpoint block capacity must be positive, got {block_capacity!r}.')
    verify_block_len = num_speculative_tokens + 1
    draft_query_len = (num_speculative_tokens
                       if sample_from_anchor else verify_block_len)
    # Speculators trains block_size query rows. An anchor consumes a row
    # without predicting only when sample_from_anchor is false. Native
    # checkpoints instead declare gamma (the number of proposal tokens).
    required_capacity = draft_query_len if raw_speculators else num_speculative_tokens
    if required_capacity > block_capacity:
        raise ValueError('DSpark requested block exceeds checkpoint capacity: '
                         f'required={required_capacity}, capacity={block_capacity}.')

    if isinstance(mask_token_id, bool) or not isinstance(mask_token_id, int):
        raise ValueError('DSpark mask_token_id must be an integer.')
    vocab_size = int(_get(draft_hf_config, 'vocab_size', 0) or 0)
    if mask_token_id < 0 or (vocab_size > 0 and mask_token_id >= vocab_size):
        raise ValueError(f'DSpark mask token id {mask_token_id} is outside vocab size {vocab_size}.')

    target_layer_ids = _validate_layer_ids(layer_ids, target_num_layers)
    if isinstance(markov_rank, bool) or not isinstance(markov_rank, int) or markov_rank <= 0:
        raise ValueError(f'DSpark markov_rank must be positive, got {markov_rank!r}.')
    markov_head_type = str(markov_head_type or 'vanilla').lower()
    if markov_head_type not in _SUPPORTED_HEADS:
        raise ValueError(f'Unsupported DSpark markov_head_type={markov_head_type!r}; '
                         f'supported values are {_SUPPORTED_HEADS}.')

    draft_vocab_size = _get(draft_hf_config, 'draft_vocab_size', None)
    if draft_vocab_size is None:
        draft_vocab_size = nested_dspark.get('draft_vocab_size')
    if draft_vocab_size is None:
        draft_vocab_size = vocab_size
    if (isinstance(draft_vocab_size, bool) or not isinstance(draft_vocab_size, int)
            or draft_vocab_size <= 0):
        raise ValueError(f'DSpark draft_vocab_size must be positive, got {draft_vocab_size}.')
    enable_confidence_head = bool(_get(draft_hf_config, 'enable_confidence_head',
                                       bundled))
    confidence_head_with_markov = bool(
        _get(draft_hf_config, 'confidence_head_with_markov', True))
    return DSparkConfig(
        target_layer_ids=target_layer_ids,
        mask_token_id=mask_token_id,
        sample_from_anchor=sample_from_anchor,
        draft_query_len=draft_query_len,
        verify_block_len=verify_block_len,
        checkpoint_block_capacity=block_capacity,
        draft_vocab_size=draft_vocab_size,
        markov_rank=markov_rank,
        markov_head_type=markov_head_type,
        bundled_draft=bundled,
        enable_confidence_head=enable_confidence_head,
        confidence_head_with_markov=confidence_head_with_markov,
    )


def validate_dspark_target_config(
    draft_hf_config: Any,
    target_hf_config: Any,
    resolved: DSparkConfig,
) -> None:
    """Validate the external/bundled draft's declared target contract."""
    is_v4_target = _get(target_hf_config, 'model_type', None) == 'deepseek_v4'
    if is_v4_target != resolved.bundled_draft:
        raise ValueError('DeepSeek-V4 DSpark requires its bundled DeepSeek-V4 draft and target.')
    verifier = _get(_get(draft_hf_config, 'speculators_config', None), 'verifier', None)
    expected_archs = _get(verifier, 'architectures', None)
    if expected_archs and not set(expected_archs).intersection(_get(target_hf_config, 'architectures', ()) or ()):
        raise ValueError(f'DSpark checkpoint requires target architecture in {expected_archs!r}.')
    target_hf_config = _get(target_hf_config, 'text_config', target_hf_config)
    target_num_layers = _get(target_hf_config, 'num_hidden_layers', None)
    declared_num_layers = _get(draft_hf_config, 'num_target_layers', None)
    if (declared_num_layers is not None and target_num_layers is not None
            and int(declared_num_layers) != int(target_num_layers)):
        raise ValueError(
            'DSpark target depth mismatch: draft declares '
            f'num_target_layers={declared_num_layers}, but target has '
            f'num_hidden_layers={target_num_layers}.')

    architectures = list(_get(draft_hf_config, 'architectures', None) or [])
    raw_speculators = (
        _get(draft_hf_config, 'speculators_model_type', None) == 'dspark'
        or _get(draft_hf_config, 'transformer_layer_config', None) is not None
        or 'DSparkDraftModel' in architectures)
    native_or_bundled = not raw_speculators

    expected_hidden_size = _get(draft_hf_config, 'target_hidden_size', None)
    draft_hidden_size = _get(draft_hf_config, 'hidden_size', None)
    target_hidden_size = _get(target_hf_config, 'hidden_size', None)
    if (draft_hidden_size is not None and target_hidden_size is not None
            and int(draft_hidden_size) != int(target_hidden_size)):
        raise ValueError('DSpark target hidden-size mismatch: shared query embeddings require '
                         f'draft and target widths to match, got {draft_hidden_size} and {target_hidden_size}.')
    if (expected_hidden_size is not None and target_hidden_size is not None
            and int(expected_hidden_size) != int(target_hidden_size)):
        raise ValueError(
            'DSpark target hidden-size mismatch: draft expects '
            f'{expected_hidden_size}, but target has {target_hidden_size}.')

    # Markov embeddings consume target token IDs, even with a reduced output vocabulary.
    markov_vocab_size = _get(draft_hf_config, 'vocab_size', None)
    expected_vocab_size = _get(draft_hf_config, 'target_vocab_size', None)
    if expected_vocab_size is None and native_or_bundled:
        expected_vocab_size = markov_vocab_size
    target_vocab_size = _get(target_hf_config, 'vocab_size', None)
    if (expected_vocab_size is not None and target_vocab_size is not None
            and int(expected_vocab_size) != int(target_vocab_size)):
        raise ValueError(
            'DSpark target vocabulary mismatch: draft expects '
            f'{expected_vocab_size}, but target has {target_vocab_size}.')
    if (markov_vocab_size is not None and target_vocab_size is not None
            and int(markov_vocab_size) < int(target_vocab_size)):
        raise ValueError(f'DSpark Markov input vocabulary ({markov_vocab_size}) cannot cover '
                         f'the target vocabulary ({target_vocab_size}).')
    if (target_vocab_size is not None
            and resolved.mask_token_id >= int(target_vocab_size)):
        raise ValueError(
            'DSpark mask token is outside the target vocabulary: '
            f'mask_token_id={resolved.mask_token_id}, '
            f'target_vocab_size={target_vocab_size}.')


def validate_dspark_prefix_config(model_config, cache_config, specdecode_config, dist_config):
    """Admit qualified local, aligned target/draft checkpoint pairs."""
    if specdecode_config is None or specdecode_config.method != 'dspark':
        return
    family = model_config.hf_config.model_type
    if family == 'glm5_next' and dist_config.enable_microbatch:
        raise ValueError('GLM-5.3 DSpark does not support microbatch overlap.')
    if not (cache_config.enable_prefix_caching or (cache_config.use_mooncake_store and model_config.states_shapes)):
        return
    if family == 'deepseek_v4':
        if cache_config.prefix_cache_decode_save_first or cache_config.prefix_cache_decode_state_interval:
            raise ValueError('DeepSeek-V4 DSpark supports prefill checkpoints, not decode checkpoints.')
        draft = specdecode_config.model_config
        from lmdeploy.pytorch.disagg.config import EngineRole
        if (not specdecode_config.dspark.bundled_draft
                or draft.hf_config.architectures != ['DeepseekV4ForCausalLMDSpark']
                or {spec.name for spec in draft.state_cache_specs} != {'v4_window_kv_fp8'}
                or not model_config.states_shapes or cache_config.compact_state_capacity is not None):
            raise ValueError('DeepSeek-V4 prefix caching requires its bundled DSpark window-state draft.')
        transfer = cache_config.kv_transfer_config
        store = getattr(transfer, 'kv_connector', None) == 'MooncakeStoreConnector' and cache_config.use_mooncake_store
        if (cache_config.role != EngineRole.Hybrid or (transfer is not None and not store)
                or cache_config.num_cpu_blocks > 0):
            raise ValueError('DeepSeek-V4 DSpark prefix caching requires GPU caches with local '
                             'or Mooncake Hybrid checkpoints.')
        if store and model_config.num_replicate_key_value_heads != draft.num_replicate_key_value_heads:
            raise ValueError('DeepSeek-V4 Store requires matching target/draft KV replica counts.')
        return
    if family == 'glm5_next' and (cache_config.prefix_cache_decode_save_first
                                  or cache_config.prefix_cache_decode_state_interval):
        raise ValueError('GLM-5.3 DSpark supports aligned prefill checkpoints, not decode checkpoints.')
    if (family not in ('qwen3_5', 'qwen3_5_moe', 'glm5_next')
            or not model_config.is_gated_delta or cache_config.compact_state_capacity is None
            or model_config.enable_replayssm):
        raise ValueError('DSpark prefix caching requires a compact Qwen3.5 or GLM-5.3 target without ReplaySSM '
                         'and a stateless Qwen3DSparkModel draft.')
    if cache_config.use_mooncake_store:
        # Local checkpoints stay on each TP rank. Store block ownership uses the target KV replica count.
        target_replicas = model_config.num_replicate_key_value_heads
        draft_replicas = specdecode_config.model_config.num_replicate_key_value_heads
        if target_replicas != draft_replicas:
            raise ValueError('DSpark Mooncake Store requires matching target/draft KV head replication: '
                             f'target={target_replicas}, draft={draft_replicas}.')
