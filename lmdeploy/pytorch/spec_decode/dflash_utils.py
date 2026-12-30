# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..config import DistConfig


def is_dflash2_ep8_topology(dist_config: DistConfig) -> bool:
    """EP8 layouts with one local attention group per DP replica."""
    return (dist_config.dp, dist_config.ep, dist_config.attn_tp) in ((4, 8, 2), (8, 8, 1))


def get_dflash2_piecewise_token_sizes(cap: int, *, dp: int = 4) -> tuple[int, ...]:
    """Keep common K=7 verification sizes, power-of-two chunks and the exact
    cap.

    GLM cannot pad these projections. Capturing every 512-token multiple retains a private pool for each rarely matched
    prefill remainder.
    """
    if cap <= 0:
        return ()
    verify_sizes = (96, 112, 120, 128)
    if dp == 8:
        # Short prefills can use these exact sizes on DP8. Mixed decode
        # through 96 rows uses different kernels and stays eager.
        verify_sizes = (48, 56, 64, *verify_sizes)
    sizes = [size for size in verify_sizes if size < cap]
    chunk = 512
    while chunk < cap:
        sizes.append(chunk)
        chunk *= 2
    return (*sizes, cap)


def _parse_layer_ids(value: Any) -> tuple[int, ...] | None:
    """Parse target layer ids."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError('DFlash dflash_config.target_layer_ids must be a list of integers.')
    if len(value) == 0:
        raise ValueError('DFlash dflash_config.target_layer_ids must not be empty.')
    if any(isinstance(layer_id, bool) or not isinstance(layer_id, int) for layer_id in value):
        raise ValueError(f'DFlash target_layer_ids must contain only integers, got {value!r}.')
    layer_ids = tuple(value)
    _validate_target_layer_id_order(layer_ids, 'DFlash dflash_config.target_layer_ids')
    return layer_ids


def _validate_target_layer_id_order(layer_ids: tuple[int, ...], field_name: str) -> None:
    """Validate DFlash target feature ids are in checkpoint feature order."""
    seen: set[int] = set()
    prev_layer_id: int | None = None
    for pos, layer_id in enumerate(layer_ids):
        if layer_id in seen:
            raise ValueError(f'{field_name} must be duplicate-free; duplicate layer id {layer_id} at position {pos}.')
        if prev_layer_id is not None and layer_id <= prev_layer_id:
            raise ValueError(f'{field_name} must be strictly increasing and duplicate-free; got {layer_ids}.')
        seen.add(layer_id)
        prev_layer_id = layer_id


def _normalize_sliding_window(sliding_window: Any) -> int | None:
    """Normalize the no-window values used by HF and ``ModelConfig``."""
    if sliding_window in (None, 0, -1):
        return None
    if isinstance(sliding_window, bool) or not isinstance(sliding_window, int):
        raise ValueError(f'Invalid DFlash sliding_window: {sliding_window!r}.')
    if sliding_window < 1:
        raise ValueError(f'DFlash sliding_window must be positive, got {sliding_window!r}.')
    return sliding_window


def _validate_dflash_v1_supported(draft_hf_config: Any, dflash_config: Any) -> None:
    """Validate the complete DFlash V1 checkpoint contract once."""
    if not isinstance(dflash_config, dict):
        raise ValueError('DFlash checkpoint requires a dflash_config dictionary.')

    num_hidden_layers = draft_hf_config.num_hidden_layers
    layer_types = getattr(draft_hf_config, 'layer_types', None)
    if not isinstance(layer_types, (list, tuple)):
        raise ValueError('DFlash V1 requires an explicit layer_types list.')
    if len(layer_types) != num_hidden_layers:
        raise ValueError('DFlash layer_types length must equal num_hidden_layers. '
                         f'Got len(layer_types)={len(layer_types)}, num_hidden_layers={num_hidden_layers}.')
    if any(not isinstance(layer_type, str) for layer_type in layer_types):
        raise ValueError('DFlash layer_types must contain only strings.')
    unsupported_layer_types = sorted(
        {layer_type for layer_type in layer_types if layer_type not in ('full_attention', 'sliding_attention')})
    if unsupported_layer_types:
        raise ValueError('DFlash supports only full_attention and sliding_attention draft layers. '
                         f'Got unsupported layer_types={unsupported_layer_types}.')

    use_sliding_window = getattr(draft_hf_config, 'use_sliding_window', True)
    default_sliding_window = None
    if use_sliding_window:
        default_sliding_window = _normalize_sliding_window(getattr(draft_hf_config, 'sliding_window', None))

    has_sliding_layer = 'sliding_attention' in layer_types
    if has_sliding_layer and default_sliding_window is None:
        raise ValueError('DFlash sliding_attention layers require the model-default sliding_window.')

    explicit_sliding_window = dflash_config.get('swa_window_size', dflash_config.get('sliding_window'))
    if explicit_sliding_window is not None:
        explicit_sliding_window = _normalize_sliding_window(explicit_sliding_window)
        if explicit_sliding_window != default_sliding_window:
            raise ValueError('DFlash V1 requires the SWA window to equal ModelConfig.sliding_window. '
                             f'Got SWA window={explicit_sliding_window}, '
                             f'model default={default_sliding_window}.')

    use_swa = bool(dflash_config.get('use_swa', getattr(draft_hf_config, 'use_swa', False)))
    if use_swa and not has_sliding_layer:
        raise ValueError('DFlash V1 does not support use_swa forcing non-causal sliding attention; '
                         'checkpoint layer_types must describe the supported attention pattern explicitly.')

    causal_override = resolve_dflash_causal(draft_hf_config)
    if causal_override is not None and not isinstance(causal_override, bool):
        raise ValueError(f'DFlash causal override must be boolean, got {causal_override!r}.')
    allowed_patterns = {(default_sliding_window, True), (None, False)}
    if is_dflash2(draft_hf_config):
        allowed_patterns.add((default_sliding_window, False))
    for layer_idx, layer_type in enumerate(layer_types):
        sliding_window = default_sliding_window if layer_type == 'sliding_attention' else None
        default_causal = layer_type == 'sliding_attention'
        causal = default_causal if causal_override is None else bool(causal_override)
        pattern = (sliding_window, causal)
        if pattern not in allowed_patterns:
            raise ValueError('DFlash V1 supports only the model-default causal attention pattern and '
                             'non-causal full attention. '
                             f'Layer {layer_idx} resolves to unsupported pattern={pattern}, '
                             f'allowed={sorted(allowed_patterns, key=str)}.')

    if dflash_config.get('attention_sink_bias', getattr(draft_hf_config, 'add_swa_attention_sink_bias', False)):
        raise ValueError('DFlash attention-sink bias checkpoints are not supported yet.')


def parse_dflash_config(draft_hf_config: Any, num_speculative_tokens: int,
                        target_num_layers: int) -> tuple[tuple[int, ...], int]:
    """Return resolved ``(target_layer_ids, mask_token_id)`` metadata."""
    num_target_layers = draft_hf_config.num_target_layers
    dflash_config = draft_hf_config.dflash_config
    _validate_dflash_v1_supported(draft_hf_config, dflash_config)
    if is_dflash2(draft_hf_config):
        dflash_config = dflash_config.copy()
        for name in ('conv_kernel_size', 'conv_group_size', 'selector_rank', 'selector_top_k', 'block_size'):
            value = dflash_config.get(name, getattr(draft_hf_config, name, None))
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'DFlash2 {name} must be a positive integer.')
            dflash_config[name] = value
        if draft_hf_config.hidden_size % dflash_config['conv_group_size']:
            raise ValueError('DFlash2 hidden_size must be divisible by conv_group_size.')
        if dflash_config['selector_top_k'] > draft_hf_config.vocab_size:
            raise ValueError('DFlash2 selector_top_k must not exceed vocab_size.')
        mask = dflash_config.get('mask_token_id', getattr(draft_hf_config, 'mask_token_id', None))
        if isinstance(mask, bool) or not isinstance(mask, int) or not 0 <= mask < draft_hf_config.vocab_size:
            raise ValueError('DFlash2 mask_token_id must be a valid vocabulary ID.')
        dflash_config['mask_token_id'] = mask
        if (isinstance(num_speculative_tokens, bool) or not isinstance(num_speculative_tokens, int)
                or num_speculative_tokens < 1):
            raise ValueError('DFlash2 runtime block must be at least 2.')
        for name, default in (('input_embedding_scale', 1), ('output_multiplier', 1),
                              ('final_logit_softcapping', None)):
            value = dflash_config.get(name, getattr(draft_hf_config, name, default))
            if value != default:
                raise ValueError(f'DFlash2 non-default {name} is not supported.')
    if num_target_layers != target_num_layers:
        raise ValueError('DFlash draft/target depth mismatch: '
                         f'draft declares num_target_layers={num_target_layers}, '
                         f'but target ModelConfig has num_layers={target_num_layers}.')

    # Original z-lab DFlash checkpoints (e.g. Qwen3-4B/8B-DFlash-b16) store
    # block_size at the top level of config.json; newer checkpoints nest it
    # in dflash_config. Mirror the reference implementation's fallback order
    # (dflash_config first, then the top-level config attribute).
    max_query_length = dflash_config.get('block_size', getattr(draft_hf_config, 'block_size', None))
    if max_query_length is None:
        raise ValueError('DFlash checkpoint requires block_size in dflash_config or at the top level of its config.')
    query_length = num_speculative_tokens + 1
    if query_length > max_query_length:
        raise ValueError('DFlash query length (1 + speculative_num_draft_tokens) must not exceed the checkpoint '
                         'block_size (from dflash_config or the top level of its config). '
                         f'Got block_size={max_query_length}, query_length={query_length}.')

    mask_token_id = dflash_config.get('mask_token_id', getattr(draft_hf_config, 'mask_token_id', None))
    if mask_token_id is None:
        raise ValueError('DFlash checkpoint requires dflash_config.mask_token_id.')

    target_layer_ids = _parse_layer_ids(dflash_config.get('target_layer_ids'))
    if target_layer_ids is None:
        # The tap layers are a training-time choice baked into the checkpoint
        # (fc input width and which target layers the draft was trained on),
        # so no load-time guess can be correct; see z-lab/dflash#156. Every
        # published DFlash checkpoint sets this key.
        raise ValueError('DFlash checkpoint requires dflash_config.target_layer_ids; '
                         'a guessed layer list can silently read the wrong target layers.')
    for pos, layer_id in enumerate(target_layer_ids):
        if layer_id < 0 or layer_id >= num_target_layers:
            raise ValueError('DFlash target_layer_ids contains an out-of-range value: '
                             f'target_layer_ids[{pos}]={layer_id}, num_target_layers={num_target_layers}.')

    if is_dflash2(draft_hf_config):
        # Model consumers index this dictionary, so retain validated fallbacks.
        draft_hf_config.dflash_config = dflash_config
    return target_layer_ids, mask_token_id


def validate_block_draft_dist_config(dist_config: DistConfig | None, method: str):
    """Validate distributed topology shared by DFlash and DSpark."""
    if dist_config is None:
        return
    if dist_config.dcp > 1:
        raise ValueError(f'{method} does not support dcp > 1: draft cache writes and non-causal '
                         'block attention require an unsharded cache. Set dcp=1.')
    if dist_config.enable_eplb:
        raise ValueError('DFlash-family distributed drafting does not support EPLB.')


def validate_block_draft_cache_config(cache_config: Any, method: str, *, allow_prefix: bool = False):
    """Reject quantized draft KV, and prefix reuse for DFlash."""
    if method == 'dflash' and cache_config.enable_prefix_caching and not allow_prefix:
        raise ValueError('DFlash prefix-cache reuse requires a GLM-5.3-Flash target with a DFlash2 draft. '
                         'Disable enable_prefix_caching for other target/draft pairs.')
    if int(cache_config.quant_policy) != 0:
        raise ValueError(f'{method} does not support KV-cache quantization yet. Set quant_policy=0.')


def is_dflash2(config: Any) -> bool:
    """Return whether the Hugging Face config declares a DFlash2 draft."""
    return 'DFlash2DraftModel' in (getattr(config, 'architectures', None) or ())


def is_glm5_dflash2_pair(target_config: Any, draft_config: Any) -> bool:
    """Return whether model configs pair GLM-5.3-Flash with a DFlash2 draft."""
    return (target_config.hf_config.model_type == 'glm5_next'
            and is_dflash2(draft_config.hf_config))


def uses_paired_dflash2_store(model_config, cache_config, specdecode_config) -> bool:
    """Return whether Mooncake Store is enabled for the paired Flash/DFlash2
    path."""
    return (cache_config.use_mooncake_store and specdecode_config is not None
            and specdecode_config.method == 'dflash'
            and is_glm5_dflash2_pair(model_config, specdecode_config.model_config))


def supports_draft_decode(cache, spec):
    """Decode-save capability of a DFlash draft, bounded by the page size."""
    if spec is None:
        return False
    width = spec.num_speculative_tokens + 1
    return (spec.method == 'dflash' and cache.enable_prefix_caching
            and cache.compact_state_capacity is not None
            and (not cache.use_mooncake_store or (1 < width <= cache.block_size
                and not getattr(cache, 'prefix_cache_decode_store_last_only', False)))
            and 1 < width <= cache.block_size)


def validate_dflash2_prefix_config(model_config, cache_config, dist_config, specdecode_config) -> bool:
    """Admit paired checkpoints of the compact Flash/DFlash2 pair.

    Target and draft use the same logical page table. Model-agent completion follows draft context materialization;
    request admission rejects input scoring before it can publish target-only pages.
    """
    spec = specdecode_config
    paired_store = uses_paired_dflash2_store(model_config, cache_config, spec)
    if spec is None or spec.method != 'dflash' or not (cache_config.enable_prefix_caching or paired_store):
        return False
    if (not is_glm5_dflash2_pair(model_config, spec.model_config)
            or not model_config.is_gated_delta or not model_config.state_cache_is_indexed
            or model_config.enable_replayssm or spec.model_config.states_shapes
            or cache_config.compact_state_capacity is None):
        raise ValueError('DFlash2 prefix caching requires a compact GLM-5.3-Flash target and stateless DFlash2 draft.')
    validate_block_draft_dist_config(dist_config, 'dflash')
    if ((cache_config.prefix_cache_decode_save_first or cache_config.prefix_cache_decode_state_interval)
            and not supports_draft_decode(cache_config, spec)):
        raise ValueError('DFlash2 decode requires fixed SWA COW, a draft width within one page, '
                             'and immediate Store publication.')
    if cache_config.prefill_save_alignment % 64:
        raise ValueError('GLM-5.3-Flash DFlash2 requires prefill_save_alignment to be a multiple of 64.')
    if cache_config.enable_prefix_caching and cache_config.compact_state_capacity.checkpoint_budget <= 0:
        raise ValueError('DFlash2 prefix caching requires a positive prefix_cache_state_budget.')
    if spec.cache_config.enable_prefix_caching:
        raise ValueError('DFlash2 shares the target page table; an independent draft prefix trie is not supported.')
    if paired_store:
        extra = cache_config.kv_transfer_config.kv_connector_extra_config
        prefix = extra.get('cache_prefix')
        if not isinstance(prefix, str) or not prefix.strip():
            raise ValueError('DFlash2 Store requires an explicit cache_prefix binding target/draft revisions '
                             'and the weight generation; do not share it across weight updates.')
    return True


def _validate_dflash2_mlp_tp(dist_config):
    if dist_config.mlp_tp != dist_config.attn_tp:
        raise ValueError('DFlash2 requires dense MLP TP equal to attention TP; set mlp_tp_size accordingly.')


def validate_adaptive_verification_config(engine_config, cache_config, dist_config):
    """Check AV serving constraints before loading the draft checkpoint."""
    from ..disagg.config import EngineRole

    distributed = dist_config.dp != 1 or dist_config.ep != 1
    _validate_dflash2_mlp_tp(dist_config)
    # DistConfig normalizes single-replica layer overrides to TP. Reject
    # conflicting explicit values before they can silently be ignored.
    if not distributed:
        for name in ('mlp_tp_size', 'attn_tp_size'):
            size = getattr(engine_config, name)
            if size is not None and size != dist_config.attn_tp:
                raise ValueError('DFlash2 adaptive verification requires dense MLP TP equal to attention TP. '
                                 f'Omit {name}={size} or set it to tp={dist_config.attn_tp}.')
    if distributed and dist_config.moe_tp != 1:
        raise ValueError('DFlash2 adaptive verification requires MoE TP=1 for DP/EP.')
    transfer = cache_config.kv_transfer_config
    disagg_transfer = (transfer is not None and transfer.is_kv_transfer_instance
                       and not cache_config.use_mooncake_store)
    if (engine_config.device_type != 'cuda' or engine_config.enable_microbatch
            or engine_config.enable_return_routed_experts or engine_config.enable_replayssm
            or disagg_transfer
            or cache_config.role != EngineRole.Hybrid):
        raise ValueError('DFlash2 adaptive verification requires CUDA and hybrid serving. Microbatch, '
                         'routed-expert output, ReplaySSM and KV transfer are unsupported.')


def validate_packed_dflash2_target(model_config, specdecode_config):
    """Reject unsupported targets before packed-AV graph warmup."""
    if specdecode_config is None or not specdecode_config.enable_adaptive_verification:
        return
    if not (is_glm5_dflash2_pair(model_config, specdecode_config.model_config)
            and model_config.is_gated_delta and model_config.state_cache_is_indexed):
        raise ValueError('Adaptive verification requires a glm5_next target with Gated Delta '
                         '(is_gated_delta=True), an indexed state cache (state_cache_is_indexed=True) '
                         'and a DFlash2DraftModel draft.')


def validate_dflash2_dist_config(target_config: Any, draft_config: Any, dist_config: Any) -> None:
    """Keep the first distributed DFlash2 contract local to attention TP.

    The query protocol may skip a context-only replica. Its dense draft must therefore never enter a dense-MLP
    collective spanning DP replicas. This check uses resolved model/distribution configs, not checkpoint path names.
    """
    if dist_config.dp == 1 and dist_config.ep == 1:
        return
    if (not is_glm5_dflash2_pair(target_config, draft_config)
            or not target_config.is_gated_delta or not target_config.state_cache_is_indexed
            or target_config.enable_replayssm or draft_config.states_shapes):
        raise ValueError('DFlash2 DP/EP requires a compact GLM-5.3-Flash target and stateless DFlash2 draft.')
    topology = dist_config.dp, dist_config.ep, dist_config.attn_tp
    if topology not in ((2, 4, 2), (4, 4, 1)) and not is_dflash2_ep8_topology(dist_config):
        raise ValueError('DFlash2 DP/EP currently supports DP2/EP4/TP2, DP4/EP4/TP1, '
                         'DP4/EP8/TP2 or DP8/EP8/TP1.')
    _validate_dflash2_mlp_tp(dist_config)
    import torch
    if (target_config.dtype != torch.bfloat16 or draft_config.dtype != torch.bfloat16
            or target_config.quant_config.quant_method != 'fp8'):
        raise ValueError('DFlash2 DP/EP requires a native FP8 target with BF16 activations and BF16 draft.')


def resolve_dflash_causal(config: Any) -> bool | None:
    """Normalize published and legacy declarations without silently
    overriding."""
    values = []
    for name in ('is_causal', 'causal'):
        for value in (config.dflash_config.get(name), getattr(config, name, None)):
            if value is not None:
                if not isinstance(value, bool):
                    raise ValueError('DFlash causal override must be boolean.')
                values.append(value)
    if values and any(v != values[0] for v in values):
        raise ValueError('DFlash conflicting is_causal/causal declarations.')
    return values[0] if values else None


def validate_dflash2_sampling(param):
    """Reject policies whose hypothetical-prefix semantics are not
    validated."""
    fmt = getattr(param, 'response_format', None)
    if fmt and (not isinstance(fmt, dict) or fmt.get('type', 'text') != 'text'):
        raise ValueError('DFlash2 grammar decoding is not supported.')
    if getattr(param, 'repetition_penalty', 1.0) != 1.0:
        raise ValueError('DFlash2 repetition_penalty is not supported.')
    if getattr(param, 'repetition_ngram_size', 0) or getattr(param, 'logits_processors', None):
        raise ValueError('DFlash2 history-dependent/custom logits processors are not supported.')
    if getattr(param, 'min_new_tokens', 0):
        raise ValueError('DFlash2 min_new_tokens is not supported.')
