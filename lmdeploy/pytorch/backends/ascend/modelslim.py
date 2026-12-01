# Copyright (c) 2024, DeepLink. All rights reserved.
"""ModelSlim metadata and checkpoint adapters for the Ascend backend."""


# Fused modules whose quant type is the common type of their unfused shards.
# GLM-5.3 keeps KDA projections in bf16 and only fuses the sparse-MLA q_a/kv_a
# pair and the MLP gate/up pair.
_PACKED_SHARDS = {
    'gate_up_proj': ('.gate_proj.weight', '.up_proj.weight'),
    'fused_qkv_a_proj': ('.q_a_proj.weight', '.kv_a_proj_with_mqa.weight'),
}


def _quant_prefix_candidates(prefix):
    """Map an lmdeploy module prefix to quant-description namespaces.

    ModelSlim keys keep the checkpoint's ``model.language_model.`` namespace,
    while the lmdeploy modules live under ``model.`` (and the visual tower
    under ``visual.`` after the weight-name mapper rewrites it).
    """
    candidates = [prefix]
    if prefix.startswith('model.visual.') or prefix.startswith('model.language_model.'):
        pass
    elif prefix.startswith('model.'):
        candidates.append('model.language_model.' + prefix[len('model.'):])
    elif prefix.startswith('visual.'):
        candidates.append('model.' + prefix)
    else:
        candidates.append('model.language_model.' + prefix)
        candidates.append('model.' + prefix)
    return list(dict.fromkeys(candidates))


def _description_keys(description, prefix, suffixes):
    for candidate in _quant_prefix_candidates(prefix):
        keys = [candidate + suffix for suffix in suffixes]
        if all(key in description for key in keys):
            return keys
    return None


def get_modelslim_quant_method(self, prefix, module_kind):
    if not prefix or module_kind == 'norm':
        return None

    description = self.hf_quant_config.get('quant_description', {})
    if not description:
        raise ValueError('ModelSlim quantization requires quant_description metadata.')

    if module_kind == 'moe':
        suffixes = ('.0.gate_proj.weight', '.0.up_proj.weight', '.0.down_proj.weight')
        keys = _description_keys(description, prefix, suffixes)
        if keys is None and not prefix.endswith('.experts'):
            keys = _description_keys(description, prefix + '.experts', suffixes)
        if keys is None:
            return None
    else:
        proj_name = prefix.rsplit('.', 1)[-1]
        if proj_name in _PACKED_SHARDS:
            parent = prefix.rsplit('.', 1)[0]
            keys = _description_keys(description, parent, _PACKED_SHARDS[proj_name])
            if keys is None:
                return None
        else:
            keys = _description_keys(description, prefix, ('.weight',))
            if keys is None:
                return None

    quant_types = {description[key] for key in keys}
    if len(quant_types) != 1:
        raise ValueError(f"ModelSlim fused module {prefix} mixes quant types: {sorted(quant_types)}")

    quant_type = quant_types.pop()
    if quant_type == 'FLOAT':
        return None
    if quant_type == 'W8A8_DYNAMIC':
        return 'smooth_quant'
    if quant_type == 'W8A8':
        if module_kind == 'moe':
            raise ValueError(f"Static W8A8 MoE is not supported for {prefix}.")
        return 'modelslim_w8a8_static'
    raise ValueError(f"Unsupported ModelSlim quant type {quant_type!r} for {prefix}.")


def is_modelslim_config(config):
    """ModelSlim checkpoints; GLM-5.3 W8A8_DYNAMIC is normalized to smooth_quant."""
    quantization_config = getattr(config, 'quantization_config', None) or {}
    return (quantization_config.get('quant_method') in ('modelslim', 'smooth_quant')
            and bool(quantization_config.get('quant_description')))


def map_modelslim_param_name(config, name, params_dict):
    if not is_modelslim_config(config):
        return name
    if name.endswith('.weight_offset'):
        return None
    if name.endswith('.weight_scale'):
        mapped_name = name.removesuffix('.weight_scale') + '.scale'
        return mapped_name if mapped_name in params_dict else None
    return name


def convert_modelslim_weights(self, weights):
    if not is_modelslim_config(self.config):
        return weights

    params_dict = dict(self.named_parameters())
    stacked_params_mapping = [
        ('.gate_up_proj', '.gate_proj'),
        ('.gate_up_proj', '.up_proj'),
    ]
    if not getattr(self.config, 'use_mla', True):
        stacked_params_mapping.extend(
            [
                ('.qkv_proj', '.q_proj'),
                ('.qkv_proj', '.k_proj'),
                ('.qkv_proj', '.v_proj'),
            ]
        )

    def convert_weights():
        for name, loaded_weight in weights:
            is_attention = '.self_attn' in name and getattr(self.config, 'use_mla', True)
            if '.experts' in name or is_attention:
                yield name, loaded_weight
                continue
            if name.endswith('.weight_offset'):
                continue
            if name.endswith('.weight_scale'):
                mapped_name = name.removesuffix('.weight_scale') + '.scale'
                param_name = mapped_name
                for fused_name, shard_name in stacked_params_mapping:
                    if shard_name in param_name:
                        param_name = param_name.replace(shard_name, fused_name)
                        break
                if param_name not in params_dict:
                    continue
                name = mapped_name
            yield name, loaded_weight

    return convert_weights()
