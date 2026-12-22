# Copyright (c) 2024, DeepLink. All rights reserved.
"""ModelSlim metadata and checkpoint adapters for the Ascend backend."""


def get_modelslim_quant_method(self, prefix, module_kind, num_experts=None):
    """Resolve the common quantization method for all weights in a fused
    module."""
    if not prefix or module_kind == 'norm':
        return None

    description = self.hf_quant_config.get('quant_description', {})
    if not description:
        raise ValueError('ModelSlim quantization requires quant_description metadata.')

    parent, _, proj_name = prefix.rpartition('.')
    if proj_name == 'gate_up_proj':
        prefix = parent
        suffixes = ('gate_proj.weight', 'up_proj.weight')
    else:
        suffixes = ('weight',)

    # GLM multimodal exports retain the language tower prefix in the description.
    prefixes = [prefix]
    if prefix.startswith('model.') and not prefix.startswith(('model.language_model.', 'model.visual.')):
        prefixes.append('model.language_model.' + prefix.removeprefix('model.'))
    for candidate in prefixes:
        if module_kind == 'moe':
            # A fused MoE owns one weight format for all routed experts.
            expert_prefix = candidate + '.'
            keys = [name for name in description if name.startswith(expert_prefix)
                    and name.endswith(('.gate_proj.weight', '.up_proj.weight', '.down_proj.weight'))]
            if keys:
                if num_experts is not None:
                    expected = {f'{candidate}.{idx}.{proj}.weight' for idx in range(num_experts)
                                for proj in ('gate_proj', 'up_proj', 'down_proj')}
                    if set(keys) != expected:
                        raise ValueError(f'Incomplete ModelSlim expert weights for {prefix}: '
                                         f'expected {num_experts} experts with gate, up and down projections.')
                break
            continue
        keys = [f'{candidate}.{suffix}' for suffix in suffixes]
        if any(key in description for key in keys):
            if not all(key in description for key in keys):
                raise ValueError(f'Incomplete ModelSlim projections for {prefix}.')
            break
    else:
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
    """Recognize ModelSlim exports including normalized smooth_quant."""
    quantization_config = getattr(config, 'quantization_config', None) or {}
    method = quantization_config.get('quant_method')
    return method == 'modelslim' or (method == 'smooth_quant' and bool(quantization_config.get('quant_description')))


def map_modelslim_param_name(config, name, params_dict):
    """Map a ModelSlim scale to its parameter and omit unused offsets."""
    if not is_modelslim_config(config):
        return name
    if name.endswith('.weight_offset'):
        return None
    if name.endswith('.weight_scale'):
        mapped_name = name.removesuffix('.weight_scale') + '.scale'
        return mapped_name if mapped_name in params_dict else None
    return name


def convert_modelslim_weights(self, weights):
    """Adapt ModelSlim projection scales before the model loads fused
    weights."""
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
