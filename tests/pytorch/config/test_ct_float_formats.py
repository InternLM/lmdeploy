# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Parse and dispatch of the compressed-tensors float lanes.

Covers the two new formats (`nvfp4-pack-quantized`, `float-quantized`) plus the unchanged historical `pack-quantized`
behavior, the quant-method dispatch matrix, and the load-time normalization guard (float lanes keep their raw checkpoint
suffixes).
"""
from types import SimpleNamespace

import pytest
import torch

import lmdeploy.pytorch.config as pytorch_config
from lmdeploy.pytorch.config import (
    QuantizationConfig,
    _parse_compressed_tensors_config,
    _resolve_ct_fp8_layout,
    _update_torch_dtype,
)

_NVFP4_CONFIG = {
    'quant_method': 'compressed-tensors',
    'format': 'nvfp4-pack-quantized',
    'quantization_status': 'compressed',
    'version': '0.17.0',
    'producer': {
        'name': 'lossaware-quant',
        'version': '0.0.0'
    },
    'kv_cache_scheme': None,
    'global_compression_ratio': None,
    'config_groups': {
        'group_0': {
            'format': 'nvfp4-pack-quantized',
            'targets': ['Linear'],
            'input_activations': None,
            'output_activations': None,
            'weights': {
                'num_bits': 4,
                'group_size': 16,
                'strategy': 'tensor_group',
                'symmetric': True,
                'dynamic': False,
                'type': 'float',
                'observer': 'minmax',
            },
        }
    },
    'ignore': ['lm_head', 're:.*visual.*'],
}

_FP8_PER_CHANNEL_CONFIG = {
    'quant_method': 'compressed-tensors',
    'format': 'float-quantized',
    'quantization_status': 'compressed',
    'sparsity_config': {},
    'transform_config': {},
    'config_groups': {
        'group_0': {
            'format': 'float-quantized',
            'targets': ['Linear'],
            'input_activations': {
                'num_bits': 8,
                'type': 'float',
                'strategy': 'token',
                'dynamic': True,
                'symmetric': True,
                'group_size': None,
            },
            'output_activations': None,
            'weights': {
                'num_bits': 8,
                'group_size': None,
                'strategy': 'channel',
                'symmetric': True,
                'dynamic': False,
                'type': 'float',
            },
        }
    },
    'ignore': ['lm_head'],
}

# Transcribed verbatim from RedHatAI/Qwen3-0.6B-FP8-BLOCK config.json
# (quantization_config): the canonical llm-compressor blocked FP8 output --
# strategy `block`, block_structure [128, 128], null group_size.
_FP8_BLOCK_CONFIG = {
    'quant_method': 'compressed-tensors',
    'format': 'float-quantized',
    'config_groups': {
        'group_0': {
            'input_activations': {
                'actorder': None,
                'block_structure': None,
                'dynamic': True,
                'group_size': 128,
                'num_bits': 8,
                'observer': None,
                'observer_kwargs': {},
                'strategy': 'group',
                'symmetric': True,
                'type': 'float',
            },
            'output_activations': None,
            'targets': ['Linear'],
            'weights': {
                'actorder': None,
                'block_structure': [128, 128],
                'dynamic': False,
                'group_size': None,
                'num_bits': 8,
                'observer': 'minmax',
                'observer_kwargs': {},
                'strategy': 'block',
                'symmetric': True,
                'type': 'float',
            },
        }
    },
    'ignore': ['lm_head'],
    'kv_cache_scheme': None,
    'global_compression_ratio': None,
    'quantization_status': 'compressed',
}

_PACK_QUANTIZED_CONFIG = {
    'quant_method': 'compressed-tensors',
    'format': 'pack-quantized',
    'quantization_status': 'compressed',
    'config_groups': {
        'group_0': {
            'targets': ['Linear'],
            'input_activations': None,
            'output_activations': None,
            'weights': {
                'num_bits': 4,
                'group_size': 128,
                'strategy': 'group',
                'symmetric': True,
                'dynamic': False,
                'type': 'int',
            },
        }
    },
    'ignore': [],
}


def _with_input_activations(config, activations):
    group = dict(config['config_groups']['group_0'], input_activations=activations)
    return dict(config, config_groups={'group_0': group})


def _from(quant_config):
    """Build a QuantizationConfig the way ModelConfig does."""

    class _Hf:

        @property
        def quantization_config(self):
            return quant_config

    return QuantizationConfig.from_config(_Hf())


class TestResolveCtFp8Layout:

    def test_per_channel(self):
        assert _resolve_ct_fp8_layout(_FP8_PER_CHANNEL_CONFIG['config_groups']['group_0']['weights']) == \
            (8, None, False, 'float-quantized')

    def test_blocked_canonical(self):
        assert _resolve_ct_fp8_layout(_FP8_BLOCK_CONFIG['config_groups']['group_0']['weights']) == \
            (8, None, True, 'float-quantized')

    def test_rejects_groupwise_128(self):
        weights = dict(_FP8_BLOCK_CONFIG['config_groups']['group_0']['weights'])
        weights.update(strategy='group', group_size=128, block_structure=None)
        with pytest.raises(ValueError, match='groupwise'):
            _resolve_ct_fp8_layout(weights)

    def test_rejects_unsupported_block_structure(self):
        weights = dict(_FP8_BLOCK_CONFIG['config_groups']['group_0']['weights'])
        weights['block_structure'] = [64, 128]
        with pytest.raises(ValueError, match='block structure'):
            _resolve_ct_fp8_layout(weights)

    def test_rejects_channel_with_group(self):
        weights = dict(_FP8_PER_CHANNEL_CONFIG['config_groups']['group_0']['weights'])
        weights['group_size'] = 128
        with pytest.raises(ValueError, match='channel'):
            _resolve_ct_fp8_layout(weights)

    def test_rejects_non_8bit(self):
        weights = dict(_FP8_PER_CHANNEL_CONFIG['config_groups']['group_0']['weights'])
        weights['num_bits'] = 4
        with pytest.raises(ValueError, match='num_bits'):
            _resolve_ct_fp8_layout(weights)

    def test_rejects_unknown_strategy(self):
        weights = dict(_FP8_PER_CHANNEL_CONFIG['config_groups']['group_0']['weights'])
        weights['strategy'] = 'tensor_group'
        weights['group_size'] = None
        with pytest.raises(ValueError, match='layout'):
            _resolve_ct_fp8_layout(weights)


class TestParse:

    def test_nvfp4_weight_only(self):
        bits, group_size, ignored, ct_format = _parse_compressed_tensors_config(_NVFP4_CONFIG)
        assert (bits, group_size, ct_format) == (4, 16, 'nvfp4-pack-quantized')
        assert ignored == ['lm_head', 're:.*visual.*']
        assert _from(_NVFP4_CONFIG).activation_scheme is None

    @pytest.mark.parametrize('activations', [
        dict(num_bits=4, type='float', strategy='tensor_group', group_size=16, dynamic='local'),
        dict(num_bits=4, type='float', strategy='tensor_group', group_size=16, dynamic=True),
        _FP8_PER_CHANNEL_CONFIG['config_groups']['group_0']['input_activations'],
        {},
    ])
    def test_nvfp4_rejects_input_activations(self, activations):
        config = _with_input_activations(_NVFP4_CONFIG, activations)
        with pytest.raises(ValueError, match='NVFP4 lane is weight-only.*activation quantization is unsupported'):
            _parse_compressed_tensors_config(config)

    def test_fp8_blocked_canonical(self):
        """The canonical llm-compressor blocked output (null group_size,
        strategy `block`) parses as float-quantized and surfaces blocked-ness
        through weight_block_size."""
        bits, group_size, ignored, ct_format = _parse_compressed_tensors_config(_FP8_BLOCK_CONFIG)
        assert (bits, group_size, ct_format) == (8, None, 'float-quantized')
        assert ignored == ['lm_head']
        quant = _from(_FP8_BLOCK_CONFIG)
        assert quant.weight_block_size == (128, 128)
        assert quant.activation_scheme == 'dynamic'
        assert quant.get_quant_method('model.layers.0.mlp.gate_proj') == 'ct_fp8'

    def test_config_group_0_fallback(self):
        """Ornith-style checkpoints name the group `config_group_0`; the parser
        falls back to the only entry."""
        config = dict(_FP8_PER_CHANNEL_CONFIG)
        groups = config['config_groups']
        config['config_groups'] = {'config_group_0': groups['group_0']}
        bits, group_size, _, ct_format = _parse_compressed_tensors_config(config)
        assert (bits, group_size, ct_format) == (8, None, 'float-quantized')

    def test_rejects_multiple_groups(self):
        config = dict(_FP8_PER_CHANNEL_CONFIG)
        groups = config['config_groups']
        config['config_groups'] = dict(groups)
        config['config_groups']['group_1'] = groups['group_0']
        with pytest.raises(ValueError, match='exactly one'):
            _parse_compressed_tensors_config(config)

    def test_fp8_per_channel(self):
        bits, group_size, ignored, ct_format = _parse_compressed_tensors_config(_FP8_PER_CHANNEL_CONFIG)
        assert (bits, group_size, ct_format) == (8, None, 'float-quantized')
        assert ignored == ['lm_head']

    def test_fp8_groupwise_rejected(self):
        """Groupwise scales `[N, ceil(K/128)]` (strategy tensor_group/group)
        are not the supported per-channel or 128-by-128 blocked layouts and are
        rejected loudly before any weight is allocated."""
        config = dict(_FP8_PER_CHANNEL_CONFIG)
        config['config_groups'] = {
            'group_0': {
                'format': 'float-quantized',
                'targets': ['Linear'],
                'input_activations': None,
                'output_activations': None,
                'weights': {
                    'num_bits': 8,
                    'group_size': 128,
                    'strategy': 'tensor_group',
                    'symmetric': True,
                    'dynamic': False,
                    'type': 'float',
                },
            }
        }
        with pytest.raises(ValueError, match='Unsupported groupwise float-quantized layout'):
            _parse_compressed_tensors_config(config)

    def test_pack_quantized_unchanged(self):
        bits, group_size, ignored, ct_format = _parse_compressed_tensors_config(_PACK_QUANTIZED_CONFIG)
        assert (bits, group_size, ct_format) == (4, 128, 'pack-quantized')
        assert ignored == []

    def test_modules_to_not_convert_spelling_rejected(self):
        """D7-7 + review #5215: `modules_to_not_convert` is AWQ/GPTQ-only
        spelling.

        The CT parser must reject it loudly — silently ignoring the key drops the exclusions, quantizes the dense
        modules, and fails later with a misleading KeyError at weight loading.
        """
        config = dict(_PACK_QUANTIZED_CONFIG, modules_to_not_convert=['model.layers.0.self_attn'])
        with pytest.raises(ValueError, match='`modules_to_not_convert`'):
            _parse_compressed_tensors_config(config)

    def test_unknown_format_rejected(self):
        config = dict(_NVFP4_CONFIG, format='mystery')
        with pytest.raises(ValueError, match='Unsupported compressed-tensors `format`'):
            _parse_compressed_tensors_config(config)

    def test_nvfp4_rejects_wrong_group(self):
        config = dict(_NVFP4_CONFIG)
        config['config_groups'] = {
            'group_0': dict(_NVFP4_CONFIG['config_groups']['group_0'],
                            weights=dict(_NVFP4_CONFIG['config_groups']['group_0']['weights'], group_size=32))
        }
        with pytest.raises(ValueError, match='group_size'):
            _parse_compressed_tensors_config(config)

    @pytest.mark.parametrize('dynamic, error', [
        (False, 'static per-tensor W8A8 input scales are unsupported'),
        (True, "expected token or group, got 'tensor'"),
    ])
    def test_fp8_rejects_per_tensor_input_activations(self, dynamic, error):
        activations = dict(num_bits=8, type='float', strategy='tensor', dynamic=dynamic)
        config = _with_input_activations(_FP8_PER_CHANNEL_CONFIG, activations)
        with pytest.raises(ValueError, match=error):
            _parse_compressed_tensors_config(config)

    def test_fp8_rejects_local_group_activations(self):
        activations = dict(_FP8_BLOCK_CONFIG['config_groups']['group_0']['input_activations'], dynamic='local')
        with pytest.raises(ValueError, match="dynamic=True.*'local'"):
            _from(_with_input_activations(_FP8_BLOCK_CONFIG, activations))

    def test_float_rejects_int_weights(self):
        config = dict(_FP8_PER_CHANNEL_CONFIG)
        config['config_groups'] = {
            'group_0': dict(_FP8_PER_CHANNEL_CONFIG['config_groups']['group_0'],
                            weights=dict(_FP8_PER_CHANNEL_CONFIG['config_groups']['group_0']['weights'],
                                         num_bits=4))
        }
        with pytest.raises(ValueError, match='num_bits'):
            _parse_compressed_tensors_config(config)

    def test_tolerates_unknown_top_level_keys(self):
        # sparsity_config / transform_config / kv_cache_scheme / producer
        # must not disturb the parse.
        config = dict(_FP8_PER_CHANNEL_CONFIG, unexpected_key={'a': 1})
        assert _parse_compressed_tensors_config(config)[2] == ['lm_head']

    def test_accepts_group_level_only_format(self):
        config = dict(_FP8_PER_CHANNEL_CONFIG)
        config.pop('format')
        bits, group_size, _, ct_format = _parse_compressed_tensors_config(config)
        assert (bits, group_size, ct_format) == (8, None, 'float-quantized')

    @pytest.mark.parametrize('group_format', [None, 'unknown'])
    def test_rejects_missing_or_invalid_format(self, group_format):
        group = dict(_FP8_PER_CHANNEL_CONFIG['config_groups']['group_0'], format=group_format)
        config = dict(_FP8_PER_CHANNEL_CONFIG, config_groups={'group_0': group})
        if group_format is None:
            config.pop('format')
        with pytest.raises(ValueError, match='Unsupported compressed-tensors `format`'):
            _parse_compressed_tensors_config(config)

    def test_rejects_conflicting_top_and_group_format(self):
        config = dict(_FP8_PER_CHANNEL_CONFIG, format='pack-quantized')
        with pytest.raises(ValueError, match='Conflicting compressed-tensors `format`'):
            _parse_compressed_tensors_config(config)

    @pytest.mark.parametrize('bad_act', [
        'dynamic',
        {'dynamic': 1, 'type': 'float', 'num_bits': 8, 'strategy': 'token'},
        {'dynamic': True, 'type': 'int', 'num_bits': 8, 'strategy': 'token'},
        {'dynamic': True, 'type': 'float', 'num_bits': 4, 'strategy': 'token'},
        {'dynamic': 'local', 'type': 'float', 'num_bits': 8, 'strategy': 'token'},
    ])
    def test_rejects_invalid_dynamic_input_activations(self, bad_act):
        config = _with_input_activations(_FP8_PER_CHANNEL_CONFIG, bad_act)
        with pytest.raises(ValueError, match='input_activations'):
            _parse_compressed_tensors_config(config)

    def test_ct_fp8_activation_scheme_reflects_input_activations(self):
        assert _from(_FP8_PER_CHANNEL_CONFIG).activation_scheme == 'dynamic'
        assert _from(dict(_FP8_PER_CHANNEL_CONFIG, activation_scheme='static')).activation_scheme == 'dynamic'
        weight_only = _with_input_activations(_FP8_PER_CHANNEL_CONFIG, None)
        assert _from(weight_only).activation_scheme is None


class TestDispatch:

    def test_nvfp4_dispatch(self):
        qc = _from(_NVFP4_CONFIG)
        assert qc.quant_method == 'compressed-tensors'
        assert qc.get_quant_method('model.layers.3.mlp.gate_up_proj') == 'nvfp4'
        assert qc.get_quant_method('model.layers.3.mlp.down_proj') == 'nvfp4'
        assert qc.get_quant_method('model.layers.3.mlp.gate_up_proj', module_kind='moe') == 'nvfp4'

    def test_ct_fp8_dispatch(self):
        qc = _from(_FP8_PER_CHANNEL_CONFIG)
        assert qc.get_quant_method('model.layers.0.self_attn.qkv_proj') == 'ct_fp8'
        assert qc.get_quant_method('model.layers.0.self_attn.qkv_proj', module_kind='moe') == 'ct_fp8'

    def test_norm_dispatches_none(self):
        assert _from(_NVFP4_CONFIG).get_quant_method('model.layers.0.input_layernorm',
                                                     module_kind='norm') is None
        assert _from(_FP8_PER_CHANNEL_CONFIG).get_quant_method('model.layers.0.input_layernorm',
                                                               module_kind='norm') is None

    def test_ignore_rules(self):
        qc = _from(_NVFP4_CONFIG)
        assert qc.get_quant_method('lm_head') is None
        assert qc.get_quant_method('model.visual.blocks.0.attn.qkv') is None
        assert qc.get_quant_method('model.layers.0.mlp.down_proj') == 'nvfp4'
        qc8 = _from(_FP8_PER_CHANNEL_CONFIG)
        assert qc8.get_quant_method('lm_head') is None
        assert qc8.get_quant_method('model.layers.0.mlp.down_proj') == 'ct_fp8'

    def test_group128_int4_still_awq(self):
        qc = _from(_PACK_QUANTIZED_CONFIG)
        assert qc.ct_format == 'pack-quantized'
        assert qc.get_quant_method('model.layers.0.mlp.down_proj') == 'awq'


class TestLoadNormalize:

    def test_float_lanes_keep_raw_suffixes(self):
        assert _from(_NVFP4_CONFIG).load_normalize() is False
        assert _from(_FP8_PER_CHANNEL_CONFIG).load_normalize() is False
        assert _from(_PACK_QUANTIZED_CONFIG).load_normalize() is True


@pytest.mark.parametrize('top_format, group_format, expected', [
    ('float-quantized', None, torch.bfloat16),
    (None, 'float-quantized', torch.bfloat16),
    ('pack-quantized', None, torch.float16),
])
def test_group_128_dtype(monkeypatch, top_format, group_format, expected):
    monkeypatch.setattr(pytorch_config, 'is_bf16_supported', lambda device_type: True)
    quant_config = {
        'quant_method': 'compressed-tensors',
        'format': top_format,
        'config_groups': {'config_group_0': {'format': group_format, 'weights': {'group_size': 128}}},
    }
    hf_config = SimpleNamespace(quantization_config=quant_config, torch_dtype='bfloat16')
    cfg = _update_torch_dtype(SimpleNamespace(hf_config=hf_config), 'auto')
    assert cfg.dtype == expected
    assert hf_config.torch_dtype == ('float16' if expected == torch.float16 else 'bfloat16')
