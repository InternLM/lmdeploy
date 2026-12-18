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

    def test_nvfp4(self):
        bits, group_size, ignored, ct_format = _parse_compressed_tensors_config(_NVFP4_CONFIG)
        assert (bits, group_size, ct_format) == (4, 16, 'nvfp4-pack-quantized')
        assert ignored == ['lm_head', 're:.*visual.*']

    def test_fp8_blocked_canonical(self):
        """The canonical llm-compressor blocked output (null group_size,
        strategy `block`) parses as float-quantized and surfaces blocked-ness
        through weight_block_size."""
        bits, group_size, ignored, ct_format = _parse_compressed_tensors_config(_FP8_BLOCK_CONFIG)
        assert (bits, group_size, ct_format) == (8, None, 'float-quantized')
        assert ignored == ['lm_head']
        quant = _from(_FP8_BLOCK_CONFIG)
        assert quant.weight_block_size == (128, 128)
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

    def test_float_rejects_static_input_activations(self):
        config = dict(_FP8_PER_CHANNEL_CONFIG)
        config['config_groups'] = {
            'group_0': dict(_FP8_PER_CHANNEL_CONFIG['config_groups']['group_0'],
                            input_activations={
                                'num_bits': 8,
                                'type': 'float',
                                'strategy': 'tensor',
                                'dynamic': False,
                            })
        }
        with pytest.raises(ValueError, match='static per-tensor W8A8 input scales are unsupported'):
            _parse_compressed_tensors_config(config)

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

    def test_rejects_conflicting_top_and_group_format(self):
        config = dict(_FP8_PER_CHANNEL_CONFIG, format='pack-quantized')
        with pytest.raises(ValueError, match='Conflicting compressed-tensors `format`'):
            _parse_compressed_tensors_config(config)

    @pytest.mark.parametrize('bad_act', [
        'dynamic',
        ['token'],
        {'dynamic': True, 'type': 'int', 'num_bits': 8, 'strategy': 'token'},
        {'dynamic': True, 'type': 'float', 'num_bits': 4, 'strategy': 'tensor_group'},
        {'dynamic': True, 'type': 'float', 'num_bits': 8, 'strategy': 'tensor'},
    ])
    def test_rejects_invalid_dynamic_input_activations(self, bad_act):
        config = dict(_FP8_PER_CHANNEL_CONFIG)
        config['config_groups'] = {
            'group_0': dict(_FP8_PER_CHANNEL_CONFIG['config_groups']['group_0'], input_activations=bad_act),
        }
        with pytest.raises(ValueError, match='input_activations'):
            _parse_compressed_tensors_config(config)

    def test_ct_fp8_activation_scheme_reflects_input_activations(self):
        assert _from(_FP8_PER_CHANNEL_CONFIG).activation_scheme == 'dynamic'
        weight_only = dict(_FP8_PER_CHANNEL_CONFIG)
        weight_only['config_groups'] = {
            'group_0': dict(_FP8_PER_CHANNEL_CONFIG['config_groups']['group_0'], input_activations=None),
        }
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

    @pytest.mark.parametrize('symmetric', [True, False])
    def test_group32_dense_routes_to_awq_and_normalizes(self, symmetric, monkeypatch):
        monkeypatch.setattr(pytorch_config, 'is_bf16_supported', lambda device_type='auto': True)
        qcfg = {
            'quant_method': 'compressed-tensors',
            'format': 'pack-quantized',
            'quantization_status': 'compressed',
            'config_groups': {
                'group_0': {
                    'targets': ['Linear'],
                    'weights': {
                        'num_bits': 4,
                        'group_size': 32,
                        'strategy': 'group',
                        'symmetric': symmetric,
                        'dynamic': False,
                        'type': 'int',
                    },
                },
            },
        }
        dense_hf = SimpleNamespace(quantization_config=qcfg, torch_dtype='bfloat16')
        qc = QuantizationConfig.from_config(dense_hf)
        assert qc.group_size == 32
        assert qc.ct_symmetric is symmetric
        assert qc.ct_is_moe is False
        assert qc.get_quant_method('model.layers.0.mlp.down_proj', module_kind='linear') == 'awq'
        assert qc.load_normalize() is True
        cfg = SimpleNamespace(hf_config=SimpleNamespace(quantization_config=qcfg, torch_dtype='bfloat16'),
                              dtype=torch.bfloat16)
        assert _update_torch_dtype(cfg, 'auto').dtype == torch.float16

        for moe_hf in (
            SimpleNamespace(text_config=SimpleNamespace(num_experts=64), quantization_config=qcfg,
                            torch_dtype='bfloat16'),
            SimpleNamespace(thinker_config={'text_config': {'n_routed_experts': 32}}, quantization_config=qcfg,
                            torch_dtype='bfloat16'),
        ):
            if symmetric:
                qc_moe = QuantizationConfig.from_config(moe_hf)
                assert qc_moe.ct_is_moe is True
                assert qc_moe.get_quant_method('model.layers.0.mlp.experts', module_kind='moe') == 'compressed-tensors'
                assert qc_moe.load_normalize() is False
                assert _update_torch_dtype(SimpleNamespace(hf_config=moe_hf, dtype=torch.bfloat16),
                                           'auto').dtype == torch.bfloat16
            else:
                with pytest.raises(ValueError, match='group-32 MoE'):
                    QuantizationConfig.from_config(moe_hf)


class TestLoadNormalize:

    def test_float_lanes_keep_raw_suffixes(self):
        assert _from(_NVFP4_CONFIG).load_normalize() is False
        assert _from(_FP8_PER_CHANNEL_CONFIG).load_normalize() is False
        assert _from(_PACK_QUANTIZED_CONFIG).load_normalize() is True


class TestGptqConfigValidation:

    @pytest.mark.parametrize('bad_group_size', [-1, 0, None, True, False, '128'])
    def test_rejects_non_positive_group_size(self, bad_group_size):
        with pytest.raises(ValueError, match='group_size'):
            _from({'quant_method': 'gptq', 'bits': 4, 'group_size': bad_group_size})

    def test_accepts_positive_or_default_group_size_and_null_modules_to_not_convert(self):
        assert _from({'quant_method': 'gptq', 'bits': 4}).group_size == 128
        assert _from({'quant_method': 'gptq', 'bits': 4, 'group_size': 32}).group_size == 32
        qc = _from({'quant_method': 'gptq', 'bits': 4, 'group_size': 128, 'modules_to_not_convert': None})
        assert qc.ignored_layers == []


class TestUpdateTorchDtype:

    def _pin_bf16(self, monkeypatch, supported: bool):
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: supported)
        monkeypatch.setattr(pytorch_config, 'is_bf16_supported', lambda device_type='auto': supported)

    def test_ct_fp16_force_skips_non_pack_quantized(self, monkeypatch):
        self._pin_bf16(monkeypatch, True)
        for qcfg in (
            {
                'quant_method': 'compressed-tensors',
                'format': 'float-quantized',
                'config_groups': {'group_0': {'weights': {'group_size': 128}}},
            },
            {
                'quant_method': 'compressed-tensors',
                'config_groups': {'group_0': {'format': 'float-quantized', 'weights': {'group_size': 128}}},
            },
        ):
            cfg = SimpleNamespace(hf_config=SimpleNamespace(quantization_config=qcfg, torch_dtype='bfloat16'),
                                  dtype=torch.bfloat16)
            assert _update_torch_dtype(cfg, 'auto').dtype == torch.bfloat16

        pack_cfg = {
            'quant_method': 'compressed-tensors',
            'format': 'pack-quantized',
            'config_groups': {'group_0': {'weights': {'group_size': 128}}},
        }
        cfg = SimpleNamespace(hf_config=SimpleNamespace(quantization_config=pack_cfg, torch_dtype='bfloat16'),
                              dtype=torch.bfloat16)
        assert _update_torch_dtype(cfg, 'auto').dtype == torch.float16

    def test_auto_dtype_defaults_to_fp16_except_mxfp4(self, monkeypatch):
        self._pin_bf16(monkeypatch, True)
        plain = SimpleNamespace(hf_config=SimpleNamespace(), dtype=None)
        assert _update_torch_dtype(plain, 'auto').dtype == torch.float16

        fp8 = SimpleNamespace(hf_config=SimpleNamespace(quantization_config={'quant_method': 'fp8'}), dtype=None)
        assert _update_torch_dtype(fp8, 'auto').dtype == torch.float16

        mxfp4 = SimpleNamespace(hf_config=SimpleNamespace(quantization_config={'quant_method': 'mxfp4'}), dtype=None)
        assert _update_torch_dtype(mxfp4, 'auto').dtype == torch.bfloat16

        mxfp4_explicit = SimpleNamespace(
            hf_config=SimpleNamespace(quantization_config={'quant_method': 'mxfp4'}), dtype=None)
        assert _update_torch_dtype(mxfp4_explicit, 'float16').dtype == torch.float16

        self._pin_bf16(monkeypatch, False)
        mxfp4_no_bf16 = SimpleNamespace(
            hf_config=SimpleNamespace(quantization_config={'quant_method': 'mxfp4'}), dtype=None)
        assert _update_torch_dtype(mxfp4_no_bf16, 'auto').dtype == torch.float16
