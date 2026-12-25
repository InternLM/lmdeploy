# Copyright (c) OpenMMLab. All rights reserved.
"""Model-format request reconciliation for compressed-tensors checkpoints."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lmdeploy import turbomind
from lmdeploy.messages import TurbomindEngineConfig

if not turbomind.is_available():
    pytest.skip('TurboMind is not built', allow_module_level=True)

from lmdeploy.turbomind import converter  # noqa: E402
from lmdeploy.turbomind.converter import _validate_model_format_request  # noqa: E402


def test_fp8_alias_accepts_only_float_quantized_compressed_tensors():
    _validate_model_format_request('fp8', 'compressed-tensors', 'float-quantized')

    for ct_format in ('pack-quantized', 'nvfp4-pack-quantized'):
        with pytest.raises(ValueError, match='mismatched quant method'):
            _validate_model_format_request('fp8', 'compressed-tensors', ct_format)


def test_direct_model_format_request_still_matches_quant_method():
    _validate_model_format_request('compressed-tensors', 'compressed-tensors', 'pack-quantized')
    _validate_model_format_request(None, 'compressed-tensors', 'nvfp4-pack-quantized')


@pytest.mark.parametrize('ct_format, weights, expected_size, block_out', [
    ('float-quantized', dict(num_bits=8, type='float', strategy='channel'), 128, 1),
    ('float-quantized', dict(num_bits=8, type='float', strategy='block', block_structure=[128, 128]), 128, 128),
    ('pack-quantized', dict(num_bits=4, type='int', strategy='group', group_size=128), 128, None),
    ('pack-quantized', dict(num_bits=4, type='int', strategy='group', group_size=32), 32, None),
    ('nvfp4-pack-quantized', dict(num_bits=4, type='float', strategy='tensor_group', group_size=16), 16, None),
])
def test_tm_config_resolves_group_before_cli_check(monkeypatch, ct_format, weights, expected_size, block_out):
    group = dict(format=ct_format, targets=['Linear'], weights=dict(weights, dynamic=False, symmetric=True))
    quant_config = {
        'quant_method': 'compressed-tensors',
        'quantization_status': 'compressed',
        'config_groups': {'config_group_0': group},
    }
    hf_config = SimpleNamespace(to_dict=lambda: {'quantization_config': quant_config})
    monkeypatch.setattr(converter, 'get_model_arch', lambda *args, **kwargs: ('Stub', hf_config))
    monkeypatch.delenv('LMDEPLOY_TM_KERNELS', raising=False)
    build = Mock(side_effect=StopIteration)
    monkeypatch.setattr(converter, '_build_quantized_formats', build)
    engine = TurbomindEngineConfig(model_format='fp8' if block_out else None)
    with pytest.raises(StopIteration):
        converter.get_tm_config('unused', engine, group_size=expected_size)
    expected_format = 'nvfp4' if ct_format == 'nvfp4-pack-quantized' else 'compressed-tensors'
    build.assert_called_once_with(expected_format, expected_size, fp8_block_out=block_out)

    with pytest.raises(ValueError, match='mismatched quant group size'):
        converter.get_tm_config('unused', TurbomindEngineConfig(), group_size=64)


def test_tm_config_rejects_static_ct_activation_scales(monkeypatch):
    quant_config = {
        'quant_method': 'compressed-tensors',
        'format': 'float-quantized',
        'quantization_status': 'compressed',
        'config_groups': {
            'group_0': {
                'targets': ['Linear'],
                'weights': {
                    'num_bits': 8,
                    'type': 'float',
                    'strategy': 'channel',
                    'group_size': None,
                    'dynamic': False,
                    'symmetric': True,
                },
                'input_activations': {
                    'num_bits': 8,
                    'type': 'float',
                    'strategy': 'tensor',
                    'dynamic': False,
                    'symmetric': True,
                },
                'output_activations': None,
            }
        },
    }
    hf_config = SimpleNamespace(to_dict=lambda: {'quantization_config': quant_config})
    monkeypatch.setattr(converter, 'get_model_arch', lambda *_args, **_kwargs: ('Stub', hf_config))

    with pytest.raises(ValueError, match='static per-tensor W8A8 input scales'):
        converter.get_tm_config('unused', TurbomindEngineConfig(model_format='fp8'))
