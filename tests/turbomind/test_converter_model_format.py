# Copyright (c) OpenMMLab. All rights reserved.
"""Model-format request reconciliation for compressed-tensors checkpoints."""

import pytest

from lmdeploy import turbomind

if not turbomind.is_available():
    pytest.skip('TurboMind is not built', allow_module_level=True)

from lmdeploy.turbomind.converter import _validate_model_format_request  # noqa: E402


def test_fp8_alias_accepts_only_float_quantized_compressed_tensors():
    _validate_model_format_request('fp8', 'compressed-tensors', 'float-quantized')

    for ct_format in ('pack-quantized', 'nvfp4-pack-quantized'):
        with pytest.raises(ValueError, match='mismatched quant method'):
            _validate_model_format_request('fp8', 'compressed-tensors', ct_format)


def test_direct_model_format_request_still_matches_quant_method():
    _validate_model_format_request('compressed-tensors', 'compressed-tensors', 'pack-quantized')
    _validate_model_format_request(None, 'compressed-tensors', 'nvfp4-pack-quantized')


def test_tm_config_rejects_static_ct_activation_scales(monkeypatch):
    from types import SimpleNamespace

    from lmdeploy.messages import TurbomindEngineConfig
    from lmdeploy.turbomind import converter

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
