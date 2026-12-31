# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest

from lmdeploy.pytorch.config import QuantizationConfig


@pytest.mark.parametrize('weight_block_size', [None, [128, 128], (128, 128)])
def test_fp8_quantization_config_accepts_supported_weight_block_size(weight_block_size):
    hf_cfg = SimpleNamespace(quantization_config={
        'quant_method': 'fp8',
        'weight_block_size': weight_block_size,
    })
    cfg = QuantizationConfig.from_config(hf_cfg)
    assert cfg.weight_block_size == weight_block_size

    direct = QuantizationConfig(quant_method='fp8', weight_block_size=weight_block_size)
    assert direct.weight_block_size == weight_block_size


@pytest.mark.parametrize(
    'weight_block_size',
    [
        [64, 64],
        [96, 96],
        [128, 64],
        [64, 128],
        [256, 256],
        [128],
        128,
        '128,128',
        [True, 128],
        [128, False],
        [128.0, 128.0],
    ],
)
def test_fp8_quantization_config_rejects_unsupported_weight_block_size(weight_block_size):
    hf_cfg = SimpleNamespace(quantization_config={
        'quant_method': 'fp8',
        'weight_block_size': weight_block_size,
    })
    with pytest.raises(ValueError, match='Unsupported fp8 weight_block_size'):
        QuantizationConfig.from_config(hf_cfg)

    with pytest.raises(ValueError, match='Unsupported fp8 weight_block_size'):
        QuantizationConfig(quant_method='fp8', weight_block_size=weight_block_size)


def test_non_fp8_quantization_config_ignores_fp8_weight_block_size_constraint():
    cfg = QuantizationConfig(quant_method='awq', weight_block_size=[64, 64])
    assert cfg.weight_block_size == [64, 64]
