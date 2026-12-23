from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends.cuda.batch_invariant import validate_batch_invariant_quantization
from lmdeploy.pytorch.config import QuantizationConfig, _patch_quantization_config


@pytest.mark.parametrize('scope', [None, 'moe_only'])
def test_synthesized_fp8_dynamic_recipe_supports_glm_bi(scope):
    hf = SimpleNamespace(model_type='glm5_next')
    _patch_quantization_config(hf, 'fp8')
    if scope is not None:
        hf.quantization_config['fp8_quant_scope'] = scope
    quant = QuantizationConfig.from_config(hf)
    assert quant.activation_scheme == 'dynamic'
    assert quant.get_quant_method(module_kind='moe') == 'fp8'
    assert quant.get_quant_method(module_kind='linear') == (None if scope else 'fp8')
    validate_batch_invariant_quantization(SimpleNamespace(hf_config=hf, dtype=torch.bfloat16,
                                                         quant_config=quant), ep_size=8)


def test_synthesized_fp8_does_not_override_prequantized_recipe():
    original = dict(quant_method='fp8', activation_scheme='static')
    hf = SimpleNamespace(quantization_config=original)
    _patch_quantization_config(hf, 'fp8')
    assert hf.quantization_config is original
    assert original == dict(quant_method='fp8', activation_scheme='static')
