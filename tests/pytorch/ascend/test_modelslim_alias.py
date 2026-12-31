# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest

from lmdeploy.pytorch.backends.ascend.modelslim import is_modelslim_config, map_modelslim_param_name


@pytest.mark.parametrize('method,desc,expected', [
    ('modelslim', {}, True),
    ('smooth_quant', {}, False),
    ('smooth_quant', {'model.w.weight': 'W8A8_DYNAMIC'}, True),
    ('other', {'model.w.weight': 'FLOAT'}, False),
])
def test_modelslim_alias(method, desc, expected):
    config = SimpleNamespace(quantization_config=dict(quant_method=method, quant_description=desc))
    assert is_modelslim_config(config) is expected
    name = 'model.w.weight_offset'
    assert map_modelslim_param_name(config, name, {}) == (None if expected else name)


@pytest.mark.parametrize('nested', [False, True])
def test_embedded_smooth_quant_build_and_load(nested):
    import torch

    from lmdeploy.pytorch.backends.ascend.model_config import load_modelslim_config
    from lmdeploy.pytorch.config import QuantizationConfig
    from lmdeploy.pytorch.models.glm5_next import Glm5NextForConditionalGeneration

    prefix = 'model.layers.0.mlp.'
    desc = {prefix + 'gate_proj.weight': 'FLOAT', prefix + 'down_proj.weight': 'W8A8_DYNAMIC'}
    quant = dict(quant_method='smooth_quant', quant_description=desc, quant_dtype='int8')
    hf = SimpleNamespace(text_config=SimpleNamespace())
    (hf.text_config if nested else hf).quantization_config = quant
    load_modelslim_config(hf, None)
    cfg = QuantizationConfig.from_config(hf)
    assert cfg.get_quant_method(prefix + 'gate_proj') is None
    assert cfg.get_quant_method(prefix + 'down_proj') == 'smooth_quant'

    model = Glm5NextForConditionalGeneration.__new__(Glm5NextForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=1, n_routed_experts=0, linear_layer_ids=[],
                                   tie_word_embeddings=False)
    model.quantization_config = hf.quantization_config
    scale = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
    model.named_parameters = lambda: [(prefix + 'down_proj.scale', scale)]
    model.load_weights([(prefix + 'down_proj.weight_scale', torch.arange(4.)),
                        (prefix + 'down_proj.weight_offset', torch.zeros(4))])
    torch.testing.assert_close(scale, torch.arange(4.))


def test_plain_smooth_quant_is_unchanged(tmp_path):
    from lmdeploy.pytorch.backends.ascend.model_config import load_modelslim_config

    hf = SimpleNamespace(quantization_config=dict(quant_method='smooth_quant'))
    load_modelslim_config(hf, tmp_path)
    assert hf.quantization_config == {'quant_method': 'smooth_quant'}
