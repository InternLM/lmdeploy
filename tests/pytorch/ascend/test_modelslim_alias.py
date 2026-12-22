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
