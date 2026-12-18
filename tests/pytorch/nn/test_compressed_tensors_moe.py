# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.config import DistConfig
from lmdeploy.pytorch.distributed import DistContext, get_dist_manager
from lmdeploy.pytorch.nn.moe.compressed_tensors import CompressedTensorsMoEWeights


def _make_weights():
    dist_ctx = DistContext.build(rank=0, dist_config=DistConfig())
    with get_dist_manager().context(dist_ctx):
        return CompressedTensorsMoEWeights(num_experts=1,
                                           hidden_dim=64,
                                           ffn_dim=64,
                                           weight_type='down',
                                           num_bits=4,
                                           group_size=32,
                                           device=torch.device('cpu'))


def _load(weights, parts=('weight_packed', 'weight_scale', 'weight_shape')):
    tensors = {
        'weight_packed': torch.zeros((64, 8), dtype=torch.int32),
        'weight_scale': torch.ones((64, 2), dtype=torch.bfloat16),
        'weight_shape': torch.tensor([64, 64], dtype=torch.int32),
    }
    for part in parts:
        param = getattr(weights, part)
        param.weight_loader(param, tensors[part], 0, 'down')


def test_online_update_after_initial_load():
    weights = _make_weights()
    _load(weights)
    weights.validate_complete()

    # full and partial online updates
    _load(weights)
    weights.validate_complete()
    _load(weights, parts=('weight_scale', ))
    weights.validate_complete()

    # duplicates within one pass are still rejected
    _load(weights, parts=('weight_scale', ))
    with pytest.raises(RuntimeError, match='Duplicate'):
        _load(weights, parts=('weight_scale', ))


def test_initial_load_must_be_complete():
    weights = _make_weights()
    _load(weights, parts=('weight_packed', 'weight_scale'))
    with pytest.raises(RuntimeError, match='Incomplete'):
        weights.validate_complete()
