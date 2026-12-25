# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends.default.moe import DefaultSoftmaxTopKImpl
from lmdeploy.pytorch.models.deepseek_v2 import MoEGate


@pytest.mark.parametrize('n_groups', [0, -1, -2])
def test_default_softmax_topk_non_positive_n_groups(n_groups):
    impl = DefaultSoftmaxTopKImpl(top_k=3, n_groups=n_groups)
    logits = torch.tensor([[1.0, 4.0, 2.0, 3.0, 0.5]])
    weights, ids = impl.forward(logits)
    assert weights.shape == (1, 3)
    assert ids.tolist() == [[1, 3, 2]]


def test_default_softmax_topk_rejects_indivisible_positive_n_groups():
    with pytest.raises(AssertionError, match='3 cannot be divided by 2'):
        DefaultSoftmaxTopKImpl(top_k=3, n_groups=2)


@pytest.mark.parametrize('router_n_groups', [0, -1, -2])
def test_moe_gate_non_positive_router_n_groups(router_n_groups):
    config = SimpleNamespace(
        num_experts_per_tok=3,
        n_routed_experts=8,
        routed_scaling_factor=1.0,
        scoring_func='softmax',
        topk_method='greedy',
        n_group=1,
        topk_group=1,
        norm_topk_prob=False,
        router_n_groups=router_n_groups,
        hidden_size=4,
    )
    gate = MoEGate(config, dtype=torch.float32, device='cpu')
    assert gate.router_n_groups == router_n_groups


def test_moe_gate_rejects_indivisible_positive_router_n_groups():
    config = SimpleNamespace(
        num_experts_per_tok=3,
        n_routed_experts=8,
        routed_scaling_factor=1.0,
        scoring_func='softmax',
        topk_method='greedy',
        n_group=1,
        topk_group=1,
        norm_topk_prob=False,
        router_n_groups=2,
        hidden_size=4,
    )
    with pytest.raises(AssertionError, match='3 cannot be divided by 2'):
        MoEGate(config, dtype=torch.float32, device='cpu')
