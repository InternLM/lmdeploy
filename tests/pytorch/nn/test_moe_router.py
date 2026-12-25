# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

from lmdeploy.pytorch.backends.default.moe import DefaultSoftmaxTopKImpl
from lmdeploy.pytorch.models.deepseek_v2 import MoEGate


def test_zero_router_groups():
    config = SimpleNamespace(num_experts_per_tok=4,
                             n_routed_experts=8,
                             hidden_size=16,
                             routed_scaling_factor=1.0,
                             scoring_func='softmax',
                             topk_method='greedy',
                             n_group=1,
                             topk_group=1,
                             norm_topk_prob=True,
                             router_n_groups=0)
    assert MoEGate(config).router_n_groups == 0
    assert DefaultSoftmaxTopKImpl(top_k=4, n_groups=0).n_groups == 0
