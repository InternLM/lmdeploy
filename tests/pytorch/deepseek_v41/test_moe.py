# Copyright (c) OpenMMLab. All rights reserved.
"""VL router changes selection, not score-derived mixture weight."""

import torch

from lmdeploy.pytorch.models.deepseek_v41.moe import V41Gate


def test_image_tokens_use_vl_expert_bias():
    gate = V41Gate(2, 3, 2, 'sqrtsoftplus', 1.5, device='cpu')
    with torch.no_grad():
        gate.weight.zero_()
        gate.bias.copy_(torch.tensor([3., 2., 0.]))
        gate.bias_vl.copy_(torch.tensor([0., 2., 3.]))
    weights, experts = gate(torch.zeros(2, 2), torch.tensor([False, True]))
    assert experts.tolist() == [[0, 1], [2, 1]]
    torch.testing.assert_close(weights, torch.full((2, 2), .75))
