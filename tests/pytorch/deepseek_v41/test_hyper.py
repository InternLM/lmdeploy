# Copyright (c) OpenMMLab. All rights reserved.
"""V4.1 hyper-connection coefficients and residual routing."""

import torch

from lmdeploy.pytorch.models.deepseek_v41.hyper import V41HyperConnection, identity_pre, split_sinkhorn


def test_sinkhorn_coefficients_have_official_shapes_and_mass():
    mix = torch.zeros(2, 3, 24)
    pre, post, comb = split_sinkhorn(mix, torch.ones(3), torch.zeros(24),
                                    hc_mult=4, iterations=20, eps=1e-6)
    assert pre.shape == post.shape == (2, 3, 4)
    assert comb.shape == (2, 3, 4, 4)
    torch.testing.assert_close(comb.sum(-1), torch.ones(2, 3, 4), atol=1e-5, rtol=0)
    torch.testing.assert_close(comb.sum(-2), torch.ones(2, 3, 4), atol=1e-5, rtol=0)


def test_initial_one_hot_and_post_mixing():
    x = torch.arange(8).float().reshape(1, 1, 2, 4)
    first = identity_pre(x, 2)
    torch.testing.assert_close(V41HyperConnection.pre(x, first), x[:, :, 0])
    comb = torch.eye(2).reshape(1, 1, 2, 2)
    out = V41HyperConnection.post(torch.zeros(1, 1, 4), x,
                                  torch.ones(1, 1, 2), comb)
    torch.testing.assert_close(out, x)
