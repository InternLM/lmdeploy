# Copyright (c) OpenMMLab. All rights reserved.
"""V4.1 interleaved complex RoPE and inverse rotation."""

import torch

from lmdeploy.pytorch.models.deepseek_v41.rotary import apply_v41_rotary


def test_rotary_inverse_and_unrotated_prefix():
    x = torch.randn(3, 2, 8)
    angles = torch.randn(3, 2)
    cos, sin = angles.cos(), angles.sin()
    rotated = apply_v41_rotary(x, cos, sin, rope_dim=4)
    restored = apply_v41_rotary(rotated, cos, sin, rope_dim=4, inverse=True)
    torch.testing.assert_close(rotated[..., :4], x[..., :4])
    torch.testing.assert_close(restored, x)
