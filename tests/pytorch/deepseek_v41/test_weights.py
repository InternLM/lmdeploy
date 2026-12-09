# Copyright (c) OpenMMLab. All rights reserved.
"""V4.1 FP8 grouped output projection checkpoint layout."""

import pytest
import torch

from lmdeploy.pytorch.models.deepseek_v41.weights import dequantize_wo_a_shard


def test_dequantizes_32x32_scales_after_group_sharding():
    weight = torch.ones(64, 64, dtype=torch.float8_e4m3fn)
    scale = torch.tensor([[2., 4.], [8., 16.]], dtype=torch.float32)
    result = dequantize_wo_a_shard(weight, scale, groups=2, tp_size=2, tp_rank=1)
    assert result.shape == (1, 64, 32)
    assert torch.all(result[0, :32] == 8)
    assert torch.all(result[0, 32:] == 16)


def test_rejects_v4_scale_shape():
    with pytest.raises(ValueError, match='32x32'):
        dequantize_wo_a_shard(torch.ones(64, 64), torch.ones(1, 1), groups=2)
