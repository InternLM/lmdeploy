# Copyright (c) OpenMMLab. All rights reserved.
"""Official V4.1 FP8 scale geometry must use 32x32 blocks."""

from types import SimpleNamespace

import pytest

from lmdeploy.pytorch.nn.linear import _blocked_fp8_block_size
from lmdeploy.pytorch.nn.linear.blocked_fp8 import BlockedF8Linear, MergedBlockedF8Linear


def test_fp8_32_scale_geometry_for_single_and_merged_projections():
    linear = BlockedF8Linear(128, 64, False, block_size=32, device='meta')
    merged = MergedBlockedF8Linear(128, [64, 64], False,
                                   block_size=32, device='meta')
    assert linear.weight_scale_inv.shape == (2, 4)
    assert merged.weight_scale_inv.shape == (4, 4)
    assert merged.scale_split_section == [2, 2]


def test_quant_config_block_geometry_validation():
    assert _blocked_fp8_block_size(SimpleNamespace(weight_block_size=[32, 32])) == 32
    assert _blocked_fp8_block_size(SimpleNamespace(weight_block_size=None)) == 128
    with pytest.raises(ValueError, match='square'):
        _blocked_fp8_block_size(SimpleNamespace(weight_block_size=[32, 128]))
