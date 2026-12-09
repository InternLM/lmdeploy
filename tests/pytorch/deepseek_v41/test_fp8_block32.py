# Copyright (c) OpenMMLab. All rights reserved.
"""Official V4.1 FP8 scale geometry must use 32x32 blocks."""

from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.config import QuantizationConfig
from lmdeploy.pytorch.model_inputs import BuildModelContext
from lmdeploy.pytorch.models.patch import build_model_context
from lmdeploy.pytorch.nn.linear import _blocked_fp8_block_size, build_colwise_linear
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


def test_existing_128_block_fp8_projection_keeps_scale_geometry():
    quant = QuantizationConfig(quant_method='fp8', quant_dtype=torch.float8_e4m3fn,
                               weight_block_size=(128, 128), activation_scheme='dynamic')
    with build_model_context(BuildModelContext(quant_config=quant)):
        linear = build_colwise_linear(256, 128, False, dtype=torch.bfloat16,
                                      device='meta', quant_config={'quant_method': 'fp8'},
                                      prefix='model.layers.0.self_attn.q_proj')
    assert isinstance(linear, BlockedF8Linear)
    assert linear.block_size == 128
    assert linear.weight_scale_inv.shape == (1, 2)


def test_unsupported_fp8_block_is_rejected_before_mismatched_weight_load():
    with pytest.raises(ValueError, match='supported square blocks'):
        _blocked_fp8_block_size(SimpleNamespace(weight_block_size=(256, 256)))
