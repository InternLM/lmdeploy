# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 image tower shape and checkpoint contracts."""

from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.models.deepseek_v41.vision import Aligner, ViT, build_vision_args


def _config():
    return SimpleNamespace(
        vision_config=SimpleNamespace(patch_size=2,
                                      hidden_size=16,
                                      num_attention_heads=2,
                                      num_hidden_layers=2,
                                      intermediate_size=12,
                                      rope_theta=10000,
                                      downsample_ratio=3),
        text_config=SimpleNamespace(hidden_size=24),
    )


def test_vision_tower_and_aligner_checkpoint_shapes():
    args = build_vision_args(_config())
    vit = ViT(args, dtype=torch.float32)
    aligner = Aligner(args, dtype=torch.float32)
    patches = torch.randn(12, 3, 2, 2)
    with torch.no_grad():
        image = vit(patches, 3, 4)
        aligned = aligner(image, 3, 4)
    assert image.shape == (12, 16)
    assert aligned.shape == (2, 24)
    assert vit.state_dict()['patch_embed.proj.weight'].shape == (16, 12)
    assert vit.state_dict()['blocks.0.attn.wqkv.weight'].shape == (48, 16)
    assert aligner.state_dict()['w1.weight'].shape == (24, 16 * 9)


def test_vision_grid_mismatch_fails():
    args = build_vision_args(_config())
    with pytest.raises(ValueError, match='patch count'):
        ViT(args)(torch.zeros(12, 3, 2, 2), 2, 5)


def test_vision_builder_accepts_hf_nested_dicts():
    config = _config()
    args = build_vision_args({
        'vision_config': vars(config.vision_config),
        'text_config': vars(config.text_config),
    })
    assert args.vision_dim == 16
    assert args.dim == 24
