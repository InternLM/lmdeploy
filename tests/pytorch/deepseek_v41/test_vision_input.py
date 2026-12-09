# Copyright (c) OpenMMLab. All rights reserved.
"""Image resizing and span layout for official V4.1 vision configuration."""

from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from lmdeploy.pytorch.models.deepseek_v41.vision_input import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    num_image_tokens,
    plan_image_grid,
    prepare_image,
)


@pytest.mark.parametrize('size', [(512, 512), (1024, 320), (48, 1024)])
def test_image_grid_matches_patch_and_token_counts(size):
    config = SimpleNamespace(patch_size=14,
                             downsample_ratio=3,
                             max_image_tokens=1024,
                             min_pixels=295936,
                             max_wh_ratio=None)
    patches, h, w, types = prepare_image(Image.new('RGB', size, (50, 100, 150)), config)
    assert patches.shape == (h * w, 3, 14, 14)
    assert patches.dtype == torch.bfloat16
    assert types[0] == IMAGE_START
    assert types[-1] == IMAGE_END
    assert int((types == IMAGE).sum()) == ((h + 2) // 3) * ((w + 2) // 3)
    assert int((types == IMAGE_NEW_LINE).sum()) == (h + 2) // 3
    assert types.numel() == num_image_tokens((h + 2) // 3, (w + 2) // 3)
    assert types.numel() <= config.max_image_tokens


def test_invalid_image_size_fails():
    config = SimpleNamespace(patch_size=14,
                             downsample_ratio=3,
                             max_image_tokens=1024,
                             min_pixels=295936,
                             max_wh_ratio=None)
    with pytest.raises(ValueError, match='positive'):
        plan_image_grid(0, 10, config)
