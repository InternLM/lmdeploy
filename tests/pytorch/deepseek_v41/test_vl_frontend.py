# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 image placeholder expansion contracts."""

from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from lmdeploy.vl.model.deepseek_v41 import DeepseekV41VisionModel


def _frontend():
    frontend = object.__new__(DeepseekV41VisionModel)
    frontend.image_token_id = 42
    frontend.mm_feature_dtype = torch.float32
    frontend.hf_config = SimpleNamespace(vision_config=dict(patch_size=2,
                                                           downsample_ratio=3,
                                                           max_image_tokens=100,
                                                           min_pixels=36,
                                                           max_wh_ratio=None))
    return frontend


def test_expands_adjacent_images_into_distinct_spans():
    frontend = _frontend()
    image = Image.new('RGB', (8, 8), (20, 50, 80))
    messages = [{'role': 'user', 'content': [dict(type='image', data=image),
                                             dict(type='image', data=image)]}]
    result = frontend.preprocess(messages, [3, 42, 42, 4])
    first, second = result['multimodal']
    assert first['offset'] == 1
    assert first['offset'] + first['image_tokens'] == second['offset']
    assert second['offset'] + second['image_tokens'] == len(result['input_ids']) - 1
    assert all(token == 42 for token in result['input_ids'][1:-1])
    assert first['pixel_values'].shape == (first['n_vit_h'] * first['n_vit_w'], 3, 2, 2)
    assert first['image_token_types'].numel() == first['image_tokens']


def test_image_count_must_match_placeholders():
    with pytest.raises(ValueError, match='placeholders'):
        _frontend().preprocess([], [3, 42, 4])
