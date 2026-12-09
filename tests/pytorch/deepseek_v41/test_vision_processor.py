# Copyright (c) OpenMMLab. All rights reserved.
"""Image spans remain aligned with their expanded model tokens."""

import pytest
import torch

from lmdeploy.pytorch.models.deepseek_v41.vision_processor import V41InputProcessor
from lmdeploy.vl.constants import Modality


def test_image_patch_metadata_reaches_multimodal_engine():
    processor = V41InputProcessor(42, torch.bfloat16)
    item = dict(modality=Modality.IMAGE, offset=1, image_token_types=torch.tensor([0, 1, 3]),
                pixel_values=torch.ones(1, 3, 2, 2), n_vit_h=1, n_vit_w=1)
    result = processor.preprocess_input([7, 42, 42, 42, 8], [item])
    image = result.input_multimodals['mm_data'][0]
    assert (image.start, image.end) == (1, 4)
    assert image.data.dtype == torch.bfloat16
    assert image.meta['image_token_types'].tolist() == [0, 1, 3]
    with pytest.raises(ValueError, match='inconsistent'):
        processor.preprocess_input([7, 42, 8], [item])
