# Copyright (c) OpenMMLab. All rights reserved.
"""Carry V4.1 patch grids and image-span type IDs into the engine."""

from typing import Any

import torch

from lmdeploy.pytorch.engine.input_process import BaseModelInputProcessor, PreprocessInputResult
from lmdeploy.pytorch.multimodal.data_type import MultiModalData
from lmdeploy.vl.constants import Modality


class V41InputProcessor(BaseModelInputProcessor):

    def __init__(self, image_token_id: int, dtype: torch.dtype):
        self.image_token_id = image_token_id
        self.dtype = dtype

    def preprocess_input(self, input_ids: list[int],
                         input_multimodals: list[dict[str, Any]] | None = None,
                         **kwargs) -> PreprocessInputResult:
        if not input_multimodals:
            return PreprocessInputResult(input_ids=input_ids, input_multimodals=None)
        images = []
        for item in input_multimodals:
            if item['modality'] != Modality.IMAGE:
                raise ValueError('V4.1 input processor accepts images only.')
            start = int(item['offset'])
            types = item['image_token_types'].long()
            end = start + types.numel()
            if start < 0 or end > len(input_ids) or any(t != self.image_token_id for t in input_ids[start:end]):
                raise ValueError('V4.1 image span is inconsistent with expanded token IDs.')
            images.append(MultiModalData(
                modality=Modality.IMAGE, data=item['pixel_values'].to(self.dtype),
                start=start, end=end,
                meta={'n_vit_h': int(item['n_vit_h']), 'n_vit_w': int(item['n_vit_w']),
                      'image_token_types': types, 'image_token_id': self.image_token_id}))
        return PreprocessInputResult(input_ids=input_ids,
                                     input_multimodals=dict(mm_data=images))
