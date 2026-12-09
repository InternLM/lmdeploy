# Copyright (c) OpenMMLab. All rights reserved.
"""Model-owned bounded checkpoint streaming integration."""

import json

import torch
from safetensors.torch import save_file

from lmdeploy.pytorch.weight_loader.model_weight_loader import ModelWeightLoader


def test_model_stream_hook_skips_already_loaded_tensors(tmp_path):
    save_file({'table': torch.ones(2, 2), 'small': torch.arange(3).float()},
              str(tmp_path / 'model-00001-of-00001.safetensors'))
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({
        'weight_map': {'table': 'model-00001-of-00001.safetensors',
                       'small': 'model-00001-of-00001.safetensors'}}))

    class Model(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.loaded = []

        def load_streamed_checkpoint_weights(self, path, weight_map):
            assert path == str(tmp_path)
            assert 'table' in weight_map
            self.loaded.append('streamed:table')
            return {'table'}

        def load_weights(self, weights):
            self.loaded.extend(name for name, _ in weights)

    model = Model()
    ModelWeightLoader(str(tmp_path)).load_model_weights(model)
    assert model.loaded == ['streamed:table', 'small']
