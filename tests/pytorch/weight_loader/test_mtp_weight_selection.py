# Copyright (c) OpenMMLab. All rights reserved.
"""Bundled MTP checkpoint tensor selection tests."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from lmdeploy.pytorch.models.deepseek_mtp import DeepseekMTPModel
from lmdeploy.pytorch.models.deepseek_v32_mtp import DeepseekV32MTPModel
from lmdeploy.pytorch.models.glm4_moe_mtp import Glm4MoeMTPModel
from lmdeploy.pytorch.models.glm_moe_dsa_mtp import GlmMoeDsaMTPModel
from lmdeploy.pytorch.models.hy3_mtp import HYV3MTP
from lmdeploy.pytorch.models.qwen3_5_mtp import Qwen3_5MTPModel
from lmdeploy.pytorch.weight_loader.model_weight_loader import ModelWeightLoader
from lmdeploy.utils import get_runai_s3_endpoint


@pytest.mark.parametrize('model_cls',
                         [DeepseekMTPModel, DeepseekV32MTPModel, Glm4MoeMTPModel, GlmMoeDsaMTPModel])
def test_nextn_mtp_selects_only_draft_layers(model_cls):
    model = object.__new__(model_cls)
    object.__setattr__(model, 'config', SimpleNamespace(num_hidden_layers=3, num_nextn_predict_layers=1))
    assert model.is_unused_checkpoint_weight('model.layers.0.mlp.weight')
    assert not model.is_unused_checkpoint_weight('model.layers.3.mtp_block.weight')
    assert model.is_unused_checkpoint_weight('model.layers.30.mlp.weight')


def test_qwen35_mtp_selects_only_mtp_prefix():
    model = object.__new__(Qwen3_5MTPModel)
    assert model.is_unused_checkpoint_weight('model.layers.0.mlp.weight')
    assert not model.is_unused_checkpoint_weight('mtp.layers.0.mlp.weight')


def test_hy3_mtp_skips_shared_and_target_weights():
    model = object.__new__(HYV3MTP)
    object.__setattr__(model, 'config', SimpleNamespace(num_hidden_layers=3, num_nextn_predict_layers=1))
    assert model.is_unused_checkpoint_weight('model.layers.0.mlp.weight')
    assert model.is_unused_checkpoint_weight('model.layers.3.embed_tokens.weight')
    assert not model.is_unused_checkpoint_weight('model.layers.3.mlp.weight')


def test_runai_streamer_receives_only_mtp_tensors(tmp_path):
    model_uri = 's3://test-bucket/model'
    source = {'model_uri': model_uri, 's3_endpoint': get_runai_s3_endpoint()}
    (tmp_path / '.lmdeploy_runai_source.json').write_text(json.dumps(source))
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({
        'weight_map': {
            'model.layers.0.mlp.weight': 'target.safetensors',
            'model.layers.3.mlp.weight': 'draft.safetensors',
        }
    }))
    selected = {}

    class FakeStreamer:
        total_size = 4

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def stream_files(self, paths, **kwargs):
            selected['paths'] = paths
            selected['tensor_names'] = kwargs['tensor_names']

        def get_tensors(self):
            yield 'model.layers.3.mlp.weight', torch.ones(1)

    class Draft(torch.nn.Module):
        is_unused_checkpoint_weight = DeepseekMTPModel.is_unused_checkpoint_weight

        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=3, num_nextn_predict_layers=1)
            self.loaded = []

        def load_weights(self, weights):
            self.loaded.extend(name for name, _ in weights)

    fake_runai = SimpleNamespace(
        list_safetensors=lambda _: [f'{model_uri}/target.safetensors', f'{model_uri}/draft.safetensors'],
        SafetensorsStreamer=FakeStreamer,
    )
    with patch.dict('sys.modules', {'runai_model_streamer': fake_runai}):
        model = Draft()
        ModelWeightLoader(str(tmp_path)).load_model_weights(model)

    assert selected['paths'] == [f'{model_uri}/draft.safetensors']
    assert selected['tensor_names'] == ['model.layers.3.mlp.weight']
    assert model.loaded == ['model.layers.3.mlp.weight']
