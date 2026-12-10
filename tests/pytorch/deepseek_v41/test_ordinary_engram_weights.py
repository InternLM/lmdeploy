# Copyright (c) OpenMMLab. All rights reserved.
"""Engram scale loading through ordinary local and Run:ai tensor iterators."""

import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from lmdeploy.pytorch.models.deepseek_v41 import engram_lookup
from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM
from lmdeploy.pytorch.weight_loader import model_weight_loader


@pytest.mark.parametrize('source', ['safetensors', 'pytorch', 'runai'])
@pytest.mark.parametrize('tp,rank', [(1, 0), (2, 1)])
def test_ordinary_loading_preserves_engram_scales(tmp_path, monkeypatch, source, tp, rank):
    monkeypatch.setattr(engram_lookup, 'get_tp_world_rank', lambda group: (tp, rank))
    table = engram_lookup.ParallelEngramEmbedding(5, 64, device='cpu')
    model = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    nn.Module.__init__(model)
    block = nn.Module()
    block.engram = nn.Module()
    block.engram.embed = table
    block.engram.wkv = nn.Module()
    block.engram.wkv.register_parameter('weight_scale_inv', nn.Parameter(torch.zeros(2, 2)))
    model.layers = nn.ModuleList([block])
    model._load_buffers = {}

    def unexpected_stream(*args):
        pytest.fail('Ordinary loading must not use the local sharded Engram hook.')

    monkeypatch.setattr(model, 'load_streamed_checkpoint_weights', unexpected_stream)
    weight = torch.arange(320).reshape(5, 64).remainder(8).float().to(table.weight.dtype)
    scale = (2.0 ** torch.arange(10).reshape(5, 2)).to(table.scale.dtype)
    linear_scale = torch.tensor([[2., 4.], [8., 16.]])
    weights = {'layers.0.engram.embed.weight': weight,
               'layers.0.engram.embed.scale': scale,
               'layers.0.engram.wkv.scale': linear_scale}
    if source == 'pytorch':
        torch.save(weights, tmp_path / 'pytorch_model.bin')
    else:
        save_file(weights, str(tmp_path / 'model.safetensors'))
    if source == 'runai':
        # Only the S3 transport is mocked; execute the real Run:ai loader and
        # V4.1 name mapping, including the table's registered TP row loader.
        class Streamer:
            total_size = sum(t.numel() * t.element_size() for t in weights.values())

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream_files(self, files, **kwargs):
                assert files == ['s3://test-v41/model.safetensors']
                assert kwargs['owned']

            def get_tensors(self):
                return iter(weights.items())

        monkeypatch.setitem(sys.modules, 'runai_model_streamer', SimpleNamespace(SafetensorsStreamer=Streamer))
        monkeypatch.setattr(model_weight_loader, 'get_runai_model_uri', lambda path: 's3://test-v41')
        monkeypatch.setattr(model_weight_loader, 'get_runai_s3_credentials', lambda: None)
    loader = model_weight_loader.ModelWeightLoader(str(tmp_path))
    loader.load_model_weights(model)
    model.update_weights()
    first, stop = table.vocab_start_idx, min(table.vocab_end_idx, table.num_embeddings)
    rows = stop - first
    torch.testing.assert_close(table.weight[:rows].float(), weight[first:stop].float())
    torch.testing.assert_close(table.scale[:rows].float(), scale[first:stop].float())
    torch.testing.assert_close(block.engram.wkv.weight_scale_inv, linear_scale)
    assert not table.weight[rows:].view(torch.uint8).any()
    assert not table.scale[rows:].view(torch.uint8).any()
