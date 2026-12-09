# Copyright (c) OpenMMLab. All rights reserved.
"""Engram table and gate CPU contract."""

from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from lmdeploy.pytorch.models.deepseek_v41.engram_lookup import Engram, ParallelEngramEmbedding, stream_engram_tables


def test_engram_table_uses_per_group_scales():
    table = ParallelEngramEmbedding(4, 32, weight_dtype=torch.float32, scale_dtype=torch.float32)
    with torch.no_grad():
        table.weight.fill_(2)
        table.scale.fill_(3)
    result = table(torch.tensor([0, 2, 3]))
    assert result.shape == (3, 32)
    assert torch.all(result == 6)


def test_engram_table_loads_bounded_row_chunks(tmp_path):
    table = ParallelEngramEmbedding(5, 32, weight_dtype=torch.float32, scale_dtype=torch.float32)
    path = tmp_path / 'table.safetensors'
    weight = torch.arange(160, dtype=torch.float32).reshape(5, 32)
    scale = torch.ones(5, 1)
    save_file({'embed.weight': weight, 'embed.scale': scale}, str(path))
    table.load_table_from_safetensors(str(path), 'embed.weight', str(path), 'embed.scale',
                                      max_chunk_bytes=64)
    torch.testing.assert_close(table.weight, weight)
    torch.testing.assert_close(table.scale, scale)


def test_stream_engram_tables_finds_modules_by_checkpoint_name(tmp_path):
    class Tiny(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.embed = ParallelEngramEmbedding(3, 32, weight_dtype=torch.float32,
                                                 scale_dtype=torch.float32)

    model = Tiny()
    path = tmp_path / 'model.safetensors'
    weight = torch.arange(96).reshape(3, 32).float()
    scale = torch.ones(3, 1)
    save_file({'embed.weight': weight, 'embed.scale': scale}, str(path))
    loaded = stream_engram_tables(model, str(tmp_path),
                                  {'embed.weight': path.name, 'embed.scale': path.name})
    assert loaded == {'embed.weight', 'embed.scale'}
    torch.testing.assert_close(model.embed.weight, weight)


def test_engram_image_mask_preserves_hidden_state():
    config = SimpleNamespace(hidden_size=4, hc_mult=2, rms_norm_eps=1e-6)
    layout = SimpleNamespace(layer_ids=(1,), num_embeddings=(8,), head_dim=32,
                             max_ngram_size=2, n_heads=1)
    module = Engram(config, 1, layout, dtype=torch.float32,
                    table_weight_dtype=torch.float32, table_scale_dtype=torch.float32)
    with torch.no_grad():
        module.embed.weight.fill_(0.1)
        module.embed.scale.fill_(1)
        module.wkv.weight.fill_(0.01)
    hidden = torch.randn(1, 2, 2, 4)
    result = module(hidden, torch.tensor([[[0], [3]]]), token_mask=torch.tensor([[False, True]]))
    torch.testing.assert_close(result[:, 0], hidden[:, 0])
    assert result.shape == hidden.shape
