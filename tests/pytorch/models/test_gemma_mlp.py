# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import Gemma2Config, GemmaConfig

from lmdeploy.pytorch.models import gemma


@pytest.fixture
def mock_projections(monkeypatch):
    monkeypatch.setattr(gemma, 'build_gateup_linear', lambda *args, **kwargs: torch.nn.Identity())
    monkeypatch.setattr(gemma, 'build_down_linear', lambda *args, **kwargs: torch.nn.Identity())


@pytest.mark.parametrize('config', [
    GemmaConfig(hidden_act='gelu'),
    Gemma2Config(),
    SimpleNamespace(hidden_size=4, intermediate_size=8, hidden_activation=None),
])
def test_gemma_mlp_supported_activation(config, mock_projections):
    mlp = gemma.GemmaMLP(config, device='cpu')
    x = torch.tensor([[1.3, -1.7, 2.4, -3.5]])
    gate, up = x.chunk(2, dim=-1)
    torch.testing.assert_close(mlp(x), F.gelu(gate, approximate='tanh') * up)


@pytest.mark.parametrize('hidden_activation', ['gelu', 'silu', 'unknown'])
def test_gemma_mlp_rejects_unsupported_activation(hidden_activation, mock_projections):
    config = Gemma2Config(hidden_activation=hidden_activation)
    with pytest.raises(ValueError, match='hidden_activation'):
        gemma.GemmaMLP(config, device='cpu')
