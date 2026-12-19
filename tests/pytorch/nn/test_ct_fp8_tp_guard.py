# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""CPU unit tests for T-C8-2 blocked CT-FP8 TP guard, tp=1 loader, and QKV
scale splitter."""

from types import SimpleNamespace

import pytest
import torch

import lmdeploy.pytorch.nn.linear.base as linear_base
import lmdeploy.pytorch.nn.linear.tm_quant as tm_quant_module
import lmdeploy.pytorch.nn.linear.utils as linear_utils
from lmdeploy.pytorch.config import TPMode
from lmdeploy.pytorch.nn.linear.tm_quant import (
    MergedTmQuantLinear,
    QKVTmQuantLinear,
    TmQuantLinear,
)

TP_ENV = {'tp': 1, 'rank': 0}


class _StubImpl:

    def __init__(self, spec):
        self.spec = spec

    def update_weights(self, *args, **kwargs):
        pass


class _FakeBackend:

    def build_op(self, spec, enable_deterministic=False):
        return _StubImpl(spec)


class _FakeDistManager:

    def current_config(self):
        return SimpleNamespace(get_tp_by_layer=lambda layer_type: (TP_ENV['tp'], TPMode.DEFAULT))

    def current_context(self):
        return SimpleNamespace(dist_config=SimpleNamespace(mlp_tp=TP_ENV['tp'], attn_tp=TP_ENV['tp']))


class _FakeGroup:
    gpu_group = None
    gpu_gather_group = None


def _patch_rank_ctx(monkeypatch, tp: int, rank: int):
    TP_ENV['tp'] = tp
    TP_ENV['rank'] = rank
    for mod in (linear_base, linear_utils, tm_quant_module):
        if hasattr(mod, 'get_tp_world_rank'):
            monkeypatch.setattr(mod, 'get_tp_world_rank', lambda layer_type=None: (TP_ENV['tp'], TP_ENV['rank']))
    monkeypatch.setattr(linear_base, 'get_dist_manager', lambda: _FakeDistManager())
    monkeypatch.setattr(linear_base, 'get_dist_group', lambda layer_type='attn': _FakeGroup())
    monkeypatch.setattr(tm_quant_module, 'get_backend', lambda: _FakeBackend())


def test_blocked_ct_fp8_tp_guard_and_tp1_loader_and_spliter(monkeypatch):
    """T-C8-2: blocked CT-FP8 allows tp=1, skips chunk_aligned at tp=1, and
    validates QKV scale layout."""
    _patch_rank_ctx(monkeypatch, tp=1, rank=0)
    plain = TmQuantLinear(
        256, 128, lane='ct_fp8', bias=False, fp8_blocked=True, device=torch.device('cpu'), is_tp=True
    )
    assert plain.tp == 1

    merged = MergedTmQuantLinear(
        128, [16, 16], lane='ct_fp8', bias=False, device=torch.device('cpu'), is_tp=True
    )

    def _forbid_chunk_aligned(*_a, **_kw):
        raise AssertionError('chunk_aligned must not be called when tp == 1')

    monkeypatch.setattr(tm_quant_module, 'chunk_aligned', _forbid_chunk_aligned)
    w = torch.randn(16, 128).to(torch.float8_e4m3fn)
    merged.weight_loader(merged.weight, w, 0)
    assert torch.equal(merged.weight[:16].view(torch.uint8), w.view(torch.uint8))

    qkv = QKVTmQuantLinear(
        512, 4, 2, 64, 64, lane='ct_fp8', bias=False, fp8_blocked=True, device=torch.device('cpu'), is_tp=True
    )
    scales = torch.empty(4, 4)
    assert [p.shape[0] for p in qkv.weight_scale.weight_spliter(scales, layout='default')] == [2, 1, 1]
    with pytest.raises(NotImplementedError, match='default'):
        qkv.weight_scale.weight_spliter(scales, layout='hgd')
    with pytest.raises(RuntimeError, match='layout'):
        qkv.weight_scale.weight_spliter(scales, layout='unknown')

    _patch_rank_ctx(monkeypatch, tp=2, rank=0)
    with pytest.raises(NotImplementedError, match='Blocked CT FP8 TP sharding'):
        TmQuantLinear(
            256, 128, lane='ct_fp8', bias=False, fp8_blocked=True, device=torch.device('cpu'), is_tp=True
        )
