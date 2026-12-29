# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""CPU tests for blocked CT FP8 tensor parallelism and scale loading."""

import pytest
import torch

from lmdeploy.pytorch.config import DistConfig
from lmdeploy.pytorch.distributed import DistContext, DistGroup, get_dist_manager
from lmdeploy.pytorch.nn.linear import tm_quant
from lmdeploy.pytorch.nn.linear.tm_quant import MergedTmQuantLinear, QKVTmQuantLinear, TmQuantLinear


@pytest.fixture(autouse=True)
def _cpu_backend(monkeypatch):
    monkeypatch.setattr(TmQuantLinear, '_build_impl', lambda self, device: None)


def test_blocked_fp8_accepts_tp1():
    module = TmQuantLinear(256, 128, lane='ct_fp8', bias=False, fp8_blocked=True, is_tp=True)
    assert module.tp == 1 and not module.is_tp


def test_blocked_fp8_rejects_tp_sharding():
    ctx = DistContext(dist_config=DistConfig(tp=2), attn_tp_group=DistGroup())
    with get_dist_manager().context(ctx):
        with pytest.raises(NotImplementedError, match='Blocked CT FP8 TP sharding'):
            TmQuantLinear(256, 128, lane='ct_fp8', bias=False, fp8_blocked=True, is_tp=True)


def test_merged_tp1_loads_whole_shard(monkeypatch):
    module = MergedTmQuantLinear(256, [128, 128], lane='ct_fp8', bias=False, fp8_blocked=True)
    monkeypatch.setattr(tm_quant, 'chunk_aligned', lambda *args: pytest.fail('unexpected TP split'))
    scales = torch.tensor([[2.0, 3.0]], dtype=torch.bfloat16)
    module.weight_loader(module.weight_scale, scales, 1)
    assert torch.equal(module.weight_scale[1:], scales)


def test_blocked_qkv_scale_layout():
    module = QKVTmQuantLinear(512, 4, 2, 64, 64, lane='ct_fp8', fp8_blocked=True)
    split = module.weight_scale.weight_spliter
    scales = torch.empty(4, 4)
    assert [part.shape[0] for part in split(scales, layout='default')] == [2, 1, 1]
    with pytest.raises(RuntimeError, match='layout'):
        split(scales, layout='unknown')


def test_blocked_qkv_scale_rejects_hgd():
    module = QKVTmQuantLinear(512, 4, 2, 64, 64, lane='ct_fp8', fp8_blocked=True)
    with pytest.raises(NotImplementedError, match='layout="default".*hgd'):
        module.blocked_scale_spliter(torch.empty(4, 4), layout='hgd')
