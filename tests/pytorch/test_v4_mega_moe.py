# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.backends.cuda.comm.policy import requires_cuda_peer_visibility
from lmdeploy.pytorch.backends.cuda.moe.mega_moe_fp4 import Sm90FP4MegaMoE
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder


@pytest.mark.parametrize('ep,dp', [(2, 1), (2, 2), (4, 1), (4, 2), (4, 4), (8, 1), (8, 2), (8, 4), (8, 8)])
def test_v4_mega_topologies(ep, dp):
    cfg = PytorchEngineConfig(tp=ep // dp, ep=ep, dp=dp, moe_backend='deepgemm_mega_moe')
    dist = ConfigBuilder.build_dist_config(cfg)
    assert (dist.attn_tp, dist.moe_tp, dist.world_size) == (ep // dp, 1, ep)
    assert requires_cuda_peer_visibility(dist, cfg.moe_backend)
    assert ConfigBuilder.build_backend_config(cfg).moe_backend == cfg.moe_backend
    assert PytorchEngineConfig(tp=ep // dp, ep=ep, dp=dp).moe_backend == 'default'


@pytest.mark.parametrize('change', [dict(ep=1), dict(dp=2), dict(tp=1), dict(device_type='ascend'),
                                    dict(enable_microbatch=True), dict(enable_eplb=True), dict(dtype='float16')])
def test_v4_mega_invalid(change):
    with pytest.raises(ValueError, match='SM90 MegaMoE'):
        PytorchEngineConfig(**(dict(tp=4, ep=4, moe_backend='deepgemm_mega_moe') | change))


def test_mega_row_hints():
    runner = object.__new__(Sm90FP4MegaMoE)
    runner.dp, runner.attn_tp, runner.capacity = 1, 4, 2048
    assert [runner._token_hint(n) for n in [1, 3, 4, 5, 384, 320]] == [1, 3, 1, 2, 96, 80]
    runner.dp, runner.attn_tp = 2, 2
    assert len({runner._token_hint(n) for n in [1, 3, 4, 5, 384, 320, 2048]}) == 1


def test_mega_workspace_and_repack(monkeypatch):
    runner = object.__new__(Sm90FP4MegaMoE)
    alloc = Mock()
    pack = Mock(side_effect=lambda a, b: (a, b))
    runner.provider = SimpleNamespace(transform_weights_for_mega_moe=pack, get_symm_buffer_for_mega_moe=alloc)
    runner.workspace, runner.group, runner.capacity = None, object(), 512
    monkeypatch.setattr(torch.distributed, 'barrier', Mock())
    w = torch.empty(1, 128, 64, dtype=torch.int8)
    sf = torch.empty(1, 128, 4, dtype=torch.float8_e8m0fnu)
    packed = runner.update_weights(w, sf, w, sf)
    assert all(a is b for a, b in zip(runner.update_weights(*packed), packed))
    pack.assert_called_once()
    runner.restore_workspaces()
    alloc.assert_called_once()
    runner.release_workspaces()
    runner.release_workspaces()
    alloc.return_value.destroy.assert_called_once()
    runner.restore_workspaces()
    assert alloc.call_count == 2
    with pytest.raises(ValueError, match='FP4'):
        runner.update_weights(w, sf.float(), w, sf)


def test_v4_mega_shape():
    Sm90FP4MegaMoE.validate(4096, 2048, 256, 6, 10.)
    with pytest.raises(ValueError):
        Sm90FP4MegaMoE.validate(4096, 2048, 288, 8, 10.)


def test_mega_moe_selects_by_layout_without_model_type(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.moe import mega_moe, mega_moe_fp4

    dist = SimpleNamespace(dp=2, tp=2, ep=4, moe_tp=1)
    group = object()
    ctx = SimpleNamespace(dist_config=dist, ep_gpu_group=group)
    monkeypatch.setattr(mega_moe, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: ctx))
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (9, 0))
    factory = Mock()
    monkeypatch.setattr(mega_moe_fp4, 'Sm90FP4MegaMoE', factory)
    config = SimpleNamespace(expert_dtype='fp4')
    build = SimpleNamespace()
    args = (config, torch.bfloat16, torch.device('cuda'), build)
    assert mega_moe.build_sm90_mega_moe(*args, layout='packed_fp4') is factory.return_value
    factory.assert_called_once_with(build, group, dist)
    with pytest.raises(ValueError, match='DP8'):
        mega_moe.build_sm90_mega_moe(*args, layout='block_fp8')
    config.expert_dtype = 'fp8'
    with pytest.raises(ValueError, match='FP4 experts'):
        mega_moe.build_sm90_mega_moe(*args, layout='packed_fp4')
    with pytest.raises(ValueError, match='Unsupported MegaMoE'):
        mega_moe.build_sm90_mega_moe(*args, layout='unknown')


@pytest.mark.parametrize('ep,dp', [(2, 1), (2, 2), (4, 1), (8, 8), (16, 2)])
def test_fp4_runner_topology(monkeypatch, ep, dp):
    import sys

    monkeypatch.setitem(sys.modules, 'deep_gemm_mega', Mock())
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (9, 0))
    cfg = PytorchEngineConfig(dp=dp, tp=ep // dp, ep=ep, moe_backend='deepgemm_mega_moe')
    dist = ConfigBuilder.build_dist_config(cfg)
    ctx = SimpleNamespace(max_prefill_token_num=2048, max_batch_size=16, num_spec_tokens=3)
    group = SimpleNamespace(size=lambda: ep)
    runner = Sm90FP4MegaMoE(ctx, group, dist)
    assert (runner.dp, runner.attn_tp) == (dp, ep // dp)


@pytest.mark.parametrize('ep,size,tp,reason', [(1, 1, 1, 'EP > 1'), (2, 4, 2, 'process group'),
                                               (2, 2, 1, 'attention TP'), (3, 3, 3, '256 experts')])
def test_fp4_runner_invalid_topology(ep, size, tp, reason):
    dist = SimpleNamespace(ep=ep, dp=1, attn_tp=tp, world_size=ep)
    with pytest.raises(ValueError, match=reason):
        Sm90FP4MegaMoE(None, SimpleNamespace(size=lambda: size), dist)


def test_fp4_live_update_rejected_before_loading():
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    agent = BaseModelAgent.__new__(BaseModelAgent)
    model = SimpleNamespace(mega_moe=object.__new__(Sm90FP4MegaMoE), load_weights=Mock())
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    with pytest.raises(RuntimeError, match='packed FP4'):
        agent._load_updated_weight_bucket([('scale', torch.zeros(1))], 'test')
    model.load_weights.assert_not_called()
