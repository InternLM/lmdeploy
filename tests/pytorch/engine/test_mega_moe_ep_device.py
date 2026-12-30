# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from lmdeploy.pytorch.config import BackendConfig, DistConfig
from lmdeploy.pytorch.engine.executor import base_worker
from lmdeploy.pytorch.engine.executor.dist_utils import find_available_port
from tests.pytorch.distributed_test_utils import spawn_with_timeout


@pytest.mark.parametrize('device_type,moe_backend,dp,ep,device', [
    ('cuda', 'deepgemm_mega_moe', 8, 8, 5),
    ('cuda', 'deepgemm_mega_moe', 4, 4, 0),
    ('cuda', 'deepgemm_mega_moe', 4, 8, 6),
    ('cuda', 'default', 8, 8, None),
    ('maca', 'default', 8, 8, None),
    ('ascend', 'default', 8, 8, None),
])
def test_mega_moe_ep_device(monkeypatch, device_type, moe_backend, dp, ep, device):
    """Only the MegaMoE EP group needs the current device for its first
    barrier."""
    config = DistConfig(dp=dp, ep=ep, tp=ep // dp, dp_rank=1)
    rank = config.dp_rank * config.attn_tp
    worker = SimpleNamespace(world_size=config.world_size, device_type=device_type, dist_config=config,
                             backend_config=BackendConfig(moe_backend=moe_backend))
    backend = Mock()
    backend.ccl_backend.return_value = 'hccl' if device_type == 'ascend' else 'nccl'
    monkeypatch.setattr(base_worker, 'get_backend', lambda _: backend)
    monkeypatch.setattr(base_worker, 'init_process_group', Mock())
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(
        dist, 'all_gather_object',
        lambda out, obj, **_: out.__setitem__(slice(None), [obj] * len(out)),
    )
    new_group = Mock(side_effect=lambda **kwargs: kwargs)
    monkeypatch.setattr(dist, 'new_group', new_group)

    def gather_topologies(topologies, local, group):
        assert group['backend'] == 'gloo' and len(group['ranks']) == config.world_size
        topologies[:] = [local] * config.world_size

    monkeypatch.setattr(dist, 'all_gather_object', gather_topologies)
    current_device = Mock(return_value=device)
    monkeypatch.setattr(torch.cuda, 'current_device', current_device)

    base_worker.WorkerWrapperBase.init_process_group(worker, rank)

    if device is None:
        current_device.assert_not_called()
        assert all('device_id' not in call.kwargs for call in new_group.call_args_list)
    else:
        assert worker.dist_ctx.ep_gpu_group['device_id'] == torch.device('cuda', device)
        assert sum('device_id' in call.kwargs for call in new_group.call_args_list) == 1


def _check_permuted_ep(rank, master_port):
    # Leave two ranks in place so an unbound barrier would cause only a
    # subset of ranks to create a second communicator during the gather.
    devices = [0, 2, 1, 3]
    torch.cuda.set_device(devices[rank])
    config = DistConfig(dp=4, ep=4, dp_rank=rank)
    worker = SimpleNamespace(world_size=config.world_size, device_type='cuda', dist_config=config,
                             backend_config=BackendConfig(moe_backend='deepgemm_mega_moe'))
    base_worker.WorkerWrapperBase.init_process_group(worker, rank, '127.0.0.1', master_port)
    try:
        group = worker.dist_ctx.ep_gpu_group
        assert group.bound_device_id == torch.device('cuda', devices[rank])
        # Match DeepGEMM's first collective and DeepEP's device exchange.
        group.barrier()
        torch.cuda.synchronize()
        gathered = [None] * len(devices)
        dist.all_gather_object(gathered, torch.cuda.current_device(), group=group)
        assert gathered == devices
    finally:
        worker.dist_ctx.close()
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_nccl_available() or torch.cuda.device_count() < 4, reason='requires four CUDA GPUs')
def test_mega_moe_permuted_ep_group():
    spawn_with_timeout(_check_permuted_ep, args=(find_available_port(),), nprocs=4, timeout=120)


def test_v41_auto_mega_moe_binds_ep_device(monkeypatch):
    """V4.1 auto MegaMoE binds ep_gpu_group even with moe_backend='default'."""
    from lmdeploy.pytorch.backends.cuda.comm import policy

    monkeypatch.setattr(policy, '_is_sm90_mega_moe_available', lambda: True)
    config = DistConfig(dp=4, ep=8, tp=2, dp_rank=1)
    worker = SimpleNamespace(
        world_size=config.world_size,
        device_type='cuda',
        dist_config=config,
        backend_config=BackendConfig(moe_backend='default'),
        model_config=SimpleNamespace(model_type='deepseek_v41'),
    )
    backend = Mock()
    backend.ccl_backend.return_value = 'nccl'
    monkeypatch.setattr(base_worker, 'get_backend', lambda _: backend)
    monkeypatch.setattr(base_worker, 'init_process_group', Mock())
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(
        dist, 'all_gather_object',
        lambda out, obj, **_: out.__setitem__(slice(None), [obj] * len(out)),
    )
    new_group = Mock(side_effect=lambda **kwargs: kwargs)
    monkeypatch.setattr(dist, 'new_group', new_group)
    monkeypatch.setattr(torch.cuda, 'current_device', Mock(return_value=6))

    base_worker.WorkerWrapperBase.init_process_group(worker, config.dp_rank * config.attn_tp)
    assert worker.dist_ctx.ep_gpu_group['device_id'] == torch.device('cuda', 6)
    assert sum('device_id' in call.kwargs for call in new_group.call_args_list) == 1
