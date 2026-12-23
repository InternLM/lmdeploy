# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
def test_ordered_collective_preserves_rank_order_and_dtype(monkeypatch, dtype):
    from lmdeploy.pytorch.backends.cuda.comm import communicator as mod
    monkeypatch.setattr(mod.dist, 'get_world_size', lambda group: 3)

    def gather(out, input, group):
        out[0].fill_(60000)
        out[1].fill_(-60000)
        out[2].fill_(3)

    monkeypatch.setattr(mod.dist, 'all_gather_into_tensor', gather)
    comm = mod.BatchInvariantCudaCommunicator(None)
    for rows in (1, 2, 28, 32):
        x = torch.zeros(rows, 8, dtype=dtype)
        comm.all_reduce_(x)
        assert x.dtype == dtype
        assert torch.equal(x, torch.full_like(x, 3))
    assert not comm.supports_optimized_all_reduce()
    assert not comm.supports_fused_all_reduce_residual_rms_norm()


@pytest.mark.parametrize('dp,ep', [(1, 1), (2, 4)])
def test_policy_selects_ordered_communicator(monkeypatch, dp, ep):
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.backends.cuda.comm import communicator as mod
    monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    monkeypatch.setattr(mod.dist, 'get_world_size', lambda group: 4)
    cfg = SimpleNamespace(dp=dp, ep=ep, enable_microbatch=False, attn_tp=4 // dp)
    assert isinstance(mod.build_cuda_communicator(None, None, cfg), mod.BatchInvariantCudaCommunicator)


@pytest.mark.parametrize('size,rows', [(1, 8), (4, 0)])
def test_ordered_collective_noop(monkeypatch, size, rows):
    from lmdeploy.pytorch.backends.cuda.comm import communicator as mod
    monkeypatch.setattr(mod.dist, 'get_world_size', lambda group: size)
    monkeypatch.setattr(mod.dist, 'all_gather_into_tensor', lambda *a, **kw: pytest.fail('unexpected collective'))
    x = torch.ones(rows, 4)
    mod.BatchInvariantCudaCommunicator(None).all_reduce_(x)
    assert torch.equal(x, torch.ones_like(x))


@pytest.mark.parametrize('caller', ['moe', 'linear', 'async', 'lora'])
def test_production_callers_use_ordered_reduce(monkeypatch, caller):
    from lmdeploy.pytorch import distributed as distributed
    from lmdeploy.pytorch.backends.cuda.comm import communicator as mod
    from lmdeploy.pytorch.backends.default.linear import DefaultLinearImpl
    from lmdeploy.pytorch.config import TPMode
    from lmdeploy.pytorch.nn.moe.base import MoEAllReduce

    group = object()
    monkeypatch.setattr(mod.dist, 'get_world_size', lambda group: 3)
    comm = mod.BatchInvariantCudaCommunicator(group)
    tp_group = SimpleNamespace(gpu_group=group, communicator=comm)
    ctx = SimpleNamespace(attn_tp_group=tp_group, mlp_tp_group=tp_group, moe_tp_group=tp_group)
    monkeypatch.setattr(distributed.get_dist_manager(), 'current_context', lambda: ctx)
    monkeypatch.setattr(distributed.dist, 'all_reduce', lambda *a, **kw: pytest.fail('raw SUM bypass'))

    def gather(out, input, group):
        out[0].fill_(60000)
        out[1].fill_(-60000)
        out[2].fill_(3)

    monkeypatch.setattr(mod.dist, 'all_gather_into_tensor', gather)
    x = torch.ones(2, 8, dtype=torch.bfloat16)
    if caller == 'moe':
        out = MoEAllReduce(True, 3, TPMode.DEFAULT)(x)
    elif caller == 'linear':
        out = DefaultLinearImpl().forward(x, torch.eye(8, dtype=x.dtype), all_reduce=True, group=group)
    elif caller == 'lora':
        from lmdeploy.pytorch.nn.linear.base import LinearBase
        # Exercise the production post-adapter reduction without constructing a model.
        obj = SimpleNamespace(_forward_default=lambda *args: x.clone(), lora_adapters={},
                              all_reduce=True, tp_mode=TPMode.DEFAULT, tp_reduce_dtype=None, tp_group=group)
        out = LinearBase._forward_lora(obj, x)
    else:
        handle = distributed.all_reduce(x, group=group, async_op=True)
        assert handle.wait() and handle.is_completed()
        assert torch.equal(handle.get_future().wait()[0], x)
        out = x
    assert torch.equal(out, torch.full_like(out, 3))


def test_non_sum_and_integer_collectives_keep_original_dispatch(monkeypatch):
    from lmdeploy.pytorch import distributed as mod
    calls = []
    monkeypatch.setattr(mod.dist, 'all_reduce', lambda *args: calls.append(args) or 'work')
    group = object()
    assert mod.all_reduce(torch.ones(1), op=mod.ReduceOp.MAX, group=group, async_op=True) == 'work'
    assert mod.all_reduce(torch.ones(1, dtype=torch.int64), group=group, async_op=True) == 'work'
    assert len(calls) == 2


def test_off_collective_does_not_use_optional_communicator(monkeypatch):
    from lmdeploy.pytorch import distributed as mod
    group = object()
    optional = SimpleNamespace(all_reduce_=lambda *args: pytest.fail('changed OFF dispatch'))
    tp_group = SimpleNamespace(gpu_group=group, communicator=optional)
    ctx = SimpleNamespace(attn_tp_group=tp_group, mlp_tp_group=None, moe_tp_group=None)
    monkeypatch.setattr(mod.get_dist_manager(), 'current_context', lambda: ctx)
    monkeypatch.setattr(mod.dist, 'all_reduce', lambda *args: 'raw-work')
    assert mod.all_reduce(torch.ones(1), group=group, async_op=True) == 'raw-work'


def test_gpu_policy_suite_isolated_from_parent(monkeypatch):
    import os
    import runpy
    from pathlib import Path

    wrapper = Path(__file__).parent / 'kernel/test_glm53_batch_invariant.py'
    namespace = runpy.run_path(str(wrapper))
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    monkeypatch.delenv('CUBLASLT_WORKSPACE_SIZE', raising=False)
    calls = []

    def run(args, **kwargs):
        assert kwargs['env']['CUBLAS_WORKSPACE_CONFIG'] == ':16:8'
        assert kwargs['env']['CUBLASLT_WORKSPACE_SIZE'] == '1'
        assert args[-1].endswith('_glm53_batch_invariant_cases.py')
        calls.append(args)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(namespace['subprocess'], 'run', run)
    namespace['test_glm53_batch_invariant_subprocess']()
    assert len(calls) == 1
    assert 'CUBLAS_WORKSPACE_CONFIG' not in os.environ
    assert 'CUBLASLT_WORKSPACE_SIZE' not in os.environ


@pytest.mark.parametrize('reverse_devices', ['0', '1', 'isolated'])
def test_rank_ordered_peer_workspace_four_gpus(reverse_devices):
    import os
    import subprocess
    import sys
    from pathlib import Path
    if os.getenv('LMDEPLOY_RUN_4GPU_TESTS') != '1' or torch.cuda.device_count() != 4:
        pytest.skip('requires explicitly reserved four GPUs')
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('Hopper peer path only')
    env = os.environ.copy()
    env['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'
    env['CUBLASLT_WORKSPACE_SIZE'] = '1'
    if reverse_devices == '1':
        env['REVERSE_DEVICES'] = '1'
    else:
        env.pop('REVERSE_DEVICES', None)
    if reverse_devices == 'isolated':
        env['ISOLATE_VISIBLE_DEVICE'] = '1'
    else:
        env.pop('ISOLATE_VISIBLE_DEVICE', None)
    worker = Path(__file__).with_name('_ordered_peer_workspace_cases.py')
    result = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                             '--nnodes=1', '--nproc-per-node=4', str(worker)],
                            env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'ORDERED_PEER_TESTS_PASSED' in result.stdout


def test_peer_subprocess_sets_policy_environment_before_cuda(monkeypatch):
    import os
    import subprocess

    monkeypatch.setenv('LMDEPLOY_RUN_4GPU_TESTS', '1')
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    monkeypatch.delenv('CUBLASLT_WORKSPACE_SIZE', raising=False)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 4)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (9, 0))

    def run(args, **kwargs):
        assert kwargs['env']['CUBLAS_WORKSPACE_CONFIG'] == ':16:8'
        assert kwargs['env']['CUBLASLT_WORKSPACE_SIZE'] == '1'
        return SimpleNamespace(returncode=0, stdout='ORDERED_PEER_TESTS_PASSED', stderr='')

    monkeypatch.setattr(subprocess, 'run', run)
    test_rank_ordered_peer_workspace_four_gpus('0')
    assert 'CUBLAS_WORKSPACE_CONFIG' not in os.environ
    assert 'CUBLASLT_WORKSPACE_SIZE' not in os.environ


@pytest.mark.parametrize('reverse_devices', ['0', '1'])
def test_rank_ordered_multicast_eight_gpus(reverse_devices):
    import os
    import subprocess
    import sys
    from pathlib import Path
    if os.getenv('LMDEPLOY_RUN_8GPU_TESTS') != '1' or torch.cuda.device_count() != 8:
        pytest.skip('requires explicitly reserved eight GPUs')
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip('Hopper multicast path only')
    env = dict(os.environ, REVERSE_DEVICES=reverse_devices)
    worker = Path(__file__).with_name('_ordered_peer_multicast_cases.py')
    result = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                             '--nnodes=1', '--nproc-per-node=8', str(worker)],
                            env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'ORDERED_MULTICAST_TESTS_PASSED' in result.stdout


@pytest.mark.parametrize('failure', ['allocation', 'remote_allocation', 'rendezvous', 'multicast'])
def test_peer_workspace_failure_is_coordinated_fallback(monkeypatch, failure):
    import torch.distributed._symmetric_memory as symm_mem

    from lmdeploy.pytorch.backends.cuda.comm import communicator as mod
    monkeypatch.setattr(mod.dist, 'get_world_size', lambda group: 4)
    monkeypatch.setattr(mod.dist, 'get_process_group_ranks', lambda group: list(range(4)))
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (9, 0))
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    agreements = []

    def agree(output, value, group):
        agreements.append(value)
        output[:] = ([(value[0], value[1], rank, value[3]) for rank in range(4)]
                     if isinstance(value, tuple) else [value] * 4)
        if failure == 'remote_allocation' and len(agreements) == 2:
            output[2] = False

    def allocate(*args, **kwargs):
        if failure == 'allocation':
            raise RuntimeError('allocation unavailable')
        return torch.empty(1, dtype=torch.uint8)

    def workspace(*args):
        assert failure not in ('allocation', 'remote_allocation'), 'must agree before rendezvous'
        if failure == 'rendezvous':
            raise RuntimeError('peer mapping unavailable')
        return SimpleNamespace(handle=SimpleNamespace(multicast_ptr=0))

    monkeypatch.setattr(mod.dist, 'all_gather_object', agree)
    monkeypatch.setattr(symm_mem, 'empty', allocate)
    monkeypatch.setattr(mod, '_RankOrderedPeerWorkspace', workspace)
    assert mod._build_rank_ordered_peer_workspace(object(), object()) is None
    assert len(agreements) == (2 if 'allocation' in failure else 3)


@pytest.mark.parametrize('enabled,dp,ep,tp,micro,model_type,expected', [
    (True, 1, 1, 4, False, 'glm5_next', True), (True, 1, 1, 8, False, 'glm5_next', True),
    (False, 1, 1, 8, False, 'glm5_next', False), (False, 1, 1, 4, False, 'glm5_next', False),
    (True, 4, 4, 1, False, 'glm5_next', False), (True, 1, 1, 2, False, 'glm5_next', False),
    (True, 1, 1, 4, True, 'glm5_next', False),
    (True, 1, 1, 4, False, 'qwen3_5_moe', False), (True, 1, 1, 4, False, None, False),
])
@pytest.mark.parametrize('nested', [False, True])
def test_invariant_ray_peer_visibility(monkeypatch, enabled, dp, ep, tp, micro, model_type, expected, nested):
    from lmdeploy.pytorch.engine.executor import ray_executor as mod
    monkeypatch.setattr(mod._envs, 'enable_flashinfer_allreduce', False)
    monkeypatch.setattr(mod._envs, 'enable_symm_mem_allreduce', False)
    monkeypatch.setattr(mod._envs, 'enable_symm_mem_lmhead', False)
    cfg = SimpleNamespace(dp=dp, ep=ep, attn_tp=tp, dcp=1, communication_backend='nccl', enable_microbatch=micro)
    geometry = SimpleNamespace(hidden_size=4096, hc_mult=4)
    hf_config = (SimpleNamespace(model_type=model_type, text_config=geometry) if nested
                 else SimpleNamespace(model_type=model_type, hidden_size=4096, hc_mult=4))
    model = SimpleNamespace(hf_config=hf_config)
    assert mod._needs_symm_mem_device_setup(cfg, enabled, model) is expected


@pytest.mark.parametrize('version', ['3.5.0', '3.8.0', 'unknown'])
def test_peer_workspace_requires_fixed_rms_backend(monkeypatch, version):
    import triton

    from lmdeploy.pytorch.backends.cuda.comm import communicator as mod
    monkeypatch.setattr(triton, '__version__', version)
    monkeypatch.setattr(mod.dist, 'get_world_size', lambda group: 4)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (9, 0))
    monkeypatch.setattr(mod.dist, 'all_gather_object',
                        lambda output, value, group: output.__setitem__(slice(None), [value] * 4))
    assert mod._build_rank_ordered_peer_workspace(object(), object()) is None
    from lmdeploy.pytorch.engine.executor import ray_executor
    monkeypatch.setattr(ray_executor._envs, 'enable_flashinfer_allreduce', False)
    monkeypatch.setattr(ray_executor._envs, 'enable_symm_mem_allreduce', False)
    monkeypatch.setattr(ray_executor._envs, 'enable_symm_mem_lmhead', False)
    cfg = SimpleNamespace(dp=1, ep=1, attn_tp=4, dcp=1, communication_backend='nccl', enable_microbatch=False)
    model = SimpleNamespace(hf_config=SimpleNamespace(model_type='glm5_next', hidden_size=4096, hc_mult=4))
    assert not ray_executor._needs_symm_mem_device_setup(cfg, True, model)


@pytest.mark.parametrize('width,mult', [(8192, 4), (4096, 8)])
def test_invariant_ray_visibility_keeps_other_hc_geometry(monkeypatch, width, mult):
    from lmdeploy.pytorch.engine.executor import ray_executor as mod
    monkeypatch.setattr(mod._envs, 'enable_flashinfer_allreduce', False)
    monkeypatch.setattr(mod._envs, 'enable_symm_mem_allreduce', False)
    monkeypatch.setattr(mod._envs, 'enable_symm_mem_lmhead', False)
    cfg = SimpleNamespace(dp=1, ep=1, attn_tp=4, dcp=1, communication_backend='nccl', enable_microbatch=False)
    model = SimpleNamespace(hf_config=SimpleNamespace(model_type='glm5_next', hidden_size=width, hc_mult=mult))
    assert not mod._needs_symm_mem_device_setup(cfg, True, model)


@pytest.mark.parametrize('nbytes,block', [(4 * 1024 * 1024 - 4, 128),
                                          (4 * 1024 * 1024, 2048),
                                          (4 * 1024 * 1024 + 4, 2048),
                                          (16 * 1024 * 1024 - 4, 2048),
                                          (16 * 1024 * 1024, 8192),
                                          (16 * 1024 * 1024 + 4, 2048),
                                          (16 * 1024 * 1024 + 65536 * 4, 8192),
                                          (32 * 1024 * 1024, 8192),
                                          (32 * 1024 * 1024 - 4, 2048)])
def test_peer_copy_tile_selection_preserves_shard_layout(monkeypatch, nbytes, block):
    import triton

    from lmdeploy.pytorch.kernels.cuda import ordered_sum as mod

    calls = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda *args: calls.append((grid, args))

    monkeypatch.setattr(mod, '_copy_peer_shards_kernel', Kernel())
    out = SimpleNamespace(nbytes=nbytes, dtype=torch.float32, numel=lambda: nbytes // 4)
    shards = [object() for _ in range(8)]
    shard_size = triton.cdiv(out.numel(), 8 * 128) * 128
    mod.copy_peer_shards(shards, out, shard_size)
    assert calls[0][0] == (triton.cdiv(shard_size, block), 8)
    assert calls[0][1] == (tuple(shards), out, out.numel(), shard_size, 8, block)


@pytest.mark.parametrize('name', [
    '_rank_ordered_sum_kernel', '_rank_ordered_peer_sum_kernel',
    '_rank_ordered_peer_shard_kernel', '_copy_peer_shards_kernel',
    '_rank_ordered_peer_multicast_kernel', '_copy_multicast_output_kernel',
])
def test_ordered_communication_extents_are_runtime(name):
    from lmdeploy.pytorch.kernels.cuda import ordered_sum
    kernel = getattr(ordered_sum, name)
    params = {p.name: p for p in kernel.params}
    for extent in ('size', 'shard_size'):
        if extent in params:
            assert not params[extent].is_constexpr
            assert params[extent].do_not_specialize
    for constant in ('ranks', 'BLOCK'):
        if constant in params:
            assert params[constant].is_constexpr


@pytest.mark.parametrize('rank', range(4))
def test_ordered_dense_reduce_scatter(monkeypatch, rank):
    from lmdeploy.pytorch import distributed as mod
    group = object()
    comm = SimpleNamespace(batch_invariant=True, all_reduce_=lambda x: x.add_(10))
    ctx = SimpleNamespace(mlp_tp_group=SimpleNamespace(gpu_group=group, communicator=comm))
    manager = SimpleNamespace(current_config=lambda: SimpleNamespace(attn_tp=2), current_context=lambda: ctx)
    monkeypatch.setattr(mod, 'get_dist_manager', lambda: manager)
    partials = torch.arange(6.0).view(3, 2)
    before = partials.clone()
    output = mod.reduce_scatter_by_tp_sizes(partials, rank, [2, 1], group)
    assert torch.equal(output, (before + 10).split([2, 1])[rank // 2])
    assert torch.equal(partials, before)
