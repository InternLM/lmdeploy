# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lmdeploy.messages import KVTransferConfig
from lmdeploy.pytorch import envs
from lmdeploy.pytorch.config import BackendConfig, CacheConfig, DistConfig, MiscConfig, SSMStateCapacity
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.executor import _can_default_to_mp, get_distributed_executor_backend
from lmdeploy.pytorch.engine.executor.mp_executor import ExecutorProc


def _fake_backend(support_ray=True, device_count=4):
    return SimpleNamespace(support_ray=lambda: support_ray, device_count=lambda: device_count)


def test_get_distributed_executor_backend_allow_mp_gates(monkeypatch):
    import lmdeploy.pytorch.backends as backends_mod

    monkeypatch.setattr(envs, 'executor_backend', None)
    monkeypatch.setattr(backends_mod, 'get_backend', lambda _dev: _fake_backend(True, 4))

    assert get_distributed_executor_backend(1, 1, 'cuda', allow_mp=True) == 'uni'
    # Default allow_mp=False preserves Ray for callers without full config context (e.g. KV connector check).
    assert get_distributed_executor_backend(2, 1, 'cuda') == 'ray'
    assert get_distributed_executor_backend(2, 1, 'cuda', allow_mp=True) == 'mp'
    assert get_distributed_executor_backend(4, 1, 'cuda', allow_mp=True) == 'mp'
    # Multi-node (world_size > local device_count) falls back to Ray.
    assert get_distributed_executor_backend(8, 1, 'cuda', allow_mp=True) == 'ray'
    # Unknown device_count stays on Ray.
    monkeypatch.setattr(backends_mod, 'get_backend', lambda _dev: _fake_backend(True, None))
    assert get_distributed_executor_backend(2, 1, 'cuda', allow_mp=True) == 'ray'
    # Explicit env var overrides auto selection.
    monkeypatch.setattr(backends_mod, 'get_backend', lambda _dev: _fake_backend(True, 4))
    monkeypatch.setattr(envs, 'executor_backend', 'ray')
    assert get_distributed_executor_backend(2, 1, 'cuda', allow_mp=True) == 'ray'


@pytest.mark.parametrize('mutator', [
    lambda d, c, b, m, kw: d.update(dp=2),
    lambda d, c, b, m, kw: d.update(ep=2),
    lambda d, c, b, m, kw: d.update(dcp=2),
    lambda d, c, b, m, kw: d.update(tp=16),
    lambda d, c, b, m, kw: d.update(enable_microbatch=True),
    lambda d, c, b, m, kw: c.update(compact_state_capacity=SSMStateCapacity(4, 1, 0, 0)),
    lambda d, c, b, m, kw: c.update(enable_replayssm=True),
    lambda d, c, b, m, kw: c.update(role=EngineRole.Prefill),
    lambda d, c, b, m, kw: c.update(
        kv_transfer_config=KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_both')),
    lambda d, c, b, m, kw: m.update(empty_init=True),
    lambda d, c, b, m, kw: m.update(memdecode_config=object()),
    lambda d, c, b, m, kw: kw.update(device_type='ascend'),
    lambda d, c, b, m, kw: kw.update(model_path='s3://bucket/model'),
])
def test_can_default_to_mp_rejects_unsupported_configs(mutator, monkeypatch):
    import lmdeploy.pytorch.backends.cuda.comm.policy as policy_mod

    monkeypatch.setattr(policy_mod, 'requires_cuda_peer_visibility', lambda _d, _m: False)
    monkeypatch.setattr(envs, 'ray_external_pg_bundles', [])
    monkeypatch.setattr(envs, 'ray_nsys_enable', False)
    monkeypatch.setattr(envs, 'ray_timeline_enable', False)
    monkeypatch.delitem(__import__('sys').modules, 'ray', raising=False)

    d, c, b, m = dict(tp=2), dict(max_batches=8, block_size=64, num_cpu_blocks=0, num_gpu_blocks=16), {}, {}
    kw = dict(model_path='/models/llama', device_type='cuda')
    assert _can_default_to_mp(kw['model_path'], DistConfig(**d), CacheConfig(**c), BackendConfig(**b),
                              MiscConfig(**m), kw['device_type']) is True
    mutator(d, c, b, m, kw)
    assert _can_default_to_mp(kw['model_path'], DistConfig(**d), CacheConfig(**c), BackendConfig(**b),
                              MiscConfig(**m), kw['device_type']) is False


def test_can_default_to_mp_respects_active_ray_and_env(monkeypatch):
    import sys

    import lmdeploy.pytorch.backends.cuda.comm.policy as policy_mod

    monkeypatch.setattr(policy_mod, 'requires_cuda_peer_visibility', lambda _d, _m: False)
    monkeypatch.setattr(envs, 'ray_external_pg_bundles', [])
    monkeypatch.setattr(envs, 'ray_nsys_enable', False)
    monkeypatch.setattr(envs, 'ray_timeline_enable', False)
    args = ('/models/llama', DistConfig(tp=2), CacheConfig(8, 64, 0, 16), BackendConfig(), MiscConfig(), 'cuda')

    monkeypatch.setitem(sys.modules, 'ray', SimpleNamespace(is_initialized=lambda: True))
    assert _can_default_to_mp(*args) is False

    monkeypatch.setitem(sys.modules, 'ray', SimpleNamespace(is_initialized=lambda: False))
    assert _can_default_to_mp(*args) is True

    monkeypatch.setattr(envs, 'ray_external_pg_bundles', [0, 1])
    assert _can_default_to_mp(*args) is False
    monkeypatch.setattr(envs, 'ray_external_pg_bundles', [])

    monkeypatch.setattr(policy_mod, 'requires_cuda_peer_visibility', lambda _d, _m: True)
    assert _can_default_to_mp(*args) is False

    monkeypatch.setattr(policy_mod, 'requires_cuda_peer_visibility', lambda _d, _m: False)
    # Boundary: world_size=8 is allowed, 9+ is rejected (0xff default mask).
    args8 = ('/models/llama', DistConfig(tp=8), CacheConfig(8, 64, 0, 16), BackendConfig(), MiscConfig(), 'cuda')
    assert _can_default_to_mp(*args8) is True

    # Run:ai recorded cache dir is rejected even for a local path.
    import lmdeploy.pytorch.engine.executor as exec_mod
    monkeypatch.setattr(exec_mod, 'get_runai_model_uri', lambda _p: 's3://bucket/cached')
    assert _can_default_to_mp(*args) is False


def test_executor_proc_join_clean_and_stuck_worker():
    proc = ExecutorProc(proc_id=0, mp_ctx=None)
    clean = Mock()
    clean.is_alive.return_value = False
    proc._proc = clean
    proc.join(timeout=0.5)
    assert clean.join.call_count == 1
    clean.kill.assert_not_called()

    fake = Mock()
    fake.is_alive.return_value = True
    proc._proc = fake
    proc.join(timeout=0.5)
    assert fake.join.call_count == 2
    fake.kill.assert_called_once_with()
