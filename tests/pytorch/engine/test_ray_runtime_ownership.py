# Copyright (c) OpenMMLab. All rights reserved.
"""Exercise Ray ownership without starting a runtime or a placement group."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def owner(monkeypatch, initialized, owned_pg):
    from lmdeploy.pytorch import ray as module

    ray = SimpleNamespace(
        is_initialized=Mock(return_value=initialized),
        shutdown=Mock(),
        util=SimpleNamespace(remove_placement_group=Mock()),
    )

    def init_ray_cluster(**kwargs):
        ray.is_initialized.return_value = True
        return 'pg', owned_pg

    monkeypatch.setattr(module, 'ray', ray)
    monkeypatch.setattr(module, 'init_ray_cluster', init_ray_cluster)
    return module.RayContext(1), ray


@pytest.mark.parametrize('initialized,owned_pg', [(True, False), (True, True), (False, True), (False, False)])
def test_runtime_and_pg_have_separate_ownership(monkeypatch, initialized, owned_pg):
    ctx, ray = owner(monkeypatch, initialized, owned_pg)
    ctx.shutdown()
    ctx.shutdown()
    assert ray.shutdown.call_count == int(not initialized)
    assert ray.util.remove_placement_group.call_count == int(owned_pg)


def test_owned_runtime_closed_even_if_pg_cleanup_raises(monkeypatch):
    ctx, ray = owner(monkeypatch, False, True)
    ray.util.remove_placement_group.side_effect = RuntimeError('pg removal')
    with pytest.raises(RuntimeError, match='pg removal'):
        ctx.shutdown()
    ray.shutdown.assert_called_once()


def test_no_shutdown_of_already_stopped_runtime(monkeypatch):
    ctx, ray = owner(monkeypatch, False, True)
    ray.is_initialized.return_value = False
    ctx.shutdown()
    ray.shutdown.assert_not_called()


@pytest.mark.parametrize('initialized', [False, True])
@pytest.mark.parametrize('failure_type', [ValueError, KeyboardInterrupt])
@pytest.mark.parametrize('cleanup_fails', [False, True])
def test_partial_init_releases_only_owned_resources_and_preserves_failure(monkeypatch, initialized, failure_type,
                                                                         cleanup_fails):
    from lmdeploy.pytorch import ray as module

    ray = SimpleNamespace(
        is_initialized=Mock(return_value=initialized), shutdown=Mock(),
        init=Mock(), cluster_resources=Mock(return_value={'GPU': 1}),
        util=SimpleNamespace(get_current_placement_group=Mock(return_value=None),
            get_node_ip_address=Mock(return_value='127.0.0.1'),
            placement_group=Mock(return_value='owned-pg'), remove_placement_group=Mock()))

    def initialize(**kwargs):
        ray.is_initialized.return_value = True
        return SimpleNamespace(address_info={'address': '127.0.0.1:32000'})

    ray.init.side_effect = initialize
    original_failure = failure_type('original PG wait failure')
    wait = Mock(side_effect=original_failure)
    if cleanup_fails:
        ray.util.remove_placement_group.side_effect = RuntimeError('secondary cleanup failure')
    monkeypatch.setattr(module, 'ray', ray)
    monkeypatch.setattr(module, '_get_obj_store_memory', lambda **kw: 1024)
    monkeypatch.setattr(module, '_wait_until_pg_ready', wait)
    ctx = module.RayContext.__new__(module.RayContext)
    with pytest.raises(failure_type) as caught:
        ctx.__init__(1)
    assert caught.value is original_failure
    ray.util.remove_placement_group.assert_called_once_with('owned-pg')
    assert ray.shutdown.call_count == int(not initialized)
    ctx.shutdown()
    assert ray.shutdown.call_count == int(not initialized)
    assert ray.util.remove_placement_group.call_count == 1
