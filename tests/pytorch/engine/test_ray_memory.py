# Copyright (c) OpenMMLab. All rights reserved.
import sys
from types import SimpleNamespace

import psutil
import pytest
from ray._common.utils import get_system_memory
from ray._private import utils as ray_utils
from ray._private.ray_constants import REQUIRE_SHM_SIZE_THRESHOLD

from lmdeploy.pytorch.ray import _get_obj_store_memory

GB = 10**9


@pytest.fixture(autouse=True)
def clear_object_store_env(monkeypatch):
    monkeypatch.delenv('RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION', raising=False)
    monkeypatch.delenv('RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES', raising=False)


def test_object_store_uses_available_container_memory(monkeypatch, tmp_path):
    # Ray sees an 8 GB cgroup limit instead of the 128 GB host.
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(total=128 * GB))
    memory_max = tmp_path / 'memory.max'
    memory_max.write_text(str(8 * GB))
    monkeypatch.setattr(
        ray_utils, 'get_system_memory',
        lambda: get_system_memory(str(tmp_path / 'memory.limit_in_bytes'), str(memory_max)))
    monkeypatch.setattr(ray_utils, 'get_used_memory', lambda: GB)
    monkeypatch.setattr(ray_utils, 'get_shared_memory_bytes', lambda: 4 * GB)

    assert _get_obj_store_memory() == 2_100_000_000


@pytest.mark.skipif(sys.platform != 'linux', reason='Ray shared-memory cap is Linux-specific')
@pytest.mark.parametrize('shm_size,dp,expected', [
    (12 * GB, 1, int(12 * GB * 0.95)),
    (12 * GB, 2, int(12 * GB * 0.95) // 2),
    (64 * 1024**2, 1, REQUIRE_SHM_SIZE_THRESHOLD),
])
def test_object_store_respects_ray_shm_cap(monkeypatch, shm_size, dp, expected):
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(total=128 * GB))
    monkeypatch.setattr(ray_utils, 'estimate_available_memory', lambda: 100 * GB)
    monkeypatch.setattr(ray_utils, 'get_shared_memory_bytes', lambda: shm_size)

    assert _get_obj_store_memory(dp) == expected


@pytest.mark.parametrize('dp,expected', [(1, 2 * GB), (2, GB), (16, GB // 4)])
def test_object_store_preserves_overrides_and_dp_split(monkeypatch, dp, expected):
    monkeypatch.setattr(ray_utils, 'estimate_available_memory', lambda: 8 * GB)
    monkeypatch.setattr(ray_utils, 'get_shared_memory_bytes', lambda: 16 * GB)
    monkeypatch.setenv('RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION', '0.5')
    monkeypatch.setenv('RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES', str(2 * GB))

    assert _get_obj_store_memory(dp) == expected


def test_object_store_preserves_proportion(monkeypatch):
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(total=128 * GB))
    monkeypatch.setattr(ray_utils, 'estimate_available_memory', lambda: 8 * GB)
    monkeypatch.setattr(ray_utils, 'get_shared_memory_bytes', lambda: 16 * GB)
    monkeypatch.setenv('RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION', '0.1')

    assert _get_obj_store_memory() == 800_000_000
