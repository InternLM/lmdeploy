# Copyright (c) OpenMMLab. All rights reserved.
"""Aligned GLM KDA snapshot ownership, byte accounting and Store addressing."""
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.messages import KVTransferConfig
from lmdeploy.pytorch.backends.ascend.kda import AscendKdaImpl, _flat_state
from lmdeploy.pytorch.backends.ascend.kda_state import KDAState, checkpoint_ring
from lmdeploy.pytorch.config import CacheConfig, StateCacheSpec
from lmdeploy.pytorch.consts import (
    GLM5_KDA_CONV_STATE,
    GLM5_KDA_RECURRENT_STATE,
    GLM5_KPOOL_TAIL_K_STATE,
    GLM5_KPOOL_TAIL_SCORE_STATE,
)
from lmdeploy.pytorch.engine.cache_engine import StateCacheEngine
from lmdeploy.pytorch.engine.executor.base import ExecutorBase
from lmdeploy.pytorch.kv_connector.mooncake.store.worker import MooncakeStoreWorker
from lmdeploy.pytorch.kv_connector.mooncake.store.worker_threads import _scatter_state, _state_row_layout
from lmdeploy.pytorch.paging.state_manager import build_state_manager


def _config(width=4, budget=2, store=True):
    specs = [
        StateCacheSpec(GLM5_KDA_CONV_STATE, (3, 3 + width, 12), torch.bfloat16),
        StateCacheSpec(GLM5_KDA_RECURRENT_STATE, (3, width, 1, 4, 4), torch.float32),
        *(StateCacheSpec(name, (1, width, 4, 4), torch.bfloat16, prefix_checkpoint=False, store_cacheable=False)
          for name in (GLM5_KPOOL_TAIL_K_STATE, GLM5_KPOOL_TAIL_SCORE_STATE)),
    ]
    config = CacheConfig(max_batches=2, block_size=64, num_gpu_blocks=8, num_cpu_blocks=0, device_type='ascend',
                         states_shapes=[(s.shape, s.dtype) for s in specs], enable_prefix_caching=True,
                         prefix_cache_state_budget=budget, prefill_save_alignment=64, prefix_cache_block_aligned=True,
                         kv_transfer_config=KVTransferConfig('MooncakeStoreConnector', 'kv_both') if store else None,
                         mooncake_state_save_slots=2)
    model = SimpleNamespace(state_cache_specs=specs, enable_replayssm=False)
    draft = SimpleNamespace(method='deepseek_mtp', num_speculative_tokens=width - 1)
    return config, model, draft


@pytest.mark.parametrize('width', [2, 4, 8])
@pytest.mark.parametrize('store', [True, False])
def test_one_boundary_per_checkpoint(monkeypatch, width, store):
    cache, model, draft = _config(width, store=store)
    executor = object.__new__(ExecutorBase)
    executor.cache_config, executor.model_config, executor.specdecode_config = cache, model, draft
    size = executor._get_state_cache_mem()
    assert cache.kda_checkpoint_ring == width
    assert cache.runtime_state_slots == 4
    original = torch.zeros

    def cpu_zeros(*args, **kwargs):
        return original(*args, **dict(kwargs, device='cpu'))

    monkeypatch.setattr(torch, 'zeros', cpu_zeros)
    engine = StateCacheEngine(cache, model)
    conv, rings, k, score = engine.state_caches
    live = sum(t.nbytes for t in (conv, rings, k, score))
    boundary = conv[0].nbytes + rings[0, :, 0].nbytes
    assert size == engine.allocation.nbytes == live + (2 + 2 * store) * boundary
    assert _flat_state(rings[:, 1])[1] == width
    manager = build_state_manager(cache)
    src = manager.allocate_state()
    local = manager.allocate_checkpoint_state()
    targets = [local, cache.num_state_caches - 1] if store else [local]
    rings[src].copy_(torch.arange(rings[src].numel()).view_as(rings[src]))
    expected = rings[src, :, 0].clone()
    conv[src].fill_(3)
    engine.copy_slots([src] * len(targets), targets, checkpoint_only=True)
    rings.fill_(-1)
    conv.fill_(-1)
    k.fill_(17)
    score.fill_(19)
    for snapshot in targets:
        engine.copy_slots(snapshot, src, checkpoint_only=True)
        meta = SimpleNamespace(cache_seqlens=torch.tensor([128]))
        initial, _, _ = AscendKdaImpl._select_state(rings[:, 1], torch.tensor([src]), meta)
        torch.testing.assert_close(initial[0], expected[1])
        torch.testing.assert_close(rings[src, :, 0], expected)
        assert (conv[src] == 3).all() and (rings[src, :, 1:] == -1).all()
        assert (k == 17).all() and (score == 19).all()
        engine.zero_slots(torch.tensor([src]), torch.tensor([True]))
        assert not rings[src].any()
        rings.fill_(-1)
        k.fill_(17)
        score.fill_(19)
    with pytest.raises(ValueError, match='out of range'):
        engine.copy_slots(src, local)


def test_store_scatter_uses_one_position_across_different_capacities(monkeypatch):
    import ctypes

    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda self: True))
    saved = None
    for budget in (2, 5):
        cache, model, draft = _config(budget=budget)
        cache.num_state_caches = 6 + budget
        cache.kda_checkpoint_ring = checkpoint_ring(cache, model, draft)
        state = KDAState(cache, model.state_cache_specs, 'cpu')
        conv, rings, *_ = state.allocation.tensor_views
        registrations, _ = MooncakeStoreWorker._build_state_registrations(state.connector_pools)
        rows = _state_row_layout(registrations)
        slot = cache.num_state_caches - 1 if saved is None else 2
        addresses, sizes = _scatter_state(rows, cache.num_state_caches, slot)
        assert sizes == [conv[0].nbytes] + [rings[0, 0, 0].nbytes] * 3
        if saved is None:
            conv[1].fill_(5)
            rings[1].copy_(torch.arange(rings[1].numel()).view_as(rings[1]))
            expected = rings[1, :, 0].clone()
            state.copy_checkpoint([1], [slot])
            saved = [ctypes.string_at(a, n) for a, n in zip(addresses, sizes)]
        else:
            rings.fill_(-1)
            for addr, data in zip(addresses, saved):
                ctypes.memmove(addr, data, len(data))
            torch.testing.assert_close(rings[slot, :, 0], expected)
            assert (conv[slot] == 5).all() and (rings[:, :, 1:] == -1).all()
            assert (rings[1] == -1).all()


def test_checkpoint_borrows_only_idle_runtime_rows():
    cache, model, draft = _config()
    cache.num_state_caches = 8
    cache.kda_checkpoint_ring = checkpoint_ring(cache, model, draft)
    manager = build_state_manager(cache)
    assert [manager.allocate_checkpoint_state() for _ in range(3)] == [4, 5, 1]
    assert [manager.allocate_state() for _ in range(2)] == [2, 3]
    manager.free_checkpoint_state(4)
    assert manager.get_num_free() == 1 and manager.get_num_free_runtime() == 0
    manager.free_checkpoint_state(1)
    assert manager.allocate_state() == 1
    assert manager.allocate_checkpoint_state() == 4
    assert manager.get_num_free() == 0


def test_checkpoint_requires_aligned_native_mtp():
    cache, model, draft = _config(width=3)
    assert not checkpoint_ring(cache, model, draft)
    cache, model, draft = _config()
    assert not checkpoint_ring(cache, model, None)
    cache.prefix_cache_block_aligned = False
    assert not checkpoint_ring(cache, model, draft)
    cache.prefix_cache_block_aligned = True
    model.enable_replayssm = True
    assert not checkpoint_ring(cache, model, draft)


def test_store_rejects_mismatched_boundary_and_non_runtime_destination():
    from lmdeploy.pytorch.kv_connector.mooncake.store.data import (
        MooncakeStoreConnectorMetadata,
        MooncakeStoreLoadRequest,
        MooncakeStoreSaveRequest,
        MooncakeStoreStateSave,
    )
    cache, model, draft = _config()
    cache.num_state_caches = 8
    cache.kda_checkpoint_ring = checkpoint_ring(cache, model, draft)
    worker = object.__new__(MooncakeStoreWorker)
    worker._cache_config = cache
    worker.key_metadata = SimpleNamespace(block_size=64, state_schema=None)
    save = MooncakeStoreSaveRequest(1, 1, 0, (1,), (1,), (b'x',), state=MooncakeStoreStateSave(1, 7, 128))
    with pytest.raises(ValueError, match='final complete block'):
        worker.start_save_kv(MooncakeStoreConnectorMetadata(save_requests=(save,)))
    request = MooncakeStoreLoadRequest(2, (1,), (b'x',), 1, state_slot=cache.runtime_state_slots)
    with pytest.raises(ValueError, match='runtime destination'):
        worker.start_load_kv(MooncakeStoreConnectorMetadata(load_requests=(request,)))
