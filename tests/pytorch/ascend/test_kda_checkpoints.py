# Copyright (c) OpenMMLab. All rights reserved.
"""Aligned GLM KDA snapshot ownership, byte accounting and Store addressing."""
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.messages import KVTransferConfig
from lmdeploy.pytorch.backends.ascend.kda_state import configure_indexed_kda, recurrent_rows
from lmdeploy.pytorch.backends.ascend.op_backend import AscendOpsBackend
from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig, SSMStateCapacity, StateCacheSpec
from lmdeploy.pytorch.consts import (
    GLM5_KDA_CONV_STATE,
    GLM5_KDA_RECURRENT_STATE,
    GLM5_KPOOL_TAIL_K_STATE,
    GLM5_KPOOL_TAIL_SCORE_STATE,
)
from lmdeploy.pytorch.engine.cache_engine import state as state_module
from lmdeploy.pytorch.kv_connector.mooncake.store.worker import MooncakeStoreWorker
from lmdeploy.pytorch.kv_connector.mooncake.store.worker_threads import _scatter_state, _state_row_layout
from lmdeploy.pytorch.long_context import plan_long_context_chunk
from lmdeploy.pytorch.messages import SequenceMeta
from lmdeploy.pytorch.paging.compact_state import SSMStateManager
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.paging.state_manager import build_state_manager
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy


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
    model = SimpleNamespace(state_cache_specs=specs, enable_replayssm=False, state_cache_is_indexed=False)
    draft = SimpleNamespace(method='deepseek_mtp', num_speculative_tokens=width - 1)
    return config, model, draft


@pytest.mark.parametrize('width', [2, 3, 4, 8])
@pytest.mark.parametrize('store', [True, False])
def test_shared_unit_ownership_and_layout(monkeypatch, width, store):
    cache, model, spec = _config(width, store=store)
    configure_indexed_kda(cache, model, spec)
    assert model.state_cache_is_indexed
    cache.states_shapes = model.states_shapes
    cache.compact_state_capacity = capacity = SSMStateCapacity.from_cache_config(cache, width)
    manager = build_state_manager(cache)
    assert isinstance(manager, SSMStateManager)
    bank = manager.allocate_bank(prefill=True)
    assert len(bank.unit_ids) == 1
    original = bank.unit_ids[0]
    checkpoint = manager.reserve_checkpoint(bank, 64)
    assert manager.promote_to_decode(bank)
    assert len(bank.unit_ids) == width and original == bank.unit_ids[0]
    assert checkpoint.unit_id not in bank.unit_ids

    monkeypatch.setattr(state_module, 'get_backend', lambda: AscendOpsBackend)
    plan = state_module.SSMStatePlan.from_model_config(model, capacity)
    units, aux = plan.allocate('cpu')
    assert plan.get_nbytes() == (units.nbytes, aux.nbytes)
    conv, rec = units.tensor_views
    assert rec.shape == (1 + 3 * width + 2 + 2 * store, 3, 1, 4, 4)
    assert conv.shape == (capacity.num_units, 3, 3, 12)
    assert all(t.shape[:3] == (4, 1, width) for t in aux.tensor_views)
    flat, stride = recurrent_rows(rec[:, 1])
    flat[checkpoint.unit_id * stride].fill_(37)
    assert (rec[checkpoint.unit_id, 1] == 37).all()
    assert not rec[:, 0].any() and not rec[:, 2].any() and not conv.any()
    assert len(units.pools) == 1
    assert sum(size for _, size in units.pools[0].transfer_ranges) == conv[0].nbytes + rec[0].nbytes


def test_store_transfers_exact_fields_across_capacities(monkeypatch):
    import ctypes

    monkeypatch.setattr(state_module, 'get_backend', lambda: AscendOpsBackend)
    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda self: True))
    saved = None
    for budget in (2, 5):
        cache, model, spec = _config(budget=budget)
        configure_indexed_kda(cache, model, spec)
        cache.states_shapes = model.states_shapes
        capacity = SSMStateCapacity.from_cache_config(cache, 4)
        plan = state_module.SSMStatePlan.from_model_config(model, capacity)
        units, _ = plan.allocate('cpu')
        conv, rec = units.tensor_views
        registrations, _ = MooncakeStoreWorker._build_state_registrations(units.pools)
        rows = _state_row_layout(registrations)
        slot = capacity.num_units - 1 if saved is None else 2
        addresses, sizes = _scatter_state(rows, capacity.num_units, slot)
        assert sum(sizes) == conv[0].nbytes + rec[0].nbytes
        if saved is None:
            conv[slot].fill_(5)
            rec[slot].fill_(17)
            saved = [ctypes.string_at(a, n) for a, n in zip(addresses, sizes)]
        else:
            for addr, data in zip(addresses, saved):
                ctypes.memmove(addr, data, len(data))
            assert (conv[slot] == 5).all() and (rec[slot] == 17).all()
            assert not rec[1].any() and not rec[3].any()


def test_unsupported_configurations_keep_native_layout():
    cache, model, spec = _config()
    for draft in (None, SimpleNamespace(method='deepseek_mtp', num_speculative_tokens=8)):
        configure_indexed_kda(cache, model, draft)
        assert not model.state_cache_is_indexed
    cache.prefix_cache_decode_save_first = True
    configure_indexed_kda(cache, model, spec)
    assert not model.state_cache_is_indexed
    cache.prefix_cache_decode_save_first = False
    model.enable_replayssm = True
    configure_indexed_kda(cache, model, spec)
    assert not model.state_cache_is_indexed


@pytest.mark.parametrize(('device', 'end', 'step'), [('ascend', 64, 0), ('cuda', 67, 64)])
def test_prefill_boundary_matches_backend_export(device, end, step):
    cache, model, spec = _config(store=False)
    configure_indexed_kda(cache, model, spec)
    cache.device_type = device
    cache.states_shapes = model.states_shapes
    cache.compact_state_capacity = SSMStateCapacity.from_cache_config(cache, 4)
    cache.prefill_save_last_only = True
    scheduler = Scheduler(SchedulerConfig(max_batches=2, max_session_len=512), cache,
                          seq_meta=SequenceMeta(cache.block_size, strategy=ARSequenceStrategy()))
    seq = scheduler.add_session(1).add_sequence([1] * 67)
    plan = plan_long_context_chunk(seq, 67)
    assert (plan.chunk_end, plan.checkpoint_step) == (end, step)
