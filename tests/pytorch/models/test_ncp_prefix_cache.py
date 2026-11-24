# Copyright (c) OpenMMLab. All rights reserved.
from functools import partial

import numpy as np
import pytest
import torch
from test_ncp import make_config, make_model, make_xtuner_config
from test_ncp_cache import make_maker

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.default.cache import DefaultCacheBackend
from lmdeploy.pytorch.config import CacheConfig, ModelConfig, SchedulerConfig
from lmdeploy.pytorch.configurations import AutoModelConfigBuilder
from lmdeploy.pytorch.engine.cache_engine import CacheEngine, StateCacheEngine
from lmdeploy.pytorch.engine.cache_engine import state as state_storage
from lmdeploy.pytorch.engine.cache_engine.collector import collect_block_cache_requests
from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
from lmdeploy.pytorch.engine.model_agent.agent import _restore_cache_checkpoint, _save_cache_checkpoint
from lmdeploy.pytorch.long_context import get_long_context_chunk_limit
from lmdeploy.pytorch.messages import SequenceMeta
from lmdeploy.pytorch.models.ncp.cache import GDN_STATE_NAMES
from lmdeploy.pytorch.models.ncp.metadata import NCPMetadata
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy


def test_pretrained_reference_override_enables_prefix_cache(tmp_path):
    config = make_xtuner_config()
    config.numerical_reference = 'megatron'
    config.save_pretrained(tmp_path)
    model = ModelConfig.from_pretrained(str(tmp_path), dtype='bfloat16',
                                       hf_overrides={'numerical_reference': 'xtuner'})
    assert model.hf_config.numerical_reference == 'xtuner'
    assert model.prefix_caching_unsupported_reason is None


def make_prefix_engine(monkeypatch, block_size, device='cpu'):
    hf_config = make_xtuner_config()
    config = AutoModelConfigBuilder.build(hf_config)
    assert not config.prefix_caching_unsupported_reason
    assert AutoModelConfigBuilder.build(make_config()).prefix_caching_unsupported_reason
    config.dtype = torch.bfloat16
    cache = CacheConfig(3, block_size, 0, 24, kernel_block_size=64, enable_prefix_caching=True,
                        prefix_cache_state_budget=3, num_state_caches=8, states_shapes=config.states_shapes)
    config.update_cache_config_func(cache)
    scheduler = Scheduler(SchedulerConfig(3, max_session_len=8192), cache,
                          SequenceMeta(block_size, strategy=ARSequenceStrategy()))
    maker = make_maker(scheduler, cache)
    maker.config.enable_prefix_caching = True
    maker.state_checkpoints = scheduler.state_checkpoints
    if device == 'cpu':
        allocate = state_storage._allocate_state_cache_groups
        monkeypatch.setattr(state_storage, '_allocate_state_cache_groups',
                            lambda specs, declarations, count, device: allocate(specs, declarations, count, 'cpu'))
    state = StateCacheEngine(cache, config)
    model = make_model(hf_config, device='meta')
    plan = build_block_cache_plan(config, cache, 1, partial(collect_block_cache_requests, model))
    allocation = plan.allocate(cache.num_gpu_blocks, device)
    blocks = object.__new__(CacheEngine)
    backend = DefaultCacheBackend if device == 'cpu' else get_backend().get_cache_backend()
    blocks._block_copy = backend.build_block_copy(
        allocation, cache.num_gpu_blocks, plan.kernel_blocks_per_logical_block)
    return scheduler, maker, state, blocks, plan, allocation


@pytest.mark.parametrize('block_size,step', [(64, 64), (64, 65), (64, 67), (64, 68), (64, 69),
                                              (128, 191), (128, 192), (128, 193), (128, 257)])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA cache storage'))])
@pytest.mark.parametrize('compact', [False, True], ids=['expanded', 'compact'])
def test_prefix_fork_copies_both_clocks_and_complete_request_state(monkeypatch, block_size, step, device, compact):
    # Exercise both physical layouts on the tiny synthetic model, independent of optional wheels.
    from lmdeploy.pytorch.backends.cuda.mla_projection import CudaMLAProjectionImpl
    monkeypatch.setattr(CudaMLAProjectionImpl, 'supports_compact', lambda self, dtype, config: compact)
    scheduler, maker, state, blocks, plan, allocation = make_prefix_engine(monkeypatch, block_size, device)
    lifecycle = scheduler.state_checkpoints
    prefix = list(range(step))
    producer = scheduler.add_session(10).add_sequence(prefix + [10001])
    assert scheduler.schedule(is_prefill=True).running == [producer]
    assert get_long_context_chunk_limit(producer, 4096) == step
    inputs = maker.create_model_inputs_long_context(producer, step)
    save = maker._prepare_prefill_cache_inputs([producer], (step,))
    assert save is not None and save.state_save_plan is not None
    slot = producer.logical_state
    frozen = producer.prefix_cache.pending_save.slot
    # Give every layer, field and position distinguishable content.
    named = state.named_state_caches
    fields = {name: named[name].transpose(0, 1) if name in GDN_STATE_NAMES else named[name] for name in named}
    assert set(fields) == {
        *GDN_STATE_NAMES, 'encoder_pool', 'encoder_bank_pool', 'latest_concept', 'latest_predictor_bank'
    }
    for index, field in enumerate(fields.values()):
        target = field[slot]
        values = torch.arange(target.numel()).reshape(target.shape)
        target.copy_((values + index) % (2 if target.dtype == torch.bool else 61))
    expected = {name: field[slot].clone() for name, field in fields.items()}
    pages_per_block = plan.kernel_blocks_per_logical_block

    def physical(seq):
        return scheduler.block_manager.get_block_table(seq).tolist()

    # Model-facing KV views are [layer, kernel page, position, head, dim].
    kv = dict(zip((spec.name for spec in plan.tensor_specs), allocation.tensor_views))
    payloads = ('latent', 'scale') if compact else ('key', 'value')
    assert set(kv) == {f'ncp_{clock}_{payload}' for clock in ('text', 'concept') for payload in payloads}

    def pages(name, block):
        start = block * pages_per_block
        return kv[name][:, start:start + pages_per_block]

    source = physical(producer)
    for index, name in enumerate(kv):
        for offset, block in enumerate(source):
            page = pages(name, block)
            values = torch.arange(page.numel()).reshape(page.shape)
            page.copy_((values + offset + index) % 97)
    expected_pages = {name: [pages(name, block).clone() for block in source] for name in kv}
    _save_cache_checkpoint(inputs, save.to_device(device), blocks, state)
    lifecycle.finish_forward_dispatch([producer], has_save_plan=True)
    lifecycle.unpin_saves([producer])
    scheduler.end_session(10)
    for name, view in fields.items():
        torch.testing.assert_close(view[frozen], expected[name], rtol=0, atol=0)
    branches = [scheduler.add_session(sid).add_sequence(prefix + [sid] * suffix)
                for sid, suffix in [(23, 5), (21, 9)]]
    miss = scheduler.add_session(30).add_sequence([99] + prefix[1:] + [30] * 5)
    while scheduler.waiting:
        assert scheduler.schedule(is_prefill=True).running
    assert miss.num_history_ids == 0
    assert [q.num_history_ids for q in branches] == [step, step]
    assert len({frozen, *(q.logical_state for q in branches), miss.logical_state}) == 4
    ordered = [branches[1], miss, branches[0]]
    resumed = maker.create_model_inputs(ordered, is_prefill=True)
    assert resumed.sequence_info.prompt_lengths == (step + 9, step + 5, step + 5)
    meta = NCPMetadata.build(resumed.sequence_info)
    for i in (0, 2):
        pos = meta.concept.request_indices.index(i)
        assert meta.text.history_lengths[i] == step
        assert meta.concept.history_lengths[pos] == step // 4
        assert meta.carry_lengths[i] == step % 4
    kv_plan, state_plan = maker._prepare_prefill_cache_restore(ordered)
    restore = CacheCheckpointInputs(kv_restore_plan=kv_plan, state_restore_plan=state_plan)
    assert (kv_plan is None) == (step % block_size == 0)
    _restore_cache_checkpoint(resumed, restore.to_device(device), blocks, state)
    lifecycle.finish_forward_dispatch(ordered, has_save_plan=False)
    for name, field in fields.items():
        for q in branches:
            torch.testing.assert_close(field[q.logical_state], expected[name], rtol=0, atol=0)
        field[branches[0].logical_state].zero_()
        torch.testing.assert_close(field[branches[1].logical_state], expected[name], rtol=0, atol=0)
        torch.testing.assert_close(field[frozen], expected[name], rtol=0, atol=0)
    for name in kv:
        for q in branches:
            table = physical(q)
            assert table[:step // block_size] == source[:step // block_size]
            for i, expected_page in enumerate(expected_pages[name]):
                torch.testing.assert_close(pages(name, table[i]), expected_page, rtol=0, atol=0)
        if step % block_size:
            i = step // block_size
            left, right = (physical(q)[i] for q in branches)
            assert left != right
            pages(name, left).zero_()
            torch.testing.assert_close(pages(name, right), expected_pages[name][i], rtol=0, atol=0)
    for q in ordered:
        scheduler.end_session(q.session_id)
    scheduler.reset_cache_after_worker_drain()
    assert scheduler.state_manager.get_num_runtime_states() == 0
    assert scheduler.block_manager.get_num_free_gpu_blocks() == scheduler.cache_config.num_gpu_blocks


def test_smaller_prefix_checkpoint_prefill_wins_equal_chunk_estimates(monkeypatch):
    scheduler, _, _, _, _, _ = make_prefix_engine(monkeypatch, 64)
    long = scheduler.add_session(1).add_sequence(list(range(4096)))
    short = scheduler.add_session(2).add_sequence(list(range(257)))
    short.arrive_time = long.arrive_time
    assert scheduler.schedule(is_prefill=True, prefer_long_prefill=True).running == [short]
    assert short.kv_token_limit == 256


def test_short_prompt_keeps_one_logits_token_and_falls_back_without_a_block(monkeypatch):
    scheduler, _, _, _, _, _ = make_prefix_engine(monkeypatch, 64)
    for sid, length, first in [(1, 3, 3), (2, 64, 64), (3, 65, 64), (4, 68, 67), (5, 1100, 1024)]:
        seq = scheduler.add_session(sid).add_sequence(list(range(length)))
        assert min(length, get_long_context_chunk_limit(seq, 4096)) == first
        scheduler.end_session(sid)


def test_private_recompute_restores_the_producers_full_kv(monkeypatch):
    scheduler, maker, _, _, _, _ = make_prefix_engine(monkeypatch, 64)
    original = list(range(68))
    producer = scheduler.add_session(1).add_sequence(original)
    assert scheduler.schedule(is_prefill=True).running == [producer]
    carrier = maker._prepare_prefill_cache_inputs([producer], (67,))
    shared = producer.logical_blocks[0]
    assert carrier.state_save_plan is not None
    scheduler.state_checkpoints.finish_forward_dispatch([producer], has_save_plan=True)
    scheduler.state_checkpoints.unpin_saves([producer])
    scheduler.end_session(1)

    # Same full KV block, different identities inside its successor. With no
    # matching recurrent state this branch must recompute from the beginning.
    other = scheduler.add_session(2).add_sequence(original[:64] + [99] * 6)
    assert scheduler.schedule(is_prefill=True).running == [other]
    assert other.num_history_ids == 0 and other.logical_blocks[0] != shared
    private = other.logical_blocks[0]
    assert maker._prepare_prefill_cache_inputs([other], (69,)).state_save_plan is not None
    second = other.prefix_cache.pending_save.slot
    scheduler.state_checkpoints.finish_forward_dispatch([other], has_save_plan=True)
    scheduler.state_checkpoints.unpin_saves([other])
    owner = other.prefix_cache.trie_cursor
    scheduler.end_session(2)

    # A continuation retaining the canonical first page cannot use a checkpoint
    # built against the private version of the same token block.
    retained = scheduler.add_session(4).add_sequence(original[:64] + [99] * 6)
    block = np.array([shared], dtype=np.int64)
    scheduler.block_manager.allocator.add_ref_count(block, 1)
    retained.logical_blocks.append(block)
    retained.set_step(64)
    retained.prefix_cache.trie_cursor = owner
    scheduler.block_trie.match(retained)
    assert retained.num_history_ids == 64 and not retained.prefix_cache.restore.is_selected
    scheduler.end_session(4)

    again = scheduler.add_session(3).add_sequence(original[:64] + [99] * 6)
    assert scheduler.schedule(is_prefill=True).running == [again]
    assert again.num_history_ids == 69 and again.prefix_cache.restore.slot == second
    assert again.logical_blocks[0] == private
    assert again.prefix_cache.recompute_overlap.trie_block_map[0] == shared
    lifecycle = scheduler.state_checkpoints
    assert lifecycle.evict_frozen_checkpoints(2) == 0
    lifecycle.finish_forward_dispatch([again], has_save_plan=False)
    # The reader still holds the complete private page. Only the frozen tail is freed.
    free = scheduler.block_manager.get_num_free_gpu_blocks()
    assert lifecycle.evict_frozen_checkpoints(2) == 1
    assert scheduler.block_manager.get_num_free_gpu_blocks() == free + 1
    assert again.logical_blocks[0] == private
    scheduler.end_session(3)
    scheduler.reset_cache_after_worker_drain()
    assert scheduler.block_manager.get_num_free_gpu_blocks() == scheduler.cache_config.num_gpu_blocks
