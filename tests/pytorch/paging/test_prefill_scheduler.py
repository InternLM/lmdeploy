# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch

import lmdeploy.pytorch.paging.prefill_scheduler as prefill_scheduler_module
from lmdeploy.messages import KVTransferConfig
from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
from lmdeploy.pytorch.long_context import get_last_prefill_save_step, plan_long_context_chunk
from lmdeploy.pytorch.messages import InputEmbeddings, MessageStatus, SequenceMeta, UpdateTokenMode
from lmdeploy.pytorch.multimodal.data_type import MultiModalData
from lmdeploy.pytorch.paging.scheduler import Scheduler


@pytest.mark.parametrize('trace_enabled', [False, True])
def test_scheduler_publishes_cached_tokens_for_accepted_prefix_hit(monkeypatch, trace_enabled):
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
    monkeypatch.setattr('lmdeploy.pytorch.messages.TRACE_ENABLED', trace_enabled)
    block_size = 16
    seq_meta = SequenceMeta(block_size, strategy=ARSequenceStrategy())
    cache_config = CacheConfig(max_batches=1,
                               block_size=block_size,
                               num_cpu_blocks=0,
                               num_gpu_blocks=8,
                               enable_prefix_caching=True)
    scheduler_config = SchedulerConfig(max_batches=1,
                                       max_session_len=128,
                                       max_request_output_len=64,
                                       eviction_type='recompute')
    scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)

    cached = scheduler.add_session(0).add_sequence([1] * block_size + [2] * block_size + [3])
    scheduler.schedule(is_prefill=True)
    cached.state.stop()

    seq = scheduler.add_session(1).add_sequence([1] * block_size + [2] * block_size + [4])
    output = scheduler.schedule(is_prefill=True)

    assert output.running == [seq]
    assert seq.num_history_ids == block_size * 2
    assert seq.cached_tokens == block_size * 2

    if trace_enabled:
        state = seq.prefill_trace
        record = state.dispatch(seq, seq.num_history_ids, seq.num_token_ids, 1)
        state.complete(*record[1:], now=2)
        state.accept()
        assert state.summary.local_cached_tokens == block_size * 2
        assert state.summary.external_cached_tokens == 0
        assert state.summary.computed_input_tokens == 1
    else:
        assert seq.prefill_trace is None

    seq.update_token_ids(torch.tensor([5]))

    assert seq.cached_tokens == 0
    assert seq.prefix_cache.match_start_step == -1
    if trace_enabled:
        assert seq.prefill_trace is not state
        assert seq.prefill_trace.summary is None


@pytest.mark.parametrize('no_drop', [False, True])
@pytest.mark.parametrize('dcp', [1, 2])
def test_scheduler_ar_spec_prefix_hit_obeys_block_drop_policy(no_drop, dcp):
    from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy
    block_size = 64
    page_tokens = block_size * dcp
    strategy = ARSpecSequenceStrategy(recompute_blocks=0 if no_drop else 1)
    seq_meta = SequenceMeta(block_size, strategy=strategy)
    cache_config = CacheConfig(max_batches=1,
                               block_size=block_size,
                               dcp=dcp,
                               num_cpu_blocks=0,
                               num_gpu_blocks=8,
                               enable_prefix_caching=True)
    scheduler_config = SchedulerConfig(max_batches=1,
                                       max_session_len=4 * page_tokens,
                                       max_request_output_len=64,
                                       eviction_type='recompute')
    scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)

    # A half-full last logical page exposes rounding by the rank-local block size.
    token_ids = [1] * page_tokens + [2] * page_tokens + [3] * page_tokens + [4] * (page_tokens // 2 + 1)
    cached = scheduler.add_session(0).add_sequence(token_ids)
    scheduler.block_manager.allocate(cached)
    scheduler.block_trie.allocate(cached)
    cached_blocks = cached.logical_blocks.get_real_blocks().copy()
    cached.state.stop()

    seq = scheduler.add_session(1).add_sequence(token_ids)
    scheduler.block_trie.stats.reset()

    output = scheduler.schedule(is_prefill=True)

    assert output.running == [seq]
    expected_hit = page_tokens * (3 if no_drop else 2)
    assert seq.prefix_cache.recompute_overlap.recompute_blocks == (0 if no_drop else 1)
    assert seq.num_history_ids == expected_hit
    assert seq.cached_tokens == expected_hit
    assert (seq.logical_blocks[2] == cached_blocks[2]) == no_drop
    assert seq.prefix_cache.recompute_overlap.fresh_block_range is None
    assert scheduler.block_trie.stats.num_query_tokens == len(token_ids)
    assert scheduler.block_trie.stats.num_hit_tokens == expected_hit


def test_scheduler_prefix_match_rollback_clears_recompute_overlap_window(monkeypatch):
    from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy
    block_size = 16
    seq_meta = SequenceMeta(block_size, strategy=ARSpecSequenceStrategy())
    cache_config = CacheConfig(max_batches=1,
                               block_size=block_size,
                               num_cpu_blocks=0,
                               num_gpu_blocks=8,
                               enable_prefix_caching=True)
    scheduler_config = SchedulerConfig(max_batches=1,
                                       max_session_len=128,
                                       max_request_output_len=64,
                                       eviction_type='recompute')
    scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)

    token_ids = [1] * block_size + [2] * block_size + [3] * block_size + [4]
    cached = scheduler.add_session(0).add_sequence(token_ids)
    scheduler.block_manager.allocate(cached)
    scheduler.block_trie.allocate(cached)
    cached.state.stop()

    seq = scheduler.add_session(1).add_sequence(token_ids)
    monkeypatch.setattr(scheduler.eviction_helper, 'try_make_capacity_for', Mock(return_value=False))
    scheduler.block_trie.stats.reset()

    output = scheduler.schedule(is_prefill=True)

    assert output.running == []
    assert seq.num_history_ids == 0
    assert seq.num_token_ids == len(token_ids)
    assert seq.cached_tokens == 0
    assert seq.prefix_cache.recompute_overlap.fresh_block_range is None
    assert scheduler.block_trie.stats.num_query_tokens == 0
    assert scheduler.block_trie.stats.num_hit_tokens == 0


def test_scheduler_recomputes_prefill_budget_after_prefix_hit():
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
    block_size = 16
    seq_meta = SequenceMeta(block_size, strategy=ARSequenceStrategy())
    cache_config = CacheConfig(max_batches=2,
                               block_size=block_size,
                               num_cpu_blocks=0,
                               num_gpu_blocks=8,
                               max_prefill_token_num=block_size,
                               enable_prefix_caching=True)
    scheduler_config = SchedulerConfig(max_batches=2,
                                       max_session_len=128,
                                       max_request_output_len=64,
                                       eviction_type='recompute')
    scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)

    cached = scheduler.add_session(0).add_sequence([1] * block_size + [2])
    scheduler.schedule(is_prefill=True)
    cached.state.stop()

    cache_hit_tail = scheduler.add_session(1).add_sequence([1] * block_size + [3])
    short = scheduler.add_session(2).add_sequence([4])

    output = scheduler.schedule(is_prefill=True)

    assert output.running == [cache_hit_tail, short]
    assert cache_hit_tail.num_history_ids == block_size
    assert cache_hit_tail.num_token_ids == 1
    assert short.status == MessageStatus.READY


def _make_prefix_cache_scheduler(max_batches: int = 2, max_prefill_token_num: int = 16,
                                 num_gpu_blocks: int = 8, enable_prefix_caching: bool = True):
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
    block_size = 16
    seq_meta = SequenceMeta(block_size, strategy=ARSequenceStrategy())
    cache_config = CacheConfig(max_batches=max_batches,
                               block_size=block_size,
                               num_cpu_blocks=0,
                               num_gpu_blocks=num_gpu_blocks,
                               max_prefill_token_num=max_prefill_token_num,
                               enable_prefix_caching=enable_prefix_caching)
    scheduler_config = SchedulerConfig(max_batches=max_batches,
                                       max_session_len=num_gpu_blocks * block_size,
                                       max_request_output_len=64,
                                       eviction_type='recompute')
    scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)
    return scheduler, block_size


def test_scheduler_short_turn_uses_prefix_hit_to_admit_long_looking_sibling():
    scheduler, block_size = _make_prefix_cache_scheduler(max_batches=2, max_prefill_token_num=16)

    cached = scheduler.add_session(0).add_sequence([1] * block_size)
    scheduler.schedule(is_prefill=True)
    cached.state.stop()

    short = scheduler.add_session(1).add_sequence([4])
    cache_hit_tail = scheduler.add_session(2).add_sequence([1] * block_size + [3])

    output = scheduler.schedule(is_prefill=True, allow_long_prefill=False)

    assert output.running == [short, cache_hit_tail]
    assert cache_hit_tail.num_history_ids == block_size
    assert cache_hit_tail.num_token_ids == 1
    assert cache_hit_tail.cached_tokens == block_size


def test_scheduler_long_first_short_turn_admits_only_final_prefix_hit():
    scheduler, block_size = _make_prefix_cache_scheduler(
        max_batches=1,
        max_prefill_token_num=16,
    )

    cached = scheduler.add_session(0).add_sequence([1] * block_size)
    scheduler.schedule(is_prefill=True)
    cached.state.stop()

    short = scheduler.add_session(1).add_sequence([4])
    cache_hit_tail = scheduler.add_session(2).add_sequence(
        [1] * block_size + [3])

    output = scheduler.schedule(
        is_prefill=True,
        allow_long_prefill=False,
        prefer_long_prefill=True,
    )

    assert output.running == [cache_hit_tail]
    assert short.status == MessageStatus.WAITING
    assert cache_hit_tail.num_history_ids == block_size
    assert cache_hit_tail.num_token_ids == 1


@pytest.mark.parametrize('engine_budget,turn_budget', [(16, None), (32, 16)])
def test_scheduler_budget_gate_uses_prefix_hit_to_admit_sibling(engine_budget, turn_budget):
    scheduler, block_size = _make_prefix_cache_scheduler(max_batches=2, max_prefill_token_num=engine_budget)

    cached = scheduler.add_session(0).add_sequence([1] * block_size)
    scheduler.schedule(is_prefill=True)
    cached.state.stop()

    almost_full = scheduler.add_session(1).add_sequence([4] * (block_size - 1))
    cache_hit_tail = scheduler.add_session(2).add_sequence([1] * block_size + [3])

    output = scheduler.schedule(is_prefill=True, token_budget=turn_budget)

    assert output.running == [almost_full, cache_hit_tail]
    assert cache_hit_tail.num_history_ids == block_size
    assert cache_hit_tail.num_token_ids == 1


def test_scheduler_reorder_cache_stays_order_only_after_prefix_hit():
    scheduler, block_size = _make_prefix_cache_scheduler(max_batches=2, max_prefill_token_num=16)

    cached = scheduler.add_session(0).add_sequence([1] * block_size)
    scheduler.schedule(is_prefill=True)
    cached.state.stop()

    cache_hit_tail = scheduler.add_session(1).add_sequence([1] * block_size + [3])
    normal = scheduler.add_session(2).add_sequence([4] * (block_size - 1))

    output = scheduler.schedule(is_prefill=True, prefer_long_prefill=True)

    assert output.running == [cache_hit_tail, normal]
    assert cache_hit_tail.num_history_ids == block_size
    assert cache_hit_tail.num_token_ids == 1
    assert cache_hit_tail.cached_tokens == block_size
    assert normal.status == MessageStatus.READY


def test_scheduler_resource_rejection_rolls_back_tentative_prefix_match(monkeypatch):
    scheduler, block_size = _make_prefix_cache_scheduler(max_batches=1)

    cached = scheduler.add_session(0).add_sequence([1] * block_size + [2])
    scheduler.schedule(is_prefill=True)
    cached.state.stop()
    cached_block = cached.logical_blocks.get_real_blocks()[:1]
    ref_count = scheduler.block_manager.allocator.get_ref_count(cached_block).copy()
    scheduler.block_trie.stats.reset()

    seq = scheduler.add_session(1).add_sequence([1] * block_size + [3])
    try_make_capacity = Mock(return_value=False)
    monkeypatch.setattr(scheduler.eviction_helper, 'try_make_capacity_for', try_make_capacity)

    output = scheduler.schedule(is_prefill=True)

    assert output.running == []
    assert seq.status == MessageStatus.WAITING
    assert seq.num_history_ids == 0
    assert seq.num_blocks == 0
    assert seq.kv_token_limit is None
    assert seq.cached_tokens == 0
    assert seq.prefix_cache.trie_cursor is None
    assert seq.prefix_cache.match_start_step == -1
    assert try_make_capacity.call_count == 1
    assert scheduler.block_manager.allocator.get_ref_count(cached_block).tolist() == ref_count.tolist()
    assert scheduler.block_trie.stats.num_query_tokens == 0
    assert scheduler.block_trie.stats.num_hit_tokens == 0


def test_scheduler_rolls_back_prefix_match_for_prefill_gate_when_tail_still_exceeds_budget():
    scheduler, block_size = _make_prefix_cache_scheduler(max_batches=2, max_prefill_token_num=16)

    cached = scheduler.add_session(0).add_sequence([1] * block_size)
    scheduler.schedule(is_prefill=True)
    cached.state.stop()

    full = scheduler.add_session(1).add_sequence([4] * block_size)
    cache_hit_tail = scheduler.add_session(2).add_sequence([1] * block_size + [3])

    output = scheduler.schedule(is_prefill=True, allow_long_prefill=False)

    assert output.running == [full]
    assert cache_hit_tail.status == MessageStatus.WAITING
    assert cache_hit_tail.num_history_ids == 0
    assert cache_hit_tail.cached_tokens == 0
    assert cache_hit_tail.prefix_cache.trie_cursor is None
    assert cache_hit_tail.prefix_cache.match_start_step == -1


def test_scheduler_rolls_back_prefix_match_for_prefill_gate_that_still_needs_long_chunk():
    scheduler, block_size = _make_prefix_cache_scheduler(max_batches=1, max_prefill_token_num=16)

    cached = scheduler.add_session(0).add_sequence([1] * block_size)
    scheduler.schedule(is_prefill=True)
    cached.state.stop()
    scheduler.block_trie.stats.reset()

    still_long = scheduler.add_session(1).add_sequence([1] * block_size + [3] * (block_size + 1))

    output = scheduler.schedule(is_prefill=True, allow_long_prefill=False)

    assert output.running == []
    assert still_long.status == MessageStatus.WAITING
    assert still_long.num_history_ids == 0
    assert still_long.cached_tokens == 0
    assert still_long.prefix_cache.trie_cursor is None
    assert still_long.prefix_cache.match_start_step == -1
    assert scheduler.block_trie.stats.num_query_tokens == 0
    assert scheduler.block_trie.stats.num_hit_tokens == 0


def test_scheduler_reports_zero_cached_tokens_for_prefix_miss():
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
    block_size = 16
    seq_meta = SequenceMeta(block_size, strategy=ARSequenceStrategy())
    cache_config = CacheConfig(max_batches=1,
                               block_size=block_size,
                               num_cpu_blocks=0,
                               num_gpu_blocks=8,
                               enable_prefix_caching=True)
    scheduler_config = SchedulerConfig(max_batches=1,
                                       max_session_len=128,
                                       max_request_output_len=64,
                                       eviction_type='recompute')
    scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)

    cached = scheduler.add_session(0).add_sequence([1] * block_size + [2])
    scheduler.schedule(is_prefill=True)
    cached.state.stop()

    seq = scheduler.add_session(1).add_sequence([3] * block_size + [4])
    output = scheduler.schedule(is_prefill=True)

    assert output.running == [seq]
    assert seq.num_history_ids == 0
    assert seq.cached_tokens == 0


def test_scheduler_cached_tokens_only_count_current_prompt_after_session_eviction():
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
    block_size = 16
    seq_meta = SequenceMeta(block_size, strategy=ARSequenceStrategy())
    cache_config = CacheConfig(max_batches=1,
                               block_size=block_size,
                               num_cpu_blocks=0,
                               num_gpu_blocks=8,
                               enable_prefix_caching=True)
    scheduler_config = SchedulerConfig(max_batches=1,
                                       max_session_len=128,
                                       max_request_output_len=64,
                                       eviction_type='recompute')
    scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)

    session = scheduler.add_session(0)
    seq = session.add_sequence([1] * block_size + [2] * block_size + [3])
    scheduler.schedule(is_prefill=True)
    seq.update_token_ids(torch.tensor([9]), mode=UpdateTokenMode.PREFILL)
    seq.state.stop()
    seq.state.release_paging_resources()

    seq.update_token_ids(torch.tensor([4] * 4))
    assert seq.input_start_pos == block_size * 2 + 2
    assert seq.input_end_pos == block_size * 2 + 6
    seq.state.activate()

    output = scheduler.schedule(is_prefill=True)

    assert output.running == [seq]
    assert seq.num_history_ids == block_size * 2
    assert seq.cached_tokens == 0


@pytest.mark.parametrize('initial_hit', [False, True])
@pytest.mark.parametrize('reject_resume', [False, True])
def test_scheduler_preserves_usage_without_recounting_recompute_hits(monkeypatch, initial_hit, reject_resume):
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
    block_size = 16
    seq_meta = SequenceMeta(block_size, strategy=ARSequenceStrategy())
    cache_config = CacheConfig(max_batches=1,
                               block_size=block_size,
                               num_cpu_blocks=0,
                               num_gpu_blocks=4,
                               enable_prefix_caching=True)
    scheduler_config = SchedulerConfig(max_batches=1,
                                       max_session_len=128,
                                       max_request_output_len=64,
                                       eviction_type='recompute')
    scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)

    if initial_hit:
        cached = scheduler.add_session(2).add_sequence([1] * block_size + [2] * block_size + [9])
        assert scheduler.schedule(is_prefill=True).running == [cached]
        scheduler.end_session(2)

    seq = scheduler.add_session(0).add_sequence([1] * block_size + [2] * block_size + [3])
    output = scheduler.schedule(is_prefill=True)
    assert output.running == [seq]
    expected_cached_tokens = block_size * 2 if initial_hit else 0
    assert seq.cached_tokens == expected_cached_tokens

    scheduler.block_trie.stats.reset()
    for _ in range(2):
        seq.state.evict()
        pressure = scheduler.add_session(1).add_sequence([9] * block_size * 3)
        assert scheduler.eviction_helper.try_make_capacity_for(pressure, [seq], 0)
        assert seq.prefix_cache.suppress_match_stats
        assert seq.cached_tokens == expected_cached_tokens
        scheduler.end_session(1)

        if reject_resume:
            with monkeypatch.context() as patch:
                patch.setattr(scheduler.eviction_helper, 'try_make_capacity_for', Mock(return_value=False))
                assert scheduler.schedule(is_prefill=True).running == []
            assert seq.num_history_ids == seq.num_blocks == 0
            assert seq.cached_tokens == expected_cached_tokens
            assert seq.prefix_cache.suppress_match_stats

        output = scheduler.schedule(is_prefill=True)

        assert output.running == [seq]
        assert seq.num_history_ids >= block_size
        assert seq.cached_tokens == expected_cached_tokens
        assert not seq.prefix_cache.suppress_match_stats
        assert scheduler.block_trie.stats.num_query_tokens == 0
        assert scheduler.block_trie.stats.num_hit_tokens == 0

    seq.state.stop()
    seq.update_token_ids(torch.tensor([5]))
    assert seq.cached_tokens == 0


@pytest.mark.parametrize('initial_hit', [False, True])
@pytest.mark.parametrize('mtp', [False, True])
@pytest.mark.parametrize('ssm', [False, True])
def test_scheduler_preserves_usage_after_decode_preemption_and_admission_rollback(initial_hit, mtp, ssm):
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
    from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy

    block_size = 4
    strategy = ARSequenceStrategy()
    if mtp:
        strategy = ARSpecSequenceStrategy(recompute_blocks=0)
    cache_config = CacheConfig(max_batches=2,
                               block_size=block_size,
                               num_cpu_blocks=0,
                               num_gpu_blocks=5,
                               enable_prefix_caching=True,
                               states_shapes=[((1,), torch.float32)] if ssm else [],
                               num_state_caches=4 if ssm else 0,
                               prefix_cache_state_budget=1 if ssm else 0)
    scheduler = Scheduler(SchedulerConfig(max_batches=2, max_session_len=64, max_request_output_len=32),
                          cache_config, SequenceMeta(block_size, strategy=strategy))
    prefix = [1] * block_size + [2] * block_size
    if initial_hit:
        cached = scheduler.add_session(0).add_sequence(prefix)
        assert scheduler.schedule(is_prefill=True).running == [cached]
        if ssm:
            with patch.object(scheduler.seq_meta, 'prefill_save_alignment', 0):
                assert scheduler.state_checkpoints.reserve_save(cached) > 0
            assert scheduler.state_checkpoints.publish_save(cached)
        scheduler.end_session(0)

    seq = scheduler.add_session(1).add_sequence(prefix + [3] * block_size)
    pressure = scheduler.add_session(2).add_sequence([9] * block_size * 2)
    assert scheduler.schedule(is_prefill=True).running == [seq, pressure]
    expected_cached_tokens = len(prefix) if initial_hit else 0
    assert seq.cached_tokens == expected_cached_tokens
    stats = scheduler.block_trie.stats.snapshot()
    scheduler.activate_seqs([seq, pressure])
    seq.update_token_ids([4], mode=UpdateTokenMode.PREFILL, draft_token_ids=[])

    # Both requests own all five blocks. Decode needs a sixth block, and
    # the immediate prefill retry cannot reclaim the other running request.
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 0
    assert scheduler.schedule_running([seq]) == [False]
    assert seq.status == MessageStatus.WAITING
    assert seq.num_blocks == 3
    assert seq.cached_tokens == expected_cached_tokens
    assert scheduler.schedule(is_prefill=True).running == []
    assert seq.num_history_ids == seq.num_blocks == 0
    assert seq.cached_tokens == expected_cached_tokens
    assert seq.prefix_cache.suppress_match_stats
    assert scheduler.block_trie.stats == stats
    assert pressure.status == MessageStatus.RUNNING

    scheduler.end_session(2)
    assert scheduler.schedule(is_prefill=True).running == [seq]
    assert seq.cached_tokens == expected_cached_tokens
    assert not seq.prefix_cache.suppress_match_stats
    assert scheduler.block_trie.stats == stats

    seq.state.stop()
    seq.update_token_ids([5])
    assert seq.cached_tokens == 0
    assert not seq.prefix_cache.suppress_match_stats


def _make_scheduler_for_long_context_chunks(num_gpu_blocks: int = 6):
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
    block_size = 4
    seq_meta = SequenceMeta(block_size, strategy=ARSequenceStrategy())
    cache_config = CacheConfig(max_batches=2,
                               block_size=block_size,
                               num_cpu_blocks=0,
                               num_gpu_blocks=num_gpu_blocks,
                               max_prefill_token_num=block_size * 2)
    scheduler_config = SchedulerConfig(max_batches=2,
                                       max_session_len=64,
                                       max_request_output_len=64,
                                       eviction_type='recompute')
    scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)
    return scheduler, block_size


@pytest.mark.parametrize('method', [
    None, 'qwen3_5_mtp', 'deepseek_mtp', 'hy3_mtp', 'eagle', 'eagle3', 'dflash', 'dspark'])
def test_multimodal_chunk_reservation_obeys_the_draft_input_shift(method):
    from lmdeploy.pytorch.config import SpecDecodeConfig
    from lmdeploy.pytorch.engine.inputs_maker import LongContextChunker
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
    from lmdeploy.pytorch.strategies.ar_spec import ARSpecStrategyFactory

    strategy = ARSequenceStrategy() if method is None else ARSpecStrategyFactory(
        SimpleNamespace(bos_token_id=0), SpecDecodeConfig(model='draft', method=method)).build_sequence_strategy()
    cache = CacheConfig(max_batches=1, block_size=4, num_cpu_blocks=0, num_gpu_blocks=8,
                        max_prefill_token_num=3)
    scheduler = Scheduler(SchedulerConfig(max_batches=1, max_session_len=32), cache,
                          seq_meta=SequenceMeta(4, strategy=strategy))
    seq = scheduler.add_session(0).add_sequence(range(9), multimodals={
        'image': [MultiModalData(torch.zeros(2, 2), 2, 4), MultiModalData(torch.ones(2, 2), 4, 6)]})
    shifted = method not in (None, 'dflash', 'dspark')
    assert seq.prefill_input_shift == int(shifted)
    assert scheduler.schedule(is_prefill=True).running == [seq]
    chunker = LongContextChunker(3)
    chunker.set_seq(seq)
    assert chunker.max_prefill_num == (5 if shifted else 3)
    assert chunker.next_chunk_size()[0] == seq.kv_token_limit == (1 if shifted else 2)
    assert seq.num_blocks == 1
    scheduler.shutdown()


@pytest.mark.parametrize(('budget', 'ends'), [(8192, [8191, 8300]), (32768, [8300])])
def test_mtp_prefix_checkpoint_keeps_shifted_image_dependency(budget, ends):
    from lmdeploy.pytorch.config import DistConfig, SpecDecodeConfig
    from lmdeploy.pytorch.engine.executor.base import ExecutorBase
    from lmdeploy.pytorch.engine.inputs_maker import LongContextChunker
    from lmdeploy.pytorch.strategies.ar_spec import ARSpecStrategyFactory

    spec = SpecDecodeConfig(model='draft', method='qwen3_5_mtp')
    cache = CacheConfig(max_batches=1, block_size=64, num_cpu_blocks=0, num_gpu_blocks=256,
                        max_prefill_token_num=budget, prefill_save_alignment=8192,
                        enable_prefix_caching=True, states_shapes=[((2,), torch.float32)], num_state_caches=4)
    model = SimpleNamespace(sliding_window=-1, bos_token_id=0)
    ExecutorBase('', model, cache, SimpleNamespace(), DistConfig(), SimpleNamespace(), specdecode_config=spec)
    strategy = ARSpecStrategyFactory(model, spec).build_sequence_strategy()
    scheduler = Scheduler(SchedulerConfig(max_batches=1, max_session_len=16384), cache,
                          seq_meta=SequenceMeta(64, strategy=strategy))
    seq = scheduler.add_session(0).add_sequence(range(8300), multimodals={
        'image': [MultiModalData(torch.zeros(2, 2), 8192, 8256)]})
    assert scheduler.schedule(is_prefill=True).running == [seq]

    chunker = LongContextChunker(budget)
    chunker.set_seq(seq)
    for end in ends:
        size, multimodals = chunker.next_chunk_size()
        assert size == end - seq.num_history_ids > 0
        assert scheduler._prefill_scheduler._next_long_context_chunk_end(seq) == end
        assert chunker.is_last_chunk() == (end == 8300)
        assert bool(multimodals and multimodals.get('image')) == (end == 8300)
        chunker.update_step(SimpleNamespace(is_chunk=True, max_q_seqlen=size))
    scheduler.shutdown()


@pytest.mark.parametrize(('hybrid', 'prefix_caching', 'store', 'ends'), [
    (True, True, True, [512, 800]),
    (True, True, False, [512, 800]),
    (True, False, True, [512, 800]),
    (True, False, False, [800]),
    (False, True, True, [800]),
    (True, True, True, [8192, 15872, 16384]),
])
@pytest.mark.parametrize('last_only', [False, True])
def test_prefill_state_save_alignment_is_shared(hybrid, prefix_caching, store, ends, last_only):
    from lmdeploy.pytorch.engine.inputs_maker import LongContextChunker
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy

    cache = CacheConfig(
        max_batches=2, block_size=64, num_cpu_blocks=0, num_gpu_blocks=256,
        max_prefill_token_num=8192, prefill_save_alignment=512, prefill_save_last_only=last_only,
        enable_prefix_caching=prefix_caching, prefix_cache_block_aligned=hybrid,
        states_shapes=[((2,), torch.float32)] if hybrid else [], num_state_caches=16,
        kv_transfer_config=(KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_both')
                            if store else None))
    scheduler = Scheduler(SchedulerConfig(max_batches=2, max_session_len=32768), cache,
                          seq_meta=SequenceMeta(64, strategy=ARSequenceStrategy()))
    assert scheduler.seq_meta.prefill_save_last_only == (last_only and hybrid and (prefix_caching or store))
    seq = scheduler.add_session(0).add_sequence(range(ends[-1]))
    prefill = scheduler._prefill_scheduler
    info = prefill_scheduler_module._PrefillReorderer(prefill)._get_reorder_info(seq)
    assert info.estimated_long_chunks == len(ends)
    assert scheduler.schedule(is_prefill=True).running == [seq]
    assert seq.kv_token_limit == (ends[0] if len(ends) > 1 else None)
    chunker = LongContextChunker(cache.max_prefill_token_num)
    chunker.set_seq(seq)
    for end in ends:
        assert prefill._next_long_context_chunk_end(seq) == end
        assert chunker.next_chunk_size()[0] == end - seq.num_history_ids
        assert chunker.is_last_chunk() == (end == ends[-1])
        seq.set_step(end)
    scheduler.shutdown()


@pytest.mark.parametrize(('history', 'budget', 'spans', 'mtp', 'save_step', 'ends'), [
    (0, 6, (), False, 16, (6, 12, 16, 20)),
    (0, 32, (), False, 16, (16, 24)),
    (0, 32, (), False, None, (8,)),
    (0, 32, (), False, None, (7,)),
    (16, 6, (), False, 16, (20,)),
    (17, 6, (), False, 16, (20,)),
    (0, 32, ((14, 18),), False, 8, (8, 20)),
    (0, 32, ((6, 10), (14, 18)), False, None, (20,)),
    (0, 6, ((14, 18),), False, 8, (6, 8, 14, 20)),
    (0, 32, ((16, 18),), True, 8, (8, 20)),
])
def test_last_only_prefill_boundaries(history, budget, spans, mtp, save_step, ends):
    from lmdeploy.pytorch.engine.inputs_maker import LongContextChunker
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
    from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy

    strategy = ARSpecSequenceStrategy(recompute_blocks=0) if mtp else ARSequenceStrategy()
    cache = CacheConfig(
        max_batches=1, block_size=4, num_cpu_blocks=0, num_gpu_blocks=16,
        max_prefill_token_num=budget, states_shapes=[((2,), torch.float32)], num_state_caches=6,
        prefill_save_alignment=8, prefill_save_last_only=True, mooncake_state_save_slots=2,
        kv_transfer_config=KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_producer'))
    scheduler = Scheduler(SchedulerConfig(max_batches=1, max_session_len=64), cache,
                          seq_meta=SequenceMeta(4, strategy=strategy))
    multimodals = {'image': [MultiModalData(torch.tensor([1]), *span) for span in spans]}
    seq = scheduler.add_session(0).add_sequence(range(ends[-1]), multimodals=multimodals)
    seq.set_step(history)
    prefill = scheduler._prefill_scheduler
    info = prefill_scheduler_module._PrefillReorderer(prefill)._get_reorder_info(seq)
    assert info.estimated_long_chunks == len(ends)
    assert info.prefill_token_count == ends[0] - history
    chunker = LongContextChunker(budget)
    chunker.set_seq(seq)
    for end in ends:
        assert get_last_prefill_save_step(seq) == save_step
        assert prefill._next_long_context_chunk_end(seq) == end
        assert chunker.next_chunk_size()[0] == end - seq.num_history_ids
        assert chunker.is_last_chunk() == (end == ends[-1])
        seq.set_step(end)
    scheduler.shutdown()


def _make_mooncake_prefill_scheduler(budget: int = 32, hybrid: bool = True):
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy

    cache = CacheConfig(max_batches=2, block_size=4, num_cpu_blocks=0, num_gpu_blocks=16,
                        max_prefill_token_num=budget, states_shapes=[((2,), torch.float32)] if hybrid else [],
                        num_state_caches=6,
                        prefill_save_alignment=8, mooncake_state_save_slots=2,
                        kv_transfer_config=KVTransferConfig(kv_connector='MooncakeStoreConnector',
                                                           kv_role='kv_producer'))
    return Scheduler(SchedulerConfig(max_batches=2, max_session_len=64), cache,
                     seq_meta=SequenceMeta(4, strategy=ARSequenceStrategy()))


def test_mooncake_aligned_prefill_runs_alone_and_reserves_only_its_chunk():
    scheduler = _make_mooncake_prefill_scheduler()
    cache = scheduler.cache_config
    short = scheduler.add_session(0).add_sequence([1] * 4)
    aligned = scheduler.add_session(1).add_sequence([2] * 20)

    # Both fit the token budget, but a non-final chunk needs its own forward.
    assert scheduler.schedule(is_prefill=True).running == [short]
    assert aligned.status == MessageStatus.WAITING
    assert aligned.num_blocks == 0
    scheduler.end_session(0)
    assert scheduler.schedule(is_prefill=True).running == [aligned]
    plan = plan_long_context_chunk(aligned, cache.max_prefill_token_num)
    assert plan.chunk_end == aligned.kv_token_limit == 16
    assert aligned.num_blocks == 4

    scheduler.activate_seqs([aligned])
    aligned.set_step(16)
    tail = plan_long_context_chunk(aligned, cache.max_prefill_token_num)
    assert tail.is_last_chunk
    assert tail.chunk_size == 4
    assert scheduler.reserve_long_context_chunk(aligned, tail.chunk_size, is_last_chunk=tail.is_last_chunk)
    assert aligned.kv_token_limit is None
    assert aligned.num_blocks == 5
    scheduler.shutdown()


@pytest.mark.parametrize(('history', 'budget', 'span', 'ends'), [
    (0, 32, None, (7,)),
    (0, 32, None, (8,)),
    (0, 32, None, (16, 20)),
    (16, 32, None, (20,)),
    (7, 32, None, (8, 9)),
    (0, 20, None, (16, 32, 48, 50)),
    (0, 6, None, (6, 8, 14, 16, 22, 24)),
    (7, 4, None, (8, 12, 16, 20)),
    (0, 8, (0, 12), (12, 16, 20)),
    (0, 10, (0, 23), (23, 40)),
])
def test_mooncake_chunk_estimate_matches_prefill_boundaries(history, budget, span, ends):
    scheduler = _make_mooncake_prefill_scheduler(budget)
    multimodals = {'image': [MultiModalData(torch.tensor([1]), *span)]} if span else None
    seq = scheduler.add_session(0).add_sequence([1] * ends[-1], multimodals=multimodals)
    seq.set_step(history)
    prefill = scheduler._prefill_scheduler
    chunk_limit = prefill._long_context_chunk_limit(seq)

    info = prefill_scheduler_module._PrefillReorderer(prefill)._get_reorder_info(seq)

    assert info.estimated_long_chunks == len(ends)
    assert info.prefill_token_count == ends[0] - history
    assert info.is_nonfinal_long_prefill == (len(ends) > 1)
    assert seq.num_history_ids == history
    assert seq.num_blocks == 0
    assert seq.kv_token_limit is None
    for end in ends:
        plan = plan_long_context_chunk(seq, chunk_limit)
        assert plan.chunk_end == end
        assert plan.is_last_chunk == (end == ends[-1])
        seq.set_step(end)
    scheduler.shutdown()


@pytest.mark.parametrize(('hybrid', 'embeddings'), [(False, False), (True, True)])
def test_mooncake_chunk_estimate_respects_alignment_gates(hybrid, embeddings):
    scheduler = _make_mooncake_prefill_scheduler(budget=20, hybrid=hybrid)
    input_embeddings = [InputEmbeddings(torch.zeros(1, 1).numpy(), 0, 1)] if embeddings else None
    seq = scheduler.add_session(0).add_sequence([1] * 50, input_embeddings=input_embeddings)

    info = prefill_scheduler_module._PrefillReorderer(scheduler._prefill_scheduler)._get_reorder_info(seq)

    assert info.estimated_long_chunks == 3  # Ordinary ends: 20, 40, 50.
    assert info.prefill_token_count == 20
    scheduler.shutdown()


@pytest.mark.parametrize(('policy', 'wait_seconds', 'expected_length'), [
    ('size', 0, 40),
    ('fifo', 0, 41),
    ('size', 1, 41),
])
def test_mooncake_chunk_estimate_preserves_size_fifo_and_aging(monkeypatch, policy, wait_seconds, expected_length):
    monkeypatch.setattr(prefill_scheduler_module.time, 'perf_counter', lambda: 100.0)
    scheduler = _make_mooncake_prefill_scheduler()
    prefill = scheduler._prefill_scheduler
    prefill._long_prefill_policy = policy
    prefill._long_prefill_aging_seconds_per_chunk = 0.01
    longer = scheduler.add_session(0).add_sequence([1] * 41)
    longer.arrive_time -= wait_seconds
    shorter = scheduler.add_session(1).add_sequence([2] * 40)

    output = scheduler.schedule(is_prefill=True, prefer_long_prefill=True)

    # Old estimates tie at two chunks; actual ends are (32, 40, 41) and (32, 40).
    expected = shorter if expected_length == 40 else longer
    assert output.running == [expected]
    assert expected.kv_token_limit == 32
    scheduler.shutdown()


def test_schedule_prefill_allocates_only_first_long_context_chunk():
    scheduler, block_size = _make_scheduler_for_long_context_chunks(num_gpu_blocks=2)
    long_seq = scheduler.add_session(100).add_sequence([1] * (block_size * 4))

    output = scheduler.schedule(is_prefill=True, prealloc_size=1)

    assert output.running == [long_seq]
    assert long_seq.status == MessageStatus.READY
    assert long_seq.kv_token_limit == block_size * 2
    assert long_seq.num_blocks == 2
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 0


def test_schedule_prefill_short_only_skips_long_waiter_without_mutation():
    scheduler, block_size = _make_scheduler_for_long_context_chunks(num_gpu_blocks=8)
    head_long = scheduler.add_session(100).add_sequence([1] * (block_size * 4))
    short_a = scheduler.add_session(101).add_sequence([2] * (block_size // 2))
    short_b = scheduler.add_session(102).add_sequence([3] * (block_size // 2))

    output = scheduler.schedule(is_prefill=True, allow_long_prefill=False)

    assert output.running == [short_a, short_b]
    assert head_long.status == MessageStatus.WAITING
    assert head_long.num_blocks == 0
    assert head_long.kv_token_limit is None
    assert short_a.status == MessageStatus.READY
    assert short_b.status == MessageStatus.READY

    short_a.session.remove_sequence(short_a)
    short_b.session.remove_sequence(short_b)
    next_output = scheduler.schedule(is_prefill=True)

    assert next_output.running == [head_long]
    assert head_long.status == MessageStatus.READY
    assert head_long.kv_token_limit == block_size * 2
    assert head_long.num_blocks == 2


def test_schedule_prefill_prefer_long_admits_oldest_long_waiter_first():
    scheduler, block_size = _make_scheduler_for_long_context_chunks(num_gpu_blocks=8)
    short_a = scheduler.add_session(100).add_sequence([1] * (block_size // 2))
    old_long = scheduler.add_session(101).add_sequence([2] * (block_size * 4))
    short_b = scheduler.add_session(102).add_sequence([3] * (block_size // 2))
    new_long = scheduler.add_session(103).add_sequence([4] * (block_size * 4))

    assert scheduler.has_waiting_long_prefill()

    output = scheduler.schedule(is_prefill=True, prefer_long_prefill=True)

    assert output.running == [old_long]
    assert old_long.status == MessageStatus.READY
    assert old_long.kv_token_limit == block_size * 2
    assert old_long.num_blocks == 2
    assert short_a.status == MessageStatus.WAITING
    assert short_a.num_blocks == 0
    assert short_b.status == MessageStatus.WAITING
    assert short_b.num_blocks == 0
    assert new_long.status == MessageStatus.WAITING
    assert new_long.num_blocks == 0
    assert new_long.kv_token_limit is None


def test_scheduler_reads_opt_ttft_env(monkeypatch):
    monkeypatch.setattr(prefill_scheduler_module._envs, 'opt_ttft_policy',
                        'fifo')
    monkeypatch.setattr(prefill_scheduler_module._envs, 'opt_ttft_aging_sec',
                        0.25)

    scheduler, _ = _make_scheduler_for_long_context_chunks(num_gpu_blocks=8)

    assert scheduler._prefill_scheduler._long_prefill_policy == 'fifo'
    assert scheduler._prefill_scheduler._long_prefill_aging_seconds_per_chunk == 0.25


def test_schedule_prefill_prefer_long_fifo_policy_keeps_oldest_huge_waiter_first():
    scheduler, block_size = _make_scheduler_for_long_context_chunks(num_gpu_blocks=8)
    scheduler._prefill_scheduler._long_prefill_policy = 'fifo'
    now = time.perf_counter()
    huge_long = scheduler.add_session(100).add_sequence([1] * (block_size * 16))
    huge_long.arrive_time = now - 1.0
    moderate_long = scheduler.add_session(101).add_sequence([2] * (block_size * 4))
    moderate_long.arrive_time = now

    output = scheduler.schedule(is_prefill=True, prefer_long_prefill=True)

    assert output.running == [huge_long]
    assert huge_long.status == MessageStatus.READY
    assert huge_long.kv_token_limit == block_size * 2
    assert huge_long.num_blocks == 2
    assert moderate_long.status == MessageStatus.WAITING
    assert moderate_long.num_blocks == 0
    assert moderate_long.kv_token_limit is None


def test_schedule_prefill_prefer_long_admits_smaller_long_waiter_first():
    scheduler, block_size = _make_scheduler_for_long_context_chunks(num_gpu_blocks=8)
    now = time.perf_counter()
    huge_long = scheduler.add_session(100).add_sequence([1] * (block_size * 16))
    huge_long.arrive_time = now - 1.0
    moderate_long = scheduler.add_session(101).add_sequence([2] * (block_size * 4))
    moderate_long.arrive_time = now
    short = scheduler.add_session(102).add_sequence([3] * (block_size // 2))

    output = scheduler.schedule(is_prefill=True, prefer_long_prefill=True)

    assert output.running == [moderate_long]
    assert moderate_long.status == MessageStatus.READY
    assert moderate_long.kv_token_limit == block_size * 2
    assert moderate_long.num_blocks == 2
    assert huge_long.status == MessageStatus.WAITING
    assert huge_long.num_blocks == 0
    assert huge_long.kv_token_limit is None
    assert short.status == MessageStatus.WAITING
    assert short.num_blocks == 0


def test_schedule_prefill_prefer_long_ages_huge_long_waiter():
    scheduler, block_size = _make_scheduler_for_long_context_chunks(num_gpu_blocks=8)
    scheduler._prefill_scheduler._long_prefill_aging_seconds_per_chunk = 0.01
    now = time.perf_counter()
    huge_long = scheduler.add_session(100).add_sequence([1] * (block_size * 16))
    huge_long.arrive_time = now - 1.0
    moderate_long = scheduler.add_session(101).add_sequence([2] * (block_size * 4))
    moderate_long.arrive_time = now

    output = scheduler.schedule(is_prefill=True, prefer_long_prefill=True)

    assert output.running == [huge_long]
    assert huge_long.status == MessageStatus.READY
    assert huge_long.kv_token_limit == block_size * 2
    assert huge_long.num_blocks == 2
    assert moderate_long.status == MessageStatus.WAITING
    assert moderate_long.num_blocks == 0
    assert moderate_long.kv_token_limit is None


def test_reserve_long_context_chunk_grows_one_chunk_at_a_time():
    scheduler, block_size = _make_scheduler_for_long_context_chunks(num_gpu_blocks=6)
    long_seq = scheduler.add_session(100).add_sequence([1] * (block_size * 5))

    output = scheduler.schedule(is_prefill=True, prealloc_size=1)
    assert output.running == [long_seq]
    assert long_seq.kv_token_limit == block_size * 2
    assert long_seq.num_blocks == 2

    scheduler.activate_seqs([long_seq])
    long_seq.set_step(block_size * 2)

    assert scheduler.reserve_long_context_chunk(long_seq, block_size * 2)
    assert long_seq.status == MessageStatus.RUNNING
    assert long_seq.kv_token_limit == block_size * 4
    assert long_seq.num_blocks == 4

    long_seq.set_step(block_size * 4)

    assert scheduler.reserve_long_context_chunk(long_seq, block_size, prealloc_size=1, is_last_chunk=True)
    assert long_seq.kv_token_limit is None
    assert long_seq.num_blocks == 6
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 0


def test_reserve_long_context_chunk_failure_preserves_committed_prefix():
    scheduler, block_size = _make_scheduler_for_long_context_chunks(num_gpu_blocks=2)
    long_seq = scheduler.add_session(100).add_sequence([1] * (block_size * 4))

    output = scheduler.schedule(is_prefill=True)
    assert output.running == [long_seq]
    scheduler.activate_seqs([long_seq])
    long_seq.set_step(block_size * 2)

    assert not scheduler.reserve_long_context_chunk(long_seq, block_size * 2)
    assert long_seq.status == MessageStatus.RUNNING
    assert long_seq.kv_token_limit == block_size * 2
    assert long_seq.num_blocks == 2


def test_reserve_last_long_context_chunk_failure_restores_chunk_limit():
    scheduler, block_size = _make_scheduler_for_long_context_chunks(num_gpu_blocks=3)
    long_seq = scheduler.add_session(100).add_sequence([1] * (block_size * 4))

    output = scheduler.schedule(is_prefill=True)
    assert output.running == [long_seq]
    scheduler.activate_seqs([long_seq])
    long_seq.set_step(block_size * 2)

    assert not scheduler.reserve_long_context_chunk(long_seq,
                                                    block_size * 2,
                                                    prealloc_size=1,
                                                    is_last_chunk=True)
    assert long_seq.status == MessageStatus.RUNNING
    assert long_seq.kv_token_limit == block_size * 2
    assert long_seq.num_blocks == 2
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 1


def test_scheduler_accepts_prefix_hit_that_starts_middle_long_context_chunk():
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
    block_size = 16
    seq_meta = SequenceMeta(block_size, strategy=ARSequenceStrategy())
    cache_config = CacheConfig(max_batches=1,
                               block_size=block_size,
                               num_cpu_blocks=0,
                               num_gpu_blocks=8,
                               max_prefill_token_num=block_size * 2,
                               enable_prefix_caching=True)
    scheduler_config = SchedulerConfig(max_batches=1,
                                       max_session_len=128,
                                       max_request_output_len=64,
                                       eviction_type='recompute')
    scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)

    cached = scheduler.add_session(0).add_sequence([1] * block_size + [2] * block_size)
    scheduler.block_manager.allocate(cached)
    scheduler.block_trie.allocate(cached)
    cached.state.stop()

    token_ids = [1] * block_size + [2] * block_size + [3] * block_size
    token_ids += [4] * block_size + [5] * block_size
    seq = scheduler.add_session(1).add_sequence(token_ids)

    output = scheduler.schedule(is_prefill=True)

    assert output.running == [seq]
    assert seq.num_history_ids == block_size * 2
    assert seq.num_token_ids == len(token_ids) - block_size * 2
    assert seq.cached_tokens == block_size * 2
    assert scheduler.block_trie.stats.num_query_tokens == len(token_ids)
    assert scheduler.block_trie.stats.num_hit_tokens == block_size * 2


def test_busy_prefill_budget_limits_allocation_and_chunk_input_together():
    from lmdeploy.pytorch.engine.inputs_maker import LongContextChunker

    scheduler, block_size = _make_scheduler_for_long_context_chunks(12)
    seq = scheduler.add_session(0).add_sequence(range(2 * block_size))
    assert not scheduler.has_waiting_long_prefill()
    assert scheduler.has_waiting_long_prefill(token_budget=block_size)
    assert scheduler.schedule(is_prefill=True, token_budget=block_size).running == [seq]
    chunker = LongContextChunker(2 * block_size)
    chunker.set_seq(seq, block_size)
    assert chunker.next_chunk_size()[0] == seq.kv_token_limit == block_size
    assert seq.num_blocks == 1
    assert scheduler.cache_config.max_prefill_token_num == 2 * block_size
    scheduler.shutdown()


def test_busy_budget_counts_all_short_prefill_rows():
    scheduler, block_size = _make_scheduler_for_long_context_chunks(12)
    first = scheduler.add_session(0).add_sequence(range(block_size))
    scheduler.add_session(1).add_sequence(range(block_size))
    assert scheduler.schedule(is_prefill=True, token_budget=block_size).running == [first]
    assert first.kv_token_limit is None
    scheduler.shutdown()


def _make_hybrid_inputs_maker(scheduler, busy_budget):
    from lmdeploy.pytorch.disagg.config import EngineRole
    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, InputsMakerConfig
    from lmdeploy.pytorch.strategies.ar.engine import AREngineStrategy
    from lmdeploy.pytorch.strategies.ar.model_agent import ARModelAgentStrategy
    from lmdeploy.pytorch.strategies.ar.sampling import ARSamplingStrategy

    cache = scheduler.cache_config
    scheduler.scheduler_config.prefill_interval = 1
    config = InputsMakerConfig(max_batches=cache.max_batches, max_prefill_token_num=cache.max_prefill_token_num,
                               role=EngineRole.Hybrid, block_size=cache.block_size, kernel_block_size=cache.block_size,
                               window_size=-1, enable_prefix_caching=False, prefix_cache_decode_state_interval=0,
                               interleaved_prefill_tokens=busy_budget, dp_prefill_period=4)
    return InputsMakerAsync(SimpleNamespace(device_type='cpu', forward_async=AsyncMock()), scheduler,
                            scheduler.state_checkpoints, SimpleNamespace(num_adapters=lambda: 0),
                            AREngineStrategy(scheduler.scheduler_config, cache), ARSamplingStrategy(0),
                            ARModelAgentStrategy(), config)


def _submit_round(maker):
    payload, rows = asyncio.run(maker.send_next_inputs())
    if payload is not None:
        maker.scheduler.activate_seqs(rows)
        maker.update_running_seqs(rows, payload['inputs'])
    return payload, rows


def test_scoring_prefill_skips_generation_and_admits_the_next_scorer():
    from lmdeploy.pytorch.messages import SamplingParam

    scheduler, _ = _make_prefix_cache_scheduler(max_batches=4)
    scoring = SamplingParam(max_new_tokens=0, num_logprobs=0, logprob_start_len=0)
    first = scheduler.add_session(0).add_sequence([1, 2], scoring)
    generate = scheduler.add_session(1).add_sequence([3, 4], SamplingParam(num_logprobs=2))
    second = scheduler.add_session(2).add_sequence([5, 6], scoring)

    assert scheduler.schedule(is_prefill=True).running == [first, second]
    assert generate.status == MessageStatus.WAITING and generate.num_blocks == 0
    assert scheduler.schedule(is_prefill=True).running == [generate]
    scheduler.shutdown()


@pytest.mark.parametrize('busy_budget', [0, 32])
def test_generation_and_input_scoring_use_separate_prefill_batches(busy_budget):
    from lmdeploy.pytorch.distributed import get_dist_manager
    from lmdeploy.pytorch.engine.engine_loop import EngineLoop
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.messages import SamplingParam
    from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent

    scheduler, _ = _make_prefix_cache_scheduler(max_batches=8, max_prefill_token_num=128,
                                                num_gpu_blocks=32, enable_prefix_caching=False)
    maker = _make_hybrid_inputs_maker(scheduler, busy_budget)
    scheduler.add_session(0).add_sequence([9])
    _submit_round(maker)  # Keep one decode row active.
    generate = scheduler.add_session(1).add_sequence(range(8), SamplingParam(max_new_tokens=4))
    longer = scheduler.add_session(2).add_sequence(range(116))
    score = scheduler.add_session(3).add_sequence(range(8), SamplingParam(
        max_new_tokens=0, num_logprobs=0, logprob_start_len=0))
    score.resp = SimpleNamespace(_input_logprobs=None)

    # Use a fixed CPU model output; keep the worker's scoring/sampling dispatch
    # and the engine's response and sequence updates.
    async def forward(inputs, cache_inputs=None, **_kwargs):
        logits = torch.zeros(1, inputs.input_ids.numel(), 8)
        logits[..., 7] = 1
        return {'hidden_states': logits}

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.dist_ctx = get_dist_manager().current_context()
    agent.rank = agent.dist_ctx.rank
    agent.cache_config = scheduler.cache_config
    agent.model_config = SimpleNamespace(enable_replayssm=False)
    agent.misc_config = SimpleNamespace(logprobs_mode='raw_logprobs')
    agent.kv_connector = agent.cache_engine = agent.memdecode_agent = agent.ssm_state_cursor = None
    agent.guided_decoding_manager = None
    agent.need_output = True
    agent.step_inputs = Mock()
    agent.agent_strategy = maker.model_agent_strategy
    agent.spec_agent = BaseSpecModelAgent(None, None, None, agent.agent_strategy, agent.misc_config, agent.dist_ctx)
    agent.async_forward = forward
    agent.get_logits = lambda hidden: hidden
    outputs = []
    agent._push_output = outputs.append

    for turn in range(2):
        maker.observe_dp_round(4 * turn + 3)
        payload, rows = _submit_round(maker)
        inputs = payload['inputs']
        asyncio.run(agent._async_step(**payload))
        output = outputs.pop()
        EngineLoop._append_input_logprobs(output, rows, inputs)
        scheduler.seq_meta.strategy.update_running(rows, output, inputs, payload['delta'])
        assert generate.generated_ids.tolist() == [7] and generate.status == MessageStatus.RUNNING
        if turn == 0:
            assert rows == ([generate] if busy_budget else [generate, longer])
            assert score.status == MessageStatus.WAITING and score.num_blocks == 0
        else:
            assert rows == [score]
    assert score.status == MessageStatus.STOPPED
    values, indices = zip(*score.resp._input_logprobs)
    assert list(indices) == [[i] for i in range(1, 8)]
    expected = torch.tensor([0.] * 7 + [1.]).log_softmax(0)[1:]
    torch.testing.assert_close(torch.tensor(values).flatten(), expected)
    scheduler.shutdown()


@pytest.mark.parametrize('busy_budget,chunk_lengths', [(0, [64]), (32, [32, 32])])
def test_chunking_preserves_stateful_logits_processor_first_token(monkeypatch, busy_budget, chunk_lengths):
    from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    scheduler, _ = _make_prefix_cache_scheduler(max_batches=4, max_prefill_token_num=128, num_gpu_blocks=32)
    maker = _make_hybrid_inputs_maker(scheduler, busy_budget)
    scheduler.add_session(0).add_sequence([7])
    _submit_round(maker)
    target = scheduler.add_session(1).add_sequence(range(64))
    calls = []

    def select_token(ids, scores):
        allowed = 0 if not calls else 1
        calls.append(allowed)
        scores.fill_(-float('inf'))
        scores[allowed] = 0
        return scores

    target.sampling_param.logits_processors = [select_token]
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.spec_agent = SimpleNamespace(is_enabled=lambda: False)
    agent.misc_config = SimpleNamespace(logprobs_mode='raw_logits')
    agent.guided_decoding_manager = None
    agent.agent_strategy = maker.model_agent_strategy
    # CPU tensors are already ready for Python callbacks.
    monkeypatch.setattr(FusedLogitsProcessor, '_wait_stream_once', AsyncMock())
    sizes = []
    call_counts = []
    for _ in range(4):  # Single-rank scheduling, with no DP round feedback.
        payload, rows = _submit_round(maker)
        if payload['inputs'] is None:
            continue
        assert rows == [target]
        inputs = payload['inputs']
        sizes.append(inputs.max_q_seqlen)
        ids, _, _, _ = asyncio.run(agent.async_sampling_logits(
            torch.zeros(1, 2), inputs, payload['extra_inputs'], payload['sampling_inputs']))
        call_counts.append(len(calls))
        if not inputs.is_chunk or inputs.is_last_chunk:
            assert ids.tolist() == [0]
            break
    assert call_counts == [0] * (len(chunk_lengths) - 1) + [1]
    assert sizes == chunk_lengths
    assert calls == [0]
    scheduler.shutdown()


@pytest.mark.parametrize('period,interval', [(4, 1), (0, 3)])
def test_protected_decode_submissions_count_toward_prefill_interval(period, interval):
    scheduler, _ = _make_prefix_cache_scheduler(max_batches=32, max_prefill_token_num=128, num_gpu_blocks=64)
    maker = _make_hybrid_inputs_maker(scheduler, busy_budget=32)
    maker.config.dp_prefill_period = period
    maker.config.prefill_interval = interval
    active = [scheduler.add_session(i).add_sequence([i]) for i in range(16)]
    _, rows = _submit_round(maker)
    assert rows == active
    waiter = scheduler.add_session(16).add_sequence([16])

    maker.observe_dp_round(40)
    maker.executor.forward_async.side_effect = RuntimeError('dispatch failed')
    with pytest.raises(RuntimeError, match='dispatch failed'):
        _submit_round(maker)
    assert maker._decode_count == 0
    maker.executor.forward_async.side_effect = None

    for upcoming in range(41, 45):
        maker.observe_dp_round(upcoming - 1)
        payload, rows = _submit_round(maker)
        if upcoming < 44:
            assert payload['delta'] is not None and rows == active
        else:
            assert payload['inputs'] is not None and rows == [waiter]
    scheduler.shutdown()


def test_cached_image_tail_preserves_the_active_long_prefill():
    scheduler, _ = _make_prefix_cache_scheduler(max_batches=4, max_prefill_token_num=128, num_gpu_blocks=40)
    maker = _make_hybrid_inputs_maker(scheduler, busy_budget=32)

    def image_prefix():
        return {'image': [MultiModalData(torch.tensor([1]), start=0, end=64)]}

    # Keep a decode row runnable and its 64-token image prefix available in the trie.
    decode = scheduler.add_session(0).add_sequence([1] * 64 + [2], multimodals=image_prefix())
    _submit_round(maker)
    decode.update_token_ids(torch.tensor([3]), mode=UpdateTokenMode.PREFILL)
    owner = scheduler.add_session(1).add_sequence(range(320))
    maker.observe_dp_round(3)
    first, rows = _submit_round(maker)
    assert rows == [owner] and first['inputs'].is_first_chunk
    assert owner.num_token_ids == 288

    sibling = scheduler.add_session(2).add_sequence([1] * 64 + [4] * 64, multimodals=image_prefix())
    _, rows = _submit_round(maker)
    assert rows == [decode]
    maker.observe_dp_round(7)
    tail, rows = _submit_round(maker)
    assert rows == [sibling] and sibling.cached_tokens == 64
    assert not tail['inputs'].is_chunk and tail['inputs'].max_q_seqlen == 64
    assert maker.long_context_chunker.seq is owner

    chunks = [first['inputs'].input_ids.flatten().tolist()]
    for _ in range(4 * 9):  # nine remaining 32-token chunks, one every four rounds
        payload, rows = _submit_round(maker)
        inputs = payload['inputs']
        if inputs is not None:
            assert rows == [owner]
            chunks.append(inputs.input_ids.flatten().tolist())
            if inputs.is_last_chunk:
                break
    assert [token for chunk in chunks for token in chunk] == list(range(320))
    assert owner in maker.running_seqs and not maker.long_context_chunker.enabled()
    scheduler.shutdown()


def test_interleaved_long_prompt_finishes_with_decode_and_new_arrivals():
    scheduler, block = _make_scheduler_for_long_context_chunks(num_gpu_blocks=64)
    maker = _make_hybrid_inputs_maker(scheduler, block)
    decode = scheduler.add_session(0).add_sequence([0])
    _submit_round(maker)
    old = scheduler.add_session(1).add_sequence(range(3 * block))
    chunks = []
    decode_rounds = 0
    for turn in range(1, 80):
        # Model delayed feedback: each selection misses the shared phase.
        maker.observe_dp_round(4 * turn)
        size = 4 * block if turn % 2 else 1
        scheduler.add_session(turn + 1).add_sequence(range(size))
        payload, rows = _submit_round(maker)
        inputs = payload['inputs']
        if inputs is None:
            assert decode in rows and payload['delta'] is not None
            decode.update_token_ids(torch.tensor([1]), mode=UpdateTokenMode.DECODE)
            decode_rounds += 1
        elif old in rows:
            assert decode_rounds >= 4
            decode_rounds = 0
            chunks.append(inputs.input_ids.flatten().tolist())
            if inputs.is_last_chunk:
                break
        else:
            assert all(seq.num_token_ids == 1 for seq in rows)
            for seq in rows:
                scheduler.end_session(seq.session_id)
    assert chunks == [list(range(start, start + block)) for start in range(0, 3 * block, block)]
    scheduler.shutdown()


@pytest.mark.parametrize('prefetch', [False, True])
def test_preempted_last_decode_releases_the_next_prefill_budget(prefetch):
    scheduler, block = _make_scheduler_for_long_context_chunks(num_gpu_blocks=2)
    maker = _make_hybrid_inputs_maker(scheduler, block)
    decode = scheduler.add_session(0).add_sequence(range(2 * block - 1))
    _submit_round(maker)
    decode.update_token_ids(torch.tensor([1]), mode=UpdateTokenMode.PREFILL)
    waiter = scheduler.add_session(1).add_sequence(range(3 * block))
    maker.observe_dp_round(4)
    if prefetch:
        assert asyncio.run(maker.prefetch_next_inputs()) == (None, None)
        assert decode.status == MessageStatus.WAITING
        maker.preempt_invalid_decode_seqs()
    payload, rows = _submit_round(maker)
    assert not maker.to_evict_seqs
    assert rows == [waiter]
    assert payload['inputs'].max_q_seqlen == 2 * block
    scheduler.shutdown()


@pytest.mark.parametrize('start_busy,budget_enabled', [(True, True), (False, True), (True, False)])
def test_chunk_chain_budget_survives_load_changes(start_busy, budget_enabled):
    scheduler, block = _make_scheduler_for_long_context_chunks(num_gpu_blocks=32)
    maker = _make_hybrid_inputs_maker(scheduler, block if budget_enabled else 0)
    if start_busy:
        decode = scheduler.add_session(0).add_sequence([0])
        _submit_round(maker)
    seq = scheduler.add_session(1).add_sequence(range(5 * block))
    maker.observe_dp_round(3 if budget_enabled else 4)
    first, rows = _submit_round(maker)
    initial_budget = block if start_busy and budget_enabled else 2 * block
    assert rows == [seq] and first['inputs'].max_q_seqlen == initial_budget
    if start_busy:
        scheduler.end_session(decode.session_id)
    else:
        decode = scheduler.add_session(0).add_sequence([0])
        scheduler.activate_seqs(scheduler.schedule(is_prefill=True).running)
        maker.update_running_seqs([decode], SimpleNamespace(is_chunk=False))
    maker.observe_dp_round(7)
    # The existing chunk policy gives any runnable decode a turn first.
    payload, rows = _submit_round(maker)
    if payload['inputs'] is None:
        assert rows == [decode]
        maker.observe_dp_round(11)
        payload, rows = _submit_round(maker)
    assert rows == [seq] and payload['inputs'].max_q_seqlen == initial_budget
    scheduler.end_session(seq.session_id)
    replacement = scheduler.add_session(2).add_sequence(range(5 * block))
    maker.observe_dp_round(15)
    payload, rows = _submit_round(maker)
    assert rows == [replacement]
    assert payload['inputs'].max_q_seqlen == (block if budget_enabled and not start_busy else 2 * block)
    scheduler.shutdown()


def test_prefill_reserves_one_block_per_decoding_sequence():
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy

    block_size = 4
    seq_meta = SequenceMeta(block_size, strategy=ARSequenceStrategy())
    cache_config = CacheConfig(
        max_batches=4,
        block_size=block_size,
        num_cpu_blocks=4,
        num_gpu_blocks=3,
        enable_prefix_caching=False,
    )
    scheduler_config = SchedulerConfig(max_batches=4, max_session_len=128)
    scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)

    # First sequence arrives on an idle engine (reserve=0): admitted using 1 block.
    decoding = scheduler.add_session(1).add_sequence([1] * block_size)
    assert scheduler.schedule(is_prefill=True).running == [decoding]
    scheduler.activate_seqs([decoding])
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 2

    # Second sequence needs 2 blocks; admitting it would leave 0 free blocks for
    # the active decoding sequence, so it must wait.
    waiter = scheduler.add_session(2).add_sequence([2] * (2 * block_size))
    assert scheduler.schedule(is_prefill=True).running == []
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 2

    # Active decoding sequence can now grow by 1 block without preemption.
    assert scheduler.schedule_running([decoding], num_required_tokens=1) == [True]
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 1

    # Once the decoding sequence finishes, reserve returns to 0 and waiter fits.
    scheduler.end_session(1)
    assert scheduler.schedule(is_prefill=True).running == [waiter]


def test_prefill_with_no_decoding_sequences_can_use_full_pool():
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy

    block_size = 4
    seq_meta = SequenceMeta(block_size, strategy=ARSequenceStrategy())
    cache_config = CacheConfig(
        max_batches=4,
        block_size=block_size,
        num_cpu_blocks=4,
        num_gpu_blocks=2,
        enable_prefix_caching=False,
    )
    scheduler_config = SchedulerConfig(max_batches=4, max_session_len=128)
    scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)

    seq = scheduler.add_session(1).add_sequence([1] * (2 * block_size))
    assert scheduler.schedule(is_prefill=True).running == [seq]
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 0


def test_prefill_reserve_keeps_stopped_blocks_when_unmet():
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy

    block_size = 4
    seq_meta = SequenceMeta(block_size, strategy=ARSequenceStrategy())
    cache_config = CacheConfig(
        max_batches=4,
        block_size=block_size,
        num_cpu_blocks=4,
        num_gpu_blocks=3,
        enable_prefix_caching=False,
    )
    scheduler_config = SchedulerConfig(max_batches=4, max_session_len=128)
    scheduler = Scheduler(scheduler_config=scheduler_config, cache_config=cache_config, seq_meta=seq_meta)

    decoding = scheduler.add_session(1).add_sequence([1] * block_size)
    stopped = scheduler.add_session(2).add_sequence([2] * block_size)
    assert scheduler.schedule(is_prefill=True).running == [decoding, stopped]
    scheduler.activate_seqs([decoding, stopped])
    stopped.state.stop()
    assert len(stopped.logical_blocks) == 1

    # Waiter needs 2 blocks + 1 decode reserve = 3 blocks, but total free + stopped
    # is only 2 blocks. Stopped sequence must not be evicted for a doomed admission.
    waiter = scheduler.add_session(3).add_sequence([3] * (2 * block_size))
    assert scheduler.schedule(is_prefill=True).running == []
    assert len(stopped.logical_blocks) == 1
    assert waiter.status == MessageStatus.WAITING
