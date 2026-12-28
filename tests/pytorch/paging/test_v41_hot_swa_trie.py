# Copyright (c) OpenMMLab. All rights reserved.
"""Host-side ownership, tentative matches and the 128-token checkpoint
protocol."""
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
from lmdeploy.pytorch.configurations.deepseek_v41 import update_cache_config
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
from lmdeploy.pytorch.messages import SequenceMeta
from lmdeploy.pytorch.paging.block_trie.hot_swa import HotSWAIndex, bounded_store_step, max_hit_tokens, requires_exact
from lmdeploy.pytorch.paging.block_trie.node import Node
from lmdeploy.pytorch.paging.prefill_scheduler import _TentativePrefixMatch
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy

HOT = 'hot_swa_plus_bounded_replay'
ALWAYS = 'always_bounded_replay'


@pytest.mark.parametrize('policy', ['exact', HOT, ALWAYS])
@pytest.mark.parametrize('length,exact,bounded', [
    (128, 0, 0), (200, 128, 0), (256, 128, 128), (260, 256, 128), (384, 256, 256),
])
def test_match_cap(policy, length, exact, bounded):
    assert max_hit_tokens(length, policy) == (exact if policy == 'exact' else bounded)
    assert max_hit_tokens(length, policy, lookahead=length) == 0


def test_ttl_lru_pins():
    now = [0.]
    index = HotSWAIndex(2, 180., clock=lambda: now[0])
    root = Node(-1, -1, None)
    nodes = [Node(i, i, None, prefix_len=128, adapter_name=str(i)) for i in range(4)]
    for node in nodes:
        node.attach_to(root)
    a, b, c, d = nodes
    first = index.reserve(a)
    assert index.lookup(a) is None and index.is_pinned(a)
    index.publish(first)
    second = index.reserve(b)
    index.publish(second)
    now[0] = 10
    assert index.lookup(a) == first
    assert index.reserve(c) == second
    assert index.reserve(d) is None
    assert index.hot_swa_lru_evictions == 1
    index.publish(second)
    index.unpin(first)
    now[0] = 190
    assert index.lookup(a) == first  # Sliding TTL is inclusive at 180 s.
    now[0] = 191
    assert index.reserve(d) == second
    assert index.hot_swa_ttl_evictions == 1
    assert index.hot_swa_lru_evictions == 1
    index.unpin(first)
    now[0] = 371
    assert index.lookup(a) is None
    assert index.hot_swa_ttl_evictions == 2
    index.clear()
    assert len(index.free) == 2 and not index.entries


def _scheduler(policy=HOT, mode='compact', slots=4):
    cfg = CacheConfig(max_batches=2, block_size=64, num_cpu_blocks=0, num_gpu_blocks=32,
                      states_shapes=[((144, 584), torch.float8_e4m3fn)], num_state_caches=4,
                      enable_prefix_caching=True, swa_recovery_policy=policy,
                      encoder_swa_bounded_replay=mode, hot_swa_pool_slots=slots)
    update_cache_config(cfg)
    scheduler_cfg = SchedulerConfig(max_batches=2, max_session_len=2048, max_request_output_len=64,
                                    eviction_type='recompute')
    return Scheduler(scheduler_cfg, cfg, seq_meta=SequenceMeta(64, strategy=ARSequenceStrategy()))


def _seed(scheduler, length=256, hot_step=0):
    seq = scheduler.add_session(1).add_sequence(list(range(length)))
    scheduler.block_manager.allocate(seq)
    scheduler.block_trie.allocate(seq)
    ids = seq.logical_blocks.get_real_blocks().copy()
    node = seq.prefix_cache.trie_cursor
    if hot_step:
        hot = scheduler.hot_swa
        target = scheduler.state_checkpoints._find_checkpoint_node(seq, hot_step)
        hot.index.publish(hot.index.reserve(target))
    scheduler.end_session(1)
    return ids, node


@pytest.mark.parametrize('policy,mode,hot_step,matched,start', [
    (HOT, 'compact', 256, 256, 256),
    (HOT, 'compact', 0, 256, 128),
    (HOT, 'mask', 0, 256, 128),
    (HOT, 'off', 128, 128, 128),
    (HOT, 'off', 0, 0, 0),
    (ALWAYS, 'compact', 0, 256, 128),
    (ALWAYS, 'off', 0, 0, 0),
])
def test_hit_miss_and_tentative_rollback(policy, mode, hot_step, matched, start):
    scheduler = _scheduler(policy, mode)
    ids, node = _seed(scheduler, hot_step=hot_step)
    seq = scheduler.add_session(2).add_sequence(list(range(384)))
    trie = scheduler.block_trie
    tentative = _TentativePrefixMatch(seq, trie, scheduler.block_manager, is_ssm=True, preserve_existing_state=False)
    tentative.match()
    assert seq.num_blocks == matched // 64
    assert seq.num_history_ids == start
    assert seq.prefix_cache.swa_write_floor == matched
    assert seq.prefix_cache.swa_kv_floor == (start if start < matched else 0)
    assert seq.prefix_cache.trie_cursor.prefix_len == matched
    assert (seq.logical_blocks.get_real_blocks() == ids[:matched // 64]).all()
    if hot_step:
        assert seq.prefix_cache.hot_swa_restore[1] == hot_step
        assert scheduler.hot_swa.index.is_pinned(seq.prefix_cache.trie_cursor)
    if start < matched:
        assert seq.prefix_cache.trie_cursor is node
        assert scheduler.hot_swa.index.encoder_bounded_replays == 1
    assert scheduler.block_manager.num_required_blocks(seq) == (384 - matched) // 64
    tentative.rollback('test')
    assert scheduler.hot_swa.index.encoder_bounded_replays == 0
    assert scheduler.hot_swa.index.hot_swa_hits == scheduler.hot_swa.index.hot_swa_misses == 0
    assert seq.num_history_ids == seq.num_blocks == 0
    assert seq.prefix_cache.hot_swa_restore is None
    assert seq.prefix_cache.swa_write_floor == seq.prefix_cache.swa_kv_floor == 0
    assert all(e.pin_count == 0 for e in scheduler.hot_swa.index.entries.values())
    assert trie.stats.num_hit_tokens == 0
    assert (trie.allocator.get_ref_count(ids) == 1).all()


@pytest.mark.parametrize('flag', ['return_routed_experts', 'logprob_start_pos', 'return_ce_loss', 'require_all_logits'])
def test_request_exact_guard(flag):
    obj = SimpleNamespace(**{flag: 0 if flag == 'logprob_start_pos' else True})
    assert requires_exact(obj)
    assert not requires_exact(obj, allow_approx=True)
    scheduler = _scheduler()
    _seed(scheduler, hot_step=256)
    seq = scheduler.add_session(2).add_sequence(list(range(384)))
    if flag == 'logprob_start_pos':
        seq.sampling_param.num_logprobs = 1
        seq.sampling_param.logprob_start_len = 300
    elif flag == 'require_all_logits':
        seq.sampling_param.out_logits = True
    elif flag == 'return_ce_loss':
        seq.sampling_param.out_ce_loss = True
    else:
        seq.sampling_param.return_routed_experts = True
    scheduler.block_trie.match(seq)
    assert seq.num_history_ids == 0 and seq.num_blocks == 0


def test_prefill_publication_and_terminal_hold():
    scheduler = _scheduler()
    hot = scheduler.hot_swa
    seq = scheduler.add_session(1).add_sequence(list(range(260)))
    assert scheduler.schedule(is_prefill=True).running == [seq]
    runtime = seq.logical_state
    inputs = SimpleNamespace(is_chunk=True, is_first_chunk=True, is_last_chunk=False, is_dummy=False,
                             seq_length=torch.tensor([128]))
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = scheduler.cache_config
    maker._set_swa_prefill(inputs, [seq])
    partial = InputsMakerAsync._plan_hot_swa(hot, [seq], inputs, None)
    assert partial.hot_swa_write_slots == (runtime,) and not partial.hot_swa_commit_plan
    inputs.is_last_chunk = True
    inputs.is_first_chunk = False
    seq.set_step(128)
    inputs.seq_length = torch.tensor([132])
    maker._set_swa_prefill(inputs, [seq])
    assert seq.prefix_cache.swa_prefill_entry_pos == 0
    plan = InputsMakerAsync._plan_hot_swa(hot, [seq], inputs, None)
    node = seq.prefix_cache.trie_cursor
    assert node.prefix_len == 256 and hot.index.lookup(node) is None
    hot.dispatched(plan.hot_swa_commit_plan, ())
    assert hot.index.lookup(node, pin=False) is not None
    assert scheduler.state_manager.get_num_allocated_checkpoint_states() == 0
    scheduler.end_session(1)

    seq = scheduler.add_session(2).add_sequence(list(range(384)))
    assert scheduler.schedule(is_prefill=True).running == [seq]
    assert seq.num_history_ids == 256
    inputs.is_first_chunk = True
    maker._set_swa_prefill(inputs, [seq])
    plan = InputsMakerAsync._plan_hot_swa(hot, [seq], inputs, None)
    assert plan.hot_swa_restore_plan == ((hot.index.entries[node].slot, seq.logical_state, 256),)
    hot.dispatched(plan.hot_swa_commit_plan, plan.hot_swa_restore_plan)
    seq.set_step(384)
    seq.prefix_cache.swa_replica_step = 384
    terminal = seq.prefix_cache.trie_cursor
    scheduler.end_session(2)
    assert len(hot.pending) == 1 and scheduler.has_unfinished()
    assert scheduler.state_manager.get_num_runtime_states() == 1
    assert hot.index.is_pinned(terminal)
    flush = InputsMakerAsync._plan_hot_swa(hot, [], None, None)
    hot.dispatched(flush.hot_swa_flush_plan, ())
    assert scheduler.state_manager.get_num_runtime_states() == 0
    assert hot.index.lookup(terminal, pin=False) is not None
    assert scheduler.block_trie.evict(1) == 1
    assert terminal not in hot.index.entries
    scheduler.reset_cache_after_worker_drain()
    assert not hot.index.entries


@pytest.mark.parametrize('action', ['stop', 'end', 'preempt'])
def test_terminal_flush_without_next_model_step(action):
    import asyncio

    scheduler = _scheduler()
    seq = scheduler.add_session(1).add_sequence(list(range(260)))
    scheduler.schedule(is_prefill=True)
    seq.state.activate()
    seq.set_step(256)
    seq.prefix_cache.swa_replica_step = 256
    node = seq.prefix_cache.trie_cursor
    runtime = seq.logical_state
    if action == 'stop':
        scheduler.stop_session(1)
    elif action == 'preempt':
        scheduler.preempt_seqs([seq])
    scheduler.end_session(1)
    hot = scheduler.hot_swa
    assert len(hot.pending) == 1 and hot.index.is_pinned(node)
    assert scheduler.state_manager.get_num_runtime_states() == 1

    async def submit(payload):
        assert payload['inputs'] is payload['delta'] is None
        assert payload['cache_inputs'].hot_swa_flush_plan[0][0] == runtime
        assert scheduler.state_manager.get_num_runtime_states() == 1
        assert hot.index.lookup(node) is None

    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(hot_swa_enabled=True, enable_decode_checkpoints=False, interleaved_prefill_tokens=0)
    maker.scheduler = scheduler
    maker.do_prefill = lambda: False
    maker._make_forward_inputs = lambda *_: None
    maker.executor = SimpleNamespace(forward_async=submit)
    _, running = asyncio.run(maker.send_next_inputs())
    assert running == []
    assert scheduler.state_manager.get_num_runtime_states() == 0
    assert hot.index.lookup(node, pin=False) is not None
    assert not hot.pending and not hot.retained


def test_ragged_host_prefill_metadata():
    scheduler = _scheduler()
    _seed(scheduler)
    seqs = [scheduler.add_session(i + 2).add_sequence(list(range(n))) for i, n in enumerate((128, 200, 384))]
    for seq in seqs:
        scheduler.block_trie.match(seq)
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = scheduler.cache_config
    packet = SimpleNamespace(seq_length=torch.tensor([s.num_token_ids for s in seqs]))
    maker._set_swa_prefill(packet, seqs)
    assert packet.swa_attach_pos.tolist() == [0, 128, 256]
    assert packet.swa_attach_pos.dtype == torch.int64
    assert packet.swa_kv_floor.tolist() == [0, 0, 128]
    assert packet.swa_write_floor.tolist() == [0, 0, 256]
    assert packet.swa_skip_lengths == (0, 0, 128)
    assert packet.swa_sum_uncompressed_kv == 128 + 200 + 256
    assert packet.swa_q_lengths == (128, 200, 256)
    assert not packet.swa_force_exact


def test_resume_bounded_swa_below_alignment_clamps_to_zero():
    """Defensive clamp prevents negative step when step < swa_alignment."""
    from lmdeploy.pytorch.paging.kv_load_coordinator import KVLoadCoordinator

    scheduler = _scheduler()
    seq = scheduler.add_session(7).add_sequence(list(range(384)))
    coord = KVLoadCoordinator(
        lookup_enabled=False,
        connector=None,
        block_manager=scheduler.block_manager,
        block_trie=scheduler.block_trie,
        sessions=scheduler.sessions,
        cache_config=scheduler.cache_config,
    )
    coord._resume_bounded_swa(seq, 64, scheduler.cache_config)
    assert seq.prefix_cache.swa_kv_floor == 0
    assert seq.prefix_cache.swa_write_floor == 0
    assert seq.prefix_cache.swa_decoder_start == 0
    assert seq.num_history_ids == 0
    assert seq.num_token_ids == 384

    # bounded_store_step also enforces at least swa_alignment even if lookup_alignment is smaller.
    sub_aligned_cfg = SimpleNamespace(
        encoder_swa_bounded_replay='compact',
        swa_allow_approx_in_exact=False,
        swa_recovery_policy=HOT,
        prefix_cache_token_lookahead=0,
        lookup_alignment=64,
        swa_alignment=128,
    )
    assert bounded_store_step(seq, sub_aligned_cfg, 64) == 0
    assert bounded_store_step(seq, sub_aligned_cfg, 192) == 128
