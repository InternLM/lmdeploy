# Copyright (c) OpenMMLab. All rights reserved.
"""Host-side ownership, tentative matches and the 128-token checkpoint
protocol."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
from lmdeploy.pytorch.configurations.deepseek_v41 import update_cache_config
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
from lmdeploy.pytorch.messages import SequenceMeta, UpdateTokenMode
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


def _scheduler(policy=HOT, mode='compact', slots=4, num_gpu_blocks=32):
    cfg = CacheConfig(max_batches=2, block_size=64, num_cpu_blocks=0, num_gpu_blocks=num_gpu_blocks,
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


def test_approx_replay_truncates_cached_r3_at_compute_start(monkeypatch):
    """Under approximate replay, cached R3 rows stop at compute_start so
    recomputed tokens [compute_start, accepted_step) are never duplicated."""
    monkeypatch.setenv('LMDEPLOY_V41_ALLOW_APPROX_REPLAY_IN_EXACT', '1')
    scheduler = _scheduler(policy=HOT, mode='compact', slots=4)
    assert scheduler.cache_config.swa_allow_approx_in_exact

    def make_r3(start: int, end: int) -> np.ndarray:
        pos = np.arange(start, end, dtype=np.int32)
        return np.broadcast_to(pos[:, None, None], (end - start, 2, 2)).copy()

    # 1. Seed a 256-token KV prefix with position-tagged R3 rows, without Hot SWA.
    seq1 = scheduler.add_session(1).add_sequence(list(range(256)))
    seq1.sampling_param.return_routed_experts = True
    scheduler.block_manager.allocate(seq1)
    seq1.append_routed_experts(make_r3(0, 256))
    seq1.set_step(256)
    scheduler.block_trie.allocate(seq1)
    scheduler.end_session(1)

    # 2. Request 384 tokens: KV hits 256, Hot SWA misses -> compute_start=128.
    seq2 = scheduler.add_session(2).add_sequence(list(range(384)))
    seq2.sampling_param.return_routed_experts = True
    scheduler.block_trie.match(seq2)
    assert seq2.num_blocks == 4
    assert seq2.prefix_cache.trie_cursor.prefix_len == 256
    assert seq2.prefix_cache.swa_write_floor == 256
    assert seq2.prefix_cache.swa_kv_floor == 128
    assert seq2.num_history_ids == 128
    assert seq2.num_token_ids == 256
    assert np.array_equal(seq2.all_routed_experts.get_real(), make_r3(0, 128))

    # Forward computes [128, 384) and emits the first generated token.
    scheduler.block_manager.allocate(seq2)
    seq2.update_token_ids([384], mode=UpdateTokenMode.PREFILL, routed_experts=make_r3(128, 384))
    assert np.array_equal(seq2.all_routed_experts.get_real(), make_r3(0, 384))
    assert np.array_equal(seq2.routed_experts, make_r3(0, 384))

    # Commit the newly computed [256, 384) blocks and publish Hot SWA at 384.
    scheduler.block_trie.allocate(seq2)
    node_384 = seq2.prefix_cache.trie_cursor
    assert node_384.prefix_len == 384
    hot = scheduler.hot_swa
    hot.index.publish(hot.index.reserve(node_384))
    scheduler.end_session(2)

    # 3. Subsequent prefix hit on 0..383 (Hot SWA hit) must replay exact positions 0..383.
    seq3 = scheduler.add_session(3).add_sequence(list(range(512)))
    seq3.sampling_param.return_routed_experts = True
    scheduler.block_trie.match(seq3)
    assert seq3.num_blocks == 6
    assert seq3.num_history_ids == 384
    assert np.array_equal(seq3.all_routed_experts.get_real(), make_r3(0, 384))
    seq3.update_token_ids([512], mode=UpdateTokenMode.PREFILL, routed_experts=make_r3(384, 512))
    assert np.array_equal(seq3.routed_experts, make_r3(0, 512))
    scheduler.end_session(3)

    # 4. Subsequent Hot SWA miss (KV hit 384, compute_start=256) also stays position-aligned.
    hot.index.discard(node_384)
    seq4 = scheduler.add_session(4).add_sequence(list(range(512)))
    seq4.sampling_param.return_routed_experts = True
    scheduler.block_trie.match(seq4)
    assert seq4.num_blocks == 6
    assert seq4.num_history_ids == 256
    assert np.array_equal(seq4.all_routed_experts.get_real(), make_r3(0, 256))
    seq4.update_token_ids([512], mode=UpdateTokenMode.PREFILL, routed_experts=make_r3(256, 512))
    assert np.array_equal(seq4.routed_experts, make_r3(0, 512))
    scheduler.end_session(4)


def test_hot_swa_pinned_leaf_preserves_unrelated_prefix_on_unsatisfiable_admission():
    """Unsatisfiable admission caused by a Hot-SWA-pinned leaf must not evict
    an unrelated evictable prefix, and must succeed once the pin releases."""
    scheduler = _scheduler(policy=HOT, mode='compact', slots=4, num_gpu_blocks=10)
    trie = scheduler.block_trie
    hot = scheduler.hot_swa

    # Prefix A: 4 blocks (256 tokens), Hot-SWA-pinned at leaf node_a.
    seq_a = scheduler.add_session(1).add_sequence([1000 + i for i in range(256)])
    scheduler.block_manager.allocate(seq_a)
    trie.allocate(seq_a)
    ids_a = seq_a.logical_blocks.get_real_blocks().copy()
    node_a = seq_a.prefix_cache.trie_cursor
    slot_a = hot.index.reserve(node_a)
    hot.index.publish(slot_a)
    assert hot.index.lookup(node_a, pin=True) == slot_a
    assert hot.index.is_pinned(node_a)
    scheduler.end_session(1)

    # Prefix B: unrelated 4 blocks (256 tokens), completely unpinned and evictable.
    seq_b = scheduler.add_session(2).add_sequence([2000 + i for i in range(256)])
    scheduler.block_manager.allocate(seq_b)
    trie.allocate(seq_b)
    ids_b = seq_b.logical_blocks.get_real_blocks().copy()
    node_b = seq_b.prefix_cache.trie_cursor
    scheduler.end_session(2)

    assert scheduler.block_manager.get_num_free_gpu_blocks() == 2
    assert trie.can_evict(4, {})
    assert not trie.can_evict(5, {})

    # Incoming request needs 7 blocks (missing 5 > 4 evictable while node_a is pinned).
    seq_c = scheduler.add_session(3).add_sequence([3000 + i for i in range(448)])
    assert scheduler.block_manager.num_required_blocks(seq_c) == 7
    assert not scheduler.eviction_helper.try_make_capacity_for(
        seq_c, [], 0, require_runtime_state=False, require_all_blocks=True
    )

    # Unrelated evictable prefix B must remain completely intact (0 blocks evicted).
    assert scheduler.block_manager.get_num_free_gpu_blocks() == 2
    assert node_b.is_attached() and node_b in trie._kv_lifecycle.leaves
    assert (trie.allocator.get_ref_count(ids_b) == 1).all()
    assert (trie.allocator.get_ref_count(ids_a) == 1).all()
    assert trie._kv_evicted_blocks == 0

    # Once the Hot SWA pin releases, feasibility flips True and admission succeeds.
    hot.index.unpin(slot_a)
    assert not hot.index.is_pinned(node_a)
    assert trie.can_evict(5, {})
    assert scheduler.eviction_helper.try_make_capacity_for(
        seq_c, [], 0, require_runtime_state=False, require_all_blocks=True
    )
    assert scheduler.block_manager.get_num_free_gpu_blocks() >= 7
    scheduler.end_session(3)
