# Copyright (c) OpenMMLab. All rights reserved.
"""Gate-2 regression cases spanning scheduler, dispatch and worker
ownership."""
import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from lmdeploy.pytorch.consts import V41_WINDOW_KV_CACHE_NAME
from lmdeploy.pytorch.engine.engine import Engine
from lmdeploy.pytorch.engine.engine_loop import EngineLoop
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, BatchedOutputs
from lmdeploy.pytorch.engine.request import RequestManager, RequestType
from lmdeploy.pytorch.engine.weight_update import WeightUpdateRejected, reduce_worker_status
from lmdeploy.pytorch.messages import MessageStatus, SamplingParam, UpdateTokenMode
from lmdeploy.pytorch.model_inputs import ModelInputs
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs, ARSpecExtraOutputs
from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs
from tests.pytorch.kv_connector.test_v41_mooncake_4owner_replay import _cache as _base_cache
from tests.pytorch.kv_connector.test_v41_mooncake_4owner_replay import _complete, _inputs, _issue, _paging
from tests.pytorch.paging.test_v41_hot_swa_trie import HOT, _seed
from tests.pytorch.paging.test_v41_hot_swa_trie import _scheduler as _base_scheduler


def _scheduler(policy=HOT, mode='compact', slots=4):
    return _base_scheduler(policy=policy, mode=mode, slots=slots)


def _cache(policy=HOT, **kwargs):
    return _base_cache(policy=policy, **kwargs)


def _maker(scheduler):
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = scheduler.cache_config
    maker.scheduler = scheduler
    maker.executor = SimpleNamespace(device_type='cuda')
    maker.kernel_blocks_per_kv = 1
    return maker


def _prefill(maker, seq):
    inputs = SimpleNamespace(
        is_decoding=False,
        is_dummy=False,
        is_chunk=False,
        is_first_chunk=True,
        is_last_chunk=True,
        seq_length=torch.tensor([seq.num_token_ids]),
        swa_seed_replica=False,
        log_info=lambda: 'test prefill',
    )
    maker._set_swa_prefill(inputs, [seq])
    return inputs


def test_preemption_recomputes_replica_identity():
    scheduler = _scheduler()
    hot = scheduler.hot_swa
    seq = scheduler.add_session(1).add_sequence(range(200))
    scheduler.schedule(is_prefill=True)
    seq.state.activate()
    maker = _maker(scheduler)
    plan = maker._plan_hot_swa(hot, [seq], _prefill(maker, seq), None)
    hot.dispatched(plan.hot_swa_commit_plan, ())
    old = scheduler.state_checkpoints._find_checkpoint_node(seq, 128)
    assert hot.index.lookup(old, pin=False) is not None
    seq.update_token_ids([200], mode=UpdateTokenMode.PREFILL)
    for token in range(201, 512):
        seq.update_token_ids([token], mode=UpdateTokenMode.DECODE)
    scheduler.block_manager.allocate(seq)
    scheduler.block_trie.allocate(seq, token_limit=384)
    hot.index.discard(old)
    scheduler.preempt_seqs([seq])
    seq.state.release_paging_resources()
    assert scheduler.schedule(is_prefill=True).running == [seq]
    pc = seq.prefix_cache
    assert seq.input_end_pos == 200 and seq.num_valid_ids == 512
    assert (seq.num_history_ids, pc.swa_write_floor) == (256, 384)
    inputs = _prefill(maker, seq)
    assert inputs.swa_attach_pos.tolist() == [384]
    assert not pc.swa_prefill_live_ring
    plan = maker._plan_hot_swa(hot, [seq], inputs, None)
    hot.dispatched(plan.hot_swa_commit_plan, ())
    node = scheduler.state_checkpoints._find_checkpoint_node(seq, 384)
    assert old.is_attached() and hot.index.lookup(old) is None
    assert hot.index.lookup(node, pin=False) is not None

    # A freshly allocated ring is not a source even when entry == attach.
    short = scheduler.add_session(2).add_sequence(range(200))
    short.set_step(128)
    short.prefix_cache.match_start_step = 0
    inputs = _prefill(maker, short)
    assert inputs.swa_attach_pos.tolist() == [0]
    assert maker._plan_hot_swa(hot, [short], inputs, None) is None
    assert not inputs.swa_seed_replica


def test_seed_only_verified_live_rows_in_a_mixed_chunk():
    scheduler = _scheduler()
    maker = _maker(scheduler)
    live, fresh = [scheduler.add_session(i).add_sequence(range(270)) for i in (1, 2)]
    for seq in (live, fresh):
        scheduler.state_manager.allocate(seq)
        seq.set_step(129)
    live.prefix_cache.match_start_step = 129
    fresh.prefix_cache.match_start_step = 0
    packet = SimpleNamespace(is_chunk=True, is_first_chunk=True, is_last_chunk=False, is_dummy=False,
                             seq_length=torch.tensor([64, 64]))
    maker._set_swa_prefill(packet, [live, fresh])
    plan = maker._plan_hot_swa(scheduler.hot_swa, [live, fresh], packet, None)
    assert packet.swa_seed_replica and packet.swa_seed_pos.tolist() == [256, 0]
    assert packet.swa_attach_pos.tolist() == [256, 0]
    assert plan.hot_swa_write_slots == (live.logical_state,)
    assert not plan.hot_swa_commit_plan
    fresh.prefix_cache.swa_write_floor = 256
    with pytest.raises(ValueError, match='even start_pos'):
        maker._set_swa_prefill(packet, [fresh, live])
    for i in (1, 2):
        scheduler.end_session(i)


@pytest.mark.parametrize('action', ['turn', 'preempt', 'end'])
def test_interrupted_local_replay_releases_before_floor_reset(action):
    scheduler = _scheduler()
    _seed(scheduler)
    seq = scheduler.add_session(2).add_sequence(range(384))
    assert scheduler.schedule(is_prefill=True).running == [seq]
    seq.set_step(192)
    if action == 'turn':
        seq.update_token_ids([384], mode=UpdateTokenMode.INPUTS)
    elif action == 'preempt':
        scheduler.preempt_seqs([seq])
    else:
        scheduler.end_session(2)
    assert seq.logical_state == -1 and seq.num_blocks == seq.num_history_ids == 0
    assert seq.prefix_cache.swa_kv_floor == seq.prefix_cache.swa_write_floor == 0
    assert scheduler.state_manager.get_num_runtime_states() == 0


@pytest.mark.parametrize('source', ['local', 'remote', 'hybrid'])
def test_stop_mid_replay_and_rematch(source):
    local = source == 'local'
    ctx = nullcontext((_scheduler(), None)) if local else _paging(_cache(apc=source == 'hybrid'), hit=256)
    with ctx as (scheduler, _):
        if source != 'remote':
            _seed(scheduler, length=256 if local else 128)
        seq = scheduler.add_session(2).add_sequence(range(384))
        if not local:
            _issue(scheduler, seq)
            _complete(scheduler, seq)
        assert scheduler.schedule(is_prefill=True).running == [seq]
        seq.state.activate()
        assert (seq.num_history_ids, seq.prefix_cache.swa_write_floor) == (128, 256)
        shared = tuple(scheduler.block_manager.get_block_table(seq)[:4])
        seq.set_step(192)
        scheduler.stop_session(2)
        pc = seq.prefix_cache
        assert seq.logical_state == -1 and seq.num_blocks == seq.num_history_ids == 0
        assert pc.swa_kv_floor == pc.swa_write_floor == pc.swa_decoder_start == 0
        assert pc.hot_swa_restore is None and not scheduler.kv_load_coordinator._loads
        seq.update_token_ids([384], mode=UpdateTokenMode.INPUTS)
        seq.state.activate()
        if source == 'remote':
            _issue(scheduler, seq)
            _complete(scheduler, seq)
        assert scheduler.schedule(is_prefill=True).running == [seq]
        packet = _inputs(scheduler, seq)
        assert packet.history_lengths.tolist() == [128]
        assert packet.swa_skip_lengths == (128,)
        assert packet.swa_write_floor.tolist() == [256]
        if source != 'remote':
            assert tuple(scheduler.block_manager.get_block_table(seq)[:4]) == shared
        scheduler.end_session(2)


@pytest.mark.parametrize('flag', ['out_ce_loss', 'out_logits'])
@pytest.mark.parametrize('policy', [HOT, 'exact'])
def test_full_prompt_scoring_skips_no_rows(policy, flag):
    with _paging(_cache(policy), hit=256) as (scheduler, store):
        cached = scheduler.add_session(1).add_sequence(range(257))
        scheduler.block_manager.allocate(cached)
        scheduler.block_trie.allocate(cached)
        if policy == 'exact':
            assert scheduler.state_checkpoints.reserve_save(cached, step=256) >= 0
            assert scheduler.state_checkpoints.publish_save(cached)
        scheduler.end_session(1)
        seq = scheduler.add_session(2).add_sequence(range(257))
        setattr(seq.sampling_param, flag, True)
        assert seq.get_prefix_cache_max_candidate_step() == seq.get_prefix_cache_max_match_step() == 0
        assert store._lookup_range(seq, 0) == (0, 0)
        scheduler.block_trie.match(seq)
        assert seq.num_history_ids == seq.num_blocks == 0
        assert not seq.prefix_cache.restore.is_selected
        scheduler.end_session(2)


def _engine(scheduler):
    engine = Engine.__new__(Engine)
    engine.scheduler = scheduler
    engine._sleeping_tags = set()
    engine.executor = Mock()
    # Expose the worker RPC contract even for a scheduler constructed before startup.
    worker = BaseModelAgent.__new__(BaseModelAgent)
    worker.all_context = nullcontext
    worker.cache_config = scheduler.cache_config
    worker.backend_config = SimpleNamespace(eager_mode=False)
    worker.dist_config = SimpleNamespace(dp=1, world_size=1)
    worker.state = SimpleNamespace(is_sleeping=False)
    worker.memdecode_agent = None
    worker._clear_weight_round()
    engine.executor.get_weight_update_state.side_effect = worker.get_weight_update_state
    engine.executor.worker = worker

    def write(request, reason=None):
        if reason:
            return WeightUpdateRejected(False, reason)
        worker._bind_weight_source('update_params')
        worker._target_weights_touched = True
        if request.finished:
            worker._clear_weight_round()
            worker._dirty_weight_roles = set()
            worker._committed_weight_epoch = getattr(worker, '_committed_weight_epoch', 0) + 1
        return True, 'done'

    engine.executor.update_params.side_effect = write
    engine.executor.update_weights_from_ipc.side_effect = write
    engine.executor.update_weights_from_distributed.side_effect = write
    engine.req_manager = Mock()
    engine.req_manager.is_request_blocked.return_value = False
    return engine


@pytest.mark.parametrize('method', ['update_params', 'update_weights_from_ipc', 'update_weights_from_distributed'])
def test_live_weight_change_invalidates_local_pages(method):
    scheduler = _scheduler()
    _, node = _seed(scheduler, hot_step=256)
    assert scheduler.hot_swa.index.lookup(node, pin=False) is not None
    engine = _engine(scheduler)
    request = SimpleNamespace(finished=True, names=['weight'], zmq_handles={'GPU-0': 'ipc://x'})
    if method == 'update_params':
        engine.update_params(request)
    else:
        asyncio.run(getattr(engine, method)(request))
    getattr(engine.executor, method).assert_called_once()
    assert not scheduler.hot_swa.index.entries
    seq = scheduler.add_session(2).add_sequence(range(384))
    scheduler.block_trie.match(seq)
    assert seq.num_history_ids == seq.num_blocks == seq.prefix_cache.swa_write_floor == 0
    with pytest.raises(RuntimeError, match='drained'):
        engine.update_params(request)
    scheduler.end_session(2)
    with _paging(_cache()) as (remote, _):
        engine = _engine(remote)
        if method == 'update_params':
            with pytest.raises(RuntimeError, match='rl_weight_versioning'):
                engine.update_params(request)
            engine.executor.update_params.assert_not_called()
        else:
            ok, reason = asyncio.run(getattr(engine, method)(request))
            assert not ok and 'rl_weight_versioning' in reason
            getattr(engine.executor, method).assert_called_once_with(request, reason)
        assert getattr(engine, '_live_update_blocked', None) is None


def test_live_weight_buckets_hold_admission_until_finalization():
    engine = _engine(_scheduler())
    _seed(engine.scheduler, hot_step=256)
    engine.update_params(SimpleNamespace(finished=False))
    engine.req_manager.block_request_types.assert_called_once()
    engine.req_manager.unblock_request_types.assert_not_called()
    engine.update_params(SimpleNamespace(finished=True))
    engine.req_manager.unblock_request_types.assert_called_once()
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.cache_config = engine.scheduler.cache_config
    agent.state_cache_engine = SimpleNamespace(hot_swa=Mock())
    agent._drain_weight_streams()
    agent._drain_weight_streams()
    agent.state_cache_engine.hot_swa.drain_events.assert_called_once()


def test_running_decode_publishes_each_boundary():
    scheduler = _scheduler()
    hot = scheduler.hot_swa
    seq = scheduler.add_session(1).add_sequence(range(127))
    scheduler.schedule(is_prefill=True)
    seq.state.activate()
    seq.update_token_ids([127], mode=UpdateTokenMode.PREFILL)
    seq.resp = SimpleNamespace(_input_logprobs=None, data=None, first_token_timestamp=0)
    loop = EngineLoop.__new__(EngineLoop)
    loop.scheduler = scheduler
    loop.seq_strategy = ARSequenceStrategy()
    loop.config = SimpleNamespace(num_speculative_tokens=None, enable_metrics=False)
    delta = SimpleNamespace(is_decoding=True, seq_length=torch.tensor([1]))
    refs = scheduler.state_manager._runtime_state_refs
    for boundary in (128, 256, 384):
        while seq.num_history_ids < boundary - 1:
            seq.update_token_ids([seq.num_all_ids], mode=UpdateTokenMode.DECODE)
        scheduler.block_manager.allocate(seq)
        out = BatchedOutputs(next_token_ids=torch.tensor([[boundary]]), stopped=torch.tensor([False]))
        loop._finish_forward_output(out, [seq], None, delta)
        assert seq.status == MessageStatus.RUNNING and seq.prefix_cache.swa_replica_step == boundary
        assert refs[seq.logical_state] == 2
        flush = InputsMakerAsync._plan_hot_swa(hot, [], None, None)
        hot.dispatched(flush.hot_swa_flush_plan, ())
        assert refs[seq.logical_state] == 1
    for step in (128, 256, 384):
        node = scheduler.state_checkpoints._find_checkpoint_node(seq, step)
        assert hot.index.lookup(node, pin=False) is not None
    scheduler.end_session(1)
    assert not refs


def test_non_crossing_delta_skips_capture():
    scheduler = _scheduler()
    seq = scheduler.add_session(1).add_sequence(range(50))
    scheduler.schedule(is_prefill=True)
    seq.state.activate()
    seq.update_token_ids([50], mode=UpdateTokenMode.PREFILL)
    maker = _maker(scheduler)
    maker.running_seqs = [seq]
    maker.engine_strategy = SimpleNamespace(get_num_decode_tokens=lambda: 1, get_num_required_tokens=lambda: 1,
                                            get_prealloc_size=lambda _: 0)
    delta, valid, _ = maker.create_model_inputs_delta()
    assert valid == [seq] and delta.may_cross_swa_boundary is False
    hot = Mock()
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.state_cache_engine = SimpleNamespace(hot_swa=hot)
    agent._commit_swa_decode(SimpleNamespace(is_decoding=True, is_dummy=False, seq_length=delta.seq_length,
                                            may_cross_swa_boundary=delta.may_cross_swa_boundary), None, None)
    hot.capture_decode.assert_not_called()
    assert maker._may_cross_swa_boundary([SimpleNamespace(num_history_ids=116)], 6)


@pytest.mark.parametrize('error', [RuntimeError, asyncio.CancelledError])
@pytest.mark.parametrize('partial', [True, False])
def test_failed_submit_retires_ownership(error, partial):
    scheduler = _scheduler()
    maker = _maker(scheduler)
    hot = scheduler.hot_swa
    _seed(scheduler, length=128, hot_step=128)
    seq = scheduler.add_session(2).add_sequence(range(513))
    assert scheduler.schedule(is_prefill=True).running == [seq]
    assert seq.prefix_cache.hot_swa_restore is not None
    inputs = _prefill(maker, seq)
    # Separate terminal flush already waiting at dispatch entry.
    pair = hot.reserve(seq, 256)
    assert pair
    hot.pending.append(pair)
    maker.do_prefill = lambda: True
    maker._make_forward_inputs = lambda *_: dict(running=[seq], inputs=inputs, cache_inputs=None, delta=None)
    maker.executor.may_partially_submit = partial

    async def reject(packet):
        plan = packet['cache_inputs']
        assert plan.hot_swa_commit_plan and plan.hot_swa_restore_plan and plan.hot_swa_flush_plan
        raise error()

    maker.executor.forward_async = reject
    with pytest.raises(error):
        asyncio.run(maker._send_next_inputs_impl())
    assert hot.pending == [pair]
    assert len(hot.retained) == (2 if partial else 1)
    assert sum(e.pin_count for e in hot.index.entries.values()) == (3 if partial else 1)

    async def reject_decode(packet):
        assert seq.prefix_cache.swa_inflight_tokens == 6
        raise error()

    maker._make_forward_inputs = lambda *_: dict(running=[seq], inputs=None, cache_inputs=None,
                                                delta=SimpleNamespace(max_q_seqlen=6))
    maker.executor.forward_async = reject_decode
    with pytest.raises(error):
        asyncio.run(maker._send_next_inputs_impl())
    assert seq.prefix_cache.swa_inflight_tokens == 0
    scheduler.end_session(2)
    if partial:
        scheduler.finish_kv_transfers_after_worker_drain()
    scheduler.shutdown()
    assert not hot.retained and not hot.pending and not hot.index.entries
    assert scheduler.state_manager.get_num_runtime_states() == 0


@pytest.mark.parametrize('physical,rejected,accepted', [(6, 1, 5), (4, 3, 3), (4, 1, 4)])
def test_stop_truncates_logical_verify_and_masks_prefetched_row(physical, rejected, accepted):
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.dist_config = SimpleNamespace(attn_tp=1)
    agent.need_output = True
    agent.spec_agent = SimpleNamespace(is_enabled=lambda: True, num_spec_tokens=5)
    hot = Mock()
    agent.state_cache_engine = SimpleNamespace(hot_swa=hot, named_state_caches={V41_WINDOW_KV_CACHE_NAME: object()})
    commit = Mock()
    agent.patched_model = SimpleNamespace(commit_spec_state=commit)
    agent.stream = None
    inputs = ModelInputs(input_ids=torch.arange(physical)[None], seq_length=torch.tensor([physical]),
                         history_lengths=torch.tensor([127]), block_offsets=torch.arange(4)[None],
                         is_decoding=True, num_ignored_history=torch.tensor([0]), max_q_seqlen=6,
                         max_kv_seqlen=133, sum_kv_seqlen=133, state_offsets=torch.tensor([1]))
    extra = ARSpecExtraInputs(num_rejected_tokens=torch.tensor([rejected]),
                              output_draft_token_ids=torch.arange(5)[None])
    agent._commit_swa_decode(inputs, extra, SimpleNamespace(stop_pos=torch.tensor([1])))
    assert commit.call_args.args[-1].tolist() == hot.capture_decode.call_args.args[3].tolist() == [2]
    step = ARSpecStepInputs(_num_spec_tokens=5)
    sampling = SamplingInputsDelta(num_ignore_eos=torch.tensor([8]), random_offsets=torch.tensor([0]), all_ids=None)
    step.step_decode(inputs, extra, Mock(), sampling, torch.tensor([129]), None, None)
    assert step.model_inputs.history_lengths.tolist() == [129]
    assert step.model_inputs.seq_length.tolist() == [6]
    assert step.model_inputs.input_ids.numel() == step.model_inputs.max_q_seqlen == 6
    assert step.model_inputs.state_offsets.tolist() == [-1] and inputs.state_offsets.tolist() == [1]
    assert sampling.random_offsets.tolist() == [2]
    agent._commit_swa_decode(step.model_inputs, extra, SimpleNamespace(stop_pos=torch.tensor([-1])))
    assert extra.effective_accepted.tolist() == [0]
    agent._commit_swa_decode(inputs, extra, SimpleNamespace(stop_pos=torch.tensor([-1])))
    assert extra.effective_accepted.tolist() == [accepted]
    assert commit.call_args.args[-1].tolist() == hot.capture_decode.call_args.args[3].tolist() == [accepted]


def _queue_prefill(maker, seq, inputs):
    maker.do_prefill = lambda: True
    maker._make_forward_inputs = lambda *_: dict(running=[seq], inputs=inputs, cache_inputs=None, delta=None)


@pytest.mark.parametrize('cancel', [False, True])
def test_prefill_dispatch_retires_only_on_accepted_output(cancel):
    scheduler = _scheduler()
    maker = _maker(scheduler)
    seq = scheduler.add_session(1).add_sequence(range(160))
    scheduler.schedule(is_prefill=True)
    seq.state.activate()
    seq.update_token_ids([160], mode=UpdateTokenMode.PREFILL)
    scheduler.stop_session(1)
    seq.update_token_ids(range(161, 300), mode=UpdateTokenMode.INPUTS)
    seq.state.activate()
    assert scheduler.schedule(is_prefill=True).running == [seq]
    seq.state.activate()
    pc = seq.prefix_cache
    inputs = _inputs(scheduler, seq)
    assert pc.swa_prefill_live_ring and seq.num_history_ids == 160
    _queue_prefill(maker, seq, inputs)

    async def submit(_):
        assert pc.swa_prefill_inflight == 1

    maker.executor.forward_async = submit
    asyncio.run(maker._send_next_inputs_impl())
    assert pc.swa_prefill_inflight == 1
    node = scheduler.state_checkpoints._find_checkpoint_node(seq, 256)
    assert scheduler.hot_swa.index.lookup(node, pin=False) is not None
    previous = tuple(scheduler.block_manager.get_block_table(seq)[:4])
    if cancel:
        scheduler.stop_session(1)
        assert seq.logical_state == -1 and not seq.num_blocks and not pc.swa_prefill_live_ring
        scheduler.hot_swa.index.discard(node)
    loop = EngineLoop.__new__(EngineLoop)
    loop.scheduler = scheduler
    loop.seq_strategy = ARSequenceStrategy()
    loop.config = SimpleNamespace(num_speculative_tokens=None, enable_metrics=False)
    seq.resp = SimpleNamespace(_input_logprobs=None, data=None, first_token_timestamp=0)
    output = BatchedOutputs(next_token_ids=torch.tensor([[300]]), stopped=torch.tensor([False]))
    loop._finish_forward_output(output, [seq], inputs, None)
    assert pc.swa_prefill_inflight == 0
    if cancel:
        assert seq.num_history_ids == 0 and seq.num_valid_ids == 300
        seq.update_token_ids([300], mode=UpdateTokenMode.INPUTS)
        seq.state.activate()
        assert scheduler.schedule(is_prefill=True).running == [seq]
        packet = _inputs(scheduler, seq)
        assert not pc.swa_prefill_live_ring and not packet.swa_seed_replica
        assert pc.swa_write_floor == 128 and packet.swa_skip_lengths == (128,)
        assert set(scheduler.block_manager.get_block_table(seq)[2:4]).isdisjoint(previous)
        assert packet.swa_attach_pos.tolist() == [256]
    else:
        assert seq.num_history_ids == 300 and seq.logical_state >= 0
    scheduler.end_session(1)


@pytest.mark.parametrize('uncertain', [True, False])
def test_failed_prefill_submission_never_proves_live_ring(uncertain):
    scheduler = _scheduler()
    seq = scheduler.add_session(1).add_sequence(range(160))
    scheduler.schedule(is_prefill=True)
    maker = _maker(scheduler)
    _queue_prefill(maker, seq, _inputs(scheduler, seq))
    maker.executor.forward_async = AsyncMock(side_effect=asyncio.CancelledError)
    maker.executor.may_partially_submit = uncertain
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(maker._send_next_inputs_impl())
    assert seq.prefix_cache.swa_prefill_inflight == int(uncertain)
    scheduler.stop_session(1)
    assert not seq.prefix_cache.swa_prefill_inflight
    if uncertain:
        assert seq.logical_state == -1
    scheduler.end_session(1)
    scheduler.finish_kv_transfers_after_worker_drain()


def test_remote_recompute_freezes_target_across_old_prompt_end():
    with _paging(_cache(), hit=384) as (scheduler, _):
        seq = scheduler.add_session(1).add_sequence(range(200))
        seq.update_token_ids([200], mode=UpdateTokenMode.PREFILL)
        for token in range(201, 512):
            seq.update_token_ids([token], mode=UpdateTokenMode.DECODE)
        seq.set_step(0)
        _issue(scheduler, seq)
        _complete(scheduler, seq)
        assert scheduler.schedule(is_prefill=True).running == [seq]
        seq.state.activate()
        assert (seq.input_end_pos, seq.num_valid_ids, seq.num_history_ids) == (200, 512, 256)
        owner = scheduler.kv_load_coordinator
        pc = seq.prefix_cache
        runtime, blocks = seq.logical_state, seq.num_blocks
        for end in (320, 384, 448, 512):
            pc.swa_prefill_inflight = 1
            seq.set_step(end)
            scheduler.release_completed_prefill_reservations([seq])
            assert seq.seq_id in owner._prefill_targets
            pc.swa_prefill_inflight = 0
            scheduler.release_completed_prefill_reservations([seq])
            assert (seq.seq_id in owner._prefill_targets) == (end < 512)
            assert (seq.seq_id in owner._loads) == (end < 512)
            assert (seq.num_history_ids, seq.logical_state, seq.num_blocks) == (end, runtime, blocks)
            assert pc.swa_write_floor == 384


def test_remote_stop_rejects_followup_before_mutating_tokens():
    with _paging(_cache(), hit=256) as (scheduler, _):
        seq = scheduler.add_session(1).add_sequence(range(384))
        _issue(scheduler, seq)
        engine = _engine(scheduler)
        engine._response = Mock()
        engine._on_stop_session([SimpleNamespace(data={'session_id': 1}, resp=object())])
        assert seq.status == MessageStatus.WAITING_FOR_REMOTE_KVS
        old = seq.valid_ids.copy()
        engine._add_message([SimpleNamespace(data=dict(session_id=1, token_ids=[999], sampling_param=SamplingParam()),
                                              resp=object())])
        assert 'draining' in engine._response.call_args.kwargs['err_msg']
        assert seq.valid_ids.tolist() == old.tolist()
        _complete(scheduler, seq)
        assert seq.status == MessageStatus.STOPPED


@pytest.mark.parametrize('flag', ['out_ce_loss', 'out_logits'])
def test_prompt_logprobs_reject_incompatible_scoring_before_admission(flag):
    scheduler = _scheduler()
    session = scheduler.add_session(1)
    engine = _engine(scheduler)
    engine._response = Mock()
    param = SamplingParam(logprob_start_len=0, num_logprobs=1, max_new_tokens=0, **{flag: True})
    request = SimpleNamespace(data=dict(session_id=1, token_ids=[1, 2], sampling_param=param), resp=object())
    engine._add_message([request])
    assert not session.sequences
    assert 'Prompt logprobs' in engine._response.call_args.kwargs['err_msg']


def _transaction_engine(scheduler):
    engine = _engine(scheduler)
    engine.cache_config = scheduler.cache_config
    engine.req_manager = RequestManager()
    engine._engine_loop = None
    engine.engine_conn = Mock()
    engine.executor.sleep = AsyncMock()
    engine.executor.cache_config = scheduler.cache_config
    return engine


def test_update_without_apc_blocks_admission_before_inspection(monkeypatch):
    scheduler = _scheduler()
    scheduler.block_trie.enabled = False
    scheduler.cache_config.enable_prefix_caching = False
    scheduler.hot_swa = None
    engine = _transaction_engine(scheduler)
    scheduler.add_session(1).add_sequence(range(64))
    with pytest.raises(RuntimeError, match='drained'):
        engine.update_params(SimpleNamespace(finished=True))
    engine.executor.update_params.assert_not_called()
    assert not engine.req_manager.is_request_blocked(RequestType.ADD_SESSION)
    scheduler.end_session(1)

    def check_quiescence():
        assert engine.req_manager.is_request_blocked(RequestType.ADD_SESSION)
        assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        return False

    monkeypatch.setattr(scheduler, 'has_unfinished', check_quiescence)
    engine.update_params(SimpleNamespace(finished=True))
    assert getattr(engine, '_live_update_blocked', None) is None


@pytest.mark.parametrize('fail', [False, True])
def test_sleep_and_empty_wakeup_cannot_bypass_transaction(fail):
    engine = _transaction_engine(_scheduler())
    worker = engine.executor.worker
    write = engine.executor.update_params.side_effect
    if fail:
        def partial(request):
            write(SimpleNamespace(finished=False))
            worker._abort_updated_models()
            raise RuntimeError('partial write')

        engine.executor.update_params.side_effect = partial
        with pytest.raises(RuntimeError, match='partial write'):
            engine.update_params(SimpleNamespace(finished=True))
        engine.executor.update_params.side_effect = write
        assert worker.get_weight_update_state() == (True, 0, None)
    else:
        engine.update_params(SimpleNamespace(finished=False))
        assert worker.get_weight_update_state() == (True, 0, ('update_params', None))
        with pytest.raises(RuntimeError, match='cannot accept'):
            worker._bind_weight_source('distributed', 'other')
    # A wakeup with no sleeping tags must leave the live admission fence intact.
    engine.wakeup([])
    engine.executor.wakeup.assert_not_called()
    assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
    engine.executor.sleep.side_effect = lambda level: worker._abort_updated_models()
    asyncio.run(engine.sleep())
    engine.wakeup(['weights'])
    # Simulate an actual worker's KV wakeup guard, before allocation starts.
    engine.executor.wakeup.side_effect = worker.wakeup
    with pytest.raises(RuntimeError, match='weight update'):
        engine.wakeup(['kv_cache'])
    assert worker.get_weight_update_state() == (True, 0, None)
    assert engine.req_manager.is_request_blocked(RequestType.ADD_SESSION)
    engine.update_params(SimpleNamespace(finished=True))
    assert worker.get_weight_update_state() == (False, 1, None)
    engine.executor.wakeup.side_effect = None
    engine.wakeup(['kv_cache'])
    assert not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)


@pytest.mark.parametrize('slots', [256, 0])
def test_kv_wakeup_rebinds_scheduler_and_input_maker(slots):
    scheduler = _scheduler(slots=1024)
    engine = _transaction_engine(scheduler)
    engine._sleeping_tags = {'kv_cache'}
    maker = SimpleNamespace(config=SimpleNamespace(hot_swa_enabled=True))
    engine._engine_loop = SimpleNamespace(inputs_maker=maker, resume_from_sleep=Mock())
    engine.executor.wakeup.side_effect = lambda _: setattr(engine.executor.cache_config, 'hot_swa_pool_slots', slots)
    engine.wakeup(['kv_cache'])
    index = scheduler.hot_swa.index
    assert scheduler.cache_config.hot_swa_pool_slots == index.capacity == slots
    assert index.free == list(reversed(range(slots)))
    assert maker.config.hot_swa_enabled is bool(slots)
    assert scheduler.block_trie.hot_swa is scheduler.hot_swa


def test_missing_group_and_post_write_failure_have_different_admission():
    engine = _transaction_engine(_scheduler())
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.all_context = nullcontext
    agent._model_update_group = {}
    engine.executor.update_weights_from_distributed.side_effect = agent.update_weights_from_distributed
    request = SimpleNamespace(group_name='unknown', finished=True)
    result = asyncio.run(engine.update_weights_from_distributed(request))
    assert isinstance(result, WeightUpdateRejected) and not result[0]
    assert getattr(engine, '_live_update_blocked', None) is None
    assert not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
    assert isinstance(reduce_worker_status([result, result], 'test'), WeightUpdateRejected)
    mixed = reduce_worker_status([result, (True, 'ok')], 'test')
    assert not isinstance(mixed, WeightUpdateRejected)
    engine.executor.update_weights_from_distributed.side_effect = None
    engine.executor.worker._dirty_weight_roles = {0}
    engine.executor.update_weights_from_distributed.return_value = mixed
    asyncio.run(engine.update_weights_from_distributed(request))
    assert engine._live_update_blocked is not None
    assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)


@pytest.mark.parametrize('versioned', [False, True])
def test_distributed_rejection_drains_trainer_before_refusing_write(monkeypatch, versioned):
    from lmdeploy.pytorch.engine.model_agent import agent as module

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.cache_config = _cache()
    agent.cache_config.kv_transfer_config.kv_connector_extra_config['rl_weight_versioning'] = versioned
    agent.kv_connector = object()
    agent._model_update_group = {'g': object()}
    agent.dist_config = SimpleNamespace(dp=1, world_size=1)
    agent.state = SimpleNamespace(is_sleeping=False)
    agent.all_context = nullcontext
    agent.patched_model = Mock()
    model = agent.patched_model.get_model()
    agent.spec_agent = Mock()
    wait = Mock()
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 'cpu')
    monkeypatch.setattr(module.dist, 'broadcast', Mock(return_value=SimpleNamespace(wait=wait)))
    req = SimpleNamespace(group_name='g', names=['weight'], dtypes=['float32'], shapes=[[4]],
                          load_format=None, finished=True, weight_version='B')
    result = agent.update_weights_from_distributed(req, None if versioned else 'host refused')
    assert isinstance(result, WeightUpdateRejected) and not result[0]
    wait.assert_called_once()
    model.load_weights.assert_not_called()
    model.abort_weight_update.assert_not_called()


@pytest.mark.parametrize('imported', [False, True])
def test_prefill_stop_masks_first_prefetched_verify_on_both_tp_ranks(monkeypatch, imported):
    from lmdeploy.pytorch.engine.model_agent import agent as module

    broadcasts = []

    def broadcast(t, **kwargs):
        if broadcasts:
            t.copy_(broadcasts[0])
        else:
            broadcasts.append(t.clone())

    monkeypatch.setattr(module.dist, 'broadcast', broadcast)
    monkeypatch.setattr(module.dist, 'get_global_rank', lambda *_: 0)
    for leader in (True, False):
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.dist_config = SimpleNamespace(attn_tp=2)
        agent.dist_ctx = SimpleNamespace(attn_tp_group=SimpleNamespace(gpu_group=object()))
        agent.need_output = leader
        agent.spec_agent = SimpleNamespace(is_enabled=lambda: True, num_spec_tokens=5)
        agent.patched_model = SimpleNamespace()
        agent.state_cache_engine = SimpleNamespace(hot_swa=None, named_state_caches={})
        inputs = ModelInputs(input_ids=torch.tensor([[5, 6]]), seq_length=torch.tensor([2]),
                             history_lengths=torch.tensor([125]), block_offsets=torch.arange(4)[None],
                             is_decoding=imported, num_ignored_history=torch.tensor([0]), max_q_seqlen=2,
                             max_kv_seqlen=127, sum_kv_seqlen=127, state_offsets=torch.tensor([1]))
        extra = ARSpecExtraInputs(num_rejected_tokens=torch.tensor([5]))
        output = SimpleNamespace(stopped=torch.tensor([True]), stop_pos=torch.tensor([0])) if leader else None
        agent._commit_swa_decode(inputs, extra, output)
        step = ARSpecStepInputs(_num_spec_tokens=5)
        sampling = SamplingInputsDelta(num_ignore_eos=torch.tensor([8]), random_offsets=None, all_ids=None)
        draft = ARSpecExtraOutputs(draft_token_ids=torch.arange(5)[None])
        step.merge_prefill(inputs, extra, Mock(), sampling, torch.tensor([7]), None, draft)
        assert step.model_inputs.state_offsets.tolist() == [-1]
        assert step.model_inputs.seq_length.tolist() == [6]
        assert step.model_inputs.history_lengths.tolist() == [126 if imported else 127]
        assert inputs.state_offsets.tolist() == [1]


def test_deferred_ray_failure_preserves_only_submitted_holds(monkeypatch):
    from collections import deque

    pytest.importorskip('ray')
    from lmdeploy.pytorch.engine.executor import ray_executor

    scheduler = _scheduler()
    maker = _maker(scheduler)
    hot = scheduler.hot_swa
    _seed(scheduler, length=128, hot_step=128)
    seq = scheduler.add_session(2).add_sequence(range(513))
    scheduler.schedule(is_prefill=True)
    executor = ray_executor.RayExecutor.__new__(ray_executor.RayExecutor)
    executor.dag = object()
    executor._prev_out = None
    executor._output_steps = deque()
    executor.device_type = 'cuda'
    maker.executor = executor
    monkeypatch.setattr(ray_executor.ray, 'put', lambda x: x)
    monkeypatch.setattr(ray_executor.ray.internal, 'free', lambda *a, **kw: None)

    async def run():
        failed = asyncio.get_running_loop().create_future()
        rpc = Mock(return_value=failed)
        executor.workers = [SimpleNamespace(forward_async=SimpleNamespace(remote=rpc))]
        _queue_prefill(maker, seq, _inputs(scheduler, seq))
        packet, _ = await maker._send_next_inputs_impl()
        assert 'hot_swa_receipt' in packet
        retained = dict(hot.retained)
        assert len(retained) == 1 and sum(e.pin_count for e in hot.index.entries.values()) == 2
        # Batch N has a different unpublished destination. Failure while
        # joining N-1 must not keep this unsubmitted reservation.
        other = scheduler.add_session(3).add_sequence([7] * 260)
        scheduler.schedule(is_prefill=True)
        _queue_prefill(maker, other, _inputs(scheduler, other))
        failed.set_exception(RuntimeError('delayed RPC'))
        with pytest.raises(RuntimeError, match='delayed RPC'):
            await maker._send_next_inputs_impl()
        assert rpc.call_count == 1 and hot.retained == retained
        assert other.prefix_cache.swa_prefill_inflight == 0
        assert seq.prefix_cache.swa_prefill_inflight == 1
        assert not hot.index.by_slot[next(iter(retained))].published

    asyncio.run(run())
    scheduler.end_session(2)
    scheduler.end_session(3)
    assert hot.retained
    scheduler.finish_kv_transfers_after_worker_drain()
    assert not hot.retained and not hot.index.entries


def test_local_hot_shutdown_waits_for_worker_drain(monkeypatch):
    from lmdeploy.pytorch.engine import engine_loop

    scheduler = _scheduler()
    engine = _transaction_engine(scheduler)
    seq = scheduler.add_session(1).add_sequence(range(260))
    scheduler.schedule(is_prefill=True)
    seq.set_step(256)
    seq.prefix_cache.swa_replica_step = 256
    scheduler.end_session(1)
    events = []

    async def drain():
        assert scheduler.hot_swa.retained
        events.append('drain')

    def release():
        assert not scheduler.hot_swa.retained
        events.append('release')

    engine.executor.drain_for_shutdown = drain
    engine.executor.release = release
    loop = SimpleNamespace(migration_event=None, start=Mock(), stop=Mock(), wait_tasks=AsyncMock())
    monkeypatch.setattr(engine_loop, 'build_engine_loop', lambda _: loop)
    asyncio.run(engine.async_loop())
    assert events == ['drain', 'release']


def test_cancelled_weight_write_keeps_inference_closed():
    import threading

    engine = _transaction_engine(_scheduler())
    entered = threading.Event()
    resume = threading.Event()

    def update(request, reason):
        assert reason is None
        entered.set()
        assert resume.wait(5)
        engine.executor.worker._dirty_weight_roles = {0}
        return False, 'interrupted after write'

    async def run():
        engine.executor.update_weights_from_ipc.side_effect = update
        task = asyncio.create_task(engine.update_weights_from_ipc(SimpleNamespace()))
        assert await asyncio.to_thread(entered.wait, 5)
        assert engine.req_manager.is_request_blocked(RequestType.ADD_SESSION)
        with pytest.raises(RuntimeError, match='running'):
            engine.update_params(SimpleNamespace(finished=True))
        task.cancel()
        await asyncio.sleep(0)
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert engine._live_update_blocked is not None
        assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)

    asyncio.run(run())


def test_management_thread_serializes_admission_on_scheduler_loop(monkeypatch):
    import threading

    engine = _transaction_engine(_scheduler())
    owner = threading.get_ident()
    observed = []

    def check():
        assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        observed.append(threading.get_ident())
        return False

    monkeypatch.setattr(engine.scheduler, 'has_unfinished', check)

    async def run():
        engine._loop_main = asyncio.current_task()
        await asyncio.to_thread(engine.update_params, SimpleNamespace(finished=True))

    asyncio.run(run())
    assert observed and set(observed) == {owner}
    assert not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)


def test_ray_wakeup_rejects_mismatched_worker_capacity():
    pytest.importorskip('ray')
    from lmdeploy.pytorch.engine.executor.ray_executor import RayExecutor

    executor = RayExecutor.__new__(RayExecutor)
    executor.cache_config = _scheduler(slots=256).cache_config
    executor.update_configs = Mock()
    executor.collective_rpc = Mock(return_value=[256, 0])
    with pytest.raises(RuntimeError, match='capacity mismatch'):
        executor.wakeup(['kv_cache'])
    executor.update_configs.assert_called_once()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason='CUDA SM89+ (FP8) required',
)
@torch.inference_mode()
def test_cancelled_prefill_rebuilds_replica_from_fresh_rows():
    """The old cursor is 160, but a cancelled device forward wrote through
    position 299."""
    from lmdeploy.pytorch.kernels.cuda.v4_pack_window import pack_window_tokens_fp8
    from lmdeploy.pytorch.models.deepseek_v41.model import _build_internal_window_save

    scheduler = _scheduler()
    maker = _maker(scheduler)
    seq = scheduler.add_session(1).add_sequence(range(300))
    scheduler.schedule(is_prefill=True)
    seq.state.activate()
    seq.set_step(160)
    seq.prefix_cache.swa_prefill_inflight = 1
    ring = torch.full((1, 144, 584), 0x7F, device='cuda', dtype=torch.uint8).view(torch.float8_e4m3fn)
    tokens = torch.randn((301, 512), device='cuda', dtype=torch.bfloat16)
    pos = torch.arange(160, 300, device='cuda')
    pack_window_tokens_fp8(tokens[160:300], ring, torch.zeros_like(pos), pos % 144)
    scheduler.stop_session(1)
    seq.update_token_ids([300], mode=UpdateTokenMode.INPUTS)
    seq.state.activate()
    assert scheduler.schedule(is_prefill=True).running == [seq]
    inputs = _inputs(scheduler, seq)
    plan = maker._plan_hot_swa(scheduler.hot_swa, [seq], inputs, None)
    assert not inputs.swa_seed_replica and inputs.swa_attach_pos.tolist() == [256]
    assert plan.hot_swa_commit_plan
    replica = torch.full((1, 128, 584), 0x7F, device='cuda', dtype=torch.uint8).view(torch.float8_e4m3fn)
    expected = torch.zeros((1, 128, 584), device='cuda', dtype=torch.uint8).view(torch.float8_e4m3fn)
    positions = torch.arange(128, device='cuda')
    pack_window_tokens_fp8(tokens[128:256], expected, torch.zeros_like(positions), positions)
    start = seq.num_history_ids
    local = torch.arange(301 - start, device='cuda')
    shared = SimpleNamespace(token_seq=torch.zeros_like(local), token_pos=local)
    meta = SimpleNamespace(start_pos=torch.tensor([start], device='cuda'), prefill_shared=shared,
                           ring_storage_capacity=144)
    slots, rows = _build_internal_window_save(meta, torch.tensor([0], device='cuda'),
                                             inputs.swa_attach_pos.cuda(), 128, replica=True)
    absolute = local + start
    pack_window_tokens_fp8(tokens[start:], ring, torch.zeros_like(local),
                           torch.where(absolute >= 301 - 128, absolute % 144, -1),
                           dst2_cache=replica, slot2=slots, positions2=rows)
    rep_flat = replica.view(torch.uint8).reshape(1, -1)
    exp_flat = expected.view(torch.uint8).reshape(1, -1)
    # Split-584B layout: 128 * 576B NoPE+RoPE followed by 128 * (7 e8m0fnu scales + 1 unused pad byte).
    assert torch.equal(rep_flat[:, :128 * 576], exp_flat[:, :128 * 576])
    assert torch.equal(rep_flat[:, 128 * 576:].view(1, 128, 8)[:, :, :7],
                       exp_flat[:, 128 * 576:].view(1, 128, 8)[:, :, :7])
    scheduler.hot_swa.dispatched(plan.hot_swa_commit_plan, plan.hot_swa_restore_plan)
    scheduler.end_session(1)


def test_p0a_short_chunk_after_hot_restore_preserves_decoder_floor():
    """P0-A: stop/interleave after <128 tokens from Hot restore keeps swa_decoder_start until +128."""
    scheduler = _scheduler()
    _seed(scheduler, length=256, hot_step=128)
    seq = scheduler.add_session(2).add_sequence(range(256))
    assert scheduler.schedule(is_prefill=True).running == [seq]
    seq.state.activate()
    assert seq.num_history_ids == 128 and seq.prefix_cache.swa_decoder_start == 128
    # Chunk 1 processes only 32 tokens ([128, 160)) and retires before stop/interleave.
    seq.set_step(160)
    seq.update_token_ids([256], mode=UpdateTokenMode.INPUTS)
    assert seq.prefix_cache.swa_write_floor == 0
    assert seq.prefix_cache.swa_decoder_start == 128
    maker = _maker(scheduler)
    packet = _prefill(maker, seq)
    assert packet.swa_decoder_start is not None and packet.swa_decoder_start.tolist() == [128]
    # Once decoder builds >= 128 tokens ([128, 256)), the floor clears on next turn.
    seq.set_step(256)
    seq.update_token_ids([257], mode=UpdateTokenMode.INPUTS)
    assert seq.prefix_cache.swa_decoder_start == 0
    scheduler.end_session(2)


def test_p0d_zero_gen_scoring_row_does_not_mix_with_generation_row():
    """P0-D: max_new_tokens==0 never shares a prefill batch with max_new_tokens>0 and skips merge_prefill."""
    scheduler = _scheduler()
    score_seq = scheduler.add_session(1).add_sequence(range(32), sampling_param=SamplingParam(
        max_new_tokens=0, out_logits=True))
    gen_seq = scheduler.add_session(2).add_sequence(range(127), sampling_param=SamplingParam(max_new_tokens=8))
    first = scheduler.schedule(is_prefill=True).running
    assert first == [score_seq]
    score_seq.state.activate()
    score_inputs = SimpleNamespace(
        seq_length=torch.tensor([32]), is_decoding=False,
        merge_into_decode=any(s.sampling_param.max_new_tokens > 0 for s in first))
    assert score_inputs.merge_into_decode is False
    scheduler.end_session(1)
    second = scheduler.schedule(is_prefill=True).running
    assert second == [gen_seq]
    scheduler.end_session(2)


def test_p0b_p0c_p1b_dirty_empty_reload_dp_live_guard_and_unsupported_executor():
    """Reject empty recovery and live DP writes.

    Unsupported executors leave admission open.
    """
    from lmdeploy.pytorch.engine.executor.base import ExecutorBase

    scheduler = _scheduler()
    engine = _transaction_engine(scheduler)
    engine.dist_config = SimpleNamespace(dp=2)
    with pytest.raises(RuntimeError, match='dp > 1'):
        engine.update_params(SimpleNamespace(serialized_named_tensors='payload', finished=True))
    assert getattr(engine, '_live_update_blocked', None) is None and not engine.req_manager.is_request_blocked(
        RequestType.ADD_MESSAGE)
    # Distributed live DP>1 forwards reject_reason instead of raising before worker drain.
    ok, msg = asyncio.run(engine.update_weights_from_distributed(
        SimpleNamespace(group_name='g', names=['w'], finished=True)))
    assert not ok and 'dp > 1' in msg
    assert engine.executor.update_weights_from_distributed.call_args.args[1] is not None

    # P1-B: ExecutorBase.update_params (UniExecutor/MPExecutor) restores ready instead of dirty.
    engine.dist_config = SimpleNamespace(dp=1)

    class _NoUpdateParamsExecutor(ExecutorBase):
        pass

    engine.executor = _NoUpdateParamsExecutor.__new__(_NoUpdateParamsExecutor)
    with pytest.raises(NotImplementedError):
        engine.update_params(SimpleNamespace(serialized_named_tensors='payload', finished=True))
    assert getattr(engine, '_live_update_blocked', None) is None and not engine.req_manager.is_request_blocked(
        RequestType.ADD_MESSAGE)

    # P0-B: dirty engine rejects empty serialized_named_tensors recovery.
    engine = _transaction_engine(scheduler)
    worker = engine.executor.worker
    worker._dirty_weight_roles = {0}
    engine.executor.update_params.side_effect = worker.update_params
    with pytest.raises(RuntimeError, match='full reload'):
        engine.update_params(SimpleNamespace(serialized_named_tensors=[], finished=True))
    assert engine._live_update_blocked is not None


def test_p1a_all_rank_zero_write_ipc_missing_handle_preserves_committed_store_version(monkeypatch):
    """P1-A: missing ZMQ handle before entering transport leaves committed Store version & ready intact."""
    from lmdeploy.pytorch.engine.weight_update import WeightUpdateRejected
    from lmdeploy.serve.openai.protocol import UpdateWeightsFromIPCRequest

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.all_context = nullcontext
    agent.kv_connector = None
    agent._rl_store_needs_commit = False
    agent._checkpoint_engine_zmq_ctx = object()
    agent.dist_config = SimpleNamespace(world_size=1, tp=1, attn_tp=1)
    agent.dist_ctx = SimpleNamespace(rank=0, cpu_group=None)
    agent.cache_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(
        kv_connector='MooncakeStoreConnector',
        kv_connector_extra_config={'rl_weight_versioning': True, 'weight_version': 'v1'},
    ))
    monkeypatch.setattr('importlib.import_module', lambda _: SimpleNamespace(update_weights_from_ipc=Mock()))
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(uuid='0'))
    res = agent.update_weights_from_ipc(UpdateWeightsFromIPCRequest(zmq_handles={'GPU-99': 'ipc://x'},
                                                                    weight_version='v2'))
    assert isinstance(res, WeightUpdateRejected) and not res.success
    assert agent.can_reuse_weight_version('v1')


def test_p1c_ray_and_agent_sleep_drain_inflight_work(monkeypatch):
    """P1-C: RayExecutor.sleep drains _prev_out and BaseModelAgent.sleep awaits _step_idle & _postprocess_task."""
    from lmdeploy.pytorch.engine.executor.ray_executor import RayExecutor

    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(torch.cuda, 'empty_cache', Mock())
    order = []
    loop = asyncio.new_event_loop()
    try:
        async def _run():
            fut = asyncio.get_running_loop().create_future()

            async def _finish_prev():
                await asyncio.sleep(0.01)
                order.append('prev_out')
                fut.set_result('ok')

            ex = RayExecutor.__new__(RayExecutor)
            ex._prev_out = [fut]
            ex._prev_inputs = object()
            ex._output_steps = []
            ex._kv_output_aggregator = Mock()

            async def _rpc(method, args):
                order.append(method)

            ex.collective_rpc_async = _rpc
            asyncio.create_task(_finish_prev())
            await ex.sleep(1)
            assert order == ['prev_out', 'sleep'] and ex._prev_out is None

            # BaseModelAgent.sleep awaits _step_idle before clearing state_cache_engine.
            agent = BaseModelAgent.__new__(BaseModelAgent)
            agent.memdecode_agent = None
            agent.dist_config = SimpleNamespace(dp=1, world_size=1)
            agent.state = SimpleNamespace(is_sleeping=False, to_sleep=asyncio.Event())
            agent._step_idle = asyncio.Event()
            agent._postprocess_task = None
            agent.cache_config = SimpleNamespace(kv_transfer_config=None)
            agent.shutdown_kv_connector = Mock(side_effect=lambda: order.append('shutdown_kv'))
            agent._close_pd_runtime = Mock()
            agent._advance_rl_store_weight_version = Mock()
            agent.reset_graph_runner = Mock()
            agent.reset_runtime_state = Mock()
            agent.patched_model = SimpleNamespace(get_model=lambda: SimpleNamespace(to=Mock()))
            agent.spec_agent = SimpleNamespace(get_model=lambda: None)

            async def _release_step():
                await asyncio.sleep(0.01)
                order.append('step_done')
                agent._step_idle.set()

            async def _finish_postprocess():
                await agent._step_idle.wait()
                await asyncio.sleep(0)
                order.append('postprocess_done')

            agent._postprocess_task = asyncio.create_task(_finish_postprocess())
            asyncio.create_task(_release_step())
            await agent.sleep(1)
            assert order.index('step_done') < order.index('postprocess_done') < order.index('shutdown_kv')
            assert agent._postprocess_task is None

        loop.run_until_complete(_run())
    finally:
        loop.close()


def test_p1e_out_of_range_engram_layer_forces_exact():
    """P1-E: engram_layer_ids=[1, 40] with num_layers=40, cut=20 forces exact matching model runtime."""
    from lmdeploy.pytorch.config import CacheConfig
    from lmdeploy.pytorch.configurations.deepseek_v41 import DeepseekV41ModelConfigBuilder

    hf = SimpleNamespace(
        num_hidden_layers=40, hidden_size=5120, num_attention_heads=64, vocab_size=256,
        kv_source_layer_ids=[1, 20], index_source_layer_ids=[1, 20],
        engram_layer_ids=[1, 40], compress_ratios=[0] + [2] * 19 + [1] * 20, sliding_window=128,
    )
    cfg = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=8, num_gpu_blocks=64,
                      enable_prefix_caching=True, swa_recovery_policy='hot_swa_plus_bounded_replay',
                      hot_swa_pool_slots=32)
    DeepseekV41ModelConfigBuilder.build(hf, cache_config=cfg)
    assert cfg.swa_recovery_policy == 'exact' and cfg.hot_swa_pool_slots == 0


def test_p2a_explicit_total_tokens_mismatch_rejected():
    """P2-A: explicit total_tokens != cu_q_seqlens[-1] is rejected on CPU direct metadata construction."""
    from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata

    attn = SimpleNamespace(
        is_decoding=False,
        q_seqlens=torch.tensor([5, 6], dtype=torch.int32),
        kv_seqlens=torch.tensor([5, 6], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 5, 11], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, 5, 11], dtype=torch.int32),
        block_offsets=torch.zeros((2, 2), dtype=torch.int32),
        q_start_loc=torch.tensor([0, 5], dtype=torch.int32),
    )
    ctx = SimpleNamespace(
        is_decoding=False, max_q_seqlen=6, max_kv_seqlen=6, sum_kv_seqlen=11,
        cache_config=SimpleNamespace(block_size=64),
    )
    with pytest.raises(ValueError, match='Inconsistent total_tokens'):
        V41AttentionMetadata.from_step_context(attn, ctx, window_size=128, total_tokens=12)
    attn_no_cu = SimpleNamespace(
        is_decoding=False, q_seqlens=attn.q_seqlens, kv_seqlens=attn.kv_seqlens,
        cu_seqlens_q=None, cu_seqlens_k=attn.cu_seqlens_k, block_offsets=attn.block_offsets,
        q_start_loc=attn.q_start_loc,
    )
    with pytest.raises(ValueError, match='Inconsistent total_tokens'):
        V41AttentionMetadata.from_step_context(attn_no_cu, ctx, window_size=128, total_tokens=12)


def test_p0b_finalize_failure_retains_mutated_flag_and_forces_full_reload():
    """Preserve write evidence across finalize failure so abort forces a full
    reload."""
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM

    model = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    model.layers = []
    model._in_online_weight_update = False
    model._online_weights_mutated = False
    model._uncommitted_online_update = False
    model._online_update_aborted = False
    model._online_engram_keys = set()
    model._online_engram_touched_layers = set()
    model._online_engram_invalidated_layers = set()
    model._requires_full_reload = False
    model._online_update_tx_id = 0
    model._online_capabilities_synced = False
    model._online_update_touched_moe_layers = set()
    model._last_update_touched_moe_layers = set()
    model._retired_replay_pools = []
    model._has_completed_initial_load = True
    model._initial_load_completed_this_update = False
    model._weights_materialized = True
    model._load_buffers = {}
    model._loaded_checkpoint_keys = {'embed.weight'}
    model._auto_quantized_scale_keys = set()
    model._clear_replay_tail_graphs = Mock()
    model.get_missing_checkpoint_weights = Mock(return_value={'embed.weight'})

    model.begin_weight_update()
    model._online_weights_mutated = True
    model._load_buffers['wo_a'] = torch.ones(1)
    with pytest.raises(RuntimeError, match='Unpaired wo_a'):
        model.process_weights_after_loading()
    assert model._online_weights_mutated is True
    model.abort_weight_update()
    assert model._has_completed_initial_load is False
    assert not model._loaded_checkpoint_keys and not model._load_buffers
    model.begin_weight_update()
    with pytest.raises(RuntimeError, match='Missing 1 DeepSeek-V4.1'):
        model.process_weights_after_loading()


def test_p1a_valid_handle_zero_tensor_ipc_failure_preserves_store_version(monkeypatch):
    """P1-A: valid ZMQ handle followed by 0-tensor IPC stream failure restores pre-round Store commit state."""
    from lmdeploy.pytorch.engine.weight_update import WeightUpdateRejected
    from lmdeploy.serve.openai.protocol import UpdateWeightsFromIPCRequest

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.all_context = nullcontext
    agent.kv_connector = None
    agent._rl_store_needs_commit = False
    agent._checkpoint_engine_zmq_ctx = object()
    agent.dist_config = SimpleNamespace(world_size=1, tp=1, attn_tp=1)
    agent.dist_ctx = SimpleNamespace(rank=0, cpu_group=None)
    agent.cache_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(
        kv_connector='MooncakeStoreConnector',
        kv_connector_extra_config={'rl_weight_versioning': True, 'weight_version': 'v1'},
    ))
    worker = SimpleNamespace(update_weights_from_ipc=Mock(side_effect=RuntimeError('ipc stream dropped')))
    monkeypatch.setattr('importlib.import_module', lambda _: worker)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(uuid='0'))
    res = agent.update_weights_from_ipc(UpdateWeightsFromIPCRequest(zmq_handles={'GPU-0': 'ipc://x'},
                                                                    weight_version='v2'))
    assert isinstance(res, WeightUpdateRejected) and not res.success
    assert agent.can_reuse_weight_version('v1') and not agent.can_reuse_weight_version('v2')


def _exercise_unfrozen_engram_updates(rank, rendezvous):
    import base64
    import pickle
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from lmdeploy.pytorch.engine.model_agent import agent as agent_mod
    from lmdeploy.serve.openai.protocol import UpdateParamsRequest, UpdateWeightsFromIPCRequest
    from lmdeploy.utils import FlattenedTensorBucket

    timeout = timedelta(seconds=20)
    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timeout)
    try:
        engram_group = dist.new_group(backend='gloo', timeout=timeout)
        weight, scale = 'layers.1.engram.embed.weight', 'layers.1.engram.embed.scale'
        loads = []

        def load_weights(weights):
            items = [(name, tensor.item()) for name, tensor in weights]
            loads.append(items)
            if any(name in (weight, scale) for name, _ in items):
                peers = [None, None]
                dist.all_gather_object(peers, items, group=engram_group)
                assert peers[0] == peers[1]

        model = SimpleNamespace(_engram_embed_names={weight, scale}, load_weights=load_weights)
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.all_context = nullcontext
        agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        agent.backend_config = SimpleNamespace(eager_mode=False)
        agent.state = SimpleNamespace(is_sleeping=True)
        agent.dist_config = SimpleNamespace(dp=1, world_size=2)
        agent.dist_ctx = SimpleNamespace(cpu_group=dist.group.WORLD, tp_group=SimpleNamespace(rank=rank))
        agent.patched_model = SimpleNamespace(get_model=lambda: model)
        agent.spec_agent = SimpleNamespace(get_model=lambda: None, split_updated_weights=lambda ws: (ws, []))
        agent._checkpoint_engine_zmq_ctx = object()
        agent._update_params_ipc_event = None
        agent.reset_graph_runner = Mock()

        def receive(_ctx, _handle, *, device_id, run, post_hook):
            assert post_hook is None
            for bucket in buckets:
                run(bucket)
                for _, tensor in bucket:
                    tensor.zero_()  # CE reuses its buffers immediately.
            assert all(name == 'regular' for items in loads for name, _ in items)
            if rank == 0:
                assert agent._deferred_engram_embeds[0][1].item() == 2
                assert not agent.has_dirty_weight_update() or loads == [[('regular', 1)]]

        worker = SimpleNamespace(update_weights_from_ipc=receive)
        ipc = UpdateWeightsFromIPCRequest(zmq_handles={'GPU-0': 'ep0', 'GPU-1': 'ep1'})
        with (
            patch.object(agent_mod, 'importlib', SimpleNamespace(import_module=lambda _: worker)),
            patch.object(agent_mod, 'process_weights_after_loading'),
            patch.object(torch.cuda, 'current_device', return_value=rank),
            patch.object(torch.cuda, 'get_device_properties', return_value=SimpleNamespace(uuid=rank)),
            patch.object(torch.cuda, 'synchronize'),
            patch.object(torch.cuda, 'empty_cache'),
        ):
            # An empty peer transfer or a missing embed must reject before the first table write.
            buckets = [[(weight, torch.tensor(2))]] if rank == 0 else []
            result = agent.update_weights_from_ipc(ipc)
            assert isinstance(result, WeightUpdateRejected) and 'received no tensors' in result.message
            assert not loads and not getattr(agent, '_deferred_engram_embeds', None)

            buckets = ([[(weight, torch.tensor(2)), (scale, torch.tensor(3))]] if rank == 0
                       else [[(weight, torch.tensor(2))]])
            result = agent.update_weights_from_ipc(ipc)
            assert isinstance(result, WeightUpdateRejected) and 'manifest' in result.message
            assert not loads and not getattr(agent, '_deferred_engram_embeds', None)

            # Retry with different bucket counts, ordering and boundaries on each rank.
            w, s, regular = (weight, torch.tensor(2)), (scale, torch.tensor(3)), ('regular', torch.tensor(1))
            buckets = [[w, regular], [s]] if rank == 0 else [[s, regular, w]]
            ok, message = agent.update_weights_from_ipc(ipc)
            assert ok, message
            assert loads == [[('regular', 1)], [(scale, 3), (weight, 2)]]
            assert not getattr(agent, '_deferred_engram_embeds', None)
            loads.clear()

            def payload(items):
                bucket = FlattenedTensorBucket(named_tensors=items)
                return base64.b64encode(pickle.dumps({'metadata': bucket.metadata})).decode()

            good = payload([(weight, torch.ones(1))])
            for other, finished, error in (
                (payload([]), False, 'manifest'),
                (payload([(weight, torch.ones(1, dtype=torch.int32))]), True, 'manifest'),
                (base64.b64encode(b'!').decode(), True, 'invalid load key'),
            ):
                agent._update_params_ipc_tensor = torch.ones(1)
                req = UpdateParamsRequest(serialized_named_tensors=[good, other],
                                          load_format='flattened_bucket', finished=finished)
                with pytest.raises((RuntimeError, pickle.UnpicklingError), match=error):
                    agent.update_params(req)
                assert not loads and not agent.has_dirty_weight_update()

            # P1-NORM-3: reversed [weight, scale] vs [scale, weight] order in update_params
            # must be rejected in pre-vote before load_weights() writes any regular weights.
            p0 = payload([('regular', torch.ones(1)), (weight, torch.ones(1)), (scale, torch.ones(1))])
            p1 = payload([('regular', torch.ones(1)), (scale, torch.ones(1)), (weight, torch.ones(1))])
            agent._update_params_ipc_tensor = torch.ones(3)
            req = UpdateParamsRequest(serialized_named_tensors=[p0, p1],
                                      load_format='flattened_bucket', finished=True)
            with pytest.raises(RuntimeError, match='manifest'):
                agent.update_params(req)
            assert not loads and not agent.has_dirty_weight_update()
    finally:
        dist.destroy_process_group()


def test_unfrozen_engram_ipc_and_update_params_pre_vote(tmp_path, monkeypatch):
    if not torch.distributed.is_gloo_available():
        pytest.skip('Gloo required')
    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '0')
    torch.multiprocessing.spawn(_exercise_unfrozen_engram_updates, args=((tmp_path / 'engram').as_uri(),), nprocs=2)


def test_p1_norm_2_engram_ipc_host_staging_and_shm_non_writer_stub(monkeypatch):
    """P1-NORM-2: deferred unfrozen Engram IPC staging validates eagerly, avoids GPU HBM, and stubs non-rank0 SHM."""
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.models.deepseek_v41.engram import V41Engram

    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '0')
    store = SimpleNamespace(
        placement='cpu',
        num_embeddings=16,
        head_dim=32,
        block_size=32,
        _offloaded_weight=None,
        _offloaded_scale=None,
        _shm_handle=object(),
        _shm_pg=object(),
        _shm_world_size=8,
        _shm_rank=0,
    )
    engram = V41Engram.__new__(V41Engram)
    engram.store = store
    model = SimpleNamespace(layers=[SimpleNamespace(engram=None), SimpleNamespace(engram=engram)])
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.patched_model = SimpleNamespace(get_model=lambda: model)

    name = 'layers.1.engram.embed.weight'
    src = torch.full((16, 32), 7, dtype=torch.uint8)

    # Writer rank (shm_rank=0): stages full independent CPU copy.
    staged0 = agent._stage_deferred_engram_embed(name, src)
    assert staged0.device.type == 'cpu' and staged0.shape == (16, 32) and staged0.dtype == torch.uint8
    assert staged0.data_ptr() != src.data_ptr()
    src.zero_()
    assert staged0.eq(7).all()

    # Non-writer SHM rank (shm_rank=3): keeps exact shape/dtype in a 1-byte stride-0 CPU view (0 full-table copy).
    store._shm_rank = 3
    src2 = torch.full((16, 32), 9, dtype=torch.uint8)
    staged3 = agent._stage_deferred_engram_embed(name, src2)
    assert staged3.device.type == 'cpu' and staged3.shape == (16, 32) and staged3.dtype == torch.uint8
    assert staged3.untyped_storage().nbytes() == 1
    assert engram._validate_online_embed_inputs(name, staged3, need_data=False)[0] is True

    # Invalid shape/dtype fails eagerly during staging while the IPC handle is still open.
    with pytest.raises(ValueError, match='Shape mismatch'):
        agent._stage_deferred_engram_embed(name, torch.zeros((4, 32), dtype=torch.uint8))


def test_prestart_sync_update_serializes_sleep_and_other_writers():
    import threading

    engine = _transaction_engine(_scheduler())
    entered, resume = threading.Event(), threading.Event()
    commit = engine.executor.update_params.side_effect
    request = SimpleNamespace(finished=True)

    def write(req):
        entered.set()
        assert resume.wait(5)
        return commit(req)

    async def run():
        engine.executor.update_params.side_effect = write
        first = asyncio.create_task(asyncio.to_thread(engine.update_params, request))
        assert await asyncio.to_thread(entered.wait, 5)
        try:
            with pytest.raises(RuntimeError, match='running'):
                engine.update_params(request)
            sleep = asyncio.create_task(engine.sleep())
            await asyncio.sleep(0)
            assert not sleep.done()
            engine.executor.sleep.assert_not_called()
        finally:
            resume.set()
        await first
        await sleep
        assert engine.executor.get_weight_update_state() == (False, 1, None)
        assert engine.req_manager.is_request_blocked(RequestType.ADD_SESSION)

    asyncio.run(run())


def test_live_dp_reject_drains_only_trainer_group(monkeypatch):
    engine = _transaction_engine(_scheduler())
    worker = engine.executor.worker
    engine.dist_config = worker.dist_config = SimpleNamespace(dp=2, world_size=2)
    worker.dist_ctx = SimpleNamespace(cpu_group=object())
    trainer = object()
    worker._model_update_group = {'g': trainer}
    worker._vote_receive_plan = Mock(side_effect=AssertionError('live DP cannot vote'))
    worker._load_updated_weight_bucket = Mock(side_effect=AssertionError('live DP cannot write'))
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 'cpu')
    receive = Mock()
    monkeypatch.setattr(torch.distributed, 'broadcast', receive)
    engine.executor.update_weights_from_distributed.side_effect = worker.update_weights_from_distributed
    req = SimpleNamespace(group_name='g', names=['weight'], dtypes=['float32'], shapes=[[4]],
                          load_format=None, finished=True)
    ok, message = asyncio.run(engine.update_weights_from_distributed(req))
    assert not ok and 'dp > 1' in message
    receive.assert_called_once()
    assert receive.call_args.kwargs['group'] is trainer
    receive.return_value.wait.assert_called_once()
    worker._vote_receive_plan.assert_not_called()
    worker._load_updated_weight_bucket.assert_not_called()
    assert worker.get_weight_update_state() == (False, 0, None)
    assert not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
