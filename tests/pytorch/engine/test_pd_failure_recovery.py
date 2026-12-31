# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

from lmdeploy.messages import ResponseType
from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.disagg.conn.protocol import MigrationProtocol, MigrationRequest, PDControlRequest
from lmdeploy.pytorch.disagg.messages import PDTransferResult
from lmdeploy.pytorch.engine.engine_loop import EngineLoop, EngineLoopConfig
from lmdeploy.pytorch.messages import SequenceMeta, UpdateTokenMode
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy


def make_transfer(migrate, logprobs=None, *, admit=True, decode_scheduler=None):
    def scheduler():
        return Scheduler(SchedulerConfig(max_batches=2, max_session_len=32),
                         CacheConfig(max_batches=2, block_size=4, num_gpu_blocks=8, num_cpu_blocks=0),
                         SequenceMeta(4, strategy=ARSequenceStrategy()))

    prefill, decode = scheduler(), decode_scheduler if decode_scheduler is not None else scheduler()
    source = prefill.add_session(1).add_sequence(np.arange(8), preserve_cache=True)
    source.pd_prompt_tokens = np.arange(8)
    prefill.block_manager.allocate(source)
    source.sampling_param.random_seed = 42
    source.update_token_ids(np.array([8]), mode=UpdateTokenMode.PREFILL)
    handoff = prefill.pd_coordinator.publish(source, 'schema', [], first_token_logprobs=logprobs)
    handoff = type(handoff).model_validate_json(handoff.model_dump_json())
    migration = MigrationRequest(protocol=MigrationProtocol.RDMA, remote_engine_id='prefill',
                                 remote_session_id=1, handoff=handoff)
    target = decode.add_session(2).add_sequence(np.arange(8), migration_request=migration)
    target.resp = SimpleNamespace(type=ResponseType.SUCCESS, data=None, is_done=False)
    decode.pd_coordinator.enqueue_receive(target)
    if admit:
        decode.pd_coordinator.receives[target.seq_id].lease_deadline = monotonic() + 300
        assert decode.schedule_migration() == [target]

    async def control(peer, request):
        sequence = prefill.pd_coordinator.control(request)
        if sequence is not None:
            prefill.end_session(sequence.session_id)

    notifications = []

    async def flush_controls():
        for peer, request in notifications:
            try:
                await loop.engine_conn.control(peer, request)
            except ValueError:
                pass  # A terminal rejection is logged, not retried by the connection owner.
        notifications.clear()

    responses = []
    loop = EngineLoop(
        req_manager=SimpleNamespace(response=lambda resp: responses.append(resp.type)), scheduler=decode,
        state_checkpoints=decode.state_checkpoints, executor=SimpleNamespace(migrate=migrate),
        seq_strategy=ARSequenceStrategy(),
        inputs_maker=SimpleNamespace(has_pending_long_context_chunk=lambda: False),
        config=EngineLoopConfig(role=EngineRole.Decode),
        engine_conn=SimpleNamespace(local_engine_id='decode', control=control,
                                    queue_control=lambda peer, request: notifications.append((peer, request)),
                                    flush_controls=flush_controls))
    return loop, prefill, target, responses


@pytest.mark.parametrize('store_first', [True, False])
def test_receive_cannot_reuse_prefetched_decode_tail(store_first):
    loop, _, incoming, _ = make_transfer(None, admit=False)
    scheduler = loop.scheduler
    pages = scheduler.block_manager
    lifecycle = scheduler.sequence_lifecycle
    old = scheduler.add_session(3).add_sequence(np.arange(10))
    pages.allocate(old)
    old.activate()
    scheduler.activate_seqs([old])
    physical = pages.get_block_table(old).copy()
    current = lifecycle.submit_pd_forward([old])
    ahead = lifecycle.submit_pd_forward([old])
    with pytest.raises(RuntimeError, match='Out-of-order'):
        lifecycle.complete_pd_forward(ahead)
    assert not lifecycle.complete_pd_forward(current)
    old.finish()
    # A final Store save owns completed blocks only. The outstanding
    # speculative forward can still write into the third, partial block.
    saved = old.logical_blocks[:2].copy()
    pages.pin_logical_blocks(saved)
    scheduler.end_session(old.session_id)
    assert not old.num_blocks and pages.get_num_free_gpu_blocks() == 5
    receive = scheduler.pd_coordinator.receives[incoming.seq_id]
    receive.lease_deadline = monotonic() + 300
    assert scheduler.schedule_migration() == [incoming]
    assert set(physical).isdisjoint(dst for _, dst in receive.request.block_pairs)
    free = pages.get_num_free_gpu_blocks()
    if store_first:
        pages.release_logical_blocks(saved)
        assert pages.get_num_free_gpu_blocks() == free
    assert lifecycle.complete_pd_forward(ahead)
    if not store_first:
        assert pages.get_num_free_gpu_blocks() == free + 1
        pages.release_logical_blocks(saved)
    assert pages.get_num_free_gpu_blocks() == free + 3


@pytest.mark.parametrize('retire', ['complete', 'drain', 'end_session', 'already_complete', 'wait_for_capacity'])
def test_prefix_dedup_keeps_pending_decode_pages_out_of_pd_receives(retire):
    # Four pages are held during deduplication. Admission needs three more
    # for the incoming row and one growth page for each of the two rows.
    blocks = 8 if retire == 'wait_for_capacity' else 9
    scheduler = Scheduler(SchedulerConfig(max_batches=2, max_session_len=32, prefill_interval=4),
                          CacheConfig(max_batches=2, block_size=4, num_gpu_blocks=blocks, num_cpu_blocks=0,
                                      enable_prefix_caching=True, role=EngineRole.Decode),
                          SequenceMeta(4, strategy=ARSequenceStrategy()))
    _, _, incoming, _ = make_transfer(None, admit=False, decode_scheduler=scheduler)
    pages = scheduler.block_manager
    lifecycle = scheduler.sequence_lifecycle
    trie = scheduler.block_trie

    # A previous request has already published this continuation.
    tokens = np.arange(8) + 32
    cached = scheduler.add_session(3).add_sequence(tokens)
    pages.allocate(cached)
    trie.allocate(cached)
    canonical = pages.get_block_table(cached).copy()
    scheduler.end_session(cached.session_id)

    # The decode forward filling the last slot is still using its private
    # page when CPU prefetch grows the table and finds the same trie path.
    seq = scheduler.add_session(4).add_sequence(tokens[:-1])
    trie.match(seq)
    pages.allocate(seq)
    seq.update_token_ids(tokens[-1:], mode=UpdateTokenMode.PREFILL)
    seq.activate()
    scheduler.activate_seqs([seq])
    tail_block = seq.logical_blocks[-1]
    tail = pages.get_block_table(seq)[-1]
    assert tail != canonical[-1]
    previous = lifecycle.submit_pd_forward([seq])
    current = lifecycle.submit_pd_forward([seq])
    if retire == 'already_complete':
        assert not lifecycle.complete_pd_forward(previous)
        assert not lifecycle.complete_pd_forward(current)
    assert scheduler.schedule_running([seq]) == [True]
    assert np.array_equal(pages.get_block_table(seq)[:2], canonical)
    if retire == 'already_complete':
        # Immediate release does not depend on the allocator's reuse order.
        assert pages.allocator.get_ref_count(tail_block) == 0
        return
    assert not lifecycle.complete_pd_forward(previous)
    if retire == 'end_session':
        scheduler.end_session(seq.session_id)
        assert not seq.num_blocks
    receive = scheduler.pd_coordinator.receives[incoming.seq_id]
    receive.lease_deadline = monotonic() + 300
    if retire == 'wait_for_capacity':
        # The replaced page only becomes available after the last writer finishes.
        assert scheduler.schedule_migration() == []
        assert pages.allocator.get_ref_count(tail_block) == 1
        assert lifecycle.complete_pd_forward(current)
        assert pages.allocator.get_ref_count(tail_block) == 0
        assert scheduler.schedule_migration() == [incoming]
        assert np.array_equal(pages.get_block_table(seq)[:2], canonical)
        return
    assert scheduler.schedule_migration() == [incoming]
    assert tail not in {dst for _, dst in receive.request.block_pairs}
    assert pages.allocator.get_ref_count(tail_block) == 1
    free = pages.get_num_free_gpu_blocks()
    if retire == 'drain':
        lifecycle.drain_pd_forwards()
    else:
        assert lifecycle.complete_pd_forward(current)
    assert pages.allocator.get_ref_count(tail_block) == 0
    # Ending the session also releases the new private page after the shared prefix.
    assert pages.get_num_free_gpu_blocks() == free + (2 if retire == 'end_session' else 1)
    if retire != 'end_session':
        assert np.array_equal(pages.get_block_table(seq)[:2], canonical)


def test_recomputed_sequence_keeps_its_new_table_when_old_forward_completes():
    loop, _, _, _ = make_transfer(None, admit=False)
    scheduler = loop.scheduler
    pages = scheduler.block_manager
    lifecycle = scheduler.sequence_lifecycle
    seq = scheduler.add_session(3).add_sequence(np.arange(6))
    pages.allocate(seq)
    old = pages.get_block_table(seq).copy()
    first = lifecycle.submit_pd_forward([seq])
    seq.state.release_paging_resources()
    pages.allocate(seq)
    new = pages.get_block_table(seq).copy()
    assert len(old) == len(new) == 2 and set(old).isdisjoint(new)
    second = lifecycle.submit_pd_forward([seq])
    assert lifecycle.complete_pd_forward(first)
    assert pages.get_num_free_gpu_blocks() == 6
    np.testing.assert_array_equal(pages.get_block_table(seq), new)
    assert not lifecycle.complete_pd_forward(second)
    scheduler.end_session(seq.session_id)
    assert pages.get_num_free_gpu_blocks() == 8


@pytest.mark.parametrize('connector_only', [False, True])
def test_sleep_drains_prefetched_forward_before_parking(connector_only):
    from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
    from lmdeploy.pytorch.engine.model_agent.agent import BatchedOutputs

    async def run():
        loop, _, _, _ = make_transfer(None, admit=False)
        scheduler = loop.scheduler
        pages = scheduler.block_manager
        free = pages.get_num_free_gpu_blocks()
        seq = scheduler.add_session(3).add_sequence(np.arange(6))
        pages.allocate(seq)
        pending = []
        prefetched = asyncio.Event()
        release = asyncio.Event()

        async def submit():
            assert not loop._sleep_requested
            if pending and connector_only:
                pending.append(None)
                return dict(inputs=None, delta=None, cache_inputs=None), []
            forward_id = scheduler.sequence_lifecycle.submit_pd_forward([seq])
            pending.append(forward_id)
            delta = SimpleNamespace(ssm_checkpoint_state_ids=None)
            cache = CacheCheckpointInputs(pd_forward_id=forward_id)
            return dict(inputs=None, delta=delta, cache_inputs=cache), [seq]

        async def output():
            if pending[0] == 1:
                prefetched.set()
                await release.wait()
            else:
                assert loop._sleep_requested and not loop._main_sleep_drain_event.is_set()
            return BatchedOutputs(None, None, pd_forward_id=pending.pop(0))

        async def sleep():
            await prefetched.wait()
            assert pending == [1, None if connector_only else 2]
            scheduler.end_session(seq.session_id)
            assert pages.get_num_free_gpu_blocks() == free - 2
            release.set()
            await loop.drain_for_sleep()
            assert not pending
            assert pages.get_num_free_gpu_blocks() == free
            loop.stop_event.set()
            loop.resume_from_sleep()

        loop.inputs_maker.send_next_inputs = submit
        loop.inputs_maker.prefetch_next_inputs = submit
        loop.inputs_maker.update_running_seqs = lambda *_: None
        loop.inputs_maker.preempt_invalid_decode_seqs = lambda: None
        loop.executor.get_output_async = output
        await asyncio.wait_for(asyncio.gather(loop.main_loop(), loop.migration_loop(), sleep()), timeout=3)

    asyncio.run(run())


@pytest.mark.parametrize('case', ['ok', 'missing', 'stale', 'dispatch_failure'])
def test_end_during_dispatch_defers_pages_until_matching_output_or_worker_drain(case):
    import torch

    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
    from lmdeploy.pytorch.engine.model_agent.agent import BatchedOutputs

    loop, _, _, _ = make_transfer(None, admit=False)
    scheduler = loop.scheduler
    pages = scheduler.block_manager
    old = scheduler.add_session(3).add_sequence(np.arange(6))
    pages.allocate(old)
    free = pages.get_num_free_gpu_blocks()
    delta = SimpleNamespace(ssm_checkpoint_state_ids=None)

    async def dispatch(payload):
        assert payload['cache_inputs'].pd_forward_id == 1
        scheduler.end_session(old.session_id)
        assert not old.num_blocks and pages.get_num_free_gpu_blocks() == free
        if case == 'dispatch_failure':
            raise RuntimeError('dispatch failed')

    async def output():
        if case == 'missing':
            return None
        return BatchedOutputs(torch.tensor([7]), torch.tensor([False]), pd_forward_id=1 if case == 'ok' else 2)

    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(role=EngineRole.Decode, enable_decode_checkpoints=False)
    maker.scheduler = scheduler
    maker.executor = SimpleNamespace(forward_async=dispatch, get_output_async=output)
    maker.do_prefill = lambda: False
    maker._make_forward_inputs = lambda *_: dict(running=[old], inputs=None, delta=delta, cache_inputs=None)
    loop.executor = maker.executor
    loop.inputs_maker = SimpleNamespace(update_running_seqs=lambda *_: None)
    loop._sleep_requested = True
    loop._finish_forward_output = lambda *_: None

    async def run():
        payload, rows = await maker.prefetch_next_inputs()
        await loop._main_loop_get_outputs(rows, payload)

    if case == 'ok':
        asyncio.run(run())
        assert loop.migration_event.is_set()
    else:
        with pytest.raises(RuntimeError, match='dispatch failed|PD completion'):
            asyncio.run(run())
        assert pages.get_num_free_gpu_blocks() == free
        assert not loop.migration_event.is_set()
        scheduler.finish_kv_transfers_after_worker_drain()
    assert pages.get_num_free_gpu_blocks() == free + 2
    scheduler.finish_kv_transfers_after_worker_drain()
    assert pages.get_num_free_gpu_blocks() == free + 2


@pytest.mark.parametrize('max_new_tokens', [1, 2])
def test_received_first_token_logprobs_use_normal_response_assembly(max_new_tokens):
    async def run():
        async def migrate(batch):
            return [PDTransferResult(transfer_id=batch.receives[0].handoff.transfer_id, status='completed')]

        loop, _, seq, _ = make_transfer(migrate, [[[-0.2, -0.2, -1.7], [8, 8, 9]]])
        seq.sampling_param.max_new_tokens = max_new_tokens
        seq.resp.data = None
        await loop._receive_handoff(seq)
        await loop.engine_conn.flush_controls()
        output = loop.resp_queue.get_nowait()[seq.session_id]
        assert output.token_ids.tolist() == [8]
        assert output.finish == (max_new_tokens == 1)
        loop._update_logprobs([output])
        assert seq.resp.data['logprobs'] == [{8: -0.2, 9: -1.7}]

    asyncio.run(run())


@pytest.mark.parametrize('terminal', ['completed', 'failed_drained'])
def test_cancelled_receive_survives_300s_on_both_peers_until_drain(terminal, monkeypatch):
    import time

    from lmdeploy.pytorch.engine import engine_loop
    from lmdeploy.pytorch.paging import pd_coordinator

    async def run():
        started, complete = asyncio.Event(), asyncio.Event()

        async def migrate(batch):
            started.set()
            await complete.wait()
            return [PDTransferResult(transfer_id=batch.receives[0].handoff.transfer_id, status=terminal)]

        loop, prefill, seq, responses = make_transfer(migrate)
        owner, source = loop.scheduler.pd_coordinator, prefill.pd_coordinator
        clock = [monotonic()]
        monkeypatch.setattr(engine_loop, 'time', SimpleNamespace(monotonic=lambda: clock[0], time=time.time))
        monkeypatch.setattr(pd_coordinator, 'monotonic', lambda: clock[0])
        controls = []
        control = loop.engine_conn.control

        async def record(peer, request):
            controls.append(request.action)
            await control(peer, request)

        loop.engine_conn.control = record
        task = asyncio.create_task(loop._receive_handoff(seq))
        await asyncio.wait_for(started.wait(), 2)
        assert controls == ['claim']
        loop.scheduler.end_session(seq.session_id)
        async def wait_for_error():
            while not responses:
                await asyncio.sleep(.01)

        await asyncio.wait_for(wait_for_error(), 3)
        await loop.engine_conn.flush_controls()
        assert source.exports[seq.migration_request.handoff.transfer_id].revoked
        for _ in range(11):
            clock[0] += 31
            previous = len(controls)

            async def wait_for_renewal():
                while len(controls) == previous:
                    await asyncio.sleep(.01)

            await asyncio.wait_for(wait_for_renewal(), 2)
            assert controls[-1] == 'renew'
            assert source.expire_exports(clock[0]) == []
        assert owner.snapshot()['oldest_quarantine_seconds'] == pytest.approx(341)
        assert owner.snapshot()['pinned_blocks'] == 3 and source.snapshot()['pinned_blocks'] == 2
        assert not task.done() and responses == [ResponseType.INTERNAL_ENGINE_ERROR]
        complete.set()
        await asyncio.wait_for(task, 2)
        await loop.engine_conn.flush_controls()
        assert controls == ['claim', 'revoke'] + ['renew'] * 11 + ['release']
        assert not owner.has_pending() and not source.has_pending()
        assert owner.forced_releases == source.forced_releases == 0
        assert loop.scheduler.block_manager.get_num_free_gpu_blocks() == 8
        assert prefill.block_manager.get_num_free_gpu_blocks() == 8
        assert loop.resp_queue.empty()

    asyncio.run(run())


@pytest.mark.parametrize('recover', [False, True, 'complete_before_retry'])
@pytest.mark.parametrize('failure', [asyncio.TimeoutError, ConnectionError])
def test_renewal_loss_retries_within_lease_and_keeps_destination_until_drain(recover, failure, monkeypatch):
    import time

    from lmdeploy.pytorch.engine import engine_loop
    from lmdeploy.pytorch.paging import pd_coordinator

    async def run():
        started, complete, attempted = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def migrate(batch):
            started.set()
            await complete.wait()
            return [PDTransferResult(transfer_id=batch.receives[0].handoff.transfer_id, status='completed')]

        loop, prefill, seq, responses = make_transfer(migrate)
        owner, source = loop.scheduler.pd_coordinator, prefill.pd_coordinator
        clock = [monotonic()]
        monkeypatch.setattr(engine_loop, 'time', SimpleNamespace(monotonic=lambda: clock[0], time=time.time))
        monkeypatch.setattr(pd_coordinator, 'monotonic', lambda: clock[0])
        control = loop.engine_conn.control
        renewals = []

        async def unreliable(peer, request):
            if request.action == 'renew':
                renewals.append(request)
                attempted.set()
                if len(renewals) == 1:
                    raise failure('control channel interrupted')
            await control(peer, request)

        loop.engine_conn.control = unreliable
        task = asyncio.create_task(loop._receive_handoff(seq))
        await asyncio.wait_for(started.wait(), 2)
        clock[0] += 31
        await asyncio.wait_for(attempted.wait(), 2)
        await loop.engine_conn.flush_controls()
        assert responses == [] and not owner.receives[seq.seq_id].quarantined
        if recover is True:
            clock[0] += 6
            attempted.clear()
            await asyncio.wait_for(attempted.wait(), 2)
            assert source.expire_exports(clock[0]) == []
        elif recover is False:
            clock[0] += 300
            expired, = source.expire_exports(clock[0])
            prefill.end_session(expired.session_id)
        assert owner.snapshot()['pinned_blocks'] == 3
        assert not task.done()
        complete.set()
        await asyncio.wait_for(task, 2)
        await loop.engine_conn.flush_controls()
        assert not owner.has_pending() and not source.has_pending()
        assert source.forced_releases == int(recover is False) and owner.forced_releases == 0
        if recover:
            assert responses == []
            assert loop.resp_queue.get_nowait()[seq.session_id].token_ids.tolist() == [8]
        else:
            assert responses == [ResponseType.INTERNAL_ENGINE_ERROR]
            assert loop.resp_queue.empty()

    asyncio.run(run())


@pytest.mark.parametrize('failure', [ValueError, TypeError, RuntimeError, KeyError])
def test_nonretryable_renewal_error_fails_request_but_waits_for_native_drain(failure, monkeypatch):
    import time

    from lmdeploy.pytorch.engine import engine_loop

    async def run():
        started, complete = asyncio.Event(), asyncio.Event()

        async def migrate(batch):
            started.set()
            await complete.wait()
            return [PDTransferResult(transfer_id=batch.receives[0].handoff.transfer_id, status='completed')]

        loop, prefill, seq, responses = make_transfer(migrate)
        clock = [monotonic()]
        monkeypatch.setattr(engine_loop, 'time', SimpleNamespace(monotonic=lambda: clock[0], time=time.time))
        control = loop.engine_conn.control
        renewals = []

        async def reject(peer, request):
            if request.action == 'renew':
                renewals.append(request)
                raise failure('renewal cannot proceed')
            await control(peer, request)

        loop.engine_conn.control = reject
        task = asyncio.create_task(loop._receive_handoff(seq))
        await asyncio.wait_for(started.wait(), 2)
        clock[0] += 31

        async def wait_for_error():
            while not responses:
                await asyncio.sleep(.01)

        await asyncio.wait_for(wait_for_error(), 2)
        assert responses == [ResponseType.INTERNAL_ENGINE_ERROR]
        assert not task.done() and loop.scheduler.pd_coordinator.snapshot()['pinned_blocks'] == 3
        clock[0] += 31
        complete.set()
        await asyncio.wait_for(task, 2)
        await loop.engine_conn.flush_controls()
        assert len(renewals) == 1 and loop.resp_queue.empty()
        assert not loop.scheduler.pd_coordinator.has_pending() and not prefill.pd_coordinator.has_pending()

    asyncio.run(run())


@pytest.mark.parametrize('boundary', ['lease', 'queue', 'progress'])
def test_pending_control_is_cancelled_at_receive_deadline(boundary):
    import time

    async def run():
        async def migrate(batch):
            pytest.fail('No native I/O is permitted after an unconfirmed control deadline')

        loop, prefill, seq, responses = make_transfer(migrate, admit=boundary == 'progress')
        owner = loop.scheduler.pd_coordinator
        if boundary == 'lease':
            owner.release_timeout = .05
        elif boundary == 'queue':
            owner.queue_timeout = .05
        else:
            owner.receives[seq.seq_id].request.deadline = time.time() + .05
        cancelled = asyncio.Event()
        control = loop.engine_conn.control

        async def lose_ack(peer, request):
            await control(peer, request)
            if request.action == 'claim':
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

        loop.engine_conn.control = lose_ack
        await asyncio.wait_for(loop._receive_handoff(seq), 2)
        await loop.engine_conn.flush_controls()
        assert cancelled.is_set() and responses == [ResponseType.INTERNAL_ENGINE_ERROR]
        assert not owner.has_pending() and not prefill.pd_coordinator.has_pending()
        assert loop.scheduler.block_manager.get_num_free_gpu_blocks() == 8

    asyncio.run(run())


@pytest.mark.parametrize('phase', ['claim', 'renew'])
def test_ack_received_after_lease_deadline_cannot_revive_request(phase, monkeypatch):
    import time

    from lmdeploy.pytorch.engine import engine_loop
    from lmdeploy.pytorch.paging import pd_coordinator

    async def run():
        started, complete = asyncio.Event(), asyncio.Event()

        async def migrate(batch):
            assert phase == 'renew'
            started.set()
            await complete.wait()
            return [PDTransferResult(transfer_id=batch.receives[0].handoff.transfer_id, status='completed')]

        loop, prefill, seq, responses = make_transfer(migrate, admit=phase == 'renew')
        owner = loop.scheduler.pd_coordinator
        owner.queue_timeout = 600
        receive = owner.receives[seq.seq_id]
        clock = [monotonic()]
        monkeypatch.setattr(engine_loop, 'time', SimpleNamespace(monotonic=lambda: clock[0], time=time.time))
        monkeypatch.setattr(pd_coordinator, 'monotonic', lambda: clock[0])
        control = loop.engine_conn.control

        async def late_ack(peer, request):
            await control(peer, request)
            if request.action == phase:
                # P accepted before expiry, but D resumed after its last confirmed lease expired.
                clock[0] = (receive.lease_deadline or receive.queued_at + owner.release_timeout) + 1
                complete.set()

        loop.engine_conn.control = late_ack
        task = asyncio.create_task(loop._receive_handoff(seq))
        if phase == 'renew':
            await asyncio.wait_for(started.wait(), 2)
            clock[0] += 31
        await asyncio.wait_for(task, 2)
        await loop.engine_conn.flush_controls()
        assert responses == [ResponseType.INTERNAL_ENGINE_ERROR] and loop.resp_queue.empty()
        assert not owner.has_pending() and not prefill.pd_coordinator.has_pending()

    asyncio.run(run())


@pytest.mark.parametrize('outcome', ['no_ticket', 'wrong_transfer', 'rpc_lost'])
def test_unknown_without_ticket_keeps_destinations_and_allows_source_expiry(outcome):
    async def run():
        async def migrate(batch):
            # Immediately run the escalation path after native submission.
            loop.scheduler.pd_coordinator.release_timeout = 0
            if outcome == 'rpc_lost':
                raise ConnectionError('worker disappeared')
            if outcome == 'wrong_transfer':
                return [PDTransferResult(transfer_id='other', status='completed')]
            return [PDTransferResult(transfer_id=batch.receives[0].handoff.transfer_id,
                                     status='completion_unknown', error='no drain ticket')]

        loop, prefill, seq, responses = make_transfer(migrate)
        await asyncio.wait_for(loop._receive_handoff(seq), 2)
        await loop.engine_conn.flush_controls()
        assert responses == [ResponseType.INTERNAL_ENGINE_ERROR] and not loop.stop_event.is_set()
        owner, source = loop.scheduler.pd_coordinator, prefill.pd_coordinator
        assert owner.snapshot()['quarantined'] == 1
        assert len(source.exports) == 1
        for coordinator in (owner, source):
            assert coordinator.forced_releases == 0
            with pytest.raises(RuntimeError, match='PD cache is still owned'):
                coordinator.require_drained()
        expired, = source.expire_exports(float('inf'))
        prefill.end_session(expired.session_id)
        assert not source.has_pending() and source.forced_releases == 1
        assert owner.snapshot()['pinned_blocks'] == 3
        replacement = loop.scheduler.add_session(3).add_sequence(np.arange(9))
        assert loop.scheduler.schedule(is_prefill=True).running == [replacement]

    asyncio.run(run())


def test_prefill_abort_before_submission_returns_reason_without_native_io():
    async def run():
        submissions = []

        async def migrate(batch):
            submissions.append(batch)

        loop, prefill, seq, responses = make_transfer(migrate)
        owner = loop.scheduler.pd_coordinator
        handoff = seq.migration_request.handoff
        owner.control(PDControlRequest(action='abort', transfer_id=handoff.transfer_id,
                                       engine_epoch=handoff.engine_epoch, receiver_epoch=owner.epoch,
                                       receiver_seq_id=seq.seq_id, reason='Prefill admission failed'))
        await loop._receive_handoff(seq)
        await loop.engine_conn.flush_controls()
        assert not submissions
        assert responses == [ResponseType.INTERNAL_ENGINE_ERROR]
        assert seq.resp.err_msg == 'Prefill admission failed'
        assert not owner.has_pending() and not prefill.pd_coordinator.has_pending()

    asyncio.run(run())


@pytest.mark.parametrize('race', ['lost_ack', 'cancel_before_ack'])
def test_unconfirmed_or_cancelled_claim_never_submits(race):
    async def run():
        async def migrate(batch):
            pytest.fail('Native I/O requires a confirmed claim and a live receive')

        loop, prefill, seq, responses = make_transfer(migrate, admit=False)
        control = loop.engine_conn.control
        actions = []
        claimed = asyncio.Event()

        async def grant(peer, request):
            actions.append(request.action)
            await control(peer, request)
            if request.action == 'claim':
                claimed.set()
                if race == 'lost_ack':
                    raise asyncio.TimeoutError('ACK lost after P committed the claim')
                loop.scheduler.end_session(seq.session_id)

        loop.engine_conn.control = grant
        receive = loop.scheduler.pd_coordinator.receives[seq.seq_id]
        task = asyncio.create_task(loop._receive_handoff(seq))
        await asyncio.wait_for(claimed.wait(), 2)
        assert receive.logical_blocks is None
        if race == 'lost_ack':
            # The unconfirmed claim is retried while queued. Cancellation must
            # release any grant P accepted without ever admitting native I/O.
            loop.scheduler.end_session(seq.session_id)
        await asyncio.wait_for(task, 2)
        await loop.engine_conn.flush_controls()
        assert actions == ['claim', 'release']
        assert responses == [ResponseType.INTERNAL_ENGINE_ERROR]
        assert not loop.scheduler.pd_coordinator.has_pending()
        assert not prefill.pd_coordinator.has_pending()

    asyncio.run(run())


def test_receive_completion_wakes_idle_migration_loop_without_spinning():
    async def run():
        loop = object.__new__(EngineLoop)
        loop.stop_event = asyncio.Event()
        loop.migration_event = asyncio.Event()
        loop._sleep_requested = False
        polls = []

        def schedule():
            polls.append(None)
            # Bound the regression itself: a busy loop cannot service asyncio timeouts.
            if len(polls) == 4:
                loop.stop_event.set()
            return []

        loop.scheduler = SimpleNamespace(schedule_migration=schedule, has_migration_waiting=lambda: False)
        loop.migration_event.set()
        task = asyncio.create_task(loop.migration_loop())
        await asyncio.sleep(0)
        assert len(polls) == 1 and not task.done()
        loop.migration_event.set()
        await asyncio.sleep(0)
        assert len(polls) == 2 and not task.done()
        loop.stop_event.set()
        loop.migration_event.set()
        await task

    asyncio.run(run())


@pytest.mark.parametrize('prefetch', [False, True])
def test_preempted_metadata_only_decode_waits_for_media_without_holding_blocks(prefetch):
    async def run():
        async def migrate(batch):
            return [PDTransferResult(transfer_id=batch.receives[0].handoff.transfer_id, status='completed')]

        loop, prefill, seq, responses = make_transfer(migrate)
        from lmdeploy.pytorch.multimodal.data_type import MultiModalData
        seq.prefix_cache.multimodal_spans = seq._make_multimodal_spans(
            dict(image=[MultiModalData(data=[], start=2, end=6, content_hash='pixels')]))
        seq.pd_metadata_only = True
        await loop._receive_handoff(seq)
        await loop.engine_conn.flush_controls()
        loop.scheduler.schedule_pd_decode()
        loop.scheduler.preempt_seqs([seq])
        seq.state.release_paging_resources()

        async def schedule_inputs():
            assert not loop.scheduler.schedule(is_prefill=True).running
            return None, None

        loop.inputs_maker = SimpleNamespace(send_next_inputs=schedule_inputs, prefetch_next_inputs=schedule_inputs)
        send_inputs = loop._prefetch_next_inputs if prefetch else loop._main_loop_try_send_next_inputs
        assert await send_inputs() == (None, None)
        assert responses == []
        from lmdeploy.pytorch.messages import MessageStatus
        assert seq.status == MessageStatus.WAITING_FOR_MULTIMODALS
        first = loop.resp_queue.get_nowait()[seq.session_id]
        assert first.input_multimodals_request is None
        output = loop.resp_queue.get_nowait()[seq.session_id]
        assert output.input_multimodals_request == seq.seq_id
        assert output.token_ids.tolist() == [8]
        assert output.req_metrics.first_token_timestamp == first.req_metrics.token_timestamp > 0
        assert output.req_metrics.token_timestamp == first.req_metrics.token_timestamp
        loop._request_pd_media_recompute()
        assert loop.resp_queue.empty()
        loop._send_resps([first, output])
        assert responses == [ResponseType.SUCCESS]
        assert seq.resp.data['input_multimodals_request'] == seq.seq_id
        assert not loop.scheduler.waiting
        assert not prefill.pd_coordinator.has_pending()
        assert loop.scheduler.block_manager.get_num_free_gpu_blocks() == 8
        replacement = loop.scheduler.add_session(3).add_sequence(np.arange(9))
        assert loop.scheduler.schedule(is_prefill=True).running == [replacement]

    asyncio.run(run())


def test_deferred_media_resume_validates_sequence_and_survives_a_second_preemption():
    from lmdeploy.pytorch.engine.engine import Engine
    from lmdeploy.pytorch.engine.input_process import PreprocessInputResult
    from lmdeploy.pytorch.engine.request import Request, RequestType
    from lmdeploy.pytorch.messages import MessageStatus
    from lmdeploy.pytorch.multimodal.data_type import MultiModalData

    async def run():
        async def migrate(batch):
            return [PDTransferResult(transfer_id=batch.receives[0].handoff.transfer_id, status='completed')]

        loop, _, seq, _ = make_transfer(migrate)
        images = dict(image=[MultiModalData(data=[], start=2, end=6, content_hash='pixels')])
        seq.prefix_cache.multimodal_spans = seq._make_multimodal_spans(images)
        seq.pd_metadata_only = True
        await loop._receive_handoff(seq)
        await loop.engine_conn.flush_controls()
        loop.scheduler.schedule_pd_decode()
        loop.scheduler.preempt_seqs([seq])
        seq.state.release_paging_resources()
        assert not loop.scheduler.schedule(is_prefill=True).running
        loop._request_pd_media_recompute()
        engine = Engine.__new__(Engine)
        engine.scheduler = loop.scheduler
        engine.req_manager = loop.req_manager
        engine.input_processor = SimpleNamespace(preprocess_input=lambda ids, mm: PreprocessInputResult(ids, mm))
        resp = SimpleNamespace(type=ResponseType.SUCCESS)
        req = Request(RequestType.RESUME_MULTIMODAL,
                      sender_id=0, resp=resp, data=dict(session_id=seq.session_id, seq_id=seq.seq_id,
                                                      input_ids=np.arange(8), multimodal=images))
        engine._on_resume_multimodal([req])
        assert resp.type == ResponseType.SUCCESS and seq.status == MessageStatus.WAITING
        assert seq.generated_ids.tolist() == [8] and seq.num_new_tokens == 1
        assert not seq.pd_metadata_only and seq.get_input_multimodals() == images
        assert loop.scheduler.schedule(is_prefill=True).running == [seq]
        loop.scheduler.activate_seqs([seq])
        loop.scheduler.preempt_seqs([seq])
        assert loop.scheduler.schedule(is_prefill=True).running == [seq]
        loop.scheduler.end_session(seq.session_id)
        replacement = loop.scheduler.add_session(seq.session_id).add_sequence(np.arange(8))
        engine._on_resume_multimodal([req])
        assert resp.type == ResponseType.SESSION_NOT_EXIST
        assert replacement.history_multimodals.empty()

    asyncio.run(run())


def test_queued_receive_renews_across_multiple_leases_without_allocating_kv(monkeypatch):
    import time

    from lmdeploy.pytorch.engine import engine_loop
    from lmdeploy.pytorch.paging import pd_coordinator

    async def run():
        started, complete = asyncio.Event(), asyncio.Event()

        async def migrate(batch):
            started.set()
            await complete.wait()
            return [PDTransferResult(transfer_id=batch.receives[0].handoff.transfer_id, status='completed')]

        loop, prefill, seq, responses = make_transfer(migrate, admit=False)
        owner = loop.scheduler.pd_coordinator
        receive = owner.receives[seq.seq_id]
        clock = [monotonic()]
        monkeypatch.setattr(engine_loop, 'time', SimpleNamespace(monotonic=lambda: clock[0], time=time.time))
        monkeypatch.setattr(pd_coordinator, 'monotonic', lambda: clock[0])
        loop.scheduler.scheduler_config.max_batches = 0
        claimed = asyncio.Event()
        control = loop.engine_conn.control

        async def acknowledge(peer, request):
            await control(peer, request)
            if request.action in ('claim', 'renew'):
                claimed.set()

        loop.engine_conn.control = acknowledge
        task = asyncio.create_task(loop._receive_handoff(seq))
        await asyncio.wait_for(claimed.wait(), 2)
        for _ in range(21):
            clock[0] += 31
            claimed.clear()
            receive.changed.set()
            await asyncio.wait_for(claimed.wait(), 2)
            assert prefill.pd_coordinator.expire_exports(clock[0]) == []
            assert loop.scheduler.schedule_migration() == []
            assert receive.logical_blocks is None and seq.logical_state == -1
            assert loop.scheduler.block_manager.get_num_free_gpu_blocks() == 8
            assert owner.snapshot()['pinned_blocks'] == owner.external_prefix_cache_queries == 0
        loop.scheduler.scheduler_config.max_batches = 2
        assert loop.scheduler.schedule_migration() == [seq]
        assert receive.request.deadline > time.time()
        await asyncio.wait_for(started.wait(), 2)
        clock[0] += 31
        claimed.clear()
        await asyncio.wait_for(claimed.wait(), 2)
        assert prefill.pd_coordinator.expire_exports(clock[0]) == []
        complete.set()
        await asyncio.wait_for(task, 2)
        await loop.engine_conn.flush_controls()
        assert responses == [] and seq.generated_ids.tolist() == [8]
        assert not owner.has_pending() and not prefill.pd_coordinator.has_pending()
        assert owner.external_prefix_cache_hits == 8

    asyncio.run(run())


@pytest.mark.parametrize('action', ['end', 'stop', 'abort'])
def test_cancel_during_queued_claim_waits_for_ack_then_releases(action):
    async def run():
        async def migrate(batch):
            pytest.fail('A cancelled queued receive must not start DMA')

        loop, prefill, seq, responses = make_transfer(migrate, admit=False)
        owner = loop.scheduler.pd_coordinator
        receive = owner.receives[seq.seq_id]
        claimed, ack = asyncio.Event(), asyncio.Event()
        control = loop.engine_conn.control

        async def delayed_ack(peer, request):
            await control(peer, request)
            if request.action in ('claim', 'renew'):
                claimed.set()
                await ack.wait()

        loop.engine_conn.control = delayed_ack
        task = asyncio.create_task(loop._receive_handoff(seq))
        await asyncio.wait_for(claimed.wait(), 2)
        if action == 'abort':
            owner.control(PDControlRequest(action='abort', transfer_id=receive.request.handoff.transfer_id,
                                          engine_epoch=receive.request.handoff.engine_epoch,
                                          receiver_epoch=owner.epoch, receiver_seq_id=seq.seq_id, reason='P cancelled'))
        elif action == 'stop':
            loop.scheduler.stop_session(seq.session_id)
        else:
            loop.scheduler.end_session(seq.session_id)
        assert not task.done() and owner.has_pending() and prefill.pd_coordinator.has_pending()
        assert receive.logical_blocks is None
        ack.set()
        await asyncio.wait_for(task, 2)
        await loop.engine_conn.flush_controls()
        assert responses == [ResponseType.INTERNAL_ENGINE_ERROR]
        assert not owner.has_pending() and not prefill.pd_coordinator.has_pending()
        assert owner.external_prefix_cache_queries == owner.external_prefix_cache_hits == 0
        assert loop.scheduler.block_manager.get_num_free_gpu_blocks() == 8
        assert prefill.block_manager.get_num_free_gpu_blocks() == 8

    asyncio.run(run())


@pytest.mark.parametrize('failure', ['lost_ack', 'epoch_changed', 'queue_timeout', 'lease_timeout'])
def test_queued_claim_retry_and_deadlines(failure, monkeypatch):
    import time

    from lmdeploy.pytorch.engine import engine_loop
    from lmdeploy.pytorch.paging import pd_coordinator

    async def run():
        submissions = []

        async def migrate(batch):
            submissions.append(batch)
            return [PDTransferResult(transfer_id=batch.receives[0].handoff.transfer_id, status='completed')]

        loop, prefill, seq, responses = make_transfer(migrate, admit=False)
        owner = loop.scheduler.pd_coordinator
        receive = owner.receives[seq.seq_id]
        clock = [monotonic()]
        monkeypatch.setattr(engine_loop, 'time', SimpleNamespace(monotonic=lambda: clock[0], time=time.time))
        monkeypatch.setattr(pd_coordinator, 'monotonic', lambda: clock[0])
        claimed = asyncio.Event()
        calls = []
        control = loop.engine_conn.control

        async def fail_claim(peer, request):
            if request.action in ('claim', 'renew'):
                calls.append(request)
                if failure == 'epoch_changed':
                    raise ValueError('PD engine incarnation has changed.')
                await control(peer, request)
                claimed.set()
                if failure == 'lost_ack' and len(calls) == 1:
                    raise asyncio.TimeoutError('lost ACK')
            else:
                await control(peer, request)

        loop.engine_conn.control = fail_claim
        task = asyncio.create_task(loop._receive_handoff(seq))
        if failure != 'epoch_changed':
            await asyncio.wait_for(claimed.wait(), 2)
            if failure == 'lost_ack':
                assert not owner.can_admit_receive(seq)
                clock[0] += 6
                claimed.clear()
                receive.changed.set()
                await asyncio.wait_for(claimed.wait(), 2)
                assert len(calls) == 2
                assert loop.scheduler.schedule_migration() == [seq]
            else:
                clock[0] += owner.queue_timeout + 1 if failure == 'queue_timeout' else owner.release_timeout + 1
                receive.changed.set()
        await asyncio.wait_for(task, 2)
        await loop.engine_conn.flush_controls()
        assert not owner.has_pending()
        if failure == 'epoch_changed':
            # The replaced P has already lost its old export; the fake P is cleaned up here.
            prefill.pd_coordinator.expire_exports(float('inf'))
        assert not prefill.pd_coordinator.has_pending()
        if failure == 'lost_ack':
            assert responses == [] and len(submissions) == 1
        else:
            assert responses == [ResponseType.INTERNAL_ENGINE_ERROR] and not submissions
            assert owner.external_prefix_cache_queries == 0
            assert loop.scheduler.block_manager.get_num_free_gpu_blocks() == 8

    asyncio.run(run())


def test_receive_limit_rejects_and_revokes_without_allocating_destinations():
    async def run():
        loop, prefill, seq, _ = make_transfer(None, admit=False)
        owner = loop.scheduler.pd_coordinator
        owner.max_pending_receives = 1
        receive = owner.receives.pop(seq.seq_id)
        owner.receives[-1] = receive  # Occupy the only lease slot with another request.
        with pytest.raises(ValueError, match='limit'):
            loop.start_pd_receive(seq)
        await loop.engine_conn.flush_controls()
        assert not prefill.pd_coordinator.has_pending()
        assert seq.seq_id not in owner.receives
        assert loop.scheduler.block_manager.get_num_free_gpu_blocks() == 8
        assert not loop._pd_receive_tasks

    asyncio.run(run())


def test_completed_import_waits_for_decode_capacity_while_local_requests_run():
    async def run():
        entered, complete = asyncio.Event(), asyncio.Event()

        async def migrate(batch):
            entered.set()
            await complete.wait()
            return [PDTransferResult(transfer_id=batch.receives[0].handoff.transfer_id, status='completed')]

        loop, prefill, seq, responses = make_transfer(migrate)
        task = asyncio.create_task(loop._receive_handoff(seq))
        await asyncio.wait_for(entered.wait(), timeout=2)
        scheduler = loop.scheduler
        blocks = scheduler.block_manager.get_block_table(seq).copy()
        for session_id in (3, 4):
            scheduler.add_session(session_id).add_sequence(np.array([session_id]))
        local = scheduler.schedule(is_prefill=True).running
        assert len(local) == 2
        scheduler.activate_seqs(local)
        complete.set()
        await asyncio.wait_for(task, timeout=2)
        await loop.engine_conn.flush_controls()
        assert not prefill.pd_coordinator.has_pending()
        assert scheduler.schedule_pd_decode() == []
        assert seq.pd_decode_pending and seq in scheduler.migration_done
        np.testing.assert_array_equal(scheduler.block_manager.get_block_table(seq), blocks)
        assert scheduler.num_ready() + scheduler.num_running() == 2
        scheduler.end_session(3)
        assert scheduler.schedule_pd_decode() == [seq]
        assert scheduler.num_ready() + scheduler.num_running() == 2
        assert not responses
        for session_id in (2, 4):
            scheduler.end_session(session_id)
        assert scheduler.block_manager.get_num_free_gpu_blocks() == 8

    asyncio.run(run())


def test_rejected_duplicate_on_another_decode_preserves_original_reader():
    async def run():
        entered, complete = asyncio.Event(), asyncio.Event()

        async def migrate(batch):
            entered.set()
            await complete.wait()
            return [PDTransferResult(transfer_id=batch.receives[0].handoff.transfer_id, status='completed')]

        reader_a, prefill, target_a, responses = make_transfer(migrate)
        handoff = target_a.migration_request.handoff
        task = asyncio.create_task(reader_a._receive_handoff(target_a))
        await asyncio.wait_for(entered.wait(), timeout=2)
        reader_b, _, target_b, _ = make_transfer(None, admit=False)
        target_b.migration_request.handoff = handoff
        reader_b.engine_conn.control = reader_a.engine_conn.control
        owner_b = reader_b.scheduler.pd_coordinator
        assert owner_b.epoch != reader_a.scheduler.pd_coordinator.epoch
        owner_b.max_pending_receives = 1
        occupied = owner_b.receives.pop(target_b.seq_id)
        owner_b.receives[-1] = occupied
        with pytest.raises(ValueError, match='limit'):
            reader_b.start_pd_receive(target_b)
        await reader_b.engine_conn.flush_controls()
        export = prefill.pd_coordinator.exports[handoff.transfer_id]
        assert not export.revoked and not prefill.pd_coordinator.notifications
        assert export.receiver_epoch == reader_a.scheduler.pd_coordinator.epoch
        assert reader_b.scheduler.block_manager.get_num_free_gpu_blocks() == 8
        complete.set()
        await asyncio.wait_for(task, timeout=2)
        await reader_a.engine_conn.flush_controls()
        assert not responses and target_a.pd_decode_pending
        assert not prefill.pd_coordinator.has_pending()
        assert not reader_a.scheduler.pd_coordinator.has_pending()

    asyncio.run(run())
