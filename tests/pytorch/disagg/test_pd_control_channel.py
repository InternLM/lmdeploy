# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import errno
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
import zmq
import zmq.asyncio

from lmdeploy.pytorch.disagg.conn import engine_conn
from lmdeploy.pytorch.disagg.conn.engine_conn import EngineP2PConnection, _ControlChannel
from lmdeploy.pytorch.disagg.conn.protocol import DistServeDropConnectionRequest, PDControlRequest


class Wire:
    def __init__(self, socket):
        self.socket = socket
        self.messages = []
        self.drop = False

    async def send_json(self, message):
        self.messages.append(message)
        if not self.drop:
            await self.socket.send_json(message)

    def close(self, **kwargs):
        self.socket.close(**kwargs)

    @property
    def closed(self):
        return self.socket.closed


@asynccontextmanager
async def peers(*, batched=True):
    applied = []

    def control(request):
        if request.transfer_id == 'rejected':
            raise ValueError('export revoked')
        applied.append((request.transfer_id, request.action))

    engine = SimpleNamespace(get_local_health_status=lambda: {'alive': True},
                             scheduler=SimpleNamespace(pd_coordinator=SimpleNamespace(control=control, epoch='epoch')))
    left, right = EngineP2PConnection(engine), EngineP2PConnection(engine)
    addresses = []
    for conn, peer in [(left, 'right'), (right, 'left')]:
        ctx = zmq.asyncio.Context()
        sender = ctx.socket(zmq.PUSH)
        port = sender.bind_to_random_port('tcp://127.0.0.1')
        addresses.append(f'tcp://127.0.0.1:{port}')
        conn.p2p_conn_ctx[peer] = ctx
        conn.p2p_sender[peer] = Wire(sender)
        conn.p2p_receiver[peer] = ctx.socket(zmq.PULL)
        conn._control_channels[peer] = _ControlChannel(batched=batched)
    left.p2p_receiver['right'].connect(addresses[1])
    right.p2p_receiver['left'].connect(addresses[0])
    for conn, peer in [(left, 'right'), (right, 'left')]:
        conn._receiver_tasks[peer] = asyncio.create_task(conn.handle_zmq_recv(peer))
    try:
        yield left, right, applied
    finally:
        tasks = [*left._receiver_tasks.values(), *right._receiver_tasks.values(),
                 *(c.task for c in [*left._control_channels.values(), *right._control_channels.values()]
                   if c.task is not None)]
        left.reset()
        right.reset()
        await asyncio.gather(*tasks, return_exceptions=True)


def request(transfer_id, action='claim'):
    return PDControlRequest(action=action, transfer_id=transfer_id, engine_epoch='epoch',
                            receiver_epoch='receiver')


@pytest.mark.parametrize('batched', [False, True])
def test_controls_coalesce_and_ack_each_transfer_independently(batched):
    async def run():
        async with peers(batched=batched) as (left, right, applied):
            ids = [str(i) for i in range(40)] + ['rejected']
            results = await asyncio.wait_for(asyncio.gather(
                *(left.control('right', request(i)) for i in ids), return_exceptions=True), 3)
            assert results[:-1] == [None] * 40
            assert isinstance(results[-1], ValueError)
            assert applied == [(i, 'claim') for i in ids[:-1]]
            expected = 1 if batched else 41
            assert len(left.p2p_sender['right'].messages) == expected
            assert len(right.p2p_sender['left'].messages) == expected
            assert not left._control_channels['right'].pending
            # A rejected item must not poison the shared channel.
            await asyncio.wait_for(left.control('right', request('next')), 1)

    asyncio.run(run())


def test_lost_ack_does_not_block_new_controls_and_terminal_retry_is_bounded(monkeypatch):
    async def run():
        async with peers() as (left, right, applied):
            clock = [engine_conn.monotonic()]
            monkeypatch.setattr(engine_conn, 'monotonic', lambda: clock[0])
            right.p2p_sender['left'].drop = True
            left.queue_control('right', request('released', 'release'))
            channel = left._control_channels['right']
            while not right.p2p_sender['left'].messages:
                await asyncio.sleep(.001)
            original = right.p2p_sender['left'].messages[0]
            right.p2p_sender['left'].drop = False
            await asyncio.wait_for(left.control('right', request('new')), 1)
            assert len(channel.pending) == 1
            # Advance through the ACK timeout and retry delay without sleeping 35 seconds.
            clock[0] += 31
            channel.changed.set()
            await asyncio.sleep(.01)
            clock[0] += 6
            channel.changed.set()
            await asyncio.wait_for(channel.task, 1)
            assert applied.count(('released', 'release')) == 2
            # A delayed duplicate ACK cannot affect a different transfer.
            await right.p2p_sender['left'].send_json(original)
            await asyncio.wait_for(left.control('right', request('after-late-ack')), 1)
            right.p2p_sender['left'].drop = True
            left.queue_control('right', request('expire', 'abort'))
            await asyncio.sleep(.01)
            clock[0] += 301
            channel.changed.set()
            await asyncio.wait_for(channel.task, 1)
            assert not channel.pending

    asyncio.run(run())


def test_disconnect_fails_only_its_peer_and_stale_cleanup_keeps_replacement():
    async def run():
        async with peers() as (left, right, _):
            left._initializations[('right', 'new-epoch')] = object()
            left._connected_addresses['right'] = 'tcp://test-peer'
            assert left.connected_peer_epochs() == {'right': 'new-epoch'}
            left.p2p_drop_connect(DistServeDropConnectionRequest(
                engine_id='left', remote_engine_id='right', engine_epoch='epoch', remote_engine_epoch='old-epoch'))
            await asyncio.wait_for(left.control('right', request('live')), 1)
            right.p2p_sender['left'].drop = True
            pending = asyncio.create_task(left.control('right', request('waiting')))
            await asyncio.sleep(.01)
            left.zmq_disconnect('right')
            with pytest.raises(ConnectionError, match='disconnected'):
                await pending
            assert not left._control_channels

    asyncio.run(run())


def test_stale_initialization_cannot_replace_an_existing_peer():
    conn = EngineP2PConnection(SimpleNamespace(scheduler=SimpleNamespace(
        pd_coordinator=SimpleNamespace(epoch='current'))))
    channel = conn._control_channels['peer'] = _ControlChannel()
    with pytest.raises(ValueError, match='incarnation has changed'):
        conn.p2p_initialize(SimpleNamespace(local_engine_config=SimpleNamespace(engine_epoch='old')))
    assert conn._control_channels['peer'] is channel


def test_failed_initialization_can_drop_sockets_before_recording_identity():
    async def run():
        async with peers() as (left, _, _):
            assert not left._initializations
            left.p2p_drop_connect(DistServeDropConnectionRequest(
                engine_id='left', remote_engine_id='right', engine_epoch='epoch', remote_engine_epoch='remote'))
            assert not left.p2p_conn_ctx and not left._control_channels

    asyncio.run(run())


@pytest.mark.parametrize(('failure', 'retryable'), [
    (zmq.ZMQError(errno.EAGAIN), True),
    (zmq.ZMQError(errno.EINTR), True),
    (zmq.ZMQError(errno.ECONNRESET), True),
    (zmq.ZMQError(errno.EHOSTUNREACH), True),
    (zmq.ZMQError(zmq.ETERM), False),
    (zmq.ZMQError(errno.ENOTSOCK), False),
    (zmq.ZMQError(errno.EINVAL), False),
    (TypeError('cannot serialize control'), False),
    (KeyError('invalid payload'), False),
])
def test_control_send_errors_are_classified_without_stranding_channel(failure, retryable, monkeypatch):
    async def run():
        async with peers() as (left, _, applied):
            wire = left.p2p_sender['right']
            send = wire.send_json

            async def fail_once(message):
                monkeypatch.setattr(wire, 'send_json', send)
                raise failure

            monkeypatch.setattr(wire, 'send_json', fail_once)
            expected = ConnectionError if retryable else type(failure)
            with pytest.raises(expected):
                await asyncio.wait_for(left.control('right', request('retry')), 1)
            assert not left._control_channels['right'].pending
            await asyncio.wait_for(left.control('right', request('retry')), 1)
            assert applied == [('retry', 'claim')]

    asyncio.run(run())


def test_disconnected_peer_is_retryable_but_arbitrary_key_errors_are_not():
    async def run():
        async with peers() as (left, _, applied):
            wire = left.p2p_sender.pop('right')
            try:
                with pytest.raises(ConnectionError, match='not connected'):
                    await asyncio.wait_for(left.control('right', request('reconnect')), 1)
            finally:
                left.p2p_sender['right'] = wire
            await asyncio.wait_for(left.control('right', request('reconnect')), 1)
            assert applied == [('reconnect', 'claim')]

    asyncio.run(run())


@pytest.mark.parametrize('retryable', [False, True])
def test_terminal_controls_retry_only_transient_errors(retryable, monkeypatch):
    async def run():
        async with peers() as (left, _, applied):
            clock = [engine_conn.monotonic()]
            monkeypatch.setattr(engine_conn, 'monotonic', lambda: clock[0])
            wire = left.p2p_sender['right']
            send = wire.send_json
            failed = asyncio.Event()

            async def fail_once(message):
                monkeypatch.setattr(wire, 'send_json', send)
                failed.set()
                raise zmq.ZMQError(errno.EAGAIN if retryable else errno.EINVAL)

            monkeypatch.setattr(wire, 'send_json', fail_once)
            left.queue_control('right', request('released', 'release'))
            channel = left._control_channels['right']
            await asyncio.wait_for(failed.wait(), 1)
            await asyncio.sleep(.01)
            if retryable:
                assert len(channel.pending) == 1
                clock[0] += 6
                channel.changed.set()
            await asyncio.wait_for(channel.task, 1)
            assert not channel.pending
            assert applied == ([('released', 'release')] if retryable else [])

    asyncio.run(run())


def test_transient_ack_send_error_keeps_receive_loop_alive(monkeypatch):
    async def run():
        async with peers() as (left, right, applied):
            clock = [engine_conn.monotonic()]
            monkeypatch.setattr(engine_conn, 'monotonic', lambda: clock[0])
            wire = right.p2p_sender['left']
            send = wire.send_json
            failed = asyncio.Event()

            async def fail_once(message):
                monkeypatch.setattr(wire, 'send_json', send)
                failed.set()
                raise zmq.Again()

            monkeypatch.setattr(wire, 'send_json', fail_once)
            pending = asyncio.create_task(left.control('right', request('grant')))
            await asyncio.wait_for(failed.wait(), 1)
            clock[0] += 31
            left._control_channels['right'].changed.set()
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(pending, 1)
            assert not right._receiver_tasks['left'].done()
            await asyncio.wait_for(left.control('right', request('grant')), 1)
            assert applied == [('grant', 'claim'), ('grant', 'claim')]

    asyncio.run(run())


def test_cancelled_control_drops_pending_item_and_ignores_late_ack():
    async def run():
        async with peers() as (left, right, _):
            right.p2p_sender['left'].drop = True
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(left.control('right', request('expired')), .1)
            channel = left._control_channels['right']
            await asyncio.wait_for(channel.task, 1)
            assert not channel.pending
            old_ack, = right.p2p_sender['left'].messages
            right.p2p_sender['left'].drop = False
            await right.p2p_sender['left'].send_json(old_ack)
            await asyncio.wait_for(left.control('right', request('current')), 1)

    asyncio.run(run())


@pytest.mark.parametrize('local_tp,remote_tp', [(1, 2), (2, 1)])
def test_pd_rejects_cross_tp_before_changing_peer(monkeypatch, local_tp, remote_tp):
    monkeypatch.setattr(engine_conn.zmq.asyncio, 'Context', lambda *_: pytest.fail('opened a socket context'))
    engine = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=local_tp),
                             scheduler=SimpleNamespace(pd_coordinator=SimpleNamespace(epoch='current')))
    conn = EngineP2PConnection(engine)
    request = SimpleNamespace(local_engine_id='here', remote_engine_id='there',
                              local_engine_config=SimpleNamespace(engine_epoch='current', tp_size=local_tp),
                              remote_engine_config=SimpleNamespace(engine_epoch='remote', tp_size=remote_tp))
    with pytest.raises(ValueError, match='attention TP'):
        conn.p2p_initialize(request)
    assert not conn.p2p_conn_ctx and not conn.local_engine_id


@pytest.mark.parametrize('tp,count', [(1, 2), (2, 1), (2, 0)])
def test_pd_checks_endpoint_count_before_replacing_a_connection(tp, count):
    conn = EngineP2PConnection(SimpleNamespace(dist_config=SimpleNamespace(attn_tp=tp)))
    conn.cache_schema = 'schema'
    conn._connected_addresses['peer'] = 'existing'
    request = SimpleNamespace(remote_engine_id='peer', remote_engine_endpoint_info=SimpleNamespace(zmq_address='new'),
                              remote_kvtransfer_endpoint_info=[None] * count)
    with pytest.raises(ValueError, match='endpoint'):
        conn.p2p_connect(request)
    assert conn._connected_addresses['peer'] == 'existing'


@pytest.mark.parametrize('version,schema', [(1, 'fixed'), (2, 'adaptive')])
def test_pd_rejects_incompatible_second_tp_rank_before_reuse(version, schema):
    conn = EngineP2PConnection(SimpleNamespace(dist_config=SimpleNamespace(attn_tp=2)))
    conn.cache_schema = 'fixed'
    conn._connected_addresses['peer'] = 'existing'
    endpoints = [SimpleNamespace(version=2, cache_schema='fixed'),
                 SimpleNamespace(version=version, cache_schema=schema)]
    address = SimpleNamespace(zmq_address='existing')
    request = SimpleNamespace(remote_engine_id='peer', remote_engine_endpoint_info=address,
                              remote_kvtransfer_endpoint_info=endpoints)
    with pytest.raises(ValueError, match='schema mismatch'):
        conn.p2p_connect(request)
    assert conn._connected_addresses['peer'] == 'existing'
