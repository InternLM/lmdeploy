# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import json
import os
import pickle
from contextlib import asynccontextmanager
from functools import wraps
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import zmq
from lmdeploy.messages import EngineOutput, ResponseType

from lmdeploy.pytorch.engine.mp_engine.base_worker import MPStreamError, StreamError, StreamMailbox, StreamPollResult
from lmdeploy.pytorch.engine.mp_engine.zmq_rpc import AsyncRPCClient, AsyncRPCServer, RPCServerDeadError


def _run_async(test):
    @wraps(test)
    def run(*args, **kwargs):
        asyncio.run(asyncio.wait_for(test(*args, **kwargs), timeout=10))

    return run


@asynccontextmanager
async def _rpc(**kwargs):
    server = AsyncRPCServer()
    task = asyncio.create_task(server.run())
    client = AsyncRPCClient(port=server.port, **kwargs)
    try:
        await asyncio.sleep(0)
        yield server, client
    finally:
        client.stop()
        server.stop()
        await task


async def _until(condition):
    while not condition():
        await asyncio.sleep(0.001)


def _empty(server, client):
    return not (server.stream_output or server.stream_tasks or server._stream_push_meta or server._pending_push_batches
                or server._push_batch_scheduled or server._pending_sends or server._pending_send_bytes
                or server._engine_output_gather._output or client._push_streams or client.pending)


@pytest.mark.parametrize('push', [True, False])
@_run_async
async def test_ordered_bursts_and_gather(push):
    release = asyncio.Event()

    async def stream():
        for i in range(5):
            yield EngineOutput(ResponseType.SUCCESS, [i], logprobs=[{i: -i}],
                               req_metrics=SimpleNamespace(prefill='first' if i == 0 else None))
        yield 'a'
        yield None
        yield 'b'
        await release.wait()
        yield EngineOutput(ResponseType.SUCCESS, [5])
        yield EngineOutput(ResponseType.FINISH, [6])

    async with _rpc(push_stream=push) as (server, client):
        server.register_method('stream', stream)
        client.async_call = Mock(wraps=client.async_call)
        results = client.async_stream_call('stream', asyncio.Event())
        first = await anext(results)
        assert first.token_ids == list(range(5))
        assert first.logprobs == [{i: -i} for i in range(5)]
        assert first.req_metrics.prefill == 'first'
        assert [await anext(results) for _ in range(3)] == ['a', None, 'b']
        release.set()
        last, = [item async for item in results]
        assert last.token_ids == [5, 6]
        assert last.status == ResponseType.FINISH
        polls = [c for c in client.async_call.call_args_list if c.args[0] == '_asyncrpcserver_get_stream_output']
        assert len(polls) == (0 if push else 5)
        assert _empty(server, client)


@pytest.mark.parametrize('push', [True, False])
@_run_async
async def test_reused_engine_output_is_snapshotted(push):
    output = EngineOutput(ResponseType.SUCCESS, [1], logprobs=[{1: -0.5}])

    async def stream():
        yield output
        output.token_ids[0] = 2
        output.logprobs[0].clear()
        output.logprobs[0][2] = -0.25
        output.status = ResponseType.FINISH
        yield output

    async with _rpc(push_stream=push) as (server, client):
        server.register_method('stream', stream)
        result, = [v async for v in client.async_stream_call('stream', asyncio.Event())]
        assert result.token_ids == [1, 2]
        assert result.logprobs == [{1: -0.5}, {2: -0.25}]
        assert result.status == ResponseType.FINISH
        assert output.token_ids == [2] and output.logprobs == [{2: -0.25}]


@pytest.mark.parametrize('cancel', [False, True])
@_run_async
async def test_backpressure_defers_push_drain_until_retry(cancel):
    ready = asyncio.Event()

    async def stream():
        for i in range(2048):
            yield EngineOutput(ResponseType.SUCCESS, [i])
            await asyncio.sleep(0)
        ready.set()
        if cancel:
            await asyncio.Event().wait()

    async with _rpc() as (server, client):
        peer = b'slow'
        server._try_send = Mock(return_value=False)
        server.send_multipart = Mock(wraps=server.send_multipart)
        await server.call_method_async(peer, stream, dict(request_id=1, streaming=True, push_stream=True))
        await ready.wait()
        server._flush_push_batch(peer)  # A flush may already be queued when EAGAIN happens.
        assert server.send_multipart.call_count == 1  # startup only
        assert len(server._pending_sends[peer]) == 1
        assert list(server._pending_push_batches[peer]) == [1]
        assert server.stream_output[1].pending and not server.stream_output[1].buffered

        if cancel:
            server.drop_stream_output(1)
            assert peer not in server._pending_push_batches
            assert not server._engine_output_gather._output
        server._try_send = Mock(return_value=True)
        server._retry_send(peer)
        frames = [pickle.loads(call.args[1]) for call in server._try_send.call_args_list]
        assert frames[0] == dict(success=True, request_id=1, result=1)
        assert len(frames) == (1 if cancel else 2)
        if not cancel:
            (request_id, result), = frames[1]['_push_batch']
            assert request_id == 1 and result.done and result.output.token_ids == list(range(2048))
        assert _empty(server, client)


@pytest.mark.parametrize('limit', ['frames', 'bytes', 'oversized_first'])
@_run_async
async def test_pending_send_limits_notify_slow_peer(limit, monkeypatch):
    async def stream():
        yield 1
        await asyncio.Event().wait()

    async with _rpc() as (server, client):
        send = Mock(side_effect=zmq.Again())
        monkeypatch.setattr(server.socket, 'send_multipart', send)
        if limit == 'oversized_first':
            server._MAX_PENDING_SEND_BYTES = 1
        await server.call_method_async(b'slow', stream, dict(request_id=1, streaming=True, push_stream=True))
        task = server.stream_tasks[1]
        await asyncio.sleep(0)
        if limit == 'frames':
            server._MAX_PENDING_SEND_FRAMES = 1
        elif limit == 'bytes':
            server._MAX_PENDING_SEND_BYTES = len(server._pending_sends[b'slow'][0])
        server.send_multipart(b'slow', {'request_id': 2})
        with pytest.raises(asyncio.CancelledError):
            await task
        assert server._overflowed_clients == {b'slow'}
        assert not server.stream_output and not server._pending_push_batches
        server.send_multipart(b'slow', {'request_id': 3})
        handler = Mock()
        server.register_method('ignored', handler)
        await server.call_and_response((b'slow', pickle.dumps(dict(method='ignored', request_id=4))))
        handler.assert_not_called()
        frame, = server._pending_sends[b'slow']
        assert pickle.loads(frame) == {'_client_fatal': 'ZMQ RPC send backlog limit exceeded'}
        assert server._pending_send_bytes == {b'slow': len(frame)}
        send.side_effect = None
        await _until(lambda: not server._pending_sends)
        assert send.call_args.args[0] == [b'slow', frame]
        send.side_effect = zmq.ZMQError(zmq.EHOSTUNREACH)
        server._check_disconnected_clients()
        assert not server._overflowed_clients
        assert _empty(server, client)


@_run_async
async def test_inproc_backlog_overflow_wakes_all_rpcs_and_active_stream(monkeypatch):
    resume = asyncio.Event()
    resume.set()
    cancelled = asyncio.Event()

    async def stream():
        try:
            yield 'started'
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async with _rpc() as (server, client):
        server.register_method('stream', stream)
        server.register_method('echo', lambda i: i)
        # Share the ROUTER context for inproc, retaining the default HWM on both sockets.
        server.socket.bind('inproc://backlog')
        client.async_socket.close(0)
        client.async_socket = zmq.asyncio.Context.shadow(server.context).socket(zmq.DEALER)
        client.async_socket.identity = b'slow'
        client.async_socket.connect('inproc://backlog')
        recv = client.async_socket.recv

        async def paused_recv(*args):
            frame = await recv(*args)
            await resume.wait()
            return frame

        monkeypatch.setattr(client.async_socket, 'recv', paused_recv)
        results = client.async_stream_call('stream', asyncio.Event())
        assert await anext(results) == 'started'
        waiting = asyncio.create_task(anext(results))
        resume.clear()
        received = 0
        dispatch = server.call_and_response

        async def count_requests(multipart):
            nonlocal received
            await dispatch(multipart)
            received += 1

        monkeypatch.setattr(server, 'call_and_response', count_requests)
        calls = asyncio.gather(*(client.async_call('echo', i) for i in range(3200)), return_exceptions=True)
        await _until(lambda: received == 3200)
        await cancelled.wait()
        assert len(client.pending) == 3200
        notification, = server._pending_sends[b'slow']
        assert '_client_fatal' in pickle.loads(notification)
        assert not server.stream_output and not server._stream_push_meta
        resume.set()
        replies = await calls
        with pytest.raises(RPCServerDeadError, match='send backlog limit exceeded'):
            await waiting
        assert len(replies) == 3200
        assert any(isinstance(reply, RPCServerDeadError) for reply in replies)
        assert all(reply == i or isinstance(reply, RPCServerDeadError) for i, reply in enumerate(replies))
        assert _empty(server, client)
        assert client.async_socket.closed and client.sync_socket.closed and client.sync_ctx.closed
        other = AsyncRPCClient(port=server.port)
        try:
            assert await other.async_call('echo', 42) == 42
        finally:
            other.stop()


@pytest.mark.parametrize('push', [True, False])
@pytest.mark.parametrize('rows_only', [True, False])
@_run_async
async def test_large_single_output_bypasses_coalescing_limit(push, rows_only):
    ids = [] if rows_only else list(range(64))
    rows = [{i: -float(i)} for i in range(64)]

    async def score():
        yield EngineOutput(ResponseType.FINISH, ids, logprobs=rows)

    async with _rpc(push_stream=push, max_coalesced_tokens=16) as (server, client):
        server._MAX_COALESCED_TOKENS = 16
        server.register_method('score', score)
        result, = [output async for output in client.async_stream_call('score', asyncio.Event())]
        assert result.status == ResponseType.FINISH
        assert result.token_ids == ids and result.logprobs == rows
        assert _empty(server, client)


@pytest.mark.parametrize('rows_only', [False, True])
@_run_async
async def test_server_coalesced_limit_reclaims_stalled_stream(rows_only):
    async def stream():
        for i in range(3):
            yield EngineOutput(ResponseType.SUCCESS, [] if rows_only else [i],
                               logprobs=[{i: -i}] if rows_only else None)

    async def sibling():
        yield EngineOutput(ResponseType.FINISH, [42])

    async with _rpc() as (server, client):
        server._MAX_COALESCED_TOKENS = 2
        server._try_send = Mock(return_value=False)
        await server.call_method_async(b'slow', stream, dict(request_id=1, streaming=True, push_stream=True))
        await server.call_method_async(b'slow', sibling, dict(request_id=2, streaming=True, push_stream=True))
        await asyncio.sleep(0)
        stalled = server.stream_output[1]
        assert stalled.done and not stalled.pending
        assert stalled.output is None and not stalled.buffered and 1 not in server._engine_output_gather._output
        server._try_send = Mock(return_value=True)
        server._retry_send(b'slow')
        batch = dict(pickle.loads(server._try_send.call_args.args[1])['_push_batch'])
        result = batch[1]
        assert result.done and not result.has_output and result.error.type_name == 'builtins.BufferError'
        assert batch[2].done and batch[2].output.token_ids == [42]
        assert _empty(server, client)


@pytest.mark.parametrize('rows_only', [False, True])
@_run_async
async def test_client_coalesced_limit_aborts_only_paused_stream(rows_only):
    release = asyncio.Event()
    cancelled = asyncio.Event()

    async def stream():
        try:
            yield EngineOutput(ResponseType.SUCCESS, [0, 1])
            await release.wait()
            for i in range(3):
                yield EngineOutput(ResponseType.SUCCESS, [] if rows_only else [i],
                                   logprobs=[{i: -i}] if rows_only else None)
                await asyncio.sleep(0)
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def sibling():
        yield EngineOutput(ResponseType.FINISH, [42])

    async with _rpc(max_coalesced_tokens=2) as (server, client):
        server.register_method('stream', stream)
        server.register_method('sibling', sibling)
        results = client.async_stream_call('stream', asyncio.Event())
        assert (await anext(results)).token_ids == [0, 1]
        buffer, = client._push_streams.values()
        release.set()
        await cancelled.wait()
        assert not client._push_streams and buffer.qsize() == 0
        with pytest.raises(BufferError, match='ZMQ push stream buffer limit exceeded'):
            await anext(results)
        assert [v.token_ids async for v in client.async_stream_call('sibling', asyncio.Event())] == [[42]]
        await _until(lambda: _empty(server, client))


@_run_async
async def test_server_generic_backlog_fails_only_overflowing_stream():
    async def stream():
        for i in range(10):
            yield i

    async with _rpc() as (server, client):
        server._MAX_STREAM_BUFFERED_ITEMS = 2
        server._try_send = Mock(return_value=False)
        await server.call_method_async(b'slow', stream, dict(request_id=1, streaming=True, push_stream=True))
        await asyncio.sleep(0)
        assert len(server.stream_output[1].buffered) == 2
        assert server.stream_output[1].done
        server._try_send = Mock(return_value=True)
        server._retry_send(b'slow')
        batch = pickle.loads(server._try_send.call_args.args[1])['_push_batch']
        assert [v.output for _, v in batch] == [0, 1, 2]
        assert batch[-1][1].done and batch[-1][1].error.type_name == 'builtins.BufferError'
        assert _empty(server, client)


@pytest.mark.parametrize('error', [False, True])
@_run_async
async def test_paused_consumer_coalesces_engine_frames_and_terminal(error):
    release = asyncio.Event()
    terminal = asyncio.Event()

    async def stream():
        yield 'start'
        await release.wait()
        for i in range(2048):
            last = i == 2047
            yield EngineOutput(ResponseType.FINISH if last else ResponseType.SUCCESS, [i], logprobs=[{i: -i}],
                               req_metrics=SimpleNamespace(prefill='first' if not i else None, cached_tokens=i),
                               routed_experts='routes' if last else None)
            await asyncio.sleep(0)
        if error:
            raise RuntimeError('after pending tokens')

    async with _rpc(max_push_queue_size=1) as (server, client):
        server.register_method('stream', stream)
        results = client.async_stream_call('stream', asyncio.Event())
        assert await anext(results) == 'start'
        buffer, = client._push_streams.values()
        put = buffer.put_nowait

        def observe(result):
            put(result)
            if result.done:
                terminal.set()

        buffer.put_nowait = observe
        release.set()
        await terminal.wait()
        assert buffer.qsize() == 1
        result = await anext(results)
        assert result.token_ids == list(range(2048))
        assert result.logprobs == [{i: -i} for i in range(2048)]
        assert result.req_metrics.prefill == 'first' and result.req_metrics.cached_tokens == 2047
        assert result.status == ResponseType.FINISH and result.routed_experts == 'routes'
        if error:
            with pytest.raises(MPStreamError, match='after pending tokens'):
                await anext(results)
        else:
            assert await anext(results, None) is None
        assert _empty(server, client)


@_run_async
async def test_client_overflow_aborts_paused_stream_without_blocking_listener():
    release = asyncio.Event()
    cancelled = asyncio.Event()

    async def stream():
        try:
            yield 'start'
            await release.wait()
            for i in range(4):
                yield i
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def sibling():
        yield 'ok'

    async with _rpc(max_push_queue_size=2) as (server, client):
        server.register_method('stream', stream)
        server.register_method('sibling', sibling)
        results = client.async_stream_call('stream', asyncio.Event())
        assert await anext(results) == 'start'
        buffer, = client._push_streams.values()
        release.set()
        await cancelled.wait()  # The consumer has not resumed yet.
        assert not client._push_streams and buffer.qsize() == 2
        assert [v async for v in client.async_stream_call('sibling', asyncio.Event())] == ['ok']
        assert [await anext(results), await anext(results)] == [0, 1]
        with pytest.raises(BufferError, match='buffered items'):
            await anext(results)
        await _until(lambda: _empty(server, client))


@_run_async
async def test_batches_isolate_clients_and_coalesce_streams():
    release = asyncio.Event()

    async def stream(i):
        await release.wait()
        yield i

    async with _rpc() as (server, first):
        second = AsyncRPCClient(port=server.port)
        try:
            server.register_method('stream', stream)
            server.send_multipart = Mock(wraps=server.send_multipart)
            clients = [first, second, first, second, first]
            streams = [client.async_stream_call('stream', asyncio.Event(), i) for i, client in enumerate(clients)]
            result = asyncio.gather(*(anext(stream) for stream in streams))
            await _until(lambda: len(server._stream_push_meta) == len(streams))
            release.set()
            assert await result == list(range(5))
            batches = [(cid, data['_push_batch']) for (cid, data), _ in server.send_multipart.call_args_list
                       if '_push_batch' in data]
            assert len(batches) == 2
            assert batches[0][0] != batches[1][0]
            assert sorted(sorted(poll.output for _, poll in batch) for _, batch in batches) == [[0, 2, 4], [1, 3]]
            for stream in streams:
                assert [v async for v in stream] == []
            assert _empty(server, first) and _empty(server, second)
        finally:
            second.stop()


@pytest.mark.parametrize('push', [True, False])
@pytest.mark.parametrize('method', ['generic', 'instance_async_stream_infer'])
@pytest.mark.parametrize('buffered', [True, False])
@_run_async
async def test_error_delivery(push, method, buffered):
    async def stream():
        if buffered:
            yield EngineOutput(ResponseType.SUCCESS, [1])
            yield EngineOutput(ResponseType.SUCCESS, [2])
        raise ValueError('producer failed')

    async with _rpc() as (server, client):
        server.register_method(method, stream)
        results = client.async_stream_call(method, asyncio.Event(), push_stream=push)
        if buffered:
            assert (await anext(results)).token_ids == [1, 2]
        if method == 'generic':
            with pytest.raises(MPStreamError, match='ValueError: producer failed'):
                await anext(results)
        else:
            error, = [v async for v in results]
            assert error.status == ResponseType.INTERNAL_ENGINE_ERROR
            assert 'ValueError: producer failed' in error.error_msg
        assert _empty(server, client)


class _UnprintableError(Exception):

    def __str__(self):
        raise RuntimeError('error formatting')


class _BrokenOutput:

    def __reduce__(self):
        raise _UnprintableError()


def _broken_error():
    class BrokenType(type):

        def __getattribute__(cls, name):
            if name == '__module__':
                raise BaseException('type formatting')
            return super().__getattribute__(name)

    class BrokenError(Exception, metaclass=BrokenType):

        def __str__(self):
            raise BaseException('message formatting')

    return BrokenError()


def test_stream_error_survives_broken_type_and_message():
    error = StreamError.from_exception(_broken_error())
    assert pickle.loads(pickle.dumps(error)) == StreamError('<unknown exception type>', '<unprintable exception>')


@pytest.mark.parametrize('kind', ['sync', 'async', 'push', 'pull'])
@pytest.mark.parametrize('use_partial', [False, True])
@_run_async
async def test_method_errors_survive_broken_traceback_and_partial(kind, use_partial):
    from functools import partial

    def fail(message=None):
        if message is None:
            raise _broken_error()
        raise ValueError(message)

    async def async_fail(message=None):
        return fail(message)

    async def stream_fail(message=None):
        yield fail(message)

    method = {'sync': fail, 'async': async_fail, 'push': stream_fail, 'pull': stream_fail}[kind]
    expected = '<unknown exception type>: <unprintable exception>'
    if use_partial:
        method = partial(method, 'partial failure')
        expected = 'builtins.ValueError: partial failure'

    async with _rpc(push_stream=kind != 'pull') as (server, client):
        server.register_method('fail', method)
        server.register_method('ping', lambda: 42)
        if kind in ('push', 'pull'):
            results = client.async_stream_call('fail', asyncio.Event())
            with pytest.raises(MPStreamError) as caught:
                await asyncio.wait_for(anext(results), timeout=1)
        else:
            with pytest.raises(Exception) as caught:
                await asyncio.wait_for(client.async_call('fail'), timeout=1)
        assert str(caught.value) == expected
        assert server.running and await client.async_call('ping') == 42
        assert _empty(server, client)


@pytest.mark.parametrize('side', ['server', 'client'])
@_run_async
async def test_partial_stream_second_output_exceeds_coalescing_limit(side):
    from functools import partial

    release = asyncio.Event()

    async def burst(size):
        yield 'started'
        await release.wait()
        yield EngineOutput(ResponseType.SUCCESS, list(range(size)))
        if side == 'client':
            # Flush into the paused client's buffer before publishing again.
            await asyncio.sleep(0)
        yield EngineOutput(ResponseType.FINISH, [size])

    async with _rpc(max_coalesced_tokens=16) as (server, client):
        server._MAX_COALESCED_TOKENS = 16 if side == 'server' else 128
        server.register_method('burst', partial(burst, 64))
        results = client.async_stream_call('burst', asyncio.Event())
        assert await anext(results) == 'started'
        release.set()
        if side == 'server':
            with pytest.raises(MPStreamError, match='builtins.BufferError'):
                await anext(results)
        else:
            await _until(lambda: not client._push_streams)
            with pytest.raises(BufferError, match='ZMQ push stream buffer limit exceeded'):
                await anext(results)
        await _until(lambda: _empty(server, client))


@pytest.mark.parametrize('method, active, broken_str', [('generic', False, False),
                                                        ('instance_async_stream_infer', False, False),
                                                        ('generic', True, False), ('generic', False, True)])
@_run_async
async def test_unpicklable_item_does_not_lose_sibling_terminal(method, active, broken_str):
    release = asyncio.Event()
    cancelled = asyncio.Event()

    class LocalOutput:
        pass

    async def bad():
        await release.wait()
        try:
            yield _BrokenOutput() if broken_str else LocalOutput()
            if active:
                await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def good():
        await release.wait()
        yield 42

    async with _rpc() as (server, client):
        server.register_method(method, bad)
        server.register_method('good', good)
        server.send_multipart = Mock(wraps=server.send_multipart)
        broken = client.async_stream_call(method, asyncio.Event())
        sibling = client.async_stream_call('good', asyncio.Event())
        first = asyncio.create_task(anext(broken))
        second = asyncio.create_task(anext(sibling))
        await _until(lambda: len(server._stream_push_meta) == 2)
        release.set()
        assert await second == 42
        assert await anext(sibling, None) is None
        if method == 'generic':
            with pytest.raises(MPStreamError, match='<unprintable exception>' if broken_str else 'LocalOutput'):
                await first
        else:
            error = await first
            assert error.status == ResponseType.INTERNAL_ENGINE_ERROR and 'LocalOutput' in error.error_msg
            assert await anext(broken, None) is None
        await cancelled.wait()
        batches = [data['_push_batch'] for (_, data), _ in server.send_multipart.call_args_list
                   if '_push_batch' in data]
        assert [len(batch) for batch in batches] == [2]
        assert _empty(server, client)
        assert [v async for v in client.async_stream_call('good', asyncio.Event())] == [42]


@pytest.mark.parametrize('poll_first', [False, True])
@_run_async
async def test_pull_serialization_error_is_terminal_and_server_survives(poll_first):
    release = asyncio.Event()
    cancelled = asyncio.Event()

    async def stream():
        try:
            if poll_first:
                await release.wait()
            yield _BrokenOutput()
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async with _rpc(push_stream=False) as (server, client):
        server.register_method('stream', stream)
        server.register_method('echo', lambda i: i)
        results = client.async_stream_call('stream', asyncio.Event())
        first = asyncio.create_task(anext(results))
        if poll_first:
            await _until(lambda: server.stream_output and server.stream_output[1]._waiter)
            release.set()
        with pytest.raises(MPStreamError, match='<unprintable exception>'):
            await first
        await cancelled.wait()
        await _until(lambda: not server.tasks)
        assert server.running and _empty(server, client)
        assert await client.async_call('echo', 42) == 42


@_run_async
async def test_unary_pickle_and_formatting_failures_are_request_local():
    async def broken_async():
        return _BrokenOutput()

    def raise_error():
        raise _UnprintableError()

    async with _rpc() as (server, client):
        server.register_method('broken_sync', _BrokenOutput)
        server.register_method('broken_async', broken_async)
        server.register_method('raise_error', raise_error)
        server.register_method('echo', lambda i: i)
        for method in ('broken_sync', 'broken_async', 'raise_error'):
            with pytest.raises(Exception, match='<unprintable exception>'):
                await client.async_call(method)
            assert server.running and await client.async_call('echo', 42) == 42
        assert _empty(server, client)


@pytest.mark.parametrize('action', ['cancel', 'abandon', 'startup', 'disconnect', 'disconnect_startup'])
@pytest.mark.parametrize('push', [True, False])
@_run_async
async def test_stream_cleanup(action, push):
    entered = asyncio.Event()
    cancelled = asyncio.Event()
    initialized = asyncio.Event()

    async def stream(notify=None):
        try:
            entered.set()
            if action == 'abandon':
                yield 'first'
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async with _rpc(push_stream=push) as (server, client):
        server.register_method('stream', stream)
        delayed = action in ('startup', 'disconnect_startup')
        results = client.async_stream_call('stream', initialized,
                                           streaming_startup_notify_kwarg='notify' if delayed else None)
        task = asyncio.create_task(anext(results))
        await entered.wait()
        if not delayed:
            await initialized.wait()
        else:
            assert not initialized.is_set()
        if action == 'abandon':
            assert await task == 'first'
            await results.aclose()
        elif action in ('disconnect', 'disconnect_startup'):
            client.stop()
            with pytest.raises(RPCServerDeadError):
                await task
        else:
            if not push and action == 'cancel':
                await _until(lambda: server.stream_output[1]._waiter is not None)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        await initialized.wait()
        await cancelled.wait()
        await _until(lambda: _empty(server, client))


@pytest.mark.parametrize('position', [1, 64, 65, 129])
@_run_async
async def test_disconnect_and_startup_request_in_same_poll(monkeypatch, position):
    server = AsyncRPCServer()
    assert server.socket.getsockopt(zmq.LINGER) == 0
    monitor = Mock()
    events = [[b'event'], [b'event']]

    def read_monitor(flags):
        if events:
            return events.pop()
        raise zmq.Again()

    monitor.recv_multipart.side_effect = read_monitor
    request = dict(method='stream', request_id=1, streaming=True, push_stream=True,
                   streaming_startup_notify_kwarg='notify')
    prefix = [(b'live', pickle.dumps(dict(method='ping', request_id=i))) for i in range(position - 1)]
    receive = Mock(side_effect=[*prefix, (b'gone', pickle.dumps(request)), zmq.Again()])
    monkeypatch.setattr(server.socket, 'get_monitor_socket', Mock(return_value=monitor))
    monkeypatch.setattr(server.socket, 'recv_multipart', receive)

    def send_to_peer(parts, flags):
        if parts[0] == b'gone':
            raise zmq.ZMQError(zmq.EHOSTUNREACH)

    send = Mock(side_effect=send_to_peer)
    monkeypatch.setattr(server.socket, 'send_multipart', send)
    poller = Mock()
    monkeypatch.setattr(zmq.asyncio, 'Poller', lambda: poller)
    before_stop = []

    async def stream(notify):
        await asyncio.Event().wait()
        notify()
        yield 1

    async def poll(timeout):
        if not receive.called:
            return [(monitor, zmq.POLLIN), (server.socket, zmq.POLLIN)]
        if receive.call_count < position:
            return [(server.socket, zmq.POLLIN)]
        # Let cancellation and the task's done callback run before stop()
        # could hide a stream leaked by the polling loop.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        before_stop.append((len(server.stream_output), len(server.stream_tasks), len(server.tasks)))
        server.running = False
        return []

    server.register_method('ping', lambda: 1)
    server.register_method('stream', stream)
    poller.poll = poll
    await server.run()
    assert before_stop == [(0, 0, 0)]
    assert not events and monitor.recv_multipart.call_count >= 3
    assert all(c.args == (zmq.NOBLOCK,) for c in monitor.recv_multipart.call_args_list)
    assert receive.call_count == position + 1
    assert send.call_count == position and send.call_args.args[0][0] == b'gone'
    assert server.socket.closed and server.context.closed


@_run_async
async def test_disconnect_during_continuous_router_traffic(monkeypatch):
    server = AsyncRPCServer()
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def stream(notify):
        entered.set()
        try:
            await asyncio.Event().wait()
            notify()
            yield 1
        finally:
            cancelled.set()

    await server.call_method_async(b'gone', stream, dict(request_id=1, streaming=True, push_stream=True,
                                                         streaming_startup_notify_kwarg='notify'))
    await entered.wait()
    server.register_method('ping', lambda: 1)
    ping = (b'live', pickle.dumps(dict(method='ping', request_id=2)))
    processed = 0
    disconnect_at = []
    probed_at = []
    before_stop = []

    def receive(flags):
        nonlocal processed
        if processed == 256:
            before_stop.append((len(server.stream_output), len(server.stream_tasks), len(server.tasks)))
            server.running = False
            raise zmq.Again()
        processed += 1
        return ping

    def read_monitor(flags):
        assert flags == zmq.NOBLOCK
        # The disconnect arrives after poll() reported only the ROUTER.
        if processed >= 65 and not disconnect_at:
            disconnect_at.append(processed)
            return [b'disconnected']
        raise zmq.Again()

    def send(parts, flags):
        if parts[0] == b'gone':
            probed_at.append(processed)
            raise zmq.ZMQError(zmq.EHOSTUNREACH)

    monitor = Mock()
    monitor.recv_multipart.side_effect = read_monitor
    poller = Mock()
    poller.poll = AsyncMock(return_value=[(server.socket, zmq.POLLIN)])
    monkeypatch.setattr(zmq.asyncio, 'Poller', lambda: poller)
    monkeypatch.setattr(server.socket, 'get_monitor_socket', Mock(return_value=monitor))
    monkeypatch.setattr(server.socket, 'recv_multipart', receive)
    monkeypatch.setattr(server.socket, 'send_multipart', send)
    await server.run()
    assert disconnect_at == probed_at == [128]
    assert cancelled.is_set() and before_stop == [(0, 0, 0)]


@_run_async
async def test_drop_before_scheduled_flush():
    async with _rpc() as (server, client):
        server.send_multipart = Mock()
        ready = asyncio.Event()

        async def producer():
            yield EngineOutput(ResponseType.SUCCESS, [1])
            yield EngineOutput(ResponseType.SUCCESS, [2])
            ready.set()
            await asyncio.Event().wait()

        await server.call_method_async(b'client', producer, dict(request_id=1, streaming=True, push_stream=True))
        # Sleep just once so the producer runs but call_soon(flush) is still queued.
        await asyncio.sleep(0)
        assert ready.is_set() and server._pending_push_batches
        server.drop_stream_output(1)
        await asyncio.sleep(0)
        assert server.send_multipart.call_count == 1  # startup only
        assert _empty(server, client)


@_run_async
async def test_disconnect_and_stop_clear_batches_before_scheduled_flush():
    async def producer():
        yield 1

    async with _rpc() as (server, client):
        server.send_multipart = Mock()
        for peer in (b'first', b'second'):
            await server.call_method_async(peer, producer, dict(request_id=1, streaming=True, push_stream=True))
        await asyncio.sleep(0)  # Both producers have queued their flush callbacks.
        assert set(server._pending_push_batches) == server._push_batch_scheduled == {b'first', b'second'}

        server._drop_client(b'first')
        assert set(server._pending_push_batches) == server._push_batch_scheduled == {b'second'}
        server.stop()
        assert not server._pending_push_batches and not server._push_batch_scheduled
        await asyncio.sleep(0)
        assert server.send_multipart.call_count == 2  # Only the startup replies.
        assert _empty(server, client)


@pytest.mark.parametrize('outcome', ['output', 'finish', 'error'])
@_run_async
async def test_pull_callback_no_poll_task(outcome):
    release = asyncio.Event()

    async def stream():
        await release.wait()
        if outcome == 'error':
            raise ValueError('bad')
        if outcome == 'output':
            yield 1
            yield 2

    async with _rpc() as (server, client):
        server.register_method('stream', stream)
        server._finish_stream_poll = Mock(wraps=server._finish_stream_poll)
        results = client.async_stream_call('stream', asyncio.Event(), push_stream=False)
        first = asyncio.create_task(anext(results, None))
        await _until(lambda: server.stream_output and server.stream_output[1]._waiter)
        assert len(server.tasks) == 1
        release.set()
        if outcome == 'error':
            with pytest.raises(MPStreamError, match='ValueError: bad'):
                await first
        elif outcome == 'finish':
            assert await first is None
        else:
            assert await first == 1
            assert [v async for v in results] == [2]
        assert server._finish_stream_poll.call_count == (2 if outcome == 'output' else 1)
        assert _empty(server, client)


@pytest.mark.parametrize('sentinel', [True, False])
@_run_async
async def test_backend_death_wakes_every_stream(sentinel):
    alive = True
    reader, writer = os.pipe()

    async def stream():
        yield 1
        await asyncio.Event().wait()

    try:
        async with _rpc(server_sentinel=reader if sentinel else None,
                        server_alive_callback=lambda: alive) as (server, client):
            server.register_method('stream', stream)
            streams = [client.async_stream_call('stream', asyncio.Event()) for _ in range(3)]
            assert await asyncio.gather(*(anext(s) for s in streams)) == [1] * 3
            waiting = asyncio.gather(*(anext(s) for s in streams), return_exceptions=True)
            await asyncio.sleep(0)
            if sentinel:
                os.write(writer, b'x')
            else:
                alive = False
            errors = await asyncio.wait_for(waiting, timeout=1)
            assert all(isinstance(e, RPCServerDeadError) for e in errors)
            assert not client._push_streams and not client.pending
            assert client.async_socket.closed and not client.running
            await _until(client._listen_task.done)
    finally:
        os.close(reader)
        os.close(writer)


@_run_async
async def test_backend_death_before_listener_starts_releases_private_fds():
    # Warm up the process-wide async context so its own descriptors are in the baseline.
    warmup = AsyncRPCClient(port=1)
    warmup.stop()
    await asyncio.sleep(0.02)
    baseline = len(os.listdir('/proc/self/fd'))
    clients = [AsyncRPCClient(port=1) for _ in range(24)]
    try:
        for client in clients:
            client._try_start_listen()
            assert not client.running
            client._mark_server_dead('backend gone', log=False)
            assert client.async_socket.closed and client.sync_socket.closed and client.sync_ctx.closed
            assert client.async_ctx is warmup.async_ctx and not client.async_ctx.closed
        await asyncio.gather(*(client._listen_task for client in clients), return_exceptions=True)
        assert all(client._listen_task.cancelled() for client in clients)
        # libzmq's shared reaper closes socket descriptors asynchronously.
        await _until(lambda: len(os.listdir('/proc/self/fd')) <= baseline)
        assert len(os.listdir('/proc/self/fd')) == baseline
    finally:
        for client in clients:
            client.stop()


@_run_async
async def test_backend_death_cancels_pending_zmq_sends():
    client = AsyncRPCClient(port=1)
    try:
        # A DEALER with no destination queues every send in pyzmq.
        client.async_socket.disconnect('tcp://localhost:1')
        stream = client.async_stream_call('stream', asyncio.Event())
        calls = asyncio.gather(anext(stream), *(client.async_call('echo', i) for i in range(8)),
                               return_exceptions=True)
        await _until(lambda: client.running and len(client.pending) == 9 and client.async_socket._send_futures)
        assert client._push_streams
        client._server_liveness.mark_dead('backend gone', log=False)
        assert not client.pending and not client._push_streams
        assert client.async_socket.closed and not client.running
        errors = await asyncio.wait_for(calls, timeout=1)
        assert all(isinstance(e, RPCServerDeadError) for e in errors)
        assert not client.async_socket._send_futures and client._listen_task.done()
        client.stop()
        client.close_sockets()
        assert not client.async_ctx.closed
    finally:
        client.stop()


@_run_async
async def test_sync_call_dispatches_interleaved_push(monkeypatch):
    async def stream():
        yield 1
        await asyncio.Event().wait()

    async with _rpc() as (server, client):
        server.register_method('stream', stream)
        results = client.async_stream_call('stream', asyncio.Event())
        assert await anext(results) == 1
        request_id, = client._push_streams
        replies = [dict(_push_batch=[(request_id, StreamPollResult(output=2, has_output=True))])]

        def send(data):
            replies.append(dict(success=True, result=42, request_id=pickle.loads(data)['request_id']))

        client.sync_socket.close(0)
        monkeypatch.setattr(client, 'sync_socket', SimpleNamespace(send=send, close=lambda linger: None))
        monkeypatch.setattr(client, '_poll_recv', lambda: pickle.dumps(replies.pop(0)))
        assert client.call('answer') == 42
        assert await anext(results) == 2
        await results.aclose()
        await _until(lambda: _empty(server, client))


@_run_async
async def test_cancel_server_task_before_first_turn():
    async def producer():
        pytest.fail('producer should never start')
        yield

    async with _rpc() as (server, client):
        server.send_multipart = Mock()
        await server.call_method_async(b'client', producer, dict(request_id=1, streaming=True, push_stream=True))
        server.stream_tasks[1].cancel()
        await _until(lambda: _empty(server, client))
        startup, terminal = server.send_multipart.call_args_list
        assert startup.args[1] == dict(success=True, request_id=1, result=1)
        assert terminal.args[1] == {'_push_batch': [(1, StreamPollResult(done=True))]}


@_run_async
async def test_slow_client_retries_in_order_without_blocking_other_client(monkeypatch):
    async with _rpc() as (server, client):
        sent = []

        def send(parts, flags):
            assert flags == zmq.NOBLOCK
            if not sent and parts[0] == b'slow':
                raise zmq.Again()
            sent.append(pickle.loads(parts[1]))

        monkeypatch.setattr(server.socket, 'send_multipart', send)
        server.send_multipart(b'slow', {'id': 1})
        server.send_multipart(b'slow', {'id': 2})
        server.send_multipart(b'fast', {'id': 3})
        await _until(lambda: _empty(server, client))
        assert sent == [{'id': 3}, {'id': 1}, {'id': 2}]


@_run_async
async def test_server_stop_discards_pull_waiter_and_send_retry(monkeypatch):
    server = AsyncRPCServer()
    client_id = b'client'
    try:
        server.running = True
        stream = server.stream_output[1] = StreamMailbox()
        poll = dict(method='_asyncrpcserver_get_stream_output', request_id=2, args=(1,))
        finish_poll = Mock(wraps=server._finish_stream_poll)
        monkeypatch.setattr(server, '_finish_stream_poll', finish_poll)
        await server.call_and_response((client_id, pickle.dumps(poll)))
        assert stream._waiter is not None

        send = Mock(return_value=False)
        monkeypatch.setattr(server, '_try_send', send)
        with monkeypatch.context() as patch:
            schedule = Mock()
            patch.setattr(asyncio.get_running_loop(), 'call_later', schedule)
            server.send_multipart(client_id, {'request_id': 1})
        schedule.assert_called_once()
        _, retry, peer = schedule.call_args.args
        pending = server._pending_sends[client_id]
        send.reset_mock(return_value=True)

        server.stop()
        finish_poll.assert_not_called()
        assert stream.done and stream._waiter is None
        assert not server.stream_output and not server._pending_sends

        server.socket.close(0)
        # Exercise the retry guard even if a stale queue survives shutdown.
        server._pending_sends[client_id] = pending
        retry(peer)
        send.assert_not_called()
        assert not server._pending_sends
    finally:
        server.stop()
        server.socket.close(0)
        server.context.term()


@_run_async
async def test_receive_burst_larger_than_drain_limit():
    async with _rpc() as (server, client):
        server.register_method('echo', lambda value: value)
        calls = [client.async_call('echo', i) for i in range(200)]
        assert await asyncio.gather(*calls) == list(range(200))
        assert _empty(server, client)


@_run_async
async def test_disconnect_does_not_affect_other_clients():
    release = asyncio.Event()

    async def stream():
        yield 1
        await release.wait()
        yield 2

    async with _rpc() as (server, first):
        second = AsyncRPCClient(port=server.port)
        server.register_method('stream', stream)
        try:
            streams = [client.async_stream_call('stream', asyncio.Event()) for client in (first, second)]
            assert await asyncio.gather(*(anext(s) for s in streams)) == [1, 1]
            second.stop()
            await _until(lambda: len(server.stream_output) == 1)
            release.set()
            assert [value async for value in streams[0]] == [2]
            with pytest.raises(RPCServerDeadError):
                await anext(streams[1])
            assert _empty(server, first) and _empty(server, second)
        finally:
            second.stop()


async def _chat_stream_response(monkeypatch, request, chunks, prompt_text=None):
    from fastapi import APIRouter

    from lmdeploy.serve.openai.chat_completions import serving

    async def stream():
        for item in chunks:
            yield item

    runner = SimpleNamespace(request=request, stream=stream, close=AsyncMock(), session=SimpleNamespace(session_id=8),
                             prompt_text=prompt_text, prompt_token_ids=[10, 11])
    monkeypatch.setattr(serving.ChatRunner, 'prepare', AsyncMock(return_value=runner))
    monkeypatch.setattr(serving, 'shortuuid', SimpleNamespace(random=lambda: 'test'))
    monkeypatch.setattr(serving, 'time', SimpleNamespace(time=lambda: 123))
    monkeypatch.setattr(serving, 'validate_request', lambda *args, **kwargs: None)
    engine = SimpleNamespace(model_name=request.model, tokenizer=SimpleNamespace(model=SimpleNamespace(model=None)))
    router = APIRouter()
    serving.register(router, SimpleNamespace(async_engine=engine))
    response = await router.routes[0].endpoint(request, SimpleNamespace(json=AsyncMock(return_value={})))
    return response, runner


@_run_async
async def test_sse_rejects_invalid_finish_reason(monkeypatch):
    from lmdeploy.serve.core.chat_runner import ChatStreamChunk
    from lmdeploy.serve.openai.protocol import ChatCompletionRequest, DeltaMessage
    from pydantic import ValidationError

    request = ChatCompletionRequest(model='test', messages=[], stream=True)
    delta = DeltaMessage(role='assistant', content='ok')
    response, runner = await _chat_stream_response(
        monkeypatch, request, [ChatStreamChunk(delta, False, 'eos', [1], None, 2, 1, 0)])
    with pytest.raises(ValidationError) as error:
        await anext(response.body_iterator)
    assert error.value.errors()[0]['loc'] == ('finish_reason',)
    assert error.value.errors()[0]['type'] == 'literal_error'
    runner.close.assert_awaited_once()


@pytest.mark.parametrize('trace', [False, True])
@pytest.mark.parametrize('include_usage', [False, True])
@pytest.mark.parametrize('prompt, ids', [(False, False), (True, False), (False, True), (True, True)])
@_run_async
async def test_sse_matches_pydantic_wire_format(monkeypatch, trace, include_usage, prompt, ids):
    from lmdeploy.serve.core.chat_runner import ChatStreamChunk
    from lmdeploy.serve.observability import request_trace
    from lmdeploy.serve.openai.protocol import (
        ChatCompletionRequest,
        ChatCompletionResponseStreamChoice,
        ChatCompletionStreamResponse,
        DeltaMessage,
        UsageInfo,
    )

    from lmdeploy.serve.openai.chat_completions import serving

    model = '模型 "x"\\\n'
    text = '你好 🦊\n\t"café"\\\r\u2028'
    request = ChatCompletionRequest(model=model, messages=[], stream=True, return_prompt_text=prompt,
                                    return_token_ids=ids, stream_options={'include_usage': include_usage})
    header = dict(id='chatcmpl-test', created=123, model=model)

    def chunk(delta, tokens, finish_reason=None, **kwargs):
        return ChatStreamChunk(delta, False, finish_reason, tokens, None, 2, 7, 1, reasoning_tokens=3, **kwargs)

    chunks = [
        chunk(DeltaMessage(role='assistant', content=''), []),
        chunk(DeltaMessage(role='assistant', reasoning_content=text), [12]),
        chunk(DeltaMessage(role='assistant', content=text), [13, 14]),
        chunk(DeltaMessage(role='assistant', content='split'), [15], is_last_delta=False),
        chunk(DeltaMessage(content='x', reasoning_content='y'), [15]),
        chunk(DeltaMessage(role='assistant', content='coerce'), ['0015']),
        chunk(DeltaMessage(role='assistant', content='cache'), [16], cache_block_ids=[3], pd_handoff={'id': 4}),
        chunk(DeltaMessage(role='assistant', content='experts'), [17], routed_experts=[[[1, 2]]]),
        chunk(DeltaMessage(tool_calls=[dict(index=0, id='tool')]), []),
        chunk(DeltaMessage(role='assistant'), [], finish_reason='stop'),
    ]

    monkeypatch.setattr(request_trace, 'ENABLED', trace)
    frames = Mock(wraps=serving.trace_frame)
    monkeypatch.setattr(serving, 'trace_frame', frames)
    response, runner = await _chat_stream_response(monkeypatch, request, chunks, text)
    context_token = request_trace.request_outcome_context.set({'observe': True})
    try:
        actual = [frame async for frame in response.body_iterator]
    finally:
        request_trace.request_outcome_context.reset(context_token)
    runner.close.assert_awaited_once()

    # Rebuild every frame through the pre-optimization Pydantic path.
    expected = []
    for i, item in enumerate(chunks):
        choice = ChatCompletionResponseStreamChoice(
            index=0, delta=item.delta_message, finish_reason=item.finish_reason,
            output_ids=item.token_ids if ids and item.is_last_delta else None, routed_experts=item.routed_experts)
        payload = ChatCompletionStreamResponse(**header, choices=[choice]).model_dump(mode='json', exclude_none=True)
        if include_usage:
            payload['usage'] = None
        if i == 0 and prompt:
            payload['prompt_text'] = text
        if i == 0 and ids:
            payload['prompt_token_ids'] = [10, 11]
        if item.cache_block_ids:
            payload.update(cache_session_id=8, cache_block_ids=[3], remote_token_ids=[16], pd_handoff={'id': 4})
        expected.append(f'data: {json.dumps(payload, ensure_ascii=False)}\n\n')
    if include_usage:
        usage = UsageInfo.build(2, 7, cached_tokens=1, reasoning_tokens=3)
        final = ChatCompletionStreamResponse(**header, choices=[], usage=usage)
        expected.append(f'data: {final.model_dump_json(exclude_none=True)}\n\n')
    expected.append('data: [DONE]\n\n')
    assert [f.encode() for f in actual] == [f.encode() for f in expected]
    if trace:
        assert frames.call_count == len(actual)
        assert actual[1].trace_metadata.outputs == ((0, True, False, False),)
        assert actual[2].trace_metadata.outputs == ((0, False, True, False),)
        assert actual[-1].trace_metadata.terminal
    else:
        assert frames.call_count == len(actual) - 3 - int(not prompt and not ids) - int(not ids)


@pytest.mark.parametrize('thinking', [False, True])
@pytest.mark.parametrize('kind', ['tags', 'literal', 'unconfigured'])
def test_parser_fast_and_buffered_parity(monkeypatch, thinking, kind):
    from lmdeploy.serve.openai.protocol import ChatCompletionRequest
    from lmdeploy.serve.parsers.reasoning_parser import ReasoningParser

    from lmdeploy.serve.parsers.response_parser import BaseResponseParser

    class Parser(BaseResponseParser):
        reasoning_parser_cls = None if kind == 'unconfigured' else ReasoningParser
        tokenizer = SimpleNamespace(get_vocab=lambda: {'<think>': 1, '</think>': 2})

    request = ChatCompletionRequest(model='test', messages=[], chat_template_kwargs={'enable_thinking': thinking},
                                    response_format={'type': 'json_object'} if kind == 'literal' else None)
    fast, slow = Parser(request), Parser(request)
    # An empty substring always matches, forcing the regular ParseBuffer path.
    slow._plain_fast_chars = slow._reason_fast_chars = ('',)
    append = Mock(wraps=fast._pending.append)
    monkeypatch.setattr(fast._pending, 'append', append)
    steps = [('', []), ('hello', [3]), ('<thi', [4]), ('nk>', [1]), ('想法', [5]),
             ('</thi', [6]), ('nk>', [2]), ('plain', [7]), ('1 < 2', [8]), ('', [9]), ('final', [10])]
    for i, (text, tokens) in enumerate(steps):
        final = i == len(steps) - 1
        append.reset_mock()
        result = fast.stream_chunk(text, tokens, final=final)
        reference = slow.stream_chunk(text, tokens, final=final)
        assert result == reference
        assert [d.model_fields_set for d, _ in result] == [d.model_fields_set for d, _ in reference]
        assert fast._mode == slow._mode and fast._pending.text == slow._pending.text
        assert fast._received_any_text == slow._received_any_text
        assert fast._stream_final_received == final
        assert fast.reasoning_tokens == slow.reasoning_tokens
        if kind == 'tags':
            if text in ('hello', '想法', 'plain', 'final'):
                append.assert_not_called()
            elif text in ('<thi', '</thi', '1 < 2') or i == 6:
                append.assert_called_once()


def test_parser_strict_spans_pending_and_mode_checks():
    from lmdeploy.serve.openai.protocol import ChatCompletionRequest
    from lmdeploy.serve.parsers.reasoning_parser import ReasoningParser
    from lmdeploy.serve.parsers.token_id_buffer import ControlSpan, LocatedText, ParseBuffer

    from lmdeploy.serve.parsers.response_parser import BaseResponseParser

    class Parser(BaseResponseParser):
        reasoning_parser_cls = ReasoningParser

    parser = Parser(ChatCompletionRequest(model='test', messages=[]))
    parser._after_tool_block = True
    assert parser.stream_chunk('\n', [1]) == []
    assert parser.stream_chunk('', [], final=True)[0][0].reasoning_content == '\n'
    assert not parser._after_tool_block
    parser._pending = ParseBuffer(token_id_terminals=('<think>', '</think>'))
    parser._plain_fast_chars = parser._reason_fast_chars = ()
    consume = parser._consume_located
    with pytest.raises(ValueError, match='Cannot mix'):
        consume(LocatedText('word'), [], final=False)
    parser._pending.append(LocatedText('a</think>', (ControlSpan(1, 9, '</think>'),)))
    parts = consume(LocatedText('b', ()), [], final=False)
    assert [(d.content, d.reasoning_content) for d, _ in parts] == [(None, 'a'), ('b', None)]
    assert not parser._pending and not parser._pending.boundaries.index.spans
    assert not consume(LocatedText('<think>', (ControlSpan(0, 7, '<think>'),)), [], final=False)
    assert consume(LocatedText('</think>', ()), [], final=True)[0][0].reasoning_content == '</think>'


@pytest.mark.parametrize('mode', ['disabled', 'no_queue', 'enabled', 'patched', 'content_stop'])
@_run_async
async def test_engine_iteration_stats_only_when_consumed(monkeypatch, mode):
    from lmdeploy.messages import GenerationConfig
    from lmdeploy.serve.core.content_stop import ChatContentStop

    from lmdeploy.serve.core import async_engine

    processor = async_engine.metrics_processor
    queue = asyncio.Queue()
    monkeypatch.setattr(processor, 'enable_metrics', mode in ('enabled', 'no_queue'))
    monkeypatch.setattr(processor, 'metrics_queue', None if mode == 'no_queue' else queue)
    if mode == 'patched':
        monkeypatch.setattr(processor, 'queue_update', queue.put_nowait)
    stats, speculative = Mock(), Mock()
    monkeypatch.setattr(async_engine, 'IterationStats', stats)
    monkeypatch.setattr(async_engine, 'SpeculativeDecodingStats', speculative)

    @asynccontextmanager
    async def request_handle():
        yield object()

    @asynccontextmanager
    async def safe_run(*args, **kwargs):
        async def generate():
            yield EngineOutput(ResponseType.SUCCESS, [1])
            yield EngineOutput(ResponseType.FINISH, [2])

        yield generate()

    engine = async_engine.AsyncEngine.__new__(async_engine.AsyncEngine)
    engine.num_spec_token = 3
    engine.safe_run = safe_run
    engine.session_mgr = Mock()
    engine.request_logger = Mock()
    engine.tokenizer = SimpleNamespace(detokenize_incrementally=lambda ids, state, **kwargs: ('a', state))
    session = SimpleNamespace(session_id=1, epoch=None, request_handle=request_handle)
    request = async_engine.PreprocessedRequest(session, {'input_ids': [0]}, 1, GenerationConfig(), None)
    stop = ChatContentStop(['end'], False) if mode == 'content_stop' else None
    results = [out async for out in engine.generate(request, content_stop=stop)]
    assert results[-1].finish_reason == 'length'
    expected_count = 0 if mode in ('disabled', 'no_queue') else 2
    assert stats.call_count == speculative.call_count == expected_count
    assert queue.qsize() == (2 if mode in ('patched', 'enabled') else 0)
    while not queue.empty():
        assert queue.get_nowait()[2:] == (stats.return_value, speculative.return_value)
