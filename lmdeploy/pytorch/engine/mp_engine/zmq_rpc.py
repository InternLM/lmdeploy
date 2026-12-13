# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import inspect
import pickle
from collections import deque
from collections.abc import Callable
from io import BytesIO
from multiprocessing import resource_sharer
from multiprocessing.reduction import ForkingPickler
from typing import Any
from uuid import uuid4

import torch
import torch.multiprocessing  # Registers PyTorch's shared-storage reducers.
import zmq
import zmq.asyncio
from zmq.asyncio import Context

from lmdeploy.utils import get_logger

from .base_worker import EngineOutputGather, StreamMailbox, StreamPollResult, iter_stream_poll_outputs

logger = get_logger('lmdeploy')


class _SharedTensorPickler(ForkingPickler):
    """Record the FD handoffs created by PyTorch's tensor reducers."""

    def __init__(self, buffer, shared_fds):
        super().__init__(buffer)
        self.shared_fds = shared_fds

    def reducer_override(self, obj):
        if isinstance(obj, resource_sharer.DupFd):
            self.shared_fds.append(obj._id[1])
        return NotImplemented


def _release_shared_fds(shared_fds):
    # Multiprocessing has no unregister API. Only remove this request's
    # unclaimed entries; the sharer thread owns entries it has already popped.
    for key in shared_fds:
        entry = resource_sharer._resource_sharer._cache.pop(key, None)
        if entry is not None:
            entry[1]()
    shared_fds.clear()


class _RequestPickler(pickle.Pickler):
    """Pass shared CPU tensors by FD, with handoffs owned by the pending RPC.

    Ordinary tensors and the file_system sharing strategy use byte serialization.
    """

    def __init__(self, buffer, shared_fds):
        super().__init__(buffer)
        self.shared_fds = shared_fds

    def reducer_override(self, obj):
        if (isinstance(obj, torch.Tensor) and obj.device.type == 'cpu' and obj.is_shared()
                and torch.multiprocessing.get_sharing_strategy() == 'file_descriptor'):
            buffer = BytesIO()
            _SharedTensorPickler(buffer, self.shared_fds).dump(obj)
            return pickle.loads, (buffer.getvalue(),)
        return NotImplemented

    @classmethod
    def dumps(cls, obj, shared_fds) -> bytes:
        buffer = BytesIO()
        cls(buffer, shared_fds).dump(obj)
        return buffer.getvalue()


class RPCServerDeadError(RuntimeError):
    """Raised when the ZMQ MP backend process is not alive."""


class _RPCServerLiveness:
    """Track ZMQ MP backend process death."""

    def __init__(self,
                 pending: dict,
                 server_alive_callback: Callable[[], bool] | None = None,
                 server_sentinel: int | None = None,
                 server_dead_callback: Callable[[], None] | None = None,
                 push_streams: dict | None = None):
        # Pending async RPC futures owned by AsyncRPCClient. When the backend
        # dies, every waiter in this dict must be failed so callers do not hang.
        self.pending = pending
        # Optional cheap process-alive probe, currently backed by
        # multiprocessing.Process.is_alive() in ZMQMPEngine.
        self.server_alive_callback = server_alive_callback
        # Optional multiprocessing process sentinel fd. When supported by the
        # event loop, add_reader() wakes us immediately after backend exit.
        self.server_sentinel = server_sentinel
        # Callback used by ZMQMPEngine to wake local stream-init waiters
        # before failing or dropping local session state.
        self.server_dead_callback = server_dead_callback
        # First recorded backend-death reason. Non-None means all later RPCs
        # should fail fast with RPCServerDeadError.
        self.dead_msg = None
        # The loop that owns the sentinel reader. remove_reader() must be
        # called on the same loop where add_reader() succeeded. Non-None also
        # means the sentinel is currently registered.
        self.sentinel_loop = None
        self.push_streams = push_streams

    def new_dead_error(self):
        """Create a backend-dead error."""
        msg = self.dead_msg or 'PyTorch ZMQ engine process is not alive.'
        return RPCServerDeadError(msg)

    def mark_dead(self, message: str | None = None, *, log: bool = True):
        """Mark backend dead and fail waiters."""
        first_dead = self.dead_msg is None
        if first_dead:
            self.dead_msg = message or 'PyTorch ZMQ engine process is not alive.'
            if log:
                logger.error(self.dead_msg)
            if self.server_dead_callback is not None:
                try:
                    self.server_dead_callback()
                except Exception:
                    logger.exception('ZMQ MP backend-dead callback failed.')
        if self.sentinel_loop is not None and self.server_sentinel is not None:
            try:
                self.sentinel_loop.remove_reader(self.server_sentinel)
            except Exception:
                logger.debug('Failed to remove ZMQ MP backend sentinel reader.', exc_info=True)
            finally:
                self.sentinel_loop = None
        for request_id, future in list(self.pending.items()):
            if not future.done():
                future.set_exception(self.new_dead_error())
            self.pending.pop(request_id, None)
        if self.push_streams:
            dead_err = self.new_dead_error()
            for state in list(self.push_streams.values()):
                state.fail(dead_err)

    def check_alive(self):
        """Raise if the backend is already known to be dead."""
        if self.dead_msg is not None:
            raise self.new_dead_error()
        if self.server_alive_callback is not None and not self.server_alive_callback():
            self.mark_dead()
            raise self.new_dead_error()

    def register_sentinel(self):
        """Register backend process sentinel on the current asyncio loop."""
        if self.server_sentinel is None or self.sentinel_loop is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        try:
            loop.add_reader(self.server_sentinel, self.mark_dead)
        except (NotImplementedError, RuntimeError, ValueError, OSError):
            logger.debug('Failed to register ZMQ MP backend sentinel reader.', exc_info=True)
            return
        self.sentinel_loop = loop


def _discard_future_exception(done: asyncio.Future) -> None:
    """Retrieve exception on cancelled/abandoned RPC futures to avoid warnings."""
    if not done.cancelled():
        done.exception()


def _task_callback(task: asyncio.Task) -> None:
    """Raise exception on finish."""
    task_name = task.get_name()
    try:
        task.result()
    except asyncio.CancelledError:
        logger.debug(f'Task <{task_name}> cancelled.')
    except Exception:
        logger.exception(f'Task <{task_name}> failed')
    finally:
        if not task.done():
            task.cancel()


class AsyncRPCServer:

    def __init__(self):
        # Warning: DO NOT allow visit rpc server from external network
        # unauthorized access may lead to code execution vulnerability
        address = 'tcp://localhost'
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.ROUTER)
        self.port = self.socket.bind_to_random_port(address)
        self.methods: dict[str, Callable] = {}
        self.running = False

        # streaming
        self.stream_output = dict()
        self.stream_tasks = dict()
        self._stream_idx = 0
        self._engine_output_gather = EngineOutputGather()
        self._stream_push_meta: dict[int, tuple[bytes, Any]] = {}
        self._pending_push_batches: dict[bytes, list[int]] = {}
        self._push_batch_scheduled: set[bytes] = set()

        self.tasks = set()

    def get_port(self):
        return self.port

    def _get_next_stream_id(self):
        """Get next stream id."""
        self._stream_idx += 1
        return self._stream_idx

    def register_method(self, name: str, func: Callable):
        """Register method."""
        if asyncio.iscoroutinefunction(func):
            func_type = 'async'
        elif inspect.isasyncgenfunction(func):
            func_type = 'async_streaming'
        else:
            func_type = 'default'
        self.methods[name] = (func_type, func)

    def send_multipart(self, client_id: bytes, data: Any):
        """Send multipart message to client."""
        try:
            self.socket.send_multipart([client_id, pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)])
        except zmq.ZMQError as e:
            logger.error(f'Failed to send message to client[{client_id}]: {e}')

    def call_method_default(self, client_id, method: Callable, request: dict):
        request_id = request.get('request_id')
        args = request.get('args', [])
        kwargs = request.get('kwargs', {})
        try:
            result = method(*args, **kwargs)
            response = dict(success=True, request_id=request_id, result=result)
        except Exception as e:
            logger.exception(f'ZMQ MP sync RPC method failed: method={method.__name__}, request_id={request_id}.')
            response = dict(success=False, request_id=request_id, error=str(e))
        self.send_multipart(client_id, response)

    async def _method_async_task(self, client_id, request_id, method: Callable, args: tuple, kwargs: dict):
        """Call method in a task."""
        try:
            result = await method(*args, **kwargs)
            response = dict(success=True, request_id=request_id, result=result)
        except Exception as e:
            logger.exception(f'ZMQ MP async RPC method failed: method={method.__name__}, request_id={request_id}.')
            response = dict(success=False, request_id=request_id, error=str(e))
        self.send_multipart(client_id, response)

    def _schedule_stream_push(self, stream_id: int):
        meta = self._stream_push_meta.get(stream_id)
        if meta is None:
            return
        client_id = meta[0]
        batch = self._pending_push_batches.get(client_id)
        if batch is None:
            batch = []
            self._pending_push_batches[client_id] = batch
        batch.append(stream_id)
        if client_id not in self._push_batch_scheduled:
            self._push_batch_scheduled.add(client_id)
            asyncio.get_running_loop().call_soon(self._flush_push_batch, client_id)

    def _flush_push_batch(self, client_id: bytes):
        self._push_batch_scheduled.discard(client_id)
        stream_ids = self._pending_push_batches.pop(client_id, None)
        if not stream_ids or not self.running:
            return
        seen = set()
        items = []
        for stream_id in stream_ids:
            if stream_id in seen:
                continue
            seen.add(stream_id)
            meta = self._stream_push_meta.get(stream_id)
            stream_out = self.stream_output.get(stream_id)
            if meta is None or stream_out is None or not (stream_out.pending or stream_out.done):
                continue
            poll_result = stream_out.drain()
            if poll_result.has_output:
                poll_result.output = self._engine_output_gather.pop(stream_id, poll_result.output)
            elif poll_result.done:
                self._engine_output_gather.discard(stream_id)
            if poll_result.done:
                self.stream_output.pop(stream_id, None)
                self.stream_tasks.pop(stream_id, None)
                self._stream_push_meta.pop(stream_id, None)
            items.append((meta[1], poll_result))
        if items:
            self.send_multipart(client_id, {'_push_batch': items})

    async def _method_async_streaming_task(self, stream_id: int, request_id: int, client_id: int, method: Callable,
                                           args: tuple, kwargs: dict, startup_notify_kwarg: str | None = None,
                                           push_stream: bool = False):
        """Call method in a task for streaming."""

        response_sent = False
        stream_out = StreamMailbox()
        self.stream_output[stream_id] = stream_out

        def __send_resp():
            nonlocal response_sent
            if response_sent:
                return
            response_sent = True
            response = dict(success=True, request_id=request_id, result=stream_id)
            self.send_multipart(client_id, response)
            if push_stream and stream_id in self.stream_output:
                self._stream_push_meta[stream_id] = (client_id, request_id)
                if stream_out.pending or stream_out.done:
                    self._schedule_stream_push(stream_id)

        kwargs = dict(kwargs)
        if startup_notify_kwarg is not None:
            origin_notify_func = kwargs.get(startup_notify_kwarg)

            def _notify_startup():
                try:
                    if origin_notify_func is not None:
                        origin_notify_func()
                finally:
                    __send_resp()

            kwargs[startup_notify_kwarg] = _notify_startup
        else:
            __send_resp()
        try:
            generator = method(*args, **kwargs)
            gather = self._engine_output_gather
            async for result in generator:
                if stream_out.pending or stream_id in gather._output:
                    if stream_id not in gather._output:
                        gather.add(stream_id, stream_out.output)
                    gather.add(stream_id, result)
                stream_out.publish(result)
                if push_stream and response_sent:
                    self._schedule_stream_push(stream_id)
        except asyncio.CancelledError:
            stream_out.finish()
            if push_stream and response_sent:
                self._schedule_stream_push(stream_id)
            raise
        except Exception as error:
            logger.exception(f'ZMQ MP stream task failed: stream_id={stream_id}, request_id={request_id}, '
                             f'method={method.__name__}.')
            stream_out.fail(error)
            if push_stream and response_sent:
                self._schedule_stream_push(stream_id)
        else:
            stream_out.finish()
            if push_stream and response_sent:
                self._schedule_stream_push(stream_id)
        finally:
            if not response_sent:
                __send_resp()

    def _finish_stream_poll(self, client_id: bytes, request_id, stream_id: int):
        """Drain and reply to a stream poll without spawning an asyncio Task."""
        stream_out = self.stream_output.get(stream_id)
        if stream_out is None:
            poll_result = StreamPollResult(done=True)
        else:
            poll_result = stream_out.drain()
            if poll_result.has_output:
                poll_result.output = self._engine_output_gather.pop(stream_id, poll_result.output)
            elif poll_result.done:
                self._engine_output_gather.discard(stream_id)
            if poll_result.done:
                self.stream_output.pop(stream_id, None)
                self.stream_tasks.pop(stream_id, None)
        self.send_multipart(client_id, dict(success=True, request_id=request_id, result=poll_result))

    async def get_stream_output(self, stream_id: int):
        """Get streaming output."""
        stream_out = self.stream_output.get(stream_id)
        if stream_out is None:
            return StreamPollResult(done=True)
        await stream_out.event.wait()
        poll_result = stream_out.drain()
        if poll_result.has_output:
            poll_result.output = self._engine_output_gather.pop(stream_id, poll_result.output)
        elif poll_result.done:
            self._engine_output_gather.discard(stream_id)
        if poll_result.done:
            self.stream_output.pop(stream_id, None)
            self.stream_tasks.pop(stream_id, None)
        return poll_result

    def drop_stream_output(self, stream_id: int):
        """Drop an abandoned streaming call."""
        stream_out = self.stream_output.get(stream_id, None)
        task = self.stream_tasks.pop(stream_id, None)
        if task is not None and task.done():
            try:
                exc = task.exception()
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception(f'ZMQ MP abandoned stream task state check failed: stream_id={stream_id}.')
            else:
                if exc is not None:
                    logger.error(
                        f'ZMQ MP abandoned stream task finished with exception: stream_id={stream_id}.',
                        exc_info=(type(exc), exc, exc.__traceback__))
        elif task is not None:
            task.cancel()
        if stream_out is not None:
            stream_out.finish()
        self.stream_output.pop(stream_id, None)
        self._stream_push_meta.pop(stream_id, None)
        self._engine_output_gather.discard(stream_id)

    async def call_method_async(self, client_id, method: Callable, request: dict):
        """Call method async."""
        request_id = request.get('request_id')
        method_name = request.get('method')
        args = request.get('args', [])
        kwargs = request.get('kwargs', {})
        startup_notify_kwarg = request.get('streaming_startup_notify_kwarg', None)
        event_loop = asyncio.get_event_loop()
        name = f'{method_name}_{client_id}'
        if request.get('streaming', False):
            # if method is a streaming method, use a different task
            stream_id = self._get_next_stream_id()
            push_stream = bool(request.get('push_stream', False))
            task = event_loop.create_task(self._method_async_streaming_task(stream_id, request_id, client_id, method,
                                                                            args, kwargs, startup_notify_kwarg,
                                                                            push_stream=push_stream),
                                          name=name)
            self.tasks.add(task)
            self.stream_tasks[stream_id] = task

            def _discard_stream_task(done_task, stream_id=stream_id):
                self.tasks.discard(done_task)
                self.stream_tasks.pop(stream_id, None)

            task.add_done_callback(_discard_stream_task)
        else:
            task = event_loop.create_task(self._method_async_task(client_id, request_id, method, args, kwargs),
                                          name=name)
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)

    async def call_and_response(self, multipart=None):
        """Call method."""
        # receive message: [client_id, empty, request_data]
        client_id, request_data = multipart if multipart is not None else self.socket.recv_multipart()
        request = pickle.loads(request_data)

        method_name = request.get('method')
        logger.debug(f'call method: {method_name}')
        if method_name == '_asyncrpcserver_get_stream_output':
            request_id = request.get('request_id')
            stream_id = request['args'][0]
            stream_out = self.stream_output.get(stream_id)
            if stream_out is None or stream_out.pending or stream_out.done:
                self._finish_stream_poll(client_id, request_id, stream_id)
                return
            if stream_out._waiter is None:
                stream_out._waiter = lambda cid=client_id, rid=request_id, sid=stream_id: self._finish_stream_poll(
                    cid, rid, sid)
                return
        if method_name not in self.methods:
            request_id = request.get('request_id')
            response = dict(success=False, request_id=request_id, error=f'Method {method_name} not found')
            self.send_multipart(client_id, response)
        else:
            method_type, method = self.methods[method_name]
            if method_type in ('async', 'async_streaming'):
                await self.call_method_async(client_id, method, request)
            else:
                self.call_method_default(client_id, method, request)

    async def run(self):
        logger.info('Starting AsyncRPCServer...')
        self.running = True
        poller = zmq.asyncio.Poller()
        poller.register(self.socket, zmq.POLLIN)

        self.register_method('_asyncrpcserver_get_stream_output', self.get_stream_output)
        self.register_method('_asyncrpcserver_drop_stream_output', self.drop_stream_output)
        try:
            while self.running:
                events = await poller.poll(timeout=10)
                if not self.running:
                    break
                if self.socket in dict(events):
                    for _ in range(64):
                        try:
                            multipart = self.socket.recv_multipart(zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        await self.call_and_response(multipart)

        except zmq.ZMQError:
            logger.exception('ZMQRPCServer error')
        except Exception:
            logger.exception('AsyncRPCServer error')
        finally:
            logger.info('Stopping AsyncRPCServer...')
            self.socket.close()
            self.context.term()
            self.running = False

    def stop(self):
        self.running = False
        for task in self.tasks:
            task.cancel()


class _PushStreamState:
    """Per-stream client push queue and single-waiter future."""

    __slots__ = ('queue', 'waiter', 'error')

    def __init__(self):
        self.queue = deque()
        self.waiter: asyncio.Future | None = None
        self.error: BaseException | None = None

    def push(self, poll_result: StreamPollResult):
        self.queue.append(poll_result)
        waiter = self.waiter
        if waiter is not None and not waiter.done():
            self.waiter = None
            waiter.set_result(None)

    def fail(self, exc: BaseException):
        if self.error is None:
            self.error = exc
        waiter = self.waiter
        if waiter is not None and not waiter.done():
            self.waiter = None
            waiter.set_exception(exc)


class AsyncRPCClient:

    def __init__(self,
                 port: int = 5555,
                 server_alive_callback: Callable[[], bool] | None = None,
                 server_sentinel: int | None = None,
                 server_dead_callback: Callable[[], None] | None = None):
        logger.info(f'Connecting to AsyncRPCServer on port {port}...')
        address = f'tcp://localhost:{port}'

        socket_type = zmq.DEALER

        # sync socket
        self.sync_ctx = zmq.Context()
        self.sync_socket = self.sync_ctx.socket(socket_type)
        self.sync_socket.connect(address)
        self.sync_poller = zmq.Poller()
        self.sync_poller.register(self.sync_socket, zmq.POLLIN)

        # async socket
        self.async_ctx = Context.instance()
        self.async_socket = self.async_ctx.socket(socket_type)
        self.async_socket.connect(address)

        self.pending = {}
        self._push_streams: dict[Any, _PushStreamState] = {}
        self._server_liveness = _RPCServerLiveness(
            self.pending,
            server_alive_callback=server_alive_callback,
            server_sentinel=server_sentinel,
            server_dead_callback=server_dead_callback,
            push_streams=self._push_streams,
        )
        self._listen_task = None
        self.running = False
        self._next_request_id = 0

    def _mark_server_dead(self, message: str | None = None, *, log: bool = True):
        """Mark backend dead and fail waiters."""
        self._server_liveness.mark_dead(message, log=log)

    def _check_server_alive(self):
        """Raise if the backend is already known to be dead."""
        self._server_liveness.check_alive()

    def _register_server_sentinel(self):
        """Register backend process sentinel on the current asyncio loop."""
        self._server_liveness.register_sentinel()

    def _set_reply_default(self, request_id: int, reply: dict):
        """Default reply handler for sync socket."""
        logger.debug(f'recv reply request_id: {request_id}')
        future: asyncio.Future | None = self.pending.pop(request_id, None)
        if future is None:
            logger.debug(f'reply request_id {request_id} has no pending future.')
            return
        if future.done():
            logger.debug(f'reply request_id {request_id} future is already done.')
            return
        try:
            if reply['success']:
                future.set_result(reply['result'])
            else:
                future.set_exception(Exception(reply['error']))
        except Exception as e:
            logger.exception(f'ZMQ MP set reply future failed: request_id={request_id}, error={e}.')

    def _set_reply(self, reply: dict):
        push_batch = reply.get('_push_batch')
        if push_batch is not None:
            push_streams = getattr(self, '_push_streams', None)
            if push_streams:
                for request_id, poll_result in push_batch:
                    state = push_streams.get(request_id)
                    if state is not None:
                        state.push(poll_result)
            return
        request_id = reply['request_id']
        self._set_reply_default(request_id, reply)

    def _poll_recv(self, timeout: float = 3):
        """Poll and receive message."""
        # socket.recv would block the process, use poll to avoid hanging
        while True:
            self._check_server_alive()
            sockets = dict(self.sync_poller.poll(timeout=timeout * 1000))
            if self.sync_socket in sockets:
                return self.sync_socket.recv()
            self._check_server_alive()

    def _try_start_listen(self):
        """Try to start listening on async socket."""
        self._register_server_sentinel()
        if self._listen_task is None or self._listen_task.done():
            logger.debug('Starting async listen task...')
            self._listen_task = asyncio.create_task(self.listen(), name='AsyncRPCClient.listen')
            self._listen_task.add_done_callback(_task_callback)

    def call(self, method, *args, **kwargs):
        self._check_server_alive()
        request_id = str(uuid4())
        logger.debug(f'call method: {method}, request_id: {request_id}')
        data = pickle.dumps(dict(request_id=request_id, method=method, args=args, kwargs=kwargs))
        self.sync_socket.send(data)
        self._check_server_alive()

        reply = self._poll_recv()
        reply = pickle.loads(reply)
        while reply.get('request_id') != request_id:
            self._set_reply(reply)
            reply = self._poll_recv()
            reply = pickle.loads(reply)

        logger.debug(f'recv reply request_id: {request_id}')
        if reply['success']:
            return reply['result']
        else:
            raise Exception(reply['error'])

    async def _async_call_impl(self, method, streaming, *args, _streaming_startup_notify_kwarg: str | None = None,
                               _request_id: Any = None, _push_stream: bool = False, **kwargs):
        self._try_start_listen()
        self._check_server_alive()
        if _request_id is None:
            next_id = getattr(self, '_next_request_id', 0) + 1
            self._next_request_id = next_id
            request_id = next_id
        else:
            request_id = _request_id
        future = asyncio.Future()
        self.pending[request_id] = future
        shared_fds = []

        def finish_request(done):
            _release_shared_fds(shared_fds)
            # A cancelled caller may leave its RPC awaiting handoff or death.
            if not done.cancelled():
                done.exception()

        def finish_send(sent):
            if sent.cancelled():
                self.pending.pop(request_id, None)
                future.cancel()
            elif (error := sent.exception()) is not None:
                self.pending.pop(request_id, None)
                if not future.done():
                    future.set_exception(error)

        logger.debug(f'call method: {method}, request_id: {request_id}')
        try:
            payload = dict(
                request_id=request_id,
                method=method,
                args=args,
                kwargs=kwargs,
                streaming=streaming,
                streaming_startup_notify_kwarg=_streaming_startup_notify_kwarg,
                push_stream=_push_stream,
            )
            if not streaming and not kwargs and len(args) == 1 and type(args[0]) is int:
                future.add_done_callback(_discard_future_exception)
                data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
            else:
                future.add_done_callback(finish_request)
                data = _RequestPickler.dumps(payload, shared_fds)
                # The socket payload has been built; do not also keep original tensor refs in kwargs.
                kwargs.pop('multimodal', None)
            send = self.async_socket.send(data)
            send.add_done_callback(finish_send)
            # Cancellation must not invalidate handles queued for the server.
            await asyncio.shield(send)
            del data
            self._check_server_alive()
            return await asyncio.shield(future)
        except Exception:
            self.pending.pop(request_id, None)
            future.cancel()
            _release_shared_fds(shared_fds)
            raise

    async def async_call(self, method, *args, **kwargs):
        """Async call."""
        return await self._async_call_impl(method, False, *args, **kwargs)

    async def async_stream_call(self,
                                method,
                                sess_event: asyncio.Event,
                                *args,
                                streaming_startup_notify_kwarg: str | None = None,
                                **kwargs):
        """Streaming call."""
        next_id = getattr(self, '_next_request_id', 0) + 1
        self._next_request_id = next_id
        request_id = next_id
        push_streams = getattr(self, '_push_streams', None)
        if push_streams is None:
            push_streams = {}
            self._push_streams = push_streams
        push_state = _PushStreamState()
        push_streams[request_id] = push_state
        stream_task = asyncio.create_task(
            self._async_call_impl(
                method,
                True,
                *args,
                _streaming_startup_notify_kwarg=streaming_startup_notify_kwarg,
                _request_id=request_id,
                _push_stream=True,
                **kwargs,
            ))
        # The startup task captured kwargs; avoid retaining tensors in this streaming wrapper.
        kwargs.pop('multimodal', None)
        stream_id = None
        stopped = False

        def _mark_init_done(task: asyncio.Task):
            sess_event.set()
            if task.cancelled():
                return
            try:
                exc = task.exception()
            except Exception:
                logger.exception(f'ZMQ MP stream startup task exception check failed: method={method}.')
                return
            if exc is not None:
                logger.error(f'ZMQ MP stream startup failed before init: method={method}.',
                             exc_info=(type(exc), exc, exc.__traceback__))

        def _drop_abandoned_stream(task: asyncio.Task):

            async def _drop_stream():
                try:
                    _stream_id = await task
                except asyncio.CancelledError:
                    return
                except Exception:
                    logger.exception(f'ZMQ MP stream startup task failed before abandoned drop: method={method}.')
                    return

                try:
                    await self.async_call('_asyncrpcserver_drop_stream_output', _stream_id)
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.exception(f'ZMQ MP abandoned stream drop failed: stream_id={_stream_id}, method={method}.')

            asyncio.create_task(_drop_stream(), name='AsyncRPCClient.drop_stream_output')

        stream_task.add_done_callback(_mark_init_done)
        try:
            stream_id = await asyncio.shield(stream_task)
            loop = asyncio.get_running_loop()
            queue = push_state.queue
            while not stopped:
                while not queue:
                    if push_state.error is not None:
                        raise push_state.error
                    self._check_server_alive()
                    waiter = loop.create_future()
                    push_state.waiter = waiter
                    try:
                        await waiter
                    finally:
                        if push_state.waiter is waiter:
                            push_state.waiter = None
                while queue:
                    poll_result = queue.popleft()
                    stopped = poll_result.done
                    for output in iter_stream_poll_outputs(poll_result, method):
                        yield output
                    if stopped:
                        break
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(f'ZMQ MP stream call failed: method={method}, stream_id={stream_id}.')
            raise
        finally:
            push_streams.pop(request_id, None)
            if not stopped:
                _drop_abandoned_stream(stream_task)

    async def listen(self):
        self._listen_task = asyncio.current_task()
        self.running = True
        try:
            while self.running:
                reply = await self.async_socket.recv()
                self._set_reply(pickle.loads(reply))
                for _ in range(64):
                    try:
                        reply = await self.async_socket.recv(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    self._set_reply(pickle.loads(reply))
        except zmq.ZMQError:
            if self.running:
                logger.exception('AsyncRPCClient listen error')
        finally:
            self.running = False
            self._mark_server_dead('ZMQ RPC connection closed.', log=False)
            self.close_sockets()

    def stop(self):
        """Stop the client."""
        self.running = False
        self._mark_server_dead('ZMQ RPC client stopped.', log=False)
        if self._listen_task is not None:
            self._listen_task.cancel()
        self.close_sockets()

    def close_sockets(self):
        """Close sockets."""
        self.async_socket.close()
        self.sync_socket.close()
        self.async_ctx.term()
        self.sync_ctx.term()
