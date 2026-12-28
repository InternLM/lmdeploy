# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import inspect
import pickle
from collections import deque
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass, field
from io import BytesIO
from itertools import count
from multiprocessing import resource_sharer
from multiprocessing.reduction import ForkingPickler
from typing import Any

import torch
import torch.multiprocessing  # Registers PyTorch's shared-storage reducers.
import zmq
import zmq.asyncio
from zmq.asyncio import Context

from lmdeploy.messages import EngineOutput
from lmdeploy.utils import get_logger

from .base_worker import EngineOutputGather, StreamError, StreamMailbox, StreamPollResult, iter_stream_poll_outputs

logger = get_logger('lmdeploy')


class _SharedTensorPickler(ForkingPickler):
    """Record the FD handoffs created by PyTorch's tensor reducers."""

    def __init__(self, buffer, shared_fds):
        super().__init__(buffer, pickle.HIGHEST_PROTOCOL)
        self.shared_fds = shared_fds

    def reducer_override(self, obj):
        """Serialize shared CPU tensors via file descriptors when possible."""
        if isinstance(obj, resource_sharer.DupFd):
            self.shared_fds.append(obj._id[1])
        return NotImplemented


def _release_shared_fds(shared_fds):
    # Multiprocessing has no unregister API. Only remove this request's
    # unclaimed entries; the sharer thread owns entries it has already popped.
    """Close temporary shared-memory file descriptors collected during
    pickling."""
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
        super().__init__(buffer, pickle.HIGHEST_PROTOCOL)
        self.shared_fds = shared_fds

    def reducer_override(self, obj):
        """Apply shared-tensor reduction overrides while serializing RPC
        requests."""
        if (isinstance(obj, torch.Tensor) and obj.device.type == 'cpu' and obj.is_shared()
                and torch.multiprocessing.get_sharing_strategy() == 'file_descriptor'):
            buffer = BytesIO()
            _SharedTensorPickler(buffer, self.shared_fds).dump(obj)
            return pickle.loads, (buffer.getvalue(),)
        return NotImplemented

    @classmethod
    def dumps(cls, obj, shared_fds) -> bytes:
        """Serialize an RPC payload to bytes while tracking attached shared
        fds."""
        buffer = BytesIO()
        cls(buffer, shared_fds).dump(obj)
        return buffer.getvalue()


class RPCServerDeadError(RuntimeError):
    """Raised when the ZMQ MP backend process is not alive."""


def _serialize_frame(data: dict) -> bytes:
    """Serialize a ZMQ RPC message dictionary using the highest pickle
    protocol."""
    return pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)


def _serialization_error(request_id: int, exc: BaseException) -> StreamError:
    # Log only the sanitized strings. Even formatting the original traceback
    # can invoke user-defined exception methods.
    """Wrap a frame serialization exception into a StreamError response."""
    error = StreamError.from_exception(exc)
    logger.error('ZMQ reply serialization failed for request %s: %s: %s', request_id, error.type_name, error.message)
    return error


def _method_label(method: Callable, method_name: str | None = None) -> str:
    """Return a readable display label for an RPC method callable."""
    try:
        return method_name or getattr(method, '__name__', None) or repr(method)
    except BaseException:
        return '<unknown callable>'


def _log_method_error(method: Callable, method_name: str | None, request_id: int, err: StreamError,
                      stream_id: int | None = None):
    """Log after committing the failure.

    Traceback formatting can itself raise.
    """
    label = _method_label(method, method_name)
    try:
        logger.exception('ZMQ MP RPC failed: method=%s, request_id=%s, stream_id=%s.', label, request_id, stream_id)
    except BaseException:
        logger.error('ZMQ MP RPC failed: method=%s, request_id=%s, stream_id=%s, %s: %s',
                     label, request_id, stream_id, err.type_name, err.message)


_BACKLOG_FATAL_FRAME = _serialize_frame({'_client_fatal': 'ZMQ RPC send backlog limit exceeded'})
_DEFAULT_MAX_COALESCED_TOKENS = 131072


@dataclass
class _BufferedTokens:
    """Count token IDs and logprob rows across all undelivered engine
    outputs."""

    ids: int = 0
    rows: int = 0

    def reserve(self, output: EngineOutput, limit: int) -> bool:
        # Scoring requests can carry logprob rows without any output IDs.
        """Reserve token buffer budget for a streamed EngineOutput within the
        limit."""
        ids = self.ids + len(output.token_ids or ())
        rows = self.rows + len(output.logprobs or ())
        # A single prompt-scoring result can exceed the coalescing budget.
        # Count it in full so a second output cannot grow the backlog further.
        if (self.ids or self.rows) and (ids > limit or rows > limit):
            return False
        self.ids, self.rows = ids, rows
        return True

    def release(self, output: EngineOutput):
        """Release previously reserved token buffer budget after consuming an
        output."""
        self.ids -= len(output.token_ids or ())
        self.rows -= len(output.logprobs or ())


class _PushStreamBuffer:
    """Single-consumer buffer.

    The shared listener must never wait for space.
    """

    def __init__(self, max_size: int, max_coalesced_tokens: int = _DEFAULT_MAX_COALESCED_TOKENS):
        self._items: deque[StreamPollResult] = deque()
        self._max_size = max_size
        self._max_coalesced_tokens = max_coalesced_tokens
        self._tokens = _BufferedTokens()
        self._ready = asyncio.Event()
        self._error: Exception | None = None

    def qsize(self) -> int:
        """Return the number of queued push-stream poll results."""
        return len(self._items)

    def put_nowait(self, result: StreamPollResult):
        """Enqueue a push-stream poll result and wake any waiting consumer."""
        tail = self._items[-1] if self._items else None
        if tail is not None and not result.has_output and result.done:
            # A separate terminal frame consumes no extra slot, even at capacity.
            tail.done = True
            tail.error = result.error
            return
        engine_output = isinstance(result.output, EngineOutput)
        merge = engine_output and tail is not None and isinstance(tail.output, EngineOutput)
        if not merge and len(self._items) >= self._max_size:
            raise BufferError(f'Push stream exceeded {self._max_size} buffered items')
        if engine_output:
            if not self._tokens.reserve(result.output, self._max_coalesced_tokens):
                self._items.clear()
                self._tokens = _BufferedTokens()
                raise BufferError('ZMQ push stream buffer limit exceeded')
            if merge:
                result.output = EngineOutputGather.merge(tail.output, result.output)
                self._items[-1] = result
                return
        self._items.append(result)
        self._ready.set()

    def fail(self, error: Exception):
        """Record a terminal stream error and wake any waiting consumer."""
        if isinstance(error, RPCServerDeadError):
            self._items.clear()
            self._tokens = _BufferedTokens()
        self._error = error
        self._ready.set()

    async def get(self) -> StreamPollResult:
        """Await and return the next queued push-stream poll result."""
        while not self._items:
            if self._error is not None:
                raise self._error
            self._ready.clear()
            await self._ready.wait()
        result = self._items.popleft()
        if isinstance(result.output, EngineOutput):
            self._tokens.release(result.output)
        return result


class _RPCServerLiveness:
    """Track ZMQ MP backend process death."""

    def __init__(self,
                 pending: dict,
                 server_alive_callback: Callable[[], bool] | None = None,
                 server_sentinel: int | None = None,
                 server_dead_callback: Callable[[], None] | None = None,
                 push_streams: dict[int, _PushStreamBuffer] | None = None,
                 shutdown_transport: Callable[[], None] | None = None):
        self.push_streams = push_streams
        self.shutdown_transport = shutdown_transport
        self._probe_timer = None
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
        if self._probe_timer is not None:
            self._probe_timer.cancel()
            self._probe_timer = None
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
            for buffer in self.push_streams.values():
                buffer.fail(self.new_dead_error())
            self.push_streams.clear()
        if first_dead and self.shutdown_transport is not None:
            self.shutdown_transport()

    def check_alive(self):
        """Raise if the backend is already known to be dead."""
        if self.dead_msg is not None:
            raise self.new_dead_error()
        if self.server_alive_callback is not None and not self.server_alive_callback():
            self.mark_dead()
            raise self.new_dead_error()

    def start_probe(self):
        """Fallback when the loop cannot watch a process sentinel."""
        if self.server_alive_callback is None or self.sentinel_loop is not None or self._probe_timer is not None:
            return

        def probe():
            self._probe_timer = None
            try:
                self.check_alive()
            except RPCServerDeadError:
                return
            self.start_probe()

        self._probe_timer = asyncio.get_running_loop().call_later(0.1, probe)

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


@dataclass(kw_only=True)
class _ServerStream(StreamMailbox):
    """Server-side stream mailbox tracking push mode and client ownership."""
    owner: tuple[bytes, int]
    push: bool
    response_sent: bool = False
    # Only needed for bursts of non-coalescible values.
    buffered: deque | None = None
    tokens: _BufferedTokens = field(default_factory=_BufferedTokens)


class AsyncRPCServer:
    """Asynchronous ZMQ ROUTER server handling unary and streaming engine
    RPCs."""
    _MAX_PENDING_SEND_FRAMES = 1024
    _MAX_PENDING_SEND_BYTES = 64 * 1024 * 1024
    _MAX_STREAM_BUFFERED_ITEMS = 1024
    _MAX_COALESCED_TOKENS = _DEFAULT_MAX_COALESCED_TOKENS

    def __init__(self):
        # Warning: DO NOT allow visit rpc server from external network
        # unauthorized access may lead to code execution vulnerability
        address = 'tcp://localhost'
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.ROUTER)
        self.socket.setsockopt(zmq.ROUTER_MANDATORY, 1)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.port = self.socket.bind_to_random_port(address)
        self.methods: dict[str, Callable] = {}
        self.running = False

        # streaming
        self.stream_output = dict()
        self.stream_tasks = dict()
        self._stream_idx = 0
        self._engine_output_gather = EngineOutputGather()
        self._stream_push_meta: dict[int, tuple[bytes, int]] = {}
        self._pending_push_batches: dict[bytes, dict[int, None]] = {}
        self._push_batch_scheduled: set[bytes] = set()

        self._pending_sends: dict[bytes, deque[bytes]] = {}
        self._pending_send_bytes: dict[bytes, int] = {}
        self._overflowed_clients: set[bytes] = set()
        self.tasks = set()

    def get_port(self):
        """Return the bound TCP or IPC endpoint port of this RPC server."""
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

    def send_multipart(self, client_id: bytes, data: dict):
        """Keep a slow ROUTER peer from blocking all other streams."""
        if client_id in self._overflowed_clients:
            return
        try:
            frame = _serialize_frame(data)
        except Exception as exc:
            if '_push_batch' in data:
                self._send_repaired_batch(client_id, data['_push_batch'])
                return
            request_id = data['request_id']
            error = _serialization_error(request_id, exc)
            frame = _serialize_frame(dict(success=False, request_id=request_id,
                                          error=f'{error.type_name}: {error.message}'))
        self._enqueue_send(client_id, frame)

    def _send_repaired_batch(self, client_id: bytes, items: list):
        """Isolate broken reducers without losing sibling streams or earlier
        valid outputs."""
        failed = set()
        safe_items = []
        frames = []
        for request_id, result in items:
            if request_id in failed:
                continue
            try:
                frame = _serialize_frame({'_push_batch': [(request_id, result)]})
            except Exception as exc:
                failed.add(request_id)
                result = StreamPollResult(done=True, error=_serialization_error(request_id, exc))
                frame = _serialize_frame({'_push_batch': [(request_id, result)]})
            safe_items.append((request_id, result))
            frames.append(frame)
        for stream_id, (owner, request_id) in list(self._stream_push_meta.items()):
            if owner == client_id and request_id in failed:
                self.drop_stream_output(stream_id)
        try:
            frame = _serialize_frame({'_push_batch': safe_items})
        except Exception:
            # A reducer can fail only when objects share a pickle memo, or
            # on a subsequent attempt. The isolated frames are already safe.
            for frame in frames:
                self._enqueue_send(client_id, frame)
        else:
            self._enqueue_send(client_id, frame)

    def _enqueue_send(self, client_id: bytes, frame: bytes):
        """Queue an outbound response frame for a client within pending send
        limits."""
        if client_id in self._overflowed_clients:
            return
        pending = self._pending_sends.get(client_id)
        if pending is None and self._try_send(client_id, frame):
            return
        size = self._pending_send_bytes.get(client_id, 0) + len(frame)
        count = len(pending) if pending is not None else 0
        if count >= self._MAX_PENDING_SEND_FRAMES or size > self._MAX_PENDING_SEND_BYTES:
            logger.warning(f'Dropping slow ZMQ client {client_id!r}: send backlog would reach '
                           f'{count + 1} frames, {size} bytes.')
            self._drop_client(client_id)
            self._overflowed_clients.add(client_id)
            # Preserve the existing retry timer, or start one if the first
            # blocked frame alone exceeded the byte limit.
            self._pending_sends[client_id] = deque([_BACKLOG_FATAL_FRAME])
            self._pending_send_bytes[client_id] = len(_BACKLOG_FATAL_FRAME)
            if pending is None:
                asyncio.get_running_loop().call_later(0.001, self._retry_send, client_id)
            return
        if pending is None:
            pending = self._pending_sends[client_id] = deque()
            asyncio.get_running_loop().call_later(0.001, self._retry_send, client_id)
        pending.append(frame)
        self._pending_send_bytes[client_id] = size

    def _try_send(self, client_id: bytes, frame: bytes) -> bool:
        """Attempt a non-blocking multipart send to a client socket."""
        try:
            self.socket.send_multipart([client_id, frame], zmq.NOBLOCK)
        except zmq.Again:
            return False
        except zmq.ZMQError as error:
            if error.errno == zmq.EHOSTUNREACH:
                self._drop_client(client_id)
            else:
                logger.error(f'Failed to send message to client[{client_id}]: {error}')
        return True

    def _retry_send(self, client_id: bytes):
        """Flush queued outbound frames for a client when the socket becomes
        writable."""
        if not self.running:
            self._pending_sends.pop(client_id, None)
            self._pending_send_bytes.pop(client_id, None)
            return
        pending = self._pending_sends.get(client_id)
        if pending is None:
            return
        while pending:
            if not self._try_send(client_id, pending[0]):
                asyncio.get_running_loop().call_later(0.001, self._retry_send, client_id)
                return
            if client_id not in self._pending_sends:
                return  # _try_send dropped an unreachable peer.
            self._pending_send_bytes[client_id] -= len(pending.popleft())
        self._pending_sends.pop(client_id, None)
        self._pending_send_bytes.pop(client_id, None)
        if client_id in self._pending_push_batches:
            self._flush_push_batch(client_id)

    def _send_method_error(self, client_id: bytes, request_id: int, method: Callable,
                           method_name: str | None, error: Exception):
        """Send an error reply frame back to the client for a failed RPC
        method."""
        err = StreamError.from_exception(error)
        self.send_multipart(client_id, dict(success=False, request_id=request_id,
                                            error=f'{err.type_name}: {err.message}'))
        _log_method_error(method, method_name, request_id, err)

    def call_method_default(self, client_id, method: Callable, request: dict):
        """Dispatch a non-streaming RPC request and send its return value or
        error."""
        request_id = request.get('request_id')
        args = request.get('args', [])
        kwargs = request.get('kwargs', {})
        try:
            result = method(*args, **kwargs)
        except Exception as error:
            self._send_method_error(client_id, request_id, method, request.get('method'), error)
        else:
            self.send_multipart(client_id, dict(success=True, request_id=request_id, result=result))

    async def _method_async_task(self, client_id, request_id, method: Callable, args: tuple, kwargs: dict,
                                 method_name: str | None = None):
        """Call method in a task."""
        try:
            result = await method(*args, **kwargs)
        except Exception as error:
            self._send_method_error(client_id, request_id, method, method_name, error)
        else:
            self.send_multipart(client_id, dict(success=True, request_id=request_id, result=result))

    def _schedule_stream_push(self, stream_id: int):
        """Schedule a batched push flush for the client owning the given
        stream."""
        meta = self._stream_push_meta.get(stream_id)
        if meta is None:
            return
        client_id = meta[0]
        # Ordered set: a burst from one stream needs just one drain.
        self._pending_push_batches.setdefault(client_id, {})[stream_id] = None
        if client_id not in self._pending_sends and client_id not in self._push_batch_scheduled:
            self._push_batch_scheduled.add(client_id)
            asyncio.get_running_loop().call_soon(self._flush_push_batch, client_id)

    def _flush_push_batch(self, client_id: bytes):
        """Drain pending stream outputs for a client and send them as a single
        batch."""
        self._push_batch_scheduled.discard(client_id)
        if client_id in self._pending_sends:
            # Leave the mailboxes live for coalescing until the retry succeeds.
            return
        stream_ids = self._pending_push_batches.pop(client_id, None)
        if not stream_ids or not self.running:
            return
        items = []
        for stream_id in stream_ids:
            meta = self._stream_push_meta.get(stream_id)
            stream = self.stream_output.get(stream_id)
            if meta is None or stream is None or not (stream.pending or stream.done):
                continue
            while isinstance(stream, _ServerStream) and stream.buffered:
                items.append((meta[1], self._drain_stream(stream_id)))
            result = self._drain_stream(stream_id)
            if result.done:
                self._stream_push_meta.pop(stream_id, None)
            items.append((meta[1], result))
        if items:
            self.send_multipart(client_id, {'_push_batch': items})

    def _publish_stream_output(self, stream_id: int, stream: _ServerStream, result: Any):
        """Publish a newly produced output item into a stream mailbox and
        trigger push."""
        gather = self._engine_output_gather
        engine_output = isinstance(result, EngineOutput)
        if stream.pending and not (engine_output and isinstance(stream.output, EngineOutput)):
            # Generic values have no merge semantics. Retain their order,
            # including a preceding group of incremental engine outputs.
            if stream.buffered is None:
                stream.buffered = deque()
            if len(stream.buffered) >= self._MAX_STREAM_BUFFERED_ITEMS:
                raise BufferError(f'Stream {stream_id} exceeded {self._MAX_STREAM_BUFFERED_ITEMS} buffered items')
            stream.buffered.append(gather.pop(stream_id, stream.output))
        if engine_output:
            if not stream.tokens.reserve(result, self._MAX_COALESCED_TOKENS):
                # Retain only the terminal error while delivery is blocked.
                gather.discard(stream_id)
                stream.buffered = None
                stream.output = None
                stream.pending = False
                stream.tokens = _BufferedTokens()
                raise BufferError('ZMQ stream buffer limit exceeded')
            # Snapshot before resuming a producer that may reuse its output.
            # The gather owns the incremental lists, pop writes to our copy.
            result = copy(result)
            if result.logprobs:
                result.logprobs = [copy(row) for row in result.logprobs]
            gather.add(stream_id, result)
        stream.publish(result)

    def _send_stream_start(self, stream_id: int, stream: _ServerStream):
        """Send the initial stream handshake reply acknowledging stream
        creation."""
        if stream.response_sent or stream_id not in self.stream_output:
            return
        stream.response_sent = True
        client_id, request_id = stream.owner
        if stream.push:
            self._stream_push_meta[stream_id] = stream.owner
            if stream.pending or stream.done:
                self._schedule_stream_push(stream_id)
        self.send_multipart(client_id, dict(success=True, request_id=request_id, result=stream_id))

    async def _method_async_streaming_task(self, stream_id: int, method: Callable, args: tuple, kwargs: dict,
                                           startup_notify_kwarg: str | None, method_name: str | None = None):
        """Call method in a task for streaming."""
        stream = self.stream_output[stream_id]
        request_id = stream.owner[1]
        if startup_notify_kwarg is not None:
            origin_notify_func = kwargs.get(startup_notify_kwarg)

            def _notify_startup():
                try:
                    if origin_notify_func is not None:
                        origin_notify_func()
                finally:
                    self._send_stream_start(stream_id, stream)

            kwargs[startup_notify_kwarg] = _notify_startup
        else:
            self._send_stream_start(stream_id, stream)
        try:
            async for result in method(*args, **kwargs):
                if stream.done:
                    break
                self._publish_stream_output(stream_id, stream, result)
                if stream.push:
                    self._schedule_stream_push(stream_id)
        except asyncio.CancelledError:
            stream.finish()
            raise
        except Exception as error:
            err = StreamError.from_exception(error)
            stream.fail(err)
            _log_method_error(method, method_name, request_id, err, stream_id)
        else:
            stream.finish()
        finally:
            if not stream.response_sent:
                self._send_stream_start(stream_id, stream)
            elif stream.push:
                self._schedule_stream_push(stream_id)

    def _drain_stream(self, stream_id: int):
        """Take one ordered snapshot for either transport mode."""
        stream = self.stream_output.get(stream_id)
        if stream is None:
            return StreamPollResult(done=True)
        if isinstance(stream, _ServerStream) and stream.buffered:
            poll_result = StreamPollResult(output=stream.buffered.popleft(), has_output=True)
        else:
            poll_result = stream.drain()
            if poll_result.has_output:
                poll_result.output = self._engine_output_gather.pop(stream_id, poll_result.output)
        if isinstance(stream, _ServerStream) and isinstance(poll_result.output, EngineOutput):
            stream.tokens.release(poll_result.output)
        if poll_result.done:
            self.stream_output.pop(stream_id, None)
            self.stream_tasks.pop(stream_id, None)
        return poll_result

    def _finish_stream_poll(self, client_id: bytes, request_id: int, stream_id: int):
        """Complete a legacy pull-mode stream poll request and send available
        output."""
        result = self._drain_stream(stream_id)
        try:
            frame = _serialize_frame(dict(success=True, request_id=request_id, result=result))
        except Exception as exc:
            error = _serialization_error(request_id, exc)
            self.drop_stream_output(stream_id)
            result = StreamPollResult(done=True, error=error)
            frame = _serialize_frame(dict(success=True, request_id=request_id, result=result))
        self._enqueue_send(client_id, frame)

    async def get_stream_output(self, stream_id: int):
        """Get streaming output."""
        stream = self.stream_output.get(stream_id)
        if stream is not None:
            await stream.event.wait()
        return self._drain_stream(stream_id)

    def drop_stream_output(self, stream_id: int):
        """Drop an abandoned streaming call."""
        stream_out = self.stream_output.pop(stream_id, None)
        meta = self._stream_push_meta.pop(stream_id, None)
        if meta is not None:
            batch = self._pending_push_batches.get(meta[0])
            if batch is not None:
                batch.pop(stream_id, None)
                if not batch:
                    self._pending_push_batches.pop(meta[0], None)
        if isinstance(stream_out, _ServerStream) and not stream_out.response_sent and self.running:
            # Release the shielded startup RPC, even if the task never ran.
            client_id, request_id = stream_out.owner
            self.send_multipart(client_id, dict(success=True, request_id=request_id, result=stream_id))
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
        self._engine_output_gather.discard(stream_id)

    def _drop_client(self, client_id: bytes):
        """Clean up pending sends, streams, and state for a disconnected
        client."""
        self._overflowed_clients.discard(client_id)
        self._pending_sends.pop(client_id, None)
        self._pending_send_bytes.pop(client_id, None)
        for stream_id, stream in list(self.stream_output.items()):
            if stream.owner[0] == client_id:
                # There is no peer to receive a startup or poll response.
                stream.response_sent = True
                stream._waiter = None
                self.drop_stream_output(stream_id)
        self._pending_push_batches.pop(client_id, None)
        self._push_batch_scheduled.discard(client_id)

    def _check_disconnected_clients(self):
        # A ROUTER disconnect event has no routing id. Probe only clients
        # with live streams or a fatal notification awaiting disconnect.
        """Detect stale or disconnected clients and reclaim their active
        streams."""
        probe = _serialize_frame({'request_id': None})
        clients = {stream.owner[0] for stream in self.stream_output.values()}
        for client_id in clients | self._overflowed_clients:
            self._try_send(client_id, probe)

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
            stream = _ServerStream(owner=(client_id, request_id), push=request.get('push_stream', False))
            self.stream_output[stream_id] = stream
            task = event_loop.create_task(
                self._method_async_streaming_task(stream_id, method, args, kwargs, startup_notify_kwarg, method_name),
                name=name)
            self.tasks.add(task)
            self.stream_tasks[stream_id] = task

            def _discard_stream_task(done_task, stream_id=stream_id):
                self.tasks.discard(done_task)
                self.stream_tasks.pop(stream_id, None)
                if done_task.cancelled() and not stream.response_sent and stream_id in self.stream_output:
                    # Cancelled before the coroutine got its first turn.
                    stream.finish()
                    self._send_stream_start(stream_id, stream)

            task.add_done_callback(_discard_stream_task)
        else:
            task = event_loop.create_task(
                self._method_async_task(client_id, request_id, method, args, kwargs, method_name), name=name)
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)

    async def call_and_response(self, multipart=None):
        """Call method."""
        client_id, request_data = multipart if multipart is not None else self.socket.recv_multipart()
        if client_id in self._overflowed_clients:
            # One fatal notification covers all requests on this connection.
            return
        request = pickle.loads(request_data)
        method_name = request.get('method')
        logger.debug(f'call method: {method_name}')
        request_id = request.get('request_id')
        if method_name in ('_asyncrpcserver_get_stream_output', '_asyncrpcserver_drop_stream_output'):
            args = request.get('args', ())
            stream_id = args[0] if args else request.get('kwargs', {}).get('stream_id')
            stream = self.stream_output.get(stream_id)
            if isinstance(stream, _ServerStream) and stream.owner[0] != client_id:
                self.send_multipart(client_id, dict(success=False, request_id=request_id, error='Unknown stream'))
                return
            if method_name == '_asyncrpcserver_get_stream_output':
                if stream_id in self._stream_push_meta:
                    self.send_multipart(client_id, dict(success=False, request_id=request_id, error='Push stream'))
                elif stream is None or stream.pending or stream.done:
                    self._finish_stream_poll(client_id, request_id, stream_id)
                elif stream._waiter is None:
                    stream._waiter = lambda: self._finish_stream_poll(client_id, request_id, stream_id)
                else:
                    self.send_multipart(client_id, dict(success=False, request_id=request_id, error='Concurrent poll'))
                return
            if stream_id is None and len(args) == 2:
                # The consumer may leave before receiving the server's stream id.
                owner = (client_id, args[1])
                stream_id = next((sid for sid, output in self.stream_output.items() if output.owner == owner), None)
            self.drop_stream_output(stream_id)
            self.send_multipart(client_id, dict(success=True, request_id=request_id, result=None))
            return
        if method_name not in self.methods:
            response = dict(success=False, request_id=request_id, error=f'Method {method_name} not found')
            self.send_multipart(client_id, response)
        else:
            method_type, method = self.methods[method_name]
            if method_type in ('async', 'async_streaming'):
                await self.call_method_async(client_id, method, request)
            else:
                self.call_method_default(client_id, method, request)

    async def _receive_batch(self) -> bool:
        """Return whether the ROUTER may have more immediately readable
        requests."""
        for _ in range(64):
            try:
                multipart = self.socket.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                return False
            await self.call_and_response(multipart)
            if not self.running:
                return False
        return True

    @staticmethod
    def _drain_monitor(monitor) -> bool:
        """The monitor subscribes only to disconnects."""
        saw_disconnect = False
        while True:
            try:
                monitor.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                return saw_disconnect
            saw_disconnect = True

    async def run(self):
        """Run the main asynchronous ZMQ event loop serving incoming RPC
        requests."""
        logger.info('Starting AsyncRPCServer...')
        self.running = True
        poller = zmq.asyncio.Poller()
        poller.register(self.socket, zmq.POLLIN)
        monitor = self.socket.get_monitor_socket(events=zmq.EVENT_DISCONNECTED)
        poller.register(monitor, zmq.POLLIN)

        self.register_method('_asyncrpcserver_get_stream_output', self.get_stream_output)
        self.register_method('_asyncrpcserver_drop_stream_output', self.drop_stream_output)
        try:
            while self.running:
                events = dict(await poller.poll(timeout=10))
                probe_pending = False
                while self.running and events:
                    previous_stream_id = self._stream_idx
                    full_batch = self.socket in events and await self._receive_batch()
                    # A new disconnect can arrive while the ROUTER stays readable.
                    saw_disconnect = (full_batch or monitor in events) and self._drain_monitor(monitor)
                    # Its startup request may still be queued in a later batch.
                    if saw_disconnect or (probe_pending and self._stream_idx != previous_stream_id):
                        self._check_disconnected_clients()
                    if not full_batch:
                        break
                    probe_pending = probe_pending or saw_disconnect
                    await asyncio.sleep(0)
        except zmq.ZMQError:
            logger.exception('ZMQRPCServer error')
        except Exception:
            logger.exception('AsyncRPCServer error')
        finally:
            logger.info('Stopping AsyncRPCServer...')
            self.stop()
            monitor.close(0)
            self.socket.close(0)
            self.context.term()

    def stop(self):
        """Stop the RPC server loop and close all active stream mailboxes."""
        self.running = False
        for stream_id, stream in list(self.stream_output.items()):
            stream._waiter = None
            self.drop_stream_output(stream_id)
        self._pending_push_batches.clear()
        self._push_batch_scheduled.clear()
        self._pending_sends.clear()
        self._pending_send_bytes.clear()
        self._overflowed_clients.clear()
        for task in self.tasks:
            task.cancel()


class AsyncRPCClient:
    """Asynchronous ZMQ DEALER client supporting unary calls and push-stream
    RPCs."""
    _request_ids = count(1)
    _sockets_closed = True

    def __init__(self,
                 port: int = 5555,
                 server_alive_callback: Callable[[], bool] | None = None,
                 server_sentinel: int | None = None,
                 server_dead_callback: Callable[[], None] | None = None,
                 push_stream: bool = True,
                 max_push_queue_size: int = 4096,
                 max_coalesced_tokens: int = _DEFAULT_MAX_COALESCED_TOKENS):
        if max_push_queue_size < 1:
            raise ValueError('max_push_queue_size must be positive')
        if max_coalesced_tokens < 1:
            raise ValueError('max_coalesced_tokens must be positive')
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
        self._sockets_closed = False

        self.pending = {}
        self.push_stream = push_stream
        self.max_push_queue_size = max_push_queue_size
        self.max_coalesced_tokens = max_coalesced_tokens
        self._push_streams: dict[int, _PushStreamBuffer] = {}
        self._server_liveness = _RPCServerLiveness(
            self.pending,
            server_alive_callback=server_alive_callback,
            server_sentinel=server_sentinel,
            server_dead_callback=server_dead_callback,
            push_streams=self._push_streams,
            shutdown_transport=self.close_sockets,
        )
        self._listen_task = None
        self.running = False

    def _mark_server_dead(self, message: str | None = None, *, log: bool = True):
        """Mark backend dead and fail waiters."""
        self._server_liveness.mark_dead(message, log=log)
        self.close_sockets()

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
        """Resolve the pending future associated with an incoming RPC reply."""
        if '_client_fatal' in reply:
            self._mark_server_dead(reply['_client_fatal'])
            return
        if '_push_batch' in reply:
            for request_id, result in reply['_push_batch']:
                buffer = self._push_streams.get(request_id)
                if buffer is None:
                    continue
                try:
                    buffer.put_nowait(result)
                except BufferError as error:
                    buffer.fail(error.with_traceback(None))
                    self._push_streams.pop(request_id, None)
                    # The consumer can be suspended indefinitely at a yield.
                    self._schedule_stream_drop(request_id)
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
        self._server_liveness.start_probe()
        if self._listen_task is None or self._listen_task.done():
            logger.debug('Starting async listen task...')
            self._listen_task = asyncio.create_task(self.listen(), name='AsyncRPCClient.listen')
            self._listen_task.add_done_callback(_task_callback)

    def call(self, method, *args, **kwargs):
        """Execute a synchronous blocking RPC call against the server."""
        self._check_server_alive()
        request_id = next(self._request_ids)
        logger.debug(f'call method: {method}, request_id: {request_id}')
        data = pickle.dumps(dict(request_id=request_id, method=method, args=args, kwargs=kwargs),
                            protocol=pickle.HIGHEST_PROTOCOL)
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
                               _request_id: int | None = None, _push_stream: bool = False, **kwargs):
        """Send an asynchronous unary or streaming RPC request and await its
        result."""
        self._check_server_alive()
        self._try_start_listen()
        request_id = _request_id if _request_id is not None else next(self._request_ids)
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

        future.add_done_callback(finish_request)

        logger.debug(f'call method: {method}, request_id: {request_id}')
        try:
            payload = dict(request_id=request_id,
                           method=method,
                           args=args,
                           kwargs=kwargs,
                           streaming=streaming,
                           streaming_startup_notify_kwarg=_streaming_startup_notify_kwarg,
                           push_stream=_push_stream)
            if not streaming and not kwargs and len(args) == 1 and type(args[0]) is int:
                data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
            else:
                data = _RequestPickler.dumps(payload, shared_fds)
                # Do not retain tensors in this frame while waiting for the reply.
                kwargs.pop('multimodal', None)
            send = self.async_socket.send(data)
            send.add_done_callback(finish_send)
            del data
            # finish_send forwards failures. Waiting only for the reply also
            # lets backend death wake a caller blocked on a full send queue.
            return await asyncio.shield(future)
        except Exception:
            self.pending.pop(request_id, None)
            future.cancel()
            _release_shared_fds(shared_fds)
            raise

    async def async_call(self, method, *args, **kwargs):
        """Async call."""
        return await self._async_call_impl(method, False, *args, **kwargs)

    def _schedule_stream_drop(self, request_id: int, stream_id: int | None = None):
        """Notify the server to cancel and clean up a dropped client stream."""
        async def drop():
            try:
                if stream_id is None:
                    await self.async_call('_asyncrpcserver_drop_stream_output', None, request_id)
                else:
                    await self.async_call('_asyncrpcserver_drop_stream_output', stream_id)
            except RPCServerDeadError:
                pass
            except Exception:
                logger.exception(f'ZMQ MP stream drop failed: stream_id={stream_id}, request_id={request_id}.')

        asyncio.create_task(drop(), name='AsyncRPCClient.drop_stream_output')

    async def async_stream_call(self,
                                method,
                                sess_event: asyncio.Event,
                                *args,
                                streaming_startup_notify_kwarg: str | None = None,
                                push_stream: bool | None = None,
                                **kwargs):
        """Stream replies by default, or explicitly poll with
        push_stream=False."""
        if push_stream is None:
            push_stream = self.push_stream
        request_id = next(self._request_ids)
        buffer = None
        if push_stream:
            # A batch can arrive in the same listen turn as the startup reply.
            buffer = self._push_streams[request_id] = _PushStreamBuffer(self.max_push_queue_size,
                                                                        self.max_coalesced_tokens)
        stream_task = asyncio.create_task(
            self._async_call_impl(
                method,
                True,
                *args,
                _streaming_startup_notify_kwarg=streaming_startup_notify_kwarg,
                _request_id=request_id,
                _push_stream=push_stream,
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

        stream_task.add_done_callback(_mark_init_done)
        try:
            stream_id = await asyncio.shield(stream_task)
            while not stopped:
                if buffer is None:
                    poll_result = await self.async_call('_asyncrpcserver_get_stream_output', stream_id)
                else:
                    poll_result = await buffer.get()
                stopped = poll_result.done
                for output in iter_stream_poll_outputs(poll_result, method):
                    yield output
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(f'ZMQ MP stream call failed: method={method}, stream_id={stream_id}.')
            raise
        finally:
            # Overflow already unregistered this stream and scheduled its drop.
            active = buffer is None or self._push_streams.pop(request_id, None) is not None
            if active and not stopped and self._server_liveness.dead_msg is None:
                self._schedule_stream_drop(request_id, stream_id)

    async def listen(self):
        """Run the client receive loop draining replies and push-stream
        batches."""
        self._listen_task = asyncio.current_task()
        self.running = True
        try:
            while self.running:
                self._set_reply(pickle.loads(await self.async_socket.recv()))
                for _ in range(63):
                    if not self.running:
                        break
                    try:
                        reply = await self.async_socket.recv(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    self._set_reply(pickle.loads(reply))
                else:
                    # Immediate recv futures do not yield to stream consumers.
                    await asyncio.sleep(0)
        except zmq.ZMQError:
            if self.running:
                logger.exception('AsyncRPCClient listen error')
        finally:
            self._mark_server_dead('ZMQ RPC connection closed.', log=False)

    def stop(self):
        """Stop the client."""
        self._mark_server_dead('ZMQ RPC client stopped.', log=False)

    def close_sockets(self):
        """Release both transports even when listen() has never run."""
        if self._sockets_closed:
            return
        self._sockets_closed = True
        self.running = False
        task = self._listen_task
        if task is not None and not task.done() and task is not asyncio.current_task(loop=task.get_loop()):
            task.cancel()
        # The async context is shared across clients. Only the sync one is private.
        if not self.async_socket.closed:
            self.async_socket.close(0)
        if not self.sync_ctx.closed:
            self.sync_socket.close(0)
            self.sync_ctx.term()
