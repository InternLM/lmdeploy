# Copyright (c) OpenMMLab. All rights reserved.
"""Scheduler-to-worker RPC for Mooncake prefix-key lookups."""

from __future__ import annotations

import fcntl
import os
import socket
import threading
import time
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import zmq

from lmdeploy.pytorch.kv_connector.base import RequestId
from lmdeploy.utils import get_logger

from .data import BlobBlockHashes
from .metrics import StoreOperation
from .protocol import LOOKUP_COVERAGE_MSG, LOOKUP_MSG, RESP_ERR

if TYPE_CHECKING:
    from lmdeploy.messages import KVTransferConfig
    from lmdeploy.pytorch.config import CacheConfig

    from .worker import MooncakeStoreWorker

logger = get_logger('lmdeploy')

_LOOKUP_POLL_INTERVAL_MS = 100
_LOOKUP_RPC_TIMEOUT_MS = 5000


def prepare_lookup_rpc_path(
    cache_config: CacheConfig,
    *,
    dp_rank: int = 0,
    dp_size: int = 1,
) -> str:
    """Create one DP-local endpoint before copying ``CacheConfig``."""
    transfer_config = cast('KVTransferConfig', cache_config.kv_transfer_config)
    extra_config = transfer_config.kv_connector_extra_config
    configured_path = extra_config.get('lookup_rpc_path')
    if configured_path is not None:
        if not isinstance(configured_path, str) or not configured_path.startswith('ipc://'):
            raise ValueError("lookup_rpc_path must be a non-empty 'ipc://' URI")
        if configured_path == 'ipc://':
            raise ValueError("lookup_rpc_path must be a non-empty 'ipc://' URI")
        if dp_size > 1:
            if '{dp_rank}' not in configured_path:
                raise ValueError(
                    "lookup_rpc_path must contain '{dp_rank}' when data parallelism is enabled")
            configured_path = configured_path.replace('{dp_rank}', str(dp_rank))
            extra_config['lookup_rpc_path'] = configured_path
        return configured_path

    rpc_port = extra_config.get('lookup_rpc_port')
    dp_suffix = f'-dp{dp_rank}' if dp_size > 1 else ''
    if rpc_port is None:
        socket_path = f'ipc:///tmp/lmd-mc-lookup-{uuid4().hex}{dp_suffix}.sock'
    else:
        if isinstance(rpc_port, bool) or not isinstance(rpc_port, int) or rpc_port < 0:
            raise ValueError('lookup_rpc_port must be a non-negative integer')
        host = socket.gethostname().split('.')[0][:24] or 'host'
        socket_path = f'ipc:///tmp/lmd-mc-lookup-{rpc_port}-{host}{dp_suffix}.sock'
    extra_config['lookup_rpc_path'] = socket_path
    return socket_path


def _get_lookup_rpc_timeout_ms(cache_config: CacheConfig) -> int:
    transfer_config = cast('KVTransferConfig', cache_config.kv_transfer_config)
    timeout_ms = transfer_config.kv_connector_extra_config.get(
        'lookup_rpc_timeout_ms',
        _LOOKUP_RPC_TIMEOUT_MS,
    )
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms <= 0:
        raise ValueError('lookup_rpc_timeout_ms must be a positive integer')
    return timeout_ms


def _make_zmq_socket(
    context: zmq.Context,
    socket_path: str,
    socket_type: int,
    *,
    bind: bool,
    timeout_ms: int | None = None,
) -> zmq.Socket:
    """Create one zero-linger lookup socket."""
    rpc_socket = context.socket(socket_type)
    rpc_socket.setsockopt(zmq.LINGER, 0)
    if timeout_ms is not None:
        rpc_socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        rpc_socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
    try:
        if bind:
            rpc_socket.bind(socket_path)
        else:
            rpc_socket.connect(socket_path)
    except Exception:
        rpc_socket.close(linger=0)
        raise
    return rpc_socket


class LookupKeyServer:
    """ZMQ lookup server owned by consumer worker local TP rank 0."""

    def __init__(self, store_worker: MooncakeStoreWorker, cache_config: CacheConfig) -> None:
        self.store_worker = store_worker
        self.socket_path = prepare_lookup_rpc_path(cache_config)
        self.timeout_ms = _get_lookup_rpc_timeout_ms(cache_config)
        self._ipc_path = self.socket_path.removeprefix('ipc://')
        self._lock_path = f'{self._ipc_path}.lock'
        self._lock_fd: int | None = None
        self._owns_ipc_path = False
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._bind_error: BaseException | None = None
        self._closed = False
        self.context: zmq.Context | None = None
        self.socket: zmq.Socket | None = None

        self.thread = threading.Thread(
            target=self._process_requests,
            name='MooncakeLookupServer',
            daemon=True,
        )
        self.thread.start()
        if not self._ready_event.wait(timeout=5.0):
            raise RuntimeError('LookupKeyServer did not start within 5 seconds')
        if self._bind_error is not None:
            raise RuntimeError(f'LookupKeyServer failed to bind {self.socket_path!r}') from self._bind_error

    def _acquire_endpoint_lock(self) -> None:
        lock_fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(lock_fd)
            raise RuntimeError(f'lookup endpoint is already in use: {self.socket_path}') from None
        self._lock_fd = lock_fd

    def _release_endpoint_lock(self) -> None:
        lock_fd = self._lock_fd
        self._lock_fd = None
        if lock_fd is None:
            return
        try:
            os.unlink(self._lock_path)
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

    def _handle_lookup(self, frames: list[zmq.Frame]) -> bytes:
        coverage = bytes(frames[0]) == LOOKUP_COVERAGE_MSG
        if len(frames) != 5 + int(coverage):
            raise ValueError(f'lookup request has unexpected frame count {len(frames)}')
        token_frame = bytes(frames[1])
        hash_len_frame = bytes(frames[2])
        recompute_frame = bytes(frames[4])
        if len(token_frame) != 4 or len(hash_len_frame) != 2 or len(recompute_frame) != 4:
            raise ValueError('lookup request has an invalid integer frame width')

        token_len = int.from_bytes(token_frame, byteorder='big')
        hash_len = int.from_bytes(hash_len_frame, byteorder='big')
        block_hashes = BlobBlockHashes(frames[3].buffer, hash_len)
        recompute_blocks = int.from_bytes(recompute_frame, byteorder='big')
        if coverage:
            frame = bytes(frames[5])
            if len(frame) != 4 or not (limit := int.from_bytes(frame, 'big')):
                raise ValueError('invalid lookup coverage limit')
            hit, predecessor = self.store_worker.lookup(token_len, block_hashes, recompute_blocks=recompute_blocks,
                                                       coverage_limit=limit)
            if not 0 <= predecessor <= min(hit, limit) or hit > token_len:
                raise ValueError('invalid lookup coverage reply')
            return hit.to_bytes(4, 'big') + predecessor.to_bytes(4, 'big')
        lookup_started = time.monotonic()
        result = self.store_worker.lookup(token_len, block_hashes, recompute_blocks=recompute_blocks)
        elapsed_ms = (time.monotonic() - lookup_started) * 1000
        if elapsed_ms >= self.timeout_ms:
            logger.warning('Slow Mooncake lookup server call: token_len=%s block_hashes=%s recompute_blocks=%s '
                           'hit_tokens=%s elapsed_ms=%.1f client_timeout_ms=%s',
                           token_len, len(frames[3]) // hash_len if hash_len else 0, recompute_blocks,
                           result, elapsed_ms, self.timeout_ms)
        if (isinstance(result, bool) or not isinstance(result, int) or result < 0 or result > token_len
                or result >= 2**32):
            raise ValueError(f'lookup result must be a u32 integer, got {result!r}')
        return result.to_bytes(4, byteorder='big')

    def _dispatch(self, frames: list[zmq.Frame]) -> bytes:
        if not frames:
            logger.warning('LookupKeyServer received an empty request.')
            return RESP_ERR
        msg_type = bytes(frames[0])
        if msg_type in (LOOKUP_MSG, LOOKUP_COVERAGE_MSG):
            try:
                return self._handle_lookup(frames)
            except Exception as e:
                logger.error('Mooncake lookup request failed: %s', e, exc_info=True)
                return bytes(8 if msg_type == LOOKUP_COVERAGE_MSG else 4)
        logger.warning('LookupKeyServer received unknown msg_type: %r', msg_type)
        return RESP_ERR

    def _process_requests(self) -> None:
        try:
            self.context = zmq.Context()
            self._acquire_endpoint_lock()
            if os.path.exists(self._ipc_path):
                os.unlink(self._ipc_path)
            self.socket = _make_zmq_socket(self.context, self.socket_path, zmq.REP, bind=True)
            rpc_socket = self.socket
            self._owns_ipc_path = True
            self._ready_event.set()
            while not self._stop_event.is_set():
                if rpc_socket.poll(_LOOKUP_POLL_INTERVAL_MS, zmq.POLLIN) == 0:
                    continue
                frames = rpc_socket.recv_multipart(copy=False)
                rpc_socket.send(self._dispatch(frames))
        except Exception as e:
            if not self._ready_event.is_set():
                self._bind_error = e
                self._ready_event.set()
                return
            if isinstance(e, zmq.ContextTerminated):
                return
            if isinstance(e, zmq.ZMQError) and self._stop_event.is_set():
                return
            logger.exception('LookupKeyServer request loop failed.')
        finally:
            if self.socket is not None:
                self.socket.close(linger=0)
                self.socket = None
            if self.context is not None:
                self.context.term()
                self.context = None
            if self._owns_ipc_path and os.path.exists(self._ipc_path):
                os.unlink(self._ipc_path)
            self._owns_ipc_path = False
            self._release_endpoint_lock()

    def close(self) -> None:
        """Stop the server thread and remove its IPC socket path."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        self.thread.join()


@dataclass
class _LookupQuery:
    """One RPC retained until admission consumes or cancels its result."""

    future: Future[int | tuple[int, int]]
    submitted_at: float
    admission_started: bool = False
    operation: StoreOperation | None = None

    def cancel(self):
        if self.operation and not self.future.done():
            self.operation.finish('cancel')
        self.future.cancel()

    @staticmethod
    def completed(operation, future):
        if future.cancelled():
            outcome = 'cancel'
        elif isinstance(future.exception(), (TimeoutError, zmq.Again)):
            outcome = 'timeout'
        else:
            outcome = 'error' if future.exception() is not None else 'success'
        operation.finish(outcome)


class LookupKeyClient:
    """Scheduler-side ZMQ client with non-blocking Future polling."""

    def __init__(self, cache_config: CacheConfig) -> None:
        self.socket_path = prepare_lookup_rpc_path(cache_config)
        self.timeout_ms = _get_lookup_rpc_timeout_ms(cache_config)
        self.context: zmq.Context | None = None
        self.socket: zmq.Socket | None = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='MooncakeLookupClient')
        self.queries: dict[RequestId, _LookupQuery] = {}
        self.metrics = None
        self._closed = False

    def _make_socket(self) -> zmq.Socket:
        assert self.context is not None
        return _make_zmq_socket(
            self.context,
            self.socket_path,
            zmq.REQ,
            bind=False,
            timeout_ms=self.timeout_ms,
        )

    def _ensure_socket(self) -> zmq.Socket:
        if self.socket is None:
            if self.context is None:
                self.context = zmq.Context()
            self.socket = self._make_socket()
        return self.socket

    def _reconnect_socket(self) -> None:
        if self.socket is not None:
            self.socket.close(linger=0)
            self.socket = None
        if not self._closed:
            self.socket = self._make_socket()

    def _close_transport(self) -> None:
        if self.socket is not None:
            self.socket.close(linger=0)
            self.socket = None
        if self.context is not None:
            self.context.term()
            self.context = None

    @staticmethod
    def _encode_lookup(token_len: int, block_hashes: Sequence[bytes],
                       recompute_blocks: int) -> tuple[bytes, bytes, bytes, bytes, bytes]:
        if isinstance(token_len, bool) or not isinstance(token_len, int) or token_len < 0 or token_len >= 2**32:
            raise ValueError('token_len must be a u32 integer')

        hashes = []
        for block_hash in block_hashes:
            if not isinstance(block_hash, (bytes, bytearray, memoryview)):
                raise TypeError('block hashes must be bytes-like values')
            hashes.append(bytes(block_hash))
        hash_len = len(hashes[0]) if hashes else 0
        if hashes and hash_len == 0:
            raise ValueError('block hashes must not be empty')
        if hash_len >= 2**16:
            raise ValueError('block hash length must fit in a u16 integer')
        if any(len(block_hash) != hash_len for block_hash in hashes):
            raise ValueError('all block hashes must have the same length')

        return (
            LOOKUP_MSG,
            token_len.to_bytes(4, byteorder='big'),
            hash_len.to_bytes(2, byteorder='big'),
            b''.join(hashes),
            recompute_blocks.to_bytes(4, byteorder='big'),
        )

    def _lookup(self, token_len: int, block_hashes: Sequence[bytes], recompute_blocks: int,
                coverage_limit: int = 0) -> int | tuple[int, int]:
        frames = self._encode_lookup(token_len, block_hashes, recompute_blocks)
        if coverage_limit:
            frames = (LOOKUP_COVERAGE_MSG, *frames[1:], coverage_limit.to_bytes(4, 'big'))
        rpc_socket = self._ensure_socket()
        try:
            rpc_socket.send_multipart(frames, copy=False)
            response = rpc_socket.recv()
        except zmq.ZMQError:
            self._reconnect_socket()
            raise
        if coverage_limit:
            if len(response) != 8:
                raise RuntimeError('invalid lookup coverage response length')
            hit, predecessor = int.from_bytes(response[:4], 'big'), int.from_bytes(response[4:], 'big')
            if hit > token_len or predecessor > min(hit, coverage_limit):
                raise RuntimeError('invalid lookup coverage response boundaries')
            return hit, predecessor
        if len(response) != 4:
            raise RuntimeError(f'lookup response must have 4 bytes, got {len(response)}')
        result = int.from_bytes(response, byteorder='big')
        if result > token_len:
            raise RuntimeError(f'lookup response {result} exceeds token_len {token_len}')
        return result

    def submit(
        self,
        req_id: RequestId,
        token_len: int,
        block_hashes: Sequence[bytes],
        *,
        recompute_blocks: int = 0,
        coverage_limit: int = 0,
    ) -> None:
        """Start a query once, retaining even a completed result for
        admission."""
        if self._closed:
            raise RuntimeError('LookupKeyClient is closed')
        if req_id not in self.queries:
            operation = self.metrics.begin('query') if self.metrics else None
            try:
                future = self.executor.submit(self._lookup, token_len, tuple(block_hashes), recompute_blocks,
                                              coverage_limit)
            except Exception:
                if operation:
                    operation.finish('error')
                raise
            query = _LookupQuery(future, submitted_at=time.monotonic(), operation=operation)
            self.queries[req_id] = query
            if operation:
                # Avoid a Future -> bound callback -> query -> Future cycle.
                future.add_done_callback(partial(_LookupQuery.completed, operation))

    def lookup(
        self,
        req_id: RequestId,
        token_len: int,
        block_hashes: Sequence[bytes],
        non_block: bool = True,
        *,
        recompute_blocks: int = 0,
        coverage_limit: int = 0,
    ) -> int | tuple[int, int] | None:
        """Submit once per request and poll without blocking by default."""
        self.submit(req_id, token_len, block_hashes, recompute_blocks=recompute_blocks, coverage_limit=coverage_limit)
        query = self.queries[req_id]
        query.admission_started = True
        future = query.future
        if non_block and not future.done():
            return None
        try:
            return future.result()
        except Exception as e:
            elapsed_ms = (time.monotonic() - query.submitted_at) * 1000
            logger.error('Asynchronous Mooncake lookup failed: request_id=%s token_len=%s block_hashes=%s '
                         'recompute_blocks=%s elapsed_ms=%.1f rpc_timeout_ms=%s error=%s',
                         req_id, token_len, len(block_hashes), recompute_blocks, elapsed_ms, self.timeout_ms, e,
                         exc_info=True)
            return 0
        finally:
            self.queries.pop(req_id, None)

    def discard_all(self):
        for req_id in tuple(self.queries):
            self.discard(req_id)

    def discard(self, req_id: RequestId) -> None:
        """Drop an in-flight or completed lookup for an aborted request."""
        query = self.queries.pop(req_id, None)
        if query is not None:
            query.cancel()

    def is_pending(self, req_id: RequestId) -> bool:
        """Whether admission already needs an unfinished query.

        Speculation alone must not skip local prefix matching: a full local
        hit can cancel the query without ever waiting for its result.
        """
        query = self.queries.get(req_id)
        return query is not None and query.admission_started and not query.future.done()

    def close(self) -> None:
        """Cancel queued lookups and release the client socket exactly once."""
        if self._closed:
            return
        self._closed = True
        queries = list(self.queries.values())
        self.queries.clear()
        for query in queries:
            query.cancel()
        close_future = self.executor.submit(self._close_transport)
        close_future.result()
        self.executor.shutdown(wait=True, cancel_futures=True)


__all__ = ['LookupKeyClient', 'LookupKeyServer', 'prepare_lookup_rpc_path']
