# Copyright (c) OpenMMLab. All rights reserved.
"""Low-latency same-node IPC data plane for RayExecutor.

Ray remains the control plane (placement groups, actor lifecycle, sleep/wakeup,
weight updates, and cross-node execution). When all workers for a RayExecutor
share the driver's host, ``forward_async`` and ``get_output_async`` bypass
Plasma/gRPC via connection-oriented, message-boundary-preserving ``AF_UNIX``
``SOCK_SEQPACKET`` sockets:

- Small payloads (``<= 64 KiB``, covering steady-state decode steps) travel
  inline with a 13-byte header ``(kind, epoch, size)``.
- Large payloads (e.g., multimodal prefill or full logits) are written once to
  an anonymous, already-unlinked ``TemporaryFile`` under ``/dev/shm`` and shared
  across all workers via ``SCM_RIGHTS`` so the kernel reclaims the backing pages
  even on ``SIGKILL``.
- Workers proactively push completed outputs as soon as ``get_output_async``
  finishes, eliminating the per-step pull RPC round-trip.
- Contiguous CPU tensors are serialized through NumPy (with a raw ``uint8``
  byte view + dtype/shape metadata for non-NumPy dtypes such as ``bfloat16``
  and ``float8_*``, and contiguous raw fallback for non-contiguous unsigned/FP8
  tensors whose PyTorch ``UntypedStorage`` cannot be unpickled directly) to
  avoid ``torch.Tensor`` pickle overhead, falling back to ``cloudpickle`` for
  objects such as user-defined callables.
"""
import asyncio
import contextlib
import errno
import io
import mmap
import os
import pickle
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np
import torch

from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')

_INLINE_MAX_BYTES = 64 * 1024
_HEADER_STRUCT = struct.Struct('<BIQ')
_HEADER_SIZE = _HEADER_STRUCT.size
_RECV_BUF_SIZE = _INLINE_MAX_BYTES + _HEADER_SIZE + 64
_HANDSHAKE_TOKEN_LEN = 16
_HANDSHAKE_SIZE = 4 + _HANDSHAKE_TOKEN_LEN
_HANDSHAKE_TIMEOUT = 10.0

_KIND_INLINE = 0
_KIND_SHM_FD = 1
_KIND_ERROR = 2

_MSG_NOSIGNAL = getattr(socket, 'MSG_NOSIGNAL', 0)
_MSG_CMSG_CLOEXEC = getattr(socket, 'MSG_CMSG_CLOEXEC', 0)
_SHM_DIR = '/dev/shm'
_SHM_FALLBACK_ERRNOS = frozenset({errno.ENOSPC, errno.ENOENT, errno.EACCES, errno.EROFS})
_SUN_PATH_SAFE_MAX = 104

_ERR_SENTINEL = object()

_FAST_SKIP_TYPES = frozenset({int, float, str, bytes, bool, type(None), list, dict, tuple, set})
_BF16_DTYPE = torch.bfloat16
_BASE_NUMPY_DTYPES = (
    torch.float16,
    torch.float32,
    torch.float64,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.bool,
    torch.complex64,
    torch.complex128,
)
# Dtypes backed by legacy TypedStorage subclasses that stdlib pickle can still
# reconstruct directly when non-contiguous.
_LEGACY_TYPED_DTYPES = frozenset((*_BASE_NUMPY_DTYPES, _BF16_DTYPE))


def _probe_numpy_supported_dtypes() -> frozenset[torch.dtype]:
    dtypes = set(_BASE_NUMPY_DTYPES)
    for name in ('uint16', 'uint32', 'uint64'):
        dt = getattr(torch, name, None)
        if dt is None:
            continue
        try:
            if torch.from_numpy(torch.empty(0, dtype=dt).numpy()).dtype == dt:
                dtypes.add(dt)
        except Exception:
            pass
    return frozenset(dtypes)


_NUMPY_SUPPORTED_DTYPES = _probe_numpy_supported_dtypes()


def is_local_ipc_supported() -> bool:
    """Return True if the current OS supports the local AF_UNIX data plane."""
    return (sys.platform == 'linux' and hasattr(socket, 'AF_UNIX') and hasattr(socket, 'SOCK_SEQPACKET')
            and hasattr(socket, 'send_fds') and hasattr(socket, 'recv_fds') and os.path.isdir(_SHM_DIR))


def _rebuild_tensor_from_numpy(arr: np.ndarray, is_bf16: bool = False) -> torch.Tensor:
    """Reconstruct a writable CPU torch.Tensor from a pickled NumPy array."""
    if not arr.flags.writeable:
        arr = arr.copy()
    tensor = torch.from_numpy(arr)
    if is_bf16:
        return tensor.view(_BF16_DTYPE)
    return tensor


def _rebuild_tensor_from_raw(arr: np.ndarray, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Reconstruct a writable CPU torch.Tensor from a pickled uint8 byte
    array."""
    if arr.dtype != np.uint8:
        raise ValueError(f'Expected uint8 raw tensor buffer, got {arr.dtype}')
    if not arr.flags.writeable or not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr).copy()
    return torch.from_numpy(arr).view(dtype).reshape(shape)


def _tensor_to_raw_uint8(obj: torch.Tensor) -> np.ndarray:
    """Return a contiguous 1D uint8 NumPy byte view of ``obj``."""
    numel = obj.numel()
    if numel == 0:
        return np.empty(0, dtype=np.uint8)
    flat = obj.reshape(-1) if obj.is_contiguous() else obj.contiguous().reshape(-1)
    if flat.stride(-1) != 1:
        buf = torch.empty(numel, dtype=obj.dtype, device=obj.device)
        buf.copy_(flat)
        flat = buf
    return flat.view(torch.uint8).numpy()


def _tensor_reducer_override(obj: torch.Tensor):
    """Reduce strided CPU tensors via NumPy or raw uint8 bytes to avoid
    UntypedStorage.dtype failures."""
    if (obj.device.type == 'cpu' and obj.layout == torch.strided and not obj.is_quantized
            and not obj.requires_grad and not obj.is_conj() and not obj.is_neg()):
        dtype = obj.dtype
        if obj.is_contiguous():
            if dtype in _NUMPY_SUPPORTED_DTYPES:
                return _rebuild_tensor_from_numpy, (obj.numpy(), False)
            return _rebuild_tensor_from_raw, (_tensor_to_raw_uint8(obj), tuple(obj.shape), dtype)
        # Newer dtypes (uint16/uint32/uint64/float8_*/float4_*) lack TypedStorage
        # and fail stdlib pickle.loads() with UntypedStorage.dtype AttributeError.
        if dtype not in _LEGACY_TYPED_DTYPES:
            return _rebuild_tensor_from_raw, (_tensor_to_raw_uint8(obj), tuple(obj.shape), dtype)
    return NotImplemented


_CLOUD_PICKLER_CLS = None


def _get_cloud_pickler_cls():
    global _CLOUD_PICKLER_CLS
    if _CLOUD_PICKLER_CLS is None:
        import cloudpickle

        class _CloudFastPickler(cloudpickle.CloudPickler):
            """CloudPickler preserving fast/safe CPU tensor reduction for newer
            dtypes."""

            def reducer_override(self, obj: Any):
                if type(obj) is torch.Tensor:
                    return _tensor_reducer_override(obj)
                return super().reducer_override(obj)

        _CLOUD_PICKLER_CLS = _CloudFastPickler
    return _CLOUD_PICKLER_CLS


def _configure_socket_buffers(sock: socket.socket) -> int:
    """Request comfortable socket buffers and return a safe inline payload
    cap."""
    target = max(_RECV_BUF_SIZE * 4, 262144)
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, opt, target)
    try:
        sndbuf = sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
    except OSError:
        return 4096
    return min(_INLINE_MAX_BYTES, max(1024, sndbuf // 4 - _HEADER_SIZE))


class _FastPickler(pickle.Pickler):
    """Pickle strided CPU tensors via NumPy or raw uint8 bytes for fast, safe
    IPC."""

    def reducer_override(self, obj: Any):
        obj_type = type(obj)
        if obj_type is torch.Tensor:
            return _tensor_reducer_override(obj)
        if obj_type in _FAST_SKIP_TYPES:
            return NotImplemented
        # Standard pickle serializes __main__-defined callables/classes by reference,
        # which would fail to unpickle inside a separate Ray worker process.
        if (obj_type.__module__ == '__main__'
                or (callable(obj) and getattr(obj, '__module__', None) == '__main__')):
            raise pickle.PicklingError('__main__ object requires cloudpickle')
        return NotImplemented


def _fast_dumps_buffer(obj: Any) -> tuple[bytes | memoryview, io.BytesIO | None]:
    """Serialize ``obj`` returning a buffer view to avoid an extra copy for SHM
    frames."""
    buf = io.BytesIO()
    try:
        _FastPickler(buf, protocol=pickle.HIGHEST_PROTOCOL).dump(obj)
        return buf.getbuffer(), buf
    except (pickle.PicklingError, TypeError, AttributeError, RuntimeError):
        buf.close()
        cbuf = io.BytesIO()
        _get_cloud_pickler_cls()(cbuf, protocol=pickle.HIGHEST_PROTOCOL).dump(obj)
        return cbuf.getbuffer(), cbuf


def fast_dumps(obj: Any) -> bytes:
    """Serialize ``obj`` using fast tensor reduction with cloudpickle
    fallback."""
    buf = io.BytesIO()
    try:
        _FastPickler(buf, protocol=pickle.HIGHEST_PROTOCOL).dump(obj)
        return buf.getvalue()
    except (pickle.PicklingError, TypeError, AttributeError, RuntimeError):
        buf.close()
        cbuf = io.BytesIO()
        _get_cloud_pickler_cls()(cbuf, protocol=pickle.HIGHEST_PROTOCOL).dump(obj)
        return cbuf.getvalue()


def fast_loads(data: bytes | bytearray | memoryview | mmap.mmap) -> Any:
    """Deserialize a payload produced by ``fast_dumps``."""
    return pickle.loads(data)


def _select_socket_base_dir() -> str | None:
    """Return a temp base directory short enough for Linux AF_UNIX sun_path
    (108 bytes)."""
    default_dir = tempfile.gettempdir()
    sample = os.path.join(default_dir, 'lmdeploy_ipc_12345678', 's').encode('utf-8')
    if len(sample) < _SUN_PATH_SAFE_MAX:
        return None
    for fallback in ('/tmp', _SHM_DIR):
        if os.path.isdir(fallback) and os.access(fallback, os.W_OK | os.X_OK):
            return fallback
    return None


def _write_temp_file(raw: bytes | bytearray | memoryview, directory: str | None = None):
    """Write ``raw`` into an anonymous unlinked temporary file and flush it."""
    tmp_file = tempfile.TemporaryFile() if directory is None else tempfile.TemporaryFile(dir=directory)
    try:
        total = len(raw)
        written = tmp_file.write(raw)
        if written is None:
            written = total
        if written < total:
            with memoryview(raw) as view:
                while written < total:
                    with view[written:] as chunk:
                        n = tmp_file.write(chunk)
                    if not n:
                        raise OSError(errno.EIO, 'Short write to temporary IPC file')
                    written += n
        tmp_file.flush()
    except BaseException:
        tmp_file.close()
        raise
    return tmp_file


def _encode_frame(epoch: int,
                  raw: bytes | bytearray | memoryview,
                  kind: int = _KIND_INLINE,
                  inline_max: int = _INLINE_MAX_BYTES):
    """Encode ``raw`` into ``(datagram_bytes, optional_shm_file)``."""
    size = len(raw)
    if kind == _KIND_ERROR or size <= inline_max:
        if kind == _KIND_ERROR and size > inline_max:
            raw = raw[:inline_max]
            size = len(raw)
        header = _HEADER_STRUCT.pack(kind, epoch, size)
        if isinstance(raw, bytes):
            return header + raw, None
        return b''.join((header, raw)), None
    try:
        shm_file = _write_temp_file(raw, _SHM_DIR)
    except OSError as exc:
        if exc.errno not in _SHM_FALLBACK_ERRNOS:
            raise
        logger.warning(
            'Local IPC /dev/shm write failed for %d-byte frame (%s); '
            'falling back to disk-backed temporary file.',
            size,
            exc,
        )
        fallback_dir = None
        if os.path.realpath(tempfile.gettempdir()) == os.path.realpath(_SHM_DIR):
            fallback_dir = '/tmp'
        shm_file = _write_temp_file(raw, fallback_dir)
    return _HEADER_STRUCT.pack(_KIND_SHM_FD, epoch, size), shm_file


def _send_datagram_nowait(sock: socket.socket, data: bytes, shm_file) -> None:
    """Send a single SEQPACKET datagram (and optional SCM_RIGHTS fd) without
    blocking."""
    if shm_file is None:
        sock.send(data, _MSG_NOSIGNAL)
    else:
        socket.send_fds(sock, [data], [shm_file.fileno()], _MSG_NOSIGNAL)


def _recv_frame_nowait(sock: socket.socket) -> tuple[int, int, Any] | None:
    """Receive one frame without blocking.

    Returns ``None`` on EOF, raises ``BlockingIOError`` when no frame is ready,
    and otherwise returns ``(kind, epoch, decoded_payload)``.
    """
    msg, fds, flags, _ = socket.recv_fds(sock, _RECV_BUF_SIZE, 1, _MSG_CMSG_CLOEXEC)
    try:
        if not msg:
            return None
        if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
            raise RuntimeError(f'Local IPC frame truncated (flags={flags:#x}, len={len(msg)}).')
        if len(msg) < _HEADER_SIZE:
            raise RuntimeError(f'Local IPC frame shorter than header ({len(msg)} bytes).')
        kind, epoch, size = _HEADER_STRUCT.unpack_from(msg, 0)
        if kind == _KIND_INLINE:
            if len(msg) != _HEADER_SIZE + size:
                raise RuntimeError(f'Local IPC inline size mismatch: header={size}, actual={len(msg) - _HEADER_SIZE}.')
            return kind, epoch, fast_loads(memoryview(msg)[_HEADER_SIZE:])
        if kind == _KIND_ERROR:
            return kind, epoch, msg[_HEADER_SIZE:].decode('utf-8', errors='replace')
        if kind == _KIND_SHM_FD:
            if len(fds) != 1:
                raise RuntimeError(f'Local IPC SHM frame expected 1 fd, got {len(fds)}.')
            fd = fds[0]
            with mmap.mmap(fd, size, access=mmap.ACCESS_READ) as mm:
                payload = fast_loads(mm)
            return kind, epoch, payload
        raise RuntimeError(f'Unknown local IPC frame kind: {kind}.')
    finally:
        for fd in fds:
            with contextlib.suppress(OSError):
                os.close(fd)


class _SharedFileRef:
    """Reference-counted wrapper so an anonymous SHM file closes after all
    peers send it."""

    __slots__ = ('file', '_refs')

    def __init__(self, file_obj, refs: int):
        self.file = file_obj
        self._refs = refs

    def release(self) -> None:
        self._refs -= 1
        if self._refs <= 0 and self.file is not None:
            f = self.file
            self.file = None
            with contextlib.suppress(OSError):
                f.close()


class _AsyncSeqPacketChannel:
    """Non-blocking ``AF_UNIX`` ``SOCK_SEQPACKET`` helper with async write
    queuing."""

    def __init__(self, sock: socket.socket, on_frame: Callable[[int, int, Any], None],
                 on_error: Callable[[BaseException], None]):
        self.sock = sock
        self._on_frame = on_frame
        self._on_error = on_error
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending: deque[tuple[bytes, _SharedFileRef | None]] = deque()
        self._writer_active = False
        self._reader_active = False
        self._closed = False

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._closed or self._loop is loop:
            return
        if self._loop is not None:
            raise RuntimeError('Local IPC channel cannot be moved across event loops.')
        self._loop = loop
        fd = self.sock.fileno()
        if fd >= 0:
            loop.add_reader(fd, self._handle_read)
            self._reader_active = True
            if self._pending and not self._writer_active:
                loop.add_writer(fd, self._handle_write)
                self._writer_active = True

    def send_nowait(self, data: bytes, shm_ref: _SharedFileRef | None) -> None:
        if self._closed:
            if shm_ref is not None:
                shm_ref.release()
            raise RuntimeError('Local IPC channel is closed.')
        if not self._pending:
            try:
                _send_datagram_nowait(self.sock, data, shm_ref.file if shm_ref is not None else None)
            except BlockingIOError:
                pass
            except BaseException as exc:
                if shm_ref is not None:
                    shm_ref.release()
                self._fail(RuntimeError(f'Local IPC send failed: {exc}'))
                return
            else:
                if shm_ref is not None:
                    shm_ref.release()
                return
        self._pending.append((data, shm_ref))
        if self._loop is not None and not self._writer_active and not self._closed:
            fd = self.sock.fileno()
            if fd >= 0:
                self._loop.add_writer(fd, self._handle_write)
                self._writer_active = True

    def _handle_write(self) -> None:
        while self._pending and not self._closed:
            data, shm_ref = self._pending[0]
            try:
                _send_datagram_nowait(self.sock, data, shm_ref.file if shm_ref is not None else None)
            except BlockingIOError:
                return
            except BaseException as exc:
                self._fail(RuntimeError(f'Local IPC send failed: {exc}'))
                return
            self._pending.popleft()
            if shm_ref is not None:
                shm_ref.release()
        if self._writer_active and self._loop is not None:
            fd = self.sock.fileno()
            if fd >= 0:
                with contextlib.suppress(Exception):
                    self._loop.remove_writer(fd)
            self._writer_active = False

    def _handle_read(self) -> None:
        while not self._closed:
            try:
                frame = _recv_frame_nowait(self.sock)
            except BlockingIOError:
                return
            except BaseException as exc:
                self._fail(RuntimeError(f'Local IPC recv failed: {exc}'))
                return
            if frame is None:
                self._fail(RuntimeError('Local IPC peer closed connection.'))
                return
            self._on_frame(*frame)

    def _fail(self, exc: BaseException) -> None:
        if self._closed:
            return
        self.close()
        self._on_error(exc)

    def clear_pending(self) -> None:
        while self._pending:
            _, shm_ref = self._pending.popleft()
            if shm_ref is not None:
                shm_ref.release()
        if self._writer_active and self._loop is not None:
            fd = self.sock.fileno()
            if fd >= 0:
                with contextlib.suppress(Exception):
                    self._loop.remove_writer(fd)
            self._writer_active = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._loop is not None:
            fd = self.sock.fileno()
            if fd >= 0:
                if self._reader_active:
                    with contextlib.suppress(Exception):
                        self._loop.remove_reader(fd)
                if self._writer_active:
                    with contextlib.suppress(Exception):
                        self._loop.remove_writer(fd)
        self._reader_active = False
        self._writer_active = False
        while self._pending:
            _, shm_ref = self._pending.popleft()
            if shm_ref is not None:
                shm_ref.release()
        with contextlib.suppress(OSError):
            self.sock.close()


class LocalIPCServer:
    """Driver-side local IPC coordinator managing one socket per local
    worker."""

    def __init__(self, num_workers: int):
        if num_workers <= 0:
            raise ValueError(f'num_workers must be positive, got {num_workers}.')
        self.num_workers = num_workers
        self.epoch = 1
        self._inline_max = _INLINE_MAX_BYTES
        self._tmpdir: str | None = None
        self._listen_sock: socket.socket | None = None
        self._channels: list[_AsyncSeqPacketChannel | None] = [None] * num_workers
        self._queues: list[asyncio.Queue] | None = None
        self._early_items: list[deque[Any]] = [deque() for _ in range(num_workers)]
        self._loop: asyncio.AbstractEventLoop | None = None
        self._error: BaseException | None = None
        self._closing = False
        self._closed = False

    def prepare_listen(self) -> tuple[str, bytes]:
        """Create a private listening socket and return ``(sock_path,
        auth_token)``."""
        tmpdir = tempfile.mkdtemp(prefix='lmdeploy_ipc_', dir=_select_socket_base_dir())
        os.chmod(tmpdir, 0o700)
        sock_path = os.path.join(tmpdir, 's')
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            sock.bind(sock_path)
            sock.listen(max(8, self.num_workers * 2))
            sock.settimeout(_HANDSHAKE_TIMEOUT)
        except BaseException:
            sock.close()
            shutil.rmtree(tmpdir, ignore_errors=True)
            raise
        self._tmpdir = tmpdir
        self._listen_sock = sock
        return sock_path, os.urandom(_HANDSHAKE_TOKEN_LEN)

    def accept_all(self, token: bytes, connect_fn: Callable[[], None], timeout: float = _HANDSHAKE_TIMEOUT) -> None:
        """Accept connections from all workers while ``connect_fn`` dispatches
        attach RPCs."""
        assert self._listen_sock is not None
        srv = self._listen_sock
        srv.settimeout(0.2)
        accepted: list[socket.socket | None] = [None] * self.num_workers
        accept_err: list[BaseException] = []
        accept_lock = threading.Lock()
        aborted = [False]
        cancel_ev = threading.Event()
        deadline = time.monotonic() + timeout

        def _accept_loop():
            try:
                remaining = self.num_workers
                while remaining > 0 and not cancel_ev.is_set():
                    if time.monotonic() > deadline:
                        raise TimeoutError('Timed out waiting for local IPC workers to connect.')
                    try:
                        conn, _ = srv.accept()
                    except TimeoutError:
                        continue
                    try:
                        conn.settimeout(0.2)
                        hello = None
                        while hello is None and not cancel_ev.is_set():
                            if time.monotonic() > deadline:
                                raise TimeoutError('Timed out reading local IPC handshake.')
                            try:
                                hello = conn.recv(_HANDSHAKE_SIZE)
                            except TimeoutError:
                                continue
                        if cancel_ev.is_set() or hello is None:
                            with contextlib.suppress(OSError):
                                conn.close()
                            return
                        if len(hello) != _HANDSHAKE_SIZE:
                            raise RuntimeError(f'Invalid local IPC handshake size: {len(hello)}.')
                        rank = struct.unpack_from('<I', hello, 0)[0]
                        if hello[4:] != token or not (0 <= rank < self.num_workers):
                            raise RuntimeError(f'Invalid local IPC worker rank: {rank}.')
                        conn.setblocking(False)
                        with accept_lock:
                            if aborted[0] or accepted[rank] is not None:
                                raise RuntimeError(f'Aborted or duplicate local IPC worker rank: {rank}.')
                            accepted[rank] = conn
                        remaining -= 1
                    except BaseException:
                        with contextlib.suppress(OSError):
                            conn.close()
                        raise
            except BaseException as exc:
                if not cancel_ev.is_set():
                    accept_err.append(exc)

        thread = threading.Thread(target=_accept_loop, name='lmdeploy_ipc_accept', daemon=True)
        thread.start()
        try:
            connect_fn()
            thread.join(timeout=timeout)
            if thread.is_alive():
                cancel_ev.set()
                self._close_listener()
                thread.join(timeout=2.0)
                raise TimeoutError('Timed out waiting for local IPC workers to connect.')
            if accept_err:
                raise accept_err[0]
            with accept_lock:
                if any(conn is None for conn in accepted):
                    raise RuntimeError('Not all local IPC workers connected.')
                for rank, conn in enumerate(accepted):
                    assert conn is not None
                    self._inline_max = min(self._inline_max, _configure_socket_buffers(conn))
                    self._channels[rank] = _AsyncSeqPacketChannel(
                        conn,
                        on_frame=lambda kind, ep, payload, r=rank: self._on_worker_frame(r, kind, ep, payload),
                        on_error=lambda exc, r=rank: self._on_channel_error(r, exc),
                    )
                    accepted[rank] = None
        except BaseException:
            cancel_ev.set()
            self._close_listener()
            with accept_lock:
                aborted[0] = True
                for rank, conn in enumerate(accepted):
                    if conn is not None:
                        accepted[rank] = None
                        with contextlib.suppress(OSError):
                            conn.close()
            thread.join(timeout=2.0)
            self.close()
            raise
        finally:
            self._close_listener()

        # Attach eagerly if called from inside a running event loop so early
        # worker output pushes are drained before the first get_output_async.
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            self.ensure_loop(loop)

    def _close_listener(self) -> None:
        if self._listen_sock is not None:
            with contextlib.suppress(OSError):
                self._listen_sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                self._listen_sock.close()
            self._listen_sock = None
        if self._tmpdir is not None:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None

    def ensure_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._closed or self._loop is loop:
            return
        if self._loop is not None:
            raise RuntimeError('LocalIPCServer cannot be moved across event loops.')
        self._loop = loop
        self._queues = [asyncio.Queue() for _ in range(self.num_workers)]
        for rank in range(self.num_workers):
            q = self._queues[rank]
            early = self._early_items[rank]
            while early:
                q.put_nowait(early.popleft())
            if self._error is not None:
                q.put_nowait((_ERR_SENTINEL, self._error))
            ch = self._channels[rank]
            if ch is not None:
                ch.attach_loop(loop)

    def _on_worker_frame(self, rank: int, kind: int, epoch: int, payload: Any) -> None:
        if self._error is not None or epoch != self.epoch:
            return
        if kind == _KIND_ERROR:
            self._mark_failed(RuntimeError(f'Worker rank {rank} failed: {payload}'))
            return
        if self._queues is not None:
            self._queues[rank].put_nowait(payload)
        else:
            self._early_items[rank].append(payload)

    def _on_channel_error(self, rank: int, exc: BaseException) -> None:
        if self._closing:
            return
        self._mark_failed(RuntimeError(f'Local IPC worker rank {rank} disconnected: {exc}'))

    def mark_closing(self) -> None:
        """Mark the server as shutting down so expected worker EOFs are not
        logged as crashes."""
        self._closing = True

    def _mark_failed(self, exc: BaseException) -> None:
        if self._error is not None:
            return
        self._error = exc
        if self._queues is not None:
            for q in self._queues:
                q.put_nowait((_ERR_SENTINEL, exc))

    def send_all(self, payload: Any) -> None:
        """Broadcast ``payload`` to every worker without waiting for
        acknowledgement."""
        if self._error is not None:
            raise self._error
        if self._closed:
            raise RuntimeError('Local IPC server is closed.')
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            self.ensure_loop(loop)
        raw, buf = _fast_dumps_buffer(payload)
        try:
            data, shm_file = _encode_frame(self.epoch, raw, _KIND_INLINE, self._inline_max)
        finally:
            if isinstance(raw, memoryview):
                raw.release()
            if buf is not None:
                buf.close()
        shm_ref = _SharedFileRef(shm_file, self.num_workers) if shm_file is not None else None
        dispatched = 0
        try:
            for ch in self._channels:
                if ch is None:
                    raise RuntimeError('Local IPC channel missing.')
                dispatched += 1
                ch.send_nowait(data, shm_ref)
            # send_nowait reports synchronous disconnects through the channel callback.
            if self._error is not None:
                raise self._error
        except BaseException:
            if shm_ref is not None:
                for _ in range(self.num_workers - dispatched):
                    shm_ref.release()
            raise

    async def get(self, rank: int) -> Any:
        """Await the next output pushed by ``rank`` in the current epoch."""
        if self._error is not None:
            raise RuntimeError(str(self._error))
        self.ensure_loop(asyncio.get_running_loop())
        assert self._queues is not None
        q = self._queues[rank]
        item = await q.get()
        if isinstance(item, tuple) and len(item) == 2 and item[0] is _ERR_SENTINEL:
            q.put_nowait(item)
            raise RuntimeError(str(item[1]))
        return item

    def bump_epoch(self) -> int:
        """Advance epoch and drop any buffered stale outputs (used across
        sleep/wakeup)."""
        self.epoch += 1
        for ch in self._channels:
            if ch is not None:
                ch.clear_pending()
        self.clear_queues()
        return self.epoch

    def clear_queues(self) -> None:
        """Discard any queued outputs without discarding a recorded fatal
        error."""
        for early in self._early_items:
            early.clear()
        if self._queues is not None:
            for q in self._queues:
                while not q.empty():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        q.get_nowait()
                if self._error is not None:
                    q.put_nowait((_ERR_SENTINEL, self._error))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_listener()
        for rank, ch in enumerate(self._channels):
            if ch is not None:
                self._channels[rank] = None
                ch.close()
        self._mark_failed(RuntimeError('Local IPC server closed.'))


class LocalIPCWorker:
    """Worker-side endpoint receiving inputs and proactively pushing completed
    outputs."""

    def __init__(self,
                 sock_path: str,
                 rank: int,
                 token: bytes,
                 epoch: int,
                 on_input: Callable[[Any], None],
                 get_output: Callable[[], Awaitable[Any]]):
        self.rank = rank
        self._epoch = epoch
        self._on_input = on_input
        self._get_output = get_output
        self._paused = False
        self._outputs_paused = False
        self._closed = False
        self._output_task: asyncio.Task | None = None

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            sock.settimeout(_HANDSHAKE_TIMEOUT)
            sock.connect(sock_path)
            sock.send(struct.pack('<I', rank) + token, _MSG_NOSIGNAL)
            self._inline_max = _configure_socket_buffers(sock)
            sock.setblocking(False)
        except BaseException:
            sock.close()
            raise

        self._channel = _AsyncSeqPacketChannel(
            sock,
            on_frame=self._handle_frame,
            on_error=self._handle_error,
        )
        loop = asyncio.get_running_loop()
        self._channel.attach_loop(loop)
        self._start_output_loop(loop)

    @property
    def epoch(self) -> int:
        """Current synchronization epoch."""
        return self._epoch

    def _start_output_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._closed or self._paused or self._outputs_paused:
            return
        if self._output_task is not None and not self._output_task.done():
            return
        self._output_task = loop.create_task(self._output_push_loop(), name=f'LocalIPCOutputPush_{self.rank}')

    def _send_error(self, exc: BaseException) -> None:
        if self._closed:
            return
        msg = f'{type(exc).__name__}: {exc}'.encode('utf-8', errors='replace')
        data, _ = _encode_frame(self._epoch, msg, _KIND_ERROR, self._inline_max)
        with contextlib.suppress(BaseException):
            self._channel.send_nowait(data, None)

    def _handle_frame(self, kind: int, epoch: int, payload: Any) -> None:
        if self._closed or self._paused or epoch != self._epoch:
            return
        if kind in (_KIND_INLINE, _KIND_SHM_FD):
            try:
                self._on_input(payload)
            except BaseException as exc:
                logger.exception('LocalIPCWorker rank[%d] failed to enqueue forward input.', self.rank)
                self._send_error(exc)

    def _handle_error(self, exc: BaseException) -> None:
        logger.debug('LocalIPCWorker rank[%d] channel closed: %s', self.rank, exc)
        self._closed = True
        if self._output_task is not None and not self._output_task.done():
            self._output_task.cancel()

    async def _output_push_loop(self) -> None:
        try:
            while not self._closed and not self._paused and not self._outputs_paused:
                output = await self._get_output()
                if self._closed or self._paused or self._outputs_paused:
                    break
                raw, buf = _fast_dumps_buffer(output)
                try:
                    data, shm_file = _encode_frame(self._epoch, raw, _KIND_INLINE, self._inline_max)
                finally:
                    if isinstance(raw, memoryview):
                        raw.release()
                    if buf is not None:
                        buf.close()
                shm_ref = _SharedFileRef(shm_file, 1) if shm_file is not None else None
                self._channel.send_nowait(data, shm_ref)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            logger.exception('LocalIPCWorker rank[%d] output push loop failed.', self.rank)
            self._send_error(exc)

    async def pause_outputs(self) -> None:
        """Stop pushing outputs while still delivering current-epoch inputs
        until sleep settles."""
        self._outputs_paused = True
        task = self._output_task
        self._output_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, BaseException):
                await task

    async def pause(self) -> None:
        """Stop pushing outputs and ignore incoming inputs until ``resume``."""
        self._paused = True
        await self.pause_outputs()
        self._channel.clear_pending()

    async def resume(self, epoch: int) -> None:
        """Resume accepting inputs and pushing outputs under a new epoch."""
        if self._closed:
            return
        self._epoch = epoch
        self._paused = False
        self._outputs_paused = False
        self._start_output_loop(asyncio.get_running_loop())

    async def close(self) -> None:
        """Close the socket and cancel the background output push task."""
        self._closed = True
        self._paused = True
        self._outputs_paused = True
        self._channel.close()
        task = self._output_task
        self._output_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, BaseException):
                await task

    def close_nowait(self) -> None:
        """Best-effort synchronous close for teardown paths without an
        await."""
        self._closed = True
        self._paused = True
        self._outputs_paused = True
        self._channel.close()
        task = self._output_task
        self._output_task = None
        if task is not None and not task.done():
            task.cancel()
