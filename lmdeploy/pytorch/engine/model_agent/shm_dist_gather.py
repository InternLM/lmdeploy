# Copyright (c) OpenMMLab. All rights reserved.
"""Single-stream, same-host DP metadata all-gather.

Every rank publishes exactly once per round and finishes reading before publishing the next round. Thus seeing *all*
publications for r+1 guarantees that nobody can still be reading slot r when its owner reuses it for r+2.
"""
import array
import asyncio
import ctypes
import hashlib
import mmap
import os
import socket
import struct
import subprocess
import tempfile
import threading
import time
import uuid
import weakref
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path

import torch
import torch.distributed as dist

from lmdeploy.pytorch import envs
from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')
MAX_FIELDS = 32  # Each rank owns four 64-byte cache lines per slot.
_SPIN_US = 60
_POLL_MS = 25
_SETUP_TIMEOUT = 3.0
_channels = weakref.WeakKeyDictionary()

_SOURCE = r"""
#define _GNU_SOURCE
#include <limits.h>
#include <linux/futex.h>
#include <poll.h>
#include <stdint.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    uint32_t word, waiters, world_size, aborted, reserved[12];
} control;

typedef struct {
    int64_t seq;
    uint32_t meta[2];
    char padding[48];
} rank_state;

static inline rank_state *state(control *base, int rank) {
    return (rank_state *)(base + 1) + rank;
}

static inline uint32_t schema(int n, int is_scalar) {
    return ((uint32_t)n << 1) | (uint32_t)(is_scalar != 0);
}

static inline int64_t *data(control *base, int size, int64_t round, int rank) {
    return (int64_t *)state(base, size) + ((round & 1) * size + rank) * MAX_FIELDS;
}

static inline void wake(control *base) {
    __atomic_add_fetch(&base->word, 1, __ATOMIC_RELEASE);
    syscall(SYS_futex, &base->word, FUTEX_WAKE, INT_MAX, NULL, NULL, 0);
}

void publish(control *base, int size, int rank, int64_t round, const int64_t *vals, int n, int is_scalar) {
    memcpy(data(base, size, round, rank), vals, n * sizeof(int64_t));
    // A fast peer may publish r+1 before the last reader collects r.
    state(base, rank)->meta[round & 1] = schema(n, is_scalar);
    __atomic_store_n(&state(base, rank)->seq, round, __ATOMIC_RELEASE);
    // Pair with the fence after the waiter registers and before it checks seq.
    // Either we see its registration, or it sees our publication.
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (__atomic_load_n(&base->waiters, __ATOMIC_SEQ_CST))
        wake(base);
}

static inline int ready(control *base, int size, int64_t round) {
    for (int r = 0; r < size; ++r)
        if (__atomic_load_n(&state(base, r)->seq, __ATOMIC_ACQUIRE) < round)
            return 0;
    return 1;
}

static inline int collect(control *base, int size, int64_t round, int64_t *out, int n, int is_scalar) {
    // Broadcast waits only on sequence numbers. No payload is gathered.
    if (!n)
        return __atomic_load_n(&base->aborted, __ATOMIC_ACQUIRE) ? -2 : 1;
    uint32_t expected = schema(n, is_scalar);
    for (int r = 0; r < size; ++r) {
        if (state(base, r)->meta[round & 1] != expected) {
            __atomic_store_n(&base->aborted, 1, __ATOMIC_RELEASE);
            wake(base);
            return -4;
        }
    }
    if (__atomic_load_n(&base->aborted, __ATOMIC_ACQUIRE))
        return -2;
    for (int r = 0; r < size; ++r)
        memcpy(out + r * n, data(base, size, round, r), n * sizeof(int64_t));
    return 1;
}

static inline int64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

int wait_spin(control *base, int size, int64_t round, int spin_us, int64_t *out, int n, int is_scalar) {
    // Read abort before polling seq: if another rank already rejected this
    // round, its publication is visible and collect can report the same error.
    uint32_t aborted = __atomic_load_n(&base->aborted, __ATOMIC_ACQUIRE);
    if (ready(base, size, round))
        return collect(base, size, round, out, n, is_scalar);
    if (aborted)
        return -2;
    int64_t deadline = now_ns() + spin_us * 1000;
    while (now_ns() < deadline) {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        __asm__ __volatile__("yield");
#endif
        aborted = __atomic_load_n(&base->aborted, __ATOMIC_ACQUIRE);
        if (ready(base, size, round))
            return collect(base, size, round, out, n, is_scalar);
        if (aborted)
            return -2;
    }
    return 0;
}

void set_abort(uint32_t *abort_flag) {
    __atomic_store_n(abort_flag, 1, __ATOMIC_RELEASE);
}

void abort_wait(control *base, uint32_t *abort_flag, int notify_peers) {
    set_abort(abort_flag);
    if (notify_peers)
        __atomic_store_n(&base->aborted, 1, __ATOMIC_RELEASE);
    wake(base);
}

int wait_futex(control *base, int size, int64_t round, int64_t *out, int n, int is_scalar,
               uint32_t *abort_flag, const int *peer_rfds, int poll_ms) {
    struct timespec ts = {poll_ms / 1000, (poll_ms % 1000) * 1000000L};
    while (!__atomic_load_n(abort_flag, __ATOMIC_ACQUIRE)) {
        uint32_t expected = __atomic_load_n(&base->word, __ATOMIC_ACQUIRE);
        if (__atomic_load_n(&base->aborted, __ATOMIC_ACQUIRE)) {
            // A peer may already have detected a schema mismatch.
            if (ready(base, size, round))
                return collect(base, size, round, out, n, is_scalar);
            return -2;
        }
        for (int r = 0; r < size; ++r) {
            if (peer_rfds[r] < 0 || __atomic_load_n(&state(base, r)->seq, __ATOMIC_ACQUIRE) >= round)
                continue;
            struct pollfd pfd = {peer_rfds[r], POLLIN, 0};
            if (poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) &&
                __atomic_load_n(&state(base, r)->seq, __ATOMIC_ACQUIRE) < round) {
                __atomic_store_n(&base->aborted, 1, __ATOMIC_RELEASE);
                wake(base);
                return -3;
            }
        }
        __atomic_add_fetch(&base->waiters, 1, __ATOMIC_SEQ_CST);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (ready(base, size, round)) {
            __atomic_sub_fetch(&base->waiters, 1, __ATOMIC_SEQ_CST);
            return collect(base, size, round, out, n, is_scalar);
        }
        // A wake between recheck and sleep changes word and returns EAGAIN.
        if (!__atomic_load_n(abort_flag, __ATOMIC_ACQUIRE) &&
            !__atomic_load_n(&base->aborted, __ATOMIC_ACQUIRE)) {
            syscall(SYS_futex, &base->word, FUTEX_WAIT, expected, &ts, NULL, 0);
        }
        __atomic_sub_fetch(&base->waiters, 1, __ATOMIC_SEQ_CST);
    }
    return -1;
}

// One publisher, two slots. Reader seq is a release acknowledgement AFTER
// copying the packet. The writer can get at most two rounds ahead.
int broadcast_pair(control *base, int size, int rank, int64_t round, int64_t *packet,
                   uint32_t *abort_flag, const int *peer_rfds, int spin_us, int poll_ms) {
    int count = rank ? 1 : size;
    int64_t expected = rank ? round : round - 2;
    int status = wait_spin(base, count, expected, spin_us, NULL, 0, 0);
    if (!status)
        status = wait_futex(base, count, expected, NULL, 0, 0, abort_flag, peer_rfds, poll_ms);
    if (status < 0 || __atomic_load_n(abort_flag, __ATOMIC_ACQUIRE))
        return -1;
    if (rank)
        memcpy(packet, data(base, size, round, 0), 2 * sizeof(int64_t));
    publish(base, size, rank, round, packet, rank ? 0 : 2, 0);
    return 1;
}
"""


def _cache_dir():
    """Return the cache directory used for compiled shared-memory gather
    helpers."""
    override = os.getenv('LMDEPLOY_SHM_GATHER_CACHE_DIR')
    home = os.getenv('XDG_CACHE_HOME') or os.path.expanduser('~/.cache')
    path = Path(override) if override else Path(home) / 'lmdeploy' / 'shm_dist_gather'
    try:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError:
        path = Path(tempfile.gettempdir()) / f'lmdeploy-shm-{os.getuid()}'
        path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if info.st_uid != os.getuid() or info.st_mode & 0o022 or path.is_symlink():
        raise OSError(f'Unsafe shared library cache directory: {path}')
    return path


@lru_cache(maxsize=1)
def _load_library():
    """Compile or load the native shared-memory futex gather helper library."""
    import fcntl

    source = f'#define MAX_FIELDS {MAX_FIELDS}\n{_SOURCE}'.encode()
    digest = hashlib.sha256(source).hexdigest()[:20]
    path = _cache_dir() / f'gather-{os.uname().machine}-{digest}.so'
    if not path.exists():
        # Only cold starts contend here. Never dlopen a partially written ELF.
        with path.with_suffix('.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                    output = Path(tmp) / 'gather.so'
                    subprocess.run(['gcc', '-std=c99', '-O3', '-shared', '-fPIC', '-x', 'c', '-', '-o', output],
                                   input=source, check=True, capture_output=True, timeout=30)
                    os.replace(output, path)
    lib = ctypes.CDLL(str(path))
    ptr, integer, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    lib.broadcast_pair.argtypes = [ptr, integer, integer, i64, ptr, ptr, ptr, integer, integer]
    lib.broadcast_pair.restype = integer
    lib.publish.argtypes = [ptr, integer, integer, i64, ptr, integer, integer]
    lib.publish.restype = None
    lib.wait_spin.argtypes = [ptr, integer, i64, integer, ptr, integer, integer]
    lib.wait_spin.restype = integer
    lib.wait_futex.argtypes = [ptr, integer, i64, ptr, integer, integer, ptr, ptr, integer]
    lib.wait_futex.restype = integer
    lib.set_abort.argtypes = [ptr]
    lib.set_abort.restype = None
    lib.abort_wait.argtypes = [ptr, ptr, integer]
    lib.abort_wait.restype = None
    return lib


def _local_identity():
    """Return the machine and namespace identity used to verify same-host
    peers."""
    try:
        if os.path.isdir('/dev/shm') and os.access('/dev/shm', os.W_OK | os.X_OK):
            return (Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                    os.readlink('/proc/self/ns/ipc'), os.readlink('/proc/self/ns/mnt'),
                    os.readlink('/proc/self/ns/pid'), os.readlink('/proc/self/ns/net'))
    except OSError:
        pass
    return None


def _map_size(size):
    """Compute the page-aligned shared-memory mapping size for the given world
    size."""
    required = 64 + size * 64 + 2 * size * MAX_FIELDS * 8
    return (required + 4095) & ~4095


def _reserve(fd, length):
    """Pre-allocate backing storage of the requested length on a shared-memory
    fd."""
    os.ftruncate(fd, length)
    # Reserve the pages up front so a full tmpfs cannot SIGBUS a worker.
    os.posix_fallocate(fd, 0, length)


class _PeerFdTable:
    """Own the read ends until the last in-flight poll has returned."""

    def __init__(self, size):
        self.fds = (ctypes.c_int * size)(*([-1] * size))

    def close(self):
        """Close all duplicated peer file descriptors owned by this table."""
        for rank, fd in enumerate(self.fds):
            if fd >= 0:
                self.fds[rank] = -1
                os.close(fd)

    __del__ = close


def _anonymous_fd(stack, length):
    """Create and register an anonymous shared-memory file descriptor of given
    length."""
    if hasattr(os, 'memfd_create'):
        fd = os.memfd_create('lmdeploy_dp_shm', os.MFD_CLOEXEC)
        stack.callback(os.close, fd)
    else:
        fd = stack.enter_context(tempfile.TemporaryFile(dir='/dev/shm')).fileno()
    _reserve(fd, length)
    return fd


def _pipe():
    """Create a non-blocking pipe pair for cross-thread wakeup
    notifications."""
    if hasattr(os, 'pipe2'):
        return os.pipe2(os.O_CLOEXEC)
    reader, writer = os.pipe()
    try:
        os.set_inheritable(reader, False)
        os.set_inheritable(writer, False)
    except BaseException:
        os.close(reader)
        os.close(writer)
        raise
    return reader, writer


def _send_fds(conn, message, fds):
    """Send a control message together with file descriptors over a Unix
    socket."""
    rights = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array('i', fds))]
    if conn.sendmsg([message], rights) != len(message):
        raise OSError('Short DP shared memory handshake')


def _recv_fds(conn, length, count):
    # recv_fds ignores flags on some Python versions. Install CLOEXEC atomically.
    """Receive a control message and expected count of file descriptors from a
    Unix socket."""
    fds = array.array('i')
    space = socket.CMSG_SPACE(count * fds.itemsize)
    message, ancillary, flags, _ = conn.recvmsg(length, space, socket.MSG_CMSG_CLOEXEC)
    for level, kind, data in ancillary:
        if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
            fds.frombytes(data)
    if len(message) != length or len(fds) != count or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
        for fd in fds:
            os.close(fd)
        raise OSError('Incomplete DP shared memory handshake')
    return message, fds


def _serve_fds(listener, token, memfd, reader, peers):
    """Collect one unique reader per rank before distributing any descriptor
    tables."""
    deadline = time.monotonic() + _SETUP_TIMEOUT
    size = len(peers.fds)
    connections = {}
    with ExitStack() as stack:
        for _ in range(size - 1):
            listener.settimeout(max(0, deadline - time.monotonic()))
            conn, _ = listener.accept()
            stack.enter_context(conn)
            conn.settimeout(max(0, deadline - time.monotonic()))
            message, (fd,) = _recv_fds(conn, len(token) + 4, 1)
            rank, = struct.unpack_from('<I', message, len(token))
            if message[:-4] != token or not 0 < rank < size or rank in connections:
                os.close(fd)
                raise OSError('Invalid DP shared memory token or rank')
            peers.fds[rank] = fd
            connections[rank] = conn

        readers = [reader, *peers.fds[1:]]
        for rank, conn in connections.items():
            conn.settimeout(max(0, deadline - time.monotonic()))
            _send_fds(conn, b'1', [memfd, *readers[:rank], *readers[rank + 1:]])


@contextmanager
def _anonymous_mapping(group, size, rank, length):
    """Exchange read ends only.

    Each writer belongs exclusively to its rank.
    """
    with ExitStack() as lifetime:
        peers = _PeerFdTable(size)
        lifetime.callback(peers.close)
        with ExitStack() as setup:
            endpoint = [None]
            if rank == 0:
                try:
                    memfd = _anonymous_fd(setup, length)
                    listener = setup.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET))
                    address = b'\x00lmdeploy_dp_shm_' + uuid.uuid4().hex.encode()
                    listener.bind(address)
                    listener.listen(size - 1)
                    endpoint[0] = (address, os.urandom(16))
                except Exception as exc:
                    logger.debug('Cannot create anonymous DP shared memory: %s', exc)
            dist.broadcast_object_list(endpoint, src=dist.get_global_rank(group, 0), group=group)
            if endpoint[0] is None:
                raise OSError('DP shared memory setup unavailable')
            address, token = endpoint[0]

            reader, writer = _pipe()
            lifetime.callback(os.close, writer)
            with ExitStack() as local_reader:
                local_reader.callback(os.close, reader)
                if rank == 0:
                    _serve_fds(listener, token, memfd, reader, peers)
                else:
                    conn = setup.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET))
                    conn.settimeout(_SETUP_TIMEOUT)
                    conn.connect(address)
                    _send_fds(conn, token + struct.pack('<I', rank), [reader])
                    local_reader.close()
                    _, fds = _recv_fds(conn, 1, size)
                    memfd = fds[0]
                    setup.callback(os.close, memfd)
                    peers.fds[:rank] = fds[1:rank + 1]
                    peers.fds[rank + 1:] = fds[rank + 1:]
            mapping = mmap.mmap(memfd, length, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            # mmap can own a duplicate fd. A library-load exception may keep
            # this frame alive in its traceback, so explicitly unwind it too.
            lifetime.callback(mapping.close)
        # The caller transfers the descriptors to a fully constructed channel
        # only on successful context exit. A failed load closes everything here.
        yield mapping, peers, writer
        lifetime.pop_all()


def _setup(group, size, *, broadcast=False):
    """Bootstrap the shared-memory ring and peer file descriptors across local
    ranks."""
    rank = dist.get_rank(group)
    try:
        if broadcast:
            enabled = envs.env_to_bool('LMDEPLOY_TP_SHM_BROADCAST', True)
        else:
            enabled = bool(envs.dp_shm_gather and envs.env_to_bool('LMDEPLOY_DP_SHM_GATHER', True))
    except ValueError:
        enabled = False
    identity = _local_identity()
    peers = [None] * size
    dist.all_gather_object(peers, (enabled, identity), group=group)
    if not all(on and info and all(info) for on, info in peers):
        return None
    # Abstract sockets require a common network namespace. Pipe liveness
    # depends on neither mount paths nor the identity of a numeric PID.
    if any(info[:2] != identity[:2] or info[4] != identity[4] for _, info in peers):
        return None

    channel = None
    try:
        with _anonymous_mapping(group, size, rank, _map_size(size)) as (mapping, peer_fds, writer):
            if rank == 0:
                struct.pack_into('=I', mapping, 8, size)
            factory = ShmBroadcastChannel if broadcast else ShmGatherChannel
            channel = factory(_load_library(), mapping, size, rank, peer_fds, writer)
    except Exception as exc:
        logger.debug('Cannot initialize DP shared memory: %s', exc)
    with ExitStack() as rollback:
        if channel is not None:
            del mapping, peer_fds
            rollback.callback(channel.close, notify_peers=False)
        dist.all_gather_object(peers, channel is not None, group=group)
        if all(peers):
            rollback.pop_all()
            return channel
    return None


def get_channel(group, size):
    """Negotiate once.

    A failed live channel must never switch transport locally.
    """
    try:
        channel = _channels[group]
    except KeyError:
        if size <= 1 or size != group.size():
            return None
        channel = _setup(group, size)
        if channel is not None:
            weakref.finalize(group, channel.close, notify_peers=False)
        _channels[group] = channel
    if channel is None:
        return None
    if channel.size != size:
        raise RuntimeError('DP shared-memory gather group size mismatch')
    # publish() checks the closed state under the lock, including a concurrent close.
    return channel


class _GatherWait(Coroutine):
    """Own a published round even before the task's first send(None).

    asyncio can throw CancelledError into an unstarted coroutine, bypassing every try/finally in its body. Only a
    successful read ends ownership.
    """

    __slots__ = ('_channel', '_coro')

    def __init__(self, channel, coro):
        self._channel = channel
        self._coro = coro

    @property
    def done(self):
        """Return whether the asynchronous shared-memory gather wait has
        completed."""
        return self._channel is None

    def __await__(self):
        return self

    def __next__(self):
        return self.send(None)

    def send(self, value):
        """Advance the wrapped gather coroutine with the provided value."""
        try:
            return self._coro.send(value)
        except StopIteration:
            self._channel = None
            raise

    def throw(self, *exc):
        """Forward an exception into the wrapped gather coroutine."""
        if self._channel is not None:
            self._channel.close()
        return self._coro.throw(*exc)

    def close(self):
        """Close the wrapped gather coroutine and release its waiter state."""
        if self._channel is not None:
            self._channel.close()
            self._coro.close()

    __del__ = close


class ShmGatherChannel:
    """A group-owned channel.

    Only the long wait runs on a background thread.
    """

    def __init__(self, lib, mapping, size, rank, peer_fds, writer):
        self.size = size
        self._rank = rank
        self._lib = lib
        self._peer_fds = peer_fds
        self._wfd = writer
        self._input = torch.empty(MAX_FIELDS, dtype=torch.int64, device='cpu')
        self._values = (ctypes.c_int64 * MAX_FIELDS).from_address(self._input.data_ptr())
        self._abort = ctypes.c_uint32()
        self._lock = threading.Lock()
        self._closed = False
        self._executor = None
        self._round = 0
        self._pending = False
        self.futex_wait_count = 0
        # Export the view last so a partially constructed channel cannot
        # prevent setup from closing the mmap. Native calls pin this view.
        self._mapping = (ctypes.c_char * len(mapping)).from_buffer(mapping)

    def publish(self, values, nfields, is_scalar):
        """Publish this rank's scalar or vector payload into the shared-memory
        slot."""
        with self._lock:
            if self._closed:
                raise RuntimeError('DP shared-memory gather channel is closed')
            if self._pending:
                raise RuntimeError('DP gather requires one outstanding round per live process group.')
            if self._round >= (1 << 63) - 1:
                raise OverflowError('DP shared-memory gather round counter exhausted')
            self._values[:nfields] = values
            shape = (self.size,) if is_scalar else (self.size, nfields)
            # Collect directly into fresh, packed storage with the input's dtype and device.
            output = self._input.new_empty(shape)
            self._pending = True
            self._round += 1
            self._lib.publish(self._mapping, self.size, self._rank, self._round, self._values, nfields, is_scalar)
            return output

    def _wait_futex(self, mapping, peer_fds, round_id, output, nfields):
        # Pin the descriptors as well as both buffers: cancellation must not
        # let the OS reuse a descriptor while a worker can still poll it.
        """Block on the native futex helper until all peers complete the
        current round."""
        return self._lib.wait_futex(mapping, self.size, round_id, output.data_ptr(), nfields,
                                    output.ndim == 1, ctypes.byref(self._abort), peer_fds.fds, _POLL_MS)

    def wait(self, output, nfields):
        """Start waiting asynchronously for all peers to publish the current
        gather round."""
        return _GatherWait(self, self._wait(output, nfields))

    async def _wait(self, output, nfields):
        """Await peer completion and copy gathered fields into the output
        buffer."""
        with self._lock:
            mapping = self._mapping
            if self._closed or mapping is None:
                raise asyncio.CancelledError
            round_id = self._round
        try:
            status = self._lib.wait_spin(mapping, self.size, round_id, _SPIN_US, output.data_ptr(), nfields,
                                         output.ndim == 1)
            if status == 0:
                loop = asyncio.get_running_loop()
                with self._lock:
                    # ctypes releases the GIL during spin. Close may have won
                    # that race, so check again before creating or submitting.
                    if self._closed or self._mapping is None:
                        raise asyncio.CancelledError
                    if self._executor is None:
                        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dp_futex')
                    self.futex_wait_count += 1
                    future = loop.run_in_executor(self._executor, self._wait_futex, mapping, self._peer_fds,
                                                  round_id, output, nfields)
                status = await future
            with self._lock:
                if self._closed or status == -1:
                    raise asyncio.CancelledError
                if status == -4:
                    raise RuntimeError('DP shared-memory gather schema mismatch across ranks')
                if status <= -2:
                    raise RuntimeError('DP shared-memory gather aborted: peer rank exited or closed')
                self._pending = False
            return output
        except BaseException:
            self.close()
            raise
        finally:
            # An exception traceback may outlive the cancelled task. Only an
            # in-flight executor job should still pin the view after close.
            mapping = None

    def close(self, *, notify_peers=True):
        """Close the shared-memory gather channel and optionally wake waiting
        peers."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            os.close(self._wfd)
            self._wfd = -1
            if self._mapping is not None:
                self._lib.abort_wait(self._mapping, ctypes.byref(self._abort), int(notify_peers))
            else:
                self._lib.set_abort(ctypes.byref(self._abort))
            self._peer_fds = None
            if self._executor is not None:
                self._executor.shutdown(wait=False, cancel_futures=True)
                self._executor = None
            # In-flight native calls retain their own references to the mapping.
            self._mapping = None
            self._pending = False


class ShmBroadcastChannel:
    """Single-stream 16-byte broadcast channel, independent of DP gather."""

    @staticmethod
    def create(group):
        """Create a broadcast channel for a local Gloo process group."""
        if not isinstance(group, dist.ProcessGroup) or group.size() <= 1 or dist.get_backend(group) != 'gloo':
            return None
        return _setup(group, group.size(), broadcast=True)

    def __init__(self, lib, mapping, size, rank, peer_fds, writer):
        self.rank = rank
        self._size = size
        self._round = 0
        self._abort = ctypes.c_uint32()
        self._lib = lib
        self._pending = False
        self._lock = threading.Lock()
        self._resources = ((ctypes.c_char * len(mapping)).from_buffer(mapping), peer_fds)
        # Also runs at interpreter exit. Closing our unique writer lets peers
        # drain already-published data and fail if they need another round.
        self._finalize = weakref.finalize(self, os.close, writer)

    def broadcast(self, packet: torch.Tensor):
        """Broadcast a contiguous 16-byte CPU tensor from rank 0 to peers."""
        if packet.device.type != 'cpu' or packet.nbytes != 16 or not packet.is_contiguous():
            raise ValueError('Expected a contiguous 16-byte CPU packet')
        with self._lock:
            if self._resources is None or self._pending:
                raise RuntimeError('Shared broadcast is closed or already in use')
            mapping, peers = self._resources
            self._pending = True
            self._round += 1
        try:
            if self._round >= 1 << 63:
                raise OverflowError('Shared broadcast round counter exhausted')
            status = self._lib.broadcast_pair(mapping, self._size, self.rank, self._round, packet.data_ptr(),
                                              ctypes.byref(self._abort), peers.fds, _SPIN_US, _POLL_MS)
            if status < 0:
                raise RuntimeError('Shared broadcast aborted: peer exited or channel closed')
        except BaseException:
            self.close()
            raise
        finally:
            # Pin mapping and fds while ctypes releases the GIL, even on concurrent close.
            mapping = peers = None
            with self._lock:
                self._pending = False

    def close(self, *, notify_peers=True):
        """Close the broadcast channel and optionally abort waiting peers."""
        with self._lock:
            if self._resources is not None:
                self._lib.abort_wait(self._resources[0], ctypes.byref(self._abort), int(notify_peers))
                self._resources = None
                self._finalize()
