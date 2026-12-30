# Copyright (c) OpenMMLab. All rights reserved.
"""Parallel byte-range loader for large DeepSeek-V4.1 Engram embedding tables.

Streams ``layers.{1,14}.engram.embed.{weight,scale}`` (91.55 GiB + 2.86 GiB each)
directly from local safetensors files or S3 (unsigned/signed, path-style) using
64-128 MiB parallel byte-range reads. All tensors are stored as raw ``uint8``
views (never numeric ``.copy_()`` on ``float8_e8m0fnu``).

Supports two placements:
- ``gpu``: row-sharded directly into HBM via bounded per-worker CPU staging buffers.
- ``cpu``: one shared table per host, backed by CUDA HOST_NUMA VMM, hugetlbfs, or
  an unlinked shm mapping. Each rank reads its own row range and parks the
  mapping across ``sleep(2)`` rebuilds if the table hasn't been modified.
"""

from __future__ import annotations

import atexit
import ctypes
import ctypes.util
import errno
import gc
import hashlib
import json
import math
import mmap
import os
import os.path as osp
import socket
import struct
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import torch
import torch.distributed as dist

from lmdeploy.pytorch import envs
from lmdeploy.utils import get_logger, get_runai_s3_credentials, get_runai_s3_endpoint

logger = get_logger('lmdeploy')

_MAX_HEADER_SIZE = 100 * 1024 * 1024
_DEFAULT_CHUNK_BYTES = 64 * 1024 * 1024
_SAFE_WEIGHTS_INDEX_NAME = 'model.safetensors.index.json'
_SAFE_WEIGHTS_NAME = 'model.safetensors'

_CUDA_HOST_REGISTER_PORTABLE = 0x01
_CUDA_HOST_REGISTER_MAPPED = 0x02
_CUDA_HOST_REGISTER_READ_ONLY = 0x08
_CUDA_HOST_REGISTER_UVA_RO = (
    _CUDA_HOST_REGISTER_PORTABLE | _CUDA_HOST_REGISTER_MAPPED | _CUDA_HOST_REGISTER_READ_ONLY
)
_ENGRAM_CPU_UVA_ENV = 'LMDEPLOY_ENGRAM_CPU_UVA'
_ENGRAM_GPU_PEER_ENV = 'LMDEPLOY_ENGRAM_GPU_PEER'
_CUDA_IPC_HANDLE_SIZE = 64
_CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 0x01
_CUDART_LOCK = threading.Lock()
_CUDART_LOADED = False
_CUDART_LIB: Any = None

_LOCAL_HOST_CPU_GROUP_LOCK = threading.Lock()
_LOCAL_HOST_CPU_GROUP_WORLD: Any = None
_LOCAL_HOST_CPU_GROUP_CACHE: dict[tuple[str, int], Any] = {}

_LOCAL_HOST_GPU_GROUP_LOCK = threading.Lock()
_LOCAL_HOST_GPU_GROUP_WORLD: Any = None
_LOCAL_HOST_GPU_GROUP_CACHE: dict[tuple[str, int], Any] = {}

_PERSISTENT_CACHE_LOCK = threading.Lock()
_PERSISTENT_CPU_SHM_LOCK = _PERSISTENT_CACHE_LOCK
_PERSISTENT_CPU_SHM_CACHE: dict[tuple[str, str, int, int], tuple[ShmTableHandle, int, int, int]] = {}


def _parse_env_bool(raw: str) -> bool:
    """Parse a boolean environment variable string."""
    return raw.strip().lower() not in ('0', 'false', 'no', 'off')


def _read_env_setting(attr_name: str, env_var: str, default: Any, parser):
    """Read an env setting from ``lmdeploy.pytorch.envs`` while honoring
    runtime ``os.environ`` overrides."""
    raw = os.getenv(env_var)
    initial_raw = envs.get_all_envs().get(env_var)
    if raw != initial_raw:
        return default if raw is None else parser(raw)
    if hasattr(envs, attr_name):
        return getattr(envs, attr_name)
    return default if raw is None else parser(raw)


def _cpu_uva_enabled() -> bool:
    """Return whether direct UVA host-memory mapping is enabled for CPU
    Engram."""
    return bool(_read_env_setting('engram_cpu_uva', _ENGRAM_CPU_UVA_ENV, True, _parse_env_bool))


def _gpu_peer_enabled() -> bool:
    """Return whether NVLink peer-memory sharing is enabled for GPU Engram."""
    return bool(_read_env_setting('engram_gpu_peer', _ENGRAM_GPU_PEER_ENV, True, _parse_env_bool))


def _load_cudart():
    """Lazily load ``libcudart`` for ``cudaHostRegister`` /
    ``cudaHostGetDevicePointer``."""
    global _CUDART_LOADED, _CUDART_LIB
    if _CUDART_LOADED:
        return _CUDART_LIB
    with _CUDART_LOCK:
        if _CUDART_LOADED:
            return _CUDART_LIB
        candidates: list[str] = ['libcudart.so', '/usr/local/cuda/lib64/libcudart.so']
        for pkg_name, lib_name in (('nvidia.cu13', 'libcudart.so.13'), ('nvidia.cuda_runtime', 'libcudart.so.12')):
            try:
                pkg = __import__(pkg_name, fromlist=['__path__'])
                for base in getattr(pkg, '__path__', ()):
                    candidates.append(osp.join(base, 'lib', lib_name))
            except Exception:
                pass
        found = ctypes.util.find_library('cudart')
        if found:
            candidates.append(found)
        lib = None
        for path in candidates:
            try:
                cand = ctypes.CDLL(path)
                cand.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
                cand.cudaHostRegister.restype = ctypes.c_int
                cand.cudaHostUnregister.argtypes = [ctypes.c_void_p]
                cand.cudaHostUnregister.restype = ctypes.c_int
                cand.cudaHostGetDevicePointer.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.c_void_p,
                    ctypes.c_uint,
                ]
                cand.cudaHostGetDevicePointer.restype = ctypes.c_int
                cand.cudaGetErrorString.argtypes = [ctypes.c_int]
                cand.cudaGetErrorString.restype = ctypes.c_char_p
                cand.cudaGetLastError.argtypes = []
                cand.cudaGetLastError.restype = ctypes.c_int
                # Optional CUDA IPC / raw allocation symbols for NVLink P2P fallback.
                for sym, argtypes in (
                    ('cudaMalloc', [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]),
                    ('cudaFree', [ctypes.c_void_p]),
                    ('cudaIpcGetMemHandle', [ctypes.c_void_p, ctypes.c_void_p]),
                    ('cudaIpcOpenMemHandle', [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]),
                    ('cudaIpcCloseMemHandle', [ctypes.c_void_p]),
                    ('cudaDeviceEnablePeerAccess', [ctypes.c_int, ctypes.c_uint]),
                ):
                    fn = getattr(cand, sym, None)
                    if fn is not None:
                        fn.argtypes = argtypes
                        fn.restype = ctypes.c_int
                lib = cand
                break
            except OSError:
                continue
        _CUDART_LIB = lib
        _CUDART_LOADED = True
        return _CUDART_LIB


class _CudaArrayView:
    """Zero-copy ``__cuda_array_interface__`` wrapper around a raw UVA pointer.

    PyTorch's ``torch.as_tensor`` rejects ``read_only=True`` in the interface tuple, so
    we pass ``False`` here even when ``cudaHostRegister`` uses ``READ_ONLY`` (``0x0B``).
    """

    def __init__(self, ptr: int, shape: tuple[int, ...], typestr: str = '|u1'):
        self.__cuda_array_interface__ = {
            'shape': shape,
            'typestr': typestr,
            'data': (int(ptr), False),
            'version': 3,
        }


@dataclass(frozen=True)
class TensorLocation:
    """Byte-range location of a single tensor inside a safetensors shard."""

    shard_name: str
    dtype: str
    shape: tuple[int, ...]
    data_start: int
    data_end: int

    @property
    def nbytes(self) -> int:
        """Return the byte length of the safetensors payload span."""
        return self.data_end - self.data_start


class ShmTableHandle:
    """Owns the ``mmap`` (and optional CUDA UVA registration) backing a
    ``/dev/shm`` table."""

    backend = 'shm'

    def __init__(self, mm: mmap.mmap | None, path: str, unlinked: bool = True):
        self._mm: mmap.mmap | None = mm
        self.path = path
        self.unlinked = unlinked
        self._cudart: Any = None
        self._registered_host_ptr: int | None = None
        self._registered_dev_ptr: int | None = None
        self._uva_device: torch.device | None = None
        self.uva_weight: torch.Tensor | None = None
        self.uva_scale: torch.Tensor | None = None
        self._cache_key: tuple[str, str, int, int] | None = None
        self._in_use: bool = False
        self._requested_backend = 'auto'
        self._shm_dir = '/dev/shm'
        self._scale_cols = 0
        self._weight_bytes: int = 0
        self._scale_offset: int = 0
        self._total_bytes: int = 0
        self._shm_pg: Any = None
        self._shm_rank: int = 0
        self._shm_world_size: int = 1

    @property
    def is_alive(self) -> bool:
        """Return whether the shared-memory mmap backing this handle is still
        open."""
        return self._mm is not None and not self._mm.closed

    def cpu_buffer(self):
        """Return a zero-copy uint8 CPU tensor view over the shared-memory
        mapping."""
        return torch.frombuffer(self._mm, dtype=torch.uint8)

    @property
    def has_uva(self) -> bool:
        """Return whether CUDA UVA views are registered for this shared-memory
        table."""
        return self.uva_weight is not None and self.uva_scale is not None

    def register_uva(
        self,
        weight_shape: tuple[int, int],
        scale_shape: tuple[int, int],
        scale_offset: int,
        total_bytes: int,
        device: torch.device | str | None = None,
    ) -> tuple[bool, float]:
        """Register the ``mmap`` with ``cudaHostRegister``
        (``mapped|portable|readonly``).

        Returns ``(registered, elapsed_seconds)``. On failure, logs a warning and leaves
        the handle usable for host-only ``cpu_sync`` fallback.
        """
        if self._mm is None:
            return False, 0.0
        if self.has_uva:
            return True, 0.0
        if self._registered_host_ptr is not None:
            if not self.unregister_uva():
                return False, 0.0
        if device is not None and torch.device(device).type != 'cuda':
            return False, 0.0
        if not torch.cuda.is_available():
            return False, 0.0
        cudart = _load_cudart()
        if cudart is None:
            logger.warning('Engram CPU UVA disabled: libcudart could not be loaded; falling back to CPU sync gather.')
            return False, 0.0

        cuda_dev = torch.device(device) if device is not None else torch.device('cuda', torch.cuda.current_device())
        if cuda_dev.index is None:
            cuda_dev = torch.device('cuda', torch.cuda.current_device())
        torch.cuda.set_device(cuda_dev)
        if not torch.cuda.is_initialized():
            _ = torch.empty(0, device=cuda_dev)

        buf_view = ctypes.c_char.from_buffer(self._mm)
        host_ptr = ctypes.addressof(buf_view)
        del buf_view

        t0 = time.perf_counter()
        rc = cudart.cudaHostRegister(
            ctypes.c_void_p(host_ptr),
            ctypes.c_size_t(total_bytes),
            ctypes.c_uint(_CUDA_HOST_REGISTER_UVA_RO),
        )
        elapsed = time.perf_counter() - t0
        if rc != 0:
            err = cudart.cudaGetErrorString(rc).decode('utf-8', errors='replace')
            if hasattr(cudart, 'cudaGetLastError'):
                cudart.cudaGetLastError()
            logger.warning(
                'Engram cudaHostRegister(%.2f GiB, 0x%x) failed (rc=%d: %s); falling back to CPU sync gather.',
                total_bytes / (1024**3),
                _CUDA_HOST_REGISTER_UVA_RO,
                rc,
                err,
            )
            return False, elapsed

        dev_ptr = ctypes.c_void_p(0)
        rc_dp = cudart.cudaHostGetDevicePointer(ctypes.byref(dev_ptr), ctypes.c_void_p(host_ptr), ctypes.c_uint(0))
        if rc_dp != 0 or not dev_ptr.value:
            err = cudart.cudaGetErrorString(rc_dp).decode('utf-8', errors='replace')
            cudart.cudaHostUnregister(ctypes.c_void_p(host_ptr))
            if hasattr(cudart, 'cudaGetLastError'):
                cudart.cudaGetLastError()
            logger.warning(
                'Engram cudaHostGetDevicePointer failed (rc=%d: %s); falling back to CPU sync gather.',
                rc_dp,
                err,
            )
            return False, elapsed

        try:
            uva_w = torch.as_tensor(_CudaArrayView(dev_ptr.value, weight_shape), device=cuda_dev)
            uva_s = torch.as_tensor(_CudaArrayView(dev_ptr.value + scale_offset, scale_shape), device=cuda_dev)
        except Exception as exc:
            cudart.cudaHostUnregister(ctypes.c_void_p(host_ptr))
            logger.warning('Engram UVA tensor wrap failed (%s); falling back to CPU sync gather.', exc)
            return False, elapsed

        self._cudart = cudart
        self._registered_host_ptr = host_ptr
        self._registered_dev_ptr = int(dev_ptr.value)
        self._uva_device = cuda_dev
        self.uva_weight = uva_w
        self.uva_scale = uva_s
        return True, elapsed

    def unregister_uva(self) -> bool:
        """Unregister CUDA UVA while keeping the underlying ``mmap`` alive
        (idempotent).

        Returns ``True`` when unregistered (or already unregistered), and ``False`` if
        ``cudaHostUnregister`` failed (preserving ``_registered_host_ptr`` for safe retry).
        """
        self.uva_weight = None
        self.uva_scale = None
        host_ptr = self._registered_host_ptr
        cudart = self._cudart
        uva_dev = self._uva_device
        if host_ptr is None or cudart is None:
            self._registered_host_ptr = None
            self._registered_dev_ptr = None
            self._cudart = None
            self._uva_device = None
            return True

        finalizing = sys is None or sys.is_finalizing()
        if not finalizing and torch is not None and torch.cuda.is_initialized():
            try:
                torch.cuda.synchronize(uva_dev)
            except Exception:
                pass
        try:
            rc = cudart.cudaHostUnregister(ctypes.c_void_p(host_ptr))
        except Exception as exc:
            if not finalizing and logger is not None:
                logger.warning('Engram cudaHostUnregister raised (%s); keeping registration state intact.', exc)
            return False

        if rc != 0:
            if not finalizing and logger is not None:
                err = cudart.cudaGetErrorString(rc).decode('utf-8', errors='replace')
                if hasattr(cudart, 'cudaGetLastError'):
                    cudart.cudaGetLastError()
                logger.warning(
                    'Engram cudaHostUnregister failed (rc=%d: %s); keeping registration state intact.',
                    rc,
                    err,
                )
            return False

        self._registered_host_ptr = None
        self._registered_dev_ptr = None
        self._cudart = None
        self._uva_device = None
        return True

    def close(self) -> None:
        """Unregister UVA (strictly before ``mm.close()``) and close the
        mapping (idempotent)."""
        if _PERSISTENT_CACHE_LOCK is not None:
            with _PERSISTENT_CACHE_LOCK:
                self._in_use = False
                cache_key = self._cache_key
                if cache_key is not None:
                    entry = _PERSISTENT_CPU_SHM_CACHE.get(cache_key)
                    if entry is not None and entry[0] is self:
                        _PERSISTENT_CPU_SHM_CACHE.pop(cache_key, None)
                    self._cache_key = None
        else:
            self._in_use = False
            self._cache_key = None

        finalizing = sys is None or sys.is_finalizing()
        unreg_ok = self.unregister_uva()
        if not unreg_ok and not finalizing:
            if logger is not None:
                logger.warning('Skipping Engram shm mmap close because cudaHostUnregister failed; retry close() later.')
            return

        mm = self._mm
        self._mm = None
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                if gc is not None:
                    gc.collect()
                try:
                    mm.close()
                except BufferError:
                    # Keep reference so a subsequent close() or GC finalizer completes closure.
                    self._mm = mm
                    if logger is not None:
                        logger.debug('Deferred closing Engram shm mmap because exported tensor views remain.')
        if not self.unlinked:
            self.unlinked = True
            try:
                os.unlink(self.path)
            except (FileNotFoundError, TypeError):
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_HUGE_PAGE = 2 * 1024**2
_NUMA_STRIPE = 2 * 1024**3
_FD_BATCH = 64
_HOST_NUMA = 3
_POSIX_FD = 1


def _align_up(value: int, alignment: int) -> int:
    """Round an integer value up to the nearest multiple of alignment."""
    return (value + alignment - 1) // alignment * alignment


def _online_numa_nodes() -> list[int]:
    """Parse the list of online NUMA node IDs from Linux sysfs."""
    try:
        with open('/sys/devices/system/node/online') as f:
            groups = f.read().strip().split(',')
        nodes = []
        for group in groups:
            lo, _, hi = group.partition('-')
            nodes.extend(range(int(lo), int(hi or lo) + 1))
        return nodes or [0]
    except (OSError, ValueError):
        return [0]


class _Location(ctypes.Structure):
    """Ctypes mapping of CUDA CUmemLocation for NUMA-aware host allocations."""
    _fields_ = [('type', ctypes.c_int), ('id', ctypes.c_int)]


class _AllocationProp(ctypes.Structure):
    # CUmemAllocationProp_v1, including zeroed win32HandleMetaData and allocFlags.
    """Ctypes mapping of CUDA CUmemAllocationProp for shareable allocations."""
    _fields_ = [('type', ctypes.c_int), ('requestedHandleTypes', ctypes.c_int), ('location', _Location),
                ('win32HandleMetaData', ctypes.c_void_p), ('allocFlags', ctypes.c_ubyte * 8)]


class _AccessDesc(ctypes.Structure):
    """Ctypes mapping of CUDA CUmemAccessDesc for device access permissions."""
    _fields_ = [('location', _Location), ('flags', ctypes.c_int)]


class _CuMemDriver:
    """CUDA driver VMM subset.

    Explicit signatures prevent 32-bit VA/size truncation.
    """

    def __init__(self):
        lib = ctypes.CDLL('libcuda.so.1')
        addr = ctypes.c_uint64
        size = ctypes.c_size_t
        ptr = ctypes.c_void_p
        integer = ctypes.c_int
        for name, args in {
            'cuMemGetAllocationGranularity': (ptr, ptr, integer),
            'cuMemCreate': (ptr, size, ptr, addr),
            'cuMemExportToShareableHandle': (ptr, addr, integer, addr),
            'cuMemImportFromShareableHandle': (ptr, ptr, integer),
            'cuMemAddressReserve': (ptr, size, size, addr, addr),
            'cuMemMap': (addr, size, size, addr, addr),
            'cuMemSetAccess': (addr, size, ptr, size),
            'cuMemUnmap': (addr, size),
            'cuMemAddressFree': (addr, size),
            'cuMemRelease': (addr,),
        }.items():
            fn = getattr(lib, name)
            fn.argtypes = args
            fn.restype = integer
            fn.errcheck = self._check
            setattr(self, name, fn)

    @staticmethod
    def _check(rc, fn, args):
        """Validate a CUDA driver API return code and raise on nonzero
        error."""
        if rc:
            raise RuntimeError(f'{fn.__name__} failed with CUresult={rc}')
        return rc


def _send_fds(conn: socket.socket, fds: list[int]):
    """Send batches of POSIX file descriptors over a Unix domain socket."""
    for start in range(0, len(fds), _FD_BATCH):
        batch = fds[start:start + _FD_BATCH]
        if socket.send_fds(conn, [bytes([len(batch)])], batch) != 1:
            raise OSError('short Engram FD transfer')


def _recv_fds(conn: socket.socket, count: int, resources: ExitStack) -> list[int]:
    """Receive expected POSIX file descriptors from a Unix socket into
    ExitStack."""
    received = []
    while len(received) < count:
        expected = min(count - len(received), _FD_BATCH)
        msg, fds, flags, _ = socket.recv_fds(conn, 1, expected)
        for fd in fds:
            resources.callback(os.close, fd)
        if flags & socket.MSG_CTRUNC or msg != bytes([expected]) or len(fds) != expected:
            raise OSError('incomplete Engram FD transfer')
        received.extend(fds)
    return received


class CuMemHostNumaHandle(ShmTableHandle):
    """A single CPU/GPU VA backed by striped, shareable HOST_NUMA
    allocations."""

    backend = 'cumem_numa'

    def __init__(self, driver, device, weight_bytes, scale_bytes):
        super().__init__(None, 'cuMem HOST_NUMA')
        self._driver = driver
        self._uva_device = device
        self._handles: list[int] = []
        self._mapped: list[tuple[int, int]] = []
        self._base_ptr = 0
        self._host_buffer = None
        self.weight_u8 = self.scale_u8 = None
        self._weight_bytes = weight_bytes
        nodes = _online_numa_nodes()
        granularity = ctypes.c_size_t()
        prop = _AllocationProp(1, _POSIX_FD, _Location(_HOST_NUMA, nodes[0]))
        driver.cuMemGetAllocationGranularity(ctypes.byref(granularity), ctypes.byref(prop), 0)
        self.granularity = max(granularity.value, _HUGE_PAGE)
        self._scale_offset = _align_up(weight_bytes, self.granularity)
        self._total_bytes = _align_up(self._scale_offset + scale_bytes, self.granularity)
        stripe = _align_up(_NUMA_STRIPE, self.granularity)
        self._chunks = [(offset, min(stripe, self._total_bytes - offset), nodes[i % len(nodes)])
                        for i, offset in enumerate(range(0, self._total_bytes, stripe))]

    @property
    def is_alive(self):
        """Return whether the CUDA NUMA host virtual mapping is currently
        active."""
        return self._base_ptr != 0 and self._host_buffer is not None

    def cpu_buffer(self):
        """Return a zero-copy uint8 CPU tensor view over the NUMA host
        buffer."""
        return torch.frombuffer(self._host_buffer, dtype=torch.uint8)

    def create(self, export: bool, resources: ExitStack) -> list[int]:
        """Allocate NUMA-striped shareable host memory chunks and export POSIX
        fds."""
        fds = []
        for _, size, node in self._chunks:
            prop = _AllocationProp(1, _POSIX_FD, _Location(_HOST_NUMA, node))
            h = ctypes.c_uint64()
            self._driver.cuMemCreate(ctypes.byref(h), size, ctypes.byref(prop), 0)
            self._handles.append(h.value)
            if export:
                fd = ctypes.c_int(-1)
                self._driver.cuMemExportToShareableHandle(ctypes.byref(fd), h.value, _POSIX_FD, 0)
                resources.callback(os.close, fd.value)
                fds.append(fd.value)
        return fds

    def import_fds(self, fds):
        """Import shared POSIX file descriptors into CUDA memory handles."""
        for fd in fds:
            h = ctypes.c_uint64()
            self._driver.cuMemImportFromShareableHandle(ctypes.byref(h), ctypes.c_void_p(fd), _POSIX_FD)
            self._handles.append(h.value)

    def map_views(self, weight_shape, scale_shape):
        """Map imported NUMA chunks into contiguous virtual address and tensor
        views."""
        if len(self._handles) != len(self._chunks):
            raise RuntimeError('Inconsistent number of Engram NUMA chunks')
        base = ctypes.c_uint64()
        self._driver.cuMemAddressReserve(ctypes.byref(base), self._total_bytes, self.granularity, 0, 0)
        self._base_ptr = base.value
        for (offset, size, node), h in zip(self._chunks, self._handles):
            addr = self._base_ptr + offset
            self._driver.cuMemMap(addr, size, 0, h, 0)
            self._mapped.append((addr, size))
            # Local GPU read only, host read/write (checkpoint streaming and online updates).
            access = (_AccessDesc * 2)(_AccessDesc(_Location(1, self._uva_device.index), 1),
                                       _AccessDesc(_Location(_HOST_NUMA, node), 3))
            self._driver.cuMemSetAccess(addr, size, access, len(access))
        self._host_buffer = (ctypes.c_uint8 * self._total_bytes).from_address(self._base_ptr)
        buf = self.cpu_buffer()
        self.weight_u8 = buf[:self._weight_bytes].view(weight_shape)
        end = self._scale_offset + scale_shape[0] * scale_shape[1]
        self.scale_u8 = buf[self._scale_offset:end].view(scale_shape)
        self.uva_weight = torch.as_tensor(_CudaArrayView(self._base_ptr, weight_shape), device=self._uva_device)
        self.uva_scale = torch.as_tensor(_CudaArrayView(self._base_ptr + self._scale_offset, scale_shape),
                                         device=self._uva_device)
        if (self.uva_weight.data_ptr() != self._base_ptr
                or self.uva_scale.data_ptr() != self._base_ptr + self._scale_offset):
            raise RuntimeError('cuMem Engram views must alias host storage')

    def unregister_uva(self):
        # VMM access is revoked by cuMemUnmap, never by cudaHostUnregister.
        """No-op UVA unregistration hook for NUMA-mapped cuMem allocations."""
        return True

    def close(self):
        """Unmap and release all CUDA NUMA host memory handles and address
        ranges."""
        if not hasattr(self, '_handles'):
            return
        evict_persistent_cpu_shm_handle(self._cache_key, self)
        self._in_use = False
        if self._mapped and not sys.is_finalizing() and torch.cuda.is_initialized():
            try:
                torch.cuda.synchronize(self._uva_device)
            except RuntimeError as exc:
                logger.warning('Engram VMM synchronization during close failed (%s)', exc)
        self.uva_weight = self.uva_scale = self.weight_u8 = self.scale_u8 = self._host_buffer = None
        # Attempt every release even if an earlier call failed. Retain failures for retry.
        def release(fn, *args):
            try:
                fn(*args)
                return True
            except Exception as exc:
                logger.warning('Engram VMM cleanup failed (%s)', exc)
                return False

        drv = self._driver
        self._mapped = [item for item in self._mapped if not release(drv.cuMemUnmap, *item)]
        if not self._mapped and self._base_ptr and release(drv.cuMemAddressFree, self._base_ptr, self._total_bytes):
            self._base_ptr = 0
        self._handles = [h for h in self._handles if not release(drv.cuMemRelease, h)]


def _try_cumem_numa(device, weight_shape, scale_shape, pg, rank, world_size, run_id):
    """Vote at each phase before starting any interdependent socket/driver
    work."""
    handle = None
    success = False
    # Linux abstract sockets vanish on close, including on exception or process exit.
    address = f'\0lmdeploy-engram-{os.getuid()}-{run_id}'
    try:
        with ExitStack() as resources:
            try:
                dev = torch.device(device or 'cuda')
                with torch.cuda.device(dev):
                    torch.cuda.init()
                    dev = torch.device('cuda', torch.cuda.current_device())
                    handle = CuMemHostNumaHandle(_CuMemDriver(), dev, math.prod(weight_shape), math.prod(scale_shape))
                    if rank == 0:
                        fds = handle.create(world_size > 1, resources)
                if world_size > 1:
                    sock = resources.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET))
                    sock.settimeout(10)
                    if rank == 0:
                        sock.bind(address)
                        sock.listen(world_size)
                ready = True
            except Exception as exc:
                logger.warning('Engram cuMem setup failed on rank %d (%s)', rank, exc)
                ready = False
            if not _gather_bool_consensus(ready, pg, world_size):
                return None

            try:
                if world_size > 1 and rank != 0:
                    sock.connect(address)
                connected = True
            except OSError as exc:
                logger.warning('Engram FD connection failed on rank %d (%s)', rank, exc)
                connected = False
            if not _gather_bool_consensus(connected, pg, world_size):
                return None

            try:
                if world_size > 1 and rank == 0:
                    for _ in range(world_size - 1):
                        with sock.accept()[0] as peer:
                            peer.settimeout(10)
                            cred = peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
                            if struct.unpack('3i', cred)[1] != os.getuid():
                                raise PermissionError('Engram FD peer UID mismatch')
                            _send_fds(peer, fds)
                with torch.cuda.device(dev):
                    if rank != 0:
                        handle.import_fds(_recv_fds(sock, len(handle._chunks), resources))
                    handle.map_views(weight_shape, scale_shape)
                mapped = True
            except Exception as exc:
                logger.warning('Engram cuMem mapping failed on rank %d (%s)', rank, exc)
                mapped = False
            success = _gather_bool_consensus(mapped, pg, world_size)
            return handle if success else None
    finally:
        if not success and handle is not None:
            handle.close()


def park_persistent_cpu_shm_handle(handle: ShmTableHandle) -> None:
    """Mark a cached frozen CPU ``ShmTableHandle`` as parked/reusable across
    ``sleep(2)``."""
    with _PERSISTENT_CACHE_LOCK:
        handle._in_use = False
        key = handle._cache_key
        if key is not None and handle.is_alive:
            if key not in _PERSISTENT_CPU_SHM_CACHE:
                _PERSISTENT_CPU_SHM_CACHE[key] = (
                    handle,
                    handle._weight_bytes,
                    handle._scale_offset,
                    handle._total_bytes,
                )


def evict_persistent_cpu_shm_handle(
    cache_key: tuple[str, str, int, int] | None,
    handle: ShmTableHandle | None = None,
) -> None:
    """Detach ``handle`` from ``_PERSISTENT_CPU_SHM_CACHE`` without closing it
    (e.g. on online mutation)."""
    with _PERSISTENT_CACHE_LOCK:
        key = cache_key or (handle._cache_key if handle is not None else None)
        if key is not None:
            entry = _PERSISTENT_CPU_SHM_CACHE.get(key)
            if entry is not None and (handle is None or entry[0] is handle):
                _PERSISTENT_CPU_SHM_CACHE.pop(key, None)
        if handle is not None:
            handle._cache_key = None


def release_persistent_cpu_shm_handle(
    cache_key: tuple[str, str, int, int] | None,
    handle: ShmTableHandle | None = None,
) -> None:
    """Remove and hard-close a cached CPU ``ShmTableHandle``."""
    target = handle
    with _PERSISTENT_CACHE_LOCK:
        if cache_key is not None:
            entry = _PERSISTENT_CPU_SHM_CACHE.get(cache_key)
            if entry is not None:
                cached_handle = entry[0]
                if handle is None:
                    if not cached_handle._in_use:
                        _PERSISTENT_CPU_SHM_CACHE.pop(cache_key, None)
                        cached_handle._cache_key = None
                        target = cached_handle
                elif cached_handle is handle:
                    _PERSISTENT_CPU_SHM_CACHE.pop(cache_key, None)
                    cached_handle._cache_key = None
        if target is not None:
            target._cache_key = None
            target._in_use = False
    if target is not None:
        target.close()


def clear_persistent_engram_shm_cache(*, include_in_use: bool = False) -> None:
    """Hard-close cached CPU ``/dev/shm`` Engram table handles (parked-only by
    default).

    When ``include_in_use=False`` (default), handles actively claimed by a live model
    (``handle._in_use is True``) are left untouched so releasing one model never closes
    another live model's mapping. Pass ``include_in_use=True`` only at process teardown.
    """
    to_close: list[ShmTableHandle] = []
    with _PERSISTENT_CACHE_LOCK:
        for key, entry in list(_PERSISTENT_CPU_SHM_CACHE.items()):
            handle = entry[0]
            if include_in_use or not handle._in_use:
                _PERSISTENT_CPU_SHM_CACHE.pop(key, None)
                handle._cache_key = None
                handle._in_use = False
                to_close.append(handle)
    for handle in to_close:
        handle.close()


atexit.register(clear_persistent_engram_shm_cache, include_in_use=True)


def _validate_shard_name(shard_name: str) -> None:
    """Validate a safetensors shard filename against path traversal."""
    if (not isinstance(shard_name, str) or not shard_name.endswith('.safetensors') or '\\' in shard_name
            or any(part in ('', '.', '..') for part in shard_name.split('/'))):
        raise ValueError(f'Unsafe safetensors shard name: {shard_name!r}')


def _parse_s3_uri(runai_uri: str, shard_name: str) -> tuple[str, str]:
    """Parse a RunAI S3 base URI and shard name into bucket and object key."""
    parsed = urlsplit(runai_uri)
    if parsed.scheme != 's3' or not parsed.netloc:
        raise ValueError(f'Invalid S3 URI: {runai_uri!r}')
    prefix = parsed.path.lstrip('/').rstrip('/')
    key = f'{prefix}/{shard_name}' if prefix else shard_name
    return parsed.netloc, key


def build_engram_s3_client(max_workers: int = 8):
    """Build a boto3 S3 client reusing LMDeploy's Run:ai S3 settings."""
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    endpoint = get_runai_s3_endpoint()
    region = os.getenv('AWS_DEFAULT_REGION') or os.getenv('AWS_REGION')
    access_key = None
    secret_key = None
    session_token = None
    try:
        creds = get_runai_s3_credentials()
    except ImportError:
        creds = None
    if creds is not None:
        endpoint = getattr(creds, 'endpoint', None) or endpoint
        region = getattr(creds, 'region_name', None) or region
        access_key = getattr(creds, 'access_key_id', None)
        secret_key = getattr(creds, 'secret_access_key', None)
        session_token = getattr(creds, 'session_token', None)

    cfg_kwargs: dict[str, Any] = {
        'max_pool_connections': max(32, max_workers * 2),
        'retries': {
            'max_attempts': 5,
            'mode': 'standard'
        },
    }
    if os.getenv('RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING') == '0':
        cfg_kwargs['s3'] = {'addressing_style': 'path'}
    if os.getenv('RUNAI_STREAMER_S3_UNSIGNED') == '1':
        cfg_kwargs['signature_version'] = UNSIGNED
        access_key = None
        secret_key = None
        session_token = None

    client_kwargs: dict[str, Any] = {'config': Config(**cfg_kwargs)}
    if endpoint:
        client_kwargs['endpoint_url'] = endpoint
    if region:
        client_kwargs['region_name'] = region
    if access_key is not None and secret_key is not None:
        client_kwargs['aws_access_key_id'] = access_key
        client_kwargs['aws_secret_access_key'] = secret_key
        if session_token is not None:
            client_kwargs['aws_session_token'] = session_token
    return boto3.client('s3', **client_kwargs)


def _read_s3_bytes(s3_client, bucket: str, key: str, start: int, length: int) -> bytes:
    """Read a byte range from an S3 object and return raw bytes."""
    if length == 0:
        return b''
    resp = s3_client.get_object(Bucket=bucket, Key=key, Range=f'bytes={start}-{start + length - 1}')
    body = resp['Body']
    try:
        data = body.read()
    finally:
        close_fn = getattr(body, 'close', None)
        if close_fn is not None:
            close_fn()
    if len(data) != length:
        raise EOFError(f'Short S3 read for s3://{bucket}/{key} [{start}, {start + length}): got {len(data)} bytes')
    return data


def _read_s3_into(s3_client, bucket: str, key: str, start: int, dst_mv: memoryview) -> None:
    """Stream a byte range from an S3 object directly into a memoryview."""
    length = len(dst_mv)
    if length == 0:
        return
    resp = s3_client.get_object(Bucket=bucket, Key=key, Range=f'bytes={start}-{start + length - 1}')
    body = resp['Body']
    try:
        readinto = getattr(body, 'readinto', None)
        offset = 0
        if readinto is not None:
            while offset < length:
                n = readinto(dst_mv[offset:])
                if not n:
                    break
                offset += n
        else:
            while offset < length:
                chunk = body.read(min(4 * 1024 * 1024, length - offset))
                if not chunk:
                    break
                end = offset + len(chunk)
                dst_mv[offset:end] = chunk
                offset = end
    finally:
        close_fn = getattr(body, 'close', None)
        if close_fn is not None:
            close_fn()
    if offset != length:
        raise EOFError(f'Short S3 read for s3://{bucket}/{key} [{start}, {start + length}): got {offset} bytes')


def _read_local_into(file_obj, start: int, dst_mv: memoryview, path: str) -> None:
    """Read a byte range from a local file object into a memoryview."""
    length = len(dst_mv)
    if length == 0:
        return
    file_obj.seek(start)
    offset = 0
    while offset < length:
        n = file_obj.readinto(dst_mv[offset:])
        if not n:
            break
        offset += n
    if offset != length:
        raise EOFError(f'Short file read for {path} [{start}, {start + length}): got {offset} bytes')


def read_safetensors_header(
    model_path: str,
    shard_name: str,
    runai_uri: str | None = None,
    s3_client=None,
) -> tuple[int, dict[str, Any]]:
    """Read and parse the 8-byte header length + JSON header of a safetensors
    shard."""
    _validate_shard_name(shard_name)
    if runai_uri is not None:
        bucket, key = _parse_s3_uri(runai_uri, shard_name)
        client = s3_client if s3_client is not None else build_engram_s3_client(max_workers=1)
        len_bytes = _read_s3_bytes(client, bucket, key, 0, 8)
        header_len = struct.unpack('<Q', len_bytes)[0]
        if header_len == 0 or header_len > _MAX_HEADER_SIZE:
            raise ValueError(f'Invalid safetensors header length {header_len} for s3://{bucket}/{key}')
        header_bytes = _read_s3_bytes(client, bucket, key, 8, header_len)
    else:
        shard_path = osp.join(model_path, shard_name)
        with open(shard_path, 'rb') as f:
            len_bytes = f.read(8)
            if len(len_bytes) != 8:
                raise EOFError(f'Truncated safetensors header length in {shard_path}')
            header_len = struct.unpack('<Q', len_bytes)[0]
            if header_len == 0 or header_len > _MAX_HEADER_SIZE:
                raise ValueError(f'Invalid safetensors header length {header_len} in {shard_path}')
            header_bytes = f.read(header_len)
            if len(header_bytes) != header_len:
                raise EOFError(f'Truncated safetensors header in {shard_path}')
    header = json.loads(header_bytes.decode('utf-8'))
    return 8 + header_len, header


def resolve_engram_tensor_locs(
    model_path: str,
    tensor_names: tuple[str, ...] | list[str],
    runai_uri: str | None = None,
    s3_client=None,
) -> dict[str, TensorLocation]:
    """Resolve absolute file/object byte offsets for each named tensor."""
    index_path = osp.join(model_path, _SAFE_WEIGHTS_INDEX_NAME)
    if osp.isfile(index_path):
        with open(index_path, encoding='utf-8') as f:
            weight_map = json.load(f)['weight_map']
        shard_by_name = {}
        for name in tensor_names:
            if name not in weight_map:
                raise KeyError(f'Tensor {name!r} not found in {index_path}')
            shard_by_name[name] = weight_map[name]
    else:
        shard_by_name = {name: _SAFE_WEIGHTS_NAME for name in tensor_names}

    headers_cache: dict[str, tuple[int, dict[str, Any]]] = {}
    locs: dict[str, TensorLocation] = {}
    for name in tensor_names:
        shard = shard_by_name[name]
        if shard not in headers_cache:
            headers_cache[shard] = read_safetensors_header(model_path, shard, runai_uri=runai_uri, s3_client=s3_client)
        data_base, header = headers_cache[shard]
        if name not in header:
            raise KeyError(f'Tensor {name!r} missing from header of shard {shard!r}')
        meta = header[name]
        rel_start, rel_end = meta['data_offsets']
        locs[name] = TensorLocation(
            shard_name=shard,
            dtype=meta['dtype'],
            shape=tuple(int(x) for x in meta['shape']),
            data_start=data_base + int(rel_start),
            data_end=data_base + int(rel_end),
        )
    return locs


def unwrap_dist_group(tp_group, prefer_cpu: bool = False):
    """Extract ``(ProcessGroup | None, world_size, rank)`` from a group or
    ``DistGroup``."""
    if tp_group is None:
        return None, 1, 0
    if hasattr(tp_group, 'gpu_group') and hasattr(tp_group, 'rank'):
        pg = (tp_group.cpu_group
              if (prefer_cpu and getattr(tp_group, 'cpu_group', None) is not None) else tp_group.gpu_group)
        if pg is None:
            return None, 1, 0
        ws = getattr(tp_group, 'world_size', None)
        if ws is None:
            ws = dist.get_world_size(group=pg) if dist.is_initialized() else 1
        ws_int = int(ws)
        rank = int(tp_group.rank) if ws_int > 1 else 0
        return pg, ws_int, rank
    if not dist.is_initialized():
        return None, 1, 0
    return tp_group, dist.get_world_size(group=tp_group), dist.get_rank(group=tp_group)


def _read_host_shm_namespace(shm_dir: str) -> tuple[str, int]:
    """Identify this rank's host + ``shm_dir`` filesystem namespace ``(boot_id,
    st_dev)``."""
    boot_id = ''
    try:
        with open('/proc/sys/kernel/random/boot_id', encoding='utf-8') as f:
            boot_id = f.read().strip()
    except OSError:
        boot_id = ''
    if not boot_id:
        boot_id = socket.gethostname()
    os.makedirs(shm_dir, exist_ok=True)
    st_dev = int(os.stat(shm_dir).st_dev)
    return (boot_id, st_dev)


def _get_world_cpu_group():
    """Return a full-world Gloo group when available, else
    ``dist.group.WORLD``."""
    try:
        from lmdeploy.pytorch.distributed import get_dist_manager
        dist_ctx = get_dist_manager().current_context()
        cpu_pg = getattr(dist_ctx, 'cpu_group', None)
        if cpu_pg is not None and dist.get_world_size(group=cpu_pg) == dist.get_world_size():
            return cpu_pg
    except Exception:
        pass
    return dist.group.WORLD


def clear_local_host_cpu_group_cache() -> None:
    """Drop cached intra-node Gloo subgroup references (for tests or dist
    teardown)."""
    global _LOCAL_HOST_CPU_GROUP_WORLD
    with _LOCAL_HOST_CPU_GROUP_LOCK:
        _LOCAL_HOST_CPU_GROUP_WORLD = None
        _LOCAL_HOST_CPU_GROUP_CACHE.clear()


def clear_local_host_gpu_group_cache() -> None:
    """Drop cached intra-node NCCL subgroup references (for tests or dist
    teardown)."""
    global _LOCAL_HOST_GPU_GROUP_WORLD
    with _LOCAL_HOST_GPU_GROUP_LOCK:
        _LOCAL_HOST_GPU_GROUP_WORLD = None
        _LOCAL_HOST_GPU_GROUP_CACHE.clear()


def get_local_host_gpu_group(shm_dir: str = '/dev/shm', fallback_group=None):
    """Return a cached intra-node NCCL subgroup for ranks sharing ``(boot_id,
    shm_dir.st_dev)``.

    Must be called collectively by all global ranks when ``torch.distributed`` is initialized
    with ``world_size > 1``. Reuses ``dist.group.WORLD`` when single-node NCCL.
    """
    global _LOCAL_HOST_GPU_GROUP_WORLD
    if not dist.is_initialized():
        return fallback_group
    global_ws = dist.get_world_size()
    if global_ws <= 1:
        return fallback_group

    ns_key = _read_host_shm_namespace(shm_dir)
    world_obj = dist.group.WORLD
    with _LOCAL_HOST_GPU_GROUP_LOCK:
        if _LOCAL_HOST_GPU_GROUP_WORLD is not world_obj:
            _LOCAL_HOST_GPU_GROUP_WORLD = world_obj
            _LOCAL_HOST_GPU_GROUP_CACHE.clear()
        cached = _LOCAL_HOST_GPU_GROUP_CACHE.get(ns_key)
        if cached is not None:
            try:
                if dist.get_world_size(group=cached) >= 1:
                    return cached
            except Exception:
                _LOCAL_HOST_GPU_GROUP_CACHE.pop(ns_key, None)

    world_pg = _get_world_cpu_group()
    gathered: list[tuple[str, int] | None] = [None] * global_ws
    dist.all_gather_object(gathered, ns_key, group=world_pg)

    groups_by_ns: dict[tuple[str, int], list[int]] = {}
    for global_rank, key in enumerate(gathered):
        assert key is not None
        groups_by_ns.setdefault(key, []).append(global_rank)
    rank_groups = sorted((sorted(ranks) for ranks in groups_by_ns.values()), key=lambda g: g[0])

    if len(rank_groups) == 1 and dist.get_backend(world_obj) == 'nccl':
        cur_subgroup = world_obj
    else:
        cur_subgroup, _ = dist.new_subgroups_by_enumeration(rank_groups, backend='nccl')
    with _LOCAL_HOST_GPU_GROUP_LOCK:
        _LOCAL_HOST_GPU_GROUP_WORLD = world_obj
        _LOCAL_HOST_GPU_GROUP_CACHE[ns_key] = cur_subgroup
    return cur_subgroup


def check_intra_node_nvlink_p2p(
    device: torch.device | str | None = None,
    shm_dir: str = '/dev/shm',
) -> tuple[bool, int]:
    """Return ``(peer_p2p_ok, local_world_size)`` agreed across the intra-node
    host group."""
    if not _gpu_peer_enabled() or not torch.cuda.is_available() or not dist.is_initialized():
        return False, 1
    if dist.get_world_size() <= 1:
        return False, 1
    local_cpu_pg = get_local_host_cpu_group(shm_dir=shm_dir)
    if local_cpu_pg is None:
        return False, 1
    local_ws = dist.get_world_size(group=local_cpu_pg)
    if local_ws <= 1:
        return False, local_ws

    dev = torch.device(device) if device is not None else None
    if dev is not None and dev.type == 'cuda' and dev.index is not None:
        dev_idx = dev.index
    else:
        dev_idx = torch.cuda.current_device()

    dev_ids: list[int | None] = [None] * local_ws
    dist.all_gather_object(dev_ids, int(dev_idx), group=local_cpu_pg)
    distinct = len(set(dev_ids)) == local_ws and all(d is not None for d in dev_ids)
    local_ok = False
    if distinct:
        try:
            p2p_ok = all(torch.cuda.can_device_access_peer(dev_idx, int(peer_d))
                         for peer_d in dev_ids if peer_d is not None and int(peer_d) != dev_idx)
        except Exception:
            p2p_ok = False
        has_symm_or_ipc = False
        try:
            import torch.distributed._symmetric_memory as _symm_mem

            has_symm_or_ipc = _symm_mem is not None
        except Exception:
            has_symm_or_ipc = _load_cudart() is not None
        local_ok = bool(p2p_ok and has_symm_or_ipc)
    agreed = _gather_bool_consensus(local_ok, local_cpu_pg, local_ws)
    return agreed, local_ws


@dataclass
class PeerTableHandle:
    """Owns a symmetric-memory or CUDA-IPC peer-mapped HBM Engram shard across
    intra-node GPUs."""

    storage: torch.Tensor | None
    symm_hdl: Any
    w_ptrs: torch.Tensor | None
    s_ptrs: torch.Tensor | None
    starts: torch.Tensor | None
    peer_gpu_pg: Any = None
    peer_cpu_pg: Any = None
    peer_rank: int = 0
    peer_world_size: int = 1
    part_rows: int = 0
    weight_bytes: int = 0
    scale_offset: int = 0
    device: torch.device | None = None
    backend: str = 'symm_mem'
    _ipc_local_ptr: int = 0
    _ipc_peer_ptrs: list[int] = field(default_factory=list)
    _ipc_cudart: Any = None
    _closed: bool = False

    @property
    def is_ready(self) -> bool:
        """Return whether NVLink peer weight and scale pointer tables are
        ready."""
        return (not self._closed and self.w_ptrs is not None and self.s_ptrs is not None
                and self.starts is not None)

    def barrier(self) -> None:
        """Synchronize all ranks participating in the peer Engram table
        handle."""
        if self._closed:
            return
        if self.symm_hdl is not None:
            self.symm_hdl.barrier()
            return
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            if self.device is not None and self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            else:
                torch.cuda.synchronize()
        if self.peer_cpu_pg is not None and self.peer_world_size > 1 and dist.is_initialized():
            dist.barrier(group=self.peer_cpu_pg)

    def close(self, *, barrier: bool = False) -> None:
        """Release symmetric peer memory allocations and pointer tables."""
        if self._closed:
            return
        finalizing = getattr(sys, 'is_finalizing', lambda: False)()
        if not finalizing and torch.cuda.is_available() and torch.cuda.is_initialized():
            try:
                if self.device is not None and self.device.type == 'cuda':
                    torch.cuda.synchronize(self.device)
                else:
                    torch.cuda.synchronize()
            except Exception:
                pass
        self._closed = True
        self.w_ptrs = None
        self.s_ptrs = None
        self.starts = None
        if self.backend == 'cuda_ipc' and self._ipc_cudart is not None and not finalizing:
            lib = self._ipc_cudart
            for ptr in self._ipc_peer_ptrs:
                try:
                    lib.cudaIpcCloseMemHandle(ctypes.c_void_p(ptr))
                except Exception:
                    pass
            self._ipc_peer_ptrs.clear()
        if barrier and not finalizing and self.peer_cpu_pg is not None and self.peer_world_size > 1:
            if dist.is_initialized():
                try:
                    dist.barrier(group=self.peer_cpu_pg)
                except Exception:
                    pass
        self.symm_hdl = None
        self.storage = None
        if self.backend == 'cuda_ipc' and self._ipc_cudart is not None and not finalizing:
            if self._ipc_local_ptr:
                try:
                    self._ipc_cudart.cudaFree(ctypes.c_void_p(self._ipc_local_ptr))
                except Exception:
                    pass
                self._ipc_local_ptr = 0

    def __del__(self) -> None:
        try:
            self.close(barrier=False)
        except Exception:
            pass


def _peer_vote_ok(local_ok: bool, peer_pg: Any, device: torch.device | None = None) -> bool:
    """Collectively vote across peers with ``MIN`` all-reduce; True iff every
    peer succeeded."""
    if peer_pg is None or not dist.is_initialized():
        return bool(local_ok)
    if dist.get_world_size(group=peer_pg) <= 1:
        return bool(local_ok)
    use_cpu = True
    try:
        use_cpu = dist.get_backend(peer_pg) == 'gloo'
    except Exception:
        use_cpu = device is None or torch.device(device).type != 'cuda'
    vote_device = torch.device('cpu') if (use_cpu or device is None) else torch.device(device)
    vote = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device=vote_device)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=peer_pg)
    return vote.item() == 1


def _build_peer_pointer_tensors(
    raw_ptrs: list[int],
    part_rows: int,
    scale_offset: int,
    target_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build power-of-2 padded ``(w_ptrs, s_ptrs, starts)`` int64 device
    tensors for Triton peer gather."""
    world_size = len(raw_ptrs)
    padded = 1 << max(0, (world_size - 1).bit_length())
    int64_max = torch.iinfo(torch.int64).max
    w_ptrs_list: list[int] = []
    s_ptrs_list: list[int] = []
    starts_list: list[int] = []
    for r in range(padded):
        if r < world_size:
            w_ptrs_list.append(int(raw_ptrs[r]))
            s_ptrs_list.append(int(raw_ptrs[r]) + scale_offset)
            starts_list.append(r * part_rows)
        else:
            w_ptrs_list.append(0)
            s_ptrs_list.append(0)
            starts_list.append(int64_max)
    w_ptrs_t = torch.tensor(w_ptrs_list, dtype=torch.int64, device=target_device)
    s_ptrs_t = torch.tensor(s_ptrs_list, dtype=torch.int64, device=target_device)
    starts_t = torch.tensor(starts_list, dtype=torch.int64, device=target_device)
    return w_ptrs_t, s_ptrs_t, starts_t


def allocate_and_connect_peer_shard(
    part_rows: int,
    head_dim: int,
    scale_cols: int,
    device: torch.device | str,
    peer_gpu_pg,
    peer_cpu_pg,
    rank: int,
    world_size: int,
) -> tuple[torch.Tensor, torch.Tensor, PeerTableHandle]:
    """Allocate one rank's HBM Engram shard and map all intra-node peer shards
    over NVLink."""
    target_device = torch.device(device)
    if target_device.type == 'cuda' and target_device.index is None:
        target_device = torch.device('cuda', torch.cuda.current_device())
    weight_bytes = part_rows * head_dim
    scale_bytes = part_rows * scale_cols
    scale_offset = ((weight_bytes + 255) // 256) * 256
    total_bytes = max(256, ((scale_offset + scale_bytes + 255) // 256) * 256)

    peer_sync_pg = peer_cpu_pg if peer_cpu_pg is not None else peer_gpu_pg

    def _peer_bool_consensus(flag: bool) -> bool:
        val = bool(flag)
        if peer_sync_pg is not None and world_size > 1 and dist.is_initialized():
            gathered: list[bool] = [False] * world_size
            dist.all_gather_object(gathered, val, group=peer_sync_pg)
            return all(gathered)
        return val

    # Primary path: PyTorch symmetric memory (verified bit-exact & CUDA-graph safe on 8xH200 SM90).
    symm_storage: torch.Tensor | None = None
    symm_hdl: Any = None
    symm_ptrs: list[int] | None = None
    local_empty_ok = False
    symm_mem = None
    try:
        import torch.distributed._symmetric_memory as _symm_mem
        symm_mem = _symm_mem
        with torch.cuda.device(target_device):
            symm_storage = symm_mem.empty((total_bytes, ), dtype=torch.uint8, device=target_device)
        local_empty_ok = True
    except Exception as exc:
        logger.warning('Engram symmetric-memory alloc failed on rank %d (%s); checking CUDA IPC fallback.',
                       rank, exc)
        symm_storage = None
        local_empty_ok = False

    local_symm_ok = False
    if _peer_bool_consensus(local_empty_ok):
        assert symm_mem is not None and symm_storage is not None
        try:
            with torch.cuda.device(target_device):
                symm_hdl = symm_mem.rendezvous(symm_storage, group=peer_gpu_pg)
                symm_hdl.barrier()
            cand_ptrs = [int(p) for p in symm_hdl.buffer_ptrs]
            if len(cand_ptrs) == world_size and all(p != 0 for p in cand_ptrs):
                symm_ptrs = cand_ptrs
                local_symm_ok = True
        except Exception as exc:
            logger.warning('Engram symmetric-memory rendezvous failed on rank %d (%s); checking CUDA IPC fallback.',
                           rank, exc)
            symm_hdl = None
            symm_ptrs = None
            local_symm_ok = False
    else:
        symm_storage = None

    if _peer_bool_consensus(local_symm_ok):
        assert symm_storage is not None and symm_hdl is not None and symm_ptrs is not None
        w_ptrs_t, s_ptrs_t, starts_t = _build_peer_pointer_tensors(symm_ptrs, part_rows, scale_offset, target_device)
        handle = PeerTableHandle(
            storage=symm_storage,
            symm_hdl=symm_hdl,
            w_ptrs=w_ptrs_t,
            s_ptrs=s_ptrs_t,
            starts=starts_t,
            peer_gpu_pg=peer_gpu_pg,
            peer_cpu_pg=peer_sync_pg,
            peer_rank=rank,
            peer_world_size=world_size,
            part_rows=part_rows,
            weight_bytes=weight_bytes,
            scale_offset=scale_offset,
            device=target_device,
            backend='symm_mem',
        )
        weight_u8 = symm_storage[:weight_bytes].view(part_rows, head_dim)
        scale_u8 = symm_storage[scale_offset:scale_offset + scale_bytes].view(part_rows, scale_cols)
        return weight_u8, scale_u8, handle

    # Release partial symmetric allocation if another peer failed before trying CUDA IPC fallback.
    symm_hdl = None
    symm_storage = None

    # Fallback path: raw cudaMalloc + cudaIpcGetMemHandle / cudaIpcOpenMemHandle over NVLink P2P.
    cudart = _load_cudart()
    local_ptr = ctypes.c_void_p(0)
    peer_ptrs_opened: list[int] = []
    dev_ctx = torch.cuda.device(target_device) if target_device.type == 'cuda' else nullcontext()
    try:
        ipc_prep_exc: Exception | None = None
        dev_idx = 0
        my_ipc: tuple[int, bytes] | None = None
        try:
            if cudart is None or not hasattr(cudart, 'cudaMalloc') or not hasattr(cudart, 'cudaIpcGetMemHandle'):
                raise RuntimeError(
                    'Engram GPU peer sharding requires torch.distributed._symmetric_memory or CUDA IPC.'
                )
            dev_idx = (
                target_device.index
                if target_device.index is not None
                else (torch.cuda.current_device() if target_device.type == 'cuda' else 0)
            )
            with dev_ctx:
                rc = cudart.cudaMalloc(ctypes.byref(local_ptr), ctypes.c_size_t(total_bytes))
                if rc != 0 or not local_ptr.value:
                    raise RuntimeError(f'cudaMalloc({total_bytes}) failed with rc={rc}')
                handle_buf = ctypes.create_string_buffer(_CUDA_IPC_HANDLE_SIZE)
                rc = cudart.cudaIpcGetMemHandle(handle_buf, local_ptr)
                if rc != 0:
                    raise RuntimeError(f'cudaIpcGetMemHandle failed with rc={rc}')
                my_ipc = (dev_idx, handle_buf.raw)
        except Exception as exc:
            ipc_prep_exc = exc
        if not _peer_vote_ok(ipc_prep_exc is None, peer_sync_pg, target_device):
            if ipc_prep_exc is not None:
                raise ipc_prep_exc
            raise RuntimeError('Peer rank failed CUDA IPC buffer allocation for Engram shard.')

        all_ipc: list[tuple[int, bytes] | None] = [None] * world_size
        if peer_sync_pg is not None and world_size > 1 and dist.is_initialized():
            dist.all_gather_object(all_ipc, my_ipc, group=peer_sync_pg)
        else:
            all_ipc[0] = my_ipc

        ipc_open_exc: Exception | None = None
        try:
            with dev_ctx:
                raw_ptrs: list[int] = []
                for r, item in enumerate(all_ipc):
                    assert item is not None
                    peer_dev, peer_handle_bytes = item
                    if r == rank:
                        raw_ptrs.append(int(local_ptr.value))
                        continue
                    if peer_dev != dev_idx:
                        # Ignore cudaErrorPeerAccessAlreadyEnabled (rc=704).
                        cudart.cudaDeviceEnablePeerAccess(ctypes.c_int(peer_dev), ctypes.c_uint(0))
                        cudart.cudaGetLastError()
                    p_ptr = ctypes.c_void_p(0)
                    p_buf = ctypes.create_string_buffer(peer_handle_bytes, _CUDA_IPC_HANDLE_SIZE)
                    rc = cudart.cudaIpcOpenMemHandle(
                        ctypes.byref(p_ptr),
                        p_buf,
                        ctypes.c_uint(_CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS),
                    )
                    if rc != 0 or not p_ptr.value:
                        raise RuntimeError(f'cudaIpcOpenMemHandle(peer={r}) failed with rc={rc}')
                    peer_ptrs_opened.append(int(p_ptr.value))
                    raw_ptrs.append(int(p_ptr.value))

                storage = torch.as_tensor(_CudaArrayView(int(local_ptr.value), (total_bytes, )), device=target_device)
                w_ptrs_t, s_ptrs_t, starts_t = _build_peer_pointer_tensors(
                    raw_ptrs, part_rows, scale_offset, target_device
                )
        except Exception as exc:
            ipc_open_exc = exc
        if not _peer_vote_ok(ipc_open_exc is None, peer_sync_pg, target_device):
            if ipc_open_exc is not None:
                raise ipc_open_exc
            raise RuntimeError('Peer rank failed opening CUDA IPC handles for Engram shard.')
        if peer_sync_pg is not None and world_size > 1 and dist.is_initialized():
            dist.barrier(group=peer_sync_pg)
    except BaseException:
        if cudart is not None:
            for ptr in peer_ptrs_opened:
                try:
                    cudart.cudaIpcCloseMemHandle(ctypes.c_void_p(ptr))
                except Exception:
                    pass
            if local_ptr.value:
                try:
                    cudart.cudaFree(local_ptr)
                except Exception:
                    pass
        raise

    handle = PeerTableHandle(
        storage=storage,
        symm_hdl=None,
        w_ptrs=w_ptrs_t,
        s_ptrs=s_ptrs_t,
        starts=starts_t,
        peer_gpu_pg=peer_gpu_pg,
        peer_cpu_pg=peer_sync_pg,
        peer_rank=rank,
        peer_world_size=world_size,
        part_rows=part_rows,
        weight_bytes=weight_bytes,
        scale_offset=scale_offset,
        device=target_device,
        backend='cuda_ipc',
        _ipc_local_ptr=int(local_ptr.value),
        _ipc_peer_ptrs=peer_ptrs_opened,
        _ipc_cudart=cudart,
    )
    weight_u8 = storage[:weight_bytes].view(part_rows, head_dim)
    scale_u8 = storage[scale_offset:scale_offset + scale_bytes].view(part_rows, scale_cols)
    return weight_u8, scale_u8, handle


def get_local_host_cpu_group(shm_dir: str = '/dev/shm', fallback_group=None):
    """Return a cached intra-node Gloo subgroup for ranks sharing ``(boot_id,
    shm_dir.st_dev)``.

    Must be called collectively by all global ranks when ``torch.distributed`` is initialized
    with ``world_size > 1``. Returns ``fallback_group`` when distributed is uninitialized or
    single-rank.
    """
    global _LOCAL_HOST_CPU_GROUP_WORLD
    if not dist.is_initialized():
        return fallback_group
    global_ws = dist.get_world_size()
    if global_ws <= 1:
        return fallback_group

    ns_key = _read_host_shm_namespace(shm_dir)
    world_obj = dist.group.WORLD
    with _LOCAL_HOST_CPU_GROUP_LOCK:
        if _LOCAL_HOST_CPU_GROUP_WORLD is not world_obj:
            _LOCAL_HOST_CPU_GROUP_WORLD = world_obj
            _LOCAL_HOST_CPU_GROUP_CACHE.clear()
        cached = _LOCAL_HOST_CPU_GROUP_CACHE.get(ns_key)
        if cached is not None:
            try:
                if dist.get_world_size(group=cached) >= 1:
                    return cached
            except Exception:
                _LOCAL_HOST_CPU_GROUP_CACHE.pop(ns_key, None)

    world_pg = _get_world_cpu_group()
    gathered: list[tuple[str, int] | None] = [None] * global_ws
    dist.all_gather_object(gathered, ns_key, group=world_pg)

    groups_by_ns: dict[tuple[str, int], list[int]] = {}
    for global_rank, key in enumerate(gathered):
        assert key is not None
        groups_by_ns.setdefault(key, []).append(global_rank)
    rank_groups = sorted((sorted(ranks) for ranks in groups_by_ns.values()), key=lambda g: g[0])

    cur_subgroup, _ = dist.new_subgroups_by_enumeration(rank_groups, backend='gloo')
    with _LOCAL_HOST_CPU_GROUP_LOCK:
        _LOCAL_HOST_CPU_GROUP_WORLD = world_obj
        _LOCAL_HOST_CPU_GROUP_CACHE[ns_key] = cur_subgroup
    return cur_subgroup


def _broadcast_run_id(pg, rank: int, world_size: int) -> str:
    """Generate and broadcast a unique run identifier across distributed
    ranks."""
    if pg is None or world_size <= 1:
        return uuid.uuid4().hex[:12]
    obj = [uuid.uuid4().hex[:12] if rank == 0 else None]
    src = 0 if pg is dist.group.WORLD else dist.get_global_rank(pg, 0)
    dist.broadcast_object_list(obj, src=src, group=pg)
    assert isinstance(obj[0], str)
    return obj[0]


def _resolve_chunk_bytes(chunk_bytes: int | None) -> int:
    """Resolve the I/O streaming chunk size in bytes from args or env."""
    if chunk_bytes is not None:
        if chunk_bytes <= 0:
            raise ValueError(f'chunk_bytes must be positive, got {chunk_bytes}')
        return chunk_bytes
    env_mb = _read_env_setting('engram_chunk_mb', 'LMDEPLOY_ENGRAM_CHUNK_MB', None, lambda s: s.strip())
    if env_mb is not None and env_mb != '':
        mb_val = int(env_mb)
        if mb_val > 0:
            return mb_val * 1024 * 1024
    return _DEFAULT_CHUNK_BYTES


def _resolve_max_workers(max_workers: int | None, runai_config: dict | None, is_s3: bool) -> int:
    """Resolve the thread-pool worker count for streaming Engram shards."""
    if max_workers is not None:
        return max(1, int(max_workers))
    if runai_config and runai_config.get('concurrency') is not None:
        return max(1, min(16, int(runai_config['concurrency'])))
    return 8 if is_s3 else 8


def _make_range_tasks(
    loc: TensorLocation,
    row_start: int,
    row_end: int,
    row_bytes: int,
    chunk_bytes: int,
) -> list[tuple[int, int, int]]:
    """Return ``(file_offset, rel_dst_offset, length)`` tuples covering
    ``[row_start, row_end)``."""
    if row_end <= row_start or row_bytes == 0:
        return []
    aligned_chunk = max(row_bytes, (chunk_bytes // row_bytes) * row_bytes)
    byte_start = row_start * row_bytes
    byte_end = row_end * row_bytes
    tasks: list[tuple[int, int, int]] = []
    cur = byte_start
    while cur < byte_end:
        length = min(aligned_chunk, byte_end - cur)
        tasks.append((loc.data_start + cur, cur - byte_start, length))
        cur += length
    return tasks


def _stream_ranges_into_cpu(
    model_path: str,
    shard_name: str,
    tasks: list[tuple[int, int, int]],
    dst_flat_u8: torch.Tensor,
    base_dst_offset: int,
    runai_uri: str | None,
    s3_client,
    max_workers: int,
) -> None:
    """Stream safetensors byte ranges concurrently into a flat CPU uint8
    buffer."""
    if not tasks:
        return
    dst_np = dst_flat_u8.numpy()
    if runai_uri is not None:
        bucket, key = _parse_s3_uri(runai_uri, shard_name)

        def _worker_s3(task: tuple[int, int, int]) -> None:
            file_off, rel_off, length = task
            dst_off = base_dst_offset + rel_off
            _read_s3_into(s3_client, bucket, key, file_off, memoryview(dst_np[dst_off:dst_off + length]))

        if max_workers == 1 or len(tasks) == 1:
            for t in tasks:
                _worker_s3(t)
        else:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
                for _ in pool.map(_worker_s3, tasks):
                    pass
    else:
        shard_path = osp.join(model_path, shard_name)
        tls = threading.local()
        opened: list[Any] = []
        opened_lock = threading.Lock()

        def _get_file():
            f = getattr(tls, 'f', None)
            if f is None:
                f = open(shard_path, 'rb')
                tls.f = f
                with opened_lock:
                    opened.append(f)
            return f

        def _worker_local(task: tuple[int, int, int]) -> None:
            file_off, rel_off, length = task
            dst_off = base_dst_offset + rel_off
            _read_local_into(_get_file(), file_off, memoryview(dst_np[dst_off:dst_off + length]), shard_path)

        try:
            if max_workers == 1 or len(tasks) == 1:
                for t in tasks:
                    _worker_local(t)
            else:
                with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
                    for _ in pool.map(_worker_local, tasks):
                        pass
        finally:
            for f in opened:
                f.close()


def _stream_ranges_into_gpu(
    model_path: str,
    shard_name: str,
    tasks: list[tuple[int, int, int]],
    dst_flat_u8: torch.Tensor,
    chunk_bytes: int,
    runai_uri: str | None,
    s3_client,
    max_workers: int,
) -> None:
    """Stream safetensors byte ranges concurrently into a flat GPU uint8
    buffer."""
    if not tasks:
        return
    device = dst_flat_u8.device
    use_cuda = device.type == 'cuda'
    if not use_cuda:
        _stream_ranges_into_cpu(model_path, shard_name, tasks, dst_flat_u8, 0, runai_uri, s3_client, max_workers)
        return

    max_len = max(length for _, _, length in tasks)
    buf_size = max(1, min(max_len, max(chunk_bytes, max_len)))
    n_workers = min(max_workers, len(tasks))
    tls = threading.local()
    opened: list[Any] = []
    opened_lock = threading.Lock()
    bucket_key = _parse_s3_uri(runai_uri, shard_name) if runai_uri is not None else None
    shard_path = osp.join(model_path, shard_name) if runai_uri is None else ''
    # Both torch.inference_mode and CUDA current device are thread-local; propagate both into workers.
    copy_ctx = torch.inference_mode if dst_flat_u8.is_inference() else torch.no_grad

    def _get_staging() -> torch.Tensor:
        buf = getattr(tls, 'buf', None)
        if buf is None:
            with torch.cuda.device(device):
                try:
                    buf = torch.empty(buf_size, dtype=torch.uint8, pin_memory=True)
                except RuntimeError:
                    buf = torch.empty(buf_size, dtype=torch.uint8)
            tls.buf = buf
        return buf

    def _get_file():
        f = getattr(tls, 'f', None)
        if f is None:
            f = open(shard_path, 'rb')
            tls.f = f
            with opened_lock:
                opened.append(f)
        return f

    def _worker(task: tuple[int, int, int]) -> None:
        file_off, rel_off, length = task
        buf = _get_staging()
        mv = memoryview(buf[:length].numpy())
        if bucket_key is not None:
            _read_s3_into(s3_client, bucket_key[0], bucket_key[1], file_off, mv)
        else:
            _read_local_into(_get_file(), file_off, mv, shard_path)
        with torch.cuda.device(device), copy_ctx():
            dst_flat_u8[rel_off:rel_off + length].copy_(buf[:length], non_blocking=False)

    try:
        if n_workers == 1:
            for t in tasks:
                _worker(t)
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                for _ in pool.map(_worker, tasks):
                    pass
    finally:
        for f in opened:
            f.close()


def _validate_tensor_loc(loc: TensorLocation, name: str, expected_dtype: str, expected_shape: tuple[int, int]) -> None:
    """Validate safetensors tensor dtype and shape against expected
    dimensions."""
    if loc.dtype != expected_dtype:
        raise ValueError(f'Expected dtype {expected_dtype} for {name}, got {loc.dtype}')
    if loc.shape != expected_shape:
        raise ValueError(f'Expected shape {expected_shape} for {name}, got {loc.shape}')
    expected_nbytes = expected_shape[0] * expected_shape[1]
    if loc.nbytes != expected_nbytes:
        raise ValueError(f'Byte-length mismatch for {name}: header says {loc.nbytes}, expected {expected_nbytes}')


def _check_shm_free_space(shm_dir: str, shm_name: str, total_bytes: int) -> None:
    """Verify that the shared-memory filesystem has sufficient free space."""
    st = os.statvfs(shm_dir)
    avail_bytes = int(st.f_bavail) * int(st.f_frsize)
    if avail_bytes < total_bytes:
        req_gib = total_bytes / (1024**3)
        avail_gib = avail_bytes / (1024**3)
        raise RuntimeError(
            f'Insufficient free space in {shm_dir!r} for Engram table {shm_name}: '
            f'required {req_gib:.2f} GiB ({total_bytes} bytes), '
            f'available {avail_gib:.2f} GiB ({avail_bytes} bytes).'
        )


def _open_shared_shm(
    shm_dir: str,
    shm_name: str,
    total_bytes: int,
    pg,
    rank: int,
    world_size: int,
    *,
    huge: bool = False,
) -> ShmTableHandle:
    """Create or attach to a rank-shared POSIX shared-memory mapping with
    HugePages."""
    shm_path = osp.join(shm_dir, shm_name)
    created = False
    unlinked = False
    fd = -1
    try:
        mm = None
        rank0_exc: BaseException | None = None
        rank0_err: str | None = None
        if rank == 0:
            try:
                if huge:
                    # Fail before mmap on an ordinary directory or exhausted hugepage pool.
                    stats = ctypes.create_string_buffer(256)
                    if (ctypes.CDLL(None).statfs(os.fsencode(shm_dir), stats) != 0
                            or ctypes.c_long.from_buffer(stats).value != 0x958458f6
                            or os.statvfs(shm_dir).f_bsize != _HUGE_PAGE):
                        raise OSError(f'{shm_dir} is not a 2 MiB hugetlbfs mount')
                else:
                    os.makedirs(shm_dir, exist_ok=True)
                _check_shm_free_space(shm_dir, shm_name, total_bytes)
                fd = os.open(shm_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                created = True
                os.ftruncate(fd, total_bytes)
                try:
                    os.posix_fallocate(fd, 0, total_bytes)
                except AttributeError:
                    if huge:
                        raise OSError(errno.ENOSYS, 'hugetlbfs preallocation unavailable') from None
                except OSError as exc:
                    if huge or exc.errno not in (errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS):
                        raise
            except BaseException as exc:
                if pg is not None and world_size > 1:
                    rank0_exc = exc
                    rank0_err = f'{type(exc).__name__}: {exc}'
                else:
                    raise
        if pg is not None and world_size > 1:
            status: list[str | None] = [rank0_err if rank == 0 else None]
            src = 0 if pg is dist.group.WORLD else dist.get_global_rank(pg, 0)
            dist.broadcast_object_list(status, src=src, group=pg)
            if status[0] is not None:
                if rank0_exc is not None:
                    raise rank0_exc
                raise RuntimeError(f'Rank 0 failed to allocate Engram shm {shm_path}: {status[0]}')
        try:
            if rank != 0:
                fd = os.open(shm_path, os.O_RDWR)
            mm = mmap.mmap(fd, total_bytes, access=mmap.ACCESS_WRITE)
            if not huge and hasattr(mmap, 'MADV_HUGEPAGE'):
                try:
                    mm.madvise(mmap.MADV_HUGEPAGE)
                except OSError:
                    pass
            os.close(fd)
            fd = -1
            error = None
        except Exception as exc:
            error = exc
        if pg is not None and world_size > 1:
            errors = [None] * world_size
            dist.all_gather_object(errors, str(error) if error else None, group=pg)
            if any(errors):
                raise OSError(f'Engram peer mmap failed: {errors}')
        elif error is not None:
            raise error
        unlink_error = None
        if rank == 0:
            try:
                os.unlink(shm_path)
                unlinked = True
            except OSError as exc:
                unlink_error = exc
        if pg is not None and world_size > 1:
            status = [str(unlink_error) if unlink_error else None]
            dist.broadcast_object_list(status, src=src, group=pg)
            if status[0] is not None:
                raise OSError(f'Engram shm unlink failed: {status[0]}')
        elif unlink_error is not None:
            raise unlink_error
        handle = ShmTableHandle(mm, shm_path, unlinked=True)
        if huge:
            handle.backend = 'hugetlbfs'
        return handle
    except BaseException:
        if mm is not None:
            mm.close()
        if fd >= 0:
            os.close(fd)
        if created and not unlinked:
            try:
                os.unlink(shm_path)
            except FileNotFoundError:
                pass
        raise


def _gather_bool_consensus(flag: bool, pg, world_size: int) -> bool:
    """Return True iff ``flag`` is True on every rank in ``pg`` (and globally
    if multi-node)."""
    agreed = bool(flag)
    if pg is not None and world_size > 1:
        gathered: list[bool] = [False] * world_size
        dist.all_gather_object(gathered, agreed, group=pg)
        agreed = all(gathered)
    if dist.is_initialized() and dist.get_world_size() > world_size:
        global_pg = _get_world_cpu_group()
        global_ws = dist.get_world_size(group=global_pg)
        global_gathered: list[bool] = [False] * global_ws
        dist.all_gather_object(global_gathered, agreed, group=global_pg)
        agreed = all(global_gathered)
    return agreed


@contextmanager
def _collective_load_phase(pg, world_size, phase):
    """Propagate local I/O failures before any rank enters the next phase."""
    try:
        yield
    except Exception:
        _gather_bool_consensus(False, pg, world_size)
        raise
    if not _gather_bool_consensus(True, pg, world_size):
        raise RuntimeError(f'Engram {phase} failed on another rank')


def _uva_device_matches(handle: ShmTableHandle, device: torch.device | str | None) -> bool:
    """Return whether a shared-memory handle's UVA mapping matches the
    device."""
    if not handle.has_uva or handle._uva_device is None:
        return False
    if device is None:
        if not torch.cuda.is_available():
            return False
        return handle._uva_device.index == torch.cuda.current_device()
    req = torch.device(device)
    if req.type != 'cuda':
        return False
    req_idx = req.index if req.index is not None else (torch.cuda.current_device() if torch.cuda.is_available() else 0)
    return handle._uva_device.index == req_idx


def _check_cuda_free_memory(
    target_device: torch.device,
    required_bytes: int,
    layer_id: int,
    world_size: int,
    rank: int,
) -> None:
    """Raise ``ValueError`` if ``required_bytes`` cannot fit in free HBM on
    ``target_device``."""
    if target_device.type != 'cuda' or not torch.cuda.is_available():
        return
    dev_idx = target_device.index if target_device.index is not None else torch.cuda.current_device()
    free_mem, total_mem = torch.cuda.mem_get_info(dev_idx)
    try:
        cached_reusable = max(0, int(torch.cuda.memory_reserved(dev_idx)) - int(torch.cuda.memory_allocated(dev_idx)))
    except Exception:
        cached_reusable = 0
    avail_mem = int(free_mem) + cached_reusable
    if required_bytes > avail_mem:
        raise ValueError(
            f'Engram layer {layer_id} GPU shard ({required_bytes / (1024**3):.2f} GiB for '
            f'attn_tp={world_size}, rank={rank}) exceeds device {target_device} free memory '
            f'({avail_mem / (1024**3):.2f} GiB free / {int(total_mem) / (1024**3):.2f} GiB total). '
            f'Use LMDEPLOY_ENGRAM_PLACEMENT=cpu or increase attn_tp.'
        )


def _register_uva_with_consensus(
    handle: ShmTableHandle,
    weight_shape: tuple[int, int],
    scale_shape: tuple[int, int],
    scale_offset: int,
    total_bytes: int,
    device: torch.device | str | None,
    pg,
    rank: int,
    world_size: int,
) -> tuple[bool, float, float]:
    """Coordinate UVA env consensus, fast parked-UVA rebind, or rank-serialized
    registration."""
    local_want_uva = _cpu_uva_enabled()
    want_uva = _gather_bool_consensus(local_want_uva, pg, world_size)
    if not want_uva:
        if local_want_uva and (world_size > 1 or (dist.is_initialized() and dist.get_world_size() > 1)):
            logger.warning(
                'Engram CPU UVA disabled by cross-rank env consensus on rank %d '
                '(at least one peer has LMDEPLOY_ENGRAM_CPU_UVA=0).',
                rank,
            )
        if handle.has_uva:
            handle.unregister_uva()
        return False, 0.0, 0.0

    # Fast path (0.0s): if every rank already has live parked UVA on the matching CUDA device,
    # skip cudaHostRegister completely across sleep(2) -> wakeup rebuilds.
    already_ok = _uva_device_matches(handle, device)
    if handle.has_uva and not already_ok:
        handle.unregister_uva()
    if _gather_bool_consensus(already_ok, pg, world_size):
        return True, 0.0, 0.0

    uva_ok = False
    uva_reg_s = 0.0
    t_uva0 = time.perf_counter()
    for r in range(world_size):
        if rank == r:
            try:
                uva_ok, uva_reg_s = handle.register_uva(
                    weight_shape,
                    scale_shape,
                    scale_offset,
                    total_bytes,
                    device=device,
                )
            except Exception as exc:
                logger.warning('Engram rank %d register_uva raised (%s); falling back to CPU sync gather.', rank, exc)
                uva_ok = False
                uva_reg_s = 0.0
        if pg is not None and world_size > 1:
            dist.barrier(group=pg)
    uva_total_s = time.perf_counter() - t_uva0

    # Cross-rank UVA consensus: if ANY rank failed UVA, unregister on all ranks so every rank
    # agrees on has_uva and never mixes CUDA-graph vs eager execution across collectives.
    if not _gather_bool_consensus(uva_ok, pg, world_size):
        if uva_ok or handle.has_uva:
            logger.warning(
                'Engram CPU UVA consensus fallback: peer rank failed UVA registration; '
                'unregistering UVA on rank %d so all ranks agree.',
                rank,
            )
            handle.unregister_uva()
        uva_ok = False

    return uva_ok, uva_reg_s, uva_total_s


def _cpu_backend(shm_dir, device):
    """Resolve CPU storage and UVA preferences for both loader paths."""
    backend = os.environ.get('LMDEPLOY_ENGRAM_CPU_BACKEND', 'auto').strip().lower()
    if backend not in ('auto', 'cumem_numa', 'hugetlbfs', 'shm'):
        raise ValueError(f'Invalid LMDEPLOY_ENGRAM_CPU_BACKEND={backend}')
    # A custom namespace is part of the caller's storage contract. Resolve
    # before the cache lookup so a parked auto/cuMem mapping cannot win here.
    if backend == 'auto' and osp.normpath(shm_dir) != '/dev/shm':
        backend = 'shm'
    want_cumem = (backend in ('auto', 'cumem_numa') and _cpu_uva_enabled()
                  and (device is None or torch.device(device).type == 'cuda') and torch.cuda.is_available())

    return backend, want_cumem


def _allocate_cpu_backing(num_embeddings, head_dim, scale_cols, layer_id, device, pg, rank, world_size,
                          shm_dir, backend, want_cumem, ckpt_hash):
    """Allocate one host mapping per local group, without claiming a checkpoint
    cache key."""
    huge_dir = os.environ.get('LMDEPLOY_ENGRAM_HUGETLBFS_DIR', '')
    page_size = os.sysconf('SC_PAGE_SIZE')
    weight_bytes = num_embeddings * head_dim
    scale_bytes = num_embeddings * scale_cols
    if weight_bytes + scale_bytes >= _HUGE_PAGE:
        page_size = _HUGE_PAGE
    scale_offset = _align_up(weight_bytes, page_size)
    total_bytes = max(page_size, _align_up(scale_offset + scale_bytes, page_size))
    run_id = _broadcast_run_id(pg, rank, world_size)
    shm_name = f'lmdeploy_v41_engram_{ckpt_hash}_L{layer_id}_{run_id}.bin'
    handle = None
    if _gather_bool_consensus(want_cumem, pg, world_size):
        handle = _try_cumem_numa(device, (num_embeddings, head_dim), (num_embeddings, scale_cols),
                                 pg, rank, world_size, run_id)
    if handle is not None:
        scale_offset, total_bytes = handle._scale_offset, handle._total_bytes
    else:
        use_huge = backend == 'hugetlbfs' or (backend != 'shm' and bool(huge_dir))
        if _gather_bool_consensus(use_huge, pg, world_size):
            huge_offset = _align_up(weight_bytes, _HUGE_PAGE)
            huge_total = _align_up(huge_offset + scale_bytes, _HUGE_PAGE)
            try:
                handle = _open_shared_shm(huge_dir or '/dev/hugepages', shm_name, huge_total, pg, rank,
                                          world_size, huge=True)
            except (OSError, RuntimeError) as exc:
                logger.warning('Engram hugetlbfs allocation failed (%s), using shm', exc)
            if _gather_bool_consensus(handle is not None, pg, world_size):
                scale_offset, total_bytes = huge_offset, huge_total
            elif handle is not None:
                handle.close()
                handle = None
        if handle is None:
            try:
                with _collective_load_phase(pg, world_size, 'shm allocation'):
                    handle = _open_shared_shm(shm_dir, shm_name, total_bytes, pg, rank, world_size)
            except BaseException:
                if handle is not None:
                    handle.close()
                raise
    handle._requested_backend = backend
    handle._shm_dir = osp.realpath(shm_dir)
    handle._scale_cols = scale_cols
    handle._shm_pg = pg
    handle._shm_rank = rank
    handle._shm_world_size = world_size

    handle._weight_bytes = weight_bytes
    handle._scale_offset = scale_offset
    handle._total_bytes = total_bytes
    return handle


def allocate_online_cpu_table(num_embeddings, head_dim, scale_cols, layer_id, device, pg, rank, world_size):
    """Create uncached CPU tables with the same NUMA and UVA consensus as disk
    loads."""
    shm_dir = '/dev/shm'
    backend, want_cumem = _cpu_backend(shm_dir, device)
    handle = _allocate_cpu_backing(num_embeddings, head_dim, scale_cols, layer_id, device, pg, rank, world_size,
                                   shm_dir, backend, want_cumem, 'online')
    weight_shape, scale_shape = (num_embeddings, head_dim), (num_embeddings, scale_cols)
    offset = handle._scale_offset
    try:
        with _collective_load_phase(pg, world_size, 'online table views'):
            raw = handle.cpu_buffer()
            weight = raw[:handle._weight_bytes].view(weight_shape)
            scale = raw[offset:offset + num_embeddings * scale_cols].view(scale_shape)
        _register_uva_with_consensus(handle, weight_shape, scale_shape, offset, handle._total_bytes,
                                     device, pg, rank, world_size)
        return weight, scale, handle
    except BaseException:
        raw = weight = scale = None
        handle.close()
        raise


def load_engram_weights(
    model_path: str,
    weight_name: str,
    scale_name: str,
    num_embeddings: int,
    head_dim: int,
    block_size: int = 32,
    *,
    layer_id: int = 0,
    placement: str = 'cpu',
    device: torch.device | str | None = None,
    runai_uri: str | None = None,
    tp_group=None,
    peer_group=None,
    peer_cpu_group=None,
    runai_config: dict | None = None,
    chunk_bytes: int | None = None,
    max_workers: int | None = None,
    shm_dir: str = '/dev/shm',
    s3_client=None,
) -> tuple[torch.Tensor, torch.Tensor, int, int, ShmTableHandle | PeerTableHandle | None]:
    """Load Engram ``weight`` (``F8_E4M3``) and ``scale`` (``F8_E8M0``) as raw
    ``uint8``.

    Returns:
        ``(weight_u8, scale_u8, vocab_start_idx, vocab_end_idx, handle)``
    """
    if placement not in ('cpu', 'gpu'):
        raise ValueError(f'Unsupported Engram placement: {placement!r} (expected "cpu" or "gpu")')
    if head_dim % block_size != 0:
        raise ValueError(f'head_dim ({head_dim}) must be divisible by block_size ({block_size})')
    scale_cols = head_dim // block_size

    t_load0 = time.perf_counter()
    if placement == 'gpu':
        use_peer = peer_group is not None
        active_group = peer_group if use_peer else tp_group
        peer_gpu_pg, world_size, rank = unwrap_dist_group(active_group, prefer_cpu=False)
        if use_peer and (world_size <= 1 or peer_gpu_pg is None):
            use_peer = False
        target_device = torch.device(device) if device is not None else torch.device('cuda')
        part = (num_embeddings + world_size - 1) // world_size
        vocab_start = rank * part
        vocab_end = vocab_start + part
        valid_end = min(vocab_end, num_embeddings)
        valid_rows = max(0, valid_end - vocab_start)
        weight_bytes = part * head_dim
        scale_bytes = part * scale_cols
        scale_offset = ((weight_bytes + 255) // 256) * 256
        required_bytes = (
            max(256, ((scale_offset + scale_bytes + 255) // 256) * 256)
            if use_peer
            else valid_rows * (head_dim + scale_cols)
        )
        peer_cpu_pg = None
        if use_peer:
            cand_cpu_group = peer_cpu_group if peer_cpu_group is not None else get_local_host_cpu_group(shm_dir=shm_dir)
            peer_cpu_pg, cpu_ws, _ = unwrap_dist_group(cand_cpu_group, prefer_cpu=True)
            if peer_cpu_pg is None or cpu_ws != world_size:
                peer_cpu_pg = peer_gpu_pg

        workers = _resolve_max_workers(max_workers, runai_config, is_s3=runai_uri is not None)
        chunk_sz = _resolve_chunk_bytes(chunk_bytes)
        client: Any = None
        w_loc: Any = None
        s_loc: Any = None
        if use_peer:
            pre_exc: Exception | None = None
            try:
                _check_cuda_free_memory(target_device, required_bytes, layer_id, world_size, rank)
                client = s3_client if (s3_client is not None or runai_uri is None) else build_engram_s3_client(workers)
                locs = resolve_engram_tensor_locs(
                    model_path, (weight_name, scale_name), runai_uri=runai_uri, s3_client=client
                )
                w_loc = locs[weight_name]
                s_loc = locs[scale_name]
                _validate_tensor_loc(w_loc, weight_name, 'F8_E4M3', (num_embeddings, head_dim))
                _validate_tensor_loc(s_loc, scale_name, 'F8_E8M0', (num_embeddings, scale_cols))
            except Exception as exc:
                pre_exc = exc
            if not _peer_vote_ok(pre_exc is None, peer_cpu_pg, target_device):
                if pre_exc is not None:
                    raise pre_exc
                raise RuntimeError(
                    f'Peer rank failed pre-allocation checks while loading Engram layer {layer_id}.'
                )
        else:
            _check_cuda_free_memory(target_device, required_bytes, layer_id, world_size, rank)
            client = s3_client if (s3_client is not None or runai_uri is None) else build_engram_s3_client(workers)
            locs = resolve_engram_tensor_locs(
                model_path, (weight_name, scale_name), runai_uri=runai_uri, s3_client=client
            )
            w_loc = locs[weight_name]
            s_loc = locs[scale_name]
            _validate_tensor_loc(w_loc, weight_name, 'F8_E4M3', (num_embeddings, head_dim))
            _validate_tensor_loc(s_loc, scale_name, 'F8_E8M0', (num_embeddings, scale_cols))

        peer_handle: PeerTableHandle | None = None
        if use_peer:
            weight_u8, scale_u8, peer_handle = allocate_and_connect_peer_shard(
                part,
                head_dim,
                scale_cols,
                target_device,
                peer_gpu_pg,
                peer_cpu_pg,
                rank,
                world_size,
            )
        else:
            weight_u8 = torch.empty((part, head_dim), dtype=torch.uint8, device=target_device)
            scale_u8 = torch.empty((part, scale_cols), dtype=torch.uint8, device=target_device)
        try:
            if peer_handle is not None:
                stream_exc: Exception | None = None
                try:
                    if valid_rows < part:
                        weight_u8[valid_rows:].zero_()
                        scale_u8[valid_rows:].zero_()

                    w_tasks = _make_range_tasks(w_loc, vocab_start, valid_end, head_dim, chunk_sz)
                    s_tasks = _make_range_tasks(s_loc, vocab_start, valid_end, scale_cols, chunk_sz)
                    _stream_ranges_into_gpu(
                        model_path, w_loc.shard_name, w_tasks, weight_u8.view(-1), chunk_sz, runai_uri, client, workers
                    )
                    _stream_ranges_into_gpu(
                        model_path, s_loc.shard_name, s_tasks, scale_u8.view(-1), chunk_sz, runai_uri, client, workers
                    )
                    torch.cuda.synchronize(target_device)
                except Exception as exc:
                    stream_exc = exc
                if not _peer_vote_ok(stream_exc is None, peer_cpu_pg, target_device):
                    weight_u8 = None  # type: ignore[assignment]
                    scale_u8 = None  # type: ignore[assignment]
                    peer_handle.close(barrier=True)
                    if stream_exc is not None:
                        raise stream_exc
                    raise RuntimeError(
                        f'Peer rank failed streaming Engram layer {layer_id} into GPU peer memory.'
                    )
                peer_handle.barrier()
            else:
                if valid_rows < part:
                    weight_u8[valid_rows:].zero_()
                    scale_u8[valid_rows:].zero_()

                w_tasks = _make_range_tasks(w_loc, vocab_start, valid_end, head_dim, chunk_sz)
                s_tasks = _make_range_tasks(s_loc, vocab_start, valid_end, scale_cols, chunk_sz)
                _stream_ranges_into_gpu(
                    model_path, w_loc.shard_name, w_tasks, weight_u8.view(-1), chunk_sz, runai_uri, client, workers
                )
                _stream_ranges_into_gpu(
                    model_path, s_loc.shard_name, s_tasks, scale_u8.view(-1), chunk_sz, runai_uri, client, workers
                )
        except BaseException:
            if peer_handle is not None and not peer_handle._closed:
                weight_u8 = None  # type: ignore[assignment]
                scale_u8 = None  # type: ignore[assignment]
                peer_handle.close(barrier=False)
            raise
        if peer_handle is not None:
            logger.info(
                'Loaded Engram layer %d (gpu peer %s shard %d/%d, %.2f GiB) in %.2fs.',
                layer_id,
                peer_handle.backend,
                rank,
                world_size,
                required_bytes / (1024**3),
                time.perf_counter() - t_load0,
            )
        else:
            logger.info(
                'Loaded Engram layer %d (gpu shard %d/%d, %.2f GiB) in %.2fs.',
                layer_id,
                rank,
                world_size,
                required_bytes / (1024**3),
                time.perf_counter() - t_load0,
            )
        return weight_u8, scale_u8, vocab_start, vocab_end, peer_handle

    # CPU placement: single shared /dev/shm mapping coordinated across the intra-node host CPU group.
    local_group = get_local_host_cpu_group(shm_dir=shm_dir, fallback_group=tp_group)
    pg, world_size, rank = unwrap_dist_group(local_group, prefer_cpu=True)

    backend, want_cumem = _cpu_backend(shm_dir, device)
    weight_bytes = num_embeddings * head_dim
    scale_bytes = num_embeddings * scale_cols
    source_id = runai_uri.rstrip('/') if runai_uri is not None else osp.realpath(model_path)
    cache_key = (source_id, weight_name, num_embeddings, head_dim)

    # Atomically look up and claim cached CPU /dev/shm handle BEFORE opening S3 or local shard files.
    cached_handle: ShmTableHandle | None = None
    with _PERSISTENT_CACHE_LOCK:
        entry = _PERSISTENT_CPU_SHM_CACHE.get(cache_key)
        if entry is not None:
            c_handle, c_w_bytes, c_s_off, c_total = entry
            if (c_handle.is_alive and not c_handle._in_use and c_w_bytes == weight_bytes
                    and c_total >= c_s_off + scale_bytes and c_handle._scale_cols == scale_cols
                    and c_handle._requested_backend == backend
                    and c_handle._shm_dir == osp.realpath(shm_dir)
                    and (not isinstance(c_handle, CuMemHostNumaHandle)
                         or (want_cumem and _uva_device_matches(c_handle, device)))):
                c_handle._in_use = True
                cached_handle = c_handle

    if not _gather_bool_consensus(cached_handle is not None, pg, world_size) and cached_handle is not None:
        release_persistent_cpu_shm_handle(cache_key, cached_handle)
        cached_handle = None

    if cached_handle is not None:
        scale_offset, total_bytes = cached_handle._scale_offset, cached_handle._total_bytes
        cached_handle._shm_pg = pg
        cached_handle._shm_rank = rank
        cached_handle._shm_world_size = world_size
        full_u8: torch.Tensor | None = None
        weight_u8: torch.Tensor | None = None
        scale_u8: torch.Tensor | None = None
        try:
            full_u8 = cached_handle.cpu_buffer()
            weight_u8 = full_u8[:weight_bytes].view(num_embeddings, head_dim)
            scale_u8 = full_u8[scale_offset:scale_offset + scale_bytes].view(num_embeddings, scale_cols)
            uva_ok, uva_reg_s, uva_total_s = _register_uva_with_consensus(
                cached_handle,
                (num_embeddings, head_dim),
                (num_embeddings, scale_cols),
                scale_offset,
                total_bytes,
                device,
                pg,
                rank,
                world_size,
            )
        except BaseException:
            full_u8 = None
            weight_u8 = None
            scale_u8 = None
            with _PERSISTENT_CACHE_LOCK:
                cached_handle._in_use = False
            raise
        if rank == 0:
            logger.info(
                'Reused cached Engram layer %d (cpu %s, %.2f GiB, %d rank(s)) in %.2fs '
                '(UVA=%s, rank0_reg=%.2fs, all_reg=%.2fs).',
                layer_id,
                cached_handle.backend,
                (weight_bytes + scale_bytes) / (1024**3),
                world_size,
                time.perf_counter() - t_load0,
                uva_ok,
                uva_reg_s,
                uva_total_s,
            )
        return weight_u8, scale_u8, 0, num_embeddings, cached_handle

    with _collective_load_phase(pg, world_size, 'checkpoint metadata'):
        workers = _resolve_max_workers(max_workers, runai_config, is_s3=runai_uri is not None)
        chunk_sz = _resolve_chunk_bytes(chunk_bytes)
        client = s3_client if (s3_client is not None or runai_uri is None) else build_engram_s3_client(workers)
        locs = resolve_engram_tensor_locs(model_path, (weight_name, scale_name), runai_uri=runai_uri, s3_client=client)
        w_loc = locs[weight_name]
        s_loc = locs[scale_name]
        _validate_tensor_loc(w_loc, weight_name, 'F8_E4M3', (num_embeddings, head_dim))
        _validate_tensor_loc(s_loc, scale_name, 'F8_E8M0', (num_embeddings, scale_cols))
    part = (num_embeddings + world_size - 1) // world_size
    row_start = rank * part
    row_end = min(row_start + part, num_embeddings)

    ckpt_hash = hashlib.sha256(f'{source_id}\0{weight_name}'.encode()).hexdigest()[:12]
    handle = _allocate_cpu_backing(num_embeddings, head_dim, scale_cols, layer_id, device, pg, rank, world_size,
                                   shm_dir, backend, want_cumem, ckpt_hash)
    scale_offset, total_bytes = handle._scale_offset, handle._total_bytes
    full_u8 = None
    weight_u8 = None
    scale_u8 = None
    try:
        if handle._mm is not None and hasattr(mmap, 'MADV_SEQUENTIAL'):
            try:
                handle._mm.madvise(mmap.MADV_SEQUENTIAL)
            except OSError:
                pass
        with _collective_load_phase(pg, world_size, 'checkpoint read'):
            full_u8 = handle.cpu_buffer()
            weight_u8 = full_u8[:weight_bytes].view(num_embeddings, head_dim)
            scale_u8 = full_u8[scale_offset:scale_offset + scale_bytes].view(num_embeddings, scale_cols)

            w_tasks = _make_range_tasks(w_loc, row_start, row_end, head_dim, chunk_sz)
            s_tasks = _make_range_tasks(s_loc, row_start, row_end, scale_cols, chunk_sz)
            _stream_ranges_into_cpu(model_path, w_loc.shard_name, w_tasks, full_u8, row_start * head_dim,
                                    runai_uri, client, workers)
            _stream_ranges_into_cpu(model_path, s_loc.shard_name, s_tasks, full_u8,
                                    scale_offset + row_start * scale_cols, runai_uri, client, workers)
        if handle._mm is not None and hasattr(mmap, 'MADV_RANDOM'):
            try:
                handle._mm.madvise(mmap.MADV_RANDOM)
            except OSError:
                pass

        # Rank-serialized cudaHostRegister after all rows are faulted and file is unlinked
        # avoids kernel mmap_lock contention across concurrent ranks on the same shm inode.
        uva_ok, uva_reg_s, uva_total_s = _register_uva_with_consensus(
            handle,
            (num_embeddings, head_dim),
            (num_embeddings, scale_cols),
            scale_offset,
            total_bytes,
            device,
            pg,
            rank,
            world_size,
        )
    except BaseException:
        # Drop exported mmap tensor views before close() so mm.close() never hits BufferError.
        full_u8 = None
        weight_u8 = None
        scale_u8 = None
        handle.close()
        raise

    stale_to_close: ShmTableHandle | None = None
    with _PERSISTENT_CACHE_LOCK:
        handle._in_use = True
        existing = _PERSISTENT_CPU_SHM_CACHE.get(cache_key)
        if existing is None or not existing[0].is_alive:
            handle._cache_key = cache_key
            _PERSISTENT_CPU_SHM_CACHE[cache_key] = (handle, weight_bytes, scale_offset, total_bytes)
        elif not existing[0]._in_use:
            stale_to_close = existing[0]
            stale_to_close._cache_key = None
            handle._cache_key = cache_key
            _PERSISTENT_CPU_SHM_CACHE[cache_key] = (handle, weight_bytes, scale_offset, total_bytes)
    if stale_to_close is not None:
        stale_to_close.close()

    if rank == 0:
        logger.info(
            'Loaded Engram layer %d (cpu %s, %.2f GiB, %d rank(s)) in %.2fs (UVA=%s, rank0_reg=%.2fs, all_reg=%.2fs).',
            layer_id,
            handle.backend,
            (weight_bytes + scale_bytes) / (1024**3),
            world_size,
            time.perf_counter() - t_load0,
            uva_ok,
            uva_reg_s,
            uva_total_s,
        )
    return weight_u8, scale_u8, 0, num_embeddings, handle
