# Copyright (c) OpenMMLab. All rights reserved.
import socket
from typing import Literal

import torch
from torch import distributed as dist

from lmdeploy.utils import get_logger

from ...communicator import DeviceCommunicator
from .flashinfer_allreduce import FlashInferAllReduce
from .policy import get_cuda_communication_policy
from .symm_mem_allreduce import SymmetricMemoryAllReduce

logger = get_logger('lmdeploy')


class _OrderedReduceWork(dist.Work):
    """Work handle for an ordered reduction enqueued on the caller's stream."""

    def __init__(self, tensor):
        super().__init__()
        self.event = torch.cuda.Event() if tensor.is_cuda else None
        self.future = torch.futures.Future(devices=[tensor.device] if tensor.is_cuda else [])
        self.future.set_result([tensor])
        if self.event is not None:
            self.event.record()

    def wait(self, timeout=None):
        """Wait on the future associated with the enqueued reduction."""
        self.future.wait()
        return True

    def is_completed(self):
        """Query the recorded CUDA event without synchronizing the device."""
        return self.event is None or self.event.query()

    def get_future(self):
        """Return the future carrying the in-place reduction result."""
        return self.future


class _RankOrderedPeerWorkspace:
    """Workspace for the engine's serialized forward stream and graph replays.

    Two barriers publish input and complete peer reads. The sharded path uses
    disjoint output scratch; its next publication barrier also protects the
    previous call's shard reads before scratch can be overwritten. MC output has
    its own region: a fallback UC shard write must never alias a later MC store.
    """

    def __init__(self, cpu_group, raw):
        import torch.distributed._symmetric_memory as symm_mem
        self.raw = raw
        self.handle = symm_mem.rendezvous(self.raw, cpu_group)
        self.rank = dist.get_rank(cpu_group)
        self.world_size = dist.get_world_size(cpu_group)
        self.input_capacity_bytes = (self.raw.numel() * 8 // 17
                                     if self.world_size == 8 else self.raw.numel() * 4 // 5)
        buffers = {
            dtype: [self.handle.get_buffer(rank, (self.raw.numel() // dtype.itemsize,), dtype)
                    for rank in range(self.world_size)]
            for dtype in (torch.float16, torch.bfloat16, torch.float32)
        }
        self.peers = {dtype: [value[:self.input_capacity_bytes // dtype.itemsize] for value in values]
                      for dtype, values in buffers.items()}
        # Input and reduced shards are disjoint. TP8 also reserves a separate MC output region.
        shard_end = (self.input_capacity_bytes + self.input_capacity_bytes // self.world_size)
        self.shards = {dtype: [value[self.input_capacity_bytes // dtype.itemsize:shard_end // dtype.itemsize]
                              for value in values]
                       for dtype, values in buffers.items()}
        self.multicast_output_offset_bytes = shard_end
        self.multicast_output = (buffers[torch.float32][self.rank][shard_end // 4:]
                                 if self.world_size == 8 else None)



    def all_reduce_(self, input):
        """Reduce through peer memory, returning False if the tensor cannot use
        this workspace."""
        if (not input.is_cuda or not input.is_contiguous() or input.dtype not in self.peers
                or input.nbytes > self.input_capacity_bytes):
            return False
        from lmdeploy.pytorch.kernels.cuda.ordered_sum import rank_ordered_peer_sum
        peers = self.peers[input.dtype]
        peers[self.rank][:input.numel()].copy_(input.view(-1))
        self.handle.barrier(channel=0)
        if self.world_size == 8 and input.dtype == torch.float32 and input.nbytes >= 32 * 1024 * 1024:
            from lmdeploy.pytorch.kernels.cuda.ordered_sum import rank_ordered_peer_multicast
            rank_ordered_peer_multicast(peers, self.handle.multicast_ptr + self.multicast_output_offset_bytes,
                                        self.rank, input.numel())
            # Complete every MC write before the local UC copy and workspace reuse.
            self.handle.barrier(channel=0)
            from lmdeploy.pytorch.kernels.cuda.ordered_sum import copy_multicast_output
            copy_multicast_output(self.multicast_output, input)
        elif input.nbytes >= 1024 * 1024:
            from lmdeploy.pytorch.kernels.cuda.ordered_sum import copy_peer_shards, rank_ordered_peer_shard
            shards = self.shards[input.dtype]
            shard_size = rank_ordered_peer_shard(peers, shards[self.rank], self.rank, input.numel())
            # Publish reduced shards and finish every read of the input workspace.
            self.handle.barrier(channel=0)
            copy_peer_shards(shards, input, shard_size)
            # The next publication barrier protects these shard reads from reuse.
        else:
            rank_ordered_peer_sum(peers, input)
            self.handle.barrier(channel=0)
        return True


def supports_rank_ordered_peer_rms() -> bool:
    """Whether the fixed-mHC RMS backend needed by shared visibility is
    available."""
    from packaging.version import InvalidVersion, Version
    try:
        import triton
        return Version('3.6.0') <= Version(triton.__version__) < Version('3.8.0')
    except (ImportError, InvalidVersion):
        return False


def _build_rank_ordered_peer_workspace(cpu_group, device_group):
    if cpu_group is None:
        return None
    world_size = dist.get_world_size(device_group)
    if world_size not in (4, 8):
        return None
    import os
    import socket

    try:
        import torch.distributed._symmetric_memory as symm_mem
        available = (hasattr(symm_mem, 'empty') and hasattr(symm_mem, 'rendezvous')
                     and supports_rank_ordered_peer_rms())
    except ImportError:
        available = False
    # shortcut: single-node Hopper TP4/TP8 with common visibility; other layouts retain gathering.
    capable = (available and torch.cuda.get_device_capability() == (9, 0)
               and dist.get_process_group_ranks(cpu_group) == dist.get_process_group_ranks(device_group))
    descriptors = [None] * world_size
    descriptor = (socket.gethostname(), capable, torch.cuda.current_device(), os.getenv('CUDA_VISIBLE_DEVICES'))
    dist.all_gather_object(descriptors, descriptor, group=cpu_group)
    if not all(item[1] for item in descriptors) or len({item[0] for item in descriptors}) != 1:
        return None
    # Symmetric-memory IPC identifies peers by local CUDA ordinal.
    if len({item[2] for item in descriptors}) != world_size or len({item[3] for item in descriptors}) != 1:
        return None
    # Agree before rendezvous so a rank-local allocation failure cannot strand peers.
    try:
        capacity = 32 * 1024 * 1024
        raw = symm_mem.empty(capacity + (capacity + capacity // 8 if world_size == 8 else capacity // 4),
                             dtype=torch.uint8, device='cuda')
    except RuntimeError:
        raw = None
    ready = [None] * world_size
    dist.all_gather_object(ready, raw is not None, group=cpu_group)
    if not all(ready):
        return None
    try:
        workspace = _RankOrderedPeerWorkspace(cpu_group, raw)
        usable = getattr(workspace.handle, 'multicast_ptr', 0) != 0
    except RuntimeError:
        workspace, usable = None, False
    dist.all_gather_object(ready, usable, group=cpu_group)
    return workspace if all(ready) else None


class BatchInvariantCudaCommunicator(DeviceCommunicator):
    """Reduce in process-group rank order, independent of message size.

    NCCL SUM may change its reduction tree when a batch changes size. Gathering is a copy-only collective; explicit
    rank-ordered additions retain the input dtype and fix the arithmetic order for every element, including graph
    replay.
    """

    batch_invariant = True
    completed_work = staticmethod(_OrderedReduceWork)

    def __init__(self, device_group: dist.ProcessGroup, cpu_group: dist.ProcessGroup = None):
        super().__init__(device_group=device_group)
        self.world_size = dist.get_world_size(device_group)
        self._peer_workspace = _build_rank_ordered_peer_workspace(cpu_group, device_group)

    def close(self):
        """Drop the group-owned peer workspace when the communicator shuts
        down."""
        self._peer_workspace = None

    def all_reduce_(self, input: torch.Tensor):
        """Sum in rank order, using all-gather when the peer workspace cannot
        serve the input."""
        if self.world_size == 1 or input.numel() == 0:
            return
        if self._peer_workspace is not None and self._peer_workspace.all_reduce_(input):
            return
        gathered = input.new_empty((self.world_size, input.numel()))
        dist.all_gather_into_tensor(gathered, input.contiguous().view(-1), group=self.device_group)
        if input.is_cuda and input.is_contiguous() and input.dtype in (torch.float16, torch.bfloat16, torch.float32):
            from lmdeploy.pytorch.kernels.cuda.ordered_sum import rank_ordered_sum
            rank_ordered_sum(gathered, input)
        else:
            input.copy_(gathered[0].view(input.shape))
            for rank in range(1, self.world_size):
                input.add_(gathered[rank].view(input.shape))


class CudaCommunicator(DeviceCommunicator):
    """Prepare group-owned providers and dispatch by operation and input
    shape."""

    def __init__(self, cpu_group: dist.ProcessGroup, device_group: dist.ProcessGroup, *,
                 group_name: Literal['tp', 'dcp'],
                 all_reduce_backend: Literal['symm_mem', 'flashinfer'] | None = 'symm_mem',
                 enable_all_gather: bool = True):
        super().__init__(device_group=device_group)
        self._cpu_group = cpu_group
        self._enable_all_gather = enable_all_gather
        self._flashinfer = (FlashInferAllReduce(cpu_group)
                           if group_name == 'tp' and all_reduce_backend == 'flashinfer' else None)
        if self._flashinfer is not None:
            flags = [None] * dist.get_world_size(cpu_group)
            dist.all_gather_object(flags, self._flashinfer.is_available(), group=cpu_group)
            if not all(flags):
                self._flashinfer.close()
                self._flashinfer = None
        self._all_reduce_provider = (SymmetricMemoryAllReduce(cpu_group)
                                    if group_name == 'tp' and all_reduce_backend == 'symm_mem' else None)
        if self._all_reduce_provider is not None:
            self._check_all_reduce_provider()
        if self._all_reduce_provider is not None:
            self._all_reduce_provider.prepare()
            self._check_all_reduce_provider()
        if dist.get_rank(device_group) == 0:
            logger.info('CUDA communication group=%s symmetric_all_reduce=%s flashinfer=%s device=%s',
                        group_name, self._all_reduce_provider is not None,
                        self._flashinfer is not None, torch.cuda.get_device_name())

    def supports_optimized_all_reduce(self) -> bool:
        """Whether TP reductions can be deferred to the following norm."""
        return self._flashinfer is not None or self._all_reduce_provider is not None

    def supports_fused_all_reduce_residual_rms_norm(self) -> bool:
        """Whether FlashInfer can consume the pending TP reduction."""
        return self._flashinfer is not None

    def try_fused_all_reduce_residual_rms_norm(self, input: torch.Tensor, residual: torch.Tensor,
                                              weight: torch.Tensor, eps: float):
        """Try fusion; RMSNorm performs reduction and norm separately on
        fallback."""
        if self._flashinfer is None:
            return None
        return self._flashinfer.fused_all_reduce_residual_rms_norm(
            input=input, residual=residual, weight=weight, eps=eps)

    def _check_all_reduce_provider(self):
        """Keep or retire symmetric all-reduce consistently on every rank."""
        provider = self._all_reduce_provider
        flags = [None] * dist.get_world_size(self._cpu_group)
        dist.all_gather_object(flags, provider.is_available(), group=self._cpu_group)
        if not all(flags):
            provider.close()
            self._all_reduce_provider = None
            logger.info('Symmetric-memory all-reduce unavailable; using process-group fallback')

    def all_reduce_(self, input: torch.Tensor):
        """Reduce in place using the first eligible provider or the process
        group fallback."""
        if self._flashinfer is not None and self._flashinfer.all_reduce_(input):
            return
        if self._all_reduce_provider is not None and self._all_reduce_provider.all_reduce_(input):
            return
        super().all_reduce_(input)

    def create_all_gather_workspace(self, gathered_width: int, device: torch.device, dtype: torch.dtype,
                                    *, dim: int = -1, reuse_sync: bool = True, capacity_bytes: int = 64 * 1024 * 1024):
        """Prepare the optional symmetric-memory workspace for repeated
        gathers."""
        from .symm_mem_allgather import SymmetricMemoryAllGather

        if not self._enable_all_gather:
            return None
        workspace = SymmetricMemoryAllGather(
            self.device_group, dist.get_rank(self.device_group), gathered_width,
            device=device, dtype=dtype, capacity_bytes=capacity_bytes, dim=dim, reuse_sync=reuse_sync)
        workspace.prepare()
        return workspace

    def all_gather(self, input: torch.Tensor, *, dim: int = -1,
                   workspace=None, copy_output: bool = True) -> torch.Tensor:
        """Gather along the requested dimension, reusing the supplied workspace
        if possible."""
        if workspace is not None:
            output = workspace.all_gather(input, dim=dim, copy_output=copy_output)
            if output is not None:
                return output
        return super().all_gather(input, dim=dim)

    def close(self):
        """Release resources held by the optimized collective providers."""
        if self._flashinfer is not None:
            self._flashinfer.close()
            self._flashinfer = None
        if self._all_reduce_provider is not None:
            self._all_reduce_provider.close()
            self._all_reduce_provider = None


def build_cuda_communicator(cpu_group: dist.ProcessGroup, device_group: dist.ProcessGroup,
                            dist_config, *, group_name: Literal['tp', 'dcp'] = 'tp'):
    """Agree on configuration and topology before optional collective setup."""
    from ..batch_invariant import is_batch_invariant_policy_enabled
    compatible = dist_config.dp == 1 and dist_config.ep == 1 and not dist_config.enable_microbatch
    if group_name == 'tp' and (compatible or dist_config.ep > 1) and is_batch_invariant_policy_enabled():
        return BatchInvariantCudaCommunicator(device_group, cpu_group if compatible else None)
    backend = dist_config.communication_backend
    options = get_cuda_communication_policy(dist_config, group_name)
    if options is None:
        return None

    # Legacy opt-ins keep their operation-specific meaning, including with the
    # default nccl policy. auto selects symmetric TP reduction unless FlashInfer
    # is explicitly requested; only auto enables DCP gather optimization.
    flashinfer, symm_reduce, gather = options
    policy = (backend, group_name, flashinfer, symm_reduce, gather)
    device = torch.cuda.current_device()
    local = (policy, socket.gethostname(), device,
             torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device))
    world_size = dist.get_world_size(device_group)
    peers = [None] * world_size
    dist.all_gather_object(peers, local, group=cpu_group)
    if any(peer[0] != policy for peer in peers):
        raise ValueError('communication_backend, group_name and communication environment must agree across ranks')
    if flashinfer and symm_reduce:
        raise ValueError('FlashInfer and symmetric-memory all-reduce cannot be enabled together.')
    if backend == 'nccl' and not (flashinfer or symm_reduce or gather):
        return None

    same_node = all(peer[1] == local[1] for peer in peers)
    same_device = all(peer[3:] == local[3:] for peer in peers)
    peer_access = (same_node and same_device and len({peer[2] for peer in peers}) == world_size
                   and all(peer[2] == device or torch.cuda.can_device_access_peer(device, peer[2]) for peer in peers))
    flags = [None] * world_size
    dist.all_gather_object(flags, peer_access, group=cpu_group)
    if not all(flags):
        if dist.get_rank(device_group) == 0:
            logger.info('Communication policy: process-group fallback (peer topology unavailable)')
        return None

    reduce_backend = ('flashinfer' if flashinfer else
                      'symm_mem' if backend == 'auto' or symm_reduce else None)
    return CudaCommunicator(cpu_group=cpu_group, device_group=device_group,
                            group_name=group_name, all_reduce_backend=reduce_backend, enable_all_gather=gather)
