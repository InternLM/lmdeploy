# Copyright (c) OpenMMLab. All rights reserved.
"""Unique-owner peer stores for unweighted expert terms, before ordered FP32
FMA."""
import socket

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch.multiprocessing.reductions import reduce_tensor

from ..symm_mem_allgather import _get_tid_x

# A fast-path bound, not a limit on BI inputs: larger forwards use reverse dispatch.
PEER_RETURN_CAPACITY = 2048


@triton.jit(do_not_specialize=['Rows'])
def _put_terms_striped(Experts,Indices,Ids,SourceRows,RankPrefix,Peers,
                       Rows,Hidden:tl.constexpr,TopK:tl.constexpr,
                       World:tl.constexpr,Rank:tl.constexpr,Capacity:tl.constexpr,
                       ExpertStride:tl.constexpr,I0:tl.constexpr,I1:tl.constexpr,
                       T0:tl.constexpr,T1:tl.constexpr,Lanes:tl.constexpr,
                       Block:tl.constexpr):
    peer=tl.program_id(0)
    lane=tl.program_id(1)
    start=tl.load(RankPrefix+(peer-1)*World+Rank,peer>0,other=0)
    end=tl.minimum(tl.load(RankPrefix+peer*World+Rank),Rows)
    target=tl.load(Peers+peer).to(tl.pointer_type(tl.bfloat16))
    col=tl.arange(0,Block)
    row=start+lane
    while row<end:
        source_row=tl.load(SourceRows+row)
        for slot in tl.static_range(TopK):
            expert=tl.load(Ids+row*T0+slot*T1)
            index=tl.load(Indices+row*I0+slot*I1)
            if (expert>=0) & (index>=0):
                value=tl.load(Experts+index*ExpertStride+col,col<Hidden,other=0)
                tl.store(target+(source_row*TopK+slot)*Hidden+col,value,
                         (col<Hidden) & (source_row>=0) & (source_row<Capacity))
        row+=Lanes


@triton.jit
def _peer_barrier(Signals, Rank: tl.constexpr, World: tl.constexpr,
                  TimeoutNs: tl.constexpr = 30_000_000_000):
    peer = _get_tid_x()
    if peer < World:
        table = Signals.to(tl.pointer_type(tl.uint64))
        remote = tl.load(table + peer).to(tl.pointer_type(tl.uint32))
        local = tl.load(table + Rank).to(tl.pointer_type(tl.uint32))
        # Match the original EP 30s deadline, including a missing/crashed peer.
        tl.inline_asm_elementwise(
            """
            {
                .reg .u32 previous;
                .reg .u64 started, current, elapsed;
                .reg .pred ready, expired;
                mov.u64 started, %globaltimer;
            send_signal:
                atom.global.release.sys.cas.b32 previous, [$1], 0, 1;
                setp.eq.u32 ready, previous, 0;
                @ready bra wait_signal;
                mov.u64 current, %globaltimer;
                sub.u64 elapsed, current, started;
                setp.ge.u64 expired, elapsed, $3;
                @expired trap;
                bra send_signal;
            wait_signal:
                atom.global.sys.acquire.cas.b32 previous, [$2], 1, 0;
                setp.eq.u32 ready, previous, 1;
                @ready bra complete;
                mov.u64 current, %globaltimer;
                sub.u64 elapsed, current, started;
                setp.ge.u64 expired, elapsed, $3;
                @expired trap;
                bra wait_signal;
            complete:
                mov.u32 $0, previous;
            }
            """,
            '=r,l,l,l', [remote + Rank, local + peer,
                         tl.full((), TimeoutNs, tl.uint64)],
            dtype=tl.int32, is_pure=False, pack=1)


class PeerExpertReturn:
    """One CUDA-IPC slab shared by sequential MoE layers in an EP group."""

    @classmethod
    def create(cls, group, hidden, topk):
        """Create a shared expert-return arena for the ranks in the group."""
        rank, world = dist.get_rank(group), group.size()
        device = torch.cuda.current_device()
        uuid = getattr(torch.cuda.get_device_properties(device), 'uuid', None)
        devices = [None] * world
        dist.all_gather_object(devices, (socket.gethostname(), str(uuid) if uuid else None), group=group)
        if (not all(node == devices[0][0] and identifier for node, identifier in devices)
                or len({identifier for _, identifier in devices}) != world):
            return None
        elements = PEER_RETURN_CAPACITY * topk * hidden
        arena = None
        try:
            # Signals share the allocation, but never overlap payload or another epoch.
            arena = torch.empty(elements + 2 * world, device=device, dtype=torch.bfloat16)
        except torch.OutOfMemoryError:
            pass
        allocations = [None] * world
        dist.all_gather_object(allocations, arena is not None, group=group)
        if not all(allocations):
            return None
        arena[elements:].view(torch.int32).zero_()
        descriptors = [None] * world
        exported = True
        try:
            # Each consumer needs its own IPC ref-counter, not one broadcast counter.
            for peer in range(world):
                if peer != rank:
                    descriptors[peer] = reduce_tensor(arena)
        except RuntimeError:
            exported = False
        exports = [None] * world
        dist.all_gather_object(exports, exported, group=group)
        if not all(exports):
            # No imports started: return every unused consumer counter on all ranks.
            for descriptor in descriptors:
                if descriptor is not None:
                    _, args = descriptor
                    args[4]._release_ipc_counter(args[11], args[12], device=args[6])
            return None
        all_descriptors = [None] * world
        dist.all_gather_object(all_descriptors, descriptors, group=group)
        mapped = []
        for peer, items in enumerate(all_descriptors):
            if peer == rank:
                mapped.append(arena)
            else:
                rebuild, args = items[rank]
                args = list(args)
                # CUDA ordinals are process-local (Ray workers may all see cuda:0).
                args[6] = device
                mapped.append(rebuild(*args))
        owner = cls()
        owner.group, owner.rank, owner.world = group, rank, world
        owner.hidden, owner.topk = hidden, topk
        owner.arena, owner.mapped = arena, mapped
        owner.storage = arena[:elements].view(PEER_RETURN_CAPACITY, topk * hidden)
        owner.peers = torch.tensor([tensor.data_ptr() for tensor in mapped],
                                   device=device, dtype=torch.uint64)
        owner.signals = torch.tensor([tensor.data_ptr() + elements * 2 for tensor in mapped],
                                     device=device, dtype=torch.uint64)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        return owner

    def combine(self, experts, indices, recv_ids, ingress_handle, ids, weights, scale, dtype):
        """Return expert terms to their owner rank and reduce them in slot
        order."""
        from .ep_invariant import reduce_expert_slots
        assert ids.size(0) <= PEER_RETURN_CAPACITY
        # Use the existing system-scope release/acquire CAS epoch protocol.
        _peer_barrier[(1,)](self.signals, self.rank, self.world, num_warps=4)
        if recv_ids.size(0):
            _put_terms_striped[(self.world, 64)](
                experts, indices, recv_ids, ingress_handle[3], ingress_handle[0], self.peers,
                recv_ids.size(0), self.hidden, self.topk, self.world,
                self.rank, PEER_RETURN_CAPACITY, experts.stride(0),
                *indices.stride(), *recv_ids.stride(), 64, triton.next_power_of_2(self.hidden),
                num_warps=8)
        _peer_barrier[(1,)](self.signals, self.rank, self.world, num_warps=4)
        return reduce_expert_slots(self.storage[:ids.size(0)], ids, weights, scale, dtype)

    def close(self):
        """Synchronize outstanding arena accesses before releasing CUDA IPC
        storage."""
        torch.cuda.synchronize(self.arena.device)
        dist.barrier(group=self.group)
        self.peers = self.signals = self.mapped = None
        # Imported IPC references must go before their source owners disappear.
        dist.barrier(group=self.group)
        self.storage = self.arena = None
        torch.cuda.ipc_collect()
