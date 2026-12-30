# Copyright (c) OpenMMLab. All rights reserved.
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['size'])
def _rank_ordered_sum_kernel(Gathered, Out, size, ranks: tl.constexpr, BLOCK: tl.constexpr):
    size = tl.cast(size, tl.int64)
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(Gathered + offset, offset < size, 0)
    for rank in tl.static_range(1, ranks):
        other = tl.load(Gathered + rank * size + offset, offset < size, 0)
        # Match input.add_: round after EVERY rank, not only at the final store.
        value = (value.to(tl.float32) + other.to(tl.float32)).to(Out.dtype.element_ty)
    tl.store(Out + offset, value, offset < size)


def rank_ordered_sum(gathered: torch.Tensor, out: torch.Tensor):
    """Reduce contiguous rank-major contributions into contiguous output in
    place."""
    size = out.numel()
    if size:
        _rank_ordered_sum_kernel[(triton.cdiv(size, 1024),)](
            gathered, out, size, gathered.shape[0], 1024, enable_fp_fusion=False)


# Continuous batching changes extents, not the rank-ordered arithmetic. Keep
# extents runtime arguments so each new token count does not compile a binary.
@triton.jit(do_not_specialize=['size'])
def _rank_ordered_peer_sum_kernel(Peers, Out, size, ranks: tl.constexpr, BLOCK: tl.constexpr):
    size = tl.cast(size, tl.int64)
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(Peers[0] + offset, offset < size, 0)
    for rank in tl.static_range(1, ranks):
        other = tl.load(Peers[rank] + offset, offset < size, 0)
        # Match input.add_: preserve input-dtype rounding after EVERY rank.
        value = (value.to(tl.float32) + other.to(tl.float32)).to(Out.dtype.element_ty)
    tl.store(Out + offset, value, offset < size)


def rank_ordered_peer_sum(peers: list[torch.Tensor], out: torch.Tensor):
    """Rank-ordered peer reads; caller owns publication/reuse barriers."""
    size = out.numel()
    if size:
        _rank_ordered_peer_sum_kernel[(triton.cdiv(size, 128),)](
            tuple(peers), out, size, len(peers), 128, enable_fp_fusion=False)


@triton.jit(do_not_specialize=['OwnerRank', 'size', 'shard_size'])
def _rank_ordered_peer_shard_kernel(Peers, Shard, OwnerRank, size, shard_size,
                                    ranks: tl.constexpr, BLOCK: tl.constexpr):
    size = tl.cast(size, tl.int64)
    shard_size = tl.cast(shard_size, tl.int64)
    local = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    offset = OwnerRank * shard_size + local
    valid = (local < shard_size) & (offset < size)
    value = tl.load(Peers[0] + offset, valid, 0)
    for rank in tl.static_range(1, ranks):
        other = tl.load(Peers[rank] + offset, valid, 0)
        value = (value.to(tl.float32) + other.to(tl.float32)).to(Shard.dtype.element_ty)
    tl.store(Shard + local, value, valid)


@triton.jit(do_not_specialize=['size', 'shard_size'])
def _copy_peer_shards_kernel(Shards, Out, size, shard_size, ranks: tl.constexpr, BLOCK: tl.constexpr):
    size = tl.cast(size, tl.int64)
    shard_size = tl.cast(shard_size, tl.int64)
    owner = tl.program_id(1)
    local = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    offset = owner * shard_size + local
    valid = (local < shard_size) & (offset < size)
    for rank in tl.static_range(ranks):
        if owner == rank:
            value = tl.load(Shards[rank] + local, valid, 0)
            tl.store(Out + offset, value, valid)


def rank_ordered_peer_shard(peers, shard, owner_rank: int, size: int):
    """Reduce only the caller's output partition with the unchanged rank
    tree."""
    shard_size = triton.cdiv(size, len(peers) * 128) * 128
    if size:
        _rank_ordered_peer_shard_kernel[(triton.cdiv(shard_size, 128),)](
            tuple(peers), shard, owner_rank, size, shard_size, len(peers), 128,
            enable_fp_fusion=False)
    return shard_size


@triton.jit(do_not_specialize=['OwnerRank', 'MulticastPtr', 'size', 'shard_size'])
def _rank_ordered_peer_multicast_kernel(Peers, MulticastPtr, OwnerRank, size, shard_size):
    size = tl.cast(size, tl.int64)
    shard_size = tl.cast(shard_size, tl.int64)
    local = tl.program_id(0).to(tl.int64) * 128 + tl.arange(0, 128)
    offset = OwnerRank * shard_size + local
    valid = (local < shard_size) & (offset < size)
    value = tl.load(Peers[0] + offset, valid, 0, cache_modifier='.cg')
    for rank in tl.static_range(1, 8):
        value += tl.load(Peers[rank] + offset, valid, 0, cache_modifier='.cg')
    # Input and MC output are disjoint. The UC output consumer fences both alias
    # transitions; multicast only copies the already rank-ordered FP32 result.
    tl.inline_asm_elementwise(
        '{ .reg .pred p; setp.ne.u32 p, $3, 0; '
        '@p multimem.st.relaxed.sys.global.f32 [$1], $2; mov.u32 $0, 0; }',
        constraints='=r,l,f,r', args=[MulticastPtr + offset * 4, value, valid.to(tl.int32)],
        dtype=tl.int32, is_pure=False, pack=1)


def rank_ordered_peer_multicast(peers, multicast_ptr: int, owner_rank: int, size: int):
    """Ordered FP32 reduction with copy-only broadcast to disjoint MC
    output."""
    shard_size = triton.cdiv(size, 8 * 128) * 128
    _rank_ordered_peer_multicast_kernel[(triton.cdiv(shard_size, 128),)](
        tuple(peers), multicast_ptr, owner_rank, size, shard_size,
        num_warps=4, enable_fp_fusion=False)


def copy_peer_shards(shards, out, shard_size: int):
    """Copy disjoint, already-reduced partitions; no cross-partition
    arithmetic."""
    if out.numel():
        # Large masked tiles can spill; only widen whole, aligned shards.
        aligned = out.numel() == shard_size * len(shards) and shard_size % 8192 == 0
        supported = out.dtype in (torch.float32, torch.bfloat16, torch.float16)
        block = (8192 if out.nbytes >= 16 * 1024 * 1024 and aligned and supported else
                 2048 if out.nbytes >= 4 * 1024 * 1024 else 128)
        _copy_peer_shards_kernel[(triton.cdiv(shard_size, block), len(shards))](
            tuple(shards), out, out.numel(), shard_size, len(shards), block)


@triton.jit(do_not_specialize=['size'])
def _copy_multicast_output_kernel(Src, Out, size, BLOCK: tl.constexpr):
    size = tl.cast(size, tl.int64)
    lane = tl.arange(0, 128)
    # Fence a fixed-width token tile rather than every payload element.
    token = tl.inline_asm_elementwise(
        '{ fence.proxy.alias; mov.u32 $0, 0; }', constraints='=r,r', args=[lane],
        dtype=tl.int32, is_pure=False, pack=1)
    tokens = tl.broadcast_to(token[None, :], (BLOCK // 128, 128)).reshape(BLOCK)
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK) + tokens
    value = tl.load(Src + offset, offset < size, 0, cache_modifier='.cg')
    tl.store(Out + offset, value, offset < size)
    # Finish every UC read before fencing the next round's MC output reuse.
    tl.debug_barrier()
    tl.inline_asm_elementwise(
        '{ fence.proxy.alias; mov.u32 $0, 0; }', constraints='=r,r', args=[lane],
        dtype=tl.int32, is_pure=False, pack=1)


def copy_multicast_output(source: torch.Tensor, out: torch.Tensor):
    """Consume MC-written output, then protect the next round's alias reuse."""
    _copy_multicast_output_kernel[(triton.cdiv(out.numel(), 1024),)](
        source, out, out.numel(), 1024, num_warps=4)
