# Copyright (c) OpenMMLab. All rights reserved.
"""Preserve expert terms until source-rank accumulation, as in DeepEP LL."""
import functools
import inspect

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_slot(Experts, Indices, Ids, Out, N: tl.constexpr, H: tl.constexpr,
                 ES: tl.constexpr, IS0: tl.constexpr, IS1: tl.constexpr,
                 TS0: tl.constexpr, TS1: tl.constexpr, SLOT: tl.constexpr,
                 BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offset // H, offset % H
    valid = row < N
    expert = tl.load(Ids + row * TS0 + SLOT * TS1, valid, other=-1)
    index = tl.load(Indices + row * IS0 + SLOT * IS1,
                    valid & (expert >= 0),
                    other=-1)
    value = tl.load(Experts + index * ES + col,
                    valid & (expert >= 0) & (index >= 0),
                    other=0)
    tl.store(Out + offset, value, valid)


def gather_expert_slot(experts: torch.Tensor, indices: torch.Tensor,
                       ids: torch.Tensor, slot: int, out: torch.Tensor):
    """Copy one unweighted term, zeroing slots owned by another EP rank."""
    assert out.is_contiguous() and experts.stride(-1) == 1
    if out.numel() == 0:
        return
    _gather_slot[(triton.cdiv(out.numel(), 512), )](experts, indices, ids, out,
                                                    out.size(0), out.size(1),
                                                    experts.stride(0),
                                                    *indices.stride(),
                                                    *ids.stride(), slot, 512)


@triton.jit
def _accumulate_slot(Acc, Values, Ids, Weights, N: tl.constexpr,
                     H: tl.constexpr, TS0: tl.constexpr, TS1: tl.constexpr,
                     WS0: tl.constexpr, WS1: tl.constexpr, SLOT: tl.constexpr,
                     SCALE: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = offset // H
    valid = row < N
    expert = tl.load(Ids + row * TS0 + SLOT * TS1, valid, other=-1)
    weight = tl.load(Weights + row * WS0 + SLOT * WS1, valid, other=0).to(
        tl.float32) * SCALE
    value = tl.load(Values + offset, valid, other=0).to(tl.float32)
    acc = tl.load(Acc + offset, valid, other=0)
    # LL scales weights first, then visits top-k slots in order with FP32 FMA.
    acc = tl.where(expert >= 0, tl.fma(value, weight, acc), acc)
    tl.store(Acc + offset, acc, valid)


def accumulate_expert_slot_(acc: torch.Tensor, values: torch.Tensor,
                            ids: torch.Tensor, weights: torch.Tensor,
                            slot: int, output_scale: float):
    """Accumulate without an intermediate BF16 partial-sum store."""
    assert acc.dtype == torch.float32 and acc.is_contiguous(
    ) and values.is_contiguous()
    if acc.numel() == 0:
        return
    _accumulate_slot[(triton.cdiv(acc.numel(),
                                  512), )](acc, values, ids, weights,
                                           acc.size(0), acc.size(1),
                                           *ids.stride(), *weights.stride(),
                                           slot, output_scale, 512)


@triton.jit(do_not_specialize=['NumTokens'])
def _pack_expert_slots_kernel(Experts, Indices, Ids, Out,
                              NumTokens, Hidden: tl.constexpr,
                              TopK: tl.constexpr, ExpertStride: tl.constexpr,
                              IndexRowStride: tl.constexpr,
                              IndexSlotStride: tl.constexpr,
                              IdRowStride: tl.constexpr,
                              IdSlotStride: tl.constexpr, Block: tl.constexpr):
    offset = tl.program_id(0) * Block + tl.arange(0, Block)
    row = offset // (TopK * Hidden)
    slot = (offset // Hidden) % TopK
    col = offset % Hidden
    valid = row < NumTokens
    expert = tl.load(Ids + row * IdRowStride + slot * IdSlotStride,
                     valid,
                     other=-1)
    index = tl.load(Indices + row * IndexRowStride + slot * IndexSlotStride,
                    valid & (expert >= 0),
                    other=-1)
    value = tl.load(Experts + index * ExpertStride + col,
                    valid & (expert >= 0) & (index >= 0),
                    other=0)
    tl.store(Out + offset, value, valid)


def pack_expert_slots(experts, indices, ids):
    """Pack expert contributions in per-token top-k slots before transporting
    them."""
    num_tokens, top_k = ids.shape
    hidden = experts.size(1)
    out = experts.new_empty((num_tokens, top_k * hidden))
    if out.numel():
        _pack_expert_slots_kernel[(triton.cdiv(out.numel(), 512), )](
            experts, indices, ids, out, num_tokens, hidden, top_k,
            experts.stride(0), *indices.stride(), *ids.stride(), 512)
    return out


@triton.jit(do_not_specialize=['NumTokens'])
def _reduce_expert_slots_kernel(
        Packed, Ids, Weights, Out, NumTokens,
        Hidden: tl.constexpr, TopK: tl.constexpr, IdRowStride: tl.constexpr,
        IdSlotStride: tl.constexpr, WeightRowStride: tl.constexpr,
        WeightSlotStride: tl.constexpr, OutputScale: tl.constexpr,
        Block: tl.constexpr):
    offset = tl.program_id(0) * Block + tl.arange(0, Block)
    row = offset // Hidden
    col = offset % Hidden
    valid = row < NumTokens
    acc = tl.full((Block, ), 0, tl.float32)
    for slot in tl.static_range(TopK):
        expert = tl.load(Ids + row * IdRowStride + slot * IdSlotStride,
                         valid,
                         other=-1)
        weight = tl.load(
            Weights + row * WeightRowStride + slot * WeightSlotStride,
            valid,
            other=0).to(tl.float32) * OutputScale
        value = tl.load(Packed + row * (TopK * Hidden) + slot * Hidden + col,
                        valid,
                        other=0).to(tl.float32)
        acc = tl.where(expert >= 0, tl.fma(value, weight, acc), acc)
    tl.store(Out + offset, acc, valid)


def reduce_expert_slots(packed, ids, weights, scale, dtype, *, out=None):
    """Apply routing weights and accumulate the packed slots in a fixed
    order."""
    num_tokens, top_k = ids.shape
    hidden = packed.size(1) // top_k
    if out is None:
        out = torch.empty((num_tokens, hidden), dtype=dtype, device=packed.device)
    if out.numel():
        _reduce_expert_slots_kernel[(triton.cdiv(out.numel(), 512), )](
            packed, ids, weights, out, num_tokens, hidden, top_k,
            *ids.stride(), *weights.stride(), scale, 512)
    return out


@triton.jit(do_not_specialize=['Rows'])
def _expert_return_metadata_kernel(
        Indices, Ids, SourceRows, RankPrefix, Destinations, Keys, Rows,
        TopK: tl.constexpr, World: tl.constexpr, Rank: tl.constexpr,
        IndexRowStride: tl.constexpr, IndexSlotStride: tl.constexpr,
        IdRowStride: tl.constexpr, IdSlotStride: tl.constexpr,
        Block: tl.constexpr):
    offset = tl.program_id(0) * Block + tl.arange(0, Block)
    row, slot = offset // TopK, offset % TopK
    valid = row < Rows
    expert = tl.load(Ids + row * IdRowStride + slot * IdSlotStride, valid, other=-1)
    index = tl.load(Indices + row * IndexRowStride + slot * IndexSlotStride, valid, other=-1)
    valid = valid & (expert >= 0) & (index >= 0)
    source_rank = tl.full((Block,), 0, tl.int32)
    for rank in tl.static_range(World - 1):
        end = tl.load(RankPrefix + rank * World + Rank)
        source_rank += (row >= end).to(tl.int32)
    source_row = tl.load(SourceRows + row, valid, other=0)
    tl.store(Destinations + index, source_rank, valid)
    # Dispatch copies this metadata; it is not a routing probability.
    tl.store(Keys + index, (source_row * TopK + slot).to(tl.float32), valid)


@triton.jit(do_not_specialize=['Rows', 'Bound'])
def _scatter_expert_returns_kernel(
        Values, Keys, ValidIds, Out, Rows, Hidden: tl.constexpr,
        Bound, Block: tl.constexpr):
    offset = tl.program_id(0) * Block + tl.arange(0, Block)
    row, col = offset // Hidden, offset % Hidden
    active = tl.load(ValidIds + row, row < Rows, other=-1) >= 0
    key = tl.load(Keys + row, (row < Rows) & active, other=-1).to(tl.int32)
    valid = (row < Rows) & (key >= 0) & (key < Bound)
    value = tl.load(Values + offset, valid, other=0)
    # Each original source token/slot has exactly one expert-output owner.
    tl.store(Out + key * Hidden + col, value, valid)


@functools.cache
def _expert_return_config(buffer_type):
    # Older DeepEP ABIs retain the existing packed transport.
    if 'num_worst_tokens' not in inspect.signature(buffer_type.dispatch).parameters:
        return None
    from deep_ep_cpp import Config
    return Config(120, 6, 256, 6, 128)


def _reverse_expert_terms(buffer, handle, experts, indices, recv_ids,
                          topk_ids, topk_weights, output_scale, out_dtype, config):
    """Return only real expert terms, then retain the existing ordered FMA."""
    num_tokens, top_k = topk_ids.shape
    hidden = experts.size(1)
    # FP32 dispatch metadata must represent the source token/slot exactly.
    assert num_tokens * top_k < 2**24
    destinations = torch.full((experts.size(0), 1), -1, dtype=torch.int64, device=experts.device)
    keys = torch.empty((experts.size(0), 1), dtype=torch.float32, device=experts.device)
    if recv_ids.size(0):
        _expert_return_metadata_kernel[(triton.cdiv(recv_ids.numel(), 256),)](
            indices, recv_ids, handle[3], handle[0], destinations, keys,
            recv_ids.size(0), top_k, buffer.group_size, buffer.rank,
            *indices.stride(), *recv_ids.stride(), 256)
    per_rank, per_rdma, per_expert, mask, _ = buffer.get_dispatch_layout(destinations, buffer.group_size)
    values, valid_ids, returned_keys, _, _, _ = buffer.dispatch(
        experts, topk_idx=destinations, topk_weights=keys,
        num_tokens_per_rank=per_rank, num_tokens_per_rdma_rank=per_rdma,
        num_tokens_per_expert=per_expert, is_token_in_rank=mask,
        expert_alignment=1, num_worst_tokens=max(1, num_tokens * top_k), config=config)
    packed = torch.zeros((num_tokens, top_k * hidden), dtype=experts.dtype, device=experts.device)
    if values.numel():
        _scatter_expert_returns_kernel[(triton.cdiv(values.numel(), 512),)](
            values, returned_keys, valid_ids, packed, values.size(0), hidden,
            num_tokens * top_k, 512)
    return reduce_expert_slots(packed, topk_ids, topk_weights, output_scale, out_dtype)


def combine_expert_terms(dispatcher, experts, indices, recv_ids, hidden_states,
                         topk_ids, topk_weights, output_scale, out_dtype):
    """Return unsummed terms and reproduce LL's source-rank FP32 slot FMA."""
    from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
    manager = get_step_ctx_manager()
    context = manager.current_context() if manager is not None else None
    meta = getattr(context, 'dp_meta', None)
    maximum = getattr(meta, 'max_num_tokens', None)
    if (maximum is not None and len(dispatcher.handle) == 6
            and experts.dtype == torch.bfloat16):
        from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPBuffer
        peer = DeepEPBuffer.get_peer_return(dispatcher.group, experts.size(1), topk_ids.size(1))
        if peer is not None:
            output = peer.combine(experts, indices, recv_ids, dispatcher.handle,
                                  topk_ids, topk_weights, output_scale, out_dtype,
                                  max_num_tokens=maximum)
            dispatcher.release()
            return output
    width = hidden_states.size(-1) * topk_ids.size(1)
    buffer = getattr(dispatcher, 'buffer_expert_return', None)
    if (buffer is not dispatcher.buffer_normal and getattr(buffer, 'group_size', 0) in (4, 8)
            and len(dispatcher.handle) == 6
            and experts.dtype == torch.bfloat16):
        config = _expert_return_config(type(buffer))
        if config is not None and getattr(buffer, 'num_nvl_bytes', 0) >= config.get_nvl_buffer_size_hint(
                experts.size(1) * experts.element_size(), buffer.group_size):
            output = _reverse_expert_terms(buffer, dispatcher.handle, experts, indices, recv_ids,
                                            topk_ids, topk_weights, output_scale, out_dtype, config)
            dispatcher.release()
            return output
    if width <= getattr(dispatcher, 'normal_combine_capacity', 0):
        packed = pack_expert_slots(experts, indices, recv_ids)
        values, _ = dispatcher.combine_normal(packed, dispatcher.handle)
        output = reduce_expert_slots(values, topk_ids, topk_weights,
                                     output_scale, out_dtype)
        dispatcher.release()
        return output
    # A pre-existing narrower shared buffer retains the exact slotwise fallback.
    slots = hidden_states.new_empty((recv_ids.size(0), hidden_states.size(-1)))
    accumulator = torch.zeros_like(hidden_states, dtype=torch.float32)
    handle = dispatcher.handle
    # shortcut: one Normal transport per slot; fuse only after measuring its cost.
    for slot in range(topk_ids.size(1)):
        gather_expert_slot(experts, indices, recv_ids, slot, slots)
        values, _ = dispatcher.combine_normal(slots, handle)
        accumulate_expert_slot_(accumulator, values, topk_ids, topk_weights,
                                slot, output_scale)
    dispatcher.release()
    return accumulator.to(out_dtype)
