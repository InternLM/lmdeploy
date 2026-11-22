# Copyright (c) OpenMMLab. All rights reserved.
"""Real stateful warmup using isolated framework cache allocations."""
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch

from lmdeploy.pytorch.config import CacheConfig, ModelConfig
from lmdeploy.pytorch.engine.cache_engine import CacheEngine, StateCacheEngine
from lmdeploy.pytorch.engine.cache_engine.plan import BlockCachePlan
from lmdeploy.pytorch.model_inputs import ModelInputs, SequenceInfo, StatefulWarmupPlan


def build_warmup_inputs(plan: StatefulWarmupPlan, history: int, query_length: int, page_size: int,
                        *, device: str | torch.device = 'cuda') -> ModelInputs:
    """Keep every request's state slot and page range disjoint."""
    batch = plan.batch_size
    max_length = plan.prefill_tokens + plan.decode_steps
    pages = (max_length + page_size - 1) // page_size
    block_offsets = torch.arange(1, batch * pages + 1, device=device).reshape(batch, pages)
    slots = tuple(range(1, batch + 1))
    info = SequenceInfo((history,) * batch, (query_length,) * batch, (plan.prefill_tokens,) * batch, slots)
    return ModelInputs(
        input_ids=torch.zeros((1, batch * query_length), dtype=torch.long, device=device),
        seq_length=torch.full((batch,), query_length, dtype=torch.long, device=device),
        history_lengths=torch.full((batch,), history, dtype=torch.long, device=device),
        block_offsets=block_offsets, is_decoding=query_length == 1 and history > 0,
        num_ignored_history=torch.zeros(batch, dtype=torch.long, device=device),
        max_q_seqlen=query_length, max_kv_seqlen=history + query_length,
        sum_kv_seqlen=batch * (history + query_length), sequence_info=info,
        state_offsets=torch.tensor(slots, dtype=torch.long, device=device))


def run_stateful_warmup(
    model: torch.nn.Module,
    model_config: ModelConfig,
    cache_config: CacheConfig,
    block_cache_plan: BlockCachePlan,
    plans: Sequence[StatefulWarmupPlan],
    forward: Callable[[ModelInputs, CacheEngine, StateCacheEngine], Mapping[str, Any]],
    cache_stream: torch.cuda.Stream,
) -> None:
    """Release scratch state/pages on success or exception, never bind live
    caches.

    ``forward`` receives these two temporary cache owners. It follows the same
    StepContext, reset, model and LM-head paths as ordinary inference. Production
    callers must run this before live cache allocation so the private pools
    do not overlap the configured KV/state capacity. The caller supplies its
    forward stream context; all queued warmup work completes before return.
    """
    if model_config.state_cache_is_indexed or cache_config.compact_state_capacity is not None:
        raise ValueError('Stateful warmup currently requires non-indexed state caches.')
    for plan in plans:
        page_size = cache_config.kernel_block_size
        pages = (plan.prefill_tokens + plan.decode_steps + page_size - 1) // page_size
        kernel_blocks = 1 + plan.batch_size * pages
        factor = block_cache_plan.kernel_blocks_per_logical_block
        scratch_config = replace(cache_config, num_gpu_blocks=(kernel_blocks + factor - 1) // factor,
                                 num_cpu_blocks=0, num_state_caches=plan.batch_size + 1,
                                 max_batches=plan.batch_size, enable_prefix_caching=False)
        cache = state = output = None
        try:
            cache = CacheEngine(scratch_config, cache_stream=cache_stream, block_cache_plan=block_cache_plan)
            state = StateCacheEngine(scratch_config, model_config)
            steps = [(0, plan.prefill_tokens)] + [(plan.prefill_tokens + i, 1) for i in range(plan.decode_steps)]
            for history, count in steps:
                inputs = build_warmup_inputs(plan, history, count, page_size)
                output = forward(inputs, cache, state)
                hidden = output['hidden_states'].flatten(0, 1)
                last = inputs.seq_length.cumsum(0) - 1
                model.get_logits(hidden.index_select(0, last))
            torch.cuda.synchronize()
        finally:
            # Allocation owners are local; graph capture is deliberately not
            # used, so no retained graph references outlive these buffers.
            del output, state, cache


def warmup_stateful_graphs(samples, cache, state, forward):
    """Borrow disjoint pages and slots while the worker is quiescent.

    Capture uses live allocation addresses. Restore every borrowed entry before admitting requests, including on weight
    refresh or cancellation.
    """
    from itertools import accumulate

    page_size = cache.cache_config.kernel_block_size
    blocks = cache.gpu_allocation.pools
    states = state.allocation.pools
    page_limit = min(pool.tensor.size(pool.entry_axis) for pool in blocks) - 1
    slot_limit = min(pool.tensor.size(pool.entry_axis) for pool in states) - 1
    layouts = []
    for histories, counts, decoding in samples:
        widths = tuple((h + q + page_size - 1) // page_size for h, q in zip(histories, counts))
        if sum(widths) <= page_limit and len(widths) <= slot_limit:
            layouts.append((histories, counts, decoding, widths))
    if not layouts:
        return
    pages = max(sum(x[3]) for x in layouts)
    slots = max(len(x[0]) for x in layouts)
    borrowed = [pool.tensor.narrow(pool.entry_axis, 1, count)
                for pools, count in ((blocks, pages), (states, slots)) for pool in pools]
    saved = [view.clone() for view in borrowed]
    try:
        for view in borrowed:
            view.zero_()
        for histories, counts, decoding, widths in layouts:
            batch = len(counts)
            ids = tuple(range(1, batch + 1))
            info = SequenceInfo(histories, counts, tuple(h + q for h, q in zip(histories, counts)), ids)
            starts = tuple(accumulate(widths, initial=1))
            table = [list(range(start, start + w)) + [0] * (max(widths) - w) for start, w in zip(starts, widths)]
            device = borrowed[0].device
            inputs = ModelInputs(input_ids=torch.zeros((1, sum(counts)), dtype=torch.long, device=device),
                                 seq_length=torch.tensor(counts, device=device),
                                 history_lengths=torch.tensor(histories, device=device),
                                 block_offsets=torch.tensor(table, device=device), is_decoding=decoding,
                                 num_ignored_history=torch.zeros(batch, dtype=torch.long, device=device),
                                 max_q_seqlen=max(counts), max_kv_seqlen=max(info.prompt_lengths),
                                 sum_kv_seqlen=sum(info.prompt_lengths), sequence_info=info,
                                 state_offsets=torch.tensor(ids, device=device))
            forward(inputs)
    finally:
        for dst, src in zip(borrowed, saved):
            dst.copy_(src)
