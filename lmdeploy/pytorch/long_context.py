# Copyright (c) OpenMMLab. All rights reserved.
"""Shared planning helpers for prefill chunks and state checkpoints."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import chain
from math import gcd
from typing import TYPE_CHECKING

from lmdeploy.pytorch import envs

if TYPE_CHECKING:
    from lmdeploy.pytorch.messages import SchedulerSequence
    from lmdeploy.pytorch.multimodal.data_type import MultiModalInputs


def mixed_prefill_eligible(seq: 'SchedulerSequence') -> bool:
    """Only generate ordinary text with GPU-resident per-token sampling
    state."""
    param = seq.sampling_param
    return (param.max_new_tokens > 0 and seq.logprob_start_pos < 0
            and not seq.return_logits and not seq.return_ce_loss
            and not (getattr(getattr(seq, '_seq_meta', None), 'prefix_reuse_alignment', 0)
                     and getattr(seq, 'return_routed_experts', False))
            and not getattr(seq, 'require_all_logits', False)
            and getattr(param, 'repetition_penalty', 1.0) == 1.0
            and not getattr(param, 'repetition_ngram_size', 0)
            and not getattr(param, 'logits_processors', None)
            and not getattr(param, 'response_format', None)
            and not getattr(seq, 'history_embeddings', None)
            and not seq.get_input_multimodals()
            and not getattr(seq, 'preserve_cache', False)
            and getattr(seq, 'pd_prompt_tokens', None) is None)


@dataclass
class LongContextChunkPlan:
    """Boundary and payload decision for one long-context chunk.

    The planner is shared by the scheduler and input maker so both sides make
    the same chunk-boundary decision.  Scheduler code mostly consumes the
    absolute ``chunk_end`` as the temporary KV limit for a non-final chunk,
    while input construction consumes ``chunk_size`` and ``multimodals`` to
    build the next eager chunk forward.

    Args:
        chunk_limit: Effective per-chunk token budget.  This starts from
            ``max_prefill_token_num`` and may be raised to fit an indivisible
            multimodal span.
        chunk_start: Absolute prompt position where the next suffix chunk
            starts.  This is normally ``seq.num_history_ids`` after any
            accepted prefix-cache hit has advanced the sequence.
        chunk_end: Exclusive absolute prompt position where the planned chunk
            ends.  If a multimodal span would cross the budget boundary, this
            is clamped back to the span start, including the preceding token
            when the draft consumes shifted inputs.
        chunk_size: Number of tokens to send in the next forward,
            ``chunk_end - chunk_start``.
        is_last_chunk: Whether this chunk reaches the end of the prefill.
            Last chunks are handled as normal prefill so they can merge into
            persistent decode state.
        multimodals: Remaining multimodal payloads wholly contained in this
            chunk, or ``None`` when the caller does not need payloads or no
            multimodal data is emitted for this chunk.
    """

    chunk_limit: int
    chunk_start: int
    chunk_end: int
    chunk_size: int
    is_last_chunk: bool
    multimodals: 'MultiModalInputs|None'
    # Exact compact-state boundary c, independent of the model-forward end e.
    # Zero means no compact checkpoint candidate; legacy uses chunk_end.
    checkpoint_step: int = 0


def sort_long_context_multimodals(multimodals: 'MultiModalInputs') -> 'MultiModalInputs':
    """Return multimodals sorted by prompt start within each modality."""
    output = defaultdict(list)
    for modal_type, modal_datas in multimodals.items():
        output[modal_type] = sorted(modal_datas, key=lambda data: data.start)
    return output


def has_long_context_multimodal(multimodals: 'MultiModalInputs') -> bool:
    """Return whether at least one multimodal span remains."""
    return any(len(modal_datas) > 0 for modal_datas in multimodals.values())


def _iter_sorted_multimodals(multimodals: 'MultiModalInputs'):
    multimodal_data = []
    for modal_type, modal_datas in multimodals.items():
        if len(modal_datas) == 0:
            continue
        multimodal_data += [(modal_type, data) for data in modal_datas]

    yield from sorted(multimodal_data, key=lambda item: item[1].start)


def _iter_multimodal_chunk_spans(sorted_multimodals, input_shift: int):
    """Merge spans that share a shifted draft-input dependency."""
    group_start = group_end = 0
    for _, data in sorted_multimodals:
        span_start = max(0, data.start - input_shift)
        if span_start >= group_end:
            if group_end > group_start:
                yield group_start, group_end
            group_start = span_start
        group_end = max(group_end, data.end)
    if group_end > group_start:
        yield group_start, group_end


def get_long_context_chunk_capacity(seq: 'SchedulerSequence', max_prefill_token_num: int) -> int:
    """Return the static token capacity, including indivisible multimodal
    spans."""
    mm_for_chunk_limit = seq.get_chunk_limit_multimodals()
    spans = _iter_multimodal_chunk_spans(_iter_sorted_multimodals(mm_for_chunk_limit), seq.prefill_input_shift)
    max_span = max((end - start for start, end in spans), default=0)
    return max(max_prefill_token_num, max_span)


def mixed_chunk_budget(seq: 'SchedulerSequence', budget: int, floor: int, alignment: int, capacity: int) -> int:
    """Absorb a previously reserved tail if another aligned split is
    impossible.

    Only a continuation with at least a floor-sized turn may borrow from the remaining physical capacity. A smaller turn
    must retain its context.
    """
    start = seq.num_history_ids
    size = seq.num_token_ids
    if start and 0 < floor <= budget < size < 2 * floor and size <= capacity:
        align = alignment or seq.block_size
        if (start + size - floor) // align * align <= start:
            return size
    return budget


def _tail_safe_checkpoint(seq: 'SchedulerSequence', step: int, floor: int = 0) -> int:
    """Apply the same absolute boundary in scheduling, chunking and checkpoint
    publication."""
    floor = floor or getattr(seq._seq_meta, 'mixed_prefill_min_final_chunk_tokens', 0)
    if floor > 0:
        end = seq.num_history_ids + seq.num_token_ids
        if 0 < end - step < floor:
            alignment = seq._seq_meta.prefill_save_alignment
            return max(0, (end - floor) // alignment * alignment)
    return step


def get_last_prefill_save_step(seq: 'SchedulerSequence', min_final_chunk_tokens: int = 0) -> int | None:
    """Return the last reusable aligned state boundary for the whole input
    turn.

    Use the fixed input end and full multimodal history so chunk progress and cache hits cannot move the boundary. The
    shifted draft input must stay with its multimodal span, even when local prefix caching is disabled.
    """
    alignment = seq._seq_meta.prefill_save_alignment
    if not alignment:
        return None
    input_shift = max(seq.prefill_input_shift, seq._seq_meta.prefix_cache_token_lookahead)
    floor = min_final_chunk_tokens or getattr(seq._seq_meta, 'mixed_prefill_min_final_chunk_tokens', 0)
    step = (seq.input_end_pos - max(1, input_shift, floor)) // alignment * alignment
    if step <= 0:
        return None

    spans = [(max(0, span.start - input_shift), span.end)
             for span in chain(seq.prefix_cache.multimodal_spans, seq.history_embeddings.embeddings)]
    # Descending starts let each rewind visit any earlier overlapping span next.
    for start, end in sorted(spans, reverse=True):
        if start < step < end:
            step = start // alignment * alignment
    return step or None


def store_grid_points(end: int | None, interval: int, keep: int, predecessor: int = 0) -> range:
    """Return selected internal positions in forward order, excluding the first
    covered target.

    The consecutive coverage bands (T-D, T] are disjoint and touch. The deepest recoverable S at or before E-D therefore
    identifies the first covered T in descending order.
    """
    if not end or interval <= 0 or keep == 0:
        return range(0)
    count = (end - 1) // interval
    if 0 < predecessor <= end - interval:
        count = (end - predecessor) // interval - 1
    if keep > 0:
        count = min(count, keep)
    return range(end - count * interval, end, interval)


def get_store_interval_checkpoint(seq: 'SchedulerSequence', start: int, end: int, interval: int) -> int:
    """Find the first selected, safe internal boundary in this forward."""
    meta = seq._seq_meta
    stride = meta.compact_prefill_checkpoint_stride
    if (interval <= 0 or not stride or not meta.enable_mooncake_store or not meta.prefill_save_last_only
            or interval % meta.prefill_save_alignment or interval % stride or seq.history_embeddings
            or seq.logprob_start_pos >= 0):
        return 0
    points = store_grid_points(get_last_prefill_save_step(seq), interval, envs.store_checkpoint_keep,
                               seq.prefix_cache.store_prefill_predecessor)
    first = max(0, (start - points.start) // interval + 1)
    for step in points[first:]:
        if step > end:
            break
        if seq.is_prefix_cache_boundary_safe(step):
            return step
    return 0


def get_decode_save_step(seq: 'SchedulerSequence', min_step: int, max_step: int) -> int | None:
    """Choose a checkpoint within the state history retained by one forward.

    The inclusive bounds describe retained states, not accepted tokens. The caller must verify acceptance and lookahead
    before saving. Planning never advances the last successful save position.

    A missed first save retries on prefill alignment. Later retries use the same gcd alignment as Store lookups so every
    saved boundary remains discoverable. An overwritten state cannot be saved retroactively.
    """
    meta = seq._seq_meta
    if not meta.prefill_save_alignment or seq.logprob_start_pos >= 0:
        return None
    if not meta.enable_prefix_caching and seq.prefix_cache.decode_store_save_pending:
        return None
    interval = meta.prefix_cache_decode_state_interval
    last_step = seq.prefix_cache.last_decode_save_step
    if meta.prefix_cache_decode_save_first:
        if last_step < 0:
            alignment = meta.prefill_save_alignment
            step = (seq.input_end_pos + alignment - 1) // alignment * alignment
        elif interval:
            alignment = gcd(meta.prefill_save_alignment, interval)
            step = last_step + interval
        else:
            return None
    elif interval:
        alignment = interval
        step = (seq.input_end_pos // interval + 1) * interval
    else:
        return None
    if step < min_step:
        step = (min_step + alignment - 1) // alignment * alignment
    if 0 < step <= max_step and seq.is_prefix_cache_boundary_safe(step):
        return step
    return None


def limit_long_context_checkpoint(seq: 'SchedulerSequence', limit: int, min_final_chunk_tokens: int = 0) -> int:
    """Cut only when an internal checkpoint cannot be exported directly."""
    alignment = seq._seq_meta.prefill_save_alignment
    if alignment and seq._seq_meta.enable_prefix_caching and not seq._seq_meta.prefill_save_last_only:
        # Matching leaves at least one input for logits, so an identical prompt
        # can reuse the preceding aligned state instead of its final state.
        step = ((seq.input_end_pos - 1) // alignment) * alignment
        step = _tail_safe_checkpoint(seq, step, min_final_chunk_tokens)
        if seq.num_history_ids < step and seq.is_prefix_cache_boundary_safe(step):
            stride = seq._seq_meta.compact_prefill_checkpoint_stride
            internal_stride = seq._seq_meta.internal_prefill_checkpoint_stride
            internal_max_tail = getattr(seq._seq_meta, 'internal_prefill_checkpoint_max_tail', 128)
            can_compact = bool(stride) and (step - seq.num_history_ids) % stride == 0
            can_internal = (
                bool(internal_stride)
                and (seq.input_end_pos - step) < internal_max_tail
                and (step - seq.num_history_ids) % internal_stride == 0
            )
            if not (can_compact or can_internal):
                limit = min(limit, step - seq.num_history_ids)
    return limit


def get_long_context_chunk_limit(seq: 'SchedulerSequence', max_prefill_token_num: int,
                                 min_final_chunk_tokens: int = 0) -> int:
    """Apply the current checkpoint boundary to the static chunk capacity."""
    capacity = get_long_context_chunk_capacity(seq, max_prefill_token_num)
    return limit_long_context_checkpoint(seq, capacity, min_final_chunk_tokens)


def refresh_store_checkpoint_split(seq: 'SchedulerSequence', connector) -> None:
    """Sample Store capacity for one admission or continuation before
    committing its KV range."""
    interval = seq._seq_meta.store_checkpoint_interval
    if interval and seq.input_end_pos > interval:
        seq.prefix_cache.allow_store_checkpoint_split = connector.can_split_for_interval_save(seq)


def plan_long_context_chunk(seq: 'SchedulerSequence',
                            chunk_limit: int,
                            multimodals: 'MultiModalInputs|None' = None,
                            include_multimodals: bool = True, *,
                            min_final_chunk_tokens: int = 0,
                            chunk_alignment: int = 0) -> LongContextChunkPlan:
    """Plan a model-safe chunk, optionally stopping at its last save boundary.

    With last-only saving, ordinary chunks need no alignment; only the turn's final checkpoint cuts a chunk. Otherwise,
    alignment is a constraint, not a sampling interval: earlier aligned positions in this chunk are skipped.
    """
    chunk_size = min(seq.num_token_ids, chunk_limit)
    start = seq.num_history_ids
    end = start + chunk_size

    if multimodals is None:
        multimodals = seq.get_input_multimodals()
    spans = list(_iter_sorted_multimodals(multimodals))
    chunk_spans = []
    # The preceding MTP row needs the first multimodal embedding. Compute
    # them in the same chunk, after the target has encoded the whole span.
    for span_start, span_end in _iter_multimodal_chunk_spans(spans, seq.prefill_input_shift):
        if span_start >= end:
            break
        chunk_spans.append((span_start, span_end))
        if span_end > end:
            end = span_start
            break

    checkpoint_step = 0
    stride = seq._seq_meta.compact_prefill_checkpoint_stride
    internal_stride = seq._seq_meta.internal_prefill_checkpoint_stride
    save_alignment = seq._seq_meta.prefill_save_alignment
    save_end = None
    if seq._seq_meta.prefill_save_last_only:
        save_end = get_last_prefill_save_step(seq, min_final_chunk_tokens)
    # Embedding-only inputs do not yet have a Store content identity.
    elif save_alignment and len(seq.history_embeddings) == 0:
        # An identical prompt still needs a logits token. Compact / internal-export
        # modes can keep the normal final interval while exporting its preceding prefix.
        candidate_end = end
        if (stride or internal_stride) and seq._seq_meta.enable_prefix_caching and end == seq.input_end_pos:
            candidate_end -= 1
        save_end = _tail_safe_checkpoint(seq, candidate_end // save_alignment * save_alignment,
                                         min_final_chunk_tokens)
        for span_start, span_end in reversed(chunk_spans):
            if span_start < save_end < span_end:
                save_end = span_start // save_alignment * save_alignment
    if save_end is not None and start < save_end <= end:
        if stride and (save_end == end or (save_end - start) % stride == 0):
            checkpoint_step = save_end
        elif internal_stride and (
            save_end == end
            or (
                (end - save_end) < getattr(seq._seq_meta, 'internal_prefill_checkpoint_max_tail', 128)
                and (save_end - start) % internal_stride == 0
            )
        ):
            checkpoint_step = save_end
        else:
            # Unsupported internal offsets keep the legacy cut. Last-only
            # policy still selects the same turn-wide checkpoint in both modes.
            end = save_end
            if stride or internal_stride:
                checkpoint_step = end
    # A compact forward exports one snapshot per row. If two selected states (or an
    # internal state and the ordinary endpoint) fall in one chunk, split at the first.
    interval = seq._seq_meta.store_checkpoint_interval
    if interval and stride:
        internal = get_store_interval_checkpoint(seq, start, end, interval)
        if internal:
            needs_cut = (checkpoint_step or (internal - start) % stride
                         or get_store_interval_checkpoint(seq, internal, end, interval))
            if internal == end or not needs_cut:
                checkpoint_step = internal
            elif seq.prefix_cache.allow_store_checkpoint_split:
                end = checkpoint_step = internal
    if (stride and not checkpoint_step and end > start and not seq._seq_meta.prefill_save_last_only
            and (not save_alignment or end % save_alignment == 0)):
        checkpoint_step = end

    prompt_end = start + seq.num_token_ids
    if min_final_chunk_tokens > 0 and 0 < prompt_end - end < min_final_chunk_tokens:
        align = chunk_alignment if chunk_alignment > 0 else seq.block_size
        bound = (prompt_end - min_final_chunk_tokens) // align * align
        # Never split a shifted multimodal dependency or create an empty chunk.
        for span_start, span_end in reversed(chunk_spans):
            if span_start < bound < span_end:
                bound = span_start
        if start < bound < end:
            end = bound
            if checkpoint_step > end:
                checkpoint_step = 0

    chunk_size = end - start
    out_multimodals = None
    if include_multimodals and spans:
        out_multimodals = defaultdict(list)
        for modal_type, data in spans:
            if data.end <= end:
                out_multimodals[modal_type].append(data)
    return LongContextChunkPlan(chunk_limit=chunk_limit,
                                chunk_start=start,
                                chunk_end=end,
                                chunk_size=chunk_size,
                                is_last_chunk=end == prompt_end,
                                multimodals=out_multimodals,
                                checkpoint_step=checkpoint_step)
