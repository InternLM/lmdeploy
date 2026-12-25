# Copyright (c) OpenMMLab. All rights reserved.
"""Derive packed text and concept positions from authoritative host
metadata."""
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import accumulate, chain
from math import lcm

import torch

from lmdeploy.pytorch.backends.concept_state import ConceptStateMetadata
from lmdeploy.pytorch.model_inputs import SequenceInfo

from .concept import ConceptCheckpoint


@dataclass(frozen=True)
class NCPStageMetadata:
    """Describe packed queries, cached history and state slots on one NCP
    clock."""
    request_indices: tuple[int, ...]
    history_lengths: tuple[int, ...]
    query_lengths: tuple[int, ...]
    state_ids: tuple[int, ...]

    @cached_property
    def query_offsets(self):
        """Return packed query boundaries, including the final end offset."""
        return (0, *accumulate(self.query_lengths))

    @cached_property
    def num_tokens(self):
        """Count new token rows across requests on this stage's clock."""
        return sum(self.query_lengths)

    def to_device(self, device):
        """Materialize positions without a CUDA-to-host length query."""
        lengths = torch.tensor(self.query_lengths, dtype=torch.int64, device=device)
        history = torch.tensor(self.history_lengths, dtype=torch.int64, device=device)
        offsets = torch.tensor(self.query_offsets, dtype=torch.int64, device=device)
        rows = torch.repeat_interleave(torch.arange(len(self.query_lengths), device=device), lengths,
                                       output_size=self.num_tokens)
        positions = torch.arange(self.num_tokens, device=device) + (history - offsets[:-1])[rows]
        return dict(q_seqlens=lengths, kv_seqlens=history + lengths, q_start_loc=offsets[:-1],
                    cu_seqlens=offsets.to(torch.int32), position_ids=positions,
                    request_indices=torch.tensor(self.request_indices, dtype=torch.int64, device=device),
                    state_ids=torch.tensor(self.state_ids, dtype=torch.int64, device=device))


@dataclass(frozen=True)
class NCPMetadata:
    """Pair the text clock with per-request phase cutoffs and derive the
    concept clock."""
    text: NCPStageMetadata
    phase_cutoffs: tuple[int, ...]

    @classmethod
    def build(cls, info: SequenceInfo, chunk_size=4, is_dummy=False):
        """Select active requests and validate their state slots before packing
        text rows."""
        if chunk_size != 4:
            raise ValueError('NCP concept grouping currently requires four text tokens.')
        active = () if is_dummy else tuple(i for i, q in enumerate(info.query_lengths) if q > 0)
        ids = tuple(info.state_ids[i] for i in active)
        if any(slot == 0 for slot in ids) or len(set(ids)) != len(ids):
            raise ValueError('Active NCP requests require distinct, nonzero state slots.')
        text = NCPStageMetadata(active, tuple(info.history_lengths[i] for i in active),
                                tuple(info.query_lengths[i] for i in active), ids)
        return cls(text, tuple(max(256, info.prompt_lengths[i] // 4 * 4) for i in active))

    def fits_single_phase(self, max_rows):
        """Check the workspace, causal cutoff and decode-first packed order."""
        if not 0 < self.text.num_tokens <= max_rows:
            return False
        seen_prefill = False
        for history, count, cutoff in zip(self.text.history_lengths, self.text.query_lengths, self.phase_cutoffs):
            if count == 1:
                if seen_prefill:
                    return False
            else:
                if history + count > cutoff:
                    return False
                seen_prefill = True
        return True

    def with_prompt_tail(self, info, max_rows, stage_graphs):
        """Keep prompt remainders in this pass if the extra graph padding is
        affordable."""
        text = self.text
        if text.num_tokens > max_rows or not text.num_tokens:
            return self
        tails = []
        for i, h, q, cutoff in zip(text.request_indices, text.history_lengths, text.query_lengths, self.phase_cutoffs):
            # A single row already fits. Preserve replay of generated tokens after the prompt.
            if q > 1 and h + q > info.prompt_lengths[i]:
                return self
            body = min(q, max(1, cutoff - h))
            tails.append(q - body)
        rounds = max(tails)
        if not rounds:
            return self
        if stage_graphs:
            # These suffixes are all past the last complete concept. Predictor runs
            # on exactly the same rows in both plans; only the two text stacks differ.
            rows = text.num_tokens
            tail_rows = sum(tails)
            resumed = any(text.history_lengths)
            added_padding = sum(
                (graph.execution_rows(rows, resumed)
                 - graph.execution_rows(rows - tail_rows, resumed) - tail_rows)
                if hasattr(graph, 'execution_rows') else 0
                for graph in (stage_graphs[0], stage_graphs[2]))
            # Conservative H200 crossover: a serial text-stack pass costs roughly
            # 7.5 ms for both stacks. Allow at most 384 extra padded rows per pass.
            if added_padding > 2 * 384 * rounds:
                return self
        cutoffs = tuple(max(c, h + q) if tail else c for c, h, q, tail in zip(
            self.phase_cutoffs, text.history_lengths, text.query_lengths, tails))
        return replace(self, phase_cutoffs=cutoffs)

    @cached_property
    def concept(self):
        """Pack requests that complete a four-token group, with single-concept
        queries first."""
        text = self.text
        counts = tuple((h % 4 + q) // 4 for h, q in zip(text.history_lengths, text.query_lengths))
        selected = sorted((i for i, count in enumerate(counts) if count), key=lambda i: counts[i] > 1)
        return NCPStageMetadata(tuple(text.request_indices[i] for i in selected),
                                tuple(text.history_lengths[i] // 4 for i in selected),
                                tuple(counts[i] for i in selected), tuple(text.state_ids[i] for i in selected))

    @property
    def carry_lengths(self):
        """Count unpooled text rows per request before this step."""
        return tuple(h % 4 for h in self.text.history_lengths)

    @property
    def next_carry_lengths(self):
        """Count text rows each request must carry into its next pooling
        step."""
        return tuple((h + q) % 4 for h, q in zip(self.text.history_lengths, self.text.query_lengths))

    @property
    def concept_text_indices(self):
        """Locate the last packed text row of each newly completed pooling
        group."""
        return tuple(row for start, length, carry in zip(self.text.query_offsets, self.text.query_lengths,
                                                         self.carry_lengths)
                     for row in range(start + 3 - carry, start + length, 4))


@dataclass(frozen=True)
class NCPRowLayout:
    """Packed rows selected on the stage clock for one execution phase."""
    stage: str
    num_rows: int

    @classmethod
    def build(cls, metadata: NCPMetadata, stage: str):
        """Count rows on the selected stage clock for an already split
        execution phase."""
        if stage not in ('encoder', 'predictor', 'decoder'):
            raise ValueError('Unknown NCP stage.')
        for history, count, cutoff in zip(metadata.text.history_lengths, metadata.text.query_lengths,
                                          metadata.phase_cutoffs):
            if (history < cutoff < history + count) or (history >= cutoff and count != 1):
                raise ValueError('Split NCP rows at phase boundaries before executing a stage.')
        clock = metadata.concept if stage == 'predictor' else metadata.text
        return cls(stage, clock.num_tokens)


@dataclass(frozen=True)
class NCPPhase:
    """Map one execution phase back to requests and rows in the original packed
    input."""
    metadata: NCPMetadata
    request_indices: tuple[int, ...]
    input_ranges: tuple[range, ...] | None

    def gdn_checkpoints(self, targets):
        """Resolve absolute text boundaries against the actual phase on both
        clocks."""
        text, concept, unchanged = {}, {}, []
        stage = self.metadata.text
        for slot, start, length in zip(stage.state_ids, stage.history_lengths, stage.query_lengths):
            target = targets.get(slot)
            if target is None:
                continue
            step, dest = target
            if not start < step <= start + length:
                continue
            for clock, divisor in ((text, 1), (concept, 4)):
                end = step // divisor - start // divisor
                if end == 0:
                    unchanged.append((slot if start // divisor else None, dest))
                else:
                    clock[slot] = (end, dest)
        return text, concept, unchanged

    def concept_checkpoints(self, text_targets):
        if not text_targets:
            return ()
        text, concept = self.metadata.text, self.metadata.concept
        offsets = dict(zip(concept.state_ids, concept.query_offsets))
        rows = []
        for slot, start, offset in zip(text.state_ids, text.history_lengths, text.query_offsets):
            if slot in text_targets:
                length, dest = text_targets[slot]
                step = start + length
                count = step // 4 - start // 4
                rows.append(ConceptCheckpoint(slot, dest, offset + length, length, step % 4,
                                              offsets[slot] + count - 1 if count else None))
        return tuple(rows)

    @property
    def input_indices(self):
        """List original packed row indices in phase execution order."""
        if self.input_ranges is None:
            return tuple(range(self.metadata.text.num_tokens))
        return tuple(chain.from_iterable(self.input_ranges))

    @property
    def input_slice(self):
        """Return a slice for contiguous input rows, or None when a gather is
        needed."""
        if self.input_ranges is None:
            return slice(0, self.metadata.text.num_tokens)
        if all(a.stop == b.start for a, b in zip(self.input_ranges, self.input_ranges[1:])):
            return slice(self.input_ranges[0].start, self.input_ranges[-1].stop)
        return None

    def copy_output_rows(self, output, result, ranges, offsets):
        """Copy requested intersections in caller order without staging full
        hidden states."""
        spans = []
        source = 0
        for request, rows in zip(self.request_indices, self.input_ranges):
            wanted = ranges[request]
            lo, hi = max(rows.start, wanted.start), min(rows.stop, wanted.stop)
            if lo < hi:
                src = source + lo - rows.start
                dst = offsets[request] + lo - wanted.start
                spans.append((src, dst, hi - lo))
            source += len(rows)
        if not spans:
            return
        if len(spans) == 1:
            src, dst, length = spans[0]
            result[dst:dst + length].copy_(output[src:src + length])
            return
        src = [i for start, _, length in spans for i in range(start, start + length)]
        dst = [i for _, start, length in spans for i in range(start, start + length)]
        indices = torch.tensor([src, dst], device=output.device, dtype=torch.long)
        result.index_copy_(0, indices[1], output.index_select(0, indices[0]))

    def select_block_offsets(self, block_offsets: torch.Tensor) -> torch.Tensor:
        """Align page rows with the request numbering used by both attention
        stages."""
        # Original metadata indexes the batch directly. Rebuilt metadata indexes
        # only the phase requests, even if their tokens still cover the whole input.
        if self.input_ranges is None or self.request_indices == tuple(range(len(block_offsets))):
            return block_offsets
        indices = torch.tensor(self.request_indices, dtype=torch.long, device=block_offsets.device)
        return block_offsets.index_select(0, indices)

    def covers_input(self, num_tokens: int) -> bool:
        """Check whether the phase consumes the entire packed input in caller
        order."""
        if self.input_ranges is None:
            return self.metadata.text.num_tokens == num_tokens
        return (self.metadata.text.num_tokens == num_tokens
                and self.request_indices == tuple(sorted(self.request_indices)))


def iter_ncp_phases(info: SequenceInfo, max_rows: int, metadata: NCPMetadata | None = None):
    """Bound live rows and split each request at its established phase cutoff.

    A phase batches requests together; it is not a per-request model loop. Input indices restore the caller's packed
    order after execution.
    """
    if max_rows <= 0:
        raise ValueError('NCP phase row budget must be positive.')
    if metadata is not None and metadata.fits_single_phase(max_rows):
        yield NCPPhase(metadata, metadata.text.request_indices, None)
        return
    consumed = [0] * len(info.query_lengths)
    offsets = (0, *accumulate(info.query_lengths))
    cutoffs = [max(256, prompt // 4 * 4) for prompt in info.prompt_lengths]
    if metadata is not None:
        for i, cutoff in zip(metadata.text.request_indices, metadata.phase_cutoffs):
            cutoffs[i] = cutoff
    while any(done < count for done, count in zip(consumed, info.query_lengths)):
        parts, remaining = [], max_rows
        for request, (start, count) in enumerate(zip(info.history_lengths, info.query_lengths)):
            position = start + consumed[request]
            left = count - consumed[request]
            if not left or not remaining:
                continue
            if position < cutoffs[request]:
                length = min(left, cutoffs[request] - position)
            elif start + count > info.prompt_lengths[request] and left > 1:
                # Merge multi-token replay past the prompt (e.g. preemption recompute)
                # into bounded chunk phases instead of 1-token serial forwards.
                length = left
            else:
                length = 1
            length = min(length, remaining)
            parts.append((request, position, length))
            consumed[request] += length
            remaining -= length
        parts.sort(key=lambda part: part[2] > 1)
        requests = tuple(part[0] for part in parts)
        ranges = tuple(range(offsets[i] + position - info.history_lengths[i],
                             offsets[i] + position - info.history_lengths[i] + length)
                       for i, position, length in parts)
        sub = SequenceInfo(tuple(part[1] for part in parts), tuple(part[2] for part in parts),
                           tuple(info.prompt_lengths[i] for i in requests), tuple(info.state_ids[i] for i in requests))
        phase = NCPMetadata.build(sub)
        phase_cutoffs = tuple(max(cutoffs[i], pos + length) if length > 1 else cutoffs[i]
                              for i, pos, length in parts)
        yield NCPPhase(replace(phase, phase_cutoffs=phase_cutoffs), requests, ranges)


class NCPPrefixCheckpointPolicy:
    """Select a recoverable boundary for the two NCP clocks."""

    max_packed_rows = 4096

    @staticmethod
    def identity(prompt_length, step):
        return min(step, max(256, prompt_length // 4 * 4))

    @staticmethod
    def regular_boundary(limit, block_size, interval):
        natural = lcm(256, block_size)
        regular = lcm(natural, interval)
        period = regular if limit >= regular else natural
        return limit // period * period

    @classmethod
    def prefer_retention(cls, prompt_length, step, block_size, interval):
        return step >= cls.regular_boundary(prompt_length - 1, block_size, interval)

    @classmethod
    def steps(cls, info, sequences, block_size, interval, last_only, aligned_only):
        """Keep broadly reusable boundaries until the trie sees the tail page
        again."""
        targets, extra_slots = [], set()
        for seq, h, q, prompt in zip(sequences, info.history_lengths, info.query_lengths, info.prompt_lengths):
            limit = prompt - 1 if last_only else min(h + q, prompt - 1)
            step = cls.regular_boundary(limit, block_size, interval)
            tail = prompt - 1
            if aligned_only:
                tail -= tail % block_size
            if h < tail <= h + q and tail >= block_size:
                # Allocation already verified this entire page against the canonical trie.
                # A match at an earlier common instruction alone cannot promote a private tail.
                owner = tail // block_size - 1
                repeated = owner in seq.prefix_cache.recompute_overlap.trie_block_map
                if step == 0:
                    step = tail
                elif repeated and seq.cached_tokens > 0 and h >= step:
                    # The shared checkpoint already covered this round's natural boundary.
                    extra_slots.add(seq.logical_state)
                    step = tail
            targets.append(step if h < step <= h + q else 0)
        return targets, extra_slots


def build_concept_metadata(metadata: NCPMetadata, device, *, pad_text=0, pad_concept=0, indexed=False):
    """Negative indices address carry/latest state; nonnegative ones are new
    rows."""
    pools = [None] * metadata.concept.num_tokens
    pool_slots = [0] * metadata.concept.num_tokens
    carry_rows, aligned = [], []
    # Fresh rows keep their Predictor order. Append one incoming latest row
    # only for requests whose prefix is still visible in this phase.
    latest_choices = []
    concept_offsets = dict(zip(metadata.concept.request_indices, metadata.concept.query_offsets))
    for request, history, count, slot, offset in zip(
            metadata.text.request_indices, metadata.text.history_lengths, metadata.text.query_lengths,
            metadata.text.state_ids, metadata.text.query_offsets):
        concept_offset = concept_offsets.get(request, 0)
        carry = history % 4
        complete, tail = divmod(carry + count, 4)
        def row(position):
            return -position - 1 if position < carry else offset + position - carry
        for group in range(complete):
            pools[concept_offset + group] = tuple(row(group * 4 + i) for i in range(4))
            pool_slots[concept_offset + group] = slot
        carry_rows.append(tuple(row(complete * 4 + i) if i < tail else -4 for i in range(3)))
        old_index = -slot - 1
        if indexed and count and carry < 3:
            old_index = len(pools) + len(latest_choices)
            latest_choices.append(-slot - 1)
        for i in range(count):
            relative = (carry + i + 1) // 4
            aligned.append(concept_offset + relative - 1 if relative else old_index)
    # Padding reads in-bounds rows and uses reserved slot zero for all state writes.
    pools.extend([(0, 0, 0, 0)] * pad_concept)
    pool_slots.extend([0] * pad_concept)
    carry_rows.extend([(-4, -4, -4)] * pad_text)
    aligned.extend([-1] * pad_text)
    def tensor(values):
        return torch.tensor(values, dtype=torch.int64, device=device)
    if indexed and (pad_text or pad_concept):
        raise ValueError('Indexed prefill metadata requires unpadded request lengths.')
    text_to_concept = None
    if indexed:
        choices = [*range(len(pools)), *latest_choices]
        source_indices, text_to_concept = tensor(choices + aligned).split([len(choices), len(aligned)])
    else:
        source_indices = tensor(aligned)
    return ConceptStateMetadata(tensor(pools).reshape(-1, 4), tensor(pool_slots), tensor(carry_rows).reshape(-1, 3),
               tensor(metadata.text.state_ids + (0,) * pad_text), source_indices,
               tensor(tuple(offset - 1 for offset in metadata.concept.query_offsets[1:]) + (0,) * pad_concept),
               tensor(metadata.concept.state_ids + (0,) * pad_concept),
               text_to_concept)
