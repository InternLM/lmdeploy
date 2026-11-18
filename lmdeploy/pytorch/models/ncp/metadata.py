# Copyright (c) OpenMMLab. All rights reserved.
"""Derive packed text and concept positions from authoritative host
metadata."""
from dataclasses import dataclass
from itertools import accumulate

import torch

from lmdeploy.pytorch.backends.concept_state import ConceptStateMetadata
from lmdeploy.pytorch.model_inputs import SequenceInfo

from .cache import GDN_CHUNK_SIZE


@dataclass(frozen=True)
class NCPStageMetadata:
    request_indices: tuple[int, ...]
    history_lengths: tuple[int, ...]
    query_lengths: tuple[int, ...]
    state_ids: tuple[int, ...]

    @property
    def query_offsets(self):
        return (0, *accumulate(self.query_lengths))

    @property
    def num_tokens(self):
        return sum(self.query_lengths)

    @property
    def replay_rows(self):
        return sum(q + h % GDN_CHUNK_SIZE for h, q in zip(self.history_lengths, self.query_lengths))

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
    text: NCPStageMetadata
    concept: NCPStageMetadata
    carry_lengths: tuple[int, ...]
    next_carry_lengths: tuple[int, ...]
    phase_cutoffs: tuple[int, ...]
    concept_text_indices: tuple[int, ...]

    @classmethod
    def build(cls, info: SequenceInfo, chunk_size=4, is_dummy=False):
        if chunk_size != 4:
            raise ValueError('NCP concept grouping currently requires four text tokens.')
        active = () if is_dummy else tuple(i for i, q in enumerate(info.query_lengths) if q > 0)
        ids = tuple(info.state_ids[i] for i in active)
        if any(slot == 0 for slot in ids) or len(set(ids)) != len(ids):
            raise ValueError('Active NCP requests require distinct, nonzero state slots.')
        text = NCPStageMetadata(active, tuple(info.history_lengths[i] for i in active),
                                tuple(info.query_lengths[i] for i in active), ids)
        carry = tuple(h % chunk_size for h in text.history_lengths)
        new_counts = tuple((h + q) // chunk_size - h // chunk_size
                           for h, q in zip(text.history_lengths, text.query_lengths))
        selected = tuple(sorted((i for i, count in enumerate(new_counts) if count),
                                key=lambda i: (new_counts[i] > 1, i)))
        concept = NCPStageMetadata(tuple(active[i] for i in selected),
                                   tuple(text.history_lengths[i] // chunk_size for i in selected),
                                   tuple(new_counts[i] for i in selected), tuple(ids[i] for i in selected))
        text_offsets = text.query_offsets
        completion_indices = tuple(text_offsets[i] + chunk_size - carry[i] - 1 + j * chunk_size
                                   for i, count in enumerate(new_counts) for j in range(count))
        return cls(text, concept, carry,
                   tuple((h + q) % chunk_size for h, q in zip(text.history_lengths, text.query_lengths)),
                   tuple(max(256, info.prompt_lengths[i] // chunk_size * chunk_size) for i in active),
                   completion_indices)


@dataclass(frozen=True)
class NCPRowLayout:
    """Stage GEMM rows derived once from host positions, not mutable globals.

    A mixed early/mature batch keeps the stage's ordinary FC1 tile. FC2 never switches to the 64-row mature FC1 tile.
    Canonical phase splitting belongs to the caller and must happen before stateful layers consume the rows.
    """
    stage: str
    num_rows: int
    fc1_rows: int
    fc2_rows: int

    @classmethod
    def build(cls, metadata: NCPMetadata, stage: str):
        if stage not in ('encoder', 'predictor', 'decoder'):
            raise ValueError('Unknown NCP stage.')
        mature = {}
        for request, history, count, cutoff in zip(metadata.text.request_indices, metadata.text.history_lengths,
                                                   metadata.text.query_lengths, metadata.phase_cutoffs):
            if (history < cutoff < history + count) or (history >= cutoff and count != 1):
                raise ValueError('Split NCP rows at phase boundaries before executing a stage.')
            mature[request] = history >= cutoff and count == 1
        clock = metadata.concept if stage == 'predictor' else metadata.text
        all_mature = bool(clock.request_indices) and all(mature[i] for i in clock.request_indices)
        rows = 2048 if stage == 'predictor' else 512
        return cls(stage, clock.num_tokens, 64 if all_mature else rows, rows)


@dataclass(frozen=True)
class NCPPhase:
    metadata: NCPMetadata
    request_indices: tuple[int, ...]
    input_indices: tuple[int, ...]

    def covers_input(self, num_tokens: int) -> bool:
        """A full phase preserves packed order when requests stay in input
        order.

        Rows within each request are always consecutive and increasing.
        """
        return (len(self.input_indices) == num_tokens
                and self.request_indices == tuple(sorted(self.request_indices)))


def iter_ncp_phases(info: SequenceInfo, max_rows: int):
    """Bound live rows and split each request at its established phase cutoff.

    A phase batches requests together; it is not a per-request model loop. Input indices restore the caller's packed
    order after execution.
    """
    if max_rows <= 0:
        raise ValueError('NCP phase row budget must be positive.')
    consumed = [0] * len(info.query_lengths)
    offsets = (0, *accumulate(info.query_lengths))
    cutoffs = tuple(max(256, prompt // 4 * 4) for prompt in info.prompt_lengths)
    while any(done < count for done, count in zip(consumed, info.query_lengths)):
        parts, remaining = [], max_rows
        for request, (start, count) in enumerate(zip(info.history_lengths, info.query_lengths)):
            position = start + consumed[request]
            left = count - consumed[request]
            if not left or not remaining:
                continue
            length = min(left, cutoffs[request] - position) if position < cutoffs[request] else 1
            length = min(length, remaining)
            parts.append((request, position, length))
            consumed[request] += length
            remaining -= length
        parts.sort(key=lambda part: part[2] > 1)
        requests = tuple(part[0] for part in parts)
        sub = SequenceInfo(tuple(part[1] for part in parts), tuple(part[2] for part in parts),
                            tuple(info.prompt_lengths[i] for i in requests), tuple(info.state_ids[i] for i in requests))
        rows = tuple(row for i, position, length in parts
                     for row in range(offsets[i] + position - info.history_lengths[i],
                                      offsets[i] + position - info.history_lengths[i] + length))
        yield NCPPhase(NCPMetadata.build(sub), requests, rows)




def build_concept_metadata(metadata: NCPMetadata, device):
    """Negative indices address carry/latest state; nonnegative ones are new
    rows."""
    pools = [None] * metadata.concept.num_tokens
    pool_slots = [0] * metadata.concept.num_tokens
    carry_rows, aligned = [], []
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
        for i in range(count):
            relative = (carry + i + 1) // 4
            aligned.append(concept_offset + relative - 1 if relative else -slot - 1)
    def tensor(values):
        return torch.tensor(values, dtype=torch.int64, device=device)
    return ConceptStateMetadata(tensor(pools).reshape(-1, 4), tensor(pool_slots), tensor(carry_rows).reshape(-1, 3),
               tensor(metadata.text.state_ids), tensor(aligned),
               tensor(tuple(offset - 1 for offset in metadata.concept.query_offsets[1:])),
               tensor(metadata.concept.state_ids))
