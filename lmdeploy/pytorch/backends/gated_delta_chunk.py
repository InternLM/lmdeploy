# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NCP-specific whole-layer GDN backend interface and packed per-clock indices.

Unlike the shared multi-model ``gated_delta_rule`` core operator (used by Qwen3.5,
Qwen3-Next, InternS2-Mobius, and Meta-MoE), this interface wraps the full NCP GDN layer
to accommodate MUDD-routed separate ``(q, k, v)`` inputs, dual-clock mixed
initial/append/decode convolution grouping, short warm-append routing, strict rounding
contracts, and mid-chunk ``partial_checkpoint`` snapshots. Alternative hardware backends
(such as native ``backends/ascend``) register a ``GatedDeltaChunkImpl`` via
``GatedDeltaChunkBuildSpec`` in ``OpsBackend.build_op``.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate

import torch

from .base import BuildSpec


def _chunk_pairs(counts, size):
    for row, count in enumerate(counts):
        for chunk in range((count + size - 1) // size):
            yield row
            yield chunk


class _IndexPool:
    def __init__(self, dtype):
        self.dtype = dtype
        self.values = []

    def add(self, values):
        start = len(self.values)
        self.values.extend(values)
        return slice(start, len(self.values))

    def upload(self, device):
        self.cpu = torch.tensor(self.values, dtype=self.dtype, device='cpu')
        self.gpu = self.cpu.to(device)


@dataclass(frozen=True)
class GatedDeltaSequenceBatch:
    conv_chunk_size = 16

    kind: str
    slots: torch.Tensor
    # None denotes the entire packed input in row order.
    rows: torch.Tensor | None
    cu_seqlens_cpu: torch.Tensor
    cu_seqlens: torch.Tensor
    counts: tuple[int, ...] = ()
    _conv_chunks: torch.Tensor | None = None

    @cached_property
    def conv_chunks(self) -> torch.Tensor | None:
        if self._conv_chunks is not None:
            return self._conv_chunks
        if self.kind != 'append':
            return None
        values = list(_chunk_pairs(self.counts, self.conv_chunk_size))
        return torch.tensor(values, dtype=torch.int32, device=self.cu_seqlens.device).view(-1, 2)


@dataclass(frozen=True)
class GatedDeltaDecodeMetadata:
    """One state ID per graph row.

    Slot zero is reserved for padding.
    """
    slots: torch.Tensor


@dataclass(frozen=True)
class GatedDeltaCheckpoint:
    # At a stage end both states already reside in the live slot. At an internal
    # boundary the recurrent kernel exports S and convolution retains the last three raw inputs.
    final_copies: tuple[tuple[int, int], ...]
    conv_spans: tuple[tuple[int, int], ...]
    short_conv_spans: tuple[tuple[int, int, int, int], ...]
    partial_chunk: bool
    ids: torch.Tensor | None
    offsets: torch.Tensor | None
    max_slot: int

    @classmethod
    def build(cls, targets, state_ids, counts, offsets, starts, device):
        if not targets:
            return None
        ids, ends = [0] * len(counts), [0] * len(counts)
        finals, spans, short = [], [], []
        for i, slot in enumerate(state_ids):
            if slot not in targets:
                continue
            end, dest = targets[slot]
            if end == counts[i]:
                finals.append((slot, dest))
            elif 0 < end < counts[i]:
                ids[i], ends[i] = dest, end
                if end >= 3:
                    spans.append((offsets[i] + end, dest))
                else:
                    short.append((offsets[i], end, slot if starts[i] else 0, dest))
            else:
                raise ValueError('GDN checkpoint offset lies outside the request.')
        if set(targets) - set(state_ids):
            raise ValueError('Checkpoint source is missing from this clock.')
        dests = [dest for _, dest in targets.values()]
        if min(dests) <= 0 or len(dests) != len(set(dests)) or set(dests).intersection(state_ids):
            raise ValueError('GDN checkpoint slots must be exclusive.')
        tensors = torch.tensor([ids, ends], device=device, dtype=torch.int64).unbind() if any(ids) else (None, None)
        return cls(tuple(finals), tuple(spans), tuple(short), any(end % 64 for end in ends), *tensors, max(dests))

    def copy_final(self, cache):
        for src, dst in self.final_copies:
            cache.recurrent_state[dst].copy_(cache.recurrent_state[src])
            cache.conv_state[dst].copy_(cache.conv_state[src])


@dataclass(frozen=True)
class GatedDeltaChunkMetadata:
    chunk_size = 64

    state_ids: torch.Tensor
    state_ids_cpu: tuple[int, ...]
    starts: tuple[int, ...]
    counts: tuple[int, ...]
    num_tokens: int
    # Set only for a prefill batch in which every request has a prior state.
    max_warm_append: int | None
    decode_only: bool
    # Mixed batches use zero for a cold request. All-cold batches need no input slots.
    input_slots: torch.Tensor | None
    cu_seqlens: torch.Tensor
    cu_seqlens_cpu: torch.Tensor
    convolutions: tuple[GatedDeltaSequenceBatch, ...]
    checkpoint: GatedDeltaCheckpoint | None = None
    _chunk_indices: torch.Tensor | None = None
    _chunk_offsets: torch.Tensor | None = None

    @classmethod
    def _pack_chunks(cls, pool, counts):
        size = cls.chunk_size
        chunks = pool.add(_chunk_pairs(counts, size))
        offsets = pool.add(accumulate(((n + size - 1) // size for n in counts), initial=0))
        return chunks, offsets

    @cached_property
    def _chunk_layout(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._chunk_indices is not None and self._chunk_offsets is not None:
            return self._chunk_indices, self._chunk_offsets
        pool = _IndexPool(torch.int32)
        chunks, chunk_offsets = self._pack_chunks(pool, () if self.decode_only else self.counts)
        pool.upload(self.cu_seqlens.device)
        return pool.gpu[chunks].view(-1, 2), pool.gpu[chunk_offsets]

    @cached_property
    def chunk_indices(self) -> torch.Tensor:
        return self._chunk_layout[0]

    @cached_property
    def chunk_offsets(self) -> torch.Tensor:
        return self._chunk_layout[1]

    @cached_property
    def cold_conv_rows(self):
        cu = self.cu_seqlens
        positions = torch.arange(self.num_tokens, device=cu.device, dtype=cu.dtype)
        rows = torch.searchsorted(cu[1:-1], positions, right=True, out_int32=True)
        return rows, cu.new_full((len(self.starts),), -1)

    @classmethod
    def build(cls, starts, offsets, state_ids, device, checkpoints=None, *, include_chunk_indices: bool = False,
              include_conv_chunks: bool | None = None):
        """Pack requested indices with sequence lengths in a single int32
        upload.

        Omitted chunk or convolution indices are materialized lazily on first access.
        """
        if include_conv_chunks is None:
            include_conv_chunks = include_chunk_indices
        starts, offsets = tuple(map(int, starts)), tuple(map(int, offsets))
        counts = tuple(b - a for a, b in zip(offsets, offsets[1:]))
        if (len(offsets) != len(starts) + 1 or offsets[0] != 0 or any(s < 0 for s in starts)
                or any(n <= 0 for n in counts)):
            raise ValueError('GDN batch needs nonnegative starts and positive row spans')
        state_ids = tuple(state_ids)
        if (len(state_ids) != len(starts) or any(type(i) is not int or i <= 0 for i in state_ids)
                or len(set(state_ids)) != len(state_ids)):
            raise ValueError('GDN requires distinct positive host state IDs for every active request.')
        indices, cumulative = _IndexPool(torch.long), _IndexPool(torch.int32)

        cu = cumulative.add(offsets)
        groups = []
        kinds = tuple('initial' if s == 0 else 'decode' if n == 1 else 'append'
                      for s, n in zip(starts, counts))
        decode_only = bool(kinds) and all(k == 'decode' for k in kinds)
        if not decode_only:
            for kind in ('initial', 'append', 'decode'):
                members = [i for i, k in enumerate(kinds) if k == kind]
                if members:
                    member_counts = tuple(counts[i] for i in members)
                    rows = (indices.add(j for i in members for j in range(offsets[i], offsets[i + 1]))
                            if len(members) < len(starts) else None)
                    lengths = (0, *accumulate(member_counts))
                    group_slots = indices.add(state_ids[i] for i in members)
                    conv_chunks = None
                    if include_conv_chunks and kind == 'append':
                        size = GatedDeltaSequenceBatch.conv_chunk_size
                        conv_chunks = cumulative.add(_chunk_pairs(member_counts, size))
                    groups.append((kind, group_slots, rows, cumulative.add(lengths), member_counts, conv_chunks))
        checkpoint = GatedDeltaCheckpoint.build(checkpoints, state_ids, counts, offsets, starts, device)
        slots = indices.add(state_ids)
        input_slots = (indices.add(slot if start else 0 for slot, start in zip(state_ids, starts))
                       if (any(starts) or (checkpoint is not None and checkpoint.ids is not None))
                       and not decode_only else None)
        chunks = chunk_offsets = None
        max_warm_append = max(counts) if counts and all(starts) and not decode_only else None
        if include_chunk_indices and counts and not decode_only:
            chunks, chunk_offsets = cls._pack_chunks(cumulative, counts)
        indices.upload(device)
        cumulative.upload(device)
        convolutions = tuple(GatedDeltaSequenceBatch(kind, indices.gpu[members],
                                                     indices.gpu[rows] if rows is not None else None,
                                                     cumulative.cpu[span], cumulative.gpu[span],
                                                     member_counts,
                                                     cumulative.gpu[conv_chunks].view(-1, 2)
                                                     if conv_chunks is not None else None)
                             for kind, members, rows, span, member_counts, conv_chunks in groups)
        return cls(indices.gpu[slots], state_ids, starts, counts, offsets[-1], max_warm_append, decode_only,
                   indices.gpu[input_slots] if input_slots is not None else None,
                   cumulative.gpu[cu], cumulative.cpu[cu], convolutions, checkpoint,
                   cumulative.gpu[chunks].view(-1, 2) if chunks is not None else None,
                   cumulative.gpu[chunk_offsets] if chunk_offsets is not None else None)


@dataclass(frozen=True)
class GatedDeltaChunkState:
    """One layer's convolution history and persistent BF16 recurrent state [H,
    V, K]."""
    conv_state: torch.Tensor
    recurrent_state: torch.Tensor

    @classmethod
    def from_named(cls, caches: Mapping[str, torch.Tensor]):
        return cls(caches['gdn_conv'], caches['gdn_recurrent'])


@dataclass(frozen=True)
class GatedDeltaChunkWeights:
    """Borrowed model parameters; the operator does not register copies."""
    projection: torch.Tensor
    convolution: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    output_norm: torch.Tensor
    output: torch.Tensor
    neg_exp_a_log: torch.Tensor | None = None


class GatedDeltaChunkImpl(ABC):
    def prepare_weights(self, weights) -> None:
        """Refresh backend-private derived weight caches after a weight reload.

        Default is a no-op; implementations that cache fp32/transposed copies
        must override this and refresh them in place (captured graphs and
        inference_mode must not rely on ``_version``).
        """

    def build_metadata(self, starts, offsets, state_ids, device, checkpoints=None):
        """Prepare metadata shared by all GDN layers on one clock."""
        return GatedDeltaChunkMetadata.build(starts, offsets, state_ids, device, checkpoints)

    @abstractmethod
    def forward(self, q, k, v, weights, state, metadata, workspace):
        """Run a complete GDN layer for packed new Q/K/V input rows [T, D].

        The operator projects the routed inputs and gates, appends the depthwise convolution, normalizes Q/K, and
        applies the chunk delta rule. It then performs output RMS/gating/projection and returns owned output [T, D].
        Model-owned weights are borrowed; workspace buffers may be overwritten.

        Metadata selects distinct private slots for active requests. The last state follows each layer's clock. Prefill
        advances by the input span and decode advances by one position per live row.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class GatedDeltaChunkBuildSpec(BuildSpec[GatedDeltaChunkImpl]):
    """Packed GDN projections and state dimensions for one model clock."""
    num_key_heads: int
    num_value_heads: int
    key_head_dim: int
    value_head_dim: int
    conv_kernel_size: int
    norm_eps: float
    clock: str = 'text'
