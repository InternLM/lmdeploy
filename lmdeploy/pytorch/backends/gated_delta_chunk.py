# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Immutable, per-clock indices for packed GDN append and state publication."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import accumulate

import torch

from .base import BuildSpec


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
    kind: str
    members: torch.Tensor
    rows: torch.Tensor
    cu_seqlens_cpu: torch.Tensor
    cu_seqlens: torch.Tensor
    output_rows: torch.Tensor
    output_destinations: torch.Tensor


@dataclass(frozen=True)
class GatedDeltaDecodeMetadata:
    """One chunk per active request; offsets select only its valid prefix."""
    slots: torch.Tensor
    offsets: torch.Tensor
    last_rows: torch.Tensor
    positions: torch.Tensor
    chunk_indices: torch.Tensor
    chunk_offsets: torch.Tensor

    @classmethod
    def build(cls, starts, state_ids, device):
        lengths = tuple(h % 64 + 1 for h in starts)
        offsets = torch.tensor((0, *accumulate(lengths)), device=device, dtype=torch.int32)
        chunks = torch.arange(len(starts), device=device, dtype=torch.int32)
        return cls(torch.tensor(state_ids, device=device), offsets, (offsets[1:] - 1).long(),
                   torch.tensor(lengths, device=device) - 1, torch.stack((chunks, torch.zeros_like(chunks)), dim=1),
                   torch.arange(len(starts) + 1, device=device, dtype=torch.int64))


@dataclass(frozen=True)
class GatedDeltaChunkMetadata:
    state_ids: torch.Tensor
    state_ids_cpu: tuple[int, ...]
    starts: tuple[int, ...]
    counts: tuple[int, ...]
    num_tokens: int
    replay_tokens: int
    decode_only: bool
    initial: torch.Tensor
    boundary_commit: torch.Tensor
    tail_lengths: torch.Tensor
    old_members: torch.Tensor
    old_positions: torch.Tensor
    old_destinations: torch.Tensor
    new_destinations: torch.Tensor
    tail_members: torch.Tensor
    tail_positions: torch.Tensor
    tail_sources: torch.Tensor
    convolutions: tuple[GatedDeltaSequenceBatch, ...]
    chunks: tuple[GatedDeltaSequenceBatch, ...]

    @classmethod
    def build(cls, starts, offsets, state_ids, device):
        starts, offsets = tuple(map(int, starts)), tuple(map(int, offsets))
        counts = tuple(b - a for a, b in zip(offsets, offsets[1:]))
        if (
            len(offsets) != len(starts) + 1
            or not offsets
            or offsets[0] != 0
            or any(s < 0 for s in starts)
            or any(n <= 0 for n in counts)
        ):
            raise ValueError(
                'GDN batch needs nonnegative starts and positive row spans'
            )
        state_ids = tuple(state_ids)
        if (len(state_ids) != len(starts) or any(type(i) is not int or i <= 0 for i in state_ids)
                or len(set(state_ids)) != len(state_ids)):
            raise ValueError('GDN requires distinct positive host state IDs for every active request.')
        n = len(starts)
        replay = tuple(s % 64 for s in starts)
        lengths = tuple(r + c for r, c in zip(replay, counts))
        complete = tuple(length // 64 * 64 for length in lengths)
        tails = tuple(length % 64 for length in lengths)
        replay_offsets = (0, *accumulate(lengths))
        decode = bool(n) and all(s > 0 and c == 1 for s, c in zip(starts, counts))
        indices, cumulative = _IndexPool(torch.long), _IndexPool(torch.int32)
        values = {
            'initial': [i for i, s in enumerate(starts) if s == 0],
            'boundary_commit': [
                i for i, (s, c) in enumerate(zip(starts, complete)) if s == 0 or c
            ],
            'old_members': [],
            'old_positions': [],
            'old_destinations': [],
            'new_destinations': [],
            'tail_members': [],
            'tail_positions': [],
            'tail_sources': [],
        }
        for i, (start, count, r, c, t) in enumerate(
            zip(starts, counts, replay, complete, tails)
        ):
            base = replay_offsets[i]
            values['old_members'].extend([i] * r)
            values['old_positions'].extend(range(r))
            values['old_destinations'].extend(range(base, base + r))
            values['new_destinations'].extend(range(base + r, base + r + count))
            for pos in range(64):
                if decode:
                    source = base + r if pos == r else None
                elif pos < t:
                    source = base + c + pos
                elif start and c:
                    source = base + c - 64 + pos
                else:
                    source = None
                if source is not None:
                    values['tail_members'].append(i)
                    values['tail_positions'].append(pos)
                    values['tail_sources'].append(source)
        views = {name: indices.add(value) for name, value in values.items()}
        tail_view = cumulative.add(tails)
        specifications = []

        def sequence(kind, members, rows, seq_lengths, output_rows=(), destinations=()):
            specifications.append(
                (
                    kind,
                    indices.add(members),
                    indices.add(rows),
                    cumulative.add((0, *accumulate(seq_lengths))),
                    indices.add(output_rows),
                    indices.add(destinations),
                )
            )

        for kind in ('initial', 'append', 'decode'):
            members = [
                i
                for i, (s, c) in enumerate(zip(starts, counts))
                if ('initial' if s == 0 else 'decode' if c == 1 else 'append') == kind
            ]
            if members:
                sequence(
                    kind,
                    members,
                    [j for i in members for j in range(offsets[i], offsets[i + 1])],
                    [counts[i] for i in members],
                )
        num_conv = len(specifications)
        if decode:
            sequence(
                'decode',
                range(n),
                (),
                lengths,
                [x - 1 for x in replay_offsets[1:]],
                range(n),
            )
        else:
            for kind, sizes in (('complete', complete), ('tail', tails)):
                members = [i for i, size in enumerate(sizes) if size]
                if not members:
                    continue
                rows, output_rows, destinations = [], [], []
                for i in members:
                    begin = 0 if kind == 'complete' else complete[i]
                    for pos in range(begin, begin + sizes[i]):
                        if pos >= replay[i]:
                            output_rows.append(len(rows))
                            destinations.append(offsets[i] + pos - replay[i])
                        rows.append(replay_offsets[i] + pos)
                sequence(
                    kind,
                    members,
                    rows,
                    [sizes[i] for i in members],
                    output_rows,
                    destinations,
                )
        indices.upload(device)
        cumulative.upload(device)
        batches = tuple(
            GatedDeltaSequenceBatch(
                kind,
                indices.gpu[members],
                indices.gpu[rows],
                cumulative.cpu[cu],
                cumulative.gpu[cu],
                indices.gpu[outputs],
                indices.gpu[destinations],
            )
            for kind, members, rows, cu, outputs, destinations in specifications
        )
        return cls(
            torch.tensor(state_ids, dtype=torch.long, device=device),
            state_ids,
            starts,
            counts,
            offsets[-1],
            replay_offsets[-1],
            decode,
            **{name: indices.gpu[view] for name, view in views.items()},
            tail_lengths=cumulative.gpu[tail_view],
            convolutions=batches[:num_conv],
            chunks=batches[num_conv:],
        )




@dataclass(frozen=True)
class GatedDeltaChunkState:
    """One layer's framework-owned slot views, with S stored as [H, K, V]."""
    conv_state: torch.Tensor
    boundary_state: torch.Tensor
    tail_query: torch.Tensor
    tail_key: torch.Tensor
    tail_value: torch.Tensor
    tail_decay: torch.Tensor
    tail_beta: torch.Tensor
    tail_lengths: torch.Tensor
    initialized: torch.Tensor

    @classmethod
    def from_named(cls, caches: Mapping[str, torch.Tensor]):
        names = ('conv', 'boundary', 'tail_q', 'tail_k', 'tail_v',
                 'tail_decay', 'tail_beta', 'tail_length', 'initialized')
        return cls(*(caches[f'gdn_{name}'] for name in names))


@dataclass(frozen=True)
class GatedDeltaChunkWeights:
    """Borrowed model parameters; the operator does not register copies."""
    projection: torch.Tensor
    convolution: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    output_norm: torch.Tensor
    output: torch.Tensor


class GatedDeltaChunkImpl(ABC):
    @abstractmethod
    def forward(self, q, k, v, weights, state, metadata, workspace):
        """Run a complete GDN layer for packed new Q/K/V input rows [T, D].

        The operator projects the routed inputs and gates, appends the depthwise
        convolution, normalizes Q/K, and applies the chunk delta rule. It then
        performs output RMS/gating/projection and returns owned output [T, D].
        Model-owned weights are borrowed; workspace buffers may be overwritten.

        ``metadata`` selects distinct framework request slots for this clock.
        Only new rows are projected/convolved. Up to 63 cached Q/K/V/decay/beta
        rows per request replay from the preceding 64-token boundary S[H,K,V].
        Incomplete chunks retain that boundary, while completed chunks publish
        a new S. Conv state, live tail rows/lengths and initialization flags are
        updated in the supplied slot views after successful layer execution.
        Capacity is checked before writes. All projections consume only new rows.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class GatedDeltaChunkBuildSpec(BuildSpec[GatedDeltaChunkImpl]):
    """Explicit boundary/tail contract, separate from recurrent GDN state."""
    num_key_heads: int
    num_value_heads: int
    key_head_dim: int
    value_head_dim: int
    conv_kernel_size: int
    norm_eps: float
    clock: str = 'text'
