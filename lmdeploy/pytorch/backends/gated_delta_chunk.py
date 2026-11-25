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


@dataclass(frozen=True)
class GatedDeltaDecodeMetadata:
    """One state ID per graph row.

    Slot zero is reserved for padding.
    """
    slots: torch.Tensor


@dataclass(frozen=True)
class GatedDeltaChunkMetadata:
    state_ids: torch.Tensor
    state_ids_cpu: tuple[int, ...]
    starts: tuple[int, ...]
    num_tokens: int
    decode_only: bool
    initial: torch.Tensor
    cu_seqlens: torch.Tensor
    cu_seqlens_cpu: torch.Tensor
    convolutions: tuple[GatedDeltaSequenceBatch, ...]

    @classmethod
    def build(cls, starts, offsets, state_ids, device):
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
        initial = indices.add([i for i, start in enumerate(starts) if start == 0])
        cu = cumulative.add(offsets)
        groups = []
        kinds = tuple('initial' if s == 0 else 'decode' if n == 1 else 'append'
                      for s, n in zip(starts, counts))
        decode_only = bool(kinds) and all(k == 'decode' for k in kinds)
        if not decode_only:
            for kind in ('initial', 'append', 'decode'):
                members = [i for i, k in enumerate(kinds) if k == kind]
                if members:
                    rows = [j for i in members for j in range(offsets[i], offsets[i + 1])]
                    lengths = (0, *accumulate(counts[i] for i in members))
                    groups.append((kind, indices.add(members), indices.add(rows), cumulative.add(lengths)))
        slots = indices.add(state_ids)
        indices.upload(device)
        cumulative.upload(device)
        convolutions = tuple(GatedDeltaSequenceBatch(kind, indices.gpu[members], indices.gpu[rows],
                                                     cumulative.cpu[span], cumulative.gpu[span])
                             for kind, members, rows, span in groups)
        return cls(indices.gpu[slots], state_ids, starts, offsets[-1], decode_only, indices.gpu[initial],
                   cumulative.gpu[cu], cumulative.cpu[cu], convolutions)


@dataclass(frozen=True)
class GatedDeltaChunkState:
    """One layer's framework-owned convolution history and FP32 last state [H,
    K, V]."""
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


class GatedDeltaChunkImpl(ABC):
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
