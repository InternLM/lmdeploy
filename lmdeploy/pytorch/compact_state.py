# Copyright (c) OpenMMLab. All rights reserved.
"""Compact state execution tables, worker cursors and prefill metadata."""
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, field, fields

import torch

from lmdeploy.pytorch.consts import FAMILY_STATE_UNIT_CONV, FAMILY_STATE_UNIT_REC


DEFAULT_UNIT_FAMILIES = (FAMILY_STATE_UNIT_CONV, FAMILY_STATE_UNIT_REC)


def unit_state_families(model_config) -> tuple[str, ...]:
    """Pool-family names of declared unit families, in declaration order.

    Only ``StateCacheSpec.family in {'conv', 'rec'}`` declares a unit family;
    ``'aux'`` tails are NOT unit families. Falls back to
    ``DEFAULT_UNIT_FAMILIES`` when a model declares none
    (legacy/Replay/anonymous).
    """
    from lmdeploy.pytorch.consts import SPEC_FAMILY_TO_POOL_FAMILY
    specs = getattr(model_config, 'state_cache_specs', None) or ()
    families = tuple(SPEC_FAMILY_TO_POOL_FAMILY[spec.family]
                     for spec in specs if getattr(spec, 'family', None) in ('conv', 'rec'))
    return families or DEFAULT_UNIT_FAMILIES


@dataclass(frozen=True)
class SSMFamilyStateIds:
    """Physical ids of ONE pool family: bank table, selected inputs, outputs."""
    state_ids: torch.Tensor
    input_state_ids: torch.Tensor
    output_state_ids: torch.Tensor


@dataclass(frozen=True)
class SSMStateMetadata:
    """One immutable submitted bank/input/output table version, per family.

    All three tables are stacked on a leading family axis: ``state_ids
    [F,B,V]``, ``input_state_ids [F,B]``, ``output_state_ids [F,B,W]``.
    ``F`` is the number of unit families; ids are PHYSICAL per family and
    translated on the host at packet construction. A zero-column bank
    denotes auxiliary Replay runtime, not absent model work. Its output table
    contains only optional shared checkpoint destinations; ordinary decode
    entries remain -1. Auxiliary request IDs remain in
    ModelInputs.state_offsets. Checkpoint reservation IDs and relative
    offsets deliberately do not belong here.
    """
    families: tuple[str, ...]
    state_ids: torch.Tensor
    input_state_ids: torch.Tensor
    output_state_ids: torch.Tensor
    # Trailing -1 IDs describe no allocation. Decode must rebind a fully
    # admitted bank after prefill, even after device-side state advancement.
    partial_bank: bool = False

    def __post_init__(self):
        minimum = 0
        if len(self.families) < 1:
            raise ValueError('Compact state metadata needs at least one family.')
        if self.state_ids.ndim != 3 or self.state_ids.shape[0] != len(self.families):
            raise ValueError(f'Expected compact bank table [F,B,V] with F={len(self.families)}.')
        if self.state_ids.shape[2] < minimum:
            raise ValueError(f'Expected compact bank table [F,B,V], V>={minimum}.')
        batch = self.state_ids.shape[1]
        if (self.input_state_ids.ndim != 2 or tuple(self.input_state_ids.shape) != (len(self.families), batch)
                or self.output_state_ids.ndim != 3 or tuple(self.output_state_ids.shape[:2]) != (len(self.families),
                                                                                                  batch)):
            raise ValueError('Compact input/output batch dimensions must match bank rows.')
        width = self.state_ids.shape[2]
        maximum = width or self.output_state_ids.shape[2]
        if not 1 <= self.output_state_ids.shape[2] <= maximum:
            raise ValueError('Compact output needs W>=1 and, for full-state banks, W<=V.')
        for tensor in (self.state_ids, self.input_state_ids, self.output_state_ids):
            if tensor.dtype != torch.int64 or tensor.device != self.state_ids.device or not tensor.is_contiguous():
                raise ValueError('Compact ID tensors must be contiguous int64 on one device.')

    @property
    def runtime_is_auxiliary(self) -> bool:
        """No full-state destinations: mutable runtime lives in request slots."""
        return self.state_ids.shape[2] == 0

    @property
    def batch(self) -> int:
        """Batch rows shared by every family table."""
        return self.state_ids.shape[1]

    @property
    def width(self) -> int:
        """Output update width W."""
        return self.output_state_ids.shape[2]

    def index(self, family: str | int) -> int:
        """Resolve a family name or position to its leading-axis index."""
        if type(family) is int:
            if not 0 <= family < len(self.families):
                raise ValueError(f'Unknown compact family index {family}; expected 0..{len(self.families) - 1}.')
            return family
        if family not in self.families:
            raise ValueError(f'Unknown compact family {family!r}; expected one of {self.families}.')
        return self.families.index(family)

    def family(self, family: str | int) -> SSMFamilyStateIds:
        """Per-family physical tables."""
        index = self.index(family)
        return SSMFamilyStateIds(self.state_ids[index], self.input_state_ids[index],
                                 self.output_state_ids[index])

    def index_select(self, indices):
        """Reindex only small metadata; never index state payloads."""
        if indices is Ellipsis:
            return self
        return type(self)(self.families, self.state_ids.index_select(1, indices),
                          self.input_state_ids.index_select(1, indices),
                          self.output_state_ids.index_select(1, indices), partial_bank=self.partial_bank)

    def merge(self, other: 'SSMStateMetadata'):
        if self.families != other.families:
            raise ValueError('Merging compact rows requires identical families.')
        if (self.state_ids.shape[2] != other.state_ids.shape[2]
                or self.output_state_ids.shape[2] != other.output_state_ids.shape[2]):
            raise ValueError('Merging compact rows requires equal bank and update widths.')
        return type(self)(self.families, torch.cat((self.state_ids, other.state_ids), dim=1),
                          torch.cat((self.input_state_ids, other.input_state_ids), dim=1),
                          torch.cat((self.output_state_ids, other.output_state_ids), dim=1),
                          partial_bank=self.partial_bank or other.partial_bank)

    def to_device(self, device, non_blocking=False):
        return type(self)(self.families,
                          *(tensor.to(device, non_blocking=non_blocking)
                            for tensor in (self.state_ids, self.input_state_ids, self.output_state_ids)),
                          partial_bank=self.partial_bank)

    def record_stream(self, stream):
        for tensor in (self.state_ids, self.input_state_ids, self.output_state_ids):
            if tensor.is_cuda:
                tensor.record_stream(stream)

    @classmethod
    def identical(cls, families: 'Sequence[str]', state_ids: torch.Tensor, input_state_ids: torch.Tensor,
                  output_state_ids: torch.Tensor, *, partial_bank: bool = False) -> 'SSMStateMetadata':
        """Broadcast ONE logical table to every family (identity translation).

        Per-family tensors are independent (no aliasing) so later per-family
        mutation cannot leak across the family axis.
        """
        families = tuple(families)
        count = len(families)
        if count == 1:
            return cls(families, state_ids[None], input_state_ids[None], output_state_ids[None],
                       partial_bank=partial_bank)
        return cls(families, state_ids[None].expand(count, -1, -1).contiguous(),
                   input_state_ids[None].expand(count, -1).contiguous(),
                   output_state_ids[None].expand(count, -1, -1).contiguous(), partial_bank=partial_bank)


class SSMStateCursor:
    """Worker-owned current-state cursor, independent of active batch order.

    Indexed by auxiliary request slot, never by payload unit. ``current_ids``
    is per family: ``[F, request_slots]`` physical ids. The host owner must
    hold every bank/source through execution and order slot recycling. Fresh
    history0 ignores the previous occupant; explicit restore IDs override
    retained state. Binding is observational; consumed-state selection
    commits in the same kernel that plans the next private outputs. No
    payload storage.
    """

    def __init__(self, request_slots: int, device='cuda', families: 'Sequence[str]' = DEFAULT_UNIT_FAMILIES):
        if request_slots < 2:
            raise ValueError('A compact cursor needs an active request slot; stateless models must not allocate it.')
        self.families = tuple(families)
        self.current_ids = torch.full((len(self.families), request_slots), -1, dtype=torch.int64, device=device)

    def _check_families(self, state: SSMStateMetadata):
        if state.families != self.families:
            raise ValueError(f'Compact cursor families {self.families} do not match metadata {state.families}.')

    def bind(self, state: SSMStateMetadata, request_ids: torch.Tensor, history_lengths: torch.Tensor,
             source_ids: torch.Tensor | None = None, *,
             prefill: 'SSMPrefillMetadata | None' = None) -> SSMStateMetadata:
        self._check_families(state)
        if state.runtime_is_auxiliary:
            rows = []
            for f in range(len(self.families)):
                inputs = torch.full_like(state.input_state_ids[f], -1) if source_ids is None else source_ids[f]
                inputs = torch.where(history_lengths > 0, inputs, -1)
                rows.append((state.state_ids[f], inputs, state.output_state_ids[f]))
            return self._assemble(rows, partial_bank=state.partial_bank)
        from .kernels.cuda.compact_state import select_compact_state_ids
        rows = []
        for f in range(len(self.families)):
            inputs, outputs = select_compact_state_ids(
                state.state_ids[f], state.input_state_ids[f], state.output_state_ids[f].shape[1],
                runtime_ids=self.current_ids[f], request_ids=request_ids, history_lengths=history_lengths,
                source_ids=None if source_ids is None else source_ids[f],
                prefill=None if prefill is None else prefill.family(f),
                allow_partial_bank=state.partial_bank)
            rows.append((state.state_ids[f], inputs, outputs))
        return self._assemble(rows, partial_bank=state.partial_bank)

    def advance(self, state: SSMStateMetadata, request_ids: torch.Tensor, consumed: torch.Tensor,
                width: int | None = None) -> SSMStateMetadata:
        self._check_families(state)
        if state.runtime_is_auxiliary:
            width = state.output_state_ids.shape[2] if width is None else width
            rows = [(state.state_ids[f], torch.full_like(state.input_state_ids[f], -1),
                     state.output_state_ids[f].new_full((len(request_ids), width), -1))
                    for f in range(len(self.families))]
            return self._assemble(rows)
        from .kernels.cuda.compact_state import select_compact_state_ids
        width = state.output_state_ids.shape[2] if width is None else width
        rows = []
        for f in range(len(self.families)):
            inputs, outputs = select_compact_state_ids(state.state_ids[f], state.input_state_ids[f], width,
                                                       output_ids=state.output_state_ids[f], consumed=consumed,
                                                       runtime_ids=self.current_ids[f], request_ids=request_ids,
                                                       allow_partial_bank=state.partial_bank)
            rows.append((state.state_ids[f], inputs, outputs))
        return self._assemble(rows, partial_bank=state.partial_bank)

    def rebind(self, state: SSMStateMetadata, bank_ids: torch.Tensor, *,
               decode_ids: torch.Tensor | None = None) -> SSMStateMetadata:
        """Plan against a fully admitted bank without advancing the cursor.

        Keep the selected input and old submitted table intact; only write permissions change.
        """
        from .kernels.cuda.compact_state import select_compact_state_ids
        self._check_families(state)
        if bank_ids.shape != state.state_ids.shape:
            raise ValueError('Rebinding cannot change bank capacity or batch rows.')
        if decode_ids is not None and decode_ids.shape != state.input_state_ids.shape:
            raise ValueError('Rebinding decode checkpoints must match family batch rows.')
        rows = []
        for f in range(len(self.families)):
            if state.runtime_is_auxiliary:
                outputs = torch.full_like(state.output_state_ids[f], -1)
                if decode_ids is not None:
                    if outputs.shape[1] != 1:
                        raise ValueError('Auxiliary decode checkpoint export requires AR width one.')
                    outputs = decode_ids[f][:, None].contiguous()
                rows.append((bank_ids[f], state.input_state_ids[f], outputs))
                continue
            inputs, outputs = select_compact_state_ids(bank_ids[f], state.input_state_ids[f],
                                                       state.output_state_ids[f].shape[1],
                                                       decode_ids=None if decode_ids is None else decode_ids[f])
            rows.append((bank_ids[f], inputs, outputs))
        return self._assemble(rows)

    def _assemble(self, rows, *, partial_bank: bool = False) -> SSMStateMetadata:
        """Stack per-family (bank, input, output) rows into one metadata."""
        banks = torch.stack([row[0] for row in rows], dim=0).contiguous()
        inputs = torch.stack([row[1] for row in rows], dim=0).contiguous()
        outputs = torch.stack([row[2] for row in rows], dim=0).contiguous()
        return SSMStateMetadata(self.families, banks, inputs, outputs, partial_bank=partial_bank)


@dataclass(frozen=True)
class SSMPrefillFamilyView:
    """Per-family slice of prefill metadata."""
    family: str
    cu_seqlens: torch.Tensor
    seq_idx: torch.Tensor
    chunk_indices: torch.Tensor
    chunk_offsets: torch.Tensor
    is_init_token: torch.Tensor
    checkpoint_ids: torch.Tensor | None
    checkpoint_offsets: torch.Tensor | None
    needs_interior_checkpoint: bool


@dataclass(frozen=True)
class SSMPrefillMetadata:
    """One-forward packed layout/checkpoint export, never persistent decode
    state.

    Build from scheduler-known CPU lengths before dispatch. Backend operators must not reconstruct chunk indices by
    reading device lengths back. IDs are reservations owned and pinned by the caller, not allocations by this record.
    ``checkpoint_ids`` is per family: ``[F,B]`` physical ids translated on the host; the layout geometry stays shared.
    """
    cu_seqlens: torch.Tensor
    seq_idx: torch.Tensor
    chunk_indices: torch.Tensor
    chunk_offsets: torch.Tensor
    is_init_token: torch.Tensor
    checkpoint_ids: torch.Tensor | None = None
    checkpoint_offsets: torch.Tensor | None = None
    families: tuple[str, ...] = DEFAULT_UNIT_FAMILIES
    needs_interior_checkpoint: bool = field(init=False, default=True)

    def __post_init__(self):
        if self.cu_seqlens.ndim != 1 or not self.cu_seqlens.numel():
            raise ValueError('Expected cumulative lengths with a leading zero.')
        batch = self.cu_seqlens.numel() - 1
        if (self.seq_idx.ndim != 1 or self.is_init_token.shape != self.seq_idx.shape
                or self.chunk_indices.ndim != 2 or self.chunk_indices.shape[1] != 2
                or self.chunk_offsets.shape != (batch + 1,)):
            raise ValueError('Invalid compact prefill layout geometry.')
        if (self.checkpoint_ids is None) != (self.checkpoint_offsets is None):
            raise ValueError('Checkpoint IDs and offsets must be supplied together.')
        for tensor, dtype in ((self.cu_seqlens, torch.int64), (self.seq_idx, torch.int32),
                              (self.chunk_indices, torch.int32), (self.chunk_offsets, torch.int32),
                              (self.is_init_token, torch.bool), (self.checkpoint_ids, torch.int64),
                              (self.checkpoint_offsets, torch.int64)):
            if tensor is not None and (tensor.device != self.cu_seqlens.device or tensor.dtype != dtype
                                       or not tensor.is_contiguous()):
                raise ValueError('Compact prefill metadata requires canonical contiguous types on one device.')
        if self.checkpoint_offsets is not None and self.checkpoint_offsets.shape != (batch,):
            raise ValueError('Checkpoint metadata must match prefill rows.')
        if self.checkpoint_ids is not None and self.checkpoint_ids.shape != (len(self.families), batch):
            raise ValueError('Checkpoint metadata must match prefill rows and declared families.')

        # Recompute after the scheduler replaces placeholder IDs with actual reservations.
        # Device-only construction keeps the conservative default without reading GPU lengths.
        if self.checkpoint_ids is None:
            object.__setattr__(self, 'needs_interior_checkpoint', False)
        elif self.cu_seqlens.device.type == 'cpu':
            interior = ((self.checkpoint_ids > 0) & (self.checkpoint_offsets[None, :] > 0)
                        & (self.checkpoint_offsets[None, :] < self.cu_seqlens.diff()[None, :]))
            object.__setattr__(self, 'needs_interior_checkpoint', bool(interior.any()))

    def family(self, family: str | int) -> SSMPrefillFamilyView:
        """Per-family view; the shared layout geometry stays untouched."""
        if type(family) is int:
            if not 0 <= family < len(self.families):
                raise ValueError(f'Unknown compact family index {family}; expected 0..{len(self.families) - 1}.')
            index = family
        else:
            if family not in self.families:
                raise ValueError(f'Unknown compact family {family!r}; expected one of {self.families}.')
            index = self.families.index(family)
        return SSMPrefillFamilyView(self.families[index], self.cu_seqlens, self.seq_idx, self.chunk_indices,
                                    self.chunk_offsets, self.is_init_token,
                                    None if self.checkpoint_ids is None else self.checkpoint_ids[index],
                                    self.checkpoint_offsets, self.needs_interior_checkpoint)

    @classmethod
    def from_lengths(cls, lengths: list[int], histories: list[int], *,
                     checkpoint_ids: 'list | None' = None, checkpoint_offsets: 'list | None' = None,
                     families: 'Sequence[str]' = DEFAULT_UNIT_FAMILIES):
        """Create CPU metadata; unsupported internal boundaries fail pre-
        submit.

        ``checkpoint_ids`` accepts a FLAT logical list ``[B]`` (broadcast
        identity to every family) or nested ``[F][B]`` per-family lists.
        """
        families = tuple(families)
        if len(lengths) != len(histories) or any(n < 0 for n in (*lengths, *histories)):
            raise ValueError('Expected matching nonnegative host sequence/history lengths.')
        if (checkpoint_ids is None) != (checkpoint_offsets is None):
            raise ValueError('Checkpoint IDs and offsets must be supplied together.')
        if checkpoint_ids is not None:
            nested = len(checkpoint_ids) > 0 and isinstance(checkpoint_ids[0], (list, tuple))
            rows = checkpoint_ids if nested else [checkpoint_ids] * len(families)
            if len(checkpoint_offsets) != len(lengths):
                raise ValueError('Checkpoint metadata must match prefill rows.')
            if nested and len(rows) != len(families):
                raise ValueError('Nested checkpoint IDs must match declared families.')
            if not nested and len(checkpoint_ids) != len(lengths):
                raise ValueError('Checkpoint metadata must match prefill rows.')
            for family_rows in rows:
                if len(family_rows) != len(lengths):
                    raise ValueError('Checkpoint metadata must match prefill rows.')
            for family_rows in rows:
                for length, unit, offset in zip(lengths, family_rows, checkpoint_offsets):
                    if unit > 0 and not (0 < offset <= length and (offset == length or offset % 64 == 0)):
                        raise ValueError('Compact checkpoint must be a chunk boundary or the final boundary.')
        cumulative, chunks, offsets = [0], [], [0]
        for row, length in enumerate(lengths):
            cumulative.append(cumulative[-1] + length)
            chunks.extend((row, i) for i in range((length + 63) // 64))
            offsets.append(len(chunks))
        seq_idx = torch.repeat_interleave(torch.arange(len(lengths), dtype=torch.int32),
                                           torch.tensor(lengths, dtype=torch.int64))
        init = torch.zeros(cumulative[-1], dtype=torch.bool)
        for start, length, history in zip(cumulative, lengths, histories):
            if length and history == 0:
                init[start] = True
        if checkpoint_ids is None:
            ids_tensor = None
        else:
            nested = len(checkpoint_ids) > 0 and isinstance(checkpoint_ids[0], (list, tuple))
            rows = checkpoint_ids if nested else [checkpoint_ids] * len(families)
            ids_tensor = torch.tensor(rows, dtype=torch.int64)
        return cls(torch.tensor(cumulative, dtype=torch.int64), seq_idx,
                   torch.tensor(chunks, dtype=torch.int32).reshape(-1, 2),
                   torch.tensor(offsets, dtype=torch.int32), init, ids_tensor,
                   None if checkpoint_offsets is None else torch.tensor(checkpoint_offsets, dtype=torch.int64),
                   families)

    def to_device(self, device, non_blocking=False):
        # Preserve the host decision when moving the already validated plan.
        moved = copy(self)
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, torch.Tensor):
                object.__setattr__(moved, f.name, value.to(device, non_blocking=non_blocking))
        return moved

    def record_stream(self, stream):
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, torch.Tensor) and value.is_cuda:
                value.record_stream(stream)
