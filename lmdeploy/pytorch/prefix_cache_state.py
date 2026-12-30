# Copyright (c) OpenMMLab. All rights reserved.
"""Per-sequence state shared by PyTorch prefix-cache participants.

The records in this module describe protocol state exchanged by the scheduler, BlockTrie, input maker, engine loop, and
decoding strategies. They deliberately do not depend on any of those owners, keeping the sequence data model below the
prefix-cache implementation modules.
"""

from dataclasses import dataclass, field
from typing import Any, NamedTuple, TypeAlias

import numpy as np


class MultimodalSpan(NamedTuple):
    """Multimodal span identity used by prefix-cache block keys.

    Placeholder token ids alone are not enough for VLM prefix caching: two
    requests can contain the same image placeholder tokens backed by different
    image/video content. The trie key therefore includes every overlapping
    span's modality and stable content hash.
    """

    start: int
    end: int
    modality: str
    content_hash: str


class TokenLookahead(NamedTuple):
    """Canonical draft KV at position t depends on target h[t] and x[t+1]."""

    position: int
    token_ids: tuple[int, ...]


RecurrentSpans: TypeAlias = tuple[tuple[int, int], ...]


class SegmentedPrompt(NamedTuple):
    """Original prompt-forward ends, independent of recurrent token
    ownership."""

    origin: int | RecurrentSpans
    cuts: tuple[int, ...]


ArithmeticPhase: TypeAlias = int | RecurrentSpans | SegmentedPrompt
RecomputePlan: TypeAlias = tuple[tuple[int, ArithmeticPhase], ...]


def arithmetic_phase(seq, start: int, end: int, *, block_key: bool = False) -> ArithmeticPhase:
    """Project persistent session origins onto one KV block, checkpoint or
    query."""
    start, end = int(start), int(end)
    origin = _recurrent_origin(seq, start, end)
    # A cut at query start needs no extra computation, but a cut at block
    # start must distinguish the first suffix block in the chained KV key.
    cuts = tuple(p - start for p in getattr(seq, 'past_prefill_ends', ())
                 if (start < p < end or (block_key and p == start)))
    return SegmentedPrompt(origin, cuts) if cuts else origin


def _recurrent_origin(seq, start: int, end: int) -> int | RecurrentSpans:
    active_start = max(0, int(seq.num_valid_ids - seq.num_new_tokens))
    past = getattr(seq, 'past_recurrent_spans', ())
    if not past or start >= past[-1][1]:
        return min(end - start, max(0, active_start - start))
    runs = [(max(a, start) - start, min(b, end) - start) for a, b in past if a < end and b > start]
    if active_start < end:
        runs.append((max(0, active_start - start), end - start))
    if not runs:
        return end - start
    if len(runs) == 1 and runs[0][1] == end - start:
        return runs[0][0]
    return tuple(runs)


def recurrent_spans(length: int, phase: ArithmeticPhase) -> RecurrentSpans:
    """Expand the scalar fast path to half-open row-local intervals."""
    if isinstance(phase, SegmentedPrompt):
        phase = phase.origin
    if isinstance(phase, int):
        if not 0 <= phase <= length:
            raise ValueError('Prompt boundary outside query.')
        return ((phase, length),) if phase < length else ()
    prev = 0
    for a, b in phase:
        if not prev <= a < b <= length:
            raise ValueError('Invalid recurrent interval.')
        prev = b
    return phase


def phase_segments(length, phase):
    """Yield (offset, length, prompt prefix) accepted by single-run replay."""
    if length <= 0:
        raise ValueError('Replay requires a positive query length.')
    if isinstance(phase, SegmentedPrompt):
        # Split prompt math at its original end(s); a cut is not a decoded row.
        from bisect import bisect_right
        for start, size, prefix in phase_segments(length, phase.origin):
            left = start
            for cut in phase.cuts[bisect_right(phase.cuts, start):bisect_right(phase.cuts, start + size - 1)]:
                yield left, cut - left, max(0, min(cut, start + prefix) - left)
                left = cut
            yield left, start + size - left, max(0, start + prefix - left)
        return
    start = 0
    for a, b in recurrent_spans(length, phase):
        yield start, b - start, a - start
        start = b
    if start < length:
        yield start, length - start, length - start


class PrefixArithmeticOrigin(NamedTuple):
    """Prompt rows in a KV block containing recurrent-generated rows."""

    phase: ArithmeticPhase


PrefixCacheExtraIdentity: TypeAlias = tuple[
    MultimodalSpan | TokenLookahead | PrefixArithmeticOrigin, ...]
# The block index stores multimodal spans; lookahead depends on the queried boundary.
PrefixCacheBlockExtraIdentity: TypeAlias = dict[int, tuple[MultimodalSpan, ...]]


@dataclass
class StateCheckpointRestore:
    """A checkpoint selected to restore into this sequence's runtime state."""

    slot: int = -1
    node: Any = field(default=None, repr=False)
    pinned: bool = False

    @property
    def is_selected(self) -> bool:
        """Whether prefix matching selected a checkpoint."""
        return self.slot >= 0

    def select(self, slot: int, node: Any) -> None:
        """Remember the checkpoint selected by prefix matching."""
        self.slot = slot
        self.node = node
        self.pinned = False

    def clear(self) -> None:
        """Forget the selected checkpoint after release or rollback."""
        self.slot = -1
        self.node = None
        self.pinned = False


@dataclass
class StateCheckpointSaveReservation:
    """An unpublished checkpoint destination reserved before model forward."""

    slot: int = -1
    step: int = 0
    node: Any = field(default=None, repr=False)

    @property
    def is_pending(self) -> bool:
        """Whether a save destination is currently reserved."""
        return self.slot >= 0

    def reserve(self, slot: int, step: int, node: Any) -> None:
        """Record the slot and trie identity that a forward will save."""
        self.slot = slot
        self.step = step
        self.node = node

    def clear(self) -> None:
        """Forget a published or discarded save reservation."""
        self.slot = -1
        self.step = 0
        self.node = None


@dataclass
class StateCheckpointProducerPin:
    """A published checkpoint pinned until its producer forward completes."""

    slot: int = -1
    node: Any = field(default=None, repr=False)

    @property
    def is_acquired(self) -> bool:
        """Whether the producer currently holds a checkpoint pin."""
        return self.slot >= 0

    def acquire(self, slot: int, node: Any) -> None:
        """Remember a pin acquired after checkpoint publication."""
        self.slot = slot
        self.node = node

    def clear(self) -> None:
        """Forget a producer pin after releasing its node reference."""
        self.slot = -1
        self.node = None


@dataclass(slots=True)
class PrefixRecomputeOverlap:
    """Per-sequence state for deliberately recomputing a cached KV suffix.

    Some strategies need target hidden states from the end of an otherwise
    reusable prefix. ``recompute_blocks`` is that persistent strategy policy.
    A match records the cached-but-dropped suffix as a one-shot fresh block
    range; allocation must keep sequence-owned KV for these blocks instead of
    deduplicating it back to shared trie blocks.

    ``trie_block_map`` preserves the shared trie identity corresponding
    to those fresh blocks. It outlives the fresh range so a later SSM state
    checkpoint can snapshot the shared trie path.
    """

    recompute_blocks: int = 0
    fresh_block_range: range | None = None
    trie_block_map: dict[int, int] = field(default_factory=dict, repr=False)

    def set_fresh_block_range(self, start_block_idx: int, end_block_idx: int) -> None:
        """Set the half-open block range that needs fresh KV allocation."""
        if end_block_idx <= start_block_idx:
            self.clear_fresh_block_range()
            return
        self.fresh_block_range = range(start_block_idx, end_block_idx)

    def clear_fresh_block_range(self) -> None:
        """Finish the one-shot match-to-allocation window."""
        self.fresh_block_range = None

    def apply_trie_blocks(self, block_ids: np.ndarray) -> None:
        """Replace fresh block ids with their shared trie block ids."""
        for block_idx, trie_block_id in self.trie_block_map.items():
            if block_idx < len(block_ids):
                block_ids[block_idx] = trie_block_id

    def clear_tracking(self) -> None:
        """Clear transient overlap state while preserving strategy policy."""
        self.clear_fresh_block_range()
        self.trie_block_map.clear()


@dataclass(slots=True)
class StoreWrite:
    """Completion shared by checkpoints without retaining the I/O resources."""

    start_block: int
    success: bool | None = None


@dataclass(frozen=True, slots=True)
class StorePrefix:
    """A bounded FA prefix, including writes outstanding when it was
    captured."""

    blocks: int = 0
    writes: tuple[StoreWrite, ...] = ()

    def covered_blocks(self, *, include_pending: bool = False) -> int:
        end = self.blocks
        for write in self.writes:
            if write.success is False or (not include_pending and write.success is None):
                end = min(end, write.start_block)
        return end


@dataclass
class PrefixCacheState:
    """Per-sequence prefix-cache bookkeeping.

    ``multimodal_spans`` and ``block_extra_identity`` are persistent request metadata used
    when constructing multimodal-aware trie keys. ``restore``,
    ``pending_save``, and ``producer_save_pin`` expose the three transient SSM
    checkpoint phases explicitly: a matched frozen state is pinned before
    forward, a save reservation is published after the model copies runtime
    state into it, and that published destination remains pinned until its
    producer forward completes. ``trie_cursor`` is the deepest trie node
    already reached by this sequence; ``BlockTrie.match()`` writes it and
    ``BlockTrie.allocate()`` continues inserting new full blocks from it.
    ``match_start_step`` remembers the sequence step before a tentative
    prefix-cache match so long-context chunking can distinguish current-turn
    cached multimodal spans from older session history. ``recompute_overlap``
    groups the strategy requirement, one-shot allocation window, and canonical
    trie identities used when a cached suffix must be recomputed into fresh
    sequence-owned KV. ``suppress_match_stats`` is set while replaying work
    after recompute eviction; cache reuse may still happen, but it must neither
    add to public hit statistics nor erase the request's accepted cached tokens.
    """

    # Persistent request metadata used to build multimodal-aware trie keys.
    multimodal_spans: list[MultimodalSpan] = field(default_factory=list)
    block_extra_identity: PrefixCacheBlockExtraIdentity = field(default_factory=dict, repr=False)
    num_indexed_spans: int = 0

    # Trie cursor for the deepest prefix node reached by this sequence.
    trie_cursor: Any = field(default=None, repr=False)

    # SSM checkpoint state grouped by its distinct lifecycle phase.
    restore: StateCheckpointRestore = field(default_factory=StateCheckpointRestore)
    pending_save: StateCheckpointSaveReservation = field(default_factory=StateCheckpointSaveReservation)
    producer_save_pin: StateCheckpointProducerPin = field(default_factory=StateCheckpointProducerPin)

    _decode_checkpoint_node: Any = field(default=None, init=False, repr=False)
    _decode_checkpoint_generation: object | None = field(default=None, init=False, repr=False)
    # Only pages from this block onwards belong to the current computation.
    decode_kv_start_block: int = 0
    restored_store_prefix: StorePrefix = StorePrefix()
    # Successful local publication or all-rank Store completion in this input turn.
    last_decode_save_step: int = -1
    # Deepest verified remote state at or before the first internal prefill candidate.
    store_prefill_predecessor: int = 0
    # Sampled before KV allocation and reused when building the same forward.
    allow_store_checkpoint_split: bool = True
    # A Store snapshot is awaiting completion; it has not advanced the position above.
    decode_store_save_pending: bool = False

    # Tentative match state used for chunking, recompute overlap, and metrics.
    match_start_step: int = -1
    recompute_overlap: PrefixRecomputeOverlap = field(default_factory=PrefixRecomputeOverlap)
    suppress_match_stats: bool = False

    @property
    def decode_checkpoint_node(self):
        """Never read or release another producer's replacement at this
        node."""
        node = self._decode_checkpoint_node
        checkpoint = node.state_checkpoint if node is not None else None
        if checkpoint is not None and checkpoint.generation is self._decode_checkpoint_generation:
            return node
        return None

    @decode_checkpoint_node.setter
    def decode_checkpoint_node(self, node):
        self._decode_checkpoint_node = node
        self._decode_checkpoint_generation = node.state_checkpoint.generation if node is not None else None

    def reset_decode_turn(self):
        """Outstanding Store operations retain their own pins and leases."""
        self.decode_checkpoint_node = None
        self.decode_kv_start_block = 0
        self.restored_store_prefix = StorePrefix()
        self.last_decode_save_step = -1
        self.decode_store_save_pending = False
