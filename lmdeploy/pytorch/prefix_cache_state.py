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


PrefixCacheExtraIdentity: TypeAlias = tuple[MultimodalSpan | TokenLookahead, ...]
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
    A match records the cached-but-dropped suffix as a fresh block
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

    def finish_allocation(self, num_complete_blocks: int) -> None:
        """A sub-page chunk does not finish the overlap, even if its KV page
        was reserved."""
        if self.fresh_block_range is not None and num_complete_blocks >= self.fresh_block_range.stop:
            self.clear_fresh_block_range()

    def clear_fresh_block_range(self) -> None:
        """Discard the current match's recompute range."""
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
    hot_swa_restore: tuple[int, int, Any] | None = field(default=None, repr=False)
    swa_kv_floor: int = 0
    swa_write_floor: int = 0
    swa_decoder_start: int = 0
    swa_replica_step: int = 0
    swa_committed_step: int = 0
    swa_inflight_tokens: int = 0
    swa_prefill_inflight: int = 0
    swa_prefill_entry_pos: int = -1
    swa_prefill_live_ring: bool = False
    swa_prefill_attach_step: int = 0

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

    def reset_swa_prefill(self):
        self.swa_prefill_entry_pos = -1
        self.swa_prefill_inflight = 0
        self.swa_prefill_live_ring = False
        self.swa_prefill_attach_step = 0

    def release_interrupted_swa(self, seq) -> bool:
        """Never drop a write mask while retaining shared pages ahead of the
        compute cursor."""
        if not self.swa_prefill_inflight and self.swa_write_floor <= seq.num_history_ids:
            return False
        seq.state.release_paging_resources()
        return True

    def reset_decode_turn(self, seq):
        """Outstanding Store operations retain their own pins and leases."""
        from lmdeploy.pytorch.consts import V41_SWA_ALIGNMENT
        self.release_interrupted_swa(seq)
        self.reset_swa_prefill()
        self.decode_checkpoint_node = None
        self.decode_kv_start_block = 0
        self.restored_store_prefix = StorePrefix()
        self.last_decode_save_step = -1
        self.decode_store_save_pending = False
        self.swa_kv_floor = self.swa_write_floor = 0
        # Preserve decoder read floor until a full 128-token decoder window has been built.
        if self.swa_decoder_start <= 0 or seq.num_history_ids >= self.swa_decoder_start + V41_SWA_ALIGNMENT:
            self.swa_decoder_start = 0
        self.swa_replica_step = self.swa_committed_step = 0
        self.swa_inflight_tokens = 0
