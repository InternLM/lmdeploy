# Copyright (c) OpenMMLab. All rights reserved.
"""Scheduler ownership of canonical sliding-window snapshots."""
from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass

from lmdeploy.pytorch.consts import V41_SWA_ALIGNMENT

from .node import Node


def max_hit_tokens(length: int, policy: str, lookahead: int = 0) -> int:
    """Keep one prompt token for exact reuse or a full decoder window for
    bounded replay."""
    alignment = V41_SWA_ALIGNMENT
    tail = 1 if policy == 'exact' else alignment
    return max(0, length - max(lookahead, tail)) // alignment * alignment


def requires_exact(seq, allow_approx=False, config=None) -> bool:
    """Resolve request policy for both cache matching and host prefill
    metadata."""
    if config is None:
        # These callers only have the sequence, before any trie match.
        lifecycle = getattr(getattr(seq, 'state', None), 'lifecycle', None)
        checkpoints = getattr(lifecycle, '_state_checkpoints', None)
        config = getattr(checkpoints, 'swa_config', None) or getattr(seq, 'cache_config', None)
    if getattr(config, 'swa_recovery_policy', None) == 'exact':
        return True
    sampling = getattr(seq, 'sampling_param', seq)
    if getattr(sampling, 'num_logprobs', -1) >= 0:
        from lmdeploy.pytorch.configurations.deepseek_v41 import exact_swa_on_logprobs
        if exact_swa_on_logprobs(config) or exact_swa_on_logprobs(seq):
            return True
    return not allow_approx and (
        getattr(seq, 'return_routed_experts', False) or getattr(seq, 'logprob_start_pos', -1) >= 0
        or getattr(seq, 'return_ce_loss', False) or getattr(seq, 'return_logits', False)
        or getattr(seq, 'require_all_logits', False))


def bounded_store_step(seq, config, candidate: int) -> int:
    """Find a remote hit with safe media boundaries at both KV end and replay
    start."""
    if ((getattr(seq, 'num_history_ids', 0) > 0 and getattr(seq, 'logical_state', -1) >= 0)
            or config.encoder_swa_bounded_replay == 'off'
            or requires_exact(seq, config.swa_allow_approx_in_exact, config)):
        return 0
    swa_align = getattr(config, 'swa_alignment', 0) or V41_SWA_ALIGNMENT
    align = math.lcm(config.lookup_alignment, swa_align)
    limit = max_hit_tokens(seq.num_valid_ids, config.swa_recovery_policy, config.prefix_cache_token_lookahead)
    end = seq.clamp_prefix_cache_match_step(min(candidate, limit), block_size=align)
    while end >= align:
        if seq.is_prefix_cache_boundary_safe(end - swa_align):
            return end
        end = seq.clamp_prefix_cache_match_step(end - align, block_size=align)
    return 0


@dataclass
class _Entry:
    """Metadata entry tracking a cached 128-aligned Hot SWA slot and pin
    count."""
    node: Node
    slot: int
    created_time: float
    last_access_time: float
    pin_count: int = 1
    published: bool = False


class HotSWAIndex:
    """Sliding TTL and LRU on verified trie node identities, local to one model
    and adapter tree."""

    def __init__(self, capacity: int, ttl_sec: float = 180.0, *, clock=time.monotonic):
        self.capacity = capacity
        self.ttl_sec = ttl_sec
        self.clock = clock
        self.entries: OrderedDict[Node, _Entry] = OrderedDict()
        self.by_slot: dict[int, _Entry] = {}
        self.free = list(reversed(range(capacity)))
        self.hot_swa_hits = self.hot_swa_misses = 0
        self.hot_swa_ttl_evictions = self.hot_swa_lru_evictions = 0
        self.encoder_bounded_replays = 0

    def is_pinned(self, node):
        """Return whether the Hot SWA slot attached to a trie node is
        pinned."""
        entry = self.entries.get(node)
        return entry is not None and entry.pin_count > 0

    def discard(self, node):
        """Detach and free an unpinned Hot SWA slot associated with a trie
        node."""
        if self.is_pinned(node):
            raise RuntimeError('Cannot detach a pinned Hot SWA page.')
        entry = self.entries.pop(node, None)
        if entry is not None:
            del self.by_slot[entry.slot]
            self.free.append(entry.slot)

    def _expire(self, now):
        # LRU order is also expiry order. A pinned expired entry stays
        # unreachable until the outstanding reader releases its pin.
        """Evict unpinned Hot SWA entries whose TTL has elapsed."""
        for node, entry in self.entries.items():
            if now - entry.last_access_time <= self.ttl_sec:
                break
            if not entry.pin_count:
                self.discard(node)
                self.hot_swa_ttl_evictions += 1
                return True
        return False

    def reserve(self, node: Node) -> int | None:
        """Reserve a free or LRU-evicted Hot SWA slot for an aligned trie
        node."""
        if not self.capacity or node is None or not node.is_attached() or node.prefix_len % V41_SWA_ALIGNMENT:
            return None
        now = self.clock()
        while self._expire(now):
            pass
        if node in self.entries:
            return None
        if not self.free:
            victim = next((n for n, e in self.entries.items() if not e.pin_count), None)
            if victim is None:
                return None
            self.discard(victim)
            self.hot_swa_lru_evictions += 1
        slot = self.free.pop()
        self.by_slot[slot] = self.entries[node] = _Entry(node, slot, now, now)
        return slot

    def publish(self, slot: int):
        """Mark a reserved Hot SWA slot as populated and visible to lookups."""
        entry = self.by_slot[slot]
        if entry.published or not entry.node.is_attached():
            raise RuntimeError('Invalid Hot SWA publication.')
        entry.published = True
        entry.last_access_time = self.clock()
        self.entries.move_to_end(entry.node)
        self.unpin(slot)

    def lookup(self, node: Node, *, pin=True) -> int | None:
        """Look up a published Hot SWA slot for a node and optionally pin
        it."""
        now = self.clock()
        entry = self.entries.get(node)
        if entry is None or not entry.published:
            return None
        if now - entry.last_access_time > self.ttl_sec:
            if not entry.pin_count:
                self.discard(node)
                self.hot_swa_ttl_evictions += 1
            return None
        if not node.is_attached():
            return None
        entry.last_access_time = now
        self.entries.move_to_end(node)
        entry.pin_count += int(pin)
        return entry.slot

    def unpin(self, slot: int):
        """Decrement the active restore pin count on a Hot SWA slot."""
        entry = self.by_slot[slot]
        if entry.pin_count <= 0:
            raise RuntimeError('Hot SWA pin underflow.')
        entry.pin_count -= 1

    def clear(self):
        """Clear all Hot SWA index entries and reset the free slot list."""
        self.entries.clear()
        self.by_slot.clear()
        self.free = list(reversed(range(self.capacity)))


class HotSWALifecycle:
    """Keep runtime sources alive across terminal release and the executor FIFO
    handoff."""

    def __init__(self, trie, state_manager, capacity: int, ttl_sec: float):
        self.trie = trie
        self.manager = state_manager
        self.index = HotSWAIndex(capacity, ttl_sec)
        self.pending = []
        self.retained = {}
        self._prefill_owners = {}

    def resize_after_drain(self, capacity: int):
        """Install the worker generation's slot space without breaking
        lifecycle references."""
        if self.retained or self.pending or self.index.entries:
            raise RuntimeError('Cannot resize Hot SWA before draining and invalidating the previous generation.')
        self.index = HotSWAIndex(capacity, self.index.ttl_sec, clock=self.index.clock)

    def release_restore(self, seq):
        """Unpin any pending Hot SWA restore slot held by a sequence."""
        pc = seq.prefix_cache
        if pc.hot_swa_restore is not None:
            slot, _, node = pc.hot_swa_restore
            entry = self.index.by_slot.get(slot)
            if entry is not None and entry.node is node:
                self.index.unpin(slot)
            pc.hot_swa_restore = None

    def reserve(self, seq, step, *, prefill=False):
        """Reserve a Hot SWA slot for an aligned prefix or decode checkpoint
        step."""
        if step <= 0 or step % V41_SWA_ALIGNMENT or seq.logical_state < 0:
            return None
        node = self.trie.state_checkpoints._find_checkpoint_node(seq, step)
        if node is None or node.adapter_name != seq.adapter_name or not self.trie._cursor_belongs_to_trie(node):
            return None
        slot = self.index.reserve(node)
        if slot is None:
            return None
        src = int(seq.logical_state)
        self.manager.retain_state(src)
        self.retained[slot] = src
        if prefill:
            self._prefill_owners[slot] = (seq.prefix_cache, step)
        return src, slot

    def finish(self, seq):
        """Promote a finished sequence's aligned decode replica into the Hot
        SWA pool."""
        pc = seq.prefix_cache
        step = pc.swa_replica_step
        if not self.index.capacity or step <= pc.swa_committed_step or seq.logical_state < 0:
            return
        if step > seq.num_history_ids or step // self.trie.block_size > len(seq.logical_blocks):
            return
        if seq.num_history_ids + pc.swa_inflight_tokens >= step + V41_SWA_ALIGNMENT:
            # An external cancellation can arrive before the accepted count.
            # The single replica may already hold the *next* boundary, so its
            # previous identity cannot safely be published.
            return
        self.trie.allocate(seq, token_limit=step)
        pair = self.reserve(seq, step)
        if pair is not None:
            self.pending.append(pair)
            pc.swa_committed_step = step

    def dispatched(self, commits, restores):
        # Workers serialize all cache operations on the same compute stream.
        # D2H readers keep a separate worker-side event past this FIFO boundary.
        """Publish committed Hot SWA slots and unpin completed restore
        slots."""
        for _, slot in commits:
            self.index.publish(slot)
            owner = self._prefill_owners.pop(slot, None)
            if owner is not None:
                pc, step = owner
                if step == pc.swa_prefill_attach_step:
                    pc.swa_committed_step = max(pc.swa_committed_step, step)
            self.manager.free_state(self.retained.pop(slot))
        for slot, _, _ in restores:
            self.index.unpin(slot)

    def rollback_dispatch(self, commits, restores, flush, *, running=(), width=0, uncertain=False):
        """Undo a rejected handoff.

        A partial fan-out keeps physical holds until worker drain.
        """
        self.pending[:0] = flush
        if width:
            for seq in running:
                pc = seq.prefix_cache
                pc.swa_inflight_tokens = max(0, pc.swa_inflight_tokens - width)
        if uncertain:
            # No publication. The failed engine must drain before recycling these slots.
            return
        for _, slot in commits:
            entry = self.index.by_slot[slot]
            self.index.unpin(slot)
            self.index.discard(entry.node)
            self.manager.free_state(self.retained.pop(slot))
            self._prefill_owners.pop(slot, None)
        for slot, _, _ in restores:
            self.index.unpin(slot)

    def clear(self):
        """Free retained state slots and reset all Hot SWA lifecycle
        tracking."""
        for src in self.retained.values():
            self.manager.free_state(src)
        self.pending.clear()
        self.retained.clear()
        self._prefill_owners.clear()
        self.index.clear()
