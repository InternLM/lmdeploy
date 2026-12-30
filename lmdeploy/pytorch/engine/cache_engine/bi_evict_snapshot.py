# Copyright (c) OpenMMLab. All rights reserved.
"""BI-only zero-reprefill CPU snapshot for mid-decode eviction.

When ``enable_batch_invariant=True``, reclaiming a mid-decode sequence via
recompute would cross the decode-to-prefill kernel boundary (e.g. FP8 KV
pagedattention SPLIT_K=4 vs FA3 prefill, or Sparse MLA FP8 decode vs prefill).
This module captures the exact GPU block slices (all pools: main KV, FP8
scales, Indexer/KPool/R3), optional MTP draft KV slices, and optional Compact
SSM/KDA/Conv state slot into CPU memory right before GPU block release, and
restores them on re-admission so decode resumes with 0 tokens reprefilled.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lmdeploy.utils import get_logger

if TYPE_CHECKING:
    from .engine import CacheEngine
    from .state import StateCacheEngine


from lmdeploy.pytorch.bi_evict_types import BIEvictInOp, BIEvictOutOp, BIEvictStepOps


@dataclass(slots=True)
class _SavedSnapshot:
    main_pools: tuple[torch.Tensor, ...]
    spec_pools: tuple[torch.Tensor, ...]
    state_tensors: tuple[torch.Tensor, ...]
    state_unit_tensors: tuple[torch.Tensor, ...] = ()
    state_cursor_index: int = -1

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.main_pools + self.spec_pools + self.state_tensors + self.state_unit_tensors)


def _logical_to_entries(block_ids: tuple[int, ...], pages_per_block: int) -> list[int]:
    return [block * pages_per_block + page for block in block_ids for page in range(pages_per_block)]


class BIEvictSnapshotManager:
    """Worker-local host snapshot store for BI mid-decode eviction."""

    def __init__(self) -> None:
        self._snapshots: dict[int, _SavedSnapshot] = {}
        self.current_bytes = 0
        self.peak_bytes = 0

    def _pop(self, seq_id: int) -> _SavedSnapshot | None:
        snap = self._snapshots.pop(seq_id, None)
        if snap is not None:
            self.current_bytes -= snap.nbytes
        return snap

    @property
    def num_snapshots(self) -> int:
        return len(self._snapshots)

    @torch.inference_mode()
    def apply(
        self,
        ops: BIEvictStepOps | None,
        cache_engine: CacheEngine,
        state_cache_engine: StateCacheEngine | None = None,
        spec_cache_engine: CacheEngine | None = None,
        ssm_state_cursor=None,
    ) -> None:
        """Apply discard, evict_out, and evict_in before model forward."""
        if ops is None:
            return
        for seq_id in ops.discard:
            self._pop(seq_id)

        if not ops.evict_out and not ops.evict_in:
            return

        stream = cache_engine.cache_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # Always run evict_out before evict_in so any GPU block freed and
            # immediately re-allocated in the same scheduler step is captured
            # before being overwritten.
            for op in ops.evict_out:
                self._capture(op, cache_engine, state_cache_engine, spec_cache_engine, ssm_state_cursor)
            for op in ops.evict_in:
                self._restore(op, cache_engine, state_cache_engine, spec_cache_engine, ssm_state_cursor)
            cache_engine.swap_event.record(stream=stream)
        cache_engine.swap_event.wait()

    def _capture_pools(
        self,
        cache_engine: CacheEngine | None,
        block_ids: tuple[int, ...],
    ) -> tuple[torch.Tensor, ...]:
        if cache_engine is None or not block_ids:
            return ()
        pages_per_block = cache_engine.block_cache_plan.kernel_blocks_per_logical_block
        entries = _logical_to_entries(block_ids, pages_per_block)
        saved = []
        for pool in cache_engine.gpu_allocation.pools:
            t = pool.tensor.view(torch.uint8) if pool.tensor.element_size() == 1 else pool.tensor
            idx = torch.tensor(entries, dtype=torch.long, device=t.device)
            saved.append(t.index_select(pool.entry_axis, idx).to('cpu', non_blocking=True))
        return tuple(saved)

    def _restore_pools(
        self,
        cache_engine: CacheEngine | None,
        block_ids: tuple[int, ...],
        saved: tuple[torch.Tensor, ...],
    ) -> None:
        if cache_engine is None or not block_ids or not saved:
            return
        pages_per_block = cache_engine.block_cache_plan.kernel_blocks_per_logical_block
        entries = _logical_to_entries(block_ids, pages_per_block)
        for pool, cpu_tensor in zip(cache_engine.gpu_allocation.pools, saved, strict=True):
            t = pool.tensor.view(torch.uint8) if pool.tensor.element_size() == 1 else pool.tensor
            idx = torch.tensor(entries, dtype=torch.long, device=t.device)
            t.index_copy_(pool.entry_axis, idx, cpu_tensor.to(t.device, non_blocking=True))

    def _capture(
        self,
        op: BIEvictOutOp,
        cache_engine: CacheEngine,
        state_cache_engine: StateCacheEngine | None,
        spec_cache_engine: CacheEngine | None,
        ssm_state_cursor=None,
    ) -> None:
        main_pools = self._capture_pools(cache_engine, op.src_block_ids)
        spec_pools = self._capture_pools(spec_cache_engine, op.src_block_ids)
        state_tensors: tuple[torch.Tensor, ...] = ()
        state_unit_tensors: tuple[torch.Tensor, ...] = ()
        if state_cache_engine is not None and op.src_state_slot >= 0:
            if getattr(state_cache_engine, 'compact_plan', None) is not None:
                if op.src_state_unit_ids:
                    saved_units = []
                    for pool in state_cache_engine.unit_allocation.pools:
                        t = pool.tensor.view(torch.uint8) if pool.tensor.element_size() == 1 else pool.tensor
                        idx = torch.tensor(op.src_state_unit_ids, dtype=torch.long, device=t.device)
                        saved_units.append(t.index_select(pool.entry_axis, idx).to('cpu', non_blocking=True))
                    state_unit_tensors = tuple(saved_units)
                state_tensors = tuple(
                    pool.tensor.select(pool.entry_axis, op.src_state_slot).to('cpu', non_blocking=True)
                    for pool in state_cache_engine.auxiliary_allocation.pools
                )
            else:
                state_tensors = tuple(
                    tensor.select(axis, op.src_state_slot).to('cpu', non_blocking=True)
                    for tensor, axis in state_cache_engine._slot_tensors
                )
        state_cursor_index = -1
        if ssm_state_cursor is not None and op.src_state_slot >= 0 and op.src_state_unit_ids:
            cur_unit_id = int(ssm_state_cursor.current_ids[op.src_state_slot].item())
            try:
                state_cursor_index = op.src_state_unit_ids.index(cur_unit_id)
            except ValueError:
                state_cursor_index = -1
        self._pop(op.seq_id)
        self._snapshots[op.seq_id] = _SavedSnapshot(
            main_pools=main_pools,
            spec_pools=spec_pools,
            state_tensors=state_tensors,
            state_unit_tensors=state_unit_tensors,
            state_cursor_index=state_cursor_index,
        )
        self.current_bytes += self._snapshots[op.seq_id].nbytes
        self.peak_bytes = max(self.peak_bytes, self.current_bytes)
        get_logger('lmdeploy').debug('BI snapshot payload bytes: current=%d peak=%d',
                                     self.current_bytes, self.peak_bytes)

    def _restore(
        self,
        op: BIEvictInOp,
        cache_engine: CacheEngine,
        state_cache_engine: StateCacheEngine | None,
        spec_cache_engine: CacheEngine | None,
        ssm_state_cursor=None,
    ) -> None:
        snap = self._pop(op.seq_id)
        if snap is None:
            raise RuntimeError(f'Missing BI evict snapshot for seq_id={op.seq_id}')
        self._restore_pools(cache_engine, op.dst_block_ids, snap.main_pools)
        self._restore_pools(spec_cache_engine, op.dst_block_ids, snap.spec_pools)
        if op.dst_state_slot >= 0 and state_cache_engine is not None:
            if getattr(state_cache_engine, 'compact_plan', None) is not None:
                if snap.state_unit_tensors:
                    for pool, cpu_tensor in zip(
                        state_cache_engine.unit_allocation.pools, snap.state_unit_tensors, strict=True
                    ):
                        t = pool.tensor.view(torch.uint8) if pool.tensor.element_size() == 1 else pool.tensor
                        idx = torch.tensor(op.dst_state_unit_ids, dtype=torch.long, device=t.device)
                        t.index_copy_(pool.entry_axis, idx, cpu_tensor.to(t.device, non_blocking=True))
                if snap.state_tensors:
                    for pool, cpu_tensor in zip(
                        state_cache_engine.auxiliary_allocation.pools, snap.state_tensors, strict=True
                    ):
                        pool.tensor.select(pool.entry_axis, op.dst_state_slot).copy_(
                            cpu_tensor.to(pool.tensor.device, non_blocking=True)
                        )
                if (ssm_state_cursor is not None and snap.state_cursor_index >= 0
                        and snap.state_cursor_index < len(op.dst_state_unit_ids)):
                    ssm_state_cursor.current_ids[op.dst_state_slot] = op.dst_state_unit_ids[snap.state_cursor_index]
            elif snap.state_tensors:
                for (tensor, axis), cpu_tensor in zip(
                    state_cache_engine._slot_tensors, snap.state_tensors, strict=True
                ):
                    tensor.select(axis, op.dst_state_slot).copy_(
                        cpu_tensor.to(tensor.device, non_blocking=True)
                    )
