# Copyright (c) OpenMMLab. All rights reserved.
"""Pure data descriptors for BI mid-decode eviction snapshots.

Kept in a low-level leaf module so ``lmdeploy.pytorch.paging`` never imports
``lmdeploy.pytorch.engine`` (avoiding paging-first circular imports).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BIEvictOutOp:
    """Capture one evicted sequence from GPU caches into host memory."""

    seq_id: int
    src_block_ids: tuple[int, ...]
    src_state_slot: int = -1
    src_state_unit_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class BIEvictInOp:
    """Restore one evicted sequence from host memory into newly allocated GPU
    slots."""

    seq_id: int
    dst_block_ids: tuple[int, ...]
    dst_state_slot: int = -1
    dst_state_unit_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class BIEvictStepOps:
    """Per-step BI eviction snapshot operations transferred to every worker
    rank."""

    evict_out: tuple[BIEvictOutOp, ...] = ()
    evict_in: tuple[BIEvictInOp, ...] = ()
    discard: tuple[int, ...] = ()
