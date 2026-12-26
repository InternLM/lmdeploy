# Copyright (c) OpenMMLab. All rights reserved.
"""MACA cache layouts and Triton block-copy primitives."""

import torch

from ...engine.cache_engine.layout import (
    CacheAllocation,
    ContiguousBlockCacheLayout,
    ContiguousStateCacheLayout,
)
from ..cache import BlockCacheCopy
from ..default.cache import DefaultCacheBackend


class MacaBlockCacheCopy(BlockCacheCopy):
    """Triton logical-block copy across contiguous MACA cache pools."""

    def __init__(self, allocation: CacheAllocation, num_logical_blocks: int, pages_per_block: int):
        super().__init__(allocation, num_logical_blocks, pages_per_block)
        if any(not pool.tensor.is_contiguous() for pool in self.pools):
            raise ValueError('MACA block-cache copy requires contiguous allocation pools.')

    def copy(self, src_block_offsets: torch.Tensor, dst_block_offsets: torch.Tensor) -> None:
        """Copy every owning pool with one Triton launch per pool."""
        from lmdeploy.pytorch.kernels.maca.copy_cache import copy_cache_blocks

        for pool in self.pools:
            copy_cache_blocks(
                pool.tensor,
                pool.entry_axis,
                src_block_offsets,
                dst_block_offsets,
                self.pages_per_block,
            )


class MacaCacheBackend(DefaultCacheBackend):
    """MACA contiguous cache layouts with native Triton block-copy
    primitives."""

    supports_decode_snapshots = True

    @classmethod
    def build_block_copy(cls, allocation: CacheAllocation, num_logical_blocks: int, pages_per_block: int):
        """Build the MACA Triton allocation-aware copy primitive."""
        return MacaBlockCacheCopy(allocation, num_logical_blocks, pages_per_block)

    @classmethod
    def build_block_layout(cls, tensor_specs, num_layers: int):
        return ContiguousBlockCacheLayout(tuple(tensor_specs), num_layers=num_layers)

    @classmethod
    def build_state_layout(cls, tensor_specs):
        return ContiguousStateCacheLayout(tuple(tensor_specs))

    @staticmethod
    def get_decode_save_mask(
        plan: torch.Tensor,
        history: torch.Tensor,
        query_lengths: torch.Tensor,
        tokens: torch.Tensor,
        stop_pos: torch.Tensor,
        *,
        is_decoding: bool,
        lookahead: int,
    ) -> torch.Tensor:
        """Validate snapshot candidates on device without host sync."""
        from lmdeploy.pytorch.kernels.maca.copy_cache import decode_save_mask

        return decode_save_mask(
            plan,
            history,
            query_lengths,
            tokens,
            stop_pos,
            is_decoding=is_decoding,
            lookahead=lookahead,
        )

    @staticmethod
    def copy_decode_slots(
        slot_tensors: tuple[tuple[torch.Tensor, int], ...],
        plan: torch.Tensor,
        copy_mask: torch.Tensor,
    ) -> None:
        """Freeze selected checkpoint slots on device."""
        from lmdeploy.pytorch.kernels.maca.copy_cache import copy_cache_blocks

        for tensor, slot_axis in slot_tensors:
            copy_cache_blocks(tensor, slot_axis, plan[2], plan[3], 1, copy_mask)
