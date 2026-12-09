# Copyright (c) OpenMMLab. All rights reserved.
"""Paged per-layer V4.1 raw, compressed and index-key cache views."""

import torch
from torch import nn

from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheBinding, BlockCacheRequest


class PagedV41Cache(nn.Module):
    """Request one paged cache row and address it by original token
    position."""

    def __init__(self, name: str, ratio: int, width: int, dtype: torch.dtype):
        super().__init__()
        if ratio < 1 or width < 1:
            raise ValueError('V4.1 cache ratio and width must be positive.')
        self.name = name
        self.ratio = ratio
        self.width = width
        self.dtype = dtype
        self.binding: BlockCacheBinding | None = None

    def get_block_cache_requests(self, context):
        block_size = context.geometry.kernel_block_size
        if block_size % self.ratio:
            raise ValueError('V4.1 cache block size must be divisible by its compression ratio.')
        return (BlockCacheRequest(self.name, (block_size // self.ratio, self.width),
                                  self.dtype, per_row_contiguous=True),)

    def bind_block_cache(self, binding: BlockCacheBinding):
        if binding.cache_name != self.name:
            raise ValueError('V4.1 cache binding name mismatch.')
        self.binding = binding

    def row(self, cache_view):
        if self.binding is None:
            raise RuntimeError('V4.1 block cache has not been bound.')
        get_row = getattr(cache_view, 'row', None)
        if get_row is not None:
            return get_row(self.name, self.binding.consumer_row)
        return cache_view[self.name][self.binding.consumer_row]

    def _address(self, positions: torch.Tensor, seq_ids: torch.Tensor,
                 block_offsets: torch.Tensor, block_size: int):
        if block_size % self.ratio or positions.shape != seq_ids.shape:
            raise ValueError('Invalid V4.1 cache addressing geometry.')
        if positions.dtype != torch.long or seq_ids.dtype != torch.long:
            raise TypeError('V4.1 cache positions and sequence IDs must be int64.')
        valid = positions >= 0
        safe_pos = positions.clamp_min(0)
        if torch.any(safe_pos % self.ratio):
            raise ValueError('Compressed cache positions must begin at group boundaries.')
        block = safe_pos // block_size
        if torch.any(block >= block_offsets.size(1)):
            raise ValueError('V4.1 cache position exceeds the block table.')
        physical = block_offsets[seq_ids, block].long()
        offset = (safe_pos % block_size) // self.ratio
        return physical, offset, valid

    def write(self, cache_view, values: torch.Tensor, positions: torch.Tensor,
              seq_ids: torch.Tensor, block_offsets: torch.Tensor, block_size: int):
        if values.shape != (*positions.shape, self.width) or torch.any(positions < 0):
            raise ValueError('V4.1 cache writes require valid positions and full-width values.')
        row = self.row(cache_view)
        physical, offset, _ = self._address(positions, seq_ids, block_offsets, block_size)
        row[physical, offset] = values.to(row.dtype)

    def read(self, cache_view, positions: torch.Tensor, seq_ids: torch.Tensor,
             block_offsets: torch.Tensor, block_size: int) -> torch.Tensor:
        row = self.row(cache_view)
        physical, offset, valid = self._address(positions, seq_ids, block_offsets, block_size)
        values = row[physical, offset]
        return values.masked_fill(~valid.unsqueeze(-1), 0)
