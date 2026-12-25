# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend cache layouts and local cache primitives."""

import torch

from ...engine.cache_engine.layout import CacheAllocation, ContiguousBlockCacheLayout, ContiguousStateCacheLayout
from ..default.cache import DefaultCacheBackend, TorchBlockCacheCopy


class AscendBlockCacheCopy(TorchBlockCacheCopy):
    """Block-view copy primitive for torch_npu allocation pools.

    torch_npu's ``index_copy_`` materializes a pool-sized temporary even for
    contiguous pools, which OOMs on production-size pools; plain ``copy_``
    between per-block views stays bounded by a single block. Chunk sizing
    and workspace handling are inherited from ``TorchBlockCacheCopy``.
    """

    def copy(self, src_block_offsets: torch.Tensor, dst_block_offsets: torch.Tensor) -> None:
        """Gather then scatter complete logical blocks for every pool."""
        num_blocks = src_block_offsets.numel()
        if num_blocks == 0:
            return

        if self._workspaces is None:
            workspaces = []
            for logical_pool, entry_axis in self._logical_pools:
                workspace_shape = list(logical_pool.shape)
                workspace_shape[entry_axis] = self.blocks_per_chunk
                workspaces.append(logical_pool.new_empty(workspace_shape))
            self._workspaces = tuple(workspaces)

        for (logical_pool, entry_axis), workspace in zip(self._logical_pools, self._workspaces):
            for start in range(0, num_blocks, self.blocks_per_chunk):
                end = min(start + self.blocks_per_chunk, num_blocks)
                chunk_blocks = end - start
                chunk_workspace = workspace.narrow(entry_axis, 0, chunk_blocks)
                self._gather_blocks(logical_pool, entry_axis, src_block_offsets[start:end], chunk_workspace)
                self._scatter_blocks(logical_pool, entry_axis, dst_block_offsets[start:end], chunk_workspace)

    @staticmethod
    def _gather_blocks(
        pool: torch.Tensor, entry_axis: int, block_offsets: torch.Tensor, workspace: torch.Tensor
    ) -> None:
        """Copy blocks out of ``pool`` into consecutive workspace slots."""
        for i, offset in enumerate(block_offsets.tolist()):
            workspace.select(entry_axis, i).copy_(pool.select(entry_axis, offset))

    @staticmethod
    def _scatter_blocks(
        pool: torch.Tensor, entry_axis: int, block_offsets: torch.Tensor, workspace: torch.Tensor
    ) -> None:
        """Copy consecutive workspace slots back into ``pool`` blocks."""
        for i, offset in enumerate(block_offsets.tolist()):
            pool.select(entry_axis, offset).copy_(workspace.select(entry_axis, i))


class AscendCacheBackend(DefaultCacheBackend):
    """Ascend contiguous layouts with Ascend-local block-copy primitives."""

    @classmethod
    def build_block_copy(cls, allocation: CacheAllocation, num_logical_blocks: int, pages_per_block: int):
        """Build the block-view allocation-aware copy primitive."""
        return AscendBlockCacheCopy.build(allocation, num_logical_blocks, pages_per_block)

    @classmethod
    def build_block_layout(cls, tensor_specs, num_layers: int):
        return ContiguousBlockCacheLayout(tuple(tensor_specs), num_layers=num_layers)

    @classmethod
    def build_state_layout(cls, tensor_specs):
        return ContiguousStateCacheLayout(tuple(tensor_specs))

    @staticmethod
    def get_decode_save_mask(plan: torch.Tensor, history: torch.Tensor, query_lengths: torch.Tensor,
                             tokens: torch.Tensor, stop_pos: torch.Tensor, *, is_decoding: bool,
                             lookahead: int) -> torch.Tensor:
        """Validate decode checkpoint boundaries without a host round-trip.

        Mirrors ``kernels/cuda/copy_cache.py:decode_save_mask`` in device-side
        torch operations so Ascend can use prefix-cache decode snapshots.
        """
        device = plan.device
        rows = plan[0].to(device=device, dtype=torch.long)
        boundaries = plan[1].to(device=device, dtype=torch.long)
        history = history.to(device=device, dtype=torch.long)
        query_lengths = query_lengths.to(device=device, dtype=torch.long)
        stop_pos = stop_pos.to(device=device, dtype=torch.long)
        start = history.index_select(0, rows)
        query_len = query_lengths.index_select(0, rows)
        num_rows = history.numel()
        num_outputs = tokens.numel() // num_rows
        token_rows = tokens.reshape(num_rows, num_outputs).to(device=device)
        accepted = (token_rows.index_select(0, rows) >= 0).to(torch.long).sum(dim=1)
        stop = stop_pos.index_select(0, rows)
        accepted = torch.where(stop >= 0, torch.minimum(accepted, stop + 1), accepted)
        computed = start + (accepted if is_decoding else query_len)
        valid = ((accepted > 0) & (boundaries > start) & (boundaries <= computed)
                 & (boundaries <= start + query_len)
                 & (boundaries + lookahead <= computed + 1))
        if not is_decoding:
            # Prefill exposes one final state, not every intermediate token state.
            valid = valid & (boundaries == computed)
        return valid

    @staticmethod
    def copy_decode_slots(slot_tensors: tuple[tuple[torch.Tensor, int], ...],
                          plan: torch.Tensor, copy_mask: torch.Tensor) -> None:
        """Copy selected state slots on the forward stream.

        The mask selects at most a handful of checkpoint pairs, so host indexing avoids allocating a pool-sized
        temporary on Ascend.
        """
        src_slots = plan[2].tolist()
        dst_slots = plan[3].tolist()
        keep = copy_mask.tolist()
        for src, dst, selected in zip(src_slots, dst_slots, keep):
            if not selected:
                continue
            for tensor, slot_axis in slot_tensors:
                tensor.select(slot_axis, int(dst)).copy_(tensor.select(slot_axis, int(src)))
