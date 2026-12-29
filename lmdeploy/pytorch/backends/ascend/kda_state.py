# Copyright (c) OpenMMLab. All rights reserved.
"""Native Ascend GLM KDA rings and single-boundary checkpoints."""

import torch

from ...consts import (
    GLM5_KDA_CONV_STATE,
    GLM5_KDA_RECURRENT_STATE,
    GLM5_KPOOL_TAIL_K_STATE,
    GLM5_KPOOL_TAIL_SCORE_STATE,
)
from ...disagg.config import EngineRole
from ...engine.cache_engine.layout import CacheAllocation, CachePool
from ...kv_connector.base import KVCachePool


def checkpoint_ring(cache, model, spec):
    """Only use slot zero when every possible checkpoint aligns to the ring."""
    if (cache.role != EngineRole.Hybrid or not cache.needs_prefix_cache_identity
            or not cache.prefix_cache_block_aligned or cache.enable_decode_checkpoints
            or spec is None or spec.method != 'deepseek_mtp' or model.enable_replayssm):
        return 0
    width = spec.num_speculative_tokens + 1
    if width <= 1 or cache.block_size % width:
        return 0
    specs = model.state_cache_specs
    if tuple(s.name for s in specs) != (GLM5_KDA_CONV_STATE, GLM5_KDA_RECURRENT_STATE,
                                      GLM5_KPOOL_TAIL_K_STATE, GLM5_KPOOL_TAIL_SCORE_STATE):
        return 0
    recurrent = specs[1]
    if (len(recurrent.shape) != 5 or recurrent.shape[1] != width or recurrent.dtype != torch.float32
            or any(s.layer_ids is not None or s.store_cacheable != (i < 2) or s.prefix_checkpoint != (i < 2)
                   for i, s in enumerate(specs))):
        return 0
    return width


class KDAState:
    """Keep a contiguous ring per live request and one row per frozen boundary.

    The physical recurrent pool is layer-major. Each layer begins with the runtime rings, followed by trie and Store
    rows. Block-aligned checkpoints always use position zero, including those borrowing an idle runtime slot.
    """

    def __init__(self, cache, specs, device):
        count, live, width = cache.num_state_caches, cache.runtime_state_slots, cache.kda_checkpoint_ring
        if not 1 < live <= count:
            raise ValueError('KDA needs a reserved slot and at least one runtime slot.')
        conv, rec, *tails = specs
        layers, ring, *payload = rec.shape
        if ring != width or cache.block_size % width:
            raise ValueError('KDA checkpoint ring does not match the aligned model layout.')
        self.indices = tuple(i * width if i < live else live * (width - 1) + i for i in range(count))
        self.conv = torch.zeros((count, *conv.shape), dtype=conv.dtype, device=device)
        self.recurrent = torch.zeros((layers, live * width + count - live, *payload), dtype=rec.dtype, device=device)
        rings = self.recurrent[:, :live * width].unflatten(1, (live, width)).transpose(0, 1)
        auxiliary = tuple(torch.zeros((live, *s.shape), dtype=s.dtype, device=device) for s in tails)
        self.allocation = CacheAllocation(
            pools=(CachePool(self.conv, 0), CachePool(self.recurrent, 1),
                   *(CachePool(t, 0, ()) for t in auxiliary)),
            tensor_views=(self.conv[:live], rings, *auxiliary))

    @property
    def connector_pools(self):
        return (KVCachePool(self.conv, 0), KVCachePool(self.recurrent, 1, slot_indices=self.indices))

    def copy_checkpoint(self, sources, targets):
        for src, dst in zip(sources, targets):
            self.conv[dst].copy_(self.conv[src], non_blocking=True)
            self.recurrent[:, self.indices[dst]].copy_(self.recurrent[:, self.indices[src]], non_blocking=True)
