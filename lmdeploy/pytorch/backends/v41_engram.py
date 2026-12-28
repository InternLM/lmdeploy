# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .base import BuildSpec


class V41EngramOpsImpl(ABC):
    """Tensor operations for Engram. The model owns table lifetimes and transfer streams."""

    supports_direct_lookup = False

    @abstractmethod
    def seed_history(self, history, slots, prefix_ids, prefix_len, image_mask, token_map):
        raise NotImplementedError

    @abstractmethod
    def hash_ids(self, ids, lengths, history_lengths, slots, history, mask, token_map, multipliers,
                 primes, offsets, pad_id, deterministic=False):
        raise NotImplementedError

    @abstractmethod
    def update_history_cache(self, history_state_cache, compressed, seq_len_l, hist_len_l, cu_seqlens, state_ids_l):
        """Write trailing IDs at live or intermediate checkpoint boundaries."""
        raise NotImplementedError

    @abstractmethod
    def dequant(self, weight, scale, block_size, out_dtype):
        raise NotImplementedError

    @abstractmethod
    def gather(self, ids, weight, scale, start, end, block_size, out_dtype):
        raise NotImplementedError

    def gather_peer(self, ids, peer, num_embeddings, head_dim, block_size, out_dtype):
        raise NotImplementedError('Peer table access is unavailable on this backend.')

    def gather_uva_dedup(self, ids, weight, scale, num_embeddings, block_size, out_dtype):
        raise NotImplementedError('Direct host table access is unavailable on this backend.')

    @abstractmethod
    def post_wkv(self, x, kv, q_weight, k_weight, image_mask, norm_eps, clamp_value, chunk_size, deterministic=False):
        raise NotImplementedError


@dataclass(frozen=True)
class V41EngramOpsBuildSpec(BuildSpec[V41EngramOpsImpl]):
    """Engram uses the runtime table and history shapes."""
