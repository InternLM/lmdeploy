# Copyright (c) OpenMMLab. All rights reserved.
import torch

from lmdeploy.pytorch.kernels.cuda import v41_engram as kernels

from ..default.v41_engram import DefaultV41EngramOpsImpl


class CudaV41EngramOpsImpl(DefaultV41EngramOpsImpl):
    """CUDA backend implementation of DeepSeek-V4.1 Engram hashing and lookup
    ops."""
    supports_direct_lookup = True
    gather_peer = staticmethod(kernels.gather_peer)
    gather_uva_dedup = staticmethod(kernels.gather_uva_dedup)

    def seed_history(self, history_state_cache, state_ids, prefix_ids, prefix_len, prefix_image_mask, token_map):
        """Seed per-slot Engram token history on CUDA or fall back to CPU."""
        fn = kernels.seed_history if prefix_ids.is_cuda else super().seed_history
        fn(history_state_cache, state_ids, prefix_ids, prefix_len, prefix_image_mask, token_map)

    def hash_ids(self, ids_1d, seq_length, history_lengths, state_ids, history_state_cache, image_mask,
                 token_map, multipliers, primes, offsets, pad_id, deterministic=False):
        """Compute multi-head N-gram Engram hash IDs using CUDA kernels when
        eligible."""
        if (ids_1d.is_cuda and not deterministic and 0 < seq_length.numel() <= 1024
                and 0 < history_state_cache.size(1) <= 4):
            return kernels.hash_ids(ids_1d, seq_length, history_lengths, state_ids, history_state_cache, image_mask,
                                    token_map, multipliers, primes, offsets, pad_id)
        return super().hash_ids(ids_1d, seq_length, history_lengths, state_ids, history_state_cache, image_mask,
                                token_map, multipliers, primes, offsets, pad_id)

    def _store_history(self, history_state_cache, new_hist, state_ids_l, seq_len_l):
        """Write updated Engram history rows back into the history state
        cache."""
        fn = kernels.update_history if new_hist.is_cuda else super()._store_history
        fn(history_state_cache, new_hist, state_ids_l, seq_len_l)

    def dequant(self, weight, scale, block_size, out_dtype):
        """Dequantize FP8 E8M0 Engram embedding rows on CUDA or CPU."""
        fn = kernels.dequant if weight.is_cuda else super().dequant
        return fn(weight, scale, block_size, out_dtype)

    def gather(self, ids, weight, scale, start, end, block_size, out_dtype):
        """Gather and dequantize sharded Engram embedding rows on CUDA or
        CPU."""
        fn = kernels.gather if weight.is_cuda else super().gather
        return fn(ids, weight, scale, start, end, block_size, out_dtype)

    def post_wkv(self, x, kv, q_weight, k_weight, image_mask, norm_eps, clamp_value, chunk_size, deterministic=False):
        """Apply fused CUDA RMSNorm, gating, and residual merge after Engram
        WKV."""
        if x.is_cuda and x.numel() and x.size(-1) <= 8192 and x.dtype == torch.bfloat16 and not deterministic:
            return kernels.post_wkv(x, kv, q_weight, k_weight, image_mask, norm_eps, clamp_value)
        return super().post_wkv(x, kv, q_weight, k_weight, image_mask, norm_eps, clamp_value, chunk_size)
