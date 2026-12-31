# Copyright (c) OpenMMLab. All rights reserved.
"""Batch the Ascend prefill KPool updates while preserving the MTP tail
ring."""

import os
from dataclasses import dataclass

import torch

from lmdeploy.pytorch.backends.ascend.kpool import kpool_compress_bf16


@dataclass(frozen=True)
class PrefillKPoolUpdate:
    states: torch.Tensor
    history: torch.Tensor
    lengths: torch.Tensor
    pool_sources: torch.Tensor
    tail_sources: torch.Tensor
    pages: torch.Tensor
    slots: torch.Tensor
    cann_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def build(cls, metadata, state_ids, tokens, pool_size, page_size):
        q_lens = metadata.q_seqlens.tolist()
        kv_lens = metadata.kv_seqlens.tolist()
        states = state_ids.tolist()
        if (not q_lens or len(states) != len(q_lens) or len(kv_lens) != len(q_lens)
                or len(set(states)) != len(states) or sum(q_lens) != tokens
                or any(s < 0 or not 0 < q <= kv for s, q, kv in zip(states, q_lens, kv_lens))):
            return None

        history = [kv - q for q, kv in zip(q_lens, kv_lens)]
        pool_sources, tail_sources = [], []
        pool_requests, pool_ids = [], []
        token = 0
        zero_row = tokens + len(q_lens) * pool_size
        for req, (q, hist, kv) in enumerate(zip(q_lens, history, kv_lens)):
            first_pool = hist // pool_size
            next_pool = kv // pool_size
            new_pool_count = next_pool - first_pool
            raw_tail_start = tokens + req * pool_size
            sources = list(range(raw_tail_start, raw_tail_start + hist % pool_size))
            sources.extend(range(token, token + q))
            pool_rows = new_pool_count * pool_size
            pool_sources.extend(sources[:pool_rows])
            pool_requests.extend([req] * new_pool_count)
            pool_ids.extend(range(first_pool, next_pool))
            tail = sources[pool_rows:]
            tail_sources.extend(tail + [zero_row] * (pool_size - len(tail)))
            token += q

        table = metadata.block_offsets
        columns = [group // page_size for group in pool_ids]
        if columns and max(columns) >= table.size(1):
            return None

        def device_indices(values):
            return torch.tensor(values, dtype=torch.int64, device=table.device)

        pages = table[device_indices(pool_requests), device_indices(columns)].long()
        cann_inputs = None
        if (os.getenv('LMDEPLOY_ASCEND_PREFILL_KEY_POOL') == '1' and pool_size == 4
                and not any(history) and min(q_lens) >= pool_size):
            query_starts = [0]
            for length in q_lens:
                query_starts.append(query_starts[-1] + length)
            batch = len(q_lens)
            # Match the upstream scratch table: separate the first pool from
            # the rolling write slot so late state writes cannot clobber it.
            width = 1 + (max(q_lens) + pool_size - 1) // pool_size
            state_table = [[row + 1] + [row + 1 + batch] * (width - 1) for row in range(batch)]
            tail_mask = [[j >= length % pool_size for j in range(pool_size)] for length in q_lens]
            cann_inputs = (
                torch.tensor(query_starts, dtype=torch.int32, device=pages.device),
                torch.zeros(batch, dtype=torch.int32, device=pages.device),
                torch.tensor(state_table, dtype=torch.int32, device=pages.device),
                torch.tensor(tail_mask, dtype=torch.bool, device=pages.device),
            )
        return cls(state_ids.long(), device_indices(history), device_indices(kv_lens),
                   device_indices(pool_sources), device_indices(tail_sources), pages,
                   device_indices([group % page_size for group in pool_ids]), cann_inputs)

    def write_fresh_cann(self, cache, hidden, indexer, tail_keys, tail_scores) -> bool:
        """Populate pooled keys and the MTP tail on an eligible fresh
        Prefill."""
        if (self.cann_inputs is None or hidden.device.type != 'npu' or hidden.dtype != torch.bfloat16
                or hidden.ndim != 2 or hidden.shape[1] != 4096 or not hidden.is_contiguous()
                or cache.dtype != torch.bfloat16):
            return False
        key_weight = indexer.wk.weight
        gate_weight = indexer.index_kpool_compress_gate
        norm = indexer.k_norm
        if (key_weight.shape != (128, 4096) or gate_weight.shape != key_weight.shape
                or key_weight.dtype != hidden.dtype or gate_weight.dtype != hidden.dtype
                or norm.bias is None or norm.weight.dtype != torch.float32 or norm.bias.dtype != torch.float32):
            return False
        try:
            import cann_ops_transformer  # noqa: F401
        except ImportError:
            return False

        op = getattr(torch.ops.cann_ops_transformer, 'key_pool', None)
        if op is None:
            return False
        query_starts, starts, table, tail_mask = self.cann_inputs
        batch = self.states.numel()
        state = torch.zeros((1 + 2 * batch, 4, 256), dtype=torch.float32, device=hidden.device)
        pooled = op(hidden, key_weight, gate_weight, indexer.index_kpool_compress_ape, state, table, starts,
                    norm_weight=norm.weight, norm_bias=norm.bias, cu_seqlens=query_starts,
                    cmp_ratio=4, norm_eps=norm.eps)
        cache[self.pages, self.slots, 0] = pooled[:self.pages.numel()]
        ring = tail_keys.size(1) if tail_keys.ndim == 4 else None
        write = (self.states, self.lengths.remainder(ring)) if ring else (self.states,)
        tail = state[batch + 1:].masked_fill(tail_mask.unsqueeze(-1), 0)
        tail_keys[write] = tail[..., :128].to(tail_keys.dtype)
        tail_scores[write] = tail[..., 128:].to(tail_scores.dtype)
        return True

    def write(self, cache, keys, scores, tail_keys, tail_scores, ape):
        pool_size, head_dim = ape.shape
        ring = tail_keys.size(1) if tail_keys.ndim == 4 else None
        read = (self.states, self.history.remainder(ring)) if ring else (self.states,)
        write = (self.states, self.lengths.remainder(ring)) if ring else (self.states,)

        key_rows = torch.cat((keys, tail_keys[read].reshape(-1, head_dim), keys.new_zeros((1, head_dim))))
        score_rows = torch.cat((scores, tail_scores[read].reshape(-1, head_dim), scores.new_zeros((1, head_dim))))
        if self.pool_sources.numel():
            pooled = kpool_compress_bf16(
                key_rows.index_select(0, self.pool_sources).view(-1, pool_size, head_dim),
                score_rows.index_select(0, self.pool_sources).view(-1, pool_size, head_dim),
                ape,
            )
            cache[self.pages, self.slots, 0] = pooled
        tail_keys[write] = key_rows.index_select(0, self.tail_sources).view(-1, pool_size, head_dim)
        tail_scores[write] = score_rows.index_select(0, self.tail_sources).view(-1, pool_size, head_dim)
