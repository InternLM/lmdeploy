# Copyright (c) OpenMMLab. All rights reserved.
"""Batch the Ascend prefill KPool updates while preserving the MTP tail ring."""

from dataclasses import dataclass

import torch

from lmdeploy.pytorch.nn.kpool import kpool_compress_bf16


@dataclass(frozen=True)
class PrefillKPoolUpdate:
    states: torch.Tensor
    history: torch.Tensor
    lengths: torch.Tensor
    pool_sources: torch.Tensor
    tail_sources: torch.Tensor
    pages: torch.Tensor
    slots: torch.Tensor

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
        return cls(state_ids.long(), device_indices(history), device_indices(kv_lens),
                   device_indices(pool_sources), device_indices(tail_sources), pages,
                   device_indices([group % page_size for group in pool_ids]))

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
