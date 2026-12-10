# Copyright (c) OpenMMLab. All rights reserved.
"""Fused causal MHA for Ascend GLM requests that fit the index budget."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate

import torch


@dataclass(frozen=True)
class DensePrefill:
    q_ends: tuple[int, ...]
    kv_ends: tuple[int, ...]
    pages: torch.Tensor | None
    slots: torch.Tensor | None

    @classmethod
    def build(cls, metadata, tokens):
        q_lens = metadata.q_seqlens.tolist()
        kv_lens = metadata.kv_seqlens.tolist()
        if (not q_lens or len(q_lens) != len(kv_lens) or sum(q_lens) != tokens
                or any(not 0 < q <= kv for q, kv in zip(q_lens, kv_lens))):
            return None
        q_ends = tuple(accumulate(q_lens))
        kv_ends = tuple(accumulate(kv_lens))
        if q_lens == kv_lens:
            return cls(q_ends, kv_ends, None, None)
        block_len = metadata.block_size
        rows, positions = [], []
        for req, kv_len in enumerate(kv_lens):
            rows.extend([req] * kv_len)
            positions.extend(range(kv_len))
        cols = [pos // block_len for pos in positions]
        table = metadata.block_offsets
        if max(cols) >= table.size(1):
            return None

        def device_indices(values):
            return torch.tensor(values, dtype=torch.int64, device=table.device)

        pages = table[device_indices(rows), device_indices(cols)].long()
        slots = device_indices([pos % block_len for pos in positions])
        return cls(q_ends, kv_ends, pages, slots)

    def flatten_latent(self, current, cache):
        if self.pages is None:
            return current[:, 0]
        return cache[self.pages, self.slots, 0]


@lru_cache(maxsize=8)
def _mask(device):
    return torch.ones((2048, 2048), dtype=torch.bool, device=device).triu_(1)


def fused_dense_prefill(query, key, value, metadata, softmax_scale):
    import torch_npu

    output, _ = torch_npu.npu_fused_infer_attention_score(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        atten_mask=_mask(query.device),
        actual_seq_lengths=metadata.q_ends,
        actual_seq_lengths_kv=metadata.kv_ends,
        input_layout='TND',
        num_heads=query.size(1),
        num_key_value_heads=key.size(1),
        scale=softmax_scale,
        sparse_mode=3,
    )
    return output
