# Copyright (c) OpenMMLab. All rights reserved.
import torch

from ..compressor import _get_v4_packed_index_cache_views
from ..indexer import V4IndexerOutput, V41IndexerBuildSpec, V41IndexerImpl


class DefaultV41IndexerImpl(V41IndexerImpl):
    """Reference MQA scoring over logical positions in a paged index cache."""

    def __init__(self, spec: V41IndexerBuildSpec):
        self.spec = spec
        self.deterministic = spec.deterministic

    def forward(self, q, weights, index_k_cache, meta, candidate_blocks=None, *, pre_sharded=False):
        """Run reference PyTorch sparse KV block scoring and top-k
        selection."""
        spec = self.spec
        queries = q.reshape(-1, spec.num_heads, spec.head_dim).float()
        weights = weights.reshape(-1, spec.num_heads).float()
        keys, scales = _get_v4_packed_index_cache_views(index_k_cache, spec.head_dim)
        indices = torch.full((len(queries), spec.index_topk), -1, dtype=torch.int32, device=q.device)
        lengths = indices.new_zeros(len(queries))
        candidates = None
        max_k = (meta.max_kv_seqlen or 0) // spec.compress_ratio
        needs_candidates = max_k > spec.candidate_topk_blocks * spec.candidate_block_size
        if spec.uses_candidates and needs_candidates and candidate_blocks is None:
            raise ValueError('candidate_blocks is required for long contexts.')
        if spec.is_candidate_source and needs_candidates:
            candidates = indices.new_full((len(queries), spec.candidate_topk_blocks), -1)
        for b, length in enumerate(meta.kv_seqlens.tolist()):
            start, end = meta.cu_q_seqlens[b:b + 2].tolist()
            for i in range(start, end):
                visible = length if meta.bidirectional else length - end + i + 1
                positions = torch.arange(visible // spec.compress_ratio, device=q.device)
                if not len(positions):
                    continue
                blocks = positions // spec.candidate_block_size
                if spec.uses_candidates and candidate_blocks is not None:
                    mask = torch.isin(blocks, candidate_blocks[i])
                    positions = positions[mask]
                pages = meta.block_offsets[b, positions // keys.size(1)].long()
                valid = pages >= 0
                positions, pages = positions[valid], pages[valid]
                if not len(positions):
                    continue
                rows = positions % keys.size(1)
                k = keys.view(torch.uint8)[pages, rows].view(torch.float8_e4m3fn).float() * scales[pages, rows]
                scores = (k @ queries[i].T).relu() @ weights[i]
                if candidates is not None:
                    blocks = positions // spec.candidate_block_size
                    maxima = scores.new_full((int(blocks[-1]) + 1,), -torch.inf)
                    maxima.scatter_reduce_(0, blocks, scores, reduce='amax')
                    # Always include the newest visible block, even if its score is low.
                    maxima[-1] = torch.inf
                    count = min(len(maxima), spec.candidate_topk_blocks)
                    scores_b, indices_b = maxima.topk(count)
                    candidates[i, :count] = indices_b.masked_fill(scores_b == -torch.inf, -1)
                count = min(len(positions), spec.index_topk)
                lengths[i] = count
                if count < len(positions):
                    positions = positions[scores.argsort(descending=True, stable=self.deterministic)[:count]]
                indices[i, :count] = positions
        return V4IndexerOutput(indices, lengths), candidates

    __call__ = forward
