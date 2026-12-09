# Copyright (c) 2023 DeepSeek. MIT License; adapted from
# DeepSeek-V4.1-Flash-1017/inference/model.py (Indexer).
"""Two-level causal selection of shared compressed KV positions."""

import torch
import torch.nn.functional as F
from torch import nn

from lmdeploy.pytorch.distributed import all_reduce, get_tp_world_rank
from lmdeploy.pytorch.nn.linear import build_colwise_linear

from .compression import RMSNorm
from .paged_cache import PagedV41Cache
from .rotary import apply_v41_rotary


def score_index_keys(query: torch.Tensor, keys: torch.Tensor,
                     weights: torch.Tensor, softmax_scale: float) -> torch.Tensor:
    """Compute rectified weighted index scores before TP reduction.

    Query: [B,Q,H,D], keys: [B,K,D], weights: [B,Q,H].
    """
    if query.ndim != 4 or keys.ndim != 3 or weights.shape != query.shape[:3]:
        raise ValueError('Invalid V4.1 index query, key or weight dimensions.')
    if query.size(0) != keys.size(0) or query.size(-1) != keys.size(-1):
        raise ValueError('V4.1 index query/key dimensions differ.')
    scores = torch.einsum('bqhd,bkd->bqhk', query.float(), keys.float()).relu_()
    return (scores * weights.float().unsqueeze(-1)).sum(dim=2) * softmax_scale


def select_candidate_blocks(logits: torch.Tensor, visible_lengths: torch.Tensor | int,
                            topk_blocks: int, block_size: int) -> torch.Tensor:
    """Mark positions in the highest-scoring blocks, pinning the newest
    block."""
    if logits.ndim < 1 or topk_blocks < 1 or block_size < 1:
        raise ValueError('Invalid candidate-block selection geometry.')
    width = logits.size(-1)
    if width == 0:
        return torch.zeros_like(logits, dtype=torch.bool)
    positions = torch.arange(width, device=logits.device)
    visible = torch.as_tensor(visible_lengths, device=logits.device)
    scores = logits.masked_fill(positions >= visible.unsqueeze(-1), -torch.inf)
    scores = F.pad(scores, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    newest = (visible - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == newest.unsqueeze(-1), torch.inf)
    chosen = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, chosen.indices,
                                                               chosen.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def select_sparse_positions(logits: torch.Tensor, visible_lengths: torch.Tensor | int,
                            topk: int, offset: int = 0,
                            candidates: torch.Tensor | None = None) -> torch.Tensor:
    """Return sorted position IDs; -1 marks unreachable selections."""
    if logits.ndim < 1 or topk < 1 or offset < 0:
        raise ValueError('Invalid compressed position selection geometry.')
    width = logits.size(-1)
    if width == 0:
        return torch.empty((*logits.shape[:-1], 0), dtype=torch.int32, device=logits.device)
    visible = torch.as_tensor(visible_lengths, device=logits.device)
    positions = torch.arange(width, device=logits.device)
    scores = logits.masked_fill(positions >= visible.unsqueeze(-1), -torch.inf)
    if candidates is not None:
        if candidates.shape != logits.shape:
            raise ValueError('Candidate mask must match index score shape.')
        scores = scores.masked_fill(~candidates, -torch.inf)
    indices = scores.topk(min(topk, width), dim=-1, sorted=False).indices.sort(dim=-1).values
    valid = scores.gather(-1, indices).isfinite()
    return torch.where(valid, indices + offset, -1).int()


class V41Indexer(nn.Module):
    """Project source keys and score paged compressed positions."""

    def __init__(self, config, layer_id: int, ratio: int, owns_key: bool,
                 is_candidate_source: bool, uses_candidates: bool,
                 dtype=torch.bfloat16, device=None):
        super().__init__()
        self.layer_id = layer_id
        self.ratio = ratio
        self.owns_key = owns_key
        self.is_candidate_source = is_candidate_source
        self.uses_candidates = uses_candidates
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.topk = config.index_topk
        self.candidate_topk_blocks = config.candidate_topk_blocks
        self.candidate_block_size = config.candidate_block_size
        self.tp, _ = get_tp_world_rank('attn')
        if self.n_heads % self.tp:
            raise ValueError('V4.1 index heads must divide attention TP size.')
        self.local_heads = self.n_heads // self.tp
        quant = getattr(config, 'quantization_config', None)
        self.wq_b = build_colwise_linear(config.q_lora_rank, self.n_heads * self.head_dim,
                                          False, dtype=dtype, device=device, is_tp=True,
                                          quant_config=quant,
                                          prefix=f'layers.{layer_id}.attn.indexer.wq_b')
        self.weights_proj = build_colwise_linear(config.hidden_size, self.n_heads,
                                                  False, dtype=dtype, device=device, is_tp=True)
        if owns_key:
            self.wk = build_colwise_linear(config.head_dim, self.head_dim,
                                            False, dtype=dtype, device=device)
            self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps, device=device)
            self.key_cache = PagedV41Cache(f'v41_index_key_r{ratio}', ratio,
                                            self.head_dim, dtype)

    def write_key(self, latent: torch.Tensor, group_positions: torch.Tensor,
                  seq_ids: torch.Tensor, block_offsets: torch.Tensor, block_size: int,
                  cache_view, cos: torch.Tensor, sin: torch.Tensor):
        if not self.owns_key:
            raise RuntimeError('This indexer does not own an index-key projection.')
        key = self.k_norm(self.wk(latent))
        key = apply_v41_rotary(key, cos, sin, self.rope_head_dim)
        self.key_cache.write(cache_view, key, group_positions, seq_ids,
                             block_offsets, block_size)

    def forward(self, x: torch.Tensor, qr: torch.Tensor, positions: torch.Tensor,
                seq_ids: torch.Tensor, key_cache: PagedV41Cache, cache_view,
                block_offsets: torch.Tensor, block_size: int,
                cos: torch.Tensor, sin: torch.Tensor,
                candidate_mask: torch.Tensor | None = None):
        """Return (selected compressed group IDs, new candidate mask)."""
        visible = (positions + 1) // self.ratio
        max_groups = int(visible.max()) if visible.numel() else 0
        if max_groups == 0:
            empty = torch.empty((x.size(0), 0), dtype=torch.int32, device=x.device)
            return empty, None
        groups = torch.arange(max_groups, device=x.device, dtype=torch.long)
        group_positions = groups[None, :].expand(x.size(0), -1) * self.ratio
        group_seq_ids = seq_ids[:, None].expand_as(group_positions)
        keys = key_cache.read(cache_view, group_positions, group_seq_ids,
                              block_offsets, block_size)
        query = self.wq_b(qr).unflatten(-1, (self.local_heads, self.head_dim))
        query = apply_v41_rotary(query, cos, sin, self.rope_head_dim)
        weights = self.weights_proj(x)
        scale = self.head_dim**-0.5 * self.n_heads**-0.5
        scores = score_index_keys(query[:, None], keys, weights[:, None], scale)[:, 0]
        if self.tp > 1:
            all_reduce(scores, group='attn')
        new_candidates = None
        if self.is_candidate_source:
            new_candidates = select_candidate_blocks(scores, visible,
                                                      self.candidate_topk_blocks,
                                                      self.candidate_block_size)
        elif self.uses_candidates:
            if candidate_mask is None:
                raise RuntimeError('V4.1 candidate source has not published its mask.')
            if candidate_mask.shape != scores.shape:
                raise ValueError('V4.1 candidate mask has stale query geometry.')
        selected = select_sparse_positions(scores, visible, self.topk,
                                           candidates=candidate_mask if self.uses_candidates else None)
        return selected, new_candidates
