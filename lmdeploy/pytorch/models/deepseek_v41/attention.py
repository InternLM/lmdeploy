# Copyright (c) 2023 DeepSeek. MIT License; adapted from
# DeepSeek-V4.1-Flash-1017/inference/model.py (Attention).
"""Causal V4.1 shared compressed attention reference for LMDeploy paged KV."""

from dataclasses import dataclass, field

import torch
from torch import nn

from lmdeploy.pytorch.distributed import get_tp_world_rank
from lmdeploy.pytorch.nn.linear import build_colwise_linear, build_o_proj

from .compression import CompressedGroupState, RMSNorm, V41Compressor
from .indexing import V41Indexer
from .paged_cache import PagedV41Cache
from .rotary import apply_v41_rotary
from .sparse_attention import sparse_attention


@dataclass
class V41AttentionRuntime:
    """Per-forward cache source registry; layers publish before consumers
    read."""

    kv_sources: dict[int, PagedV41Cache] = field(default_factory=dict)
    key_sources: dict[int, PagedV41Cache] = field(default_factory=dict)
    selected: torch.Tensor | None = None
    candidate_mask: torch.Tensor | None = None


class V41Attention(nn.Module):
    """Raw window plus indexed, shared ratio-one/two KV, including the sink."""

    def __init__(self, config, topology, layer_id: int,
                 dtype=torch.bfloat16, device=None):
        super().__init__()
        self.topology = topology
        self.layer_id = layer_id
        self.ratio = topology.compress_ratio
        self.window_size = config.sliding_window
        self.head_dim = config.head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.groups = config.o_groups
        self.o_rank = config.o_lora_rank
        self.tp, self.rank = get_tp_world_rank('attn')
        if config.num_attention_heads % self.tp or self.groups % self.tp:
            raise ValueError('V4.1 query heads and output groups must divide attention TP.')
        self.local_heads = config.num_attention_heads // self.tp
        self.local_groups = self.groups // self.tp
        self.softmax_scale = self.head_dim**-0.5
        quant = getattr(config, 'quantization_config', None)
        self.attn_sink = nn.Parameter(torch.empty(self.local_heads, dtype=torch.float32, device=device),
                                      requires_grad=False)
        self.attn_sink.weight_loader = self._load_sink
        self.wq_a = build_colwise_linear(config.hidden_size, config.q_lora_rank,
                                          False, dtype=dtype, device=device, is_tp=False,
                                          quant_config=quant)
        self.q_norm = RMSNorm(config.q_lora_rank, config.rms_norm_eps, device=device)
        self.wq_b = build_colwise_linear(config.q_lora_rank,
                                          config.num_attention_heads * self.head_dim,
                                          False, dtype=dtype, device=device, is_tp=True,
                                          quant_config=quant)
        self.wkv = build_colwise_linear(config.hidden_size, self.head_dim,
                                         False, dtype=dtype, device=device, is_tp=False,
                                         quant_config=quant)
        self.kv_norm = RMSNorm(self.head_dim, config.rms_norm_eps, device=device)
        projection_width = config.num_attention_heads * self.head_dim // self.groups
        self.wo_a = nn.Parameter(torch.empty(self.local_groups, projection_width,
                                             self.o_rank, dtype=dtype, device=device),
                                 requires_grad=False)
        self.wo_b = build_o_proj(self.groups * self.o_rank, config.hidden_size,
                                  False, dtype=dtype, device=device, is_tp=True,
                                  quant_config=quant)
        self.window_cache = PagedV41Cache('v41_window', 1, self.head_dim, dtype)
        if topology.owns_kv:
            self.compressor = V41Compressor(config.hidden_size, self.head_dim,
                                             self.ratio, config.rms_norm_eps,
                                             dtype=dtype, device=device)
            self.compressed_cache = PagedV41Cache(f'v41_compressed_r{self.ratio}',
                                                   self.ratio, self.head_dim, dtype)
        else:
            self.compressor = None
            self.compressed_cache = None
        if topology.owns_index:
            self.indexer = V41Indexer(config, layer_id, self.ratio,
                                       owns_key=topology.owns_kv,
                                       is_candidate_source=topology.candidate_source == layer_id,
                                       uses_candidates=(topology.candidate_source is not None
                                                        and topology.candidate_source < layer_id),
                                       dtype=dtype, device=device)
        else:
            self.indexer = None

    def _load_sink(self, param, weight):
        if weight.numel() != self.tp * self.local_heads:
            raise ValueError('V4.1 attention sink checkpoint has wrong head count.')
        param.data.copy_(weight.chunk(self.tp)[self.rank])

    def forward(self, x: torch.Tensor, positions: torch.Tensor, seq_ids: torch.Tensor,
                state_ids: torch.Tensor, cache_view, block_offsets: torch.Tensor,
                block_size: int, runtime: V41AttentionRuntime,
                cos: torch.Tensor, sin: torch.Tensor,
                group_cos: torch.Tensor | None = None,
                group_sin: torch.Tensor | None = None,
                partial_state: CompressedGroupState | None = None):
        """Process flattened request tokens in request order.

        ``positions`` and ``seq_ids`` are token aligned. Group RoPE inputs
        align with completed compression groups, not all query tokens.
        """
        if x.ndim != 2 or positions.shape != x.shape[:1] or seq_ids.shape != positions.shape:
            raise ValueError('V4.1 attention needs flat, token-aligned inputs.')
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.local_heads, self.head_dim))
        q = apply_v41_rotary(q, cos, sin, self.rope_dim)
        window_key = apply_v41_rotary(self.kv_norm(self.wkv(x)), cos, sin, self.rope_dim)
        self.window_cache.write(cache_view, window_key, positions, seq_ids,
                                block_offsets, block_size)

        if self.compressor is not None:
            latent, emitted = self.compressor(x, positions, state_ids, partial_state)
            runtime.kv_sources[self.layer_id] = self.compressed_cache
            if emitted.numel():
                if group_cos is None or group_sin is None:
                    raise ValueError('Completed V4.1 groups require group RoPE.')
                group_pos = positions[emitted] + 1 - self.ratio
                group_seq = seq_ids[emitted]
                if self.indexer is not None:
                    runtime.key_sources[self.layer_id] = self.indexer.key_cache
                    self.indexer.write_key(latent, group_pos, group_seq, block_offsets,
                                           block_size, cache_view, group_cos, group_sin)
                rotated = apply_v41_rotary(latent, group_cos, group_sin, self.rope_dim)
                self.compressed_cache.write(cache_view, rotated, group_pos, group_seq,
                                             block_offsets, block_size)
            elif self.indexer is not None:
                runtime.key_sources[self.layer_id] = self.indexer.key_cache

        window_offsets = torch.arange(-self.window_size + 1, 1,
                                      device=x.device, dtype=torch.long)
        window_pos = positions[:, None] + window_offsets[None, :]
        window_seq = seq_ids[:, None].expand_as(window_pos)
        window_valid = window_pos >= 0
        window = self.window_cache.read(cache_view, window_pos, window_seq,
                                        block_offsets, block_size)
        if self.ratio:
            if self.indexer is not None:
                key_cache = runtime.key_sources.get(self.topology.kv_source)
                if key_cache is None:
                    raise RuntimeError('V4.1 source index keys were not published.')
                runtime.selected, candidates = self.indexer(
                    x, qr, positions, seq_ids, key_cache, cache_view,
                    block_offsets, block_size, cos, sin, runtime.candidate_mask)
                if candidates is not None:
                    runtime.candidate_mask = candidates
            if runtime.selected is None:
                raise RuntimeError('V4.1 source index positions were not published.')
            selected = runtime.selected.long()
            source = runtime.kv_sources.get(self.topology.kv_source)
            if source is None:
                raise RuntimeError('V4.1 source compressed KV was not published.')
            comp_pos = selected.clamp_min(0) * self.ratio
            comp_seq = seq_ids[:, None].expand_as(comp_pos)
            compressed = source.read(cache_view, comp_pos, comp_seq,
                                     block_offsets, block_size)
            window = torch.cat((window, compressed), dim=1)
            window_valid = torch.cat((window_valid, selected >= 0), dim=1)
        attended = sparse_attention(q, window, window_valid, self.attn_sink,
                                    self.softmax_scale)
        attended = apply_v41_rotary(attended, cos, sin, self.rope_dim, inverse=True)
        grouped = attended.reshape(x.size(0), self.local_groups, -1)
        out = torch.einsum('ngd,gdr->ngr', grouped, self.wo_a).flatten(1)
        return self.wo_b(out)
