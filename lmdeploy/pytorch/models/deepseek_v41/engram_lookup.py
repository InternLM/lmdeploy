# Copyright (c) 2023 DeepSeek. MIT License; adapted from
# DeepSeek-V4.1-Flash-1017/inference/model.py (Engram).
"""Sharded Engram table lookup and residual-stream gating."""

import os

import torch
import torch.nn.functional as F
from torch import nn

from lmdeploy.pytorch.distributed import all_reduce, get_tp_world_rank
from lmdeploy.pytorch.nn.linear import build_colwise_linear
from lmdeploy.pytorch.weight_loader.safetensors_rows import iter_tensor_rows


class ParallelEngramEmbedding(nn.Module):
    """Row-sharded FP8 table with one E8M0 scale per 32 values."""

    def __init__(self, num_embeddings: int, dim: int, device=None,
                 weight_dtype=torch.float8_e4m3fn, scale_dtype=torch.float8_e8m0fnu):
        super().__init__()
        if dim % 32:
            raise ValueError('Engram head dimension must be divisible by 32.')
        self.tp, self.rank = get_tp_world_rank('attn')
        self.num_embeddings = num_embeddings
        self.part_num_embeddings = (num_embeddings + self.tp - 1) // self.tp
        self.vocab_start_idx = self.rank * self.part_num_embeddings
        self.vocab_end_idx = self.vocab_start_idx + self.part_num_embeddings
        shape = (self.part_num_embeddings, dim)
        self.weight = nn.Parameter(torch.empty(shape, dtype=weight_dtype, device=device), requires_grad=False)
        self.scale = nn.Parameter(torch.empty(shape[0], dim // 32, dtype=scale_dtype, device=device),
                                  requires_grad=False)
        self.weight.weight_loader = self.load_table_shard
        self.scale.weight_loader = self.load_table_shard

    def load_table_shard(self, param: nn.Parameter, checkpoint: torch.Tensor):
        """Accept either a full table or an already sliced local row shard."""
        if checkpoint.size(0) == self.num_embeddings:
            checkpoint = checkpoint[self.vocab_start_idx:self.vocab_end_idx]
        elif checkpoint.size(0) != self.part_num_embeddings:
            raise ValueError('Engram table row count does not match full or local shard.')
        rows = checkpoint.size(0)
        if rows:
            param.data[:rows].copy_(checkpoint.to(device=param.device, dtype=param.dtype))
        if rows < param.size(0):
            param.data[rows:].zero_()

    @torch.no_grad()
    def load_table_from_safetensors(self, weight_file: str, weight_name: str,
                                    scale_file: str, scale_name: str,
                                    max_chunk_bytes: int = 64 << 20):
        """Stream only this TP rank's table rows into allocated parameters."""
        stop = min(self.vocab_end_idx, self.num_embeddings)
        for file, name, param in ((weight_file, weight_name, self.weight),
                                  (scale_file, scale_name, self.scale)):
            copied = 0
            for row_start, rows in iter_tensor_rows(file, name, self.vocab_start_idx, stop,
                                                    max_chunk_bytes=max_chunk_bytes):
                local_start = row_start - self.vocab_start_idx
                local_end = local_start + rows.size(0)
                if rows.shape[1:] != param.shape[1:]:
                    raise ValueError(f'Engram {name} columns do not match the parameter.')
                param.data[local_start:local_end].copy_(rows.to(device=param.device, dtype=param.dtype))
                copied += rows.size(0)
            if copied != stop - self.vocab_start_idx:
                raise RuntimeError(f'Incomplete Engram table load: {name}.')
            if copied < param.size(0):
                param.data[copied:].zero_()

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        mask = (indices < self.vocab_start_idx) | (indices >= self.vocab_end_idx)
        local = (indices - self.vocab_start_idx).masked_fill(mask, 0)
        values = F.embedding(local, self.weight).float().unflatten(-1, (-1, 32))
        scales = F.embedding(local, self.scale).float().unsqueeze(-1)
        values = (values * scales).flatten(-2).to(torch.bfloat16)
        values.masked_fill_(mask.unsqueeze(-1), 0)
        if self.tp > 1:
            all_reduce(values, group='attn')
        return values


class Engram(nn.Module):
    """Gate hashed n-gram values into each hyper-connection copy."""

    def __init__(self, config, layer_id: int, layout, dtype=torch.bfloat16, device=None,
                 quant_config=None, table_weight_dtype=torch.float8_e4m3fn,
                 table_scale_dtype=torch.float8_e8m0fnu):
        super().__init__()
        layer_index = layout.layer_ids.index(layer_id)
        self.dim = config.hidden_size
        self.hc_mult = config.hc_mult
        self.eps = config.rms_norm_eps
        self.clamp_value = 1e-6
        self.embed = ParallelEngramEmbedding(layout.num_embeddings[layer_index], layout.head_dim,
                                             device=device, weight_dtype=table_weight_dtype,
                                             scale_dtype=table_scale_dtype)
        columns = (layout.max_ngram_size - 1) * layout.n_heads
        self.wkv = build_colwise_linear(columns * layout.head_dim,
                                         self.dim * (self.hc_mult + 1), False,
                                         dtype=dtype, device=device, quant_config=quant_config,
                                         prefix=f'layers.{layer_id}.engram.wkv')
        self.q_weight = nn.Parameter(torch.ones(self.hc_mult, self.dim, dtype=dtype, device=device))
        self.k_weight = nn.Parameter(torch.ones(self.hc_mult, self.dim, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor, hash_ids: torch.Tensor,
                token_mask: torch.Tensor | None = None) -> torch.Tensor:
        if x.shape[:-2] != hash_ids.shape[:-1] or x.size(-2) != self.hc_mult or x.size(-1) != self.dim:
            raise ValueError('Engram hidden states and hash IDs have incompatible shapes.')
        kv = self.wkv(self.embed(hash_ids).flatten(-2).to(x.dtype))
        key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.dim))
        weight = self.q_weight.float() * self.k_weight.float()
        h = x.float()
        rstd = torch.rsqrt(h.square().mean(-1) + self.eps) * torch.rsqrt(key.square().mean(-1) + self.eps)
        dot = (h * weight * key).sum(-1) * rstd * self.dim**-0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
        if token_mask is not None:
            gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)


def stream_engram_tables(model: nn.Module, model_path: str, weight_map: dict[str, str]) -> set[str]:
    """Load only local rows of every Engram table before shard iteration."""
    loaded = set()
    for module_name, module in model.named_modules():
        if not isinstance(module, ParallelEngramEmbedding):
            continue
        weight_name = f'{module_name}.weight'
        scale_name = f'{module_name}.scale'
        if weight_name not in weight_map or scale_name not in weight_map:
            raise KeyError(f'Missing Engram table tensors for {module_name}.')
        module.load_table_from_safetensors(
            os.path.join(model_path, weight_map[weight_name]), weight_name,
            os.path.join(model_path, weight_map[scale_name]), scale_name)
        loaded.update((weight_name, scale_name))
    return loaded
