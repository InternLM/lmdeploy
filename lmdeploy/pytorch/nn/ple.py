# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend-dispatched Qwen4 position-learning enhancement (PLE) module."""

import re
from itertools import accumulate
from typing import TYPE_CHECKING

import torch
from torch import nn

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.ple import (
    PLE_CONV_STATE,  # noqa: F401
    PLE_TOKEN_STATE,  # noqa: F401
    PLEBuildSpec,
    ple_conv_history_size,
    ple_layer_indices,
    ple_state_cache_specs,  # noqa: F401
)
from lmdeploy.pytorch.models.patch import get_build_model_context

from .gated_residual import GroupedGemmaRMSNorm
from .linear import build_colwise_linear

if TYPE_CHECKING:
    from ..model_inputs import StepContext


_TABLE_WEIGHT = 'ple_embedding.ngram_embedding.weight'
_TABLE_SHARD = re.compile(r'ple_embedding\.ngram_embedding\.shard_([0-9]+)\.weight')
_UNQUANTIZED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _is_prime(value: int) -> bool:
    """Deterministic Miller-Rabin test for 64-bit integers."""
    if value < 2:
        return False
    for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if value % prime == 0:
            return value == prime
    exponent = value - 1
    shifts = 0
    while exponent % 2 == 0:
        exponent //= 2
        shifts += 1
    for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if base % value == 0:
            continue
        witness = pow(base, exponent, value)
        if witness in (1, value - 1):
            continue
        for _ in range(shifts - 1):
            witness = pow(witness, 2, value)
            if witness == value - 1:
                break
        else:
            return False
    return True


def _head_vocab_sizes(base: int, num_heads: int, dense_layer_idx: int) -> list[int]:
    """Compute the disjoint per-head moduli for one PLE layer."""
    primes = []
    candidate = max(2, base)
    while len(primes) < (dense_layer_idx + 1) * num_heads:
        if _is_prime(candidate):
            primes.append(candidate)
        candidate += 1
    return primes[dense_layer_idx * num_heads:]


def _hash_multipliers(config, dense_layer_idx: int) -> list[int]:
    """Derive the per-order integer multipliers used by the checkpoint hash."""
    mask = (1 << 64) - 1
    gamma = 0x9E3779B97F4A7C15
    seed = getattr(config, 'seed', 1234) + 10007 * dense_layer_idx
    half_bound = max(1, ((1 << 63) - 1) // config.vocab_size // 2)
    multipliers = []
    for index in range(config.ngram_size):
        value = (seed + gamma * (index + 2)) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        value ^= value >> 31
        multipliers.append(2 * (value % half_bound) + 1)
    return multipliers


class _NGramEmbedding(nn.Module):
    """Parameter and hash-metadata container for the sharded N-gram table."""

    def __init__(self, config, dense_layer_idx: int, dtype: torch.dtype, device=None):
        super().__init__()
        self.embed_dim = config.ple_embed_dim
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_size = config.ngram_size
        self.eos_token_id = config.eos_token_id
        num_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if self.ngram_size < 2 or self.heads_per_ngram < 1 or self.embed_dim % num_heads:
            raise ValueError('Invalid Qwen4 PLE N-gram embedding geometry.')
        if not isinstance(self.eos_token_id, int) or not 0 <= self.eos_token_id < config.vocab_size:
            raise ValueError('Qwen4 PLE requires a single EOS token within the vocabulary.')
        divisor = config.make_ngram_vocab_size_divisible_by
        if divisor < 1 or config.split_ngram_parts < 1:
            raise ValueError('Qwen4 PLE vocabulary padding and shard count must be positive.')

        sizes = _head_vocab_sizes(config.ngram_vocab_size_base, num_heads, dense_layer_idx)
        offsets = list(accumulate(sizes, initial=0))
        self.register_buffer(
            'layer_multipliers',
            torch.tensor(_hash_multipliers(config, dense_layer_idx), dtype=torch.long, device=device),
        )
        self.register_buffer('ngram_heads_offsets', torch.tensor(offsets[:-1], dtype=torch.long, device=device))
        self.register_buffer('ngram_heads_vocab_sizes', torch.tensor(sizes, dtype=torch.long, device=device))

        head_dim = self.embed_dim // num_heads
        num_rows = ((offsets[-1] + divisor - 1) // divisor) * divisor
        self.ngram_embedding = nn.Module()
        # Allocate directly. nn.Embedding would also initialize every row, including FP8 storage.
        self.ngram_embedding.weight = nn.Parameter(
            torch.empty(num_rows, head_dim, dtype=dtype, device=device),
            requires_grad=False,
        )
        if dtype == torch.float8_e4m3fn:
            self.ngram_embedding.register_buffer('weight_scale', torch.empty(1, dtype=torch.float32, device=device))


class PLE(nn.Module):
    """Add gated N-gram features and their causal depthwise convolution."""

    def __init__(
        self,
        config,
        layer_idx: int,
        dtype: torch.dtype,
        device: torch.device | str | None = None,
        *,
        embedding_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        if config.ple_conv_kernel_size < 2:
            raise ValueError('Qwen4 PLE requires a convolution kernel of width two or greater.')
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.dilation = config.ngram_size
        self.conv_history_size = ple_conv_history_size(config)
        self.num_shards = config.split_ngram_parts
        dense_layer_idx = ple_layer_indices(config).index(layer_idx)
        embedding_dtype = dtype if embedding_dtype is None else embedding_dtype
        if embedding_dtype not in (*_UNQUANTIZED_DTYPES, torch.float8_e4m3fn):
            raise ValueError(f'Unsupported Qwen4 PLE embedding dtype {embedding_dtype}.')
        self.ple_embedding = _NGramEmbedding(config, dense_layer_idx, embedding_dtype, device)
        self._table_rows = self.ple_embedding.ngram_embedding.weight.shape[0]
        self._shard_rows = (self._table_rows + self.num_shards - 1) // self.num_shards
        self._loaded_weights: set[str] = set()
        self._loaded_shards: set[int] = set()

        hyper_size = self.hc_count * self.hidden_size
        self.key_proj = build_colwise_linear(
            config.ple_embed_dim, hyper_size, bias=False, dtype=dtype, device=device, is_tp=False)
        self.value_proj = build_colwise_linear(
            config.ple_embed_dim, self.hidden_size, bias=False, dtype=dtype, device=device, is_tp=False)
        norm_args = (self.hidden_size, self.hc_count, config.rms_norm_eps, dtype, device)
        self.norm_key = GroupedGemmaRMSNorm(*norm_args)
        self.norm_query = GroupedGemmaRMSNorm(*norm_args)
        self.norm_conv = GroupedGemmaRMSNorm(*norm_args)
        self.conv1d = nn.Conv1d(
            hyper_size,
            hyper_size,
            config.ple_conv_kernel_size,
            dilation=self.dilation,
            groups=hyper_size,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.impl = get_backend().build_op(
            PLEBuildSpec(
                hidden_size=self.hidden_size,
                hc_count=self.hc_count,
                ple_embed_dim=config.ple_embed_dim,
                ngram_size=config.ngram_size,
                heads_per_ngram=config.heads_per_ngram,
                ple_conv_kernel_size=config.ple_conv_kernel_size,
                eos_token_id=config.eos_token_id,
                eps=config.rms_norm_eps,
            ),
            enable_deterministic=get_build_model_context().enable_deterministic,
        )

    @torch.no_grad()
    def load_weight(self, name: str, loaded_weight: torch.Tensor) -> None:
        """Load one PLE-relative checkpoint key without materializing a full
        source table."""
        shard = _TABLE_SHARD.fullmatch(name)
        if shard is not None:
            index = int(shard[1])
            if index >= self.num_shards or index in self._loaded_shards:
                raise ValueError(f'Invalid or duplicate Qwen4 PLE embedding shard {name}.')
            start = index * self._shard_rows
            target = self.ple_embedding.ngram_embedding.weight[start:start + self._shard_rows]
            if loaded_weight.dtype != target.dtype:
                raise ValueError(f'Qwen4 PLE shard {name} has {loaded_weight.dtype}, expected {target.dtype}.')
        else:
            if name == _TABLE_WEIGHT or name in self._loaded_weights:
                raise ValueError(f'Unsupported or duplicate Qwen4 PLE weight {name}.')
            weights = dict(self.named_parameters()) | dict(self.named_buffers())
            if name not in weights:
                raise ValueError(f'Unknown Qwen4 PLE weight {name}.')
            target = weights[name]
            supported_dtypes = (torch.long, ) if target.dtype == torch.long else _UNQUANTIZED_DTYPES
            if loaded_weight.dtype not in supported_dtypes:
                raise ValueError(f'Qwen4 PLE weight {name} has unsupported dtype {loaded_weight.dtype}.')
        if target.shape != loaded_weight.shape:
            raise ValueError(f'Qwen4 PLE weight {name} has shape {loaded_weight.shape}, expected {target.shape}.')
        target.copy_(loaded_weight)
        if shard is not None:
            self._loaded_shards.add(index)
        else:
            self._loaded_weights.add(name)

    def validate_weights_loaded(self) -> None:
        """Validate completeness only after the outer loader streams all
        checkpoint files."""
        base_params = {k for k in dict(self.named_parameters()) if '.lora_adapters.' not in k}
        required = (base_params | set(dict(self.named_buffers()))) - {_TABLE_WEIGHT}
        missing = required - self._loaded_weights
        missing_shards = set(range(self.num_shards)) - self._loaded_shards
        if missing or missing_shards:
            raise ValueError(f'Missing Qwen4 PLE weights {sorted(missing)} and shards {sorted(missing_shards)}.')

        sizes = self.ple_embedding.ngram_heads_vocab_sizes.tolist()
        offsets = self.ple_embedding.ngram_heads_offsets.tolist()
        if min(sizes) <= 0 or list(accumulate(sizes, initial=0))[:-1] != offsets or sum(sizes) > self._table_rows:
            raise ValueError('Qwen4 PLE hash metadata does not match its table layout.')
        scale = getattr(self.ple_embedding.ngram_embedding, 'weight_scale', None)
        if scale is not None and not (scale.isfinite() & (scale > 0)).item():
            raise ValueError('Qwen4 FP8 PLE embedding requires a positive finite scale.')

    def process_weights_after_loading(self) -> None:
        """Finish a full update so the next round can reuse its checkpoint
        keys."""
        self.validate_weights_loaded()
        self._loaded_weights.clear()
        self._loaded_shards.clear()
        self.warm_streams(self.key_proj.weight.device)

    def warm_streams(self, device: torch.device | str | None = None) -> None:
        """Warm backend-owned streams ahead of graph capture."""
        target_device = self.key_proj.weight.device if device is None else torch.device(device)
        self.impl.warm_streams(target_device)

    def release_graph_resources(self) -> None:
        """Release transient execution streams (PLE has no packed weights)."""
        self.impl.release_graph_resources()

    def release_resources(self) -> None:
        """Release backend-owned ephemeral resources (e.g., on sleep or
        reset)."""
        self.impl.release_resources()

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        context: 'StepContext',
    ) -> torch.Tensor:
        """Add the PLE update to ``[..., hc_count * hidden_size]``
        activations."""
        ngram = self.ple_embedding
        embedding_scale = getattr(ngram.ngram_embedding, 'weight_scale', None)
        return self.impl.forward(
            hidden_states,
            input_ids,
            context,
            layer_idx=self.layer_idx,
            layer_multipliers=ngram.layer_multipliers,
            ngram_heads_offsets=ngram.ngram_heads_offsets,
            ngram_heads_vocab_sizes=ngram.ngram_heads_vocab_sizes,
            embedding_weight=ngram.ngram_embedding.weight,
            embedding_scale=embedding_scale,
            key_proj_fn=self.key_proj,
            value_proj_fn=self.value_proj,
            norm_key_weight=self.norm_key.weight,
            norm_query_weight=self.norm_query.weight,
            norm_conv_weight=self.norm_conv.weight,
            conv_weight=self.conv1d.weight,
        )
