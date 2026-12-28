# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 position-learning enhancement, adapted from vLLM's Qwen4 PLE."""

import math
import re
from functools import cache
from itertools import accumulate
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from ..qwen4_prefill import qwen4_prefill_tokens
from .qwen4_hc import GroupedGemmaRMSNorm

if TYPE_CHECKING:
    from ..config import StateCacheSpec
    from ..model_inputs import StepContext


PLE_TOKEN_STATE = 'qwen4_ple_tokens'
PLE_CONV_STATE = 'qwen4_ple_conv'
_TABLE_WEIGHT = 'ple_embedding.ngram_embedding.weight'
_TABLE_SHARD = re.compile(r'ple_embedding\.ngram_embedding\.shard_([0-9]+)\.weight')
_UNQUANTIZED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@cache
def _cached_arange(start: int, end: int, device: torch.device) -> torch.Tensor:
    return torch.arange(start, end, device=device)


@cache
def _get_ple_side_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


@cache
def _get_ple_side_stream2(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


def warm_ple_graph_streams(device: torch.device) -> None:
    if device.type == 'cuda':
        _get_ple_side_stream(device)
        _get_ple_side_stream2(device)


def ple_layer_indices(config) -> list[int]:
    """Translate the checkpoint's one-based PLE layer numbers."""
    indices = sorted({layer_id - 1 for layer_id in (config.ple_layer_ids or ())})
    if any(index < 0 or index >= config.num_hidden_layers for index in indices):
        raise ValueError('Qwen4 PLE layer IDs must refer to existing decoder layers.')
    return indices


def _conv_history_size(config) -> int:
    """Return the number of past tokens spanned by the dilated PLE
    convolution."""
    return (config.ple_conv_kernel_size - 1) * config.ngram_size


def ple_state_cache_specs(config, dtype: torch.dtype) -> list['StateCacheSpec']:
    """Declare history attached to each request or compact checkpoint."""
    from ..config import StateCacheSpec

    layer_ids = ple_layer_indices(config)
    if not layer_ids:
        return []
    return [
        StateCacheSpec(PLE_TOKEN_STATE, (config.ngram_size - 1, ), torch.int64, layer_ids=layer_ids),
        StateCacheSpec(PLE_CONV_STATE, (_conv_history_size(config), config.hc_count * config.hidden_size),
                       dtype, layer_ids=layer_ids),
    ]


def _is_prime(value: int) -> bool:
    """Deterministic Miller–Rabin test for 64-bit integers."""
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
    # Each PLE layer gets disjoint consecutive primes starting at the configured base.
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
    """Gather hashed rows from the sharded checkpoint table in its storage
    dtype."""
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
        self.register_buffer('layer_multipliers',
                             torch.tensor(_hash_multipliers(config, dense_layer_idx), dtype=torch.long, device=device))
        self.register_buffer('ngram_heads_offsets', torch.tensor(offsets[:-1], dtype=torch.long, device=device))
        self.register_buffer('ngram_heads_vocab_sizes', torch.tensor(sizes, dtype=torch.long, device=device))

        head_dim = self.embed_dim // num_heads
        num_rows = ((offsets[-1] + divisor - 1) // divisor) * divisor
        self.ngram_embedding = nn.Module()
        # Allocate directly. nn.Embedding would also initialize every row, including FP8 storage.
        self.ngram_embedding.weight = nn.Parameter(torch.empty(num_rows, head_dim, dtype=dtype, device=device),
                                                   requires_grad=False)
        if dtype == torch.float8_e4m3fn:
            self.ngram_embedding.register_buffer('weight_scale', torch.empty(1, dtype=torch.float32, device=device))

    def hash_ids(self, input_ids: torch.Tensor, previous_ids: torch.Tensor) -> torch.Tensor:
        """Hash newest-first lookback, with EOS ending each token's segment."""
        across_eos = previous_ids.eq(self.eos_token_id).cumsum(dim=-1) > 0
        previous_ids = previous_ids.masked_fill(across_eos, self.eos_token_id)
        token_grams = torch.cat((input_ids[:, None], previous_ids), dim=-1)
        weighted_ids = token_grams * self.layer_multipliers
        mixed = weighted_ids[:, 0]
        row_ids = []
        for index in range(self.ngram_size - 1):
            mixed = mixed.bitwise_xor(weighted_ids[:, index + 1])
            start = index * self.heads_per_ngram
            end = start + self.heads_per_ngram
            row_ids.append(mixed[:, None].remainder(self.ngram_heads_vocab_sizes[start:end])
                           + self.ngram_heads_offsets[start:end])
        return torch.cat(row_ids, dim=-1)

    def forward(self, input_ids: torch.Tensor, previous_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Hash the current token and its history, then gather and scale the
        selected rows."""
        if input_ids.is_cuda and torch.version.cuda is not None and not torch.is_grad_enabled():
            from ..kernels.cuda.qwen4_ple import try_ple_ngram_embed

            scale = getattr(self.ngram_embedding, 'weight_scale', None)
            fused = try_ple_ngram_embed(
                input_ids,
                previous_ids,
                self.layer_multipliers,
                self.ngram_heads_offsets,
                self.ngram_heads_vocab_sizes,
                self.ngram_embedding.weight,
                scale,
                self.eos_token_id,
                self.heads_per_ngram,
                dtype,
            )
            if fused is not None:
                return fused
        row_ids = self.hash_ids(input_ids, previous_ids).flatten()
        weight = self.ngram_embedding.weight
        if weight.dtype == torch.float8_e4m3fn:
            # Gather the stored bytes and convert only the selected rows. Some
            # PyTorch backends do not implement index_select for float8.
            rows = weight.view(torch.uint8).index_select(0, row_ids).view(weight.dtype).to(dtype)
            rows = rows * self.ngram_embedding.weight_scale.to(dtype)
        else:
            rows = weight.index_select(0, row_ids).to(dtype)
        return rows.reshape(input_ids.numel(), self.embed_dim)


class _PLEBatch:
    """Packed positions and scheduler-owned input and output state IDs."""

    def __init__(self, context: 'StepContext', input_ids: torch.Tensor):
        self.starts = context.q_start_loc.long()
        self.lengths = context.q_seqlens.long()
        self.num_tokens = input_ids.numel()
        self.rows = torch.arange(self.lengths.numel(), device=input_ids.device)
        if context.is_decoding and self.num_tokens == self.lengths.numel():
            # Lightweight single-token decode metadata: avoid searchsorted.
            self.token_rows = self.rows
            self.token_positions = torch.zeros_like(self.rows)
            self.valid_tokens = self.lengths > 0
        else:
            indices = torch.arange(self.num_tokens, device=input_ids.device)
            self.token_rows = torch.searchsorted(self.starts, indices, right=True) - 1
            self.token_positions = indices - self.starts[self.token_rows]
            self.valid_tokens = self.token_positions < self.lengths[self.token_rows]

        state_meta = context.ssm_state_meta
        if state_meta is None:
            if context.state_offsets is None:
                raise ValueError('Qwen4 PLE requires scheduler state slots.')
            self.input_states = self.output_states = context.state_offsets
        else:
            if state_meta.runtime_is_auxiliary or state_meta.output_state_ids.shape[1] != 1:
                raise ValueError('Qwen4 PLE requires native autoregressive state slots.')
            self.input_states = state_meta.input_state_ids
            self.output_states = state_meta.output_state_ids[:, 0]
        self.has_history = (self.input_states > 0) & (context.kv_seqlens > self.lengths)
        self.prefill = context.ssm_prefill_meta
        self.decode_offsets = None
        if input_ids.is_cuda and context.is_decoding:
            self.decode_offsets = torch.zeros_like(self.input_states)

    def with_history(self, current: torch.Tensor, cache: torch.Tensor, padding: int) -> torch.Tensor:
        """Append each request's input-slot window to the packed token rows.

        The history suffix is flattened in request order. Fresh and dummy requests receive the caller's padding value in
        place of a saved window.
        """
        if self.decode_offsets is not None:
            from ..backends.cuda.gated_delta_rule import _state_select

            # Compact dummy rows have ID -1 and must not load a state row.
            history = _state_select(cache.unsqueeze(1), self.input_states, self.decode_offsets)
        else:
            history = cache.index_select(0, self.input_states.clamp_min(0))
        mask_shape = (self.rows.numel(), ) + (1, ) * (history.ndim - 1)
        history.masked_fill_(~self.has_history.view(mask_shape), padding)
        return torch.cat((current, history.flatten(0, 1)), dim=0)

    def indices(self, rows: torch.Tensor, positions: torch.Tensor, width: int) -> torch.Tensor:
        """Resolve positions relative to this query into packed tokens or its
        prior window."""
        return torch.where(positions >= 0, self.starts[rows] + positions,
                           self.num_tokens + rows * width + positions + width)

    def save(self, source: torch.Tensor, cache: torch.Tensor) -> None:
        """Save each history window at its request's output boundary.

        A prefill may also publish a window at its interior checkpoint offset. Valid writes use positive slot IDs.
        """
        width = cache.shape[1]
        lags = _cached_arange(-width, 0, source.device)

        def write(destinations, boundaries):
            valid = (destinations > 0) & (boundaries > 0) & (self.input_states >= 0)
            windows = source[self.indices(self.rows[:, None], boundaries[:, None] + lags, width)]
            if cache.is_cuda:
                from ..backends.cuda.gated_delta_rule import _state_scatter

                # Use the existing masked writer for strided state pools, including graph padding.
                ids = destinations.masked_fill(~valid, -1)
                _state_scatter(cache.unsqueeze(1), ids, torch.zeros_like(ids), windows)
            else:
                cache.index_copy_(0, destinations[valid], windows[valid])

        write(self.output_states, self.lengths)
        prefill = self.prefill
        if prefill is not None and prefill.needs_interior_checkpoint and prefill.checkpoint_ids is not None:
            ids = prefill.checkpoint_ids
            offset = prefill.checkpoint_offsets
            valid = (ids != self.output_states) & (ids != self.input_states) & (offset <= self.lengths)
            write(ids.masked_fill(~valid, -1), offset.clamp_min(0).minimum(self.lengths))


class _PLEFastRMSNorm(GroupedGemmaRMSNorm):
    """Fused GroupedGemmaRMSNorm for Qwen4 PLE key and query projections."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and torch.version.cuda is not None and not torch.is_grad_enabled():
            from ..kernels.cuda.qwen4_ple import try_ple_grouped_gemma_rmsnorm

            result = try_ple_grouped_gemma_rmsnorm(hidden_states, self.weight, self.hidden_size, self.eps)
            if result is not None:
                return result
        return super().forward(hidden_states)


class _PLEConvRMSNorm(GroupedGemmaRMSNorm):
    """Use the Hopper PLE reduction order for convolution inputs."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and torch.version.cuda is not None:
            from ..kernels.cuda.qwen4_ple import try_ple_conv_rmsnorm

            result = try_ple_conv_rmsnorm(hidden_states, self.weight, self.hidden_size, self.eps)
            if result is not None:
                return result
        return super().forward(hidden_states)


class Qwen4PLE(nn.Module):
    """Add gated N-gram features and their causal depthwise convolution."""

    def __init__(self, config, layer_idx: int, dtype: torch.dtype, device=None, *,
                 embedding_dtype: torch.dtype | None = None):
        super().__init__()
        self.layer_idx = layer_idx
        if config.ple_conv_kernel_size < 2:
            raise ValueError('Qwen4 PLE requires a convolution kernel of width two or greater.')
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.dilation = config.ngram_size
        self.conv_history_size = _conv_history_size(config)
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
        self.key_proj = nn.Linear(config.ple_embed_dim, hyper_size, bias=False, dtype=dtype, device=device)
        self.value_proj = nn.Linear(config.ple_embed_dim, self.hidden_size, bias=False, dtype=dtype, device=device)
        norm_args = (self.hidden_size, self.hc_count, config.rms_norm_eps, dtype, device)
        self.norm_key = _PLEFastRMSNorm(*norm_args)
        self.norm_query = _PLEFastRMSNorm(*norm_args)
        self.norm_conv = _PLEConvRMSNorm(*norm_args)
        self.conv1d = nn.Conv1d(hyper_size, hyper_size, config.ple_conv_kernel_size, dilation=self.dilation,
                                groups=hyper_size, bias=False, dtype=dtype, device=device)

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
        required = (set(dict(self.named_parameters())) | set(dict(self.named_buffers()))) - {_TABLE_WEIGHT}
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
        warm_ple_graph_streams(self.key_proj.weight.device)

    def _gate(self, hidden_states: torch.Tensor, embeddings: torch.Tensor, *,
              query: torch.Tensor | None = None, side_stream: torch.cuda.Stream | None = None) -> torch.Tensor:
        if side_stream is not None:
            main_stream = torch.cuda.current_stream(hidden_states.device)
            start_ev = torch.cuda.Event()
            start_ev.record(main_stream)
            side_stream.wait_event(start_ev)
            embeddings.record_stream(side_stream)
            with torch.cuda.stream(side_stream):
                value = self.value_proj(embeddings)
            value.record_stream(main_stream)
            done_ev = torch.cuda.Event()
            done_ev.record(side_stream)
            key = self.norm_key(self.key_proj(embeddings))
            if query is None:
                query = self.norm_query(hidden_states)
            main_stream.wait_event(done_ev)
        else:
            key = self.norm_key(self.key_proj(embeddings))
            if query is None:
                query = self.norm_query(hidden_states)
            value = self.value_proj(embeddings)

        if hidden_states.is_cuda and torch.version.cuda is not None and not torch.is_grad_enabled():
            from ..kernels.cuda.qwen4_ple import try_ple_gate_dot_scale

            fused = try_ple_gate_dot_scale(key, query, value, self.hidden_size, self.hc_count)
            if fused is not None:
                return fused
        products = (key * query).unflatten(-1, (self.hc_count, self.hidden_size))
        dot = products.sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = torch.sigmoid(dot.sign() * dot.abs().clamp_min(1e-6).sqrt())
        return (gate * value.unsqueeze(-2)).flatten(-2)

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor, context: 'StepContext') -> torch.Tensor:
        """Add the PLE update to ``[..., hc_count * hidden_size]`` activations.

        Each row consumes one token ID. The request state supplies ``ngram_size - 1`` past IDs and
        ``(kernel_size - 1) * ngram_size`` normalized gated rows for the dilated convolution. The convolution
        accumulates in FP32 and casts to the activation dtype before SiLU. Publish the updated lookback windows
        through the scheduler's state slots and return the original shape.
        """
        input_ids = input_ids.reshape(-1).long()
        channels = self.hidden_size * self.hc_count
        if hidden_states.shape[-1] != channels:
            raise ValueError(f'Qwen4 PLE expects {channels} residual channels, got {hidden_states.shape[-1]}.')
        hidden = hidden_states.reshape(-1, channels)
        if input_ids.numel() != hidden.shape[0]:
            raise ValueError('Qwen4 PLE requires one input ID for every hidden-state row.')
        if input_ids.numel() == 0:
            return hidden_states
        if context.named_state_caches is None:
            raise ValueError('Qwen4 PLE requires named request state caches.')
        token_cache = context.named_state_caches.layer(PLE_TOKEN_STATE, self.layer_idx)
        conv_cache = context.named_state_caches.layer(PLE_CONV_STATE, self.layer_idx)

        batch = getattr(context, '_qwen4_ple_batch', None)
        if batch is None or batch.num_tokens != input_ids.numel():
            batch = _PLEBatch(context, input_ids)
            context._qwen4_ple_batch = batch

        capturing = hidden.is_cuda and torch.cuda.is_current_stream_capturing()
        side_stream = _get_ple_side_stream(hidden.device) if capturing else None
        side_stream2 = _get_ple_side_stream2(hidden.device) if capturing else None
        main_stream = torch.cuda.current_stream(hidden.device) if capturing else None
        query = None
        query_ev = None
        if capturing:
            start_ev = torch.cuda.Event()
            start_ev.record(main_stream)
            side_stream.wait_event(start_ev)
            hidden.record_stream(side_stream)
            with torch.cuda.stream(side_stream):
                query = self.norm_query(hidden)
            query.record_stream(main_stream)
            query_ev = torch.cuda.Event()
            query_ev.record(side_stream)

        is_single_decode = (batch.prefill is None and input_ids.numel() == batch.lengths.numel()
                            and self.dilation == 3 and hidden.is_cuda and torch.version.cuda is not None
                            and not torch.is_grad_enabled())
        past_ids = None
        token_saved = False
        token_save_ev = None
        if is_single_decode:
            from ..kernels.cuda.qwen4_ple import ple_decode_token_save, try_ple_decode_token_read

            past_ids = try_ple_decode_token_read(
                input_ids, token_cache, batch.input_states, batch.has_history, self.ple_embedding.eos_token_id)
            if past_ids is not None:
                if capturing:
                    save_start_ev = torch.cuda.Event()
                    save_start_ev.record(main_stream)
                    side_stream2.wait_event(save_start_ev)
                    input_ids.record_stream(side_stream2)
                    past_ids.record_stream(side_stream2)
                    with torch.cuda.stream(side_stream2):
                        ple_decode_token_save(
                            input_ids, past_ids, token_cache, batch.output_states, batch.lengths, batch.input_states)
                    token_save_ev = torch.cuda.Event()
                    token_save_ev.record(side_stream2)
                else:
                    ple_decode_token_save(
                        input_ids, past_ids, token_cache, batch.output_states, batch.lengths, batch.input_states)
                token_saved = True

        if past_ids is None:
            token_width = self.dilation - 1
            token_source = batch.with_history(input_ids, token_cache, self.ple_embedding.eos_token_id)
            lags = _cached_arange(1, self.dilation, input_ids.device)
            past_ids = token_source[batch.indices(batch.token_rows[:, None], batch.token_positions[:, None] - lags,
                                                  token_width)]

        embeddings = self.ple_embedding(input_ids, past_ids, hidden.dtype)
        if query_ev is not None:
            main_stream.wait_event(query_ev)
        gated_value = self._gate(hidden, embeddings, query=query, side_stream=side_stream)
        conv_input = self.norm_conv(gated_value)

        output = None
        conv_saved = False
        if (hidden.is_cuda and torch.version.cuda is not None and self.dilation == 3 and batch.prefill is not None
                and not batch.prefill.has_active_checkpoints and batch.lengths.numel() == 1 and not context.is_dummy
                and input_ids.numel() == context.max_q_seqlen):
            from ..kernels.cuda.qwen4_ple import try_ple_prefill_conv_residual

            output = try_ple_prefill_conv_residual(conv_input, hidden, gated_value, self.conv1d.weight[:, 0],
                                                  conv_cache, batch.input_states, batch.has_history)
        elif is_single_decode:
            from ..kernels.cuda.qwen4_ple import ple_decode_conv_save, try_ple_decode_conv_residual

            decode_conv = try_ple_decode_conv_residual(
                conv_input, hidden, gated_value, self.conv1d.weight[:, 0], conv_cache,
                batch.input_states, batch.has_history, batch.lengths)
            if decode_conv is not None:
                output, hist_stage = decode_conv
                ple_decode_conv_save(
                    conv_input, hist_stage, conv_cache, batch.output_states, batch.lengths, batch.input_states)
                conv_saved = True

        if output is None:
            conv_source = batch.with_history(conv_input, conv_cache, 0)
            # State contains the normalized gated rows preceding this query, oldest first.
            conv = torch.zeros_like(conv_input, dtype=torch.float32)
            weights = self.conv1d.weight[:, 0].float().unbind(-1)
            for tap, weight in enumerate(weights[:-1]):
                delay = self.conv_history_size - tap * self.dilation
                indices = batch.indices(batch.token_rows, batch.token_positions - delay, self.conv_history_size)
                conv.addcmul_(conv_source.index_select(0, indices), weight)
            conv.addcmul_(conv_input, weights[-1])
            output = hidden + (gated_value + F.silu(conv.to(hidden.dtype)))
            output = torch.where(batch.valid_tokens[:, None], output, hidden)
        elif not conv_saved:
            # A complete single packed row supplies all nine final history positions.
            conv_source = conv_input

        if not token_saved:
            batch.save(token_source, token_cache)
        if not conv_saved:
            batch.save(conv_source, conv_cache)
        if token_save_ev is not None:
            main_stream.wait_event(token_save_ev)
        return output.reshape_as(hidden_states)
