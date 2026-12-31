# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-PyTorch reference implementation for Qwen4 PLE."""

import math
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from ..ple import PLE_CONV_STATE, PLE_TOKEN_STATE, PLEImpl

if TYPE_CHECKING:
    from ...model_inputs import StepContext


@cache
def _cached_arange(start: int, end: int, device: torch.device) -> torch.Tensor:
    return torch.arange(start, end, device=device)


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
        self.decode_offsets = torch.zeros_like(self.input_states) if context.is_decoding else None

    def with_history(
        self,
        current: torch.Tensor,
        cache: torch.Tensor,
        padding: int,
        *,
        select_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Append each request's input-slot window to the packed token rows.

        The history suffix is flattened in request order. Fresh and dummy requests receive the caller's padding value in
        place of a saved window.
        """
        if select_fn is not None and self.decode_offsets is not None:
            history = select_fn(cache, self.input_states, self.decode_offsets)
        else:
            history = cache.index_select(0, self.input_states.clamp_min(0))
        mask_shape = (self.rows.numel(), ) + (1, ) * (history.ndim - 1)
        history.masked_fill_(~self.has_history.view(mask_shape), padding)
        return torch.cat((current, history.flatten(0, 1)), dim=0)

    def indices(self, rows: torch.Tensor, positions: torch.Tensor, width: int) -> torch.Tensor:
        """Resolve positions relative to this query into packed tokens or its
        prior window."""
        return torch.where(
            positions >= 0,
            self.starts[rows] + positions,
            self.num_tokens + rows * width + positions + width,
        )

    def save(
        self,
        source: torch.Tensor,
        cache: torch.Tensor,
        *,
        scatter_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], None] | None = None,
    ) -> None:
        """Save each history window at its request's output boundary.

        A prefill may also publish a window at its interior checkpoint offset. Valid writes use positive slot IDs.
        """
        width = cache.shape[1]
        lags = _cached_arange(-width, 0, source.device)

        def write(destinations: torch.Tensor, boundaries: torch.Tensor) -> None:
            valid = (destinations > 0) & (boundaries > 0) & (self.input_states >= 0)
            windows = source[self.indices(self.rows[:, None], boundaries[:, None] + lags, width)]
            if scatter_fn is not None:
                scatter_fn(cache, destinations, valid, windows)
            else:
                cache.index_copy_(0, destinations[valid], windows[valid])

        write(self.output_states, self.lengths)
        prefill = self.prefill
        if prefill is not None and prefill.needs_interior_checkpoint and prefill.checkpoint_ids is not None:
            ids = prefill.checkpoint_ids
            offset = prefill.checkpoint_offsets
            valid = (ids != self.output_states) & (ids != self.input_states) & (offset <= self.lengths)
            write(ids.masked_fill(~valid, -1), offset.clamp_min(0).minimum(self.lengths))


class DefaultPLEImpl(PLEImpl):
    """Pure-PyTorch reference implementation for Qwen4 PLE."""

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        ple_embed_dim: int,
        ngram_size: int,
        heads_per_ngram: int,
        ple_conv_kernel_size: int,
        eos_token_id: int,
        eps: float = 1e-6,
    ):
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.ple_embed_dim = ple_embed_dim
        self.ngram_size = ngram_size
        self.heads_per_ngram = heads_per_ngram
        self.ple_conv_kernel_size = ple_conv_kernel_size
        self.eos_token_id = eos_token_id
        self.eps = eps
        self.dilation = ngram_size
        self.conv_history_size = (ple_conv_kernel_size - 1) * ngram_size

    def _get_batch(self, context: 'StepContext', input_ids: torch.Tensor) -> _PLEBatch:
        batch = getattr(context, '_qwen4_ple_batch', None)
        if batch is None or batch.num_tokens != input_ids.numel():
            batch = _PLEBatch(context, input_ids)
            context._qwen4_ple_batch = batch
        return batch

    def _grouped_gemma_rmsnorm(self, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        streams = hidden_states.float().unflatten(-1, (-1, self.hidden_size))
        inverse_rms = torch.rsqrt(streams.square().mean(dim=-1, keepdim=True) + self.eps)
        normalized = (streams * inverse_rms).flatten(-2)
        return (normalized * (1.0 + weight.float())).to(hidden_states.dtype)

    def _norm_key_query(self, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return self._grouped_gemma_rmsnorm(hidden_states, weight)

    def _norm_conv(self, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return self._grouped_gemma_rmsnorm(hidden_states, weight)

    def _hash_ids(
        self,
        input_ids: torch.Tensor,
        previous_ids: torch.Tensor,
        layer_multipliers: torch.Tensor,
        ngram_heads_offsets: torch.Tensor,
        ngram_heads_vocab_sizes: torch.Tensor,
    ) -> torch.Tensor:
        """Hash newest-first lookback, with EOS ending each token's segment."""
        across_eos = previous_ids.eq(self.eos_token_id).cumsum(dim=-1) > 0
        previous_ids = previous_ids.masked_fill(across_eos, self.eos_token_id)
        token_grams = torch.cat((input_ids[:, None], previous_ids), dim=-1)
        weighted_ids = token_grams * layer_multipliers
        mixed = weighted_ids[:, 0]
        row_ids = []
        for index in range(self.ngram_size - 1):
            mixed = mixed.bitwise_xor(weighted_ids[:, index + 1])
            start = index * self.heads_per_ngram
            end = start + self.heads_per_ngram
            row_ids.append(
                mixed[:, None].remainder(ngram_heads_vocab_sizes[start:end]) + ngram_heads_offsets[start:end]
            )
        return torch.cat(row_ids, dim=-1)

    def _ngram_embed(
        self,
        input_ids: torch.Tensor,
        previous_ids: torch.Tensor,
        layer_multipliers: torch.Tensor,
        ngram_heads_offsets: torch.Tensor,
        ngram_heads_vocab_sizes: torch.Tensor,
        embedding_weight: torch.Tensor,
        embedding_scale: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        row_ids = self._hash_ids(
            input_ids,
            previous_ids,
            layer_multipliers,
            ngram_heads_offsets,
            ngram_heads_vocab_sizes,
        ).flatten()
        if embedding_weight.dtype == torch.float8_e4m3fn:
            # Gather the stored bytes and convert only the selected rows. Some
            # PyTorch backends do not implement index_select for float8.
            rows = embedding_weight.view(torch.uint8).index_select(0, row_ids).view(embedding_weight.dtype).to(dtype)
            rows = rows * embedding_scale.to(dtype)
        else:
            rows = embedding_weight.index_select(0, row_ids).to(dtype)
        return rows.reshape(input_ids.numel(), self.ple_embed_dim)

    def _gate_dot_scale(self, key: torch.Tensor, query: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        products = (key * query).unflatten(-1, (self.hc_count, self.hidden_size))
        dot = products.sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = torch.sigmoid(dot.sign() * dot.abs().clamp_min(1e-6).sqrt())
        return (gate * value.unsqueeze(-2)).flatten(-2)

    def _eager_conv_residual(
        self,
        batch: _PLEBatch,
        conv_input: torch.Tensor,
        hidden: torch.Tensor,
        gated_value: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_cache: torch.Tensor,
        *,
        select_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        conv_source = batch.with_history(conv_input, conv_cache, 0, select_fn=select_fn)
        # State contains the normalized gated rows preceding this query, oldest first.
        conv = torch.zeros_like(conv_input, dtype=torch.float32)
        weights = conv_weight[:, 0].float().unbind(-1)
        for tap, weight in enumerate(weights[:-1]):
            delay = self.conv_history_size - tap * self.dilation
            indices = batch.indices(batch.token_rows, batch.token_positions - delay, self.conv_history_size)
            conv.addcmul_(conv_source.index_select(0, indices), weight)
        conv.addcmul_(conv_input, weights[-1])
        output = hidden + (gated_value + F.silu(conv.to(hidden.dtype)))
        output = torch.where(batch.valid_tokens[:, None], output, hidden)
        return output, conv_source

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        context: 'StepContext',
        *,
        layer_idx: int,
        layer_multipliers: torch.Tensor,
        ngram_heads_offsets: torch.Tensor,
        ngram_heads_vocab_sizes: torch.Tensor,
        embedding_weight: torch.Tensor,
        embedding_scale: torch.Tensor | None,
        key_proj_fn: Callable[[torch.Tensor], torch.Tensor],
        value_proj_fn: Callable[[torch.Tensor], torch.Tensor],
        norm_key_weight: torch.Tensor,
        norm_query_weight: torch.Tensor,
        norm_conv_weight: torch.Tensor,
        conv_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Add the PLE update to ``[..., hc_count * hidden_size]``
        activations."""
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
        token_cache = context.named_state_caches.layer(PLE_TOKEN_STATE, layer_idx)
        conv_cache = context.named_state_caches.layer(PLE_CONV_STATE, layer_idx)

        batch = self._get_batch(context, input_ids)
        token_width = self.dilation - 1
        token_source = batch.with_history(input_ids, token_cache, self.eos_token_id)
        lags = _cached_arange(1, self.dilation, input_ids.device)
        past_ids = token_source[batch.indices(
            batch.token_rows[:, None], batch.token_positions[:, None] - lags, token_width)]

        embeddings = self._ngram_embed(
            input_ids,
            past_ids,
            layer_multipliers,
            ngram_heads_offsets,
            ngram_heads_vocab_sizes,
            embedding_weight,
            embedding_scale,
            hidden.dtype,
        )
        key = self._norm_key_query(key_proj_fn(embeddings), norm_key_weight)
        query = self._norm_key_query(hidden, norm_query_weight)
        value = value_proj_fn(embeddings)
        gated_value = self._gate_dot_scale(key, query, value)
        conv_input = self._norm_conv(gated_value, norm_conv_weight)

        output, conv_source = self._eager_conv_residual(
            batch, conv_input, hidden, gated_value, conv_weight, conv_cache)
        batch.save(token_source, token_cache)
        batch.save(conv_source, conv_cache)
        return output.reshape_as(hidden_states)
