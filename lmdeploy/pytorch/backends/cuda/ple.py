# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA/SM90 backend implementation for Qwen4 PLE."""

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from ..default.ple import DefaultPLEImpl, _cached_arange
from ..ple import PLE_CONV_STATE, PLE_TOKEN_STATE

if TYPE_CHECKING:
    from ...model_inputs import StepContext


class CudaPLEImpl(DefaultPLEImpl):
    """CUDA/SM90 accelerated implementation for Qwen4 PLE."""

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
        super().__init__(
            hidden_size=hidden_size,
            hc_count=hc_count,
            ple_embed_dim=ple_embed_dim,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per_ngram,
            ple_conv_kernel_size=ple_conv_kernel_size,
            eos_token_id=eos_token_id,
            eps=eps,
        )
        self._side_stream: torch.cuda.Stream | None = None
        self._side_stream2: torch.cuda.Stream | None = None
        self._stream_device: torch.device | None = None

    @staticmethod
    def _normalize_cuda_device(device: torch.device | str) -> torch.device:
        device = torch.device(device)
        if device.type == 'cuda' and device.index is None:
            return torch.device('cuda', torch.cuda.current_device())
        return device

    def _ensure_streams(self, device: torch.device | str) -> tuple[torch.cuda.Stream, torch.cuda.Stream]:
        device = self._normalize_cuda_device(device)
        if self._side_stream is None or self._side_stream2 is None or self._stream_device != device:
            self._side_stream = torch.cuda.Stream(device=device)
            self._side_stream2 = torch.cuda.Stream(device=device)
            self._stream_device = device
        return self._side_stream, self._side_stream2

    def warm_streams(self, device: torch.device) -> None:
        """Initialize instance-scoped side streams ahead of CUDA graph
        capture."""
        device = torch.device(device)
        if device.type == 'cuda' and torch.version.cuda is not None:
            self._ensure_streams(device)

    def release_resources(self) -> None:
        """Release instance-scoped CUDA streams (e.g., on sleep or reset)."""
        self._side_stream = None
        self._side_stream2 = None
        self._stream_device = None

    @staticmethod
    def _cuda_state_select(
        cache: torch.Tensor,
        input_states: torch.Tensor,
        decode_offsets: torch.Tensor,
    ) -> torch.Tensor:
        from lmdeploy.pytorch.backends.cuda.gated_delta_rule import _state_select

        # Compact dummy rows have ID -1 and must not load a state row.
        return _state_select(cache.unsqueeze(1), input_states, decode_offsets)

    @staticmethod
    def _cuda_state_scatter(
        cache: torch.Tensor,
        destinations: torch.Tensor,
        valid: torch.Tensor,
        windows: torch.Tensor,
    ) -> None:
        from lmdeploy.pytorch.backends.cuda.gated_delta_rule import _state_scatter

        # Use the masked writer for strided state pools, including graph padding.
        ids = destinations.masked_fill(~valid, -1)
        _state_scatter(cache.unsqueeze(1), ids, torch.zeros_like(ids), windows)

    def _norm_key_query(self, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and torch.version.cuda is not None and not torch.is_grad_enabled():
            from lmdeploy.pytorch.kernels.cuda.qwen4_ple import try_ple_grouped_gemma_rmsnorm

            result = try_ple_grouped_gemma_rmsnorm(hidden_states, weight, self.hidden_size, self.eps)
            if result is not None:
                return result
        return super()._norm_key_query(hidden_states, weight)

    def _norm_conv(self, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and torch.version.cuda is not None:
            from lmdeploy.pytorch.kernels.cuda.qwen4_ple import try_ple_conv_rmsnorm

            result = try_ple_conv_rmsnorm(hidden_states, weight, self.hidden_size, self.eps)
            if result is not None:
                return result
        return super()._norm_conv(hidden_states, weight)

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
        if input_ids.is_cuda and torch.version.cuda is not None and not torch.is_grad_enabled():
            from lmdeploy.pytorch.kernels.cuda.qwen4_ple import try_ple_ngram_embed

            fused = try_ple_ngram_embed(
                input_ids,
                previous_ids,
                layer_multipliers,
                ngram_heads_offsets,
                ngram_heads_vocab_sizes,
                embedding_weight,
                embedding_scale,
                self.eos_token_id,
                self.heads_per_ngram,
                dtype,
            )
            if fused is not None:
                return fused
        return super()._ngram_embed(
            input_ids,
            previous_ids,
            layer_multipliers,
            ngram_heads_offsets,
            ngram_heads_vocab_sizes,
            embedding_weight,
            embedding_scale,
            dtype,
        )

    def _gate_dot_scale(self, key: torch.Tensor, query: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        if key.is_cuda and torch.version.cuda is not None and not torch.is_grad_enabled():
            from lmdeploy.pytorch.kernels.cuda.qwen4_ple import try_ple_gate_dot_scale

            fused = try_ple_gate_dot_scale(key, query, value, self.hidden_size, self.hc_count)
            if fused is not None:
                return fused
        return super()._gate_dot_scale(key, query, value)

    def _gate(
        self,
        hidden_states: torch.Tensor,
        embeddings: torch.Tensor,
        *,
        key_proj_fn: Callable[[torch.Tensor], torch.Tensor],
        value_proj_fn: Callable[[torch.Tensor], torch.Tensor],
        norm_key_weight: torch.Tensor,
        norm_query_weight: torch.Tensor,
        query: torch.Tensor | None = None,
        side_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        if side_stream is not None:
            main_stream = torch.cuda.current_stream(hidden_states.device)
            start_ev = torch.cuda.Event()
            start_ev.record(main_stream)
            side_stream.wait_event(start_ev)
            embeddings.record_stream(side_stream)
            with torch.cuda.stream(side_stream):
                value = value_proj_fn(embeddings)
            value.record_stream(main_stream)
            done_ev = torch.cuda.Event()
            done_ev.record(side_stream)
            key = self._norm_key_query(key_proj_fn(embeddings), norm_key_weight)
            if query is None:
                query = self._norm_key_query(hidden_states, norm_query_weight)
            main_stream.wait_event(done_ev)
        else:
            key = self._norm_key_query(key_proj_fn(embeddings), norm_key_weight)
            if query is None:
                query = self._norm_key_query(hidden_states, norm_query_weight)
            value = value_proj_fn(embeddings)

        return self._gate_dot_scale(key, query, value)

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
        """Add the PLE update to ``[..., hc_count * hidden_size]`` activations
        on CUDA."""
        if not hidden_states.is_cuda or torch.version.cuda is None:
            return super().forward(
                hidden_states,
                input_ids,
                context,
                layer_idx=layer_idx,
                layer_multipliers=layer_multipliers,
                ngram_heads_offsets=ngram_heads_offsets,
                ngram_heads_vocab_sizes=ngram_heads_vocab_sizes,
                embedding_weight=embedding_weight,
                embedding_scale=embedding_scale,
                key_proj_fn=key_proj_fn,
                value_proj_fn=value_proj_fn,
                norm_key_weight=norm_key_weight,
                norm_query_weight=norm_query_weight,
                norm_conv_weight=norm_conv_weight,
                conv_weight=conv_weight,
            )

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

        capturing = torch.cuda.is_current_stream_capturing()
        side_stream = None
        side_stream2 = None
        main_stream = None
        query = None
        query_ev = None
        if capturing:
            side_stream, side_stream2 = self._ensure_streams(hidden.device)
            main_stream = torch.cuda.current_stream(hidden.device)
            start_ev = torch.cuda.Event()
            start_ev.record(main_stream)
            side_stream.wait_event(start_ev)
            hidden.record_stream(side_stream)
            with torch.cuda.stream(side_stream):
                query = self._norm_key_query(hidden, norm_query_weight)
            query.record_stream(main_stream)
            query_ev = torch.cuda.Event()
            query_ev.record(side_stream)

        is_single_decode = (batch.prefill is None and input_ids.numel() == batch.lengths.numel()
                            and self.dilation == 3 and not torch.is_grad_enabled())
        past_ids = None
        token_source = None
        token_saved = False
        token_save_ev = None
        if is_single_decode:
            from lmdeploy.pytorch.kernels.cuda.qwen4_ple import ple_decode_token_save, try_ple_decode_token_read

            past_ids = try_ple_decode_token_read(
                input_ids, token_cache, batch.input_states, batch.has_history, self.eos_token_id)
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

        token_select_fn = self._cuda_state_select if token_cache.is_cuda else None
        token_scatter_fn = self._cuda_state_scatter if token_cache.is_cuda else None
        if past_ids is None:
            token_width = self.dilation - 1
            token_source = batch.with_history(
                input_ids, token_cache, self.eos_token_id, select_fn=token_select_fn)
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
        if query_ev is not None:
            main_stream.wait_event(query_ev)
        gated_value = self._gate(
            hidden,
            embeddings,
            key_proj_fn=key_proj_fn,
            value_proj_fn=value_proj_fn,
            norm_key_weight=norm_key_weight,
            norm_query_weight=norm_query_weight,
            query=query,
            side_stream=side_stream,
        )
        conv_input = self._norm_conv(gated_value, norm_conv_weight)

        output = None
        conv_source = None
        conv_saved = False
        if (self.dilation == 3 and batch.prefill is not None
                and not batch.prefill.has_active_checkpoints and batch.lengths.numel() == 1
                and not getattr(context, 'is_dummy', False)
                and input_ids.numel() == getattr(context, 'max_q_seqlen', -1)
                and input_ids.numel() >= self.conv_history_size):
            from lmdeploy.pytorch.kernels.cuda.qwen4_ple import try_ple_prefill_conv_residual

            output = try_ple_prefill_conv_residual(
                conv_input, hidden, gated_value, conv_weight[:, 0], conv_cache,
                batch.input_states, batch.has_history)
        elif is_single_decode:
            from lmdeploy.pytorch.kernels.cuda.qwen4_ple import ple_decode_conv_save, try_ple_decode_conv_residual

            decode_conv = try_ple_decode_conv_residual(
                conv_input, hidden, gated_value, conv_weight[:, 0], conv_cache,
                batch.input_states, batch.has_history, batch.lengths)
            if decode_conv is not None:
                output, hist_stage = decode_conv
                ple_decode_conv_save(
                    conv_input, hist_stage, conv_cache, batch.output_states, batch.lengths, batch.input_states)
                conv_saved = True

        conv_select_fn = self._cuda_state_select if conv_cache.is_cuda else None
        conv_scatter_fn = self._cuda_state_scatter if conv_cache.is_cuda else None
        if output is None:
            output, conv_source = self._eager_conv_residual(
                batch, conv_input, hidden, gated_value, conv_weight, conv_cache, select_fn=conv_select_fn)
        elif not conv_saved:
            # A complete single packed row supplies all conv_history_size final history positions.
            conv_source = conv_input

        if not token_saved:
            batch.save(token_source, token_cache, scatter_fn=token_scatter_fn)
        if not conv_saved:
            batch.save(conv_source, conv_cache, scatter_fn=conv_scatter_fn)
        if token_save_ev is not None:
            main_stream.wait_event(token_save_ev)
        return output.reshape_as(hidden_states)
