# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Device-agnostic Qwen4 QSA attention and indexer modules."""

import torch
from torch import nn

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.qsa import QSA_CACHE_NAMES, QSAAttentionBuildSpec, Qwen4AttentionMetadata
from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheBinding, BlockCacheRequestContext
from lmdeploy.pytorch.model_inputs import get_step_ctx_manager
from lmdeploy.pytorch.models.patch import get_build_model_context

from .linear import build_colwise_linear, build_rowwise_linear
from .norm import RMSNorm
from .rotary_embedding import ApplyRotaryEmb, get_rope_parameters


class QSAIndexer(nn.Module):
    """Parameter container for the Qwen4 QSA compressed-key indexer."""

    def __init__(self, config, dtype: torch.dtype, device: torch.device | None = None):
        super().__init__()
        self.num_heads = config.indexer_n_heads
        self.num_kv_heads = config.indexer_kv_heads
        self.head_dim = config.indexer_head_dim
        self.ratio = config.indexer_compress_ratio
        self.block_topk = config.indexer_budget // self.ratio
        self.index_qk_proj = build_colwise_linear(
            config.hidden_size,
            (self.num_heads + self.num_kv_heads) * self.head_dim,
            bias=False,
            dtype=dtype,
            device=device,
            is_tp=False,
        )
        self.q_layernorm = RMSNorm(
            self.head_dim,
            config.rms_norm_eps,
            dtype=dtype,
            device=device,
            offset_weight=True,
        )
        self.k_layernorm = RMSNorm(
            self.head_dim,
            config.rms_norm_eps,
            dtype=dtype,
            device=device,
            offset_weight=True,
        )


class QSAAttention(nn.Module):
    """Gated GQA over selected complete groups and the causal open group."""

    def __init__(self, config, dtype: torch.dtype | None = None, device: torch.device | None = None):
        super().__init__()
        dtype = torch.bfloat16 if dtype is None else dtype
        if dtype != torch.bfloat16:
            raise NotImplementedError('Qwen4 QSA requires BF16 activations.')
        if not getattr(config, 'is_causal', True) or getattr(config, 'attention_bias', False):
            raise NotImplementedError('Qwen4 QSA requires causal, bias-free attention.')
        if getattr(config, 'output_gate_type', 'sigmoid') != 'sigmoid':
            raise NotImplementedError('Qwen4 QSA requires sigmoid output gating.')

        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        if (self.head_dim <= 0 or self.head_dim % 16 or self.num_kv_heads <= 0 or self.num_heads <= 0
                or self.num_heads % self.num_kv_heads):
            raise NotImplementedError('Unsupported Qwen4 QSA attention head geometry.')
        if (config.indexer_kv_heads != 1 or config.indexer_n_heads <= 0 or config.indexer_head_dim <= 0
                or config.indexer_compress_ratio <= 0 or config.indexer_budget <= 0
                or config.indexer_budget % config.indexer_compress_ratio):
            index_geometry = (
                config.indexer_n_heads,
                config.indexer_kv_heads,
                config.indexer_head_dim,
                config.indexer_compress_ratio,
                config.indexer_budget,
            )
            raise NotImplementedError(f'Unsupported Qwen4 QSA indexer geometry {index_geometry}.')

        rope_params = get_rope_parameters(config) or {}
        rotary_factor = getattr(config, 'partial_rotary_factor', None)
        if rotary_factor is None:
            rotary_factor = rope_params.get('partial_rotary_factor', 1.0)
        self.rotary_dim = int(self.head_dim * rotary_factor)
        if self.rotary_dim <= 0 or self.rotary_dim % 2 or self.rotary_dim > min(self.head_dim, config.indexer_head_dim):
            raise NotImplementedError('Unsupported Qwen4 QSA rotary subspace.')

        self.max_position_embeddings = getattr(config, 'max_position_embeddings', None)
        spec_device = None if device is None else torch.device(device)
        spec = QSAAttentionBuildSpec(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            rotary_dim=self.rotary_dim,
            indexer_n_heads=config.indexer_n_heads,
            indexer_kv_heads=config.indexer_kv_heads,
            indexer_head_dim=config.indexer_head_dim,
            indexer_compress_ratio=config.indexer_compress_ratio,
            indexer_budget=config.indexer_budget,
            rms_norm_eps=config.rms_norm_eps,
            max_position_embeddings=self.max_position_embeddings,
            device=spec_device,
        )
        self.impl = get_backend().build_op(
            spec,
            enable_deterministic=get_build_model_context().enable_deterministic,
        )

        q_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        self.q_proj = build_colwise_linear(
            config.hidden_size,
            2 * q_size,
            bias=False,
            dtype=dtype,
            device=device,
            is_tp=False,
        )
        self.k_proj = build_colwise_linear(
            config.hidden_size,
            kv_size,
            bias=False,
            dtype=dtype,
            device=device,
            is_tp=False,
        )
        self.v_proj = build_colwise_linear(
            config.hidden_size,
            kv_size,
            bias=False,
            dtype=dtype,
            device=device,
            is_tp=False,
        )
        self.o_proj = build_rowwise_linear(
            q_size,
            config.hidden_size,
            bias=False,
            dtype=dtype,
            device=device,
            is_tp=False,
        )
        norm_kwargs = dict(dtype=dtype, device=device, offset_weight=True)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps, **norm_kwargs)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps, **norm_kwargs)
        self.rotary = ApplyRotaryEmb(enable_fp32_compute=True)
        self.indexer = QSAIndexer(config, dtype, device)
        self._cache_rows: dict[str, int] = {}
        self._step_meta_group: int | None = None
        self.impl.register_step_metadata(self)

    def process_weights_after_loading(self) -> None:
        """Notify the backend implementation to refresh any packed weight
        buffers."""
        self.impl.update_weights(
            self.q_proj.weight,
            self.k_proj.weight,
            self.v_proj.weight,
            self.indexer.index_qk_proj.weight,
        )

    def release_graph_resources(self) -> None:
        """Release transient QSA scratch storage while preserving packed
        weights."""
        self.impl.release_graph_resources()

    def release_resources(self) -> None:
        """Release backend-owned packed weight buffers and scratch storage."""
        self.impl.release_resources()

    def get_step_metadata_provider(self):
        """Declare the step metadata shared across the QSA layers."""
        return self.impl.get_step_metadata_provider()

    def bind_step_meta_group(self, group_id: int) -> None:
        """Record this layer's index into the step plan's metadata tuple."""
        self._step_meta_group = group_id

    def get_block_cache_requests(self, context: BlockCacheRequestContext):
        """Describe the packed K/V, completed index groups and unfinished-group
        storage."""
        return self.impl.get_block_cache_requests(context)

    def bind_block_cache(self, binding: BlockCacheBinding) -> None:
        """Bind this layer to its rows in the shared cache pool."""
        if binding.cache_name not in QSA_CACHE_NAMES:
            raise ValueError(f'Unexpected Qwen4 QSA cache {binding.cache_name!r}.')
        self._cache_rows[binding.cache_name] = binding.consumer_row

    def _get_cache(self, block_caches):
        """Return this layer's four physical page views."""
        if block_caches is None or len(self._cache_rows) != len(QSA_CACHE_NAMES):
            raise RuntimeError('Qwen4 QSA block caches are not bound.')
        return tuple(block_caches.row(name, self._cache_rows[name]) for name in QSA_CACHE_NAMES)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb: tuple[torch.Tensor, torch.Tensor],
        attn_metadata,
    ) -> torch.Tensor:
        """Project and cache the current tokens, then apply gated sparse
        attention."""
        context = get_step_ctx_manager().current_context()
        shape = hidden_states.shape
        group = self._step_meta_group
        kernel_metadata = getattr(attn_metadata, 'kernel_metadata', None)
        metadata = None if group is None or kernel_metadata is None else kernel_metadata[group]
        if metadata is None and isinstance(attn_metadata, Qwen4AttentionMetadata):
            metadata = attn_metadata
        if metadata is None and context.is_dummy:
            # Profiling inputs can alias a reserved physical block across
            # requests. They never publish index or K/V rows.
            flat_tokens = hidden_states.reshape(-1, shape[-1]).size(0)
            zeros = torch.zeros(
                (flat_tokens, self.num_heads * self.head_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            return self.o_proj(zeros).reshape(shape)
        if metadata is None:
            raise RuntimeError('Qwen4 QSA step metadata was not registered.')

        block_caches = self._get_cache(context.block_caches)
        return self.impl.forward(
            hidden_states,
            rotary_pos_emb,
            metadata,
            block_caches,
            q_proj=self.q_proj,
            k_proj=self.k_proj,
            v_proj=self.v_proj,
            o_proj=self.o_proj,
            q_norm=self.q_norm,
            k_norm=self.k_norm,
            indexer_qk_proj=self.indexer.index_qk_proj,
            indexer_q_norm=self.indexer.q_layernorm,
            indexer_k_norm=self.indexer.k_layernorm,
            rotary=self.rotary,
            is_dummy=context.is_dummy,
        )
