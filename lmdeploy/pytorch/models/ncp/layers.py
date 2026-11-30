# Copyright (c) OpenMMLab. All rights reserved.
"""NCP attention, normalization and MLP layers."""
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from lmdeploy.pytorch.backends.attention import AttentionMetadata
from lmdeploy.pytorch.backends.cuda.graph_runner.piecewise import (
    PaddedTensorOutputAdapter,
    eager_boundary,
    get_piecewise_graph_execution,
)
from lmdeploy.pytorch.backends.gated_delta_chunk import (
    GatedDeltaChunkBuildSpec,
    GatedDeltaChunkState,
    GatedDeltaChunkWeights,
    GatedDeltaDecodeMetadata,
)
from lmdeploy.pytorch.backends.mla_projection import MLAProjectionWeights
from lmdeploy.pytorch.backends.mudd import SelfMuddInputNorm
from lmdeploy.pytorch.configurations.ncp import uses_xtuner
from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheRequest
from lmdeploy.pytorch.nn.gated_delta import GatedDeltaChunk
from lmdeploy.pytorch.nn.linear import build_linear
from lmdeploy.pytorch.nn.mla_projection import MLAProjection
from lmdeploy.pytorch.nn.norm_linear import ChunkedRMSNorm, NormLinear
from lmdeploy.pytorch.nn.residual_mlp import ResidualMLP
from lmdeploy.pytorch.nn.rotary_embedding import partial_rotary

from .cache import GDN_STATE_NAMES


def make_parameter(shape, dtype, device):
    return nn.Parameter(torch.empty(shape, dtype=dtype, device=device), requires_grad=False)


def make_linear(in_features, out_features, dtype, device, bias=False):
    return build_linear(in_features, out_features, bias=bias, dtype=dtype, device=device, is_tp=False)


def refresh_buffer(module, name, value):
    """Refresh derived weights in place so captured graphs see reloaded
    values."""
    buffer = getattr(module, name, None)
    if buffer is None:
        module.register_buffer(name, value.detach(), persistent=False)
    else:
        buffer.copy_(value.detach())


class NCPNorm(nn.Module):
    """Keep the checkpoint weight and arithmetic kind without folding weight+1.

    The execution kernels consume these parameters explicitly. In particular, zero-centered TE RMS and MUDD RMS must not
    share an unverified implementation.
    """

    def __init__(self, width, eps, kind, dtype, device, row_block_size=0):
        super().__init__()
        self.weight = make_parameter((width,), dtype, device)
        self.eps = eps
        self.kind = kind
        self.operator = ChunkedRMSNorm(eps, row_block_size) if row_block_size else None
        if row_block_size and kind != 'zero_centered':
            raise ValueError('Bounded RMS normalization requires zero-centered weights.')


    def forward(self, hidden):
        if self.operator is not None:
            return self.operator(hidden, self.weight)
        weight = self.weight if self.kind == 'standard' else self.weight + 1.0
        return F.rms_norm(hidden, (hidden.shape[-1],), weight, self.eps)

class NCPGatedDeltaNet(nn.Module):
    """Projection, depthwise convolution and gate parameters for one GDN
    layer."""

    def __init__(self, config, dtype, device, *, layer_id, clock):
        super().__init__()
        self.layer_id = layer_id
        self.clock = clock
        self.key_width = config.linear_num_key_heads * config.linear_key_head_dim
        self.value_width = config.linear_num_value_heads * config.linear_value_head_dim
        self.split_sizes = (self.key_width, self.key_width, self.value_width, self.value_width,
                            config.linear_num_value_heads, config.linear_num_value_heads)
        self.in_proj = make_linear(config.hidden_size, sum(self.split_sizes), dtype, device)
        self.register_buffer('convolution_weight', None, persistent=False)
        channels = 2 * self.key_width + self.value_width
        self.conv1d = nn.Conv1d(channels, channels, config.linear_conv_kernel_dim, groups=channels,
                                padding=config.linear_conv_kernel_dim - 1, bias=False, dtype=dtype, device=device)
        self.A_log = make_parameter((config.linear_num_value_heads,), dtype, device)
        self.dt_bias = make_parameter((config.linear_num_value_heads,), dtype, device)
        self.out_norm = NCPNorm(config.linear_value_head_dim, config.layernorm_epsilon, 'zero_centered', dtype, device)
        self.out_proj = make_linear(self.value_width, config.hidden_size, dtype, device)
        spec = GatedDeltaChunkBuildSpec(config.linear_num_key_heads, config.linear_num_value_heads,
                                       config.linear_key_head_dim, config.linear_value_head_dim,
                                       config.linear_conv_kernel_dim, config.layernorm_epsilon, clock=clock)
        self.gdn = GatedDeltaChunk(spec)
        self.cold_prefill_graphs = None


    def get_state_caches(self, named_state_caches):
        return {name: named_state_caches.layer(name, self.layer_id) for name in GDN_STATE_NAMES}

    @eager_boundary(adapter_factory=PaddedTensorOutputAdapter, reuse_bridge_after_next_step=True)
    def forward(self, q, k, v, metadata, state_caches, workspace):
        """Consume new Q/K/V rows against this layer's framework-owned
        state."""
        execution = get_piecewise_graph_execution()
        if execution is not None:
            if metadata is None:
                return torch.zeros_like(q)
        state = GatedDeltaChunkState.from_named(self.get_state_caches(state_caches))
        convolution = self.convolution_weight if self.convolution_weight is not None else self.conv1d.weight
        weights = GatedDeltaChunkWeights(self.in_proj.weight, convolution.squeeze(1),
                                         self.A_log, self.dt_bias, self.out_norm.weight, self.out_proj.weight)
        if execution is not None:
            n = execution.raw_tokens
            if self.cold_prefill_graphs is not None:
                result = self.cold_prefill_graphs.run(self.gdn.impl, q, k, v, weights, state)
                if result is not None:
                    return result if n == len(result) else result[:n]
            q, k, v = q[:n], k[:n], v[:n]
        return self.gdn(q, k, v, weights, state, metadata, workspace)


@dataclass(frozen=True)
class NCPMLAMetadata:
    """Paged attention and rotary positions for one NCP clock."""
    attention: AttentionMetadata
    positions: torch.Tensor
    inv_freq: torch.Tensor | None = None
    attention_factor: float = 1.0
    history_lengths: tuple[int, ...] = ()
    query_lengths: tuple[int, ...] = ()
    compact_plan: object | None = None


class NCPMLAttention(nn.Module):
    """Expanded MLA parameters; content and position normalization stay
    separate."""

    def __init__(self, config, dtype, device, *, layer_id, clock):
        super().__init__()
        self.layer_id = layer_id
        self.clock = clock
        self.projection = NormLinear()
        c = config
        self.config = config
        self.cache_bindings = {}
        self.attention = None
        self.compact_cache = False
        self.register_buffer('content_key_weight', None, persistent=False)
        self.mla_projection = MLAProjection() if uses_xtuner(config) else None
        self.q_down = make_linear(c.hidden_size, c.q_lora_rank, dtype, device)
        self.q_norm = NCPNorm(c.q_lora_rank, c.layernorm_epsilon, 'zero_centered', dtype, device)
        self.q_up = make_linear(c.q_lora_rank, c.num_attention_heads * (c.qk_head_dim + c.qk_pos_emb_head_dim),
                                dtype, device)
        self.kv_down = make_linear(c.hidden_size, c.kv_lora_rank + c.qk_pos_emb_head_dim, dtype, device)
        self.kv_norm = NCPNorm(c.kv_lora_rank, c.layernorm_epsilon, 'zero_centered', dtype, device)
        self.kv_up = make_linear(c.kv_lora_rank, c.num_attention_heads * (c.qk_head_dim + c.v_head_dim), dtype, device)
        for name in ('q_content_norm', 'k_content_norm'):
            setattr(self, name, NCPNorm(c.qk_head_dim, c.layernorm_epsilon, 'standard', dtype, device))
        for name in ('q_pos_norm', 'k_pos_norm'):
            setattr(self, name, NCPNorm(c.qk_pos_emb_head_dim, c.layernorm_epsilon, 'standard', dtype, device))
        self.out_proj = make_linear(c.num_attention_heads * c.v_head_dim, c.hidden_size, dtype, device)


    def _get_attention(self, device):
        """Resolve the optional CUDA backend without affecting parameter
        loading."""
        if self.attention is None:
            from lmdeploy.pytorch.nn.attention import Attention
            c = self.config
            self.attention = Attention(c.num_attention_heads, c.qk_head_dim + c.qk_pos_emb_head_dim,
                                       v_head_size=c.v_head_dim, paged_prefill=True, num_splits=1, device=device)
        return self.attention

    def prepare_metadata(self, stage, block_offsets, page_size, rotary=None, *, decode_padding=0):
        """Select this clock's requests without replacing global
        StepContext."""
        self._get_attention(block_offsets.device)
        device = block_offsets.device
        positions = torch.tensor(tuple(position for history, count in zip(stage.history_lengths, stage.query_lengths)
                                       for position in range(history, history + count)),
                                 dtype=torch.long, device=device)
        pages = block_offsets
        if stage.request_indices != tuple(range(len(pages))):
            requests = torch.tensor(stage.request_indices, dtype=torch.long, device=device)
            pages = pages.index_select(0, requests)
        if decode_padding:
            positions = torch.nn.functional.pad(positions, (0, decode_padding))
        attention = self.attention.build_paged_metadata(stage.history_lengths, stage.query_lengths, pages, page_size,
                                                        decode_padding=decode_padding)
        if rotary is None:
            return NCPMLAMetadata(attention, positions)
        return NCPMLAMetadata(attention, positions, rotary.inv_freq, rotary.mscale,
                              stage.history_lengths, stage.query_lengths)

    def prepare_compact_plan(self, metadata, block_caches):
        if metadata is None or not self.compact_cache:
            return metadata
        pages, _ = self.get_kv_caches(block_caches)
        plan = self.mla_projection.impl.prepare_compact_plan(metadata.attention, pages.size(1),
                                                            metadata.history_lengths, metadata.query_lengths)
        return replace(metadata, compact_plan=plan) if plan is not None else metadata

    def project(self, q_input, k_input, positions):
        """Project only new positions; K and V both consume the routed K
        stream."""
        import torch.nn.functional as F

        c = self.config
        q_down = self.q_down(q_input)
        query = self.projection(q_down, self.q_up.weight, self.q_norm.weight, self.q_norm.eps)
        latent, key_pos = self.kv_down(k_input).split(
            (c.kv_lora_rank, c.qk_pos_emb_head_dim), dim=-1)
        kv = self.projection(latent, self.kv_up.weight, self.kv_norm.weight, self.kv_norm.eps)
        query = query.reshape(-1, c.num_attention_heads, c.qk_head_dim + c.qk_pos_emb_head_dim)
        kv = kv.reshape(-1, c.num_attention_heads, c.qk_head_dim + c.v_head_dim)
        q_content, q_pos = query.split((c.qk_head_dim, c.qk_pos_emb_head_dim), dim=-1)
        k_content, value = kv.split((c.qk_head_dim, c.v_head_dim), dim=-1)

        def norm(x, module):
            return F.rms_norm(x, (x.shape[-1],), module.weight, module.eps)

        width = int(c.qk_pos_emb_head_dim * c.mla_rotary_percent)
        q_pos = partial_rotary(norm(q_pos, self.q_pos_norm), positions, width, c.rotary_base)
        k_pos = partial_rotary(norm(key_pos.unsqueeze(1), self.k_pos_norm), positions, width, c.rotary_base)
        query = torch.cat((norm(q_content, self.q_content_norm), q_pos), dim=-1)
        key = torch.cat((norm(k_content, self.k_content_norm), k_pos.expand_as(q_pos)), dim=-1)
        return query.contiguous(), key.contiguous(), value.contiguous()

    @eager_boundary(adapter_factory=PaddedTensorOutputAdapter, reuse_bridge_after_next_step=True)
    def forward(self, q_input, k_input, metadata, block_caches):
        execution = get_piecewise_graph_execution()
        if execution is not None:
            if metadata is None:
                return torch.zeros_like(q_input)
            n = execution.raw_tokens
            q_input, k_input = q_input[:n], k_input[:n]
        positions = metadata.positions
        if len(q_input) != len(positions) or q_input.shape != k_input.shape:
            raise ValueError('MLA inputs must match the selected clock positions.')
        if not len(q_input):
            return q_input.new_empty((0, self.config.hidden_size))
        self._get_attention(q_input.device)
        if self.mla_projection is None:
            query, key, value = self.project(q_input, k_input, positions)
        else:
            weights = MLAProjectionWeights(self.q_down.weight, self.q_norm.weight, self.q_up.weight,
                                           self.kv_down.weight, self.kv_norm.weight, self.kv_up.weight,
                                           self.q_content_norm.weight, self.k_content_norm.weight,
                                           self.q_pos_norm.weight, self.k_pos_norm.weight)
            if self.compact_cache:
                if self.content_key_weight is None:
                    self.prepare_key_projection()
                latent, scale = self.get_kv_caches(block_caches)
                output = self.mla_projection.impl.forward_compact(
                    q_input, k_input, positions, metadata.inv_freq, metadata.attention_factor, weights,
                    self.content_key_weight, latent, scale, metadata.attention,
                    metadata.history_lengths, metadata.query_lengths, metadata.compact_plan)
                return self.mla_projection.project_output(output.flatten(-2), self.out_proj.weight,
                                                          decoding=metadata.attention.is_decoding)
            query, key, value = self.mla_projection(q_input, k_input, positions, metadata.inv_freq,
                                                    metadata.attention_factor, weights)
        k_cache, v_cache = self.get_kv_caches(block_caches)
        output = self.attention(query, key, value, k_cache, v_cache, metadata.attention, inplace=False)
        hidden = output.flatten(-2)
        if self.mla_projection is not None:
            return self.mla_projection.project_output(hidden, self.out_proj.weight)
        return self.out_proj(hidden)

    def prepare_key_projection(self):
        """Extract the K-only projection for new decode rows; preserve captured
        addresses on reload."""
        c = self.config
        matrix = self.kv_up.weight.view(c.num_attention_heads, c.qk_head_dim + c.v_head_dim, -1)
        key = matrix[:, :c.qk_head_dim]
        if self.content_key_weight is None:
            self.content_key_weight = key.contiguous()
        else:
            self.content_key_weight.copy_(key)

    def get_block_cache_requests(self, context):
        page_size = context.geometry.kernel_block_size
        if page_size not in (64, 128, 256):
            raise ValueError('NCP text kernel page must be 64, 128 or 256 tokens.')
        c = self.config
        width = page_size // 4 if self.clock == 'concept' else page_size
        prefix = f'ncp_{self.clock}'
        self.compact_cache = (self.mla_projection is not None and
                              self.mla_projection.impl.supports_compact(self.q_down.weight.dtype, c))
        if self.compact_cache:
            return (BlockCacheRequest(f'{prefix}_latent', (width, 1, c.kv_lora_rank + c.qk_pos_emb_head_dim),
                                      self.q_down.weight.dtype, per_row_contiguous=True),
                    BlockCacheRequest(f'{prefix}_scale', (width, c.num_attention_heads),
                                      torch.float32, per_row_contiguous=True))
        return (BlockCacheRequest(f'{prefix}_key', (width, c.num_attention_heads,
                                                   c.qk_head_dim + c.qk_pos_emb_head_dim),
                                   self.q_down.weight.dtype, per_row_contiguous=True),
                BlockCacheRequest(f'{prefix}_value', (width, c.num_attention_heads, c.v_head_dim),
                                   self.q_down.weight.dtype, per_row_contiguous=True))

    def bind_block_cache(self, binding):
        self.cache_bindings[binding.cache_name] = binding

    def get_kv_caches(self, block_caches):
        kinds = ('latent', 'scale') if self.compact_cache else ('key', 'value')
        bindings = [self.cache_bindings[f'ncp_{self.clock}_{kind}'] for kind in kinds]
        return tuple(block_caches.row(binding.cache_name, binding.consumer_row) for binding in bindings)


class NCPLayer(nn.Module):
    """One GDN/MLA plus MLP layer with checkpoint-compatible parameter
    paths."""

    def __init__(self, config, index, dtype, device, *, layer_id, clock):
        super().__init__()
        self.projection = NormLinear()
        self.input_norm = NCPNorm(config.hidden_size, config.layernorm_epsilon, 'zero_centered', dtype, device,
                                  row_block_size=512 if index % 4 == 3 else 0)
        self.residual_mlp = ResidualMLP(clock=clock) if uses_xtuner(config) else None
        attention_cls = NCPMLAttention if index % 4 == 3 else NCPGatedDeltaNet
        self.attention = attention_cls(config, dtype, device, layer_id=layer_id, clock=clock)
        self.post_norm = NCPNorm(config.hidden_size, config.layernorm_epsilon, 'zero_centered', dtype, device)
        self.fc1 = make_linear(config.hidden_size, 2 * config.intermediate_size, dtype, device)
        self.fc2 = make_linear(config.intermediate_size, config.hidden_size, dtype, device)
        self.self_attn_output_norm = NCPNorm(config.hidden_size, config.layernorm_epsilon, 'mudd', dtype, device)
        self.mlp_output_norm = NCPNorm(config.hidden_size, config.layernorm_epsilon, 'mudd', dtype, device)

    def prepare_norm_gains(self):
        for norm in (self.input_norm, self.self_attn_output_norm, self.post_norm, self.mlp_output_norm):
            refresh_buffer(norm, 'gain', norm.weight + 1.0)

    def forward_mlp(self, hidden, row_layout):
        """Zero-centered TE norm and FC1, then FP32 SwiGLU and FC2 on the
        packed rows."""
        if hidden.ndim != 2 or len(hidden) != row_layout.num_rows:
            raise ValueError('MLP inputs must match the selected stage rows.')
        if not len(hidden):
            return hidden
        projected = self.projection(hidden, self.fc1.weight,
                                    self.post_norm.weight, self.post_norm.eps)
        gate, up = projected.chunk(2, dim=-1)
        activated = (F.silu(gate.float()) * up.float()).to(hidden.dtype)
        output = self.fc2(activated)
        return hidden + self.mlp_output_norm(output)

    def decode_input_norm(self):
        norm = self.input_norm
        gain = norm.gain if hasattr(norm, 'gain') else norm.weight + 1.0
        return SelfMuddInputNorm(gain, 3 if isinstance(self.attention, NCPGatedDeltaNet) else 2)

    def forward(self, streams, row_layout, gdn_metadata, mla_metadata, state_caches, block_caches, workspace,
                inputs_normalized=False):
        q, k, v, residual = streams
        if self.residual_mlp is not None:
            is_gdn = isinstance(self.attention, NCPGatedDeltaNet)
            block = 4096 if is_gdn and row_layout.stage != 'predictor' else 2048

            normalized = (q, k, v) if is_gdn else (q, k)
            if not inputs_normalized:
                norm = self.input_norm
                input_gain = norm.gain if hasattr(norm, 'gain') else norm.weight + 1.0
                normalized = self.residual_mlp.normalize_streams(
                    normalized, input_gain, block, grouped=isinstance(gdn_metadata, GatedDeltaDecodeMetadata))
            q, k = normalized[:2]
            if is_gdn:
                output = self.attention(q, k, normalized[2], gdn_metadata, state_caches, workspace)
            else:
                output = self.attention(q, k, mla_metadata, block_caches)
            norms = (self.self_attn_output_norm, self.post_norm, self.mlp_output_norm)
            gains = tuple(n.gain if hasattr(n, 'gain') else n.weight + 1.0 for n in norms)
            return self.residual_mlp(output, residual, *gains, self.fc1.weight, self.fc2.weight, block,
                                     prepared_scales=True)
        if isinstance(self.attention, NCPGatedDeltaNet):
            output = self.attention(self.input_norm(q), self.input_norm(k), self.input_norm(v),
                                    gdn_metadata, state_caches, workspace)
        else:
            # MLA derives both K and V from the routed K stream; V is unused.
            output = self.attention(self.input_norm(q), self.input_norm(k),
                                    mla_metadata, block_caches)
        hidden = residual + self.self_attn_output_norm(output)
        return self.forward_mlp(hidden, row_layout)
