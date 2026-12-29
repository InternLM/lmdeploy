# Copyright (c) OpenMMLab. All rights reserved.
"""NCP attention, normalization and MLP layers."""
import os
import sys
from dataclasses import dataclass, replace
from functools import cache

import torch
from torch import nn
from torch.nn import functional as F

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.backends.attention import AttentionMetadata
from lmdeploy.pytorch.backends.gated_delta_chunk import (
    GatedDeltaChunkBuildSpec,
    GatedDeltaChunkState,
    GatedDeltaChunkWeights,
    GatedDeltaDecodeMetadata,
)
from lmdeploy.pytorch.backends.mla_projection import MLAProjectionWeights
from lmdeploy.pytorch.backends.mudd import SelfMuddInputNorm
from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheRequest
from lmdeploy.pytorch.nn.gated_delta import GatedDeltaChunk
from lmdeploy.pytorch.nn.linear import build_linear
from lmdeploy.pytorch.nn.mla_projection import MLAProjection
from lmdeploy.pytorch.nn.residual_mlp import ResidualMLP

from .cache import GDN_STATE_NAMES, NCPPrefillChunkPolicy


def make_parameter(shape, dtype, device):
    return nn.Parameter(torch.empty(shape, dtype=dtype, device=device), requires_grad=False)


def make_linear(in_features, out_features, dtype, device, bias=False):
    return build_linear(in_features, out_features, bias=bias, dtype=dtype, device=device, is_tp=False)


_PIECEWISE_MODULE = 'lmdeploy.pytorch.backends.cuda.graph_runner.piecewise'
_PIECEWISE_MODULE_ASCEND = 'lmdeploy.pytorch.backends.ascend.graph_runner.piecewise'


def _active_piecewise_execution():
    for name in (_PIECEWISE_MODULE, _PIECEWISE_MODULE_ASCEND):
        piecewise = sys.modules.get(name)
        if piecewise is not None:
            execution = piecewise.get_piecewise_graph_execution()
            if execution is not None:
                return execution
    return None


@cache
def _piecewise_boundary_for_backend(forward, backend_name):
    """Share the boundary for an unbound layer method without retaining a model
    instance (backend name is part of the cache key)."""
    if backend_name == 'ascend':
        from lmdeploy.pytorch.backends.ascend.graph_runner.piecewise import (PaddedTensorOutputAdapter,
                                                                             eager_boundary)
    else:
        from lmdeploy.pytorch.backends.cuda.graph_runner.piecewise import PaddedTensorOutputAdapter, eager_boundary

    return eager_boundary(
        adapter_factory=PaddedTensorOutputAdapter,
        reuse_bridge_after_next_step=True,
    )(forward)


def _piecewise_boundary(forward):
    from lmdeploy.pytorch.backends import get_backend
    return _piecewise_boundary_for_backend(forward, get_backend().get_name())


def refresh_buffer(module, name, value):
    """Refresh derived weights in place so captured graphs see reloaded
    values."""
    buffer = getattr(module, name, None)
    detached = value.detach()
    if (buffer is None or buffer.shape != detached.shape
            or buffer.dtype != detached.dtype or buffer.device != detached.device):
        module.register_buffer(name, detached.clone(), persistent=False)
    else:
        buffer.copy_(detached)


# W2 projection downshift: capacity of the static positions buffer. Prefill
# piecewise steps are bounded by the graph bucket (<< 64k); a larger step
# one-way falls back to the monolithic boundary.
_POSITIONS_BUFFER_CAPACITY = 1 << 16


class NCPNorm(nn.Module):
    """Keep the checkpoint weight and arithmetic kind without folding weight+1.

    The execution kernels consume these parameters explicitly. In particular, zero-centered TE RMS and MUDD RMS must not
    share an unverified implementation.
    """

    def __init__(self, width, eps, kind, dtype, device):
        super().__init__()
        self.weight = make_parameter((width,), dtype, device)
        self.register_buffer('gain', None, persistent=False)
        self.eps = eps
        self.kind = kind

    def effective_gain(self):
        return self.gain if self.gain is not None else self.weight + 1.0

    def forward(self, hidden):
        weight = self.weight if self.kind == 'standard' else self.effective_gain()
        if hidden.device.type == 'cuda':
            return F.rms_norm(hidden, (hidden.shape[-1],), weight, self.eps)
        if hidden.device.type == 'npu' and _envs.ncp_norm_npu_fast:
            # aclnnRmsNorm keeps fp32 accumulation internally and was verified
            # bit-identical to this eager fp32 chain on bf16 outputs (op-level
            # probe, eps 1e-5/1e-6, rows 1..1024: only 1-8 / 4M last-ulp mean
            # reduction diffs at 1024 rows). Replaces the 7-kernel
            # Cast/Pow/Mean/Add/Rsqrt/Mul/Mul chain (~0.15ms -> ~0.04ms/call).
            # NCP_NORM_NPU_FAST=0 kill-switch restores the eager chain.
            from lmdeploy.pytorch.backends.default.rms_norm_fusion import fused_rms_norm
            return fused_rms_norm(hidden, weight.to(hidden.dtype), self.eps)
        hidden_f = hidden.float()
        inv_rms = torch.rsqrt(hidden_f.square().mean(-1, keepdim=True) + self.eps)
        return (hidden_f * inv_rms * weight.float()).to(hidden.dtype)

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
        self.register_buffer('neg_exp_a_log', None, persistent=False)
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
        self._attention_forward = type(self)._forward

    def enable_piecewise_cuda_graph(self) -> None:
        """Install the CUDA piecewise eager boundary lazily."""
        self._attention_forward = _piecewise_boundary(type(self)._forward)

    def get_state_caches(self, named_state_caches):
        return {name: named_state_caches.layer(name, self.layer_id) for name in GDN_STATE_NAMES}

    def prepare_weights(self):
        convolution = self.convolution_weight if self.convolution_weight is not None else self.conv1d.weight
        weights = GatedDeltaChunkWeights(self.in_proj.weight, convolution.squeeze(1),
                                         self.A_log, self.dt_bias, self.out_norm.weight, self.out_proj.weight,
                                         self.neg_exp_a_log)
        self.gdn.prepare_weights(weights)

    def forward(self, q, k, v, metadata, state_caches, workspace):
        """Consume new Q/K/V rows against this layer's framework-owned
        state."""
        return self._attention_forward(self, q, k, v, metadata, state_caches, workspace)

    def _forward(self, q, k, v, metadata, state_caches, workspace):
        execution = _active_piecewise_execution()
        if execution is not None:
            if metadata is None:
                return torch.zeros_like(q)
        state = GatedDeltaChunkState.from_named(self.get_state_caches(state_caches))
        convolution = self.convolution_weight if self.convolution_weight is not None else self.conv1d.weight
        weights = GatedDeltaChunkWeights(self.in_proj.weight, convolution.squeeze(1),
                                         self.A_log, self.dt_bias, self.out_norm.weight, self.out_proj.weight,
                                         self.neg_exp_a_log)
        if execution is not None:
            n = execution.raw_tokens
            if self.cold_prefill_graphs is not None:
                result = self.cold_prefill_graphs.run(self.gdn, q, k, v, weights, state)
                if result is not None:
                    return result if n == len(result) else result[:n]
            q, k, v = q[:n], k[:n], v[:n]
        return self.gdn(q, k, v, weights, state, metadata, workspace)


@dataclass
class NCPCompactAttentionMetadata(AttentionMetadata):
    """Compact-cache attention metadata with an explicit query-length field."""

    max_q_seqlen: int = 0


@dataclass(frozen=True)
class NCPMLAMetadata:
    """Paged attention and rotary positions for one NCP clock."""
    attention: AttentionMetadata
    positions: torch.Tensor
    inv_freq: torch.Tensor
    attention_factor: float
    history_lengths: tuple[int, ...] = ()
    query_lengths: tuple[int, ...] = ()
    compact_plan: object | None = None
    # W2 projection downshift (NCP_PREFILL_MLA_SPLIT): capacity-fixed static
    # positions buffer refreshed per step by ``prepare_metadata`` so the
    # in-graph projection reads one stable address. None -> monolithic path.
    positions_buffer: torch.Tensor | None = None


class NCPMLAttention(nn.Module):
    """Expanded MLA parameters; content and position normalization stay
    separate."""

    def __init__(self, config, dtype, device, *, layer_id, clock):
        super().__init__()
        self.layer_id = layer_id
        self.clock = clock
        c = config
        self.config = config
        self.cache_bindings = {}
        self.attention = None
        self.compact_cache = False
        self.register_buffer('content_key_weight', None, persistent=False)
        self.mla_projection = MLAProjection()
        self.q_down = make_linear(c.hidden_size, c.q_lora_rank, dtype, device)
        self.q_norm = NCPNorm(c.q_lora_rank, c.layernorm_epsilon, 'zero_centered', dtype, device)
        self.q_up = make_linear(c.q_lora_rank, c.num_attention_heads * (c.qk_head_dim + c.qk_pos_emb_head_dim),
                                dtype, device)
        self.kv_down = make_linear(c.hidden_size, c.kv_lora_rank + c.qk_pos_emb_head_dim, dtype, device)
        self.kv_norm = NCPNorm(c.kv_lora_rank, c.layernorm_epsilon, 'zero_centered', dtype, device)
        self.kv_up = make_linear(c.kv_lora_rank, c.num_attention_heads * (c.qk_head_dim + c.v_head_dim), dtype, device)
        self.q_content_norm = NCPNorm(c.qk_head_dim, c.layernorm_epsilon, 'standard', dtype, device)
        self.k_content_norm = NCPNorm(c.qk_head_dim, c.layernorm_epsilon, 'standard', dtype, device)
        self.q_pos_norm = NCPNorm(c.qk_pos_emb_head_dim, c.layernorm_epsilon, 'standard', dtype, device)
        self.k_pos_norm = NCPNorm(c.qk_pos_emb_head_dim, c.layernorm_epsilon, 'standard', dtype, device)
        self.out_proj = make_linear(c.num_attention_heads * c.v_head_dim, c.hidden_size, dtype, device)
        self._attention_forward = type(self)._forward
        self._page_attend = None
        self._forward_boundary = None

    def enable_piecewise_cuda_graph(self) -> None:
        """Install the CUDA piecewise eager boundary lazily.

        With NCP_PREFILL_MLA_SPLIT=1 (W2 projection downshift) the boundary
        moves DOWN into the layer: the pure projection/RoPE half executes
        inside the captured piece and only the page write + attention core
        stay an eager boundary (``_page_attend_eager``), bridged by the three
        projection tensors (weak NPU views of captured storage) with a single
        padded output tensor. Positions come from a capacity-fixed static
        buffer refreshed per step by ``prepare_metadata``; the kernel prewarm
        below keeps first execution of the projection kernels out of capture
        (the stage warmup passes an all-None frame)."""
        if self._split_available() and self._mla_split_enabled():
            self._attention_forward = type(self)._forward_split
            self._page_attend = _piecewise_boundary(type(self)._page_attend_eager)
            # D1 whole-layer boundary, kept for the one-way capacity-overflow
            # fallback (must stay a boundary: capturing the page write into
            # the graph would replay stale caches).
            self._forward_boundary = _piecewise_boundary(type(self)._forward)
            if self.content_key_weight is None:
                # keep the kv_up gather/allocation out of capture
                self.prepare_key_projection()
            self._warm_projection_kernels()
            return
        self._attention_forward = _piecewise_boundary(type(self)._forward)

    @staticmethod
    def _mla_split_enabled() -> bool:
        from lmdeploy.pytorch.backends.default.mla_projection import mla_split_enabled
        return mla_split_enabled()

    def _split_available(self) -> bool:
        impl = getattr(self.mla_projection, 'impl', None)
        return impl is not None and hasattr(impl, 'forward_compact_projection')

    def _projection_weights(self):
        return MLAProjectionWeights(self.q_down.weight, self.q_norm.weight, self.q_up.weight,
                                    self.kv_down.weight, self.kv_norm.weight, self.kv_up.weight,
                                    self.q_content_norm.weight, self.k_content_norm.weight,
                                    self.q_pos_norm.weight, self.k_pos_norm.weight,
                                    self.q_norm.gain, self.kv_norm.gain)

    def _warm_projection_kernels(self) -> None:
        """Execute the graph-bound projection kernels once eagerly so their
        first execution (kernel load) never happens inside capture. Best
        effort: a failure here only costs warm-in on first capture."""
        try:
            c = self.config
            device = self.q_down.weight.device
            q = torch.zeros(2, c.hidden_size, dtype=self.q_down.weight.dtype, device=device)
            k = torch.zeros(2, c.hidden_size, dtype=self.kv_down.weight.dtype, device=device)
            positions = torch.zeros(2, dtype=torch.long, device=device)
            inv_freq = torch.zeros((c.qk_pos_emb_head_dim + 1) // 2,
                                   dtype=torch.float32, device=device)
            self.mla_projection.forward_compact_projection(q, k, positions, inv_freq, 1.0,
                                                           self._projection_weights(),
                                                           self.content_key_weight)
        except Exception:  # noqa: BLE001
            pass

    def _refresh_static_positions(self, positions):
        """Static positions buffer for the in-graph projection (W2 split,
        variant B): fixed capacity so the captured kernels always read one
        stable address. ``prepare_metadata`` refreshes it eagerly each step
        BEFORE the stage graph call; the replay side stream waits the caller
        stream, so the refresh is ordered ahead of the graph read. Tail rows
        are kept 0 so padding rows feed the in-graph kernels legal (zero)
        positions. Returns None (one-way fallback to the monolithic boundary)
        when a step exceeds the capacity."""
        buffer = getattr(self, 'static_positions', None)
        if buffer is None:
            buffer = torch.zeros(_POSITIONS_BUFFER_CAPACITY, dtype=torch.long,
                                 device=positions.device)
            self.register_buffer('static_positions', buffer, persistent=False)
        if len(positions) > buffer.shape[0]:
            return None
        buffer[:len(positions)].copy_(positions)
        if len(positions) < buffer.shape[0]:
            buffer[len(positions):].zero_()
        return buffer

    def _page_attend_eager(self, q_all, record_all, scale_new, metadata, weights, latent, scale):
        """Eager boundary of the W2 split: page/scale write + compact
        attention core (exactly the monolithic ``forward_compact`` tail —
        same eager arange(history) write positions and per-head scale
        multiply after the fp32 dot, so bit-exactness contracts hold); the
        following graph piece does out_proj. At replay ``metadata`` resolves
        through frame identity, so positions/lengths are the current step's.

        The captured projection produces bucket-capacity tensors so one
        bucket plan can replay any live token count (1 -> 4 etc.); slice
        them back to the live token extent here before the page write."""
        execution = _active_piecewise_execution()
        n = execution.raw_tokens if execution is not None else len(metadata.positions)
        if q_all.shape[0] != n:
            q_all = q_all[:n]
            record_all = record_all[:n]
            scale_new = scale_new[:n]
        return self.mla_projection.forward_compact_page_attend(
            q_all, record_all, scale_new, metadata.positions, latent, scale, metadata.attention,
            metadata.history_lengths, metadata.query_lengths, weights, self.content_key_weight)

    def _forward_split(self, q_input, k_input, metadata, block_caches):
        """Piecewise entry with the projection inside the graph (W2 downshift).
        Falls back to the monolithic whole-layer boundary for every shape the
        split does not cover (no piecewise execution, flag off, non-compact
        cache, missing static positions buffer, warmup all-None frame), so
        those keep exactly the D1 semantics."""
        execution = _active_piecewise_execution()
        if execution is None or not self._mla_split_enabled() or not self.compact_cache:
            return type(self)._forward(self, q_input, k_input, metadata, block_caches)
        if metadata is None:
            return torch.zeros_like(q_input)  # stage warmup passes an all-None frame
        if getattr(metadata, 'positions_buffer', None) is None:
            # static positions capacity overflow: one-way fallback to the D1
            # whole-layer boundary for this capture (page write stays eager)
            return self._forward_boundary(self, q_input, k_input, metadata, block_caches)
        n = execution.raw_tokens
        capacity = execution.token_bucket
        positions = metadata.positions
        if len(q_input) < n or len(metadata.positions) < n or q_input.shape != k_input.shape:
            raise ValueError('MLA inputs must match the selected clock positions.')
        if not len(positions):
            return q_input.new_empty((0, self.config.hidden_size))
        if self.content_key_weight is None:
            self.prepare_key_projection()
        latent, scale = self.get_kv_caches(block_caches)
        weights = self._projection_weights()
        # Project at the bucket capacity (padded input rows + zero-padded
        # static positions) so the captured graph output shapes are fixed per
        # bucket regardless of the live token count at capture/replay. The
        # eager boundary slices back to the live extent before writing pages.
        if len(q_input) >= capacity:
            q_proj_in, k_proj_in = q_input[:capacity], k_input[:capacity]
        else:
            q_proj_in = q_input.new_zeros((capacity, *q_input.shape[1:]))
            q_proj_in[:len(q_input)].copy_(q_input)
            k_proj_in = k_input.new_zeros((capacity, *k_input.shape[1:]))
            k_proj_in[:len(k_input)].copy_(k_input)
        positions_buffer = metadata.positions_buffer
        if len(positions_buffer) < capacity:
            raise ValueError('Static MLA positions buffer is smaller than the bucket capacity.')
        q_all, record_all, scale_new = self.mla_projection.forward_compact_projection(
            q_proj_in, k_proj_in, positions_buffer[:capacity], metadata.inv_freq,
            metadata.attention_factor, weights, self.content_key_weight)
        output = self._page_attend(self, q_all, record_all, scale_new, metadata, weights,
                                   latent, scale)
        return self.mla_projection.project_output(output.flatten(-2), self.out_proj.weight,
                                                  decoding=metadata.attention.is_decoding)

    def _get_attention(self, device):
        """Resolve the optional CUDA backend without affecting parameter
        loading."""
        if self.attention is None:
            from lmdeploy.pytorch.nn.attention import Attention
            c = self.config
            self.attention = Attention(c.num_attention_heads, c.qk_head_dim + c.qk_pos_emb_head_dim,
                                       v_head_size=c.v_head_dim, paged_prefill=True, num_splits=1, device=device)
        return self.attention

    def _compact_attention_metadata(self, stage, pages, decode_padding):
        if decode_padding:
            if decode_padding < 0 or not all(count == 1 for count in stage.query_lengths):
                raise ValueError('Only single-token decoding can pad independent cache rows.')
            pages = torch.nn.functional.pad(pages, (0, 0, 0, decode_padding))
        # Hopper compact MLA and downstream CUDA kernels require int32 page
        # indices; Ascend accepts the same dtype.
        pages = pages.to(torch.int32)
        device = pages.device
        q_lengths = list(stage.query_lengths) + [1] * decode_padding
        kv_lengths = [history + count for history, count in zip(stage.history_lengths, stage.query_lengths)]
        kv_lengths += [0] * decode_padding
        q_seqlens = torch.tensor(q_lengths, dtype=torch.int32, device=device)
        kv_seqlens = torch.tensor(kv_lengths, dtype=torch.int32, device=device)
        cu_seqlens_q = torch.nn.functional.pad(
            torch.cumsum(q_seqlens, dim=0, dtype=torch.int32), (1, 0))
        q_start_loc = cu_seqlens_q[:-1]
        return NCPCompactAttentionMetadata(
            is_decoding=all(count == 1 for count in q_lengths),
            block_offsets=pages,
            q_start_loc=q_start_loc,
            q_seqlens=q_seqlens,
            kv_seqlens=kv_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_q_seqlen=max(q_lengths) if q_lengths else 0,
        )

    def prepare_metadata(self, stage, block_offsets, page_size, rotary, *, decode_padding=0):
        """Select this clock's requests without replacing global
        StepContext."""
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
        totals = [h + q for h, q in zip(stage.history_lengths, stage.query_lengths) if q > 0]
        if self.compact_cache and totals and max(totals) > pages.shape[1] * page_size:
            raise ValueError('KV history exceeds the supplied page-table capacity.')
        positions_buffer = None
        if self.compact_cache and self._mla_split_enabled():
            # W2 split (variant B): refresh the static positions buffer for
            # this step BEFORE the stage graph call. Padding rows keep the
            # 0 written by the refresh. inv_freq needs no buffer: it is the
            # rotary module's own never-reloaded buffer, already at a stable
            # address the captured projection can keep reading.
            positions_buffer = self._refresh_static_positions(positions)
        if self.compact_cache:
            attention = self._compact_attention_metadata(stage, pages, decode_padding)
        else:
            self._get_attention(device)
            attention = self.attention.build_paged_metadata(stage.history_lengths, stage.query_lengths, pages,
                                                            page_size, decode_padding=decode_padding)
        return NCPMLAMetadata(attention, positions, rotary.inv_freq, rotary.mscale,
                              stage.history_lengths, stage.query_lengths,
                              positions_buffer=positions_buffer)

    def prepare_compact_plan(self, metadata, block_caches):
        if metadata is None or not self.compact_cache:
            return metadata
        pages, _ = self.get_kv_caches(block_caches)
        plan = self.mla_projection.prepare_compact_plan(metadata.attention, pages.size(1),
                                                        metadata.history_lengths, metadata.query_lengths)
        return replace(metadata, compact_plan=plan) if plan is not None else metadata

    def forward(self, q_input, k_input, metadata, block_caches):
        return self._attention_forward(self, q_input, k_input, metadata, block_caches)

    def _forward(self, q_input, k_input, metadata, block_caches):
        execution = _active_piecewise_execution()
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
        weights = self._projection_weights()
        if self.compact_cache:
            if self.content_key_weight is None:
                self.prepare_key_projection()
            latent, scale = self.get_kv_caches(block_caches)
            output = self.mla_projection.forward_compact(
                q_input, k_input, positions, metadata.inv_freq, metadata.attention_factor, weights,
                self.content_key_weight, latent, scale, metadata.attention,
                metadata.history_lengths, metadata.query_lengths, metadata.compact_plan)
            return self.mla_projection.project_output(output.flatten(-2), self.out_proj.weight,
                                                      decoding=metadata.attention.is_decoding)
        query, key, value = self.mla_projection(q_input, k_input, positions, metadata.inv_freq,
                                                metadata.attention_factor, weights)
        self._get_attention(q_input.device)
        k_cache, v_cache = self.get_kv_caches(block_caches)
        output = self.attention(query, key, value, k_cache, v_cache, metadata.attention, inplace=False)
        hidden = output.flatten(-2)
        return self.mla_projection.project_output(hidden, self.out_proj.weight)

    def prepare_norm_gains(self):
        refresh_buffer(self.q_norm, 'gain', self.q_norm.weight + 1.0)
        refresh_buffer(self.kv_norm, 'gain', self.kv_norm.weight + 1.0)
        self.mla_projection.prepare_weights(self._projection_weights())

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
        if page_size not in NCPPrefillChunkPolicy.supported_kernel_block_sizes:
            raise ValueError('NCP text kernel page must be 64, 128 or 256 tokens.')
        c = self.config
        width = page_size // 4 if self.clock == 'concept' else page_size
        prefix = f'ncp_{self.clock}'
        self.compact_cache = self.mla_projection.supports_compact(self.q_down.weight.dtype, c)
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
        self.input_norm = NCPNorm(config.hidden_size, config.layernorm_epsilon, 'zero_centered', dtype, device)
        self.residual_mlp = ResidualMLP()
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
        self.residual_mlp.prepare_weights(
            self.self_attn_output_norm.effective_gain(),
            self.post_norm.effective_gain(),
            self.mlp_output_norm.effective_gain())

    def decode_input_norm(self):
        return SelfMuddInputNorm(self.input_norm.effective_gain(),
                                 3 if isinstance(self.attention, NCPGatedDeltaNet) else 2)

    def forward(self, streams, row_layout, gdn_metadata, mla_metadata, state_caches, block_caches, workspace,
                inputs_normalized=False):
        q, k, v, residual = streams
        is_gdn = isinstance(self.attention, NCPGatedDeltaNet)
        block = 4096 if is_gdn and row_layout.stage != 'predictor' else 2048

        normalized = (q, k, v) if is_gdn else (q, k)
        if not inputs_normalized:
            normalized = self.residual_mlp.normalize_streams(
                normalized, self.input_norm.effective_gain(), block,
                grouped=isinstance(gdn_metadata, GatedDeltaDecodeMetadata))
        q, k = normalized[:2]
        if is_gdn:
            output = self.attention(q, k, normalized[2], gdn_metadata, state_caches, workspace)
        else:
            output = self.attention(q, k, mla_metadata, block_caches)
        norms = (self.self_attn_output_norm, self.post_norm, self.mlp_output_norm)
        gains = tuple(n.effective_gain() for n in norms)
        return self.residual_mlp(output, residual, *gains, self.fc1.weight, self.fc2.weight, block,
                                 prepared_scales=True)
