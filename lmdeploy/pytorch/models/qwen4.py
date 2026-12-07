# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Qwen4 residual data flow follows the Apache-2.0 vLLM and SGLang implementations.

from collections.abc import Iterable
from copy import copy
from dataclasses import replace
from functools import cache
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from packaging.version import Version
from torch import nn
from torch.nn.modules import module as nn_module

from lmdeploy.pytorch.config import QuantizationConfig
from lmdeploy.pytorch.configurations.qwen4 import get_qwen4_quant_config
from lmdeploy.pytorch.distributed import get_dist_manager
from lmdeploy.pytorch.envs import enable_decode_torch_compile
from lmdeploy.pytorch.model_inputs import StepContext, StepContextManager
from lmdeploy.pytorch.nn import build_rotary_embedding_from_config
from lmdeploy.pytorch.nn.gated_delta import GatedDeltaMeta, GatedDeltaMetaBuilder
from lmdeploy.pytorch.nn.moe.blocked_fp8 import FusedMoEBlockedF8
from lmdeploy.pytorch.nn.moe.default import FusedMoE
from lmdeploy.pytorch.nn.norm import RMSNormGated
from lmdeploy.pytorch.qwen4_prefill import LONG_PREFILL_TOKENS, hopper_chunk_gdn, qwen4_prefill_tokens
from lmdeploy.pytorch.weight_loader.model_weight_loader import default_weight_loader, load_weight
from lmdeploy.utils import get_logger
from lmdeploy.vl.constants import Modality

from .patch import get_build_model_context
from .qwen3_5 import Qwen3_5GatedDeltaNet
from .qwen3_5_moe import Qwen3_5MoeSparseMoeBlock, Qwen3_5MoeTopKRouter
from .qwen3_vl import Qwen3VLInputProcessor, Qwen3VLVisionModel
from .qwen4_attention import Qwen4Attention, qsa_decode_graph_geometry, qsa_graph_warmup_lengths
from .qwen4_hc import Qwen4GatedResidual, _sm90
from .qwen4_ple import Qwen4PLE, ple_layer_indices
from .utils.cudagraph import CudaGraphMixin
from .utils.model import DeployModelMixinV1, build_embedding


class Qwen4GatedRMSNorm(RMSNormGated):
    """Keep the Hopper head reduction independent of FLA autotuning."""

    hopper_reference = False

    def forward(self, x, z, residual=None, prenorm=False, residual_in_fp32=False, *, prefill_layout=None):
        """Normalize head activations and apply the sigmoid output gate.

        The Hopper path takes matching BF16 ``[rows, 128]`` tensors and rounds the FP32 gated result to BF16.
        In default mode, ``prefill_layout`` supplies token-to-request indices, cumulative query lengths,
        source slots and the value head count for choosing the reduction per request.
        """
        if (x.is_cuda and torch.version.cuda is not None and not torch.is_grad_enabled()
                and self.activation == 'sigmoid' and self.hidden_size == 128 and self.weight is not None
                and residual is None and not prenorm and not residual_in_fp32):
            from ..kernels.cuda.qwen4_gated_norm import try_sigmoid_rms_norm

            output = try_sigmoid_rms_norm(x, self.weight, z, self.eps, prefill_layout=prefill_layout,
                                          hopper_reference=self.hopper_reference)
            if output is not None:
                return output
        return super().forward(x, z, residual, prenorm, residual_in_fp32)


class Qwen4GatedDeltaNet(Qwen3_5GatedDeltaNet):
    """Add an SM90 compact-state path to packed Gated DeltaNet."""
    norm_cls = Qwen4GatedRMSNorm

    _hopper_chunk_gdn = staticmethod(hopper_chunk_gdn)

    def forward(self, hidden_states, past_key_value, meta, *, is_chunk=False):
        """Apply the recurrent update and return projected packed activations.

        The SM90 path consumes ``[1, tokens, hidden]`` with BF16 convolution history ``[slots, channels, 3]``
        and FP32 recurrent state ``[slots, value_heads, 128, 128]`` in value-by-key order. Scheduler IDs select
        the source and destination slots for each request. Slot zero is read-only. Eligible single-sequence chunks
        use fused input preparation with indexed FLA. Native complete prefills can export intermediate checkpoints.
        """
        if (not _sm90(hidden_states.device) or hidden_states.dtype != torch.bfloat16 or torch.is_grad_enabled()
                or hidden_states.ndim != 3 or hidden_states.shape[0] != 1
                or (self.head_k_dim, self.head_v_dim, self.conv_kernel_size) != (128, 128, 4)):
            return super().forward(hidden_states, past_key_value, meta)

        tokens = hidden_states.shape[1]
        if not (0 < tokens <= 48 or tokens in qwen4_prefill_tokens()):
            return super().forward(hidden_states, past_key_value, meta)

        from ..backends.cuda.gated_delta_rule import CudaCompactGatedDeltaMeta

        if not isinstance(meta, CudaCompactGatedDeltaMeta) or not isinstance(past_key_value, tuple):
            return super().forward(hidden_states, past_key_value, meta)
        if tokens > 48 and (meta.is_decoding or (self.num_k_heads, self.num_v_heads) != (16, 32)):
            return super().forward(hidden_states, past_key_value, meta)
        ids = meta.ssm_state_meta
        prefill = meta.ssm_prefill_meta
        if ids.runtime_is_auxiliary or ids.output_state_ids.shape[1] != 1:
            return super().forward(hidden_states, past_key_value, meta)
        chunk_gdn = None
        if not meta.is_decoding:
            if is_chunk:
                if (prefill.checkpoint_ids is not None or tokens < LONG_PREFILL_TOKENS.start or tokens % 64
                        or prefill.cu_seqlens.numel() != 2 or self.conv1d.causal_conv1d_func.activation != 'silu'):
                    return super().forward(hidden_states, past_key_value, meta)
            else:
                if prefill.use_indexed_gdn:
                    return super().forward(hidden_states, past_key_value, meta)
                chunk_gdn = self._hopper_chunk_gdn()
                if chunk_gdn is None:
                    return super().forward(hidden_states, past_key_value, meta)

        conv, state = past_key_value[:2]
        taps = self.conv1d.weight[:, 0]
        if (self.conv1d.bias is not None or taps.dtype != torch.bfloat16 or not taps.is_contiguous()
                or conv.dtype != torch.bfloat16 or conv.shape[1:] != (self.conv_dim, 3)
                or state.dtype != torch.float32 or state.shape[1:] != (self.num_v_heads, 128, 128)
                or state.stride()[1:] != (128 * 128, 128, 1) or conv.shape[0] != state.shape[0]
                or not taps.device == conv.device == state.device == hidden_states.device
                or ids.input_state_ids.device != hidden_states.device):
            return super().forward(hidden_states, past_key_value, meta)

        from ..kernels.cuda import qwen4_gated_delta as gdn

        x = self.in_proj_qkv(hidden_states)[0]
        z = self.in_proj_z(hidden_states).unflatten(-1, (-1, self.head_v_dim))
        b, a = self.fix_ba_ordering(self.in_proj_ba(hidden_states))
        a, b = a[0], b[0]
        source, dest = ids.input_state_ids, ids.output_state_ids[:, 0]
        if meta.is_decoding:
            filtered = gdn.decode_conv(x, taps, conv, source, dest)
            core = gdn.decode_recurrent(filtered, a, b, self.A_log, self.dt_bias, state, source, dest,
                                        self.num_k_heads, self.num_v_heads)
        elif is_chunk:
            from ..kernels.cuda.causal_conv1d import _export_conv_history
            from ..kernels.cuda.indexed_chunk_gated_delta import indexed_chunk_gated_delta_rule
            from ..kernels.cuda.indexed_chunk_state import _is_h200

            # The wide FLA output kernel addresses one Q/K head per value-head group.
            grouped_qk = tokens in (4032, 4096) and _is_h200(x.device)
            prepared = gdn.indexed_prefill_inputs(x, taps, conv, source, a, b, self.get_A_log_exp(), self.dt_bias,
                                                  grouped_qk=grouped_qk)
            export = _export_conv_history(self.conv_dim, 4, x.dtype, x.stride(0), conv.stride(), source.dtype, False)
            export(x.T, conv, source, dest, prefill.cu_seqlens, None, None)
            core = indexed_chunk_gated_delta_rule(
                *prepared, state, source, dest, state_v_first=True, cu_seqlens=prefill.cu_seqlens,
                chunk_indices=prefill.chunk_indices, chunk_offsets=prefill.chunk_offsets, prefer_wide_output=True)
        else:
            from ..backends.cuda.gated_delta_rule import _state_scatter, _state_select
            from ..kernels.cuda.causal_conv1d import _export_conv_history

            cu_seqlens = prefill.cu_seqlens
            q, k, v = gdn.prefill_qkv(x, taps, conv, cu_seqlens, prefill.seq_idx, source,
                                      self.num_k_heads, self.num_v_heads)
            decay, beta = gdn.prefill_gates(a, b, self.A_log, self.dt_bias)
            units = state.unsqueeze(1)
            offsets = torch.zeros_like(source)
            initial = _state_select(units, source, offsets)
            checkpoints = None
            checkpoint_kwargs = {}
            if prefill.needs_interior_checkpoint:
                if not prefill.checkpoint_interval:
                    raise ValueError('Native Qwen4 GDN checkpoints require a periodic export plan.')
                requests = prefill.checkpoint_requests
                checkpoints = state.new_empty((requests.numel(), *state.shape[1:]))
                checkpoint_kwargs = dict(state_checkpoints=checkpoints,
                                         checkpoint_cu_starts=prefill.checkpoint_cu_starts,
                                         checkpoint_every_n_tokens=prefill.checkpoint_interval)
            # Use the public SM90 dispatcher. For sparse batches it selects
            # the CP scan, whose rounding differs from the non-CP scan.
            core, final = chunk_gdn(q, k, v, decay, beta, initial_state=initial, cu_seqlens=cu_seqlens.int(),
                                    output_final_state=True, backend='flashinfer', **checkpoint_kwargs)
            # Export after preparing both outputs. An output can alias its
            # request's input slot, and slot zero is read-only.
            has_checkpoints = checkpoints is not None
            export = _export_conv_history(self.conv_dim, 4, x.dtype, x.stride(0), conv.stride(), source.dtype,
                                          has_checkpoints)
            export(x.T, conv, source, dest, cu_seqlens, prefill.checkpoint_ids if has_checkpoints else None,
                   prefill.checkpoint_offsets if has_checkpoints else None)
            valid = (source >= 0) & (source < state.size(0)) & (dest > 0) & (cu_seqlens.diff() > 0)
            _state_scatter(units, dest, offsets.masked_fill(~valid, -1), final)
            if has_checkpoints:
                rows = requests.clamp_min(0)
                checkpoint_dest = prefill.checkpoint_ids[rows]
                checkpoint_source = source[rows]
                valid = ((requests >= 0) & (checkpoint_source >= 0) & (checkpoint_source < state.size(0))
                         & (checkpoint_dest > 0) & (checkpoint_dest != checkpoint_source)
                         & (checkpoint_dest != dest[rows]))
                _state_scatter(units, checkpoint_dest.masked_fill(~valid, -1), torch.zeros_like(requests), checkpoints)

        prefill_layout = None
        if prefill is not None and not is_chunk:
            prefill_layout = prefill.seq_idx, prefill.cu_seqlens, source, self.num_v_heads
        normed = self.norm(core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim),
                           prefill_layout=prefill_layout)
        return self.out_proj(normed.reshape(z.shape).flatten(-2))


class Qwen4MoeTopKRouter(Qwen3_5MoeTopKRouter):
    """Use the lowest expert ID to break ties in the softmax scores."""

    @staticmethod
    @cache
    def _sm90_router(device: torch.device):
        if torch.version.cuda is None or torch.cuda.get_device_capability(device) != (9, 0):
            return None
        import triton

        # Older Gluon releases cannot infer all layouts in the warp reshape.
        if Version(triton.__version__) < Version('3.7.0'):
            return None
        from lmdeploy.pytorch.kernels.cuda.moe.qwen4_router import qwen4_topk_softmax

        return qwen4_topk_softmax

    def forward(self, hidden_states):
        """Route packed tokens and renormalize their top-k scores.

        Return FP32 softmax scores of shape ``[tokens, num_experts]`` and selected weights and IDs of shape
        ``[tokens, top_k]``. The native SM90 softmax schedule handles BF16 logits with 256 experts and top-8.
        """
        if (hidden_states.is_cuda and hidden_states.dtype == self.weight.dtype == torch.bfloat16
                and (self.num_experts, self.top_k) == (256, 8)):
            router = self._sm90_router(hidden_states.device)
            if router is not None:
                logits = F.linear(hidden_states.reshape(-1, self.hidden_dim), self.weight)
                return router(logits)
        return super().forward(hidden_states)

    def _route(self, scores):
        if scores.is_cuda and (self.num_experts, self.top_k) == (256, 8):
            from lmdeploy.pytorch.kernels.cuda.moe.route_single_group import fused_single_group_topk_router

            return fused_single_group_topk_router(scores, None, num_experts=self.num_experts,
                                                  top_k=self.top_k, routed_scaling_factor=1.0)

        weights, indices = scores.sort(dim=-1, descending=True, stable=True)
        weights = weights[:, :self.top_k]
        return weights / weights.sum(dim=-1, keepdim=True), indices[:, :self.top_k]


class Qwen4SparseMoeBlock(Qwen3_5MoeSparseMoeBlock):
    """Keep the shared-expert contribution in FP32 until HC writes it back."""

    router_cls = Qwen4MoeTopKRouter

    def __init__(self, config, layer_idx, dtype=None, device=None, prefix='', is_tp=True):
        super().__init__(config, layer_idx, dtype, device, prefix, is_tp)
        experts = self.experts
        if type(experts) is not FusedMoE:
            return
        # Qwen4 BF16 checkpoints provide full TP1 tensors, which go through
        # the selected layout's loader even when weights are refreshed.
        experts.gate_up.weight.weight_loader = default_weight_loader
        experts.down.weight.weight_loader = default_weight_loader
        weight = experts.gate_up.weight
        if (weight.dtype == torch.bfloat16 and _sm90(weight.device) and experts.tp == experts.ep_size == 1
                and experts.expert_list is None and experts.act_func is None
                and experts.gate_up.bias is None and experts.down.bias is None
                and (self.num_experts, self.top_k, self.hidden_dim, self.ffn_dim) == (256, 8, 2048, 512)):
            from ..backends.cuda.moe.default import TritonFusedMoEImpl
            from ..backends.cuda.moe.qwen4_bf16 import Qwen4Bf16MoEImpl, has_flashinfer_moe

            if type(experts.impl) is TritonFusedMoEImpl and has_flashinfer_moe():
                experts.impl = Qwen4Bf16MoEImpl(self.top_k, self.num_experts)
                weight.weight_loader = experts.impl.load_gate_up

    def process_weights_after_loading(self):
        """Select the Hopper FP8 arithmetic using the loaded expert layout."""
        experts = self.experts
        if type(experts) is not FusedMoEBlockedF8 or not _sm90(experts.gate_up.weight.device):
            return

        import triton

        from ..backends.cuda.moe.blocked_fp8 import TritonFusedMoEBlockedF8Impl

        impl = experts.impl
        if type(impl) is not TritonFusedMoEBlockedF8Impl:
            return
        w1, w2 = experts.gate_up.weight, experts.down.weight
        s1, s2 = experts.gate_up.weight_scale_inv, experts.down.weight_scale_inv
        impl.use_qwen4_fp8 = (
            Version(triton.__version__) >= Version('3.7.0') and 'H200' in torch.cuda.get_device_name(w1.device)
            and experts.tp == experts.ep_size == 1 and experts.expert_list is None and experts.act_func is None
            and experts.gate_up.bias is None and experts.down.bias is None
            and impl.block_size == 128 and impl.scale_fmt is None and impl.top_k == 8
            and not impl.renormalize and not impl.fp32_acc and impl.output_scale == 1.0
            and w1.dtype == w2.dtype == torch.float8_e4m3fn and s1.dtype == s2.dtype == torch.float32
            and w1.shape == (256, 1024, 2048) and w2.shape == (256, 2048, 512)
            and s1.shape == (256, 8, 16) and s2.shape == (256, 16, 4))
        if impl.use_qwen4_fp8 and self.layer_idx == 0:
            get_logger('lmdeploy').info('Using Qwen4 H200 FP8 experts for short batches and complete long prefills.')

    def forward(self, hidden_states: torch.Tensor):
        """Return the FP32 expert sum with the input shape restored.

        Each token's shared expert uses one sigmoid gate broadcast over the hidden features. The caller applies the HC
        residual writeback to this FP32 result before rounding to the residual dtype.
        """
        shape = hidden_states.shape
        hidden_states = hidden_states.flatten(0, -2)
        _, topk_weights, topk_ids = self.gate(hidden_states)
        routed = self.experts(hidden_states, topk_weights, topk_ids)
        shared = self.shared_expert(hidden_states)
        gate = self.shared_expert_gate(hidden_states)
        if (routed.shape == shared.shape == hidden_states.shape and gate.shape == (routed.shape[0], 1)
                and routed.numel() > 0 and routed.dtype == shared.dtype == gate.dtype == torch.bfloat16
                and routed.device == shared.device == gate.device and _sm90(routed.device)
                and routed.is_contiguous() and shared.is_contiguous() and gate.is_contiguous()
                and not torch.is_grad_enabled()):
            from ..kernels.cuda.qwen4_hc import hc_shared_moe_combine

            return hc_shared_moe_combine(routed, shared, gate).reshape(shape)
        return torch.addcmul(routed.float(), shared.float(), gate.float().sigmoid()).reshape(shape)


class Qwen4DecoderLayer(nn.Module):
    """Apply PLE, hybrid attention and routed MoE updates to the four residual
    streams."""
    def __init__(self, config, layer_idx: int, dtype: torch.dtype, device: torch.device,
                 prefix: str, ple_embedding_dtype: torch.dtype | None, *, hopper_reference: bool = False):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_linear_attention = config.layer_types[layer_idx] == 'linear_attention'
        if self.is_linear_attention:
            self.linear_attn = Qwen4GatedDeltaNet(config,
                                                  layer_idx,
                                                  dtype=dtype,
                                                  device=device,
                                                  output_gate_activation=config.output_gate_type)
            self.linear_attn.norm.hopper_reference = hopper_reference
        else:
            self.self_attn = Qwen4Attention(config, dtype=dtype, device=device, hopper_reference=hopper_reference)

        self.ple = None
        if ple_embedding_dtype is not None:
            self.ple = Qwen4PLE(config, layer_idx, dtype, device, embedding_dtype=ple_embedding_dtype)

        # The embedding split and PLE addition start a fresh HC read. Other
        # reads have the four-tile reduction of the preceding residual update.
        self.attn_hyper_connection = Qwen4GatedResidual(config, dtype, device,
                                                       tiled_norm=layer_idx > 0 and self.ple is None)
        self.mlp_hyper_connection = Qwen4GatedResidual(config, dtype, device, tiled_norm=True)
        self.mlp = Qwen4SparseMoeBlock(config, layer_idx, dtype, device, prefix=f'{prefix}.mlp', is_tp=False)

    def forward(self, residual: torch.Tensor, input_ids: torch.Tensor, context: StepContext,
                rotary_pos_emb: tuple[torch.Tensor, torch.Tensor], gated_delta_meta: GatedDeltaMeta,
                attn_metadata: Any, *, normalized: torch.Tensor | None = None,
                next_hc: Qwen4GatedResidual | None = None, fuse_hc: bool = False
                ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Mix streams for each sublayer and inject its output back into the
        residual."""
        if self.ple is not None:
            residual = self.ple(residual, input_ids, context)
            normalized = None

        attn_hc = self.attn_hyper_connection
        mlp_hc = self.mlp_hyper_connection
        attn_input, injection = (attn_hc.mix(residual) if normalized is None
                                 else attn_hc.mix(residual, normalized=normalized))
        if self.is_linear_attention:
            state = context.named_state_caches
            past_state = (state.layer('state_0', self.layer_idx), state.layer('state_1', self.layer_idx))
            attn_output = self.linear_attn(attn_input, past_state, gated_delta_meta, is_chunk=context.is_chunk)
        else:
            attn_output = self.self_attn(attn_input, rotary_pos_emb, attn_metadata)
        if fuse_hc:
            residual, normalized = attn_hc.combine_and_normalize(residual, attn_output, injection, mlp_hc)
        else:
            residual = attn_hc.combine(residual, attn_output, injection)
            normalized = None

        mlp_input, injection = (mlp_hc.mix(residual) if normalized is None
                                else mlp_hc.mix(residual, normalized=normalized))
        mlp_output = self.mlp(mlp_input)
        if next_hc is not None:
            return mlp_hc.combine_and_normalize(residual, mlp_output, injection, next_hc)
        return mlp_hc.combine(residual, mlp_output, injection)


class Qwen4TextModel(nn.Module):
    """Qwen4 text decoder with shared token positions and per-layer state."""
    def __init__(self, config, dtype: torch.dtype, device: torch.device, fp8: bool, *, hopper_reference: bool = False):
        super().__init__()
        self.hc_count = config.hc_count
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.embed_tokens = build_embedding(config.vocab_size, config.hidden_size, config.pad_token_id, dtype, device)

        ple_layers = set(ple_layer_indices(config))
        ple_dtype = torch.float8_e4m3fn if fp8 else dtype
        self.layers = nn.ModuleList(
            Qwen4DecoderLayer(config, i, dtype, device, f'model.language_model.layers.{i}',
                              ple_dtype if i in ple_layers else None, hopper_reference=hopper_reference)
            for i in range(config.num_hidden_layers))
        self.hyper_connection_mixer = Qwen4GatedResidual(config, dtype, device, use_combine=False, tiled_norm=True)
        self.rotary_emb = build_rotary_embedding_from_config(config, device=device)
        self.gated_delta_meta_builder = GatedDeltaMetaBuilder()

    def forward(self,
                input_ids: torch.Tensor,
                position_ids: torch.Tensor,
                context: StepContext,
                attn_metadata: Any,
                inputs_embeds: torch.Tensor | None = None,
                mrope_position_ids: torch.Tensor | None = None):
        """Expand the embeddings into residual streams and collapse them with
        the final mixer."""
        hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if mrope_position_ids is not None:
            position_ids = mrope_position_ids.unsqueeze(1)
        cos, sin = self.rotary_emb(hidden_states, position_ids)
        rotary_pos_emb = (cos[0], sin[0])
        gated_delta_meta = self.gated_delta_meta_builder(input_ids.numel(), self.conv_kernel_size,
                                                         context.state_offsets, attn_metadata)

        residual = torch.cat([hidden_states] * self.hc_count, dim=-1)
        layer_args = input_ids, context, rotary_pos_emb, gated_delta_meta, attn_metadata
        use_fused_hc = False
        if (residual.dtype == torch.bfloat16 and residual.size(-1) == 8192
                and not torch.is_grad_enabled() and _sm90(residual.device)):
            tokens = input_ids.numel()
            short_decode = 0 < tokens <= 16 and context.global_is_decoding()
            long_prefill = not context.is_decoding and not context.is_dummy and tokens in qwen4_prefill_tokens(context)
            # The fused path carries an optional normalized value between layers.
            # Hooks and replaced forwards still see the original tensor-only call.
            use_fused_hc = (
                (short_decode or long_prefill)
                and not (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks)
                and all(type(layer) is Qwen4DecoderLayer and 'forward' not in vars(layer)
                        and not (layer._forward_hooks or layer._forward_pre_hooks) for layer in self.layers))

        normalized = None
        mixer = self.hyper_connection_mixer
        if use_fused_hc:
            for i, layer in enumerate(self.layers):
                next_hc = mixer
                if i + 1 < len(self.layers):
                    next_layer = self.layers[i + 1]
                    # PLE changes the residual before the following HC read.
                    next_hc = next_layer.attn_hyper_connection if next_layer.ple is None else None
                if next_hc is None:
                    residual = layer(residual, *layer_args, normalized=normalized, fuse_hc=True)
                    normalized = None
                else:
                    residual, normalized = layer(residual, *layer_args, normalized=normalized, next_hc=next_hc,
                                                 fuse_hc=True)
        else:
            for layer in self.layers:
                residual = layer(residual, *layer_args)
        hidden_states, _ = mixer.mix(residual) if normalized is None else mixer.mix(residual, normalized=normalized)
        return hidden_states


class _WeightTarget(NamedTuple):
    """Map a checkpoint key to its parameter and optional projection or expert
    shard."""
    parameter: str
    shard_id: str | int | None = None
    expert_id: int | None = None


_STACKED_LINEAR_WEIGHTS = {
    '.linear_attn.in_proj_ba.weight': (('.linear_attn.in_proj_b.weight', 'b'), ('.linear_attn.in_proj_a.weight', 'a')),
    '.mlp.shared_expert.gate_up_proj.weight': (('.mlp.shared_expert.gate_proj.weight', 0),
                                              ('.mlp.shared_expert.up_proj.weight', 1)),
}
_EXPERT_PROJECTIONS = {
    'gate_up': (('gate_proj', 'gate'), ('up_proj', 'up')),
    'down': (('down_proj', 'down'), ),
}


class Qwen4ImageInputProcessor(Qwen3VLInputProcessor):
    """Validate image spans before constructing scheduler inputs."""

    def preprocess_input(self, input_ids, input_multimodals=None, **kwargs):
        if input_multimodals and any(item.get('modality') != Modality.IMAGE for item in input_multimodals):
            raise ValueError('Qwen4 supports image inputs only.')
        return super().preprocess_input(input_ids, input_multimodals, **kwargs)

    def _make_image_mm_data(self, input_mm):
        grid = input_mm['image_grid_thw']
        if grid.shape != (3,):
            raise ValueError('Qwen4 requires one THW grid per image.')
        t, h, w = grid.tolist()
        start, end = input_mm['offset']
        if t != 1 or h <= 0 or w <= 0 or h % 2 or w % 2 or end - start != h * w // 4:
            raise ValueError('Qwen4 image span must match its spatially merged THW grid.')
        vision = self.config.vision_config
        patch_width = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
        if input_mm['pixel_values'].shape != (h * w, patch_width):
            raise ValueError('Qwen4 image patch tensor must match its THW grid.')
        data = super()._make_image_mm_data(input_mm)
        # Keep the small grid on the host for visual batching and interpolation.
        data.meta['grid_thw'] = (t, h, w)
        return data


class Qwen4MoeForConditionalGeneration(nn.Module, DeployModelMixinV1, CudaGraphMixin):
    """Qwen4 image and text inference with Gated DeltaNet and QSA."""

    cudagraph_exact_batch_sizes = (1, 2, 3, 4)
    _max_exact_decode_graph_batch_size = 32
    _max_short_graphs_per_new_batch = 8
    _extra_graph_headroom_bytes = 512 * 1024**2

    def __init__(self,
                 config,
                 ctx_mgr: StepContextManager,
                 dtype: torch.dtype = torch.bfloat16,
                 device: torch.device | None = None):
        super().__init__()
        if dtype != torch.bfloat16 or get_dist_manager().current_context().dist_config.world_size != 1:
            raise ValueError('Qwen4 requires BF16 activations on a single CUDA device.')
        if get_build_model_context().enable_return_routed_experts:
            raise ValueError('Qwen4 does not yet support returning routed expert IDs.')

        self.config = config
        self.ctx_mgr = ctx_mgr
        quant_config = get_qwen4_quant_config(config)
        text_config = copy(getattr(config, 'text_config', config))
        text_config.quantization_config = quant_config
        self.numerics = getattr(config, 'lmdeploy_qwen4_numerics', 'default')
        if self.numerics not in ('default', 'hopper_reference'):
            raise ValueError('lmdeploy_qwen4_numerics must be default or hopper_reference.')
        hopper_reference = self.numerics == 'hopper_reference'
        if hopper_reference and (device is None or not _sm90(torch.device(device))
                                 or text_config.linear_value_head_dim != 128):
            raise ValueError('Qwen4 hopper_reference requires an NVIDIA SM90 GPU and 128-wide GDN value heads.')
        self.fp8 = quant_config is not None
        self.num_experts = text_config.num_experts
        self.qsa_ratio = text_config.indexer_compress_ratio
        self.qsa_budget = text_config.indexer_budget
        self.model = Qwen4TextModel(text_config, dtype, device, fp8=self.fp8, hopper_reference=hopper_reference)
        self.lm_head = self.build_lm_head(text_config.hidden_size, text_config.vocab_size, dtype=dtype, device=device)
        self.visual = None
        self.input_processor = None
        vision_config = getattr(config, 'vision_config', None)
        if vision_config is not None and not get_build_model_context().language_model_only:
            if (vision_config.spatial_merge_size != 2 or vision_config.out_hidden_size != text_config.hidden_size
                    or getattr(vision_config, 'deepstack_visual_indexes', None)):
                raise ValueError('Unsupported Qwen4 vision geometry. Expected a 2x2 merge and no DeepStack.')
            self.visual = Qwen3VLVisionModel(vision_config, dtype=dtype, device=device, prefix='model.visual',
                                            norm_eps=text_config.rms_norm_eps, qwen4_numerics=True)
            self.input_processor = Qwen4ImageInputProcessor(config, dtype)
        self._pending_weights: dict[str, _WeightTarget] | None = None
        if hopper_reference:
            get_logger('lmdeploy').info('Qwen4 numeric mode: hopper_reference')

    @classmethod
    def update_quant_config(cls, quant_config: QuantizationConfig | None):
        """Apply blocked FP8 GEMMs only to routed experts in the official FP8
        checkpoint."""
        if quant_config is not None and quant_config.quant_method == 'fp8':
            # Only the routed expert GEMMs use LMDeploy's blocked-FP8 backend.
            # The PLE module owns its separately quantized embedding table.
            return replace(quant_config, fp8_quant_scope='moe_only', ignored_layers=[])
        return quant_config

    def get_input_embeddings(self):
        """Return the text token embedding shared by the decoder layers."""
        return self.model.embed_tokens

    def get_input_processor(self):
        """Return the PyTorch image input processor when the tower is
        enabled."""
        return self.input_processor

    def get_decode_warmup_variants(self, batch_size: int | None = None) -> tuple[dict, ...]:
        """Keep BS1/2 warmup and materialize the other buckets on demand."""
        if batch_size is not None and batch_size > 2:
            return ({},)
        return ({}, *(dict(qsa_warmup_len=length) for length in qsa_graph_warmup_lengths(self.qsa_ratio,
                                                                                       self.qsa_budget)))

    def get_cudagraph_exact_batch_sizes(self, cache_config) -> list[int]:
        """Allow larger exact shapes only when the engine config selects them."""
        sizes = cache_config.cudagraph_capture_batch_sizes
        if sizes is None:
            sizes = self.cudagraph_exact_batch_sizes
        limit = min(cache_config.max_batches, self._max_exact_decode_graph_batch_size)
        return [size for size in sizes if size <= limit]

    def _decode_graph_geometry(self, context: StepContext, qsa_warmup_len: int | None):
        max_kv_len = context.max_kv_seqlen
        if qsa_warmup_len is not None:
            if not context.is_dummy:
                raise ValueError('A Qwen4 QSA graph warmup length requires dummy inputs.')
            max_kv_len = qsa_warmup_len
        return qsa_decode_graph_geometry(max_kv_len, context.cache_config, self.qsa_ratio, self.qsa_budget)

    def support_cuda_graph(self, input_ids, qsa_warmup_len=None, inputs_embeds=None, **kwargs):
        """Capture exact single-token decode with bounded QSA geometry."""
        context = self.ctx_mgr.current_context()
        if (inputs_embeds is not None or not context.is_decoding or context.dp_meta is not None
                or context.enable_microbatch or context.max_q_seqlen != 1 or enable_decode_torch_compile):
            return False
        compact = context.ssm_state_meta
        if (compact is None or compact.runtime_is_auxiliary or compact.partial_bank
                or compact.output_state_ids.shape[1] != 1 or context.ssm_prefill_meta is not None):
            return False
        batch_size = context.q_seqlens.numel()
        # Padding would also change the GEMM/MoE input shape for real requests.
        if (input_ids.numel() != batch_size
                or batch_size not in self.get_cudagraph_exact_batch_sizes(context.cache_config)):
            return False
        geometry = self._decode_graph_geometry(context, qsa_warmup_len)
        return geometry is not None and geometry.fits_workspace(batch_size, self.qsa_budget // self.qsa_ratio)

    def can_capture_cudagraph(self, graph_key, captured_keys, device):
        """Admit a new graph before executing the stateful capture warmup."""
        batch_size, _, _, _, _, *score_width = graph_key
        if batch_size <= 2 and (not score_width or self.ctx_mgr.current_context().is_dummy):
            return True
        logger = get_logger('lmdeploy')
        if not score_width:
            short_graphs = sum(key[0] == batch_size and len(key) == len(graph_key) for key in captured_keys)
            if short_graphs >= self._max_short_graphs_per_new_batch:
                logger.debug('Qwen4 CUDA graph short bucket limit reached: key=%s', graph_key)
                return False
        # Leave the normal eager runtime reserve in place. This check happens
        # only for a missing key, before any forward writes live cache state.
        free, total = torch.cuda.mem_get_info(device)
        if free < total // 10 + self._extra_graph_headroom_bytes:
            logger.debug('Qwen4 CUDA graph memory budget exceeded: key=%s free_bytes=%d', graph_key, free)
            return False
        return True

    def get_cudagraph_extra_key(self, qsa_warmup_len=None, **kwargs):
        """Add QSA buffer geometry to the runner's batch-based capture key."""
        return self._decode_graph_geometry(self.ctx_mgr.current_context(), qsa_warmup_len).key

    def make_buffers_cudagraph(self, graph_meta, input_ids, position_ids, past_key_values, attn_metadata,
                               inputs_embeds, qsa_warmup_len=None, mrope_position_ids=None):
        """Allocate exact-batch decode buffers bounded by the QSA KV bucket.

        The warmup length sizes the QSA metadata during dummy capture. A live cache miss uses its own geometry.
        """
        context = self.ctx_mgr.current_context()
        if graph_meta.max_batchs != context.q_seqlens.numel() or graph_meta.max_tokens != input_ids.numel():
            raise ValueError('Qwen4 full CUDA graphs require an exact decode batch size.')
        geometry = self._decode_graph_geometry(context, qsa_warmup_len)
        if geometry is None:
            raise ValueError('Qwen4 CUDA graph requires a supported QSA bucket.')
        page_size = graph_meta.block_size
        graph_meta.num_blocks = min(graph_meta.num_blocks, (geometry.kv_capacity + page_size - 1) // page_size)
        # Supply the bucket to the operator metadata builder only. The live
        # dummy context stays at length one and later binds invalid slots.
        build_context = context if qsa_warmup_len is None else replace(context, max_kv_seqlen=qsa_warmup_len)
        with self.ctx_mgr.context(build_context):
            return super().make_buffers_cudagraph(graph_meta, input_ids, position_ids, past_key_values,
                                                  attn_metadata, inputs_embeds)

    def fill_buffers_cudagraph(self, graph_meta, input_ids, position_ids, past_key_values, attn_metadata,
                               inputs_embeds, qsa_warmup_len=None, mrope_position_ids=None):
        """Stage live block offsets and scheduler state IDs for replay.

        Check that the live KV length fits the captured page capacity before slicing the block table to the number of
        columns allocated at capture.
        """
        context = self.ctx_mgr.current_context()
        if context.max_kv_seqlen > graph_meta.num_blocks * graph_meta.block_size:
            raise ValueError('Qwen4 CUDA graph block table cannot cover the live KV length.')
        metadata = copy(attn_metadata)
        # The scheduler can reserve extra pages. Only unused columns are
        # omitted, and the original table is kept for the eager path.
        metadata.block_offsets = attn_metadata.block_offsets[:, :graph_meta.num_blocks]
        padded = super().fill_buffers_cudagraph(graph_meta, input_ids, position_ids, past_key_values, metadata,
                                                inputs_embeds,
                                                mrope_position_ids=mrope_position_ids,
                                                state_ids=context.state_offsets)
        padded.pop('state_ids')
        return padded

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor, attn_metadata: Any,
                past_key_values=None, inputs_embeds: torch.Tensor | None = None,
                qsa_warmup_len: int | None = None, mrope_position_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Run a packed token batch with the current scheduler context."""
        if inputs_embeds is not None and self.visual is None:
            raise ValueError('Qwen4 text-only mode requires token IDs.')
        return self.model(input_ids, position_ids, self.ctx_mgr.current_context(), attn_metadata,
                          inputs_embeds=inputs_embeds, mrope_position_ids=mrope_position_ids)

    def _embed_images(self, images, context: StepContext):
        """Encode packed patches and replace exactly their prompt rows."""
        grid_thw = torch.tensor([image.meta['grid_thw'] for _, image in images], device='cpu')
        inputs_embeds = self.get_input_embeddings()(context.input_ids)
        pixels = torch.cat([image.data for _, image in images]).to(inputs_embeds)
        freqs = self.visual.rot_pos_emb(grid_thw).repeat(1, 2)
        pos_embeds = self.visual.fast_pos_embed_interpolate(grid_thw.tolist())
        patch_lengths = grid_thw.prod(dim=-1)
        cu_seqlens = patch_lengths.cumsum(dim=0, dtype=torch.int32).to(pixels.device)
        attention_kwargs = {'fa3_max_seqlen': int(patch_lengths.max())} if self.visual.use_fa3 else {}
        image_embeds, _ = self.visual(pixels,
                                      cu_seqlens=cu_seqlens,
                                      rotary_pos_emb=(freqs.cos().to(pixels), freqs.sin().to(pixels)),
                                      pos_embeds=pos_embeds,
                                      **attention_kwargs)
        # Image spans use absolute request indices. Convert to packed indices
        # after subtracting the cached/chunked history of each request.
        packed_starts = context.q_start_loc - (context.kv_seqlens - context.q_seqlens)
        rows = torch.cat([torch.arange(image.start, image.end, device=pixels.device) + packed_starts[request]
                          for request, image in images])
        inputs_embeds.index_copy_(1, rows, image_embeds.to(inputs_embeds).unsqueeze(0))
        return inputs_embeds

    def prepare_inputs_for_generation(self, past_key_values, inputs_embeds=None, context: StepContext = None):
        """Supply packed input IDs and any image-projected embeddings."""
        if inputs_embeds is not None or context.input_embeddings is not None:
            raise ValueError('Qwen4 does not support external input embeddings.')
        images = [(index, item) for index, request in enumerate(context.input_multimodals or ())
                  for item in request.get('mm_data', ())]
        if images:
            if self.visual is None or context.mrope_position_ids is None:
                raise ValueError('Qwen4 image inputs require the vision tower and multimodal RoPE.')
            inputs_embeds = self._embed_images(images, context)
        # PLE hashes the unmodified IDs. The rotary tables feed both the main
        # QSA and its indexer, while the step metadata owns the cache slots.
        return dict(input_ids=context.input_ids, position_ids=context.position_ids, attn_metadata=context.attn_metadata,
                    past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                    mrope_position_ids=context.mrope_position_ids)

    def _weight_targets(self):
        """Expand fused LMDeploy parameters into the keys expected in the
        checkpoint stream."""
        targets = {}
        for name, _ in self.named_parameters():
            if '.ple.' in name:
                continue
            if '.mlp.experts.' in name:
                prefix, kind = name.split('.mlp.experts.', 1)
                projection, field = kind.split('.')
                prefix += '.mlp.experts'
                if self.fp8:
                    for i in range(self.num_experts):
                        for checkpoint_proj, shard in _EXPERT_PROJECTIONS[projection]:
                            targets[f'{prefix}.{i}.{checkpoint_proj}.{field}'] = _WeightTarget(name, shard, i)
                else:
                    checkpoint_proj = {'gate_up': 'gate_up_proj', 'down': 'down_proj'}[projection]
                    targets[f'{prefix}.{checkpoint_proj}'] = _WeightTarget(name)
                continue

            for suffix, shards in _STACKED_LINEAR_WEIGHTS.items():
                if name.endswith(suffix):
                    prefix = name.removesuffix(suffix)
                    for checkpoint_suffix, shard in shards:
                        targets[prefix + checkpoint_suffix] = _WeightTarget(name, shard)
                    break
            else:
                if name != 'lm_head.weight' or not getattr(self.config, 'tie_word_embeddings', False):
                    targets[name] = _WeightTarget(name)
        return targets

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """Stream one checkpoint shard, preserving its source dtypes."""
        if self._pending_weights is None:
            self._pending_weights = self._weight_targets()
        params = dict(self.named_parameters())

        for name, weight in weights:
            if name.startswith(('model.visual.', 'visual.')):
                if self.visual is None:
                    continue
                name = name.removeprefix('model.')
            if name.startswith('mtp.'):
                continue
            if name.startswith('model.language_model.'):
                name = 'model.' + name.removeprefix('model.language_model.')
            if name == 'lm_head.weight' and getattr(self.config, 'tie_word_embeddings', False):
                continue
            if '.ple.' in name:
                module, key = name.split('.ple.', 1)
                self.get_submodule(module + '.ple').load_weight(key, weight)
                continue

            target = self._pending_weights.get(name)
            if target is None:
                raise ValueError(f'Unexpected or duplicate Qwen4 checkpoint tensor: {name}')
            param = params[target.parameter]
            if name.startswith('visual.'):
                # The official FP8 export also stores the entire tower in BF16.
                # At TP1 even its packed QKV tensors match the checkpoint layout.
                if weight.dtype != torch.bfloat16 or weight.shape != param.shape:
                    raise ValueError(f'{name} must be BF16 with shape {tuple(param.shape)}; '
                                     f'got {weight.dtype} and {tuple(weight.shape)}.')
                default_weight_loader(param, weight)
            elif target.expert_id is not None:
                if weight.dtype != param.dtype:
                    raise ValueError(f'{name} must have dtype {param.dtype}, got {weight.dtype}.')
                # TP1 stores one expert per row. Gate and up each own half of the fused projection.
                expected_shape = param.shape[1:]
                if target.shard_id in ('gate', 'up'):
                    expected_shape = (expected_shape[0] // 2, *expected_shape[1:])
                if weight.shape != expected_shape:
                    raise ValueError(f'{name} must have shape {tuple(expected_shape)}, got {tuple(weight.shape)}.')
                load_weight(param, weight, expert_id=target.expert_id, shard_id=target.shard_id)
            else:
                if weight.dtype not in (torch.bfloat16, torch.float32):
                    raise ValueError(f'{name} must have BF16 or FP32 storage, got {weight.dtype}.')
                if target.shard_id is not None:
                    load_weight(param, weight, shard_id=target.shard_id)
                else:
                    load_weight(param, weight)
            del self._pending_weights[name]

    def process_weights_after_loading(self):
        """Verify that all expected model weights arrived across the shards."""
        if self._pending_weights is None:
            raise ValueError('Qwen4 checkpoint did not provide weights.')
        if self._pending_weights:
            missing = sorted(self._pending_weights)
            raise ValueError(f'Qwen4 checkpoint is missing {len(missing)} tensors, including {missing[:8]}.')
        self._pending_weights = None
