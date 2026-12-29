# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 image and text model topology built on LMDeploy OpsBackend
BuildSpecs."""

from collections.abc import Iterable
from copy import copy
from dataclasses import replace
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.config import QuantizationConfig
from lmdeploy.pytorch.configurations.qwen4 import get_qwen4_quant_config
from lmdeploy.pytorch.distributed import get_dist_manager
from lmdeploy.pytorch.envs import enable_decode_torch_compile
from lmdeploy.pytorch.model_inputs import StepContext, StepContextManager
from lmdeploy.pytorch.nn import build_rotary_embedding_from_config
from lmdeploy.pytorch.nn.activation import SiluAndMul
from lmdeploy.pytorch.nn.gated_delta import GatedDeltaMeta, GatedDeltaMetaBuilder
from lmdeploy.pytorch.nn.linear import build_colwise_linear, build_merged_colwise_linear, build_rowwise_linear
from lmdeploy.pytorch.nn.moe import SharedMoECombine, SoftmaxTopK, build_fused_moe
from lmdeploy.pytorch.nn.norm import RMSNormGated
from lmdeploy.pytorch.weight_loader.model_weight_loader import default_weight_loader, load_weight
from lmdeploy.utils import get_logger
from lmdeploy.vl.constants import Modality

from .patch import add_prefix, get_build_model_context
from .qwen3_5 import Qwen3_5GatedDeltaNet
from .qwen3_5_moe import Qwen3_5MoeSparseMoeBlock, Qwen3_5MoeTopKRouter
from .qwen3_vl import Qwen3VLInputProcessor, Qwen3VLVisionModel
from .qwen4_attention import (
    Qwen4Attention,
    qsa_decode_graph_geometry,
    qsa_decode_kv_buckets,
    qsa_graph_warmup_lengths,
    qsa_long_decode_upper,
)
from .qwen4_hc import Qwen4GatedResidual, set_hc_medium_small_m
from .qwen4_ple import Qwen4PLE, ple_layer_indices
from .utils.cudagraph import CudaGraphMixin
from .utils.model import DeployModelMixinV1, build_embedding

Qwen4GatedRMSNorm = RMSNormGated


class Qwen4GatedDeltaNet(Qwen3_5GatedDeltaNet):
    """Packed Gated DeltaNet delegating compact-state execution to
    GatedDeltaRuleBuildSpec."""

    norm_cls = RMSNormGated

    @torch.no_grad()
    def process_weights_after_loading(self):
        super().process_weights_after_loading()
        self.gated_delta.pack_weights(
            self._plain_weight(self.in_proj_qkv),
            self._plain_weight(self.in_proj_z),
            self._plain_weight(self.in_proj_ba),
        )

    def release_resources(self):
        self.gated_delta.release_resources()

    def _fallback_qkvzba(self, hidden_states: torch.Tensor):
        x = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).unflatten(-1, (-1, self.head_v_dim))
        b, a = self.fix_ba_ordering(self.in_proj_ba(hidden_states))
        return x, z, b, a

    def _plain_weight(self, mod: nn.Module) -> torch.Tensor | None:
        if (getattr(mod, 'bias', None) is None
                and getattr(mod, 'tp', 1) == 1
                and not getattr(mod, 'lora_adapters', None)
                and hasattr(mod, 'weight')):
            return mod.weight
        return None

    def forward(self, hidden_states, past_key_value, meta, *, is_chunk=False):
        """Apply compact-state GDN via the backend op, or fall back to standard
        GDN."""
        if isinstance(past_key_value, tuple):
            conv_state, recurrent_state = past_key_value[:2]
            compact = self.gated_delta.forward_compact(
                hidden_states,
                self._plain_weight(self.in_proj_qkv),
                self._plain_weight(self.in_proj_z),
                self._plain_weight(self.in_proj_ba),
                self.conv1d.weight,
                self.conv1d.bias,
                self.conv1d.causal_conv1d_func.activation,
                self.A_log,
                self.get_A_log_exp(),
                self.dt_bias,
                conv_state,
                recurrent_state,
                meta,
                num_k_heads=self.num_k_heads,
                num_v_heads=self.num_v_heads,
                head_k_dim=self.head_k_dim,
                head_v_dim=self.head_v_dim,
                conv_kernel_size=self.conv_kernel_size,
                is_chunk=is_chunk,
                fallback_qkvzba_fn=self._fallback_qkvzba,
            )
            if compact is not None:
                core, z = compact
                normed = self.norm(core.reshape(-1, self.head_v_dim), z)
                return self.out_proj(normed.reshape(z.shape).flatten(-2))
        return super().forward(hidden_states, past_key_value, meta)


class Qwen4MoeTopKRouter(Qwen3_5MoeTopKRouter):
    """Lowest-ID tie-broken softmax top-k router backed by
    SoftmaxTopKBuildSpec."""

    def __init__(self, config, dtype: torch.dtype | None = None, device: torch.device | None = None):
        super().__init__(config, dtype=dtype, device=device)
        self.softmax_topk = SoftmaxTopK(top_k=self.top_k, renormalize=True, deterministic_tie_break=True)

    def forward(self, hidden_states):
        """Route packed tokens returning ``(scores, topk_weights,
        topk_ids)``."""
        logits = F.linear(hidden_states.reshape(-1, self.hidden_dim), self.weight)
        return self.softmax_topk.forward_logits(logits)

    def _route(self, scores):
        return self.softmax_topk.route_scores(scores)


class Qwen4SharedMLP(nn.Module):
    """Shared expert MLP opting its BF16 down_proj into Qwen4's small-M fast
    path."""

    def __init__(self,
                 config,
                 intermediate_size: int | None = None,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None,
                 is_tp: bool = True,
                 all_reduce: bool = True,
                 prefix: str = ''):
        super().__init__()
        quantization_config = getattr(config, 'quantization_config', None)
        size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_up_proj = build_merged_colwise_linear(
            config.hidden_size,
            [size, size],
            bias=False,
            dtype=dtype,
            device=device,
            quant_config=quantization_config,
            is_tp=is_tp,
            prefix=add_prefix('gate_up_proj', prefix),
        )
        self.act_fn = SiluAndMul(inplace=True)
        self.down_proj = build_rowwise_linear(
            size,
            config.hidden_size,
            bias=False,
            quant_config=quantization_config,
            dtype=dtype,
            device=device,
            is_tp=is_tp,
            all_reduce=all_reduce,
            prefix=add_prefix('down_proj', prefix),
            small_m_fastpath=True,
        )

    def forward(self, x, all_routed_experts: torch.Tensor | None = None):
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


class Qwen4SparseMoeBlock(Qwen3_5MoeSparseMoeBlock):
    """Routed + sigmoid-gated shared MoE block delegating backend
    combine/fusion to BuildSpecs."""

    router_cls = Qwen4MoeTopKRouter

    def __init__(self, config, layer_idx, dtype=None, device=None, prefix='', is_tp=True):
        nn.Module.__init__(self)
        quantization_config = getattr(config, 'quantization_config', None)
        self.layer_idx = layer_idx
        self.hidden_dim = config.hidden_size
        self.ffn_dim = config.moe_intermediate_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok

        self.gate = self.router_cls(config, dtype=dtype, device=device)
        self.experts = build_fused_moe(
            self.hidden_dim,
            self.ffn_dim,
            self.num_experts,
            top_k=self.top_k,
            renormalize=False,
            dtype=dtype,
            device=device,
            quant_config=quantization_config,
            all_reduce=False,
            layer_idx=layer_idx,
            prefix=add_prefix('experts', prefix),
            gate_up_layout='interleaved_up_gate_32',
            act_scale_fmt='ue8m0',
        )
        self.moe_all_reduce = self.experts.build_moe_all_reduce()
        self.shared_expert = Qwen4SharedMLP(
            config=config,
            intermediate_size=config.shared_expert_intermediate_size,
            dtype=dtype,
            device=device,
            is_tp=self.moe_all_reduce.enable_shared_tp(),
            all_reduce=False,
            prefix=add_prefix('shared_expert', prefix),
        )
        self.shared_expert_gate = build_colwise_linear(
            config.hidden_size,
            1,
            bias=False,
            dtype=dtype,
            device=device,
            is_tp=False,
            prefix=add_prefix('shared_expert_gate', prefix),
        )
        self.shared_combine = SharedMoECombine(
            self.num_experts,
            self.top_k,
            self.hidden_dim,
            config.shared_expert_intermediate_size,
        )
        dist_ctx = get_dist_manager().current_context()
        self._all_reduce = dist_ctx.dist_config.dp == 1 and dist_ctx.dist_config.moe_tp > 1

    @staticmethod
    def _plain_weight(mod: nn.Module) -> torch.Tensor | None:
        if (getattr(mod, 'bias', None) is None
                and not getattr(mod, 'lora_adapters', None)
                and hasattr(mod, 'weight')):
            return mod.weight
        return None

    @torch.no_grad()
    def process_weights_after_loading(self):
        self.shared_combine.pack_weights(
            self._plain_weight(self.gate),
            self._plain_weight(self.shared_expert.gate_up_proj),
            self._plain_weight(self.shared_expert_gate),
            enable_pack=self.experts.supports_shared_router_pack,
        )

    def release_graph_resources(self):
        self.shared_combine.release_graph_resources()

    def release_resources(self):
        self.shared_combine.release_resources()

    def warm_streams(self, device: torch.device):
        self.shared_combine.warm_streams(device)

    def _combine_kwargs(self) -> dict[str, Any]:
        experts = self.experts
        return dict(
            router_fn=self.gate,
            shared_expert_fn=self.shared_expert,
            shared_gate_fn=self.shared_expert_gate,
            experts_impl=experts.impl,
            gate_up_weight=experts.gate_up.weight,
            gate_up_scale=getattr(experts.gate_up, 'weight_scale_inv', None),
            down_weight=experts.down.weight,
            down_scale=getattr(experts.down, 'weight_scale_inv', None),
            router_weight=self._plain_weight(self.gate),
            shared_gate_up_weight=self._plain_weight(self.shared_expert.gate_up_proj),
            shared_down_weight=self._plain_weight(self.shared_expert.down_proj),
            shared_gate_weight=self._plain_weight(self.shared_expert_gate),
            shared_down_fn=self.shared_expert.down_proj,
        )

    def _forward_routes_for_hc(self, hidden_states_2d: torch.Tensor):
        return self.shared_combine.forward_routes(hidden_states_2d, **self._combine_kwargs())

    def forward(self, hidden_states: torch.Tensor):
        """Return the FP32 expert sum with the input shape restored."""
        shape = hidden_states.shape
        hidden_2d = hidden_states.flatten(0, -2)
        out = self.shared_combine(hidden_2d, experts_fn=self.experts, **self._combine_kwargs())
        return out.reshape(shape)


class Qwen4DecoderLayer(nn.Module):
    """Apply PLE, hybrid attention, and routed MoE updates to the four residual
    streams."""

    def __init__(self, config, layer_idx: int, dtype: torch.dtype, device: torch.device,
                 prefix: str, ple_embedding_dtype: torch.dtype | None):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_linear_attention = config.layer_types[layer_idx] == 'linear_attention'
        if self.is_linear_attention:
            self.linear_attn = Qwen4GatedDeltaNet(config,
                                                  layer_idx,
                                                  dtype=dtype,
                                                  device=device,
                                                  output_gate_activation=config.output_gate_type)
        else:
            self.self_attn = Qwen4Attention(config, dtype=dtype, device=device)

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
        routes = self.mlp._forward_routes_for_hc(mlp_input.flatten(0, -2)) if fuse_hc else None
        if routes is not None:
            down, shared, gate = routes
            if next_hc is not None:
                return mlp_hc.combine_moe_and_normalize(residual, down, shared, gate, injection, next_hc)
            return mlp_hc.combine_moe(residual, down, shared, gate, injection)
        mlp_output = self.mlp(mlp_input)
        if next_hc is not None:
            return mlp_hc.combine_and_normalize(residual, mlp_output, injection, next_hc)
        return mlp_hc.combine(residual, mlp_output, injection)


class Qwen4TextModel(nn.Module):
    """Qwen4 text decoder with shared token positions and per-layer state."""

    def __init__(self, config, dtype: torch.dtype, device: torch.device, fp8: bool):
        super().__init__()
        self.hc_count = config.hc_count
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.embed_tokens = build_embedding(config.vocab_size, config.hidden_size, config.pad_token_id, dtype, device)

        ple_layers = set(ple_layer_indices(config))
        ple_dtype = torch.float8_e4m3fn if fp8 else dtype
        self.layers = nn.ModuleList(
            Qwen4DecoderLayer(config, i, dtype, device, f'model.language_model.layers.{i}',
                              ple_dtype if i in ple_layers else None)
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
        mixer = self.hyper_connection_mixer
        use_fused_hc, short_decode = mixer.supports_fused_layer_loop(
            residual,
            input_ids.numel(),
            getattr(context, 'is_decoding', False),
            context.global_is_decoding(),
            getattr(context, 'is_dummy', False),
        )

        normalized = None
        has_ctx_dict = hasattr(context, '__dict__')
        prev_medium_m = set_hc_medium_small_m(short_decode)
        try:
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
        finally:
            set_hc_medium_small_m(prev_medium_m)
            if has_ctx_dict:
                context.__dict__.pop('_qwen4_ple_batch', None)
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

    supports_deferred_step_meta = True
    cudagraph_exact_batch_sizes = (1, 2, 3, 4)
    cudagraph_default_capture_batch_sizes = (1, 2, 3, 4, 8, 16, 24, 32, 48, 64)
    _max_exact_decode_graph_batch_size = 32
    _max_decode_graph_batch_size = 64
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
        self.fp8 = quant_config is not None
        self.num_experts = text_config.num_experts
        self.qsa_ratio = text_config.indexer_compress_ratio
        self.qsa_budget = text_config.indexer_budget
        self.max_position_embeddings = getattr(text_config, 'max_position_embeddings', None)
        self._enable_deterministic = get_build_model_context().enable_deterministic
        self._logged_decode_graph_config = False
        self._rejected_graph_keys: set[tuple] = set()
        self.model = Qwen4TextModel(text_config, dtype, device, fp8=self.fp8)
        self.lm_head = self.build_lm_head(text_config.hidden_size, text_config.vocab_size, dtype=dtype, device=device,
                                          small_m_fastpath=True)
        self.visual = None
        self.input_processor = None
        vision_config = getattr(config, 'vision_config', None)
        if vision_config is not None and not get_build_model_context().language_model_only:
            if (vision_config.spatial_merge_size != 2 or vision_config.out_hidden_size != text_config.hidden_size
                    or getattr(vision_config, 'deepstack_visual_indexes', None)):
                raise ValueError('Unsupported Qwen4 vision geometry. Expected a 2x2 merge and no DeepStack.')
            self.visual = Qwen3VLVisionModel(vision_config, dtype=dtype, device=device, prefix='model.visual')
            self.input_processor = Qwen4ImageInputProcessor(config, dtype)
        self._pending_weights: dict[str, _WeightTarget] | None = None
        if self.lm_head.weight.is_cuda:
            self._prepack_backend_weights()

    packed_modules_mapping = {
        'gate_up_proj': ['gate_proj', 'up_proj'],
        'in_proj_ba': ['in_proj_b', 'in_proj_a'],
    }

    def _prepack_backend_weights(self):
        """Pre-allocate or refresh SM90 packed buffers (including
        empty_init=True before KV sizing)."""
        for layer in self.model.layers:
            layer.attn_hyper_connection.process_weights_after_loading()
            layer.mlp_hyper_connection.process_weights_after_loading()
            (layer.linear_attn if layer.is_linear_attention else layer.self_attn).process_weights_after_loading()
            layer.mlp.process_weights_after_loading()
        self.model.hyper_connection_mixer.process_weights_after_loading()

    def _release_backend_resources(self):
        """Release all backend-owned packed buffers, streams, and scratch."""
        for layer in self.model.layers:
            layer.attn_hyper_connection.release_resources()
            layer.mlp_hyper_connection.release_resources()
            (layer.linear_attn if layer.is_linear_attention else layer.self_attn).release_resources()
            layer.mlp.release_resources()
            if layer.ple is not None:
                layer.ple.release_resources()
        self.model.hyper_connection_mixer.release_resources()

    def load_lora_weights(self, weights: Iterable[tuple[str, torch.Tensor]], adapter_id: int):
        """Normalize Qwen4 language_model LoRA keys and refresh packed raw-
        weight caches."""
        from lmdeploy.pytorch.adapter.adapter import load_lora_weights as _load_lora_weights

        def _normalize(items):
            for name, tensor in items:
                if name.startswith('base_model.model.model.language_model.'):
                    name = 'base_model.model.model.' + name.removeprefix('base_model.model.model.language_model.')
                elif name.startswith('base_model.model.language_model.'):
                    name = 'base_model.model.model.' + name.removeprefix('base_model.model.language_model.')
                elif name.startswith('model.language_model.'):
                    name = 'base_model.model.model.' + name.removeprefix('model.language_model.')
                yield name, tensor

        _load_lora_weights(self, _normalize(weights), adapter_id=adapter_id)
        if self.lm_head.weight.is_cuda:
            self._prepack_backend_weights()

    def _apply(self, *args, **kwargs):
        was_cuda = self.lm_head.weight.is_cuda
        ret = super()._apply(*args, **kwargs)
        is_cuda = self.lm_head.weight.is_cuda
        if not is_cuda:
            self._release_backend_resources()
        elif not was_cuda:
            self._prepack_backend_weights()
        return ret

    @classmethod
    def update_quant_config(cls, quant_config: QuantizationConfig | None):
        """Apply blocked FP8 GEMMs only to routed experts in the official FP8
        checkpoint."""
        if quant_config is not None and quant_config.quant_method == 'fp8':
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

    def _supports_padded_decode_cudagraph(self) -> bool:
        """Enable 1..64 default buckets and padded decode graphs on CUDA unless
        deterministic."""
        return self.lm_head.weight.is_cuda and not self._enable_deterministic

    def get_cudagraph_exact_batch_sizes(self, cache_config) -> list[int]:
        """Allow larger exact shapes only when the engine config selects
        them."""
        sizes = cache_config.cudagraph_capture_batch_sizes
        max_cap = (
            self._max_decode_graph_batch_size
            if self._supports_padded_decode_cudagraph()
            else self._max_exact_decode_graph_batch_size
        )
        limit = min(cache_config.max_batches, max_cap)
        if sizes is None:
            if self._supports_padded_decode_cudagraph():
                selected = [size for size in self.cudagraph_default_capture_batch_sizes if size <= limit]
                if limit > 0 and (not selected or selected[-1] < limit):
                    selected.append(limit)
                return selected
            sizes = self.cudagraph_exact_batch_sizes
        return [size for size in sizes if size <= limit]

    def _resolve_decode_graph_batch_size(self, batch_size: int, cache_config,
                                         qsa_warmup_len: int | None) -> int | None:
        """Return the exact or smallest padded decode bucket covering
        ``batch_size``."""
        sizes = self.get_cudagraph_exact_batch_sizes(cache_config)
        if not self._supports_padded_decode_cudagraph():
            return batch_size if batch_size in sizes else None
        if qsa_warmup_len is not None and batch_size not in sizes:
            return None
        for size in sizes:
            if size >= batch_size:
                return size
        return None

    def _decode_graph_geometry(self, context: StepContext, qsa_warmup_len: int | None):
        max_kv_len = context.max_kv_seqlen
        if qsa_warmup_len is not None:
            if not context.is_dummy:
                raise ValueError('A Qwen4 QSA graph warmup length requires dummy inputs.')
            max_kv_len = qsa_warmup_len
        long_upper = qsa_long_decode_upper(context.cache_config, self.max_position_embeddings)
        if not self._logged_decode_graph_config:
            self._logged_decode_graph_config = True
            pages = context.cache_config.num_gpu_blocks - context.cache_config.num_reserved_gpu_blocks
            capacity = pages * context.cache_config.kernel_block_size
            buckets = qsa_decode_kv_buckets(capacity, long_upper)
            batches = self.get_cudagraph_exact_batch_sizes(context.cache_config)
            get_logger('lmdeploy').info(
                'Qwen4 decode CUDA graph config: batches=%s kv_buckets=%s max_session_len=%s capacity=%d',
                batches, buckets, getattr(context.cache_config, 'max_session_len', None), capacity)
        return qsa_decode_graph_geometry(
            max_kv_len, context.cache_config, self.qsa_ratio, self.qsa_budget, long_upper=long_upper)

    def _warm_graph_streams(self, device: torch.device) -> None:
        for layer in self.model.layers:
            if layer.ple is not None:
                layer.ple.warm_streams(device)
            layer.mlp.warm_streams(device)

    def support_cuda_graph(self, input_ids, qsa_warmup_len=None, inputs_embeds=None, **kwargs):
        """Capture single-token decode with exact or padded batches and bounded
        QSA geometry."""
        context = self.ctx_mgr.current_context()
        if (inputs_embeds is not None or not context.is_decoding or context.dp_meta is not None
                or context.enable_microbatch or context.max_q_seqlen != 1 or enable_decode_torch_compile):
            return False
        compact = context.ssm_state_meta
        if (compact is None or compact.runtime_is_auxiliary or compact.partial_bank
                or compact.output_state_ids.shape[1] != 1 or context.ssm_prefill_meta is not None):
            return False
        batch_size = context.q_seqlens.numel()
        if input_ids.numel() != batch_size:
            return False
        cap_batch_size = self._resolve_decode_graph_batch_size(batch_size, context.cache_config, qsa_warmup_len)
        if cap_batch_size is None:
            return False
        geometry = self._decode_graph_geometry(context, qsa_warmup_len)
        eligible = geometry is not None and geometry.fits_workspace(cap_batch_size, self.qsa_budget // self.qsa_ratio)
        if eligible and input_ids.is_cuda:
            self._warm_graph_streams(input_ids.device)
        return eligible

    def reset_cudagraph(self):
        """Clear graph rejections and transient scratch; keep packed CUDA
        weights."""
        self._rejected_graph_keys.clear()
        if not self.lm_head.weight.is_cuda:
            self._release_backend_resources()
            return
        for layer in self.model.layers:
            if not layer.is_linear_attention:
                layer.self_attn.release_graph_resources()
            layer.mlp.release_graph_resources()
            if layer.ple is not None:
                layer.ple.release_graph_resources()

    def can_capture_cudagraph(self, graph_key, captured_keys, device):
        """Admit a new graph before executing the stateful capture warmup."""
        if graph_key in self._rejected_graph_keys:
            return False
        batch_size, _, _, _, _, *score_width = graph_key
        logger = get_logger('lmdeploy')
        if not score_width:
            short_graphs = sum(key[0] == batch_size and len(key) == len(graph_key) for key in captured_keys)
            if short_graphs >= self._max_short_graphs_per_new_batch:
                self._rejected_graph_keys.add(graph_key)
                logger.info('Qwen4 CUDA graph short bucket limit reached: key=%s', graph_key)
                return False
        # Leave the normal eager runtime reserve in place. This check happens
        # only for a missing key, before any forward writes live cache state.
        ok, free = get_backend().has_cudagraph_headroom(device, extra_bytes=self._extra_graph_headroom_bytes)
        if not ok:
            self._rejected_graph_keys.add(graph_key)
            logger.info('Qwen4 CUDA graph memory budget exceeded: key=%s free_bytes=%d', graph_key, free)
            return False
        return True

    def get_cudagraph_extra_key(self, qsa_warmup_len=None, **kwargs):
        """Add QSA buffer geometry to the runner's batch-based capture key."""
        return self._decode_graph_geometry(self.ctx_mgr.current_context(), qsa_warmup_len).key

    def make_buffers_cudagraph(self, graph_meta, input_ids, position_ids, past_key_values, attn_metadata,
                               inputs_embeds, qsa_warmup_len=None, mrope_position_ids=None):
        """Allocate bucketed decode buffers bounded by the QSA KV bucket."""
        context = self.ctx_mgr.current_context()
        batch_size = context.q_seqlens.numel()
        if (batch_size <= 0 or batch_size > graph_meta.max_batchs
                or input_ids.numel() != batch_size or graph_meta.max_tokens != graph_meta.max_batchs):
            raise ValueError('Qwen4 full CUDA graphs require single-token decode within the captured batch bucket.')
        geometry = self._decode_graph_geometry(context, qsa_warmup_len)
        if geometry is None:
            raise ValueError('Qwen4 CUDA graph requires a supported QSA bucket.')
        page_size = graph_meta.block_size
        graph_meta.num_blocks = min(graph_meta.num_blocks, (geometry.kv_capacity + page_size - 1) // page_size)
        build_context = context if qsa_warmup_len is None else replace(context, max_kv_seqlen=qsa_warmup_len)
        with self.ctx_mgr.context(build_context):
            return super().make_buffers_cudagraph(graph_meta, input_ids, position_ids, past_key_values,
                                                  attn_metadata, inputs_embeds)

    def fill_buffers_cudagraph(self, graph_meta, input_ids, position_ids, past_key_values, attn_metadata,
                               inputs_embeds, qsa_warmup_len=None, mrope_position_ids=None):
        """Stage live block offsets and scheduler state IDs for replay."""
        context = self.ctx_mgr.current_context()
        if context.max_kv_seqlen > graph_meta.num_blocks * graph_meta.block_size:
            raise ValueError('Qwen4 CUDA graph block table cannot cover the live KV length.')
        block_offsets = attn_metadata.block_offsets[:, :graph_meta.num_blocks]
        backend = get_backend()
        staged = backend.stage_compact_decode_cudagraph(
            graph_meta,
            context,
            input_ids,
            position_ids,
            block_offsets,
            attn_metadata,
            inputs_embeds,
            past_key_values,
            mrope_position_ids,
        )
        if staged is not None:
            return staged

        metadata = copy(attn_metadata)
        metadata.block_offsets = block_offsets
        padded = super().fill_buffers_cudagraph(graph_meta, input_ids, position_ids, past_key_values, metadata,
                                                inputs_embeds,
                                                mrope_position_ids=mrope_position_ids,
                                                state_ids=context.state_offsets)
        batch_size = context.q_seqlens.numel()
        if batch_size < graph_meta.max_batchs:
            backend.pad_decode_cudagraph_buffers(graph_meta.input_buffers, batch_size, graph_meta.max_batchs)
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

    def get_logits(self, hidden_states: torch.Tensor):
        """Compute logits through the standard LM head linear backend."""
        head_dtype = self.lm_head.weight.dtype
        if hidden_states.dtype != head_dtype:
            hidden_states = hidden_states.to(dtype=head_dtype)
        return self.lm_head(hidden_states)

    def _embed_images(self, images, context: StepContext):
        """Encode packed patches and replace exactly their prompt rows."""
        grid_thw = torch.tensor([image.meta['grid_thw'] for _, image in images], device='cpu')
        inputs_embeds = self.get_input_embeddings()(context.input_ids)
        pixels = torch.cat([image.data for _, image in images]).to(inputs_embeds)
        freqs = self.visual.rot_pos_emb(grid_thw).repeat(1, 2)
        pos_embeds = self.visual.fast_pos_embed_interpolate(grid_thw.tolist())
        patch_lengths = grid_thw.prod(dim=-1)
        cu_seqlens = patch_lengths.cumsum(dim=0, dtype=torch.int32).to(pixels.device)
        image_embeds, _ = self.visual(pixels,
                                      cu_seqlens=cu_seqlens,
                                      rotary_pos_emb=(freqs.cos().to(pixels), freqs.sin().to(pixels)),
                                      pos_embeds=pos_embeds)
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
        return dict(input_ids=context.input_ids, position_ids=context.position_ids, attn_metadata=context.attn_metadata,
                    past_key_values=past_key_values, inputs_embeds=inputs_embeds,
                    mrope_position_ids=context.mrope_position_ids)

    def _weight_targets(self):
        """Expand fused LMDeploy parameters into the keys expected in the
        checkpoint stream."""
        targets = {}
        for name, _ in self.named_parameters():
            if '.ple.' in name or '.lora_adapters.' in name:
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
                if weight.dtype != torch.bfloat16 or weight.shape != param.shape:
                    raise ValueError(f'{name} must be BF16 with shape {tuple(param.shape)}; '
                                     f'got {weight.dtype} and {tuple(weight.shape)}.')
                default_weight_loader(param, weight)
            elif target.expert_id is not None:
                if weight.dtype != param.dtype:
                    raise ValueError(f'{name} must have dtype {param.dtype}, got {weight.dtype}.')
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
        for layer in self.model.layers:
            if layer.ple is not None:
                layer.ple.validate_weights_loaded()
        self._pending_weights = None
