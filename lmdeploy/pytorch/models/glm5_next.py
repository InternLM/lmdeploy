# Copyright (c) OpenMMLab. All rights reserved.
"""PyTorch engine implementation of multimodal GLM-5.3-Flash."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import distributed as dist
from torch import nn

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.backends.cuda.attention.sparse_mla import build_sparse_decode_impl
from lmdeploy.pytorch.backends.cuda.kpool import (
    CudaKPoolAttention,
    CudaKPoolMetadata,
    kpool_decode_metadata_cuda,
    kpool_decode_update_cuda,
    kpool_dense_indices_cuda,
    kpool_expand_groups_cuda,
    kpool_gather_token_tail_cuda,
    kpool_prefill_metadata,
    kpool_prefill_update_cuda,
    kpool_raw_decode_update_cuda,
    kpool_rotate_query_cuda,
    kpool_score_contiguous_cuda,
    kpool_score_paged_cuda,
    kpool_select_groups_cuda,
    kpool_select_prefill_cuda,
    kpool_write_token_cache_cuda,
)
from lmdeploy.pytorch.backends.gated_delta_rule import GatedDeltaReplayState, build_gated_delta_replay_state
from lmdeploy.pytorch.configurations.glm5_next import is_glm5_kda_layer, kpool_all_fit_limit
from lmdeploy.pytorch.consts import (
    GDN_REPLAY_CURSOR_CACHE_NAME,
    GLM5_KDA_CONV_STATE,
    GLM5_KDA_RECURRENT_STATE,
    GLM5_KPOOL_TAIL_K_STATE,
    GLM5_KPOOL_TAIL_SCORE_STATE,
)
from lmdeploy.pytorch.distributed import (
    all_gather_into_tensor,
    all_reduce,
    get_dist_group,
    get_dist_manager,
    get_tp_world_rank,
    reduce_scatter_tensor,
)
from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheRequest
from lmdeploy.pytorch.kernels.cuda.activation import silu_and_mul_masked_post_quant_fwd
from lmdeploy.pytorch.model_inputs import StepContext, StepContextManager, get_step_ctx_manager
from lmdeploy.pytorch.models.patch import get_build_model_context
from lmdeploy.pytorch.nn import (
    ApplyRotaryEmb,
    FlashAttention,
    HcPrePost,
    Kda,
    KPoolIndexer,
    LayerNorm,
    ParallelLMHead,
    RMSNorm,
)
from lmdeploy.pytorch.nn.gated_delta import GatedDeltaMeta, GatedDeltaMetaBuilder
from lmdeploy.pytorch.nn.hc_prepost import HcState
from lmdeploy.pytorch.nn.kpool import (
    kpool_expand_selected_groups,
    kpool_pooled_block_offsets,
    kpool_read_packed_cache,
    kpool_rotate_query,
)
from lmdeploy.pytorch.nn.linear import (
    build_batched_linear,
    build_colwise_linear,
    build_merged_colwise_linear,
    build_o_proj,
    build_qkv_proj,
    build_rowwise_linear,
)
from lmdeploy.pytorch.nn.linear.default import BaseLinear, MergedBaseLinear
from lmdeploy.pytorch.nn.norm import RMSNormGated
from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight
from lmdeploy.vl.constants import Modality

from .deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE
from .deepseek_v32 import DeepseekV32Attention, DeepseekV32ForCausalLM
from .glm4_1v import (
    Glm4vVisionAttention,
    Glm4vVisionPatchEmbed,
    Glm4vVisionRotaryEmbedding,
)
from .glm_moe_dsa import DSATopKIndicesBuffer
from .glm_moe_dsa_mtp import GlmMoeDsaMTPModel, GlmMoeDsaMultiTokenPredictor
from .qwen3_vl import Qwen3VLInputProcessor
from .utils.cudagraph import PiecewiseCudaGraphMixin
from .utils.model import build_embedding, vlm_model

if TYPE_CHECKING:
    from lmdeploy.pytorch.backends.cuda.moe.mega_moe import Sm90MegaMoE

Glm5NextVisionRMSNorm = RMSNorm


def _build_glm53_latent_norm(hidden_size: int, eps: float,
                             dtype: torch.dtype | None,
                             device: torch.device | None) -> RMSNorm:
    """Build the unquantized BF16 latent norm used by GLM sparse attention."""
    if dtype is None:
        dtype = torch.get_default_dtype()
    return RMSNorm(hidden_size,
                   eps,
                   quant_config=None,
                   dtype=dtype,
                   device=device)


def _glm_swiglu_impl(intermediate: torch.Tensor,
                     swiglu_limit: float,
                     precise_mul: bool = False,
                     masked_m: torch.Tensor | None = None) -> torch.Tensor:
    """GLM/DeepSeek-V4 clamped SwiGLU used by dense and routed experts."""
    if intermediate.device.type == 'npu':
        gate, up = intermediate.chunk(2, dim=-1)
        gate = gate.float().clamp_max(swiglu_limit)
        up = up.float().clamp(min=-swiglu_limit, max=swiglu_limit)
        return (F.silu(gate) * up).to(intermediate.dtype)

    from lmdeploy.pytorch.kernels.cuda.activation import silu_and_mul, silu_and_mul_moe_ep
    if masked_m is not None:
        return silu_and_mul_moe_ep(intermediate, masked_m, swiglu_limit=swiglu_limit, precise_mul=precise_mul)
    input_shape = intermediate.shape
    intermediate = intermediate.flatten(0, -2)
    output = silu_and_mul(intermediate,
                          swiglu_limit=swiglu_limit,
                          precise_mul=precise_mul)
    return output.unflatten(0, input_shape[:-1])


_GLM53_COMPACT_FP8_MOE_ACT = partial(
    _glm_swiglu_impl, swiglu_limit=10.0, precise_mul=True)
_GLM53_COMPACT_FP8_MOE_ACT.masked_post_quant = partial(
    silu_and_mul_masked_post_quant_fwd, swiglu_limit=10.0, precise_mul=True)


class Glm5NextVisionPatchEmbed(Glm4vVisionPatchEmbed):
    """Patch embedding with SGLang's unfold-plus-linear reduction order."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        ).to(dtype=target_dtype)
        hidden_states = hidden_states.flatten(1)
        weight = self.proj.weight.flatten(1)
        return F.linear(hidden_states, weight, self.proj.bias)


class Glm5NextVisionAttention(Glm4vVisionAttention):
    """GLM-OCR attention with GLM-5.3's per-head Q/K RMSNorm."""

    # SGLang's GLM-5.3 block leaves VisionAttention.layer_norm_eps at its
    # default instead of forwarding vision_config.rms_norm_eps.  Keep this
    # explicit because the outer block norms do use the config value.
    qk_norm_eps = 1e-6

    def __init__(self,
                 config: Any,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None):
        # Reuse LMDeploy's QKV/row-parallel projections and rotary operator.
        # Vision weights stay in BF16 even when the language tower is block-FP8.
        super().__init__(config, dtype=dtype, device=device)
        self.apply_rotary_pos_emb = ApplyRotaryEmb(enable_fp32_compute=True)
        self.q_norm = Glm5NextVisionRMSNorm(self.head_dim,
                                           eps=self.qk_norm_eps,
                                           quant_config=None,
                                           dtype=dtype,
                                           device=device)
        self.k_norm = Glm5NextVisionRMSNorm(self.head_dim,
                                           eps=self.qk_norm_eps,
                                           quant_config=None,
                                           dtype=dtype,
                                           device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        rotary_pos_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        qkv_states = self.qkv(hidden_states).flatten(0, -2)
        query, key, value = self.qkv.split_qkv(qkv_states)

        query = self.q_norm(query)
        key = self.k_norm(key)
        cos, sin = rotary_pos_emb
        query, key = self.apply_rotary_pos_emb(query, key, cos, sin, inplace=False)
        output = self.attention(
            query,
            key,
            value,
            q_start_loc=cu_seqlens[:-1],
            q_seqlens=cu_seqlens[1:] - cu_seqlens[:-1],
            max_q_seqlen=max_seqlen,
        )
        return self.proj(output.reshape(seq_length, -1))


class Glm5NextVisionMLP(nn.Module):
    """TP-aware vision MLP with GLM-5.3's clamped SwiGLU."""

    def __init__(self,
                 config: Any,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None):
        super().__init__()
        self.swiglu_limit = config.swiglu_limit
        self.gate_up_proj = build_merged_colwise_linear(
            in_features=config.hidden_size,
            all_out_features=[config.intermediate_size,
                              config.intermediate_size],
            bias=True,
            dtype=dtype,
            device=device,
            quant_config=None,
            is_tp=True,
        )
        self.down_proj = build_rowwise_linear(
            in_features=config.intermediate_size,
            out_features=config.hidden_size,
            bias=True,
            dtype=dtype,
            device=device,
            quant_config=None,
            is_tp=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.gate_up_proj(hidden_states)
        hidden_states = _glm_swiglu_impl(hidden_states,
                                         self.swiglu_limit,
                                         precise_mul=True)
        return self.down_proj(hidden_states)


class Glm5NextVisionPatchMerger(nn.Module):
    """GLM-5.3 vision projector after spatial downsampling."""

    def __init__(self,
                 config: Any,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None):
        super().__init__()
        dim = config.out_hidden_size
        context_dim = getattr(config, 'projection_intermediate_size',
                              config.intermediate_size)
        self.swiglu_limit = config.swiglu_limit
        self.proj = nn.Linear(dim,
                              dim,
                              bias=False,
                              dtype=dtype,
                              device=device)
        self.post_projection_norm = LayerNorm(dim, eps=1e-6, dtype=torch.float32, device=device)
        nn.init.zeros_(self.post_projection_norm.bias)
        self.gate_up_proj = build_merged_colwise_linear(
            in_features=dim,
            all_out_features=[context_dim, context_dim],
            bias=False,
            dtype=dtype,
            device=device,
            quant_config=None,
            is_tp=True,
        )
        self.down_proj = build_rowwise_linear(
            in_features=context_dim,
            out_features=dim,
            bias=False,
            dtype=dtype,
            device=device,
            quant_config=None,
            is_tp=True,
        )
        self.act1 = nn.GELU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.proj(hidden_states)
        hidden_states = self.post_projection_norm(hidden_states.float()).to(hidden_states.dtype)
        hidden_states = self.act1(hidden_states)
        hidden_states = self.gate_up_proj(hidden_states)
        hidden_states = _glm_swiglu_impl(hidden_states,
                                         self.swiglu_limit,
                                         precise_mul=True)
        return self.down_proj(hidden_states)


class Glm5NextVisionBlock(nn.Module):
    """A GLM-5.3 vision block built from public LMDeploy operators."""

    def __init__(self,
                 config: Any,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None):
        super().__init__()
        self.norm1 = Glm5NextVisionRMSNorm(config.hidden_size,
                                          eps=config.rms_norm_eps,
                                          quant_config=None,
                                          dtype=dtype,
                                          device=device)
        self.norm2 = Glm5NextVisionRMSNorm(config.hidden_size,
                                          eps=config.rms_norm_eps,
                                          quant_config=None,
                                          dtype=dtype,
                                          device=device)
        self.attn = Glm5NextVisionAttention(config,
                                            dtype=dtype,
                                            device=device)
        self.mlp = Glm5NextVisionMLP(config,
                                     dtype=dtype,
                                     device=device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        rotary_pos_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm1(hidden_states)
        hidden_states = self.attn(hidden_states,
                                  cu_seqlens=cu_seqlens,
                                  max_seqlen=max_seqlen,
                                  rotary_pos_emb=rotary_pos_emb)
        hidden_states, residual = self.norm2(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


@vlm_model
class Glm5NextVisionModel(nn.Module):
    """Native GLM-5.3 image/video encoder."""

    def __init__(self,
                 config: Any,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None):
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_embed = Glm5NextVisionPatchEmbed(config,
                                                    dtype=dtype,
                                                    device=device)
        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Glm4vVisionRotaryEmbedding(
            head_dim // 2, device=device)
        self.blocks = nn.ModuleList([
            Glm5NextVisionBlock(config, dtype=dtype, device=device)
            for _ in range(config.depth)
        ])
        self.post_layernorm = Glm5NextVisionRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            quant_config=None,
            dtype=dtype,
            device=device)
        self.downsample = nn.Conv2d(
            in_channels=config.hidden_size,
            out_channels=config.out_hidden_size,
            kernel_size=config.spatial_merge_size,
            stride=config.spatial_merge_size,
            dtype=dtype,
            device=device,
        )
        self.merger = Glm5NextVisionPatchMerger(config,
                                                dtype=dtype,
                                                device=device)

    def _rotary_embedding(
        self,
        grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos_ids = []
        merge = self.spatial_merge_size
        for t, h, w in grid_thw.tolist():
            if h % merge or w % merge:
                raise ValueError(
                    f'vision grid {(t, h, w)} is not divisible by merge={merge}.')
            hpos = torch.arange(h).unsqueeze(1).expand(-1, w)
            wpos = torch.arange(w).unsqueeze(0).expand(h, -1)
            hpos = hpos.reshape(h // merge, merge, w // merge,
                                merge).permute(0, 2, 1, 3).flatten()
            wpos = wpos.reshape(h // merge, merge, w // merge,
                                merge).permute(0, 2, 1, 3).flatten()
            pos_ids.append(torch.stack([hpos, wpos], dim=-1).repeat(t, 1))
        pos_ids = torch.cat(pos_ids, dim=0)
        max_grid_size = int(grid_thw[:, 1:].max().item())
        full = self.rotary_pos_emb(max_grid_size)
        rotary = full[pos_ids.to(full.device)].flatten(1).repeat(1, 2)
        return rotary.cos(), rotary.sin()

    def forward(self, pixel_values: torch.Tensor,
                grid_thw: torch.Tensor) -> torch.Tensor:
        expected_patches = int(grid_thw.prod(dim=-1).sum().item())
        hidden_states = self.patch_embed(pixel_values)
        if hidden_states.shape[0] != expected_patches:
            raise ValueError(
                'vision patch count mismatch: '
                f'got {hidden_states.shape[0]}, expected {expected_patches}.')

        lengths = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2],
                                          grid_thw[:, 0])
        max_seqlen = int(lengths.max().item())
        cu_seqlens = F.pad(lengths.cumsum(0, dtype=torch.int32),
                           (1, 0),
                           value=0).to(hidden_states.device)
        rotary_pos_emb = self._rotary_embedding(grid_thw)
        # Keep the trigonometric tables in FP32.  The vision RoPE helper casts
        # q/k to FP32 for the rotation and rounds only the final result.
        rotary_pos_emb = tuple(x.to(device=hidden_states.device)
                               for x in rotary_pos_emb)
        for block in self.blocks:
            hidden_states = block(hidden_states,
                                  cu_seqlens=cu_seqlens,
                                  max_seqlen=max_seqlen,
                                  rotary_pos_emb=rotary_pos_emb)

        hidden_states = self.post_layernorm(hidden_states)
        merge = self.spatial_merge_size
        hidden_states = hidden_states.view(-1, merge, merge,
                                           hidden_states.shape[-1])
        hidden_states = hidden_states.permute(0, 3, 1, 2)
        hidden_states = self.downsample(hidden_states)
        hidden_states = hidden_states.reshape(-1,
                                              self.config.out_hidden_size)
        hidden_states = self.merger(hidden_states)
        expected_tokens = expected_patches // (merge * merge)
        if hidden_states.shape[0] != expected_tokens:
            raise ValueError(
                'vision embedding count mismatch: '
                f'got {hidden_states.shape[0]}, expected {expected_tokens}.')
        return hidden_states


class Glm5NextInputProcessor(Qwen3VLInputProcessor):
    """Reuse the common image/video ``MultiModalData`` ownership boundary."""

    def __init__(self, config: Any, dtype: torch.dtype | None) -> None:
        super().__init__(config=config, dtype=dtype)
        if config.vision_config.spatial_merge_size != 2:
            raise ValueError('GLM-5.3 mRoPE currently requires merge size 2.')


@dataclass(frozen=True)
class _GlmSequenceParallel:
    """Token-axis layout in a single DP replica of the Ascend GLM model."""

    tokens: int
    size: int
    rank: int
    group: dist.ProcessGroup
    moe_metadata: Any = None
    is_decoding: bool = False

    @property
    def rows(self):
        return (self.tokens + self.size - 1) // self.size

    @property
    def valid_rows(self):
        return min(self.rows, max(0, self.tokens - self.rank * self.rows))

    def with_moe_metadata(self, metadata):
        """Keep TP-local rows for attention, padding only the EP exchange
        across DP."""
        mask = None
        pad = 0
        if metadata.moe_comm_type.uses_active_mask:
            # Capture a view of the device mask, not a host count. Graph replay
            # updates it in place, including for singleton or empty shards.
            active = metadata.x_active_mask
            mask = self.shard(active[None, :self.tokens]).squeeze(0)
            pad = (self.tokens + metadata.pad_size) // self.size - self.rows
        local = replace(metadata, tp_size=1, tp_rank=0, pad_size=pad,
                        valid_rows=self.valid_rows, x_active_mask=mask)
        return replace(self, moe_metadata=local)

    def pad(self, x):
        padding = self.rows * self.size - x.size(1)
        if padding:
            x = torch.cat((x, x.new_zeros((1, padding, *x.shape[2:]))), dim=1)
        return x

    def shard(self, x):
        x = self.pad(x)
        return x[:, self.rank * self.rows:(self.rank + 1) * self.rows].contiguous()

    def gather(self, x):
        output = x.new_empty((self.rows * self.size, *x.shape[2:]))
        all_gather_into_tensor(output, x.squeeze(0).contiguous(), self.group)
        return output[:self.tokens].unsqueeze(0)

    def scatter_sum(self, x, reduce_dtype=None):
        x = self.pad(x).squeeze(0).contiguous()
        values = x if reduce_dtype is None else x.to(reduce_dtype)
        output = values.new_empty((self.rows, *values.shape[1:]))
        reduce_scatter_tensor(output, values, group=self.group)
        return output.to(x.dtype).unsqueeze(0)


class Glm5NextMLP(DeepseekV2MLP):
    """DeepSeek MLP projections with GLM-5.3's activation clamp."""

    def __init__(self, config: Any, *args, prefill_clipped_swiglu: bool = False, **kwargs):
        dist_config = get_dist_manager().current_config()
        if kwargs.get('is_shared_expert') and dist_config.ep > 1 and dist_config.dp == 1:
            # EP has already combined routed outputs. Reduce the TP-sharded
            # shared expert independently, never reduce the replicated route.
            kwargs['is_shared_expert'] = False
        super().__init__(config, *args, **kwargs)
        self.prefill_clipped_swiglu = prefill_clipped_swiglu
        self.swiglu_limit = config.swiglu_limit
        if dist_config.dp == 1:
            self.down_proj.tp_reduce_dtype = torch.float32

    def forward(self, x: torch.Tensor, *, local_output: bool = False,
                clipped_swiglu: bool = False) -> torch.Tensor:
        gate_up = self.gate_up_proj(x)
        activated = None
        if clipped_swiglu and gate_up.device.type == 'npu' and gate_up.dtype == torch.bfloat16:
            import torch_npu

            activation = getattr(torch_npu, 'npu_clipped_swiglu', None)
            if activation is not None:
                flat = activation(gate_up.flatten(0, -2), interleaved=False, alpha=1.0,
                                  limit=self.swiglu_limit, bias=0.0)
                activated = flat.reshape(*gate_up.shape[:-1], flat.shape[-1])
        if activated is None:
            activated = _glm_swiglu_impl(gate_up, self.swiglu_limit, precise_mul=True)
        if local_output:
            return self.down_proj.forward_local(activated)
        return self.down_proj(activated)

    def forward_sequence_parallel(self, x, sp):
        clipped_swiglu = self.prefill_clipped_swiglu and not sp.is_decoding
        if self.down_proj.tp == 1:
            return self(x, clipped_swiglu=clipped_swiglu)
        if self.down_proj.tp != sp.size:
            # A wider MLP group spans DP replicas. Its own DP/TP forward
            # handles variable replica lengths and restores the local batch.
            return sp.shard(self(sp.gather(x), clipped_swiglu=clipped_swiglu))
        partial = self(sp.gather(x), local_output=True, clipped_swiglu=clipped_swiglu)
        return sp.scatter_sum(partial, self.down_proj.tp_reduce_dtype)


class Glm5NextNoauxTCRouter(nn.Module):
    """GLM noaux router using LMDeploy's existing Triton implementation."""

    def __init__(self, config: Any):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.n_routed_experts
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.scoring_func = config.scoring_func
        self.renormalize = bool(config.norm_topk_prob and self.top_k > 1)
        # Keep the generic router output normalized.  GLM's model-level 2.5
        # factor is owned by ``fused_moe_output_scale`` below. EP1 applies it
        # after reduction; DeepEP folds it into FP32 combine weights.
        self.routed_scaling_factor = 1.0
        self.router_n_groups = getattr(config, 'router_n_groups', -1)
        contract = (
            getattr(config, 'model_type', None) == 'glm5_next_text'
            and config.topk_method == 'noaux_tc'
            and self.top_k == 8
            and self.num_experts == 288
            and self.n_group == 1
            and self.topk_group == 1
            and self.scoring_func == 'sigmoid'
            and self.renormalize
            and config.routed_scaling_factor == 2.5
            and self.router_n_groups == -1
            and getattr(config, 'moe_router_dtype', None) == 'float32'
            and getattr(config, 'n_shared_experts', None) == 1
        )
        if not contract:
            raise ValueError(
                'The shared GLM-5.3 router requires the exact official '
                'glm5_next_text noaux/FP32/288-expert/topk8 contract.')

    def forward(
        self,
        router_logits: torch.Tensor,
        correction_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized weights and expert ids."""
        if router_logits.device.type == 'npu':
            # The correction bias affects selection only. Scale the combined experts once.
            scores = torch.sigmoid(router_logits.float())
            ids = torch.topk(scores + correction_bias.float().view(1, -1), self.top_k, dim=-1).indices
            weights = scores.gather(-1, ids)
            return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20), ids

        from lmdeploy.pytorch.kernels.cuda.moe.route_noaux_tc import (
            fused_noaux_tc_routing,
        )

        return fused_noaux_tc_routing(
            logits=router_logits,
            bias=correction_bias,
            top_k=self.top_k,
            num_experts=self.num_experts,
            n_group=self.n_group,
            topk_group=self.topk_group,
            renormalize=self.renormalize,
            routed_scaling_factor=self.routed_scaling_factor,
        )


class Glm5NextMoE(DeepseekV2MoE):
    """DeepSeek routed experts with the same clamp as GLM-5.3."""

    # Keep only the model-specific clamp; dispatch, quantization and grouped
    # GEMMs are owned by LMDeploy's generic blocked-FP8 MoE implementation.
    fused_moe_act_func = staticmethod(_GLM53_COMPACT_FP8_MOE_ACT)
    # Match the GLM-5.3 contract: routing returns normalized, unscaled weights;
    # EP1 scales the FP32 expert reduction before its BF16 store. DeepEP
    # scales FP32 combine weights; shared experts remain unscaled.
    router_routed_scaling_factor = 1.0
    fused_moe_output_scale = 2.5
    fused_moe_fp32_acc = True
    shared_expert_cls = Glm5NextMLP

    def __init__(self, config: Any, layer_idx: int, *args, mega_moe: Sm90MegaMoE | None = None, **kwargs):
        if get_backend().get_name() == 'ascend':
            # The public Ascend W8A8 operator owns the routed reduction.
            self.fused_moe_fp32_acc = False
        kwargs.setdefault('prefix', f'model.layers.{layer_idx}.mlp')
        super().__init__(config, layer_idx, *args, **kwargs)
        dist_config = get_dist_manager().current_config()
        if dist_config.ep > 1:
            # DeepEP already combines routed experts. Reduce only the TP
            # shared projection, otherwise the outer TP sum multiplies the
            # complete routed contribution by the attention TP size.
            self._all_reduce = False
            if dist_config.dp == 1 and self.shared_experts is not None:
                down_proj = self.shared_experts.down_proj
                down_proj.all_reduce = down_proj.tp > 1
        # Keep the shared+routed local sum and the generic expert kernels.
        # Promote only the final TP collective: BF16 collective reduction
        # order depends on message size (AR versus multi-token verification).
        self._fp32_tp_reduce = self._all_reduce and get_dist_manager().current_config().ep == 1
        self._all_reduce = False
        if self.gate.fake_eplb or self.gate.eplb_dispatch_info is not None:
            raise RuntimeError(
                'The GLM-5.3 router does not permit fake '
                'routing or EPLB expert remapping.')
        self.gate.noaux_tc_router = Glm5NextNoauxTCRouter(config)
        self.prefill_shared_experts = None
        if (get_backend().get_name() == 'ascend'
                and os.getenv('LMDEPLOY_ASCEND_PREFILL_SP') == '1'
                and os.getenv('LMDEPLOY_ASCEND_SP_SHARED') == '1'
                and layer_idx < config.num_hidden_layers
                and dist_config.ep > 1 and dist_config.attn_tp > 1
                and self.shared_experts is not None
                and self.shared_experts.down_proj.tp > 1):
            shared = self.shared_experts.gate_up_proj
            self.prefill_shared_experts = Glm5NextMLP(
                config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
                dtype=shared.dtype, device=shared.device, tp_override=False,
                prefix=f"{kwargs['prefix']}.shared_experts")
        self.mega_moe = mega_moe
        self._piecewise_mega_forward = None
        if mega_moe is not None:
            from lmdeploy.pytorch.backends.cuda.step_metadata import register_piecewise_graph_impl

            mega_moe.configure_experts(self.experts)
            register_piecewise_graph_impl(self)
            for name in ('_mega_gate_up_scale', '_mega_down_scale', '_mega_shared_gate_up',
                         '_mega_shared_gate_up_scale', '_mega_shared_down', '_mega_shared_down_scale'):
                self.register_buffer(name, None, persistent=False)

    @property
    def mega_moe_weights(self):
        """Return routed weights and packed scales for the fused runner."""
        if self.mega_moe is None or self._mega_gate_up_scale is None:
            return None
        gate_up = self.experts.gate_up.weight
        down = self.experts.down
        down_scale = down.weight_scale_inv if self._mega_down_scale is None else self._mega_down_scale
        return (gate_up, self._mega_gate_up_scale), (down.weight, down_scale)

    @property
    def mega_moe_shared_weights(self):
        """Return shared-expert weights with any checkpoint aliases
        resolved."""
        if self.mega_moe is None or self._mega_shared_gate_up is None:
            return None
        down = self.shared_experts.down_proj
        weight = down.weight if self._mega_shared_down is None else self._mega_shared_down
        scale = down.weight_scale_inv if self._mega_shared_down_scale is None else self._mega_shared_down_scale
        return (self._mega_shared_gate_up, self._mega_shared_gate_up_scale), (weight, scale)

    def process_weights_after_loading(self):
        """Prepare the SM90 decode weights and scales after checkpoint
        loading."""
        if self.mega_moe is not None:
            (_, gate_scale), (_, down_scale) = self.mega_moe.prepare_weights(self.experts, self.mega_moe_weights)
            # Derived buffers follow the model on sleep/wakeup. Resolve
            # aliased checkpoint parameters on each call to avoid a copy.
            self._mega_gate_up_scale = gate_scale
            self._mega_down_scale = None if down_scale.is_set_to(self.experts.down.weight_scale_inv) else down_scale
            (gate, gate_scale), (down, down_scale) = self.mega_moe.prepare_shared_weights(
                self.shared_experts, self.mega_moe_shared_weights)
            self._mega_shared_gate_up, self._mega_shared_gate_up_scale = gate, gate_scale
            down_proj = self.shared_experts.down_proj
            self._mega_shared_down = None if down.is_set_to(down_proj.weight) else down
            self._mega_shared_down_scale = (None if down_scale.is_set_to(down_proj.weight_scale_inv)
                                            else down_scale)

    def supports_piecewise_cuda_graph(self) -> bool:
        """Choose the EP collective using live DP metadata."""
        return True

    def enable_piecewise_cuda_graph(self) -> None:
        """Keep MegaMoE workspace selection and the collective eager."""
        if self._piecewise_mega_forward is not None:
            return

        from lmdeploy.pytorch.backends.cuda.graph_runner.piecewise import (
            ViewTolerantPaddedAdapter,
            eager_boundary,
            get_piecewise_graph_execution,
        )

        @eager_boundary(
            adapter_factory=ViewTolerantPaddedAdapter,
            reuse_bridge_after_next_step=True,
            replay_out_kwarg='piecewise_out',
        )
        def run_eager(hidden_states, topk_weights, topk_ids, **kwargs):
            execution = get_piecewise_graph_execution()
            assert execution is not None
            rows = execution.raw_tokens
            if rows != hidden_states.size(0):
                hidden_states, topk_weights, topk_ids = hidden_states[:rows], topk_weights[:rows], topk_ids[:rows]
            return self._forward_experts_impl(hidden_states, topk_weights, topk_ids, **kwargs)

        def piecewise_forward(hidden_states, topk_weights, topk_ids):
            if get_piecewise_graph_execution() is None:
                return self._forward_experts_impl(hidden_states, topk_weights, topk_ids)
            return run_eager(hidden_states, topk_weights, topk_ids)

        self._piecewise_mega_forward = piecewise_forward

    def _forward_experts(self, hidden_states, topk_weights, topk_ids):
        if self._piecewise_mega_forward is not None:
            return self._piecewise_mega_forward(hidden_states, topk_weights, topk_ids)
        return self._forward_experts_impl(hidden_states, topk_weights, topk_ids)

    def _forward_experts_impl(self, hidden_states, topk_weights, topk_ids, **kwargs):
        runner = None
        if self.mega_moe is not None:
            runner = self.mega_moe.for_step(get_step_ctx_manager().current_context())
        if runner is None:
            if hidden_states.device.type == 'npu':
                topk_weights = topk_weights.to(hidden_states.dtype)
            return super()._forward_experts(hidden_states, topk_weights, topk_ids)
        weights = self.mega_moe_weights
        if weights is None:
            raise RuntimeError('MegaMoE weights have not been initialized.')
        return runner(hidden_states, topk_weights, topk_ids, weights, self.mega_moe_shared_weights, **kwargs)

    def forward(
        self,
        hidden_states: torch.Tensor,
        all_routed_experts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = super().forward(hidden_states, all_routed_experts=all_routed_experts)
        if self._fp32_tp_reduce:
            output_dtype = out.dtype
            out = out.float()
            all_reduce(out, group=get_dist_group('moe').gpu_group)
            out = out.to(output_dtype)
        return out

    def forward_sequence_parallel(self, hidden_states, sp, all_routed_experts=None):
        flat = hidden_states.squeeze(0)
        weights, ids = self.gate(flat)
        if all_routed_experts is not None:
            all_routed_experts[:, self.layer_idx, :].copy_(sp.gather(ids.unsqueeze(0)).squeeze(0))
        out = self.experts.forward_sequence_parallel(
            flat, weights.to(flat.dtype), ids, sp.moe_metadata).unsqueeze(0)
        if self.prefill_shared_experts is not None:
            shared = self.prefill_shared_experts
            shared_out = None
            if not sp.is_decoding and os.getenv('LMDEPLOY_ASCEND_PREFILL_SHARED_SWIGLU_QUANT') == '1':
                from lmdeploy.pytorch.kernels.ascend.prefill_shared_expert import try_shared_expert_w8a8

                shared_out = try_shared_expert_w8a8(hidden_states, shared.gate_up_proj,
                                                  shared.down_proj, shared.swiglu_limit)
            if shared_out is None:
                shared_out = shared(hidden_states)
            out = out + shared_out
        elif self.shared_experts is not None:
            out = out + self.shared_experts.forward_sequence_parallel(hidden_states, sp)
        return out


def _load_vector_shard(param: nn.Parameter,
                       loaded_weight: torch.Tensor) -> None:
    """Load a flattened attention-head vector for the local TP rank."""
    world_size, rank = get_tp_world_rank('attn')
    loaded_weight = loaded_weight.flatten()
    if world_size > 1:
        loaded_weight = loaded_weight.chunk(world_size, dim=0)[rank]
    param.data.copy_(loaded_weight.to(device=param.device, dtype=param.dtype))


class Glm5NextQKVConv1d(nn.Module):
    """FP32 depthwise-convolution weight container for fused Q/K/V KDA."""

    _SHARD_IDS = {'q': 0, 'k': 1, 'v': 2, 0: 0, 1: 1, 2: 2}

    def __init__(self,
                 local_projection_size: int,
                 kernel_size: int,
                 device: torch.device | None = None):
        super().__init__()
        self.local_projection_size = local_projection_size
        weight = torch.empty(3 * local_projection_size,
                             1,
                             kernel_size,
                             dtype=torch.float32,
                             device=device)
        self.weight = nn.Parameter(weight)
        self.weight.weight_loader = self._weight_loader

    def _weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor,
                       shard_id: str | int) -> None:
        world_size, rank = get_tp_world_rank('attn')
        if world_size > 1:
            loaded_weight = loaded_weight.chunk(world_size, dim=0)[rank]
        shard = self._SHARD_IDS[shard_id]
        start = shard * self.local_projection_size
        target = param.data.narrow(0, start, self.local_projection_size)
        target.copy_(loaded_weight.to(device=target.device,
                                      dtype=target.dtype))


@lru_cache
def _gate_projection_stream(device: torch.device):
    """Share a capture stream across GLM layers on the same CUDA device."""
    return torch.cuda.Stream(device=device)


class Glm5NextLinearAttention(nn.Module):
    """GLM-5.3 Kimi Delta Attention projections and backend dispatch."""

    def __init__(self,
                 config: Any,
                 layer_idx: int,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None,
                 all_reduce: bool = True):
        super().__init__()
        linear_config = config.linear_attn_config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = linear_config['num_heads']
        self.head_dim = linear_config['head_dim']
        self.conv_kernel_size = linear_config['short_conv_kernel_size']
        self.lower_bound = linear_config.get('gate_lower_bound', -5.0)

        tp, _ = get_tp_world_rank('attn')
        if self.num_heads % tp:
            raise ValueError(
                f'KDA heads={self.num_heads} is not divisible by attention TP={tp}.'
            )
        self.local_num_heads = self.num_heads // tp
        projection_size = self.num_heads * self.head_dim
        local_projection_size = self.local_num_heads * self.head_dim

        # The official checkpoint keeps every KDA projection in BF16 even
        # though the MLA/MLP weights use block FP8.  Do not inherit the global
        # quantization policy for these modules.
        self.qkv_proj = build_qkv_proj(
            self.hidden_size,
            num_q_heads=self.num_heads,
            num_kv_heads=self.num_heads,
            head_size=self.head_dim,
            bias=False,
            quant_config=None,
            dtype=dtype,
            device=device,
            is_tp=True,
        )
        self.b_proj = build_colwise_linear(
            self.hidden_size,
            self.num_heads,
            bias=False,
            quant_config=None,
            dtype=dtype,
            device=device,
            is_tp=True,
        )
        # Both low-rank gate inputs are replicated across attention TP.
        self.fg_a_proj = build_merged_colwise_linear(
            self.hidden_size,
            [self.head_dim, self.head_dim],
            bias=False,
            quant_config=None,
            dtype=dtype,
            device=device,
            is_tp=False,
        )
        self.f_b_proj = build_colwise_linear(
            self.head_dim,
            projection_size,
            bias=False,
            quant_config=None,
            dtype=dtype,
            device=device,
            is_tp=True,
        )
        self.g_b_proj = build_colwise_linear(
            self.head_dim,
            projection_size,
            bias=False,
            quant_config=None,
            dtype=dtype,
            device=device,
            is_tp=True,
        )
        self.fg_b_proj = build_batched_linear(self.f_b_proj, self.g_b_proj)
        self.register_buffer('_beta_fg_weight', None, persistent=False)
        self._deterministic = get_build_model_context().enable_deterministic
        self.qkv_conv1d = Glm5NextQKVConv1d(local_projection_size,
                                            self.conv_kernel_size,
                                            device=device)
        self.A_log = nn.Parameter(
            torch.empty(self.local_num_heads,
                        dtype=torch.float32,
                        device=device))
        self.dt_bias = nn.Parameter(
            torch.empty(local_projection_size,
                        dtype=torch.float32,
                        device=device))
        self.A_log.weight_loader = _load_vector_shard
        self.dt_bias.weight_loader = _load_vector_shard

        self.o_norm = RMSNormGated(
            self.head_dim,
            eps=config.rms_norm_eps,
            activation='sigmoid',
            dtype=dtype,
            device=device,
        )
        self.o_proj = build_o_proj(
            projection_size,
            self.hidden_size,
            bias=False,
            quant_config=None,
            dtype=dtype,
            device=device,
            is_tp=True,
            all_reduce=all_reduce,
        )
        if get_dist_manager().current_config().dp == 1:
            self.o_proj.tp_reduce_dtype = torch.float32
        self.kda = Kda()

    def process_weights_after_loading(self):
        """Pack the local beta rows followed by the replicated gate rows."""
        from lmdeploy.pytorch.config import TPMode

        beta, gates = self.b_proj, self.fg_a_proj
        if (self._deterministic or type(beta) is not BaseLinear or type(gates) is not MergedBaseLinear
                or beta.tp_mode == TPMode.DP_TP or gates.tp_mode == TPMode.DP_TP
                or not beta.weight.is_cuda or torch.version.cuda is None
                or torch.cuda.get_device_capability(beta.weight.device)[0] != 9
                or beta.weight.dtype != torch.bfloat16 or gates.weight.dtype != torch.bfloat16
                or beta.lora_adapters or gates.lora_adapters):
            self._beta_fg_weight = None
            return
        weights = [proj.get_unquantized_weight(torch.bfloat16) for proj in (beta, gates)]
        if self._beta_fg_weight is None:
            self._beta_fg_weight = torch.cat(weights)
        else:
            # Keep the address captured in existing decode graphs on reload.
            torch.cat(weights, out=self._beta_fg_weight)

    def _project_beta_gates(self, x: torch.Tensor, is_decoding: bool):
        # Include all 16 requests x 6 verification positions on SM90.
        if (is_decoding and self._beta_fg_weight is not None and x.dtype == torch.bfloat16
                and 0 < x.numel() // self.hidden_size <= 96
                and not self.b_proj.lora_adapters and not self.fg_a_proj.lora_adapters):
            merged = F.linear(x, self._beta_fg_weight)
            return merged.split((self.local_num_heads, 2 * self.head_dim), dim=-1)
        return self.b_proj(x), self.fg_a_proj(x)

    def _project_inputs(self, x: torch.Tensor, is_decoding: bool):
        # The packed weight already restricts this to non-deterministic SM90
        # BF16. Keep stream management out of eager execution and TP collectives.
        if (is_decoding and self._beta_fg_weight is not None and x.is_cuda
                and x.dtype == torch.bfloat16 and torch.cuda.is_current_stream_capturing()
                and self.num_heads == self.local_num_heads == 64 and self.head_dim == 128
                and self.hidden_size == 4096 and 0 < x.numel() // self.hidden_size <= 96
                and not any(p.lora_adapters for p in (self.qkv_proj, self.b_proj, self.fg_a_proj,
                                                      self.f_b_proj, self.g_b_proj))):
            main = torch.cuda.current_stream(x.device)
            gates = _gate_projection_stream(x.device)
            gates.wait_stream(main)
            x.record_stream(gates)
            # Queue the small projections first. Launching QKV first can
            # leave the gate kernels waiting for the large GEMM to finish.
            with torch.cuda.stream(gates):
                beta, fg = self._project_beta_gates(x, True)
                raw, norm = self.fg_b_proj(fg)
                beta = beta.contiguous()
            qkv = self.qkv_proj(x)
            main.wait_stream(gates)
            for value in (beta, raw, norm):
                value.record_stream(main)
            return qkv, beta, raw, norm

        qkv = self.qkv_proj(x)
        beta, fg = self._project_beta_gates(x, is_decoding)
        raw, norm = self.fg_b_proj(fg)
        return qkv, beta, raw, norm

    def forward(self, hidden_states: torch.Tensor,
                past_key_value: Sequence[torch.Tensor],
                kda_metadata: GatedDeltaMeta,
                *, local_output: bool = False) -> torch.Tensor:
        mixed_qkv, raw_beta, raw_gate, norm_gate = self._project_inputs(hidden_states, kda_metadata.is_decoding)

        if isinstance(past_key_value, GatedDeltaReplayState):
            conv_state, recurrent_state = None, past_key_value
        else:
            conv_state, recurrent_state = past_key_value
        packed = getattr(kda_metadata, 'packed_state', None)
        if packed is not None and packed.expand is not None:
            # Only the existing indexed recurrence requires a rectangular
            # input. Padded destinations have been disabled in its bank.
            mixed_qkv = mixed_qkv.index_select(1, packed.expand)
            raw_gate = raw_gate.index_select(1, packed.expand)
            raw_beta = raw_beta.index_select(1, packed.expand)
        core_output = self.kda(
            mixed_qkv=mixed_qkv,
            raw_gate=raw_gate,
            raw_beta=raw_beta,
            conv_weight=self.qkv_conv1d.weight,
            conv_bias=None,
            a_log=self.A_log,
            dt_bias=self.dt_bias,
            conv_state=conv_state,
            recurrent_state=recurrent_state,
            metadata=kda_metadata,
            num_heads=self.local_num_heads,
            head_dim=self.head_dim,
            lower_bound=self.lower_bound,
        )
        if packed is not None and packed.compact is not None:
            core_output = core_output.index_select(1, packed.compact)
        norm_gate = norm_gate.unflatten(-1,
                                        (self.local_num_heads, self.head_dim))
        output_shape = core_output.shape
        core_output = self.o_norm(core_output.reshape(-1, self.head_dim),
                                  norm_gate.reshape(-1, self.head_dim))
        core_output = core_output.view(output_shape).flatten(-2, -1)
        if local_output:
            return self.o_proj.forward_local(core_output)
        return self.o_proj(core_output)


class Glm5NextSparseAttention(DeepseekV32Attention):
    """GLM MLA without RoPE and with a pageable KPool-4 indexer."""

    use_sparse_mla = False

    def __init__(self,
                 config: Any,
                 layer_idx: int,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None,
                 all_reduce: bool = True):
        super().__init__(config,
                         layer_idx,
                         dtype=dtype,
                         device=device,
                         all_reduce=all_reduce,
                         prefix=f'model.layers.{layer_idx}.self_attn')
        if get_dist_manager().current_config().dp == 1:
            self.o_proj.tp_reduce_dtype = torch.float32
        # DeepSeek keeps these latent-norm parameters in FP32.  GLM-5.3's
        # checkpoint and SGLang runtime keep them in the activation dtype;
        # rebuild only these two containers before weight loading.
        if self.q_lora_rank is not None:
            self.q_a_layernorm = _build_glm53_latent_norm(
                config.q_lora_rank, config.rms_norm_eps, dtype, device)
        self.kv_a_layernorm = _build_glm53_latent_norm(
            config.kv_lora_rank, config.rms_norm_eps, dtype, device)
        self.index_topk = config.index_topk
        self.index_kpool = config.index_kpool
        try:
            full_layer_ids = list(config.full_attention_layer_ids)
            full_layer_ids.extend(range(config.num_hidden_layers,
                                        config.num_hidden_layers +
                                        getattr(config, 'num_nextn_predict_layers', 0)))
            self.cache_layer_idx = full_layer_ids.index(layer_idx)
        except ValueError as error:
            raise ValueError(
                f'GLM-5.3 full-attention layer {layer_idx} is missing from '
                'the compact cache map.') from error

        # Ascend keeps the parent's ModelSlim-aware projection. Its post-load
        # hook absorbs the dequantized local weight into KC and VC.
        if not self.is_ascend:
            # CUDA short prefill uses the original BF16 projection.
            self.kv_b_proj = build_colwise_linear(
                self.kv_lora_rank,
                self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
                bias=False,
                dtype=dtype,
                device=device,
                is_tp=True,
                quant_config=None,
            )
        self.prefill_attn_fwd = FlashAttention(
            self.num_heads,
            self.q_head_dim,
            scale=self.softmax_scale,
            v_head_dim=self.v_head_dim,
            causal=True,
        )
        if get_backend().get_name() == 'ascend':
            self.indexer.paged_bf16_cache = True
            self._piecewise_forward = None
            return
        self.kpool_attention = CudaKPoolAttention(self._forward_attention)
        dense_mla_impl = self.attn_fwd.impl
        self.decode_attn_fwd = build_sparse_decode_impl(
            mla_index_topk=self.index_topk,
            mla_index_tail=self.index_kpool - 1,
            num_heads=dense_mla_impl.num_heads,
            head_size=dense_mla_impl.head_size,
            scale=dense_mla_impl.scale,
            num_kv_heads=dense_mla_impl.num_kv_heads,
            v_head_size=dense_mla_impl.v_head_size,
            use_fa3=getattr(dense_mla_impl, 'use_fa3', False),
        )
        from lmdeploy.pytorch.backends.cuda.step_metadata import register_piecewise_graph_impl

        self._piecewise_forward = None
        register_piecewise_graph_impl(self)

    def supports_piecewise_cuda_graph(self) -> bool:
        """Keep KPool updates and sparse/dense attention on live metadata."""
        return True

    def enable_piecewise_cuda_graph(self) -> None:
        """Run selection and cache mutation outside captured graph pieces."""
        if self._piecewise_forward is not None:
            return
        from lmdeploy.pytorch.backends.cuda.graph_runner.piecewise import (
            ViewTolerantPaddedAdapter,
            eager_boundary,
            get_piecewise_graph_execution,
        )

        original_forward = self.forward

        @eager_boundary(
            adapter_factory=partial(ViewTolerantPaddedAdapter, token_axis=1),
            reuse_bridge_after_next_step=True,
        )
        def run_eager(hidden_states, *args, **kwargs):
            execution = get_piecewise_graph_execution()
            assert execution is not None
            return original_forward(hidden_states[:, :execution.raw_tokens], *args, **kwargs)

        def piecewise_forward(hidden_states, *args, **kwargs):
            if get_piecewise_graph_execution() is None:
                return original_forward(hidden_states, *args, **kwargs)
            return run_eager(hidden_states, *args, **kwargs)

        self._piecewise_forward = piecewise_forward
        self.forward = piecewise_forward

    def _build_indexer(self, config: Any, layer_idx: int, dtype: torch.dtype,
                       device: torch.device, prefix: str = ''):
        del layer_idx, prefix
        return KPoolIndexer(
            hidden_size=config.hidden_size,
            index_n_heads=config.index_n_heads,
            index_head_dim=config.index_head_dim,
            index_topk=config.index_topk,
            q_lora_rank=config.q_lora_rank,
            index_kpool=config.index_kpool,
            dtype=dtype,
            device=device,
        )

    def _qkv_proj_unabsorbed(self, hidden_states: torch.Tensor,
                             num_heads: int):
        """Project raw per-head Q and latent KV without absorption."""
        nope_size = self.kv_lora_rank
        pe_size = self.qk_rope_head_dim
        if self.q_lora_rank is None:
            q_a_states = hidden_states
            key_states = self.kv_a_proj_with_mqa(hidden_states[0, :, None])
        elif self.is_ascend:
            q_a_states = self.q_a_proj(hidden_states)
            key_states = self.kv_a_proj_with_mqa(hidden_states[0, :, None])
        else:
            q_a_states, key_states = self.fused_qkv_a_proj(
                hidden_states).split([self.q_lora_rank, nope_size + pe_size],
                                     dim=-1)
            key_states = key_states[0, :, None]

        q_len = q_a_states.size(1)
        if self.q_lora_rank is None:
            q_lora = q_a_states
            query = self.q_proj(q_a_states)
        else:
            q_lora = self.q_a_layernorm(q_a_states)
            query = self.q_b_proj(q_lora)
        query = query.view(q_len, num_heads, self.q_head_dim)

        key_states, value_states, _ = self._kv_proj(key_states, nope_size)
        return query, key_states, value_states, q_lora

    def _kv_proj(self, key_states: torch.Tensor, nope_size: int):
        """Normalize latent KV with GLM-5.3's exact FP32 math order."""
        k_pe = key_states[..., nope_size:]
        value_states = key_states[..., :nope_size]
        value_states = self.kv_a_layernorm(value_states)
        key_states[..., :nope_size] = value_states
        return key_states, value_states, k_pe

    def _update_kpool_cache(self, hidden_states, tail_state, state_ids, attn_metadata):
        """Target owns the raw ring; pool assembly only consumes a scratch
        tail."""
        if tail_state is None or len(tail_state) != 2 or state_ids is None:
            raise RuntimeError('GLM-5.3 KPool requires raw key/score rings and stable state ids.')
        if self.indexer.paged_bf16_cache:
            from lmdeploy.pytorch.backends.ascend.kpool import update_cache
            projections = (self.indexer.project_key(hidden_states)[0],
                           self.indexer.project_compress_score(hidden_states)[0])
            return update_cache(self.indexer, projections, tail_state, state_ids, attn_metadata)
        if not tail_state[0].is_cuda:
            raise RuntimeError('GLM-5.3 KPool cache updates require CUDA tensors.')
        if attn_metadata.is_decoding:
            key = self.indexer.project_key(hidden_states)[0]
            score = self.indexer.project_compress_score(hidden_states)[0]
            cache = self.indexer.get_block_cache()
            packed = getattr(attn_metadata, 'packed_state', None)
            if packed is not None:
                key, score, q, kv, starts, blocks = packed.kpool_inputs(key, score)
            else:
                q, kv = attn_metadata.q_seqlens, attn_metadata.kv_seqlens
                starts, blocks = attn_metadata.cu_seqlens_q, attn_metadata.block_offsets
            kpool_raw_decode_update_cuda(
                key, score, *tail_state, state_ids, q, kv, starts, cache, blocks,
                self.indexer.index_kpool_compress_ape, self.index_kpool, self.indexer.scale_fmt is not None)
            return cache
        from lmdeploy.pytorch.kernels.cuda.kpool import read_raw_tail, write_raw_ring
        history = attn_metadata.kv_seqlens - attn_metadata.q_seqlens
        tail = read_raw_tail(*tail_state, state_ids, history, self.index_kpool)
        key = self.indexer.project_key(hidden_states)[0]
        score = self.indexer.project_compress_score(hidden_states)[0]
        result = self._write_kpool_prefill_pools(key, score, tail, state_ids >= 0, attn_metadata)
        write_raw_ring(*tail_state, key, score, state_ids, history,
                       attn_metadata.q_seqlens, attn_metadata.cu_seqlens_q)
        return result

    def _write_kpool_prefill_pools(self, key, score, tail_state, valid_rows, attn_metadata):
        """Write prefill pools from row-local scratch; caller persists
        tokens."""
        if attn_metadata.is_decoding or not key.is_cuda:
            raise RuntimeError('KPool prefill requires CUDA tensors and prefill metadata.')
        tail_k_state, tail_score_state = tail_state
        indexer_k_cache = self.indexer.get_block_cache()
        state_ids = torch.arange(valid_rows.numel(), device=valid_rows.device)
        kpool_prefill_update_cuda(
            key, score, tail_k_state, tail_score_state, torch.where(valid_rows, state_ids, -1),
            attn_metadata.q_seqlens, attn_metadata.kv_seqlens,
            indexer_k_cache, attn_metadata.block_offsets,
            self.indexer.index_kpool_compress_ape, self.index_kpool,
            self.indexer.scale_fmt is not None)
        return indexer_k_cache

    def _select_kpool_indices(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        indexer_k_cache: torch.Tensor,
        attn_metadata: Any,
        kpool_metadata: Any = None,
    ) -> torch.Tensor:
        """Score/select on rank 0; expand decode group ids on each TP rank."""
        if self.indexer.paged_bf16_cache:
            from lmdeploy.pytorch.backends.ascend.kpool import select_indices
            return select_indices(self.indexer, hidden_states, q_lora, indexer_k_cache, attn_metadata,
                                  self.index_topk, kpool_metadata)
        if attn_metadata.is_decoding and kpool_metadata is not None and kpool_metadata.dense_indices is not None:
            return kpool_metadata.dense_indices
        if (hidden_states.is_cuda and not attn_metadata.is_decoding
                and attn_metadata.max_kv_seqlen <= self.index_topk):
            # The shared Top-K returns ascending ids when every group fits.
            # MTP still needs these seed rows, but no scores or TP broadcast.
            return kpool_dense_indices_cuda(
                attn_metadata.q_seqlens, attn_metadata.kv_seqlens,
                hidden_states.size(1), self.index_kpool, self.index_topk)
        dist_ctx = get_dist_manager().current_context()
        tp_group = dist_ctx.attn_tp_group
        is_owner = tp_group.rank == 0
        total_rows = hidden_states.size(1)
        output_width = self.index_topk + self.index_kpool - 1
        broadcast_groups = attn_metadata.is_decoding or (hidden_states.is_cuda and dist_ctx.dist_config.attn_tp > 1)
        if attn_metadata.is_decoding:
            if hidden_states.is_cuda:
                if kpool_metadata is None:
                    kpool_metadata = kpool_decode_metadata_cuda(
                        attn_metadata, total_rows, self.index_kpool, is_owner,
                        page_size=indexer_k_cache.size(1))
                seq_lens = kpool_metadata.seq_lens
                group_lengths = kpool_metadata.group_lengths
            else:
                batch_size = attn_metadata.kv_seqlens.numel()
                steps = total_rows // batch_size
                history = attn_metadata.kv_seqlens - attn_metadata.q_seqlens
                step_ids = torch.arange(1, steps + 1, device=hidden_states.device)
                seq_lens = (history[:, None] + step_ids).flatten().to(torch.int64)
                group_lengths = torch.div(seq_lens, self.index_kpool, rounding_mode='floor')

        if is_owner:
            query = self.indexer.project_query(q_lora)[0]
            rotate = kpool_rotate_query_cuda if query.is_cuda else kpool_rotate_query
            if self.indexer.cache_dtype == torch.bfloat16:
                query_fp8 = query.to(self.indexer.cache_dtype)
                query_scale = torch.ones((*query.shape[:-1], 1), device=query.device, dtype=torch.float32)
            else:
                query = rotate(query)
                query_fp8, query_scale = self.indexer.quantize_fp8(query)
            head_gate = self.indexer.project_head_gate(hidden_states)[0]
            query_weight = (head_gate * query_scale.squeeze(-1)
                            * self.indexer.softmax_scale)
            if attn_metadata.is_decoding:
                pooled_block_offsets = (kpool_metadata.block_table
                                        if kpool_metadata is not None else
                                        kpool_pooled_block_offsets(
                                            attn_metadata.block_offsets.repeat_interleave(steps, dim=0),
                                            self.index_kpool, page_size=indexer_k_cache.size(1)))
                logits = kpool_score_paged_cuda(
                    query_fp8,
                    query_weight,
                    indexer_k_cache,
                    group_lengths,
                    pooled_block_offsets,
                    page_size=indexer_k_cache.size(1),
                    metadata=kpool_metadata,
                )
                selected_groups = kpool_select_groups_cuda(
                    logits,
                    # Reuse the int32 copy made once for all decode layers.
                    kpool_metadata.context_lens.view(-1) if kpool_metadata is not None else group_lengths,
                    group_topk=self.index_topk // self.index_kpool,
                )
                logical_indices = selected_groups
            else:
                logical_indices = self._select_kpool_indices_prefill(
                    query_fp8,
                    query_weight,
                    indexer_k_cache,
                    attn_metadata,
                    return_groups=broadcast_groups,
                    kpool_metadata=kpool_metadata,
                )
        else:
            logical_indices = torch.empty(
                total_rows,
                self.index_topk // self.index_kpool if broadcast_groups else output_width,
                dtype=torch.int32,
                device=hidden_states.device,
            )

        if dist_ctx.dist_config.attn_tp > 1:
            group = tp_group.gpu_group
            source_rank = dist_ctx.rank - tp_group.rank
            dist.broadcast(logical_indices, src=source_rank, group=group)
        if broadcast_groups:
            if not attn_metadata.is_decoding:
                if kpool_metadata is not None:
                    seq_lens = kpool_metadata.seq_lens
                    group_lengths = kpool_metadata.group_lengths
                else:
                    _, _, seq_lens, group_lengths, _, _ = kpool_prefill_metadata(
                        attn_metadata.q_seqlens, attn_metadata.kv_seqlens,
                        total_rows, self.index_kpool)
            expand = kpool_expand_groups_cuda if logical_indices.is_cuda else kpool_expand_selected_groups
            logical_indices = expand(logical_indices, group_lengths,
                                     self.index_kpool, self.index_topk, seq_lens=seq_lens)
        return logical_indices

    def _select_kpool_indices_prefill(
        self,
        query_fp8: torch.Tensor,
        query_weight: torch.Tensor,
        indexer_k_cache: torch.Tensor,
        attn_metadata: Any,
        *,
        return_groups: bool = False,
        kpool_metadata: Any = None,
    ) -> torch.Tensor:
        """Select request-local pooled history for chunked prefill."""
        if query_fp8.is_cuda:
            return kpool_select_prefill_cuda(
                query_fp8, query_weight, indexer_k_cache,
                attn_metadata.q_seqlens, attn_metadata.kv_seqlens,
                attn_metadata.block_offsets, attn_metadata.kv_flatten_size,
                self.index_kpool, self.index_topk, return_groups=return_groups, metadata=kpool_metadata)
        q_seqlens = attn_metadata.q_seqlens.tolist()
        kv_seqlens = attn_metadata.kv_seqlens.tolist()
        logical_parts = []
        token_offset = 0
        for batch_idx, (q_len, kv_len) in enumerate(
                zip(q_seqlens, kv_seqlens)):
            q_len = int(q_len)
            kv_len = int(kv_len)
            history_len = kv_len - q_len
            num_groups = kv_len // self.index_kpool
            token_end = token_offset + q_len
            seq_lens = history_len + torch.arange(
                1,
                q_len + 1,
                dtype=torch.int64,
                device=query_fp8.device,
            )
            group_lengths = torch.div(
                seq_lens,
                self.index_kpool,
                rounding_mode='floor',
            )
            query_slice = query_fp8[token_offset:token_end]
            weight_slice = query_weight[token_offset:token_end]
            pooled_key, pooled_scale = kpool_read_packed_cache(
                indexer_k_cache,
                attn_metadata.block_offsets[batch_idx],
                num_groups,
                self.index_kpool,
                head_dim=self.indexer.head_dim,
            )
            logits = kpool_score_contiguous_cuda(
                query_slice,
                weight_slice,
                pooled_key,
                pooled_scale,
                group_lengths,
            )
            group_budget = self.index_topk // self.index_kpool
            selected_groups = kpool_select_groups_cuda(
                logits,
                group_lengths,
                group_topk=group_budget,
                max_group_length=num_groups,
            )
            logical_parts.append(
                kpool_expand_selected_groups(
                    selected_groups,
                    group_lengths,
                    self.index_kpool,
                    self.index_topk,
                    seq_lens=seq_lens,
                ))
            token_offset = token_end
        return torch.cat(logical_parts, dim=0)

    def _kpool_indices(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        tail_state: Sequence[torch.Tensor],
        state_ids: torch.Tensor,
        attn_metadata: Any,
        return_indices: bool,
        topk_indices_buffer: DSATopKIndicesBuffer | None = None,
        skip_topk: bool = False,
        kpool_metadata: Any = None,
    ) -> torch.Tensor | None:
        indexer_k_cache = self._update_kpool_cache(
            hidden_states, tail_state, state_ids, attn_metadata)
        if topk_indices_buffer is not None and skip_topk:
            return (topk_indices_buffer.read(hidden_states.size(1), hidden_states.device)
                    if return_indices else None)
        if not return_indices and topk_indices_buffer is None:
            return None
        indices = self._select_kpool_indices(
            hidden_states, q_lora, indexer_k_cache, attn_metadata, kpool_metadata)
        if topk_indices_buffer is not None:
            # MTP needs seed indices even for dense short prefill: subsequent
            # draft steps reuse its last-token rows through the shared proposer.
            indices = topk_indices_buffer.write(indices)
        return indices if return_indices else None

    def _absorbed_query(self, query: torch.Tensor,
                        num_heads: int) -> torch.Tensor:
        query_states = query.new_empty(
            query.size(0), num_heads,
            self.kv_lora_rank + self.qk_rope_head_dim)
        self.kc(query[..., :self.qk_nope_head_dim],
                query_states[..., :self.kv_lora_rank])
        return query_states

    def _forward_prefill_mha(
        self,
        query: torch.Tensor,
        key_states: torch.Tensor,
        past_key_value: Sequence[torch.Tensor],
        attn_metadata: Any,
        num_heads: int,
    ) -> torch.Tensor:
        """Run short prefill as decompressed dense MHA over full latent KV."""
        k_scales_zeros = None if len(
            past_key_value) == 2 else past_key_value[2]
        v_scales_zeros = None if len(
            past_key_value) == 2 else past_key_value[3]
        flatten_latent = self.attn_fwd.fill_and_flatten_latent_kv_cache(
            key_states,
            past_key_value[0],
            attn_metadata,
            out_dtype=query.dtype,
            k_scales_zeros=k_scales_zeros,
            v_scales_zeros=v_scales_zeros,
        )
        flatten_latent = flatten_latent[..., :self.kv_lora_rank].flatten(0, 1)
        kv_states = self.kv_b_proj(flatten_latent)
        kv_states = kv_states.view(-1, num_heads,
                                   self.qk_nope_head_dim + self.v_head_dim)
        key, value = kv_states.split([self.qk_nope_head_dim, self.v_head_dim],
                                     dim=-1)
        attn_output = self.prefill_attn_fwd(
            query,
            key,
            value,
            q_start_loc=attn_metadata.cu_seqlens_q[:-1],
            q_seqlens=(attn_metadata.cu_seqlens_q[1:]
                       - attn_metadata.cu_seqlens_q[:-1]),
            kv_start_loc=attn_metadata.cu_seqlens_k[:-1],
            kv_seqlens=(attn_metadata.cu_seqlens_k[1:]
                        - attn_metadata.cu_seqlens_k[:-1]),
            max_q_seqlen=attn_metadata.max_q_seqlen,
        )
        return attn_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_value: Sequence[torch.Tensor],
        attn_metadata: Any = None,
        kpool_tail_state: Sequence[torch.Tensor] | None = None,
        state_ids: torch.Tensor | None = None,
        topk_indices_buffer: DSATopKIndicesBuffer | None = None,
        skip_topk: bool = False,
        kpool_metadata: Any = None,
        *, local_output: bool = False,
    ) -> torch.Tensor:
        dist_ctx = get_dist_manager().current_context()
        num_heads = self.num_heads // dist_ctx.dist_config.attn_tp

        (unabsorbed_query, key_states, value_states,
         q_lora) = self._qkv_proj_unabsorbed(
             hidden_states, num_heads=num_heads)
        if self.indexer.paged_bf16_cache:
            indices = self._kpool_indices(hidden_states, q_lora, kpool_tail_state, state_ids, attn_metadata,
                                          True, topk_indices_buffer, skip_topk, kpool_metadata)
            query = self._absorbed_query(unabsorbed_query, num_heads)
            latent = self.attn_fwd(query, key_states, key_states[..., :self.kv_lora_rank],
                                   past_key_value[0], past_key_value[0][..., :self.kv_lora_rank],
                                   attn_metadata, nsa_indices=indices)
            output = latent.new_empty(query.size(0), num_heads, self.v_head_dim)
            self.vc(latent, output)
            projection = self.o_proj.forward_local if local_output else self.o_proj
            return projection(output.flatten(-2, -1)[None])

        attn_output = self.kpool_attention.forward(
            hidden_states, q_lora, unabsorbed_query, key_states, value_states,
            past_key_value=past_key_value, attn_metadata=attn_metadata,
            tail_k=None if kpool_tail_state is None else kpool_tail_state[0],
            tail_score=None if kpool_tail_state is None else kpool_tail_state[1],
            state_ids=state_ids, topk_indices_buffer=topk_indices_buffer, skip_topk=skip_topk,
            kpool_metadata=kpool_metadata)
        return self.o_proj(attn_output.flatten(-2, -1)[None])

    def _forward_attention(self, hidden_states, q_lora, unabsorbed_query, key_states, value_states,
                           *, past_key_value, attn_metadata, tail_k, tail_score, state_ids,
                           topk_indices_buffer=None, skip_topk=False, kpool_metadata=None):
        num_heads = unabsorbed_query.size(1)
        q_len = unabsorbed_query.size(0)
        nope_size = self.kv_lora_rank
        kpool_tail_state = None if tail_k is None else (tail_k, tail_score)
        if not attn_metadata.is_decoding:
            use_sparse = (envs.mla_disable_dense_prefill
                          or int(attn_metadata.max_kv_seqlen) > self.index_topk)
            logical_indices = self._kpool_indices(
                hidden_states,
                q_lora,
                kpool_tail_state,
                state_ids,
                attn_metadata,
                return_indices=use_sparse,
                topk_indices_buffer=topk_indices_buffer,
                skip_topk=skip_topk,
                kpool_metadata=kpool_metadata,
            )
            if not use_sparse:
                return self._forward_prefill_mha(
                    unabsorbed_query,
                    key_states,
                    past_key_value,
                    attn_metadata,
                    num_heads,
                )

            query_states = self._absorbed_query(
                unabsorbed_query, num_heads)
            attn_output = self.decode_attn_fwd.forward(
                query_states,
                key_states,
                key_states[..., :nope_size],
                past_key_value[0],
                past_key_value[0][..., :nope_size],
                attn_metadata,
                k_scales_zeros=(None if len(past_key_value) == 2 else
                                past_key_value[2]),
                v_scales_zeros=(None if len(past_key_value) == 2 else
                                past_key_value[3]),
                nsa_indices=logical_indices,
            )
            attn_bmm_out = attn_output.new_empty(
                q_len, num_heads, self.v_head_dim)
            self.vc(attn_output, attn_bmm_out)
            return attn_bmm_out

        logical_indices = self._kpool_indices(
            hidden_states,
            q_lora,
            kpool_tail_state,
            state_ids,
            attn_metadata,
            return_indices=True,
            topk_indices_buffer=topk_indices_buffer,
            skip_topk=skip_topk,
            kpool_metadata=kpool_metadata,
        )
        # NoPE queries and latent cache both contain exactly 512 values.
        query_states = self._absorbed_query(unabsorbed_query, num_heads)
        attn_output = self.decode_attn_fwd.forward(
            query_states,
            key_states,
            value_states,
            past_key_value[0],
            past_key_value[0][..., :nope_size],
            attn_metadata,
            k_scales_zeros=(None if len(past_key_value) == 2 else
                            past_key_value[2]),
            v_scales_zeros=(None if len(past_key_value) == 2 else
                            past_key_value[3]),
            nsa_indices=logical_indices,
        )
        attn_bmm_out = attn_output.new_empty(q_len, num_heads, self.v_head_dim)
        self.vc(attn_output, attn_bmm_out)
        return attn_bmm_out


class Glm5NextDecoderLayer(nn.Module):
    """Hybrid KDA/MLA decoder block with mHC pre/post mixing."""

    def __init__(self,
                 config: Any,
                 layer_idx: int,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None,
                 mega_moe: Sm90MegaMoE | None = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_linear_attention = is_glm5_kda_layer(config, layer_idx)
        if self.is_linear_attention:
            self.self_attn = Glm5NextLinearAttention(config,
                                                     layer_idx,
                                                     dtype=dtype,
                                                     device=device)
        else:
            self.self_attn = Glm5NextSparseAttention(config,
                                                     layer_idx,
                                                     dtype=dtype,
                                                     device=device)

        mlp_layer_types = getattr(config, 'mlp_layer_types', None)
        is_sparse = (mlp_layer_types is not None
                     and mlp_layer_types[layer_idx] == 'sparse')
        if mlp_layer_types is None:
            is_sparse = (config.n_routed_experts is not None
                         and layer_idx >= config.first_k_dense_replace
                         and layer_idx % config.moe_layer_freq == 0)
        self.mlp = (Glm5NextMoE(config, layer_idx, dtype=dtype, device=device, mega_moe=mega_moe)
                    if is_sparse else Glm5NextMLP(
                        config, dtype=dtype, device=device,
                        prefill_clipped_swiglu=os.getenv('LMDEPLOY_ASCEND_PREFILL_CLIPPED_SWIGLU') == '1',
                        prefix=f'model.layers.{layer_idx}.mlp'))

        self.prefill_dense_mlp = None
        if not is_sparse and os.getenv('LMDEPLOY_ASCEND_PREFILL_SP_DENSE') == '1':
            from lmdeploy.pytorch.devices.device_manager import get_device_manager

            dist_config = get_dist_manager().current_config()
            if (get_device_manager().current_context().device_type == 'ascend'
                    and os.getenv('LMDEPLOY_ASCEND_PREFILL_SP') == '1'
                    and dist_config.ep > 1
                    and dist_config.attn_tp == dist_config.mlp_tp
                    and self.mlp.down_proj.tp > 1):
                self.prefill_dense_mlp = Glm5NextMLP(
                    config, dtype=dtype, device=device, tp_override=False,
                    prefill_clipped_swiglu=self.mlp.prefill_clipped_swiglu,
                    prefix=f'model.layers.{layer_idx}.mlp')

        self.input_layernorm = RMSNorm(config.hidden_size,
                                       config.rms_norm_eps,
                                       quant_config=None,
                                       dtype=dtype,
                                       device=device)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                config.rms_norm_eps,
                                                quant_config=None,
                                                dtype=dtype,
                                                device=device)
        self.hc_prepost = HcPrePost(config.hc_mult,
                                    config.hc_sinkhorn_iters,
                                    config.hc_eps,
                                    avoid_gemv=True)
        mix_hc = (2 + config.hc_mult) * config.hc_mult
        hc_dim = config.hc_mult * config.hidden_size
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc,
                                                   hc_dim,
                                                   dtype=torch.float32,
                                                   device=device),
                                       requires_grad=False)
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc,
                                                  hc_dim,
                                                  dtype=torch.float32,
                                                  device=device),
                                      requires_grad=False)
        self.hc_attn_base = nn.Parameter(torch.empty(mix_hc,
                                                     dtype=torch.float32,
                                                     device=device),
                                         requires_grad=False)
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc,
                                                    dtype=torch.float32,
                                                    device=device),
                                        requires_grad=False)
        self.hc_attn_scale = nn.Parameter(torch.empty(3,
                                                      dtype=torch.float32,
                                                      device=device),
                                          requires_grad=False)
        self.hc_ffn_scale = nn.Parameter(torch.empty(3,
                                                     dtype=torch.float32,
                                                     device=device),
                                         requires_grad=False)
        self.register_buffer('hc_attn_projection', None, persistent=False)
        self.register_buffer('hc_ffn_projection', None, persistent=False)

    def update_weights(self):
        # Keep these derived layouts out of checkpoints. Updating them in place
        # preserves pointers already referenced by captured CUDA graphs.
        for kind in ('attn', 'ffn'):
            name = f'hc_{kind}_projection'
            prepared = self.hc_prepost.prepare_projection_weight(getattr(self, f'hc_{kind}_fn'))
            current = getattr(self, name)
            if (current is not None and prepared is not None
                    and current.shape == prepared.shape and current.dtype == prepared.dtype
                    and current.device == prepared.device):
                current.copy_(prepared)
            else:
                setattr(self, name, prepared)

    def forward(self, hidden_states: torch.Tensor,
                past_key_value: Sequence[torch.Tensor], attn_metadata: Any,
                kda_metadata: GatedDeltaMeta,
                kpool_tail_state: Sequence[torch.Tensor] | None = None,
                state_ids: torch.Tensor | None = None,
                kpool_metadata: Any = None,
                hc_state: HcState = None,
                prepare_hc_fp32: bool = False,
                all_routed_experts: torch.Tensor | None = None,
                fuse_mhc: bool = False,
                sequence_parallel: _GlmSequenceParallel | None = None,
                materialize_ffn_post: bool = False) -> tuple[torch.Tensor, HcState]:
        residual, hidden_states, post, comb = self.hc_prepost.pre_with_norm(
            hidden_states,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.input_layernorm,
            hc_state=hc_state,
            projection_weight=self.hc_attn_projection,
        )
        if sequence_parallel is not None:
            hidden_states = sequence_parallel.gather(hidden_states)
        if self.is_linear_attention:
            hidden_states = self.self_attn(hidden_states,
                                           past_key_value=past_key_value,
                                           kda_metadata=kda_metadata,
                                           local_output=sequence_parallel is not None)
        else:
            hidden_states = self.self_attn(hidden_states,
                                           past_key_value=past_key_value,
                                           attn_metadata=attn_metadata,
                                           kpool_tail_state=kpool_tail_state,
                                           state_ids=state_ids,
                                           kpool_metadata=kpool_metadata,
                                           local_output=sequence_parallel is not None)
        if sequence_parallel is not None:
            hidden_states = sequence_parallel.scatter_sum(hidden_states, self.self_attn.o_proj.tp_reduce_dtype)
        hidden_states, hc_state = self.hc_prepost.post(hidden_states, residual, post, comb, prepare_hc_fp32, fuse_mhc)

        residual, hidden_states, post, comb = self.hc_prepost.pre_with_norm(
            hidden_states,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            self.post_attention_layernorm,
            hc_state=hc_state,
            projection_weight=self.hc_ffn_projection,
        )
        if sequence_parallel is not None:
            mlp = self.mlp
            if self.prefill_dense_mlp is not None and not sequence_parallel.is_decoding:
                mlp = self.prefill_dense_mlp
            if isinstance(mlp, Glm5NextMoE):
                hidden_states = mlp.forward_sequence_parallel(hidden_states, sequence_parallel, all_routed_experts)
            else:
                hidden_states = mlp.forward_sequence_parallel(hidden_states, sequence_parallel)
        elif isinstance(self.mlp, Glm5NextMoE):
            hidden_states = self.mlp(hidden_states, all_routed_experts=all_routed_experts)
        else:
            hidden_states = self.mlp(hidden_states)
        # Both the target head and external draft feature taps consume the completed residual streams.
        defer_post = fuse_mhc and not materialize_ffn_post and self.layer_idx + 1 < self.config.num_hidden_layers
        return self.hc_prepost.post(hidden_states, residual, post, comb, prepare_hc_fp32, defer_post)


class Glm5NextModel(nn.Module):
    """GLM-5.3 hybrid backbone shared by text and multimodal generation."""

    kpool_meta_builder: CudaKPoolMetadata | None = None

    def __init__(self,
                 config: Any,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None):
        super().__init__()
        self.config = config
        spec_ctx = get_build_model_context().spec_model_ctx
        self.aux_hidden_state_layers = frozenset(spec_ctx.target_aux_hidden_state_layers)
        self.gated_delta_meta_builder = GatedDeltaMetaBuilder(use_kda=True)
        self.embed_tokens = build_embedding(config.vocab_size,
                                            config.hidden_size,
                                            config.pad_token_id,
                                            dtype=dtype,
                                            device=device,
                                            is_tp=True)
        build_ctx = get_build_model_context()
        self.mega_moe = None
        if build_ctx.moe_backend != 'default':
            from lmdeploy.pytorch.backends.cuda.moe.mega_moe import build_sm90_mega_moe

            self.mega_moe = build_sm90_mega_moe(config, dtype, device, build_ctx)
        self.layers = nn.ModuleList([
            Glm5NextDecoderLayer(config, layer_idx, dtype=dtype, device=device, mega_moe=self.mega_moe)
            for layer_idx in range(config.num_hidden_layers)
        ])
        first_full_layer = next((layer for layer in self.layers if not layer.is_linear_attention), None)
        if first_full_layer is not None:
            self.kpool_meta_builder = CudaKPoolMetadata(config.index_kpool, config.index_topk,
                                                        first_full_layer.self_attn.indexer.get_block_cache)
        self.norm = RMSNorm(config.hidden_size,
                            config.rms_norm_eps,
                            quant_config=None,
                            dtype=dtype,
                            device=device)

    def _sequence_parallel(self, inputs, metadata):
        if inputs.device.type != 'npu' or metadata is None or inputs.size(0) != 1 or not inputs.size(1):
            return None
        decoding = metadata.is_decoding or getattr(metadata, 'is_multi_token_decoding', False)
        flag = 'LMDEPLOY_ASCEND_DECODE_SP' if decoding else 'LMDEPLOY_ASCEND_PREFILL_SP'
        if os.getenv(flag) != '1':
            return None
        ctx = get_dist_manager().current_context()
        cfg = ctx.dist_config
        tp = cfg.attn_tp
        if tp <= 1 or cfg.ep <= 1:
            return None
        moe_metadata = get_step_ctx_manager().current_context().moe_metadata
        if moe_metadata is None or moe_metadata.tp_size != tp:
            return None
        if moe_metadata.moe_comm_type.uses_active_mask:
            active = moe_metadata.x_active_mask
            if active is None or active.numel() < inputs.size(1):
                return None
        if any(not hasattr(layer.mlp.experts, 'forward_sequence_parallel')
               for layer in self.layers if isinstance(layer.mlp, Glm5NextMoE)):
            return None
        group = ctx.attn_tp_group
        layout = _GlmSequenceParallel(inputs.size(1), tp, group.rank, group.gpu_group, is_decoding=decoding)
        return layout.with_moe_metadata(moe_metadata)

    def forward(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor | None,
        past_key_values: list[Sequence[torch.Tensor]],
        attn_metadata: Any,
        state_ids: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        all_routed_experts: torch.Tensor | None = None,
        kpool_all_fit: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        del position_ids  # GLM-5.3 text attention has qk_rope_head_dim == 0.
        if state_ids is None:
            raise RuntimeError('GLM-5.3 KDA requires stable state cache ids.')
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        kpool_metadata = None
        if inputs_embeds.device.type == 'cuda' and self.kpool_meta_builder is not None:
            kpool_metadata = self.kpool_meta_builder.forward(attn_metadata, inputs_embeds.size(1), kpool_all_fit)
        sequence_parallel = self._sequence_parallel(inputs_embeds, attn_metadata)
        token_count = inputs_embeds.size(1)
        if sequence_parallel is not None:
            inputs_embeds = sequence_parallel.shard(inputs_embeds)
        hidden_states = inputs_embeds.unsqueeze(2).repeat(1, 1, self.config.hc_mult, 1)
        kda_metadata = self.gated_delta_meta_builder(token_count,
                                      self.config.linear_conv_kernel_dim,
                                      state_ids, attn_metadata)
        if getattr(kda_metadata, 'packed_state', None) is not None:
            attn_metadata.packed_state = kda_metadata.packed_state
        if len(past_key_values) != len(self.layers):
            raise RuntimeError(
                f'GLM-5.3 expects {len(self.layers)} layer caches, got {len(past_key_values)}.'
            )
        if hidden_states.device.type == 'npu':
            from lmdeploy.pytorch.backends.ascend.kpool import build_pool_key_metadata

            kpool_metadata = build_pool_key_metadata(
                attn_metadata, token_count, self.config.index_kpool, self.config.index_topk)
        hc_state = None
        num_tokens = hidden_states.size(0) * hidden_states.size(1)
        is_cuda = hidden_states.device.type == 'cuda'
        small_cuda_batch = is_cuda and num_tokens <= 32
        fuse_mhc = (is_cuda and self.layers[0].hc_prepost.can_fuse_decode(
            hidden_states, self.norm.weight, attn_metadata.is_decoding))
        if is_cuda and not small_cuda_batch and not attn_metadata.is_decoding:
            fuse_mhc = self.layers[0].hc_prepost.can_fuse_prefill(hidden_states)
        prepare_hc_fp32 = small_cuda_batch and not fuse_mhc
        aux_hidden_states = []
        for idx, (layer, past_key_value) in enumerate(zip(self.layers, past_key_values)):
            capture_aux = idx in self.aux_hidden_state_layers
            kpool_tail_state = None
            if not layer.is_linear_attention:
                past_key_value, kpool_tail_state = past_key_value[:-2], past_key_value[-2:]
            hidden_states, hc_state = layer(
                hidden_states, past_key_value=past_key_value, attn_metadata=attn_metadata,
                kda_metadata=kda_metadata, kpool_tail_state=kpool_tail_state, state_ids=state_ids,
                kpool_metadata=kpool_metadata, hc_state=hc_state, fuse_mhc=fuse_mhc,
                prepare_hc_fp32=prepare_hc_fp32, all_routed_experts=all_routed_experts,
                sequence_parallel=sequence_parallel, materialize_ffn_post=capture_aux)
            if capture_aux:
                aux = hidden_states.mean(dim=2)
                aux_hidden_states.append(sequence_parallel.gather(aux) if sequence_parallel is not None else aux)
        hidden_states = self.norm(hidden_states.mean(dim=2))
        if sequence_parallel is not None:
            hidden_states = sequence_parallel.gather(hidden_states)
        if aux_hidden_states:
            return dict(hidden_states=hidden_states, aux_hidden_states=torch.cat(aux_hidden_states, dim=-1))
        return hidden_states

    def get_input_embeddings(self):
        return self.embed_tokens


class Glm5NextForConditionalGeneration(DeepseekV32ForCausalLM, PiecewiseCudaGraphMixin):
    """GLM-5.3 conditional-generation wrapper for text, image and video."""

    # Padding changes BF16 projection rounding. Preserve the original GEMM
    # row count; partial prefill buckets retain the eager numerical path.
    piecewise_cuda_graph_token_padding = False

    packed_modules_mapping = {
        'fg_a_proj': ['f_a_proj', 'g_a_proj'],
    }

    def __init__(self,
                 config: Any,
                 ctx_mgr: StepContextManager,
                 dtype: torch.dtype | None = None,
                 device: torch.device | None = None):
        nn.Module.__init__(self)
        self.routed_experts_shape = (config.text_config.num_hidden_layers, config.text_config.num_experts_per_tok)
        self.enable_return_routed_experts = get_build_model_context().enable_return_routed_experts
        self.mm_config = config
        self.config = config.text_config
        self.quantization_config = getattr(config, 'quantization_config', None)
        if self.quantization_config is not None:
            self.config.quantization_config = self.quantization_config
        self.dtype = dtype
        self.ctx_mgr = ctx_mgr
        self.input_processor = Glm5NextInputProcessor(config, dtype)
        self.visual = Glm5NextVisionModel(config.vision_config,
                                          dtype=dtype,
                                          device=device)
        self.model = Glm5NextModel(self.config, dtype=dtype, device=device)
        self.lm_head = ParallelLMHead(self.config.vocab_size,
                                      self.config.hidden_size,
                                      bias=False,
                                      dtype=dtype,
                                      device=device)
        if self.config.tie_word_embeddings:
            self.lm_head.tie_weights(self.model.get_input_embeddings())
        self._load_buffers = {}

    @property
    def mega_moe(self):
        return self.model.mega_moe

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: list[Sequence[torch.Tensor]],
        attn_metadata: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        state_ids: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        grid_thw: torch.Tensor | None = None,
        vision_groups: list[dict[str, Any]] | None = None,
        vision_prompt_order: list[int] | None = None,
        multimodal_mask: torch.Tensor | None = None,
        return_input_embeds: bool = False,
        kpool_all_fit: bool = False,
        **kwargs,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        if inputs_embeds is None and (vision_groups or
                                      pixel_values is not None):
            inputs_embeds = self.get_input_embeddings()(input_ids)
            if vision_groups:
                grouped_outputs = []
                for group in vision_groups:
                    group_values = group['pixel_values'].to(
                        dtype=inputs_embeds.dtype)
                    grouped_outputs.append(
                        self.visual(group_values, group['grid_thw']))
                if vision_prompt_order is None:
                    if len(vision_groups) != 1:
                        raise ValueError(
                            'vision_prompt_order is required for multiple '
                            'modality groups.')
                    vision_prompt_order = vision_groups[0]['flat_indices']
                vision_embeddings = self._restore_vision_prompt_order(
                    vision_groups, grouped_outputs, vision_prompt_order)
            else:
                # Keep the legacy single visual-call input contract available
                # to callers that still pass pixel_values/grid_thw directly.
                pixel_values = pixel_values.to(dtype=inputs_embeds.dtype)
                vision_embeddings = self.visual(pixel_values, grid_thw)
            num_slots = int(multimodal_mask.sum().item())
            if num_slots != vision_embeddings.shape[0]:
                raise ValueError(
                    'multimodal token/embedding count mismatch: '
                    f'{num_slots} token slots for '
                    f'{vision_embeddings.shape[0]} embeddings.')
            scatter_mask = multimodal_mask.unsqueeze(-1).expand_as(
                inputs_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(
                scatter_mask, vision_embeddings.to(inputs_embeds))
        if return_input_embeds and inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        all_routed_experts = None
        if self.enable_return_routed_experts:
            num_tokens = inputs_embeds.size(1) if inputs_embeds is not None else input_ids.size(1)
            # Capture logical expert ids before EP dispatch. Dense layers keep
            # the same sentinel as other models' router-replay outputs.
            all_routed_experts = input_ids.new_full(
                (num_tokens, self.config.num_hidden_layers, self.config.num_experts_per_tok),
                torch.iinfo(torch.uint16).max,
                dtype=torch.uint16,
            )
        hidden_states = self.model(input_ids=input_ids,
                          position_ids=position_ids,
                          past_key_values=past_key_values,
                          attn_metadata=attn_metadata,
                          inputs_embeds=inputs_embeds,
                          state_ids=state_ids,
                          all_routed_experts=all_routed_experts,
                          kpool_all_fit=kpool_all_fit)
        if isinstance(hidden_states, dict):
            outputs = hidden_states
        elif all_routed_experts is None and not return_input_embeds:
            return hidden_states
        outputs = hidden_states if isinstance(hidden_states, dict) else dict(hidden_states=hidden_states)
        if all_routed_experts is not None:
            outputs['all_routed_experts'] = all_routed_experts
        if return_input_embeds:
            outputs['target_inputs_embeds'] = inputs_embeds
        return outputs

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def get_outputs_cudagraph(self, output_buffers, input_ids, **kwargs):
        """Return only live embeddings and block-draft features from the graph
        bucket."""
        outputs = super().get_outputs_cudagraph(output_buffers, input_ids, **kwargs)
        for name in ('target_inputs_embeds', 'aux_hidden_states'):
            if name in output_buffers:
                outputs[name] = output_buffers[name][:, :input_ids.size(-1)]
        return outputs

    def get_input_processor(self):
        """Return the model-specific image/video input processor."""
        return self.input_processor

    @staticmethod
    def _multimodal_token_mask(
        input_ids: torch.Tensor,
        mm_inputs: list[Any],
    ) -> torch.Tensor:
        """Build a mask from the token ids owned by the MM input records."""
        token_ids = set()
        for item in mm_inputs:
            meta = item.meta or {}
            token_id = (meta.get('image_token_id')
                        if item.modality == Modality.IMAGE else
                        meta.get('video_token_id'))
            if token_id is not None:
                token_ids.add(int(token_id))
        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for token_id in token_ids:
            mask |= input_ids == token_id
        return mask

    @staticmethod
    def _vision_grid(item: Any) -> list[torch.Tensor]:
        """Return image grids, splitting video temporal units like SGLang."""
        grid = torch.as_tensor(item.meta['grid_thw'],
                               dtype=torch.long).reshape(3).cpu()
        if item.modality != Modality.VIDEO:
            return [grid]
        t, h, w = grid.tolist()
        return [torch.tensor([1, h, w], dtype=torch.long) for _ in range(t)]

    def _group_vision_inputs(
        self,
        input_multimodals: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[int], list[Any]]:
        """Pack visual calls by modality while retaining prompt item order."""
        records = []
        for batch_index, batch_item in enumerate(input_multimodals):
            for item in batch_item.get('mm_data', []):
                records.append(
                    dict(batch_index=batch_index,
                         flat_index=len(records),
                         item=item))

        groups = []
        for modality in (Modality.IMAGE, Modality.VIDEO, Modality.AUDIO):
            selected = [
                record for record in records
                if record['item'].modality == modality
            ]
            if not selected:
                continue
            split_sizes = [
                int(record['item'].end - record['item'].start)
                for record in selected
            ]
            if any(size <= 0 for size in split_sizes):
                raise ValueError(
                    'multimodal spans must have positive lengths.')
            groups.append(
                dict(modality=modality,
                     pixel_values=torch.cat(
                         [record['item'].data for record in selected], dim=0),
                     grid_thw=torch.stack([
                         grid for record in selected
                         for grid in self._vision_grid(record['item'])
                     ],
                                          dim=0),
                     flat_indices=[
                         record['flat_index'] for record in selected
                     ],
                     split_sizes=split_sizes))

        prompt_order = [
            record['flat_index']
            for record in sorted(
                records,
                key=lambda record: (record['batch_index'],
                                    record['item'].start,
                                    record['item'].end,
                                    record['flat_index']))
        ]
        return groups, prompt_order, [record['item'] for record in records]

    @staticmethod
    def _restore_vision_prompt_order(
        vision_groups: list[dict[str, Any]],
        grouped_outputs: list[torch.Tensor],
        prompt_order: list[int],
    ) -> torch.Tensor:
        """Split modality outputs per item and concatenate by prompt span."""
        if len(vision_groups) != len(grouped_outputs):
            raise ValueError(
                'one visual output tensor is required per modality group.')

        chunks_by_flat_index = {}
        for group, output in zip(vision_groups, grouped_outputs):
            split_sizes = group['split_sizes']
            expected_rows = sum(split_sizes)
            if output.shape[0] != expected_rows:
                modality = group['modality']
                raise ValueError(
                    f'{modality.value} visual output has {output.shape[0]} '
                    f'rows; expected {expected_rows} from prompt spans.')
            chunks = torch.split(output, split_sizes, dim=0)
            for flat_index, chunk in zip(group['flat_indices'], chunks):
                if flat_index in chunks_by_flat_index:
                    raise ValueError(
                        f'duplicate visual flat index: {flat_index}.')
                chunks_by_flat_index[flat_index] = chunk

        if set(chunks_by_flat_index) != set(prompt_order):
            raise ValueError(
                'visual items and prompt-order items do not match.')
        return torch.cat(
            [chunks_by_flat_index[index] for index in prompt_order], dim=0)

    def get_decode_warmup_variants(self) -> tuple[dict, ...]:
        # Select both graphs with the same safe dummy KV lengths and block table.
        return ({'kpool_all_fit': False}, {'kpool_all_fit': True})

    def get_cudagraph_extra_key(self, kpool_all_fit: bool = False, **kwargs) -> tuple:
        # A replay cannot switch the captured index selection or TP collectives.
        return (kpool_all_fit,)

    def _kpool_all_fit(self, context: StepContext) -> bool:
        if not context.is_decoding or context.input_ids.device.type != 'cuda':
            return False
        # DP ranks must capture/replay the same graph variant, including dummy
        # ranks. An unknown bound takes the normal selection path.
        bound = context.max_kv_seqlen
        if context.dp_meta is not None:
            if not context.dp_meta.dp_is_decoding:
                return False
            bound = context.dp_meta.max_kv_seqlen
        return bound is not None and 0 < bound <= kpool_all_fit_limit(self.config)

    def prepare_inputs_for_generation(
        self,
        past_key_values: list[Sequence[torch.Tensor]],
        inputs_embeds: torch.Tensor | None = None,
        context: StepContext | None = None,
    ):
        named_states = context.named_state_caches
        replay_enabled = named_states is not None and GDN_REPLAY_CURSOR_CACHE_NAME in named_states
        required_states = (GLM5_KPOOL_TAIL_K_STATE, GLM5_KPOOL_TAIL_SCORE_STATE)
        if not replay_enabled:
            required_states += (GLM5_KDA_CONV_STATE, GLM5_KDA_RECURRENT_STATE)
        if named_states is None:
            raise RuntimeError('GLM-5.3 requires named state caches.')
        missing = [name for name in required_states if name not in named_states]
        if missing:
            raise RuntimeError(
                f'GLM-5.3 is missing named state caches: {missing}.')

        # Replay KDA banks are layer-scoped. Baseline KDA and KPool specs
        # pack compact layer rows inside each request slot; transpose those
        # banks once into layer-major views.
        if replay_enabled:
            build = self.ctx_mgr.build_ctx
            linear_caches = [
                build_gated_delta_replay_state(named_states, layer_id,
                                               build.replayssm_buffer_len, build.num_spec_tokens + 1,
                                               getattr(context, 'replayssm_force_flush', None))
                for layer_id in range(self.config.num_hidden_layers)
                if is_glm5_kda_layer(self.config, layer_id)
            ]
        else:
            kda_conv = named_states[GLM5_KDA_CONV_STATE].transpose(0, 1)
            kda_recurrent = named_states[GLM5_KDA_RECURRENT_STATE].transpose(0, 1)
            linear_caches = list(zip(kda_conv, kda_recurrent))
        tail_k = named_states[GLM5_KPOOL_TAIL_K_STATE].transpose(0, 1)
        tail_score = named_states[
            GLM5_KPOOL_TAIL_SCORE_STATE].transpose(0, 1)
        kpool_tail_states = list(zip(tail_k, tail_score))
        full_caches = list(past_key_values)
        interleaved_caches = []
        for layer_idx in range(self.config.num_hidden_layers):
            if is_glm5_kda_layer(self.config, layer_idx):
                interleaved_caches.append(linear_caches.pop(0))
            else:
                interleaved_caches.append((*full_caches.pop(0), *kpool_tail_states.pop(0)))
        if linear_caches or full_caches:
            raise RuntimeError(
                'GLM-5.3 cache counts do not match its hybrid layer map.')

        input_ids = context.input_ids
        pixel_values = None
        grid_thw = None
        vision_groups = None
        vision_prompt_order = None
        multimodal_mask = None
        if context.input_multimodals is not None:
            (vision_groups, vision_prompt_order,
             mm_inputs) = self._group_vision_inputs(
                 context.input_multimodals)
            if vision_groups:
                multimodal_mask = self._multimodal_token_mask(
                    input_ids, mm_inputs)

        vision_embeddings = context.input_embeddings
        vision_embedding_indexing = context.input_embedding_indexing
        if vision_embeddings is not None and len(vision_embeddings) > 0:
            if inputs_embeds is None:
                inputs_embeds = self.get_input_embeddings()(input_ids)
            inputs_embeds[:,
                          vision_embedding_indexing, :] = vision_embeddings.to(
                              inputs_embeds)

        return dict(input_ids=input_ids,
                    kpool_all_fit=self._kpool_all_fit(context),
                    position_ids=context.position_ids,
                    past_key_values=interleaved_caches,
                    attn_metadata=context.attn_metadata,
                    inputs_embeds=inputs_embeds,
                    state_ids=context.state_offsets,
                    pixel_values=pixel_values,
                    grid_thw=grid_thw,
                    vision_groups=vision_groups,
                    vision_prompt_order=vision_prompt_order,
                    multimodal_mask=multimodal_mask,
                    # Mixed DP decode reuses the global prefill graph. Its output
                    # contract must match the plan captured during prefill warmup.
                    return_input_embeds=(
                        self.ctx_mgr.build_ctx.num_spec_tokens > 0
                        and not context.global_is_decoding()))

    @staticmethod
    def _layer_idx(name: str) -> int | None:
        match = re.search(r'\.layers\.(\d+)\.', name)
        return None if match is None else int(match.group(1))

    def load_lora_weights(self, weights: Iterable[tuple[str, torch.Tensor]], adapter_id: int):
        """Load adapters after checking compatibility with shared-expert
        fusion."""
        from lmdeploy.pytorch.adapter.adapter import load_lora_weights

        if self.mega_moe is not None:
            # Validate the checkpoint before copying any tensors. Every EP rank
            # sees the same keys, including split gate/up names before packing.
            weights = list(weights)
            for name, _ in weights:
                if '.mlp.shared_experts.' in name:
                    raise ValueError(f'SM90 MegaMoE cannot fuse shared-expert LoRA weight {name!r}. '
                                     'Use --moe-backend default for this adapter.')
        load_lora_weights(self, weights, adapter_id)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], *,
                     is_mtp: bool = False):
        """Load both towers through LMDeploy's TP-aware weight loaders."""
        stacked_params_mapping = [
            ('.gate_up_proj', '.gate_proj', 0),
            ('.gate_up_proj', '.up_proj', 1),
        ]
        kda_params_mapping = [
            ('.fg_a_proj', '.f_a_proj', 0),
            ('.fg_a_proj', '.g_a_proj', 1),
            ('.qkv_proj', '.q_proj', 'q'),
            ('.qkv_proj', '.k_proj', 'k'),
            ('.qkv_proj', '.v_proj', 'v'),
            ('.qkv_conv1d', '.q_conv1d', 'q'),
            ('.qkv_conv1d', '.k_conv1d', 'k'),
            ('.qkv_conv1d', '.v_conv1d', 'v'),
        ]
        expert_params_mapping = []
        for expert_id in range(self.config.n_routed_experts):
            expert_params_mapping.extend([
                ('.experts.gate_up', f'.experts.{expert_id}.gate_proj',
                 expert_id, 'gate'),
                ('.experts.gate_up', f'.experts.{expert_id}.up_proj',
                 expert_id, 'up'),
                ('.experts.down', f'.experts.{expert_id}.down_proj', expert_id,
                 'down'),
            ])

        params_dict = dict(self.named_parameters())
        quant_config = getattr(self, 'quantization_config', None)
        modelslim = (quant_config or {}).get('quant_method') == 'modelslim'

        def load_mlp_weight(name, tensor, **kwargs):
            load_weight(params_dict[name], tensor, **kwargs)
            if '.shared_experts.' in name:
                replica = params_dict.get(name.replace('.shared_experts.', '.prefill_shared_experts.'))
                if replica is not None:
                    load_weight(replica, tensor, **kwargs)
            elif '.mlp.' in name:
                replica = params_dict.get(name.replace('.mlp.', '.prefill_dense_mlp.', 1))
                if replica is not None:
                    load_weight(replica, tensor, **kwargs)

        for checkpoint_name, loaded_weight in weights:
            if modelslim:
                if checkpoint_name == 'rot.weight' or checkpoint_name.endswith('.weight_offset'):
                    continue
                if checkpoint_name.endswith('.weight_scale'):
                    checkpoint_name = checkpoint_name.removesuffix('.weight_scale') + '.scale'
                checkpoint_name = checkpoint_name.replace('.self_attn.forget_gate.', '.self_attn.')
                checkpoint_name = re.sub(r'\.(attn|ffn)_hc\.(fn|base|scale)$', r'.hc_\1_\2', checkpoint_name)
                if is_mtp and '.embed_tokens.' in checkpoint_name:
                    continue
            is_visual_weight = checkpoint_name.startswith('model.visual.')
            if checkpoint_name.startswith('model.visual.'):
                if getattr(self.visual, '_is_dummy_mod', False):
                    continue
                name = checkpoint_name.replace('model.visual.', 'visual.', 1)
            else:
                name = checkpoint_name.replace('model.language_model.',
                                               'model.', 1)
            layer_idx = self._layer_idx(name)
            if is_mtp:
                if layer_idx != self.config.num_hidden_layers:
                    continue
                name = self._rewrite_spec_layer_name(layer_idx, name)
            elif layer_idx is not None and layer_idx >= self.config.num_hidden_layers:
                # Predictor weights are loaded by Glm5NextMTPModel.
                continue
            if 'rotary_emb.' in name:
                continue
            if self.config.tie_word_embeddings and name == 'lm_head.weight':
                continue

            if is_visual_weight and '.attn.qkv.' in name:
                param = params_dict[name]
                query, key, value = param.weight_spliter(loaded_weight)
                load_weight(param, query, shard_id='q')
                load_weight(param, key, shard_id='k')
                load_weight(param, value, shard_id='v')
                continue

            if modelslim and ('.q_a_proj.' in name or '.kv_a_proj_with_mqa.' in name):
                load_weight(params_dict[name], loaded_weight)
                continue

            if '.experts.' in name:
                self._load_weight_experts(name, loaded_weight, params_dict,
                                          expert_params_mapping)
                continue

            is_kda = (layer_idx is not None
                      and is_glm5_kda_layer(self.config, layer_idx)
                      and '.self_attn.' in name)
            if is_kda:
                for param_name, weight_name, shard_id in kda_params_mapping:
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)
                    load_weight(params_dict[name],
                                loaded_weight,
                                shard_id=shard_id)
                    break
                else:
                    load_weight(params_dict[name], loaded_weight)
                continue

            if layer_idx is not None and '.self_attn.' in name:
                if '.self_attn.indexer.' in name:
                    # KPool projections are replicated (not TP-sharded), and
                    # their seven checkpoint tensors map one-to-one.
                    load_weight(params_dict[name], loaded_weight)
                    continue
                self._load_weight_attention(name,
                                            loaded_weight,
                                            params_dict,
                                            update_pe_mapping=[])
                continue

            if name.endswith(('.hc_attn_fn', '.hc_ffn_fn')):
                # The model stores both projections as FP32. Only use TF32
                # MMA when the checkpoint coefficients are exactly BF16.
                params_dict[name].hc_from_bf16 = loaded_weight.dtype == torch.bfloat16
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                load_mlp_weight(name, loaded_weight, shard_id=shard_id)
                break
            else:
                load_mlp_weight(name, loaded_weight)


class Glm5NextMTPAttention(Glm5NextSparseAttention):
    """The predictor's KPool tail is reconstructed from pageable token data.

    Draft forwards can revisit accepted positions after multiple proposals. Keeping raw index keys/scores in its cache
    avoids private mutable request state and reuses the normal cache allocation, sizing and sleep lifecycle. Only the
    single MTP layer requests this additional cache.
    """

    _TOKEN_CACHE = 'glm5_mtp_kpool_tokens'

    def get_block_cache_requests(self, context):
        # Store resumes at a full 64-token owner. Its first draft forward
        # needs no earlier raw tail and rebuilds this cache from new tokens.
        return (BlockCacheRequest(
            name=self._TOKEN_CACHE,
            shape=(context.geometry.kernel_block_size, 2, self.indexer.head_dim),
            dtype=torch.bfloat16,
            per_row_contiguous=True,
            store_cacheable=False),)

    def bind_block_cache(self, binding):
        if binding.cache_name != self._TOKEN_CACHE:
            raise ValueError(f'Unexpected MTP token cache: {binding.cache_name}')
        self._token_cache_binding = binding

    def _update_kpool_cache(self, hidden_states, tail_state, state_ids,
                            attn_metadata):
        binding = self._token_cache_binding
        caches = get_step_ctx_manager().current_context().block_caches
        cache = (caches.row(binding.cache_name, binding.consumer_row)
                 if hasattr(caches, 'row') else
                 caches[binding.cache_name][binding.consumer_row])
        if cache.device.type == 'npu':
            from lmdeploy.pytorch.backends.ascend.kpool import update_mtp_cache

            return update_mtp_cache(self.indexer, cache, hidden_states, attn_metadata)
        if not cache.is_cuda:
            raise RuntimeError('GLM-5.3 KPool cache updates require CUDA tensors.')
        key = self.indexer.project_key(hidden_states)[0]
        score = self.indexer.project_compress_score(hidden_states)[0]
        tail_keys, tail_scores, state_ids = kpool_gather_token_tail_cuda(
            cache, attn_metadata.block_offsets, attn_metadata.q_seqlens,
            attn_metadata.kv_seqlens, self.index_kpool)
        if attn_metadata.is_decoding:
            batch = state_ids.numel()
            if not batch or key.size(0) % batch:
                raise RuntimeError('KPool decode rows must be divisible by request count.')
            steps = key.size(0) // batch
            result = self.indexer.get_block_cache()
            kpool_decode_update_cuda(
                key.unflatten(0, (batch, steps)), score.unflatten(0, (batch, steps)),
                tail_keys, tail_scores, state_ids, None,
                result, attn_metadata.block_offsets, self.indexer.index_kpool_compress_ape,
                self.index_kpool, self.indexer.scale_fmt is not None,
                q_seqlens=attn_metadata.q_seqlens, kv_seqlens=attn_metadata.kv_seqlens)
        else:
            result = self._write_kpool_prefill_pools(
                key, score, (tail_keys, tail_scores), state_ids >= 0, attn_metadata)
        kpool_write_token_cache_cuda(
            cache, key, score, attn_metadata.block_offsets,
            attn_metadata.q_seqlens, attn_metadata.kv_seqlens,
            attn_metadata.cu_seqlens_q)
        return result


class Glm5NextMTPDecoderLayer(nn.Module):
    """Checkpoint predictor block: GLM MLA/MoE with plain residuals, no mHC."""

    def __init__(self, config, layer_idx, dtype=None, device=None):
        super().__init__()
        self.self_attn = Glm5NextMTPAttention(config, layer_idx, dtype=dtype, device=device)
        self.mlp = Glm5NextMoE(config, layer_idx, dtype=dtype, device=device)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps,
                                       dtype=dtype, device=device)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps,
                                                dtype=dtype, device=device)

    def forward(self, hidden_states, rotary_pos_emb, past_key_value,
                attn_metadata=None, topk_indices_buffer=None,
                skip_topk=False, **kwargs):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Only the first draft selects indices. Later drafts still update
        # the cache but reuse the saved selection from the first window.
        kpool_metadata = None
        if hidden_states.device.type == 'npu' and not skip_topk and attn_metadata is not None:
            from lmdeploy.pytorch.backends.ascend.kpool import build_pool_key_metadata

            kpool_metadata = build_pool_key_metadata(
                attn_metadata, hidden_states.size(1), self.self_attn.index_kpool, self.self_attn.index_topk)
        hidden_states = self.self_attn(
            hidden_states, past_key_value, attn_metadata,
            topk_indices_buffer=topk_indices_buffer, skip_topk=skip_topk, kpool_metadata=kpool_metadata)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual


class Glm5NextMTPModel(GlmMoeDsaMTPModel):
    """Reuse the shared GLM/DeepSeek predictor, proposer and CUDA Graph
    flow."""

    uses_shared_input_embeddings = True

    def __init__(self, config, ctx_mgr, dtype=None, device=None):
        nn.Module.__init__(self)
        self.config = config.text_config
        self.quantization_config = getattr(config, 'quantization_config', None)
        if self.quantization_config is not None:
            self.config.quantization_config = self.quantization_config
        self.dtype = dtype
        self.ctx_mgr = ctx_mgr
        self.model = GlmMoeDsaMultiTokenPredictor(
            self.config, dtype=dtype, device=device,
            decoder_layer_cls=Glm5NextMTPDecoderLayer)
        self.uses_dsa_topk_buffer = getattr(self.config, 'index_share_for_mtp_iteration', False)
        self.topk_indices_buffer = (
            DSATopKIndicesBuffer(self.config.index_topk + self.config.index_kpool - 1)
            if self.uses_dsa_topk_buffer else None)
        self.is_rot_used = bool((self.quantization_config or {}).get(
            'quant_description', {}).get('is_rot_used', False))
        self.rot = (nn.Linear(self.config.hidden_size, self.config.hidden_size,
                              bias=False, dtype=dtype, device=device)
                    if self.is_rot_used else None)
        self._rot_loaded = self.rot is None
        # QuaRot folds distinct final norm weights into the target and draft
        # projections. Only the embedding table is still shared.
        self.draft_head = (ParallelLMHead(self.config.vocab_size, self.config.hidden_size,
                                          bias=False, dtype=dtype, device=device)
                           if self.is_rot_used else None)
        self._draft_head_loaded = self.draft_head is None
        self._load_buffers = {}

    def forward(self, input_ids, position_ids, target_hidden_states, *args,
                **kwargs):
        """Rotate target features when required by the checkpoint and run the
        predictor."""
        if self.rot is not None:
            if not self._rot_loaded:
                raise ValueError('GLM-5.3 MTP requires rot.weight when the '
                                 'quantization config sets is_rot_used.')
            if not self._draft_head_loaded:
                raise ValueError('GLM-5.3 QuaRot MTP requires shared_head.head.weight.')
            # ModelSlim exports a single target rotation. Recursive drafts
            # reuse it as an approximation for the predictor hidden states.
            target_hidden_states = self.rot(target_hidden_states)
        kwargs.pop('moe_metadata', None)
        return super().forward(input_ids, position_ids, target_hidden_states,
                               *args, **kwargs)

    def prepare_inputs_for_generation(self, past_key_values, inputs_embeds=None,
                                      context=None):
        """Reuse target embeddings when the generation context provides
        them."""
        if context.target_inputs_embeds is not None:
            inputs_embeds = context.target_inputs_embeds
        return super().prepare_inputs_for_generation(past_key_values, inputs_embeds, context)

    _layer_idx = staticmethod(Glm5NextForConditionalGeneration._layer_idx)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """Keep the top-level rotation and predictor weights needed for
        streamed loading."""
        # Run:ai filters shards before load_weights sees the top-level rotation.
        if name == 'rot.weight':
            return self.rot is None
        if name.endswith('.embed_tokens.weight'):
            return True
        if name.endswith('.shared_head.head.weight') and getattr(self, 'draft_head', None) is None:
            return True
        return super().is_unused_checkpoint_weight(name)

    def load_weights(self, weights):
        """Load the predictor layer and any separate QuaRot projection and
        rotation weights."""
        def _mtp_weights():
            for name, weight in weights:
                if name == 'rot.weight':
                    if self.rot is not None:
                        load_weight(self.rot.weight, weight)
                        self._rot_loaded = True
                    continue
                if self._layer_idx(name) != self.config.num_hidden_layers:
                    continue
                if name.endswith('.shared_head.head.weight'):
                    if self.draft_head is not None:
                        load_weight(self.draft_head.weight, weight)
                        self._draft_head_loaded = True
                    continue
                yield name, weight

        Glm5NextForConditionalGeneration.load_weights(self, _mtp_weights(),
                                                      is_mtp=True)
