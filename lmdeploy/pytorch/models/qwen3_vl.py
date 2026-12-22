# Copyright (c) OpenMMLab. All rights reserved.

import math
from collections.abc import Iterable
from functools import lru_cache
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers.configuration_utils import PretrainedConfig

from lmdeploy.pytorch.engine.input_process import BaseModelInputProcessor, PreprocessInputResult
from lmdeploy.pytorch.model_inputs import StepContext, StepContextManager
from lmdeploy.pytorch.multimodal.data_type import MultiModalData, get_image_mrope_pos_ids
from lmdeploy.pytorch.nn import LayerNorm, build_rotary_embedding_from_config
from lmdeploy.pytorch.nn.linear import build_colwise_linear, build_rowwise_linear
from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight
from lmdeploy.vl.constants import Modality

from .patch import add_prefix
from .qwen2_5_vl import Qwen2_5_VisionRotaryEmbedding as Qwen3VLVisionRotaryEmbedding
from .qwen2_5_vl import Qwen2_5_VLVisionAttention as Qwen3VLVisionAttention
from .qwen3 import Qwen3model
from .utils.cudagraph import CudaGraphMixin
from .utils.model import DeployModelMixinV1, vlm_model


class Qwen3VLTextModel(Qwen3model):
    """Text part of Qwen3VL.

    not a pure text-only model, as DeepStack integrates visual features into the early hidden states.
    """

    def __init__(self,
                 config: PretrainedConfig,
                 dtype: torch.dtype = None,
                 device: torch.device = None,
                 prefix: str = ''):
        super().__init__(config=config, dtype=dtype, device=device, prefix=prefix)

        # build rotary embedding
        self.rotary_emb = build_rotary_embedding_from_config(config, device=device)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: list[torch.FloatTensor] | None = None,
        attn_metadata: Any = None,
        inputs_embeds: torch.FloatTensor | None = None,
        mrope_position_ids: torch.LongTensor = None,
        # args for deepstack
        visual_pos_masks: torch.Tensor | None = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
    ):
        """Rewrite of LlamaModel.forward."""

        # token embedding
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        hidden_states = inputs_embeds

        # rotary embedding
        if mrope_position_ids is None:
            cos, sin = self.rotary_emb(hidden_states, position_ids)
        else:
            mrope_position_ids = mrope_position_ids.unsqueeze(1)
            cos, sin = self.rotary_emb(hidden_states, mrope_position_ids)

        cos, sin = cos[0], sin[0]
        rotary_pos_emb = (cos, sin)

        # decoding
        residual = None
        for idx, decoder_layer in enumerate(self.layers):
            past_key_value = past_key_values[idx]
            hidden_states, residual = decoder_layer(
                hidden_states,
                rotary_pos_emb=rotary_pos_emb,
                past_key_value=past_key_value,
                residual=residual,
                attn_metadata=attn_metadata,
            )

            # add visual features to the hidden states of first several layers
            if deepstack_visual_embeds is not None and idx in range(len(deepstack_visual_embeds)):
                hidden_states = hidden_states + residual
                hidden_states = self._deepstack_process(
                    hidden_states,
                    visual_pos_masks,
                    deepstack_visual_embeds[idx],
                )
                residual = None

        # norm
        hidden_states, _ = self.norm(hidden_states, residual)

        return hidden_states

    def _deepstack_process(self, hidden_states: torch.Tensor, visual_pos_masks: torch.Tensor,
                           visual_embeds: torch.Tensor):
        visual_pos_masks = visual_pos_masks.to(hidden_states.device)
        visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
        local = torch.zeros_like(hidden_states)
        local.masked_scatter_(visual_pos_masks, visual_embeds)
        hidden_states += local
        return hidden_states


class Qwen3VLVisionPatchEmbed(nn.Module):

    def __init__(self,
                 config,
                 dtype: torch.dtype = None,
                 device: torch.device = None,
                 *,
                 use_linear_projection: bool = False) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size
        self.use_linear_projection = use_linear_projection

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(self.in_channels,
                              self.embed_dim,
                              kernel_size=kernel_size,
                              stride=kernel_size,
                              bias=True,
                              dtype=dtype,
                              device=device)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        if self.use_linear_projection:
            # Each input row is already one complete, non-overlapping patch.
            weight = self.proj.weight.flatten(1)
            patches = hidden_states.view(-1, weight.size(1)).to(dtype=target_dtype)
            return torch.nn.functional.linear(patches, weight, self.proj.bias)
        hidden_states = hidden_states.view(-1, self.in_channels, self.temporal_patch_size, self.patch_size,
                                           self.patch_size)
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states


class Qwen3VLVisionMLP(nn.Module):
    """Vision mlp."""

    def __init__(self,
                 config: PretrainedConfig,
                 dtype: torch.dtype = None,
                 device: torch.device = None,
                 prefix: str = ''):
        super().__init__()
        from transformers.activations import ACT2FN
        hidden_dim = config.hidden_size
        intermediate_size = config.intermediate_size
        quantization_config = getattr(config, 'quantization_config', None)
        # gate up
        self.linear_fc1 = build_colwise_linear(hidden_dim,
                                               intermediate_size,
                                               bias=True,
                                               dtype=dtype,
                                               device=device,
                                               quant_config=quantization_config,
                                               is_tp=True,
                                               prefix=add_prefix('linear_fc1', prefix))

        # gelu_pytorch_tanh
        self.act = ACT2FN[config.hidden_act]

        # down
        self.linear_fc2 = build_rowwise_linear(
            intermediate_size,
            hidden_dim,
            bias=True,
            dtype=dtype,
            device=device,
            quant_config=quantization_config,
            is_tp=True,
            prefix=add_prefix('linear_fc2', prefix),
        )

    def forward(self, x):
        """forward."""
        return self.linear_fc2(self.act(self.linear_fc1(x)))


class Qwen3VLVisionBlock(nn.Module):
    """Vision block."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_idx: int,
        dtype: torch.dtype = None,
        device: torch.device = None,
        prefix: str = '',
        norm_eps: float = 1e-6,
        *,
        enable_fp32_rotary: bool = False,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.norm1 = LayerNorm(config.hidden_size, eps=norm_eps, dtype=dtype, device=device)
        self.norm2 = LayerNorm(config.hidden_size, eps=norm_eps, dtype=dtype, device=device)

        self.attn = Qwen3VLVisionAttention(config,
                                           dtype=dtype,
                                           device=device,
                                           prefix=add_prefix('attn', prefix),
                                           enable_fp32_rotary=enable_fp32_rotary)

        self.mlp = Qwen3VLVisionMLP(config, dtype=dtype, device=device, prefix=add_prefix('mlp', prefix))

    def forward(self,
                hidden_states: torch.Tensor,
                cu_seqlens: torch.Tensor,
                rotary_pos_emb: torch.Tensor | None = None,
                *,
                fa3_max_seqlen: int | None = None) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            rotary_pos_emb=rotary_pos_emb,
            fa3_max_seqlen=fa3_max_seqlen,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class _ErfcGELU(nn.Module):
    """Evaluate exact GELU with a stable negative tail."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = x.float()
        return (0.5 * value * torch.erfc(-value * math.sqrt(0.5))).to(x.dtype)


class Qwen3VLVisionPatchMerger(nn.Module):

    def __init__(self,
                 config: PretrainedConfig,
                 use_postshuffle_norm=False,
                 dtype: torch.dtype = None,
                 device: torch.device = None,
                 prefix: str = '',
                 norm_eps: float = 1e-6,
                 *,
                 erfc_gelu: bool = False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = LayerNorm(self.hidden_size if use_postshuffle_norm else config.hidden_size,
                              eps=norm_eps,
                              dtype=dtype,
                              device=device)
        self.linear_fc1 = build_colwise_linear(
            self.hidden_size,
            self.hidden_size,
            bias=True,
            dtype=dtype,
            device=device,
            is_tp=True,
            prefix=add_prefix('linear_fc1', prefix),
        )
        self.act_fn = _ErfcGELU() if erfc_gelu else nn.GELU()
        self.linear_fc2 = build_rowwise_linear(
            self.hidden_size,
            config.out_hidden_size,
            bias=True,
            dtype=dtype,
            device=device,
            is_tp=True,
            prefix=add_prefix('linear_fc2', prefix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x


@vlm_model
class Qwen3VLVisionModel(nn.Module):
    """Vision transformer."""

    def __init__(self,
                 config: PretrainedConfig,
                 dtype: torch.dtype = None,
                 device: torch.device = None,
                 prefix: str = '',
                 norm_eps: float = 1e-6,
                 *,
                 qwen4_numerics: bool = False):
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.qwen4_numerics = qwen4_numerics
        self.patch_embed = Qwen3VLVisionPatchEmbed(config=config, dtype=dtype, device=device,
                                                   use_linear_projection=qwen4_numerics)
        vision_device = self.patch_embed.proj.weight.device
        self.use_fa3 = False
        if (qwen4_numerics and vision_device.type == 'cuda' and torch.version.cuda is not None
                and torch.cuda.get_device_capability(vision_device) == (9, 0)):
            from lmdeploy.pytorch.backends.cuda.attention import use_fa3

            self.use_fa3 = use_fa3

        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size, dtype=dtype, device=device)
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)

        head_dim = config.hidden_size // config.num_heads
        # CPU and CUDA power round differently for some of the vision frequencies.
        self.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(head_dim // 2, device=device,
                                                          compute_on_device=qwen4_numerics)

        self.blocks = nn.ModuleList([
            Qwen3VLVisionBlock(config,
                               layer_idx,
                               dtype=dtype,
                               device=device,
                               prefix=add_prefix(f'blocks.{layer_idx}', prefix),
                               norm_eps=norm_eps,
                               enable_fp32_rotary=qwen4_numerics) for layer_idx in range(config.depth)
        ])
        self.merger = Qwen3VLVisionPatchMerger(config=config,
                                               use_postshuffle_norm=False,
                                               dtype=dtype,
                                               device=device,
                                               prefix=add_prefix('merger', prefix),
                                               norm_eps=norm_eps,
                                               erfc_gelu=qwen4_numerics)

        if hasattr(config, 'deepstack_visual_indexes'):
            self.deepstack_visual_indexes = config.deepstack_visual_indexes
            self.deepstack_merger_list = nn.ModuleList([
                Qwen3VLVisionPatchMerger(config=config,
                                         use_postshuffle_norm=True,
                                         dtype=dtype,
                                         device=device,
                                         prefix=add_prefix(f'deepstack_merger_list.{dvi}', prefix),
                                         norm_eps=norm_eps)
                for dvi in range(len(config.deepstack_visual_indexes))
            ])

    @staticmethod
    @lru_cache(maxsize=1024)
    def rot_pos_ids(h: int, w: int, spatial_merge_size: int) -> torch.Tensor:
        h_div = h // spatial_merge_size
        w_div = w // spatial_merge_size

        hpos_ids = np.broadcast_to(np.arange(h).reshape(h, 1), (h, w))
        hpos_ids = hpos_ids.reshape(
            h_div,
            spatial_merge_size,
            w_div,
            spatial_merge_size,
        )
        hpos_ids = hpos_ids.transpose(0, 2, 1, 3)
        hpos_ids = hpos_ids.flatten()

        wpos_ids = np.broadcast_to(np.arange(w).reshape(1, w), (h, w))
        wpos_ids = wpos_ids.reshape(
            h_div,
            spatial_merge_size,
            w_div,
            spatial_merge_size,
        )
        wpos_ids = wpos_ids.transpose(0, 2, 1, 3)
        wpos_ids = wpos_ids.flatten()

        return torch.from_numpy(np.stack([hpos_ids, wpos_ids], axis=-1))

    def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
        """Rotary position embedding."""
        pos_ids = []

        for t, h, w in grid_thw:
            base = self.rot_pos_ids(int(h), int(w), self.spatial_merge_size)
            pos_ids.append(base if t == 1 else base.repeat(t, 1))

        pos_ids = torch.cat(pos_ids, dim=0)
        max_grid_size = grid_thw[:, 1:].max()
        rotary_pos_emb_full = self.rotary_pos_emb(max_grid_size)
        rotary_pos_emb = rotary_pos_emb_full[pos_ids].flatten(1)

        return rotary_pos_emb

    def _pos_embed_axis(self, size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        end = self.num_grid_per_side - 1
        if self.qwen4_numerics:
            steps = torch.arange(size, dtype=torch.float32, device=device)
            scale = end / (size - 1) if size > 1 else 0.0
            lower = (steps * scale).long()
            return lower, torch.add(-lower.float(), steps, alpha=scale)
        positions = torch.linspace(0, end, size, dtype=torch.float32, device=device)
        lower = positions.long()
        return lower, positions - lower

    # copy from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_vl.py#L474
    def fast_pos_embed_interpolate(self, grid_thw: list[list[int]]) -> torch.Tensor:
        num_grid_per_side = self.num_grid_per_side
        m_size = self.spatial_merge_size
        hidden_dim = self.pos_embed.embedding_dim
        device = self.pos_embed.weight.device

        outputs = []
        for t, h, w in grid_thw:
            h_floor, dh = self._pos_embed_axis(h, device)
            w_floor, dw = self._pos_embed_axis(w, device)
            h_ceil = torch.clamp(h_floor + 1, max=num_grid_per_side - 1)
            w_ceil = torch.clamp(w_floor + 1, max=num_grid_per_side - 1)

            # Create meshgrid view for all h, w vars
            dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing='ij')
            h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing='ij')
            h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing='ij')

            # original computation of weights
            # w00 = (1 - dh_grid) * (1 - dw_grid)
            # w01 = (1 - dh_grid) * dw_grid
            # w10 = dh_grid * (1 - dw_grid)
            # w11 = dh_grid * dw_grid
            # we reuse w11 here to avoid duplicate
            # dh_grid * dw_grid computation
            w11 = dh_grid * dw_grid
            if self.qwen4_numerics:
                w10 = torch.addcmul(dh_grid, dh_grid, dw_grid, value=-1)
                w01 = torch.addcmul(dw_grid, dh_grid, dw_grid, value=-1)
            else:
                w10 = dh_grid - w11
                w01 = dw_grid - w11
            w00 = 1 - dh_grid - w01

            h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
            w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
            h_grid_idx = h_grid * num_grid_per_side

            indices = (h_grid_idx + w_grid).reshape(4, -1)
            weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1)
            weights = weights.to(dtype=self.pos_embed.weight.dtype, device=device)

            embeds = self.pos_embed(indices)
            embeds *= weights
            if self.qwen4_numerics:
                # The Qwen4 reference rounds each corner addition to the embedding dtype.
                e00, e01, e10, e11 = embeds.unbind(dim=0)
                combined = e00 + e01 + e10 + e11
            else:
                combined = embeds.sum(dim=0)

            combined = combined.reshape(h // m_size, m_size, w // m_size, m_size, hidden_dim)
            combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
            repeated = combined.expand(t, -1, -1).reshape(-1, hidden_dim)
            outputs.append(repeated)

        return torch.cat(outputs, dim=0)

    def forward(self,
                hidden_states: torch.Tensor,
                cu_seqlens: torch.Tensor,
                rotary_pos_emb: torch.Tensor,
                pos_embeds: torch.Tensor,
                *,
                fa3_max_seqlen: int | None = None) -> torch.Tensor:
        """forward."""
        hidden_states = self.patch_embed(hidden_states)
        hidden_states = hidden_states + pos_embeds
        cu_seqlens = torch.nn.functional.pad(cu_seqlens, (1, 0), value=0)

        deepstack_feature_lists = []
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(hidden_states,
                                cu_seqlens=cu_seqlens,
                                rotary_pos_emb=rotary_pos_emb,
                                fa3_max_seqlen=fa3_max_seqlen)
            if hasattr(self, 'deepstack_visual_indexes') and layer_num in self.deepstack_visual_indexes:
                deepstack_merge_idx = self.deepstack_visual_indexes.index(layer_num)
                deepstack_feature = self.deepstack_merger_list[deepstack_merge_idx](hidden_states)
                deepstack_feature_lists.append(deepstack_feature)

        hidden_states = self.merger(hidden_states)

        return hidden_states, deepstack_feature_lists


class Qwen3VLForConditionalGeneration(nn.Module, DeployModelMixinV1, CudaGraphMixin):
    """ModelForCausalLM."""

    packed_modules_mapping = {
        'qkv_proj': [
            'q_proj',
            'k_proj',
            'v_proj',
        ],
        'gate_up_proj': [
            'gate_proj',
            'up_proj',
        ],
    }

    def __init__(
        self,
        config: PretrainedConfig,
        ctx_mgr: StepContextManager,
        dtype: torch.dtype = None,
        device: torch.device = None,
        prefix: str = '',
    ):
        super().__init__()
        self.config = config
        self.ctx_mgr = ctx_mgr

        # build preprocessor
        self.input_processor = Qwen3VLInputProcessor(self.config, dtype)

        # build vision model
        self.visual = Qwen3VLVisionModel(
            config.vision_config,
            dtype=dtype,
            device=device,
            prefix=add_prefix('visual', prefix),
        )

        # build text model
        self.language_model = Qwen3VLTextModel(config.text_config,
                                               dtype=dtype,
                                               device=device,
                                               prefix=add_prefix('language_model', prefix))

        # build lm_head
        self.lm_head = self.build_lm_head(config.text_config.hidden_size,
                                          config.text_config.vocab_size,
                                          bias=False,
                                          dtype=dtype,
                                          device=device)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: list[list[torch.Tensor]],
        attn_metadata: Any = None,
        inputs_embeds: torch.Tensor = None,
        mrope_position_ids: torch.Tensor = None,
        pixel_values: torch.Tensor = None,
        vis_cu_seqlens: torch.Tensor = None,
        vis_pos_emb: torch.Tensor = None,
        multimodal_mask: torch.Tensor = None,
        pos_embeds: torch.Tensor = None,
        grid_thw: torch.Tensor = None,
        **kwargs,
    ):
        """Model forward, return logits."""

        visual_pos_masks = None
        deepstack_visual_embeds = None
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

            if pixel_values is not None:
                dtype = inputs_embeds.dtype
                pixel_values = pixel_values.to(dtype)
                vis_pos_emb = (vis_pos_emb[0].to(dtype), vis_pos_emb[1].to(dtype))

                # get image embeds and deepstack visual embeds
                image_embeds, deepstack_visual_embeds = self.visual(pixel_values,
                                                                    cu_seqlens=vis_cu_seqlens,
                                                                    rotary_pos_emb=vis_pos_emb,
                                                                    pos_embeds=pos_embeds)

                # split image embeds per sample
                split_sizes = (grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
                image_embeds = torch.split(image_embeds, split_sizes)
                image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, dtype)

                # mask and scatter to create final input embeddings
                multimodal_mask = multimodal_mask.unsqueeze(-1).expand_as(inputs_embeds)
                inputs_embeds = inputs_embeds.masked_scatter(multimodal_mask, image_embeds)
                visual_pos_masks = multimodal_mask

        hidden_states = self.language_model(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=past_key_values,
            attn_metadata=attn_metadata,
            inputs_embeds=inputs_embeds,
            mrope_position_ids=mrope_position_ids,
            # args for deepstack
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )
        return hidden_states

    def get_input_embeddings(self):
        """Get input embeddings."""
        return self.language_model.get_input_embeddings()

    def prepare_inputs_for_generation(
        self,
        past_key_values: list[list[torch.Tensor]],
        inputs_embeds: torch.Tensor | None = None,
        context: StepContext = None,
    ):
        """Prepare input."""

        # get input_ids, position_ids and attention metadatas
        input_ids = context.input_ids
        position_ids = context.position_ids
        attn_metadata = context.attn_metadata

        pixel_values = None
        vis_cu_seqlens = None
        vis_pos_emb = None
        multimodal_mask = None
        grid_thw = None
        pos_embeds = None
        if context.input_multimodals is not None:
            mm_inputs = [input_mm.get('mm_data', []) for input_mm in context.input_multimodals]
            # flatten batch
            mm_inputs = [item for sublist in mm_inputs for item in sublist]

            if len(mm_inputs) > 0:
                pixel_values = torch.cat([inp.data for inp in mm_inputs])
                multimodal_mask = self.get_multimodal_mask(input_ids, mm_inputs)
                grid_thw = torch.stack([data.meta['grid_thw'] for data in mm_inputs]).cpu()
                vis_pos_emb = self.visual.rot_pos_emb(grid_thw)
                pos_embeds = self.visual.fast_pos_embed_interpolate(grid_thw)
                vis_cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2],
                                                         grid_thw[:, 0]).to(pixel_values.device)
                vis_cu_seqlens = vis_cu_seqlens.cumsum(dim=0, dtype=torch.int32)
                vis_pos_emb = vis_pos_emb.repeat(1, 2)
                vis_pos_emb = (vis_pos_emb.cos(), vis_pos_emb.sin())

        mrope_position_ids = getattr(context, 'mrope_position_ids', None)

        # process vision embeddings
        vision_embeddings = context.input_embeddings
        vision_embedding_indexing = context.input_embedding_indexing
        if vision_embeddings is not None and len(vision_embeddings) > 0:
            if inputs_embeds is None:
                inputs_embeds = self.get_input_embeddings()(input_ids)
            inputs_embeds[:, vision_embedding_indexing, :] = vision_embeddings.to(inputs_embeds)

        # inputs of forward
        return dict(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=past_key_values,
            attn_metadata=attn_metadata,
            inputs_embeds=inputs_embeds,
            mrope_position_ids=mrope_position_ids,
            pixel_values=pixel_values,
            vis_cu_seqlens=vis_cu_seqlens,
            vis_pos_emb=vis_pos_emb,
            multimodal_mask=multimodal_mask,
            grid_thw=grid_thw,
            pos_embeds=pos_embeds,
        )

    @classmethod
    def rename_weight(cls, name: str) -> str:
        """Rename weight."""
        if name.startswith('model.language_model.'):
            return 'language_model.' + name[len('model.language_model.'):]
        elif name.startswith('model.visual.'):
            return 'visual.' + name[len('model.visual.'):]
        elif name.startswith('model.'):
            return name[len('model.'):]
        return name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """Load weights."""
        # modify from vllm
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ('.qkv_proj', '.q_proj', 'q'),
            ('.qkv_proj', '.k_proj', 'k'),
            ('.qkv_proj', '.v_proj', 'v'),
            ('.gate_up_proj', '.gate_proj', 0),
            ('.gate_up_proj', '.up_proj', 1),
        ]

        params_dict = dict(self.named_parameters())
        for name, loaded_weight in weights:
            if 'rotary_emb.inv_freq' in name:
                continue
            if ('rotary_emb.cos_cached' in name or 'rotary_emb.sin_cached' in name):
                continue
            if self.config.tie_word_embeddings and 'lm_head.weight' in name:
                continue
            for (param_name, weight_name, shard_id) in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict[name]
                load_weight(param, loaded_weight, shard_id=shard_id)
                break
            else:
                if '.qkv.' in name:
                    param = params_dict[name]
                    q, k, v = param.weight_spliter(loaded_weight)
                    load_weight(param, q, shard_id='q')
                    load_weight(param, k, shard_id='k')
                    load_weight(param, v, shard_id='v')
                else:
                    param = params_dict[name]
                    load_weight(param, loaded_weight)

    def get_input_processor(self) -> BaseModelInputProcessor:
        """Get input processor."""
        return self.input_processor


class Qwen3VLInputProcessor(BaseModelInputProcessor):
    """Qwen3 input processor."""

    def __init__(self, config: PretrainedConfig, dtype: torch.dtype) -> None:
        self.config = config
        self.dtype = dtype

    @staticmethod
    def make_mrope(grid_thw: torch.Tensor):
        return get_image_mrope_pos_ids(grid_thw)

    def _make_image_mm_data(self, input_mm: dict[str, Any]) -> MultiModalData:
        """Make image MultiModalData."""
        pixel_values = input_mm['pixel_values']
        image_grid_thw = input_mm['image_grid_thw']
        offset = input_mm['offset']
        image_token_id = input_mm['image_token_id']

        mrope_pos_ids = self.make_mrope(image_grid_thw)

        mm_data = MultiModalData(modality=Modality.IMAGE,
                                 data=pixel_values,
                                 start=offset[0],
                                 end=offset[1],
                                 mrope_pos_ids=mrope_pos_ids,
                                 content_hash=input_mm.get('content_hash'),
                                 meta=dict(grid_thw=image_grid_thw, image_token_id=image_token_id))
        return mm_data

    def _make_video_mm_data(self, input_mm: dict[str, Any]) -> MultiModalData:
        """Make video MultiModalData."""
        pixel_values_videos = input_mm['pixel_values_videos']
        video_grid_thw = input_mm['video_grid_thw']
        offset = input_mm['offset']
        video_token_id = input_mm['video_token_id']

        mrope_pos_ids = self.make_mrope(video_grid_thw)

        mm_data = MultiModalData(modality=Modality.VIDEO,
                                 data=pixel_values_videos,
                                 start=offset[0],
                                 end=offset[1],
                                 mrope_pos_ids=mrope_pos_ids,
                                 meta=dict(
                                     grid_thw=video_grid_thw,
                                     video_token_id=video_token_id,
                                 ))
        return mm_data

    def _make_time_series_mm_data(self, input_mm: dict[str, Any]) -> MultiModalData:
        """Make time series MultiModalData."""
        ts_values = input_mm['ts_values'].to(self.dtype)
        offset = input_mm['offset']
        ts_token_id = input_mm['ts_token_id']
        ts_lens = input_mm['ts_lens']
        ts_sr = input_mm['ts_sr']

        mm_data = MultiModalData(modality=Modality.TIME_SERIES,
                                 data=ts_values,
                                 start=offset[0],
                                 end=offset[1],
                                 meta=dict(ts_lens=ts_lens, ts_sr=ts_sr, ts_token_id=ts_token_id))
        return mm_data

    def preprocess_input(self,
                         input_ids: list[int],
                         input_multimodals: list[dict[str, Any]] = None,
                         **kwargs) -> PreprocessInputResult:
        """Prepare multimodal input."""
        if input_multimodals is None or len(input_multimodals) == 0:
            return input_ids, input_multimodals

        input_mm_data = []
        for input_mm in input_multimodals:
            modality = input_mm.get('modality')
            if modality == Modality.IMAGE:
                mm_data = self._make_image_mm_data(input_mm)
            elif modality == Modality.VIDEO:
                mm_data = self._make_video_mm_data(input_mm)
            elif modality == Modality.TIME_SERIES:
                mm_data = self._make_time_series_mm_data(input_mm)
            input_mm_data.append(mm_data)

        result = PreprocessInputResult(input_ids=input_ids, input_multimodals=dict(mm_data=input_mm_data))

        return result
