# Copyright (c) 2023 DeepSeek. MIT License; adapted from
# DeepSeek-V4.1-Flash-1017/inference/model.py (Block and Transformer).
"""DeepSeek-V4.1 PyTorch model with LMDeploy-owned request and KV state."""

from collections.abc import Iterable
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer

from lmdeploy.pytorch.model_inputs import StepContext, StepContextManager
from lmdeploy.pytorch.models.deepseek_v4 import DeepseekV4ForCausalLM
from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMixin
from lmdeploy.pytorch.models.utils.model import DeployModelMixinV1, build_embedding
from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight

from .attention import V41Attention, V41AttentionRuntime
from .compression import CompressedGroupState, RMSNorm
from .config import DeepseekV41Topology, normalize_text_config
from .engram import EngramLayout, NgramHashState
from .engram_lookup import Engram, stream_engram_tables
from .hyper import V41HyperConnection, identity_pre, split_sinkhorn
from .moe import V41MoE
from .rotary import v41_rope_cos_sin
from .vision import Aligner, ViT, build_vision_args
from .vision_input import IMAGE, IMAGE_END, IMAGE_NEW_LINE, IMAGE_START
from .vision_processor import V41InputProcessor
from .weights import dequantize_wo_a_shard


class V41Block(nn.Module):
    """One attention/FFN pair with delayed hyper-connection coefficients."""

    def __init__(self, config, layer_topology, layout, dtype, device):
        super().__init__()
        self.layer_id = layer_topology.layer_id
        self.hc_mult = config.hc_mult
        self.hc_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.norm_eps = config.rms_norm_eps
        self.attn = V41Attention(config, layer_topology, self.layer_id,
                                  dtype=dtype, device=device)
        self.ffn = V41MoE(config, dtype=dtype, device=device)
        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps,
                                 device=device)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps,
                                device=device)
        self.engram = (Engram(config, self.layer_id, layout, dtype=dtype,
                              device=device, quant_config=getattr(config, 'quantization_config', None))
                       if layout is not None and self.layer_id in layout.layer_ids else None)
        mix_width = (2 + self.hc_mult) * self.hc_mult
        flat_width = self.hc_mult * config.hidden_size
        for sublayer in ('attn', 'ffn'):
            self.register_parameter(f'hc_{sublayer}_fn', nn.Parameter(
                torch.empty(mix_width, flat_width, dtype=torch.float32, device=device),
                requires_grad=False))
            self.register_parameter(f'hc_{sublayer}_base', nn.Parameter(
                torch.empty(mix_width, dtype=torch.float32, device=device),
                requires_grad=False))
            self.register_parameter(f'hc_{sublayer}_scale', nn.Parameter(
                torch.empty(3, dtype=torch.float32, device=device),
                requires_grad=False))

    def _coefficients(self, x, sublayer):
        flat = x.flatten(-2).float()
        weight = getattr(self, f'hc_{sublayer}_fn')
        scale = getattr(self, f'hc_{sublayer}_scale')
        base = getattr(self, f'hc_{sublayer}_base')
        mixes = F.linear(flat, weight) * torch.rsqrt(
            flat.square().mean(-1, keepdim=True) + self.norm_eps)
        return split_sinkhorn(mixes, scale, base,
                              self.hc_mult, self.hc_iters, self.hc_eps)

    def forward(self, h, pre_mix, image_mask, hash_ids, attn_kwargs):
        """Apply Engram, compressed attention, and the expert stage."""
        if self.engram is not None:
            h = self.engram(h, hash_ids, ~image_mask)
        main_hidden = h.mean(dim=-2)
        residual = h
        attn_pre, attn_post, attn_comb = self._coefficients(h, 'attn')
        x = self.attn_norm(V41HyperConnection.pre(h, pre_mix))
        x = self.attn(x, **attn_kwargs)
        h = V41HyperConnection.post(x, residual, attn_post, attn_comb)

        residual = h
        ffn_pre, ffn_post, ffn_comb = self._coefficients(h, 'ffn')
        x = self.ffn_norm(V41HyperConnection.pre(h, attn_pre))
        x = self.ffn(x, image_mask)
        h = V41HyperConnection.post(x, residual, ffn_post, ffn_comb)
        return h, ffn_pre, main_hidden


class DeepseekV41ForCausalLM(nn.Module, DeployModelMixinV1, CudaGraphMixin):
    """Official V4.1 target weights with shared paged compressed attention."""

    def __init__(self, config, ctx_mgr: StepContextManager,
                 dtype: torch.dtype = None, device: torch.device = None):
        super().__init__()
        self.outer_config = config
        self.config = normalize_text_config(config)
        self.topology = DeepseekV41Topology.from_config(config)
        self.ctx_mgr = ctx_mgr
        self.dtype = dtype or torch.bfloat16
        self.device = device
        cfg = self.config
        layout_args = SimpleNamespace(**vars(cfg))
        if cfg.engram_layer_ids:
            layout_args.engram_pad_id = cfg.engram_pad_token_id
        self.engram_layout = EngramLayout.from_args(layout_args)
        tokenizer_path = getattr(config, '_name_or_path', None)
        if self.engram_layout is not None:
            if not tokenizer_path:
                raise ValueError('V4.1 Engram requires a local tokenizer path.')
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
            self.engram_hash = NgramHashState(layout_args, self.engram_layout, tokenizer)
        else:
            self.engram_hash = None
        self.embed = build_embedding(cfg.vocab_size, cfg.hidden_size, None,
                                     device=device, dtype=self.dtype, is_tp=True)
        self.layers = nn.ModuleList([
            V41Block(cfg, layer, self.engram_layout, self.dtype, device)
            for layer in self.topology.layers
        ])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, device=device)
        self.head = self.build_lm_head(cfg.hidden_size, cfg.vocab_size,
                                       bias=False, dtype=self.dtype, device=device)
        self.input_processor = V41InputProcessor(config.image_token_id, self.dtype)
        self.vision = ViT(build_vision_args(config), dtype=self.dtype, device=device)
        self.aligner = Aligner(build_vision_args(config), dtype=self.dtype, device=device)
        self.image_start = nn.Parameter(torch.empty(cfg.hidden_size, dtype=self.dtype,
                                                    device=device), requires_grad=False)
        self.image_end = nn.Parameter(torch.empty(cfg.hidden_size, dtype=self.dtype,
                                                  device=device), requires_grad=False)
        self.image_newline = nn.Parameter(torch.empty(cfg.hidden_size, dtype=self.dtype,
                                                      device=device), requires_grad=False)
        self._load_buffers = {}

    def get_input_processor(self):
        """Return the image-span processor used by the serving frontend."""
        return self.input_processor

    def support_cuda_graph(self, *args, **kwargs):
        """Use eager execution for dynamic image, history, and gather paths."""
        # Hash history, image grids and reference paged gathers currently have
        # dynamic shapes. Eager execution keeps those request boundaries exact.
        return False

    def get_input_embeddings(self):
        """Return the target token embedding shared with bundled DSpark."""
        return self.embed

    def get_logits(self, hidden_states):
        """Normalize hidden states before the language-model projection."""
        hidden_states = self.norm(hidden_states)
        return self.head(hidden_states.to(dtype=self.head.weight.dtype))

    def is_unused_checkpoint_weight(self, name):
        """Exclude bundled draft tensors from target weight loading."""
        return name.startswith('mtp.')

    def load_streamed_checkpoint_weights(self, model_path, weight_map):
        """Stream huge Engram tables before ordinary shard loading."""
        return stream_engram_tables(self, model_path, weight_map)

    def _merge_images(self, h, input_ids, positions, seq_ids, context):
        image_mask = input_ids == self.outer_config.image_token_id
        if not bool(image_mask.any()):
            return h, image_mask
        if context.input_multimodals is None:
            raise RuntimeError('V4.1 image tokens have no patch metadata.')
        h = h.clone()
        for request_id, item in enumerate(context.input_multimodals):
            for image in item.get('mm_data', []):
                types = image.meta['image_token_types'].to(h.device)
                mask = (seq_ids == request_id) & (positions >= image.start) & (positions < image.end)
                if not bool(mask.any()):
                    continue
                row_ids = mask.nonzero(as_tuple=True)[0]
                within = positions[row_ids] - image.start
                selected_types = types[within]
                h[row_ids[selected_types == IMAGE_START]] = self.image_start.to(h.dtype)
                h[row_ids[selected_types == IMAGE_END]] = self.image_end.to(h.dtype)
                h[row_ids[selected_types == IMAGE_NEW_LINE]] = self.image_newline.to(h.dtype)
                patches = image.data.to(h.device, dtype=self.dtype)
                vision = self.vision(patches, image.meta['n_vit_h'], image.meta['n_vit_w'])
                aligned = self.aligner(vision, image.meta['n_vit_h'], image.meta['n_vit_w'])
                image_positions = types.eq(IMAGE).long().cumsum(0) - 1
                h[row_ids[selected_types == IMAGE]] = aligned[image_positions[within[selected_types == IMAGE]]]
        return h, image_mask

    def _hash_inputs(self, input_ids, context, image_mask):
        if self.engram_hash is None:
            return None
        lengths = context.q_seqlens.tolist()
        history = context.engram_history_ids
        if history is None:
            raise RuntimeError('V4.1 Engram history is missing from model inputs.')
        outputs = []
        offset = 0
        for row, length in enumerate(lengths):
            ids = input_ids[offset:offset + length].unsqueeze(0)
            mask = ~image_mask[offset:offset + length].unsqueeze(0)
            old = history[row:row + 1]
            outputs.append(self.engram_hash(ids, old, mask,
                                            old != self.outer_config.image_token_id)[0])
            offset += length
        return torch.cat(outputs, dim=0)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor,
                past_key_values=None, attn_metadata=None, inputs_embeds=None,
                state_ids=None, **kwargs):
        """Execute all target layers with request-local caches and image
        spans."""
        del past_key_values, attn_metadata, kwargs
        context = self.ctx_mgr.current_context()
        if state_ids is None or context.block_caches is None:
            raise RuntimeError('V4.1 requires stable state slots and bound paged caches.')
        ids = input_ids.reshape(-1)
        positions = position_ids.reshape(-1).long()
        seq_ids = torch.repeat_interleave(torch.arange(context.q_seqlens.numel(),
                                                      device=ids.device), context.q_seqlens).long()
        slots = state_ids.long()[seq_ids]
        h = self.embed(input_ids).reshape(-1, self.config.hidden_size)
        if inputs_embeds is not None:
            h = inputs_embeds.reshape_as(h)
        h, image_mask = self._merge_images(h, ids, positions, seq_ids, context)
        hashes = self._hash_inputs(ids, context, image_mask)
        h = h.unsqueeze(-2).expand(-1, self.config.hc_mult, -1).contiguous()
        pre_mix = identity_pre(h, self.config.hc_mult)
        runtime = V41AttentionRuntime()
        main_hiddens = []
        block_size = context.cache_config.block_size
        for layer in self.layers:
            attn = layer.attn
            ratio = attn.ratio
            rope_cfg = self.config.rope_scaling
            if ratio:
                cos, sin = v41_rope_cos_sin(
                    positions, attn.rope_dim, self.config.compress_rope_theta,
                    rope_cfg['original_max_position_embeddings'], rope_cfg['factor'],
                    rope_cfg['beta_fast'], rope_cfg['beta_slow'])
            else:
                cos, sin = v41_rope_cos_sin(positions, attn.rope_dim,
                                            self.config.rope_theta)
            group_cos = group_sin = partial = None
            if attn.compressor is not None:
                group_pos = positions[(positions + 1) % ratio == 0] + 1 - ratio
                if group_pos.numel():
                    group_cos, group_sin = v41_rope_cos_sin(
                        group_pos, attn.rope_dim, self.config.compress_rope_theta,
                        rope_cfg['original_max_position_embeddings'], rope_cfg['factor'],
                        rope_cfg['beta_fast'], rope_cfg['beta_slow'])
                if ratio == 2:
                    cache = context.named_state_caches.layer('v41_compress_partial', layer.layer_id)
                    partial = CompressedGroupState.from_cache_tensor(cache, ratio)
            attn_kwargs = dict(positions=positions, seq_ids=seq_ids, state_ids=slots,
                               cache_view=context.block_caches,
                               block_offsets=context.block_offsets, block_size=block_size,
                               runtime=runtime, cos=cos, sin=sin,
                               group_cos=group_cos, group_sin=group_sin,
                               partial_state=partial)
            layer_hashes = None
            if layer.engram is not None:
                layer_index = self.engram_layout.layer_ids.index(layer.layer_id)
                layer_hashes = hashes[:, layer_index]
            h, pre_mix, main = layer(h, pre_mix, image_mask, layer_hashes, attn_kwargs)
            if layer.layer_id in self.topology.draft_target_layer_ids:
                main_hiddens.append(main)
        h = V41HyperConnection.pre(h, pre_mix)
        result = dict(hidden_states=h.unsqueeze(0))
        if main_hiddens:
            result['aux_hidden_states'] = torch.cat(main_hiddens, dim=-1).unsqueeze(0)
        return result

    def prepare_inputs_for_generation(self, past_key_values, inputs_embeds=None,
                                      context: StepContext = None):
        """Map the LMDeploy step context onto target forward arguments."""
        return dict(input_ids=context.input_ids, position_ids=context.position_ids,
                    past_key_values=past_key_values, attn_metadata=context.attn_metadata,
                    inputs_embeds=inputs_embeds, state_ids=context.state_offsets)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """Load target, vision, expert, and grouped projection tensors."""
        params = dict(self.named_parameters())
        for name, weight in weights:
            if self.is_unused_checkpoint_weight(name):
                continue
            if name.endswith('.attn.wo_a.weight') or name.endswith('.attn.wo_a.scale'):
                self._load_buffers[name] = weight
                base = name.rsplit('.', 1)[0]
                weight_name, scale_name = base + '.weight', base + '.scale'
                if weight_name in self._load_buffers and scale_name in self._load_buffers:
                    param = params[base]
                    converted = dequantize_wo_a_shard(
                        self._load_buffers.pop(weight_name), self._load_buffers.pop(scale_name),
                        self.config.o_groups,
                        self.layers[int(name.split('.')[1])].attn.tp,
                        self.layers[int(name.split('.')[1])].attn.rank)
                    load_weight(param, converted)
                continue
            if '.ffn.experts.' in name or '.ffn.shared_experts.' in name:
                DeepseekV4ForCausalLM._load_expert(self, name, weight, params)
                continue
            # Engram tables register their own E8M0 scale parameter and row
            # loader. Only linear projections use the weight_scale_inv name.
            if name.endswith('.scale') and not name.endswith('.engram.embed.scale'):
                name = name[:-6] + '.weight_scale_inv'
            if name not in params:
                raise KeyError(f'Unknown V4.1 checkpoint tensor: {name}')
            load_weight(params[name], weight)

    def update_weights(self):
        """Reject incomplete grouped output projection weight pairs."""
        if self._load_buffers:
            raise RuntimeError('Incomplete V4.1 wo_a weight/scale pairs in checkpoint.')
