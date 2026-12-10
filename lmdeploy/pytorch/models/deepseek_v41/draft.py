# Copyright (c) 2023 DeepSeek. MIT License; adapted from
# DeepSeek-V4.1-Flash-1017/inference/model.py (DSparkBlock).
"""Bundled V4.1 DSpark draft using the existing fixed-window proposer."""

from collections.abc import Iterable
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from lmdeploy.pytorch.models.deepseek_v4 import DeepseekV4ForCausalLM
from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMixin
from lmdeploy.pytorch.models.utils.model import DeployModelMixinV1, build_embedding
from lmdeploy.pytorch.nn.embedding import ParallelLMHead
from lmdeploy.pytorch.nn.linear import build_colwise_linear
from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight

from .attention import V41Attention
from .compression import RMSNorm
from .hyper import V41HyperConnection, identity_pre, split_sinkhorn
from .moe import V41MoE
from .rotary import apply_v41_rotary, v41_rope_cos_sin
from .sparse_attention import sparse_attention
from .weights import dequantize_wo_a_shard


class V41DSparkAttention(V41Attention):
    """Read materialized target features and a noncausal five-position
    block."""

    def __init__(self, config, layer_id, dtype, device):
        topology = SimpleNamespace(compress_ratio=0, owns_kv=False,
                                   owns_index=False, kv_source=None,
                                   candidate_source=None)
        super().__init__(config, topology, layer_id, dtype=dtype, device=device)

    def store_context(self, main_x, positions, seq_ids, cache_view,
                      block_offsets, block_size, cos, sin):
        """Write committed target features into this draft layer's KV cache."""
        key = apply_v41_rotary(self.kv_norm(self.wkv(main_x)), cos, sin,
                               self.rope_dim)
        self.window_cache.write(cache_view, key, positions, seq_ids,
                                block_offsets, block_size)

    def query(self, x, positions, seq_ids, cache_view,
              block_offsets, block_size, cos, sin, query_len):
        """Attend over committed context and the entire noncausal draft
        block."""
        if x.size(0) % query_len:
            raise ValueError('DSpark query rows must form fixed blocks.')
        batch = x.size(0) // query_len
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.local_heads, self.head_dim))
        q = apply_v41_rotary(q, cos, sin, self.rope_dim)
        local_kv = apply_v41_rotary(self.kv_norm(self.wkv(x)), cos, sin,
                                    self.rope_dim).unflatten(0, (batch, query_len))
        starts = positions.unflatten(0, (batch, query_len))[:, 0]
        offsets = torch.arange(-self.window_size, 0, device=x.device, dtype=torch.long)
        past_pos = (starts[:, None] + offsets[None, :]).clamp_min(-1)
        past_ids = torch.arange(batch, device=x.device)[:, None].expand_as(past_pos)
        past = self.window_cache.read(cache_view, past_pos, past_ids,
                                      block_offsets, block_size)
        past_valid = past_pos >= 0
        kv = torch.cat((past, local_kv), dim=1)[seq_ids]
        valid = torch.cat((past_valid,
                           torch.ones(batch, query_len, dtype=torch.bool,
                                      device=x.device)), dim=1)[seq_ids]
        out = sparse_attention(q, kv, valid, self.attn_sink, self.softmax_scale)
        out = apply_v41_rotary(out, cos, sin, self.rope_dim, inverse=True)
        grouped = out.reshape(x.size(0), self.local_groups, -1)
        return self.wo_b(torch.einsum('ngd,gdr->ngr', grouped,
                                      self.wo_a).flatten(1))


class V41DSparkBlock(nn.Module):
    """Run one checkpoint-owned DSpark attention and expert stage."""

    def __init__(self, config, layer_id, dtype, device):
        super().__init__()
        self.hc_mult = config.hc_mult
        self.hc_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.norm_eps = config.rms_norm_eps
        self.attn = V41DSparkAttention(config, layer_id, dtype, device)
        self.ffn = V41MoE(config, n_experts=config.dspark_n_routed_experts,
                           topk=config.dspark_num_experts_per_tok,
                           dtype=dtype, device=device)
        self.attn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps,
                                 device=device)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps,
                                device=device)
        width = (2 + self.hc_mult) * self.hc_mult
        for sublayer in ('attn', 'ffn'):
            self.register_parameter(f'hc_{sublayer}_fn', nn.Parameter(
                torch.empty(width, self.hc_mult * config.hidden_size,
                            dtype=torch.float32, device=device), requires_grad=False))
            self.register_parameter(f'hc_{sublayer}_base', nn.Parameter(
                torch.empty(width, dtype=torch.float32, device=device), requires_grad=False))
            self.register_parameter(f'hc_{sublayer}_scale', nn.Parameter(
                torch.empty(3, dtype=torch.float32, device=device), requires_grad=False))

    def _coefficients(self, x, sublayer):
        flat = x.flatten(-2).float()
        mixes = F.linear(flat, getattr(self, f'hc_{sublayer}_fn')) * torch.rsqrt(
            flat.square().mean(-1, keepdim=True) + self.norm_eps)
        return split_sinkhorn(mixes, getattr(self, f'hc_{sublayer}_scale'),
                              getattr(self, f'hc_{sublayer}_base'), self.hc_mult,
                              self.hc_iters, self.hc_eps)

    def forward(self, h, pre_mix, attention_kwargs):
        """Advance the speculative block through attention and experts."""
        residual = h
        attn_pre, attn_post, attn_comb = self._coefficients(h, 'attn')
        x = self.attn_norm(V41HyperConnection.pre(h, pre_mix))
        x = self.attn.query(x, **attention_kwargs)
        h = V41HyperConnection.post(x, residual, attn_post, attn_comb)
        residual = h
        ffn_pre, ffn_post, ffn_comb = self._coefficients(h, 'ffn')
        x = self.ffn_norm(V41HyperConnection.pre(h, attn_pre))
        x = self.ffn(x)
        return V41HyperConnection.post(x, residual, ffn_post, ffn_comb), ffn_pre


class V41MarkovHead(nn.Module):
    """Produce token-conditioned logits added to draft head scores."""

    def __init__(self, vocab_size, rank, dtype, device):
        super().__init__()
        self.embed = build_embedding(vocab_size, rank, None,
                                     device=device, dtype=dtype, is_tp=True)
        self.head = ParallelLMHead(vocab_size, rank, bias=False,
                                   dtype=dtype, device=device, is_tp=True)

    def forward(self, token_ids):
        """Return a Markov logit bias and its token embedding."""
        embed = self.embed(token_ids)
        return self.head(embed), embed


class V41ConfidenceHead(nn.Module):
    """Score a draft hidden state and Markov embedding pair."""

    def __init__(self, width, device):
        super().__init__()
        self.proj = nn.Linear(width, 1, bias=False,
                              dtype=torch.float32, device=device)

    def forward(self, hidden, markov):
        """Project concatenated hidden and Markov features to confidence."""
        return self.proj(torch.cat((hidden, markov), dim=-1).float()).squeeze(-1)


class DeepseekV41DSparkModel(nn.Module, DeployModelMixinV1, CudaGraphMixin):
    """Three checkpoint-owned draft blocks; target embedding/head are
    shared."""

    supports_full_context_materialization = True

    def __init__(self, config, ctx_mgr, dtype=None, device=None):
        super().__init__()
        self.config = config
        self.ctx_mgr = ctx_mgr
        self.dtype = dtype or torch.bfloat16
        self.dspark_draft_query_len = config.dspark_draft_query_len
        self.dspark_num_speculative_tokens = config.dspark_num_speculative_tokens
        self.dspark_sample_from_anchor = True
        self.mtp = nn.ModuleList([
            V41DSparkBlock(config, i, self.dtype, device)
            for i in range(config.num_hidden_layers)
        ])
        self.mtp[0].main_proj = build_colwise_linear(
            len(config.target_layer_ids) * config.hidden_size,
            config.hidden_size, False, dtype=self.dtype, device=device,
            quant_config=getattr(config, 'quantization_config', None),
            prefix='mtp.0.main_proj')
        self.mtp[0].main_norm = RMSNorm(config.hidden_size,
                                        config.rms_norm_eps, device=device)
        last = self.mtp[-1]
        last.norm = RMSNorm(config.hidden_size, config.rms_norm_eps,
                            device=device)
        last.markov_head = V41MarkovHead(config.vocab_size,
                                         config.dspark_markov_rank,
                                         self.dtype, device)
        last.confidence_head = V41ConfidenceHead(
            config.hidden_size + config.dspark_markov_rank, device)
        self.embed = None
        self.head = None
        self.has_own_output_head = False
        self._load_buffers = {}

    def support_cuda_graph(self, *args, **kwargs):
        """Keep dynamic DSpark cache and proposal shapes in eager execution."""
        return False

    def set_input_embeddings(self, module):
        """Share the target model's token embedding with the draft."""
        self.embed = module

    def get_input_embeddings(self):
        """Return the shared target token embedding."""
        return self.embed

    def set_output_head(self, module):
        """Share the target model's normalized output projection."""
        self.head = module

    def get_logits(self, hidden_states):
        """Project draft hidden states with the shared target head."""
        return self.compute_base_logits(hidden_states)

    def compute_base_logits(self, hidden_states):
        """Return target-head logits before applying the Markov bias."""
        return self.head(hidden_states.to(dtype=self.head.weight.dtype))

    def _markov_proposals(self, hidden, input_ids, raw_hidden):
        """Build deterministic draft IDs and expose optional confidence scores.

        The common verifier treats these IDs as one-hot draft proposals, so target sampling remains exact. Confidence
        does not alter acceptance.
        """
        batch = input_ids.numel() // self.dspark_draft_query_len
        hidden = hidden.reshape(batch, self.dspark_draft_query_len, -1)
        raw_hidden = raw_hidden.reshape(batch, self.dspark_draft_query_len, -1)
        logits = self.compute_base_logits(hidden)
        output = torch.empty(batch, self.dspark_num_speculative_tokens,
                             dtype=torch.long, device=hidden.device)
        previous = input_ids.reshape(batch, -1)[:, 0]
        head = self.mtp[-1].markov_head
        markov_embeds = []
        for index in range(self.dspark_num_speculative_tokens):
            bias, markov_embed = head(previous)
            previous = (logits[:, index] + bias).argmax(-1)
            output[:, index] = previous
            markov_embeds.append(markov_embed)
        confidence = self.mtp[-1].confidence_head(
            raw_hidden[:, :self.dspark_num_speculative_tokens],
            torch.stack(markov_embeds, dim=1))
        return output, confidence

    def precompute_and_store_context_kv(self, target_hidden, position_ids,
                                        past_key_values, attn_metadata,
                                        max_q_seqlen):
        """Project target auxiliary states and populate draft context
        caches."""
        del past_key_values, attn_metadata, max_q_seqlen
        context = self.ctx_mgr.current_context()
        lengths = context.q_seqlens
        seq_ids = torch.repeat_interleave(torch.arange(lengths.numel(),
                                                      device=target_hidden.device), lengths).long()
        main_x = self.mtp[0].main_norm(self.mtp[0].main_proj(target_hidden))
        cos, sin = v41_rope_cos_sin(position_ids.long(),
                                    self.config.qk_rope_head_dim,
                                    self.config.rope_theta)
        for layer in self.mtp:
            layer.attn.store_context(main_x, position_ids.long(), seq_ids,
                                     context.block_caches, context.block_offsets,
                                     context.cache_config.block_size, cos, sin)

    def forward(self, input_ids, position_ids, past_key_values=None,
                attn_metadata=None, inputs_embeds=None, **kwargs):
        """Generate a fixed block of speculative tokens from one anchor."""
        del past_key_values, attn_metadata, kwargs
        context = self.ctx_mgr.current_context()
        ids = input_ids.reshape(-1)
        pos = position_ids.reshape(-1).long()
        query_len = self.dspark_draft_query_len
        if ids.numel() % query_len:
            raise ValueError('V4.1 DSpark requires fixed-size query blocks.')
        batch = ids.numel() // query_len
        seq_ids = torch.arange(batch, device=ids.device).repeat_interleave(query_len).long()
        h = (self.embed(input_ids) if inputs_embeds is None else inputs_embeds).reshape(-1, self.config.hidden_size)
        h = h.unsqueeze(-2).expand(-1, self.config.hc_mult, -1).contiguous()
        pre = identity_pre(h, self.config.hc_mult)
        cos, sin = v41_rope_cos_sin(pos, self.config.qk_rope_head_dim,
                                    self.config.rope_theta)
        attn_kwargs = dict(positions=pos, seq_ids=seq_ids,
                           cache_view=context.block_caches,
                           block_offsets=context.block_offsets,
                           block_size=context.cache_config.block_size,
                           cos=cos, sin=sin, query_len=query_len)
        for layer in self.mtp:
            h, pre = layer(h, pre, attn_kwargs)
        raw_hidden = V41HyperConnection.pre(h, pre)
        h = self.mtp[-1].norm(raw_hidden).unsqueeze(0)
        draft_token_ids, confidence = self._markov_proposals(h, input_ids, raw_hidden)
        return dict(hidden_states=h, draft_token_ids=draft_token_ids,
                    draft_confidence=confidence)

    def prepare_inputs_for_generation(self, past_key_values, inputs_embeds=None,
                                      context=None):
        """Map the LMDeploy step context onto draft forward arguments."""
        return dict(input_ids=context.input_ids, position_ids=context.position_ids,
                    past_key_values=past_key_values, attn_metadata=context.attn_metadata,
                    inputs_embeds=inputs_embeds)

    def is_unused_checkpoint_weight(self, name):
        """Select only bundled ``mtp.*`` weights for the draft model."""
        return not name.startswith('mtp.')

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """Load draft weights, including expert tensors and grouped
        ``wo_a``."""
        params = dict(self.named_parameters())
        for name, weight in weights:
            if self.is_unused_checkpoint_weight(name):
                continue
            if name.endswith('.attn.wo_a.weight') or name.endswith('.attn.wo_a.scale'):
                self._load_buffers[name] = weight
                base = name.rsplit('.', 1)[0]
                weight_name, scale_name = base + '.weight', base + '.scale'
                if weight_name in self._load_buffers and scale_name in self._load_buffers:
                    attn = self.mtp[int(name.split('.')[1])].attn
                    converted = dequantize_wo_a_shard(
                        self._load_buffers.pop(weight_name), self._load_buffers.pop(scale_name),
                        self.config.o_groups, attn.tp, attn.rank)
                    load_weight(params[base], converted)
                continue
            if '.ffn.experts.' in name or '.ffn.shared_experts.' in name:
                DeepseekV4ForCausalLM._load_expert(self, name, weight, params)
                continue
            if name.endswith('.scale'):
                name = name[:-6] + '.weight_scale_inv'
            if name not in params:
                raise KeyError(f'Unknown V4.1 DSpark checkpoint tensor: {name}')
            load_weight(params[name], weight)

    def update_weights(self):
        """Reject an incomplete grouped output projection weight pair."""
        if self._load_buffers:
            raise RuntimeError('Incomplete V4.1 DSpark wo_a pairs in checkpoint.')
