# Copyright (c) OpenMMLab. All rights reserved.
# Convolution/selector math adapted from Z Lab DFlash (MIT).
# Copyright (c) 2026 Z Lab. See dflash2_LICENSE.
"""DFlash2 block-local convolution and conditional candidate selection.

The target supplies embeddings, logits and committed auxiliary features. The
convolutions operate only on query blocks, never on context materialization.
Reference: https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py
"""
from collections.abc import Iterable

import torch
from torch import nn
from torch.nn import functional as F

from .qwen3_dflash import DFlashDraftModel, DFlashQwen3DecoderLayer, _normalize_dflash_weight_name


class DFlashGroupedConv(nn.Module):
    """Two dynamic grouped causal filters conditioned on the same input."""

    def __init__(self, hidden_size, kernel_size, group_size, dtype=None, device=None):
        """Allocate two base filters and their shared input-conditioned kernel
        projection."""
        super().__init__()
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.base_kernel = nn.Parameter(torch.empty(2, kernel_size, hidden_size, dtype=dtype, device=device),
                                        requires_grad=False)
        self.kernel_projection = nn.Linear(hidden_size, 2 * kernel_size * (hidden_size // group_size),
                                            bias=False, dtype=dtype, device=device)

    def _convolve(self, hidden, dynamic, base):
        """Apply one causal filter independently to each query block.

        The hidden tensor has shape (batch, length, width); dynamic coefficients have shape (batch, length, kernel_size,
        width // group_size) and are shared within each channel group. Missing left-context values are zero.
        """
        batch, length, width = hidden.shape
        blocks = hidden.reshape(batch, length, width // self.group_size, self.group_size)
        output = torch.zeros_like(blocks)
        # Static loop bounds, no cross-block reads and no host/device sync.
        for offset in range(min(self.kernel_size, length)):
            values = blocks if offset == 0 else F.pad(blocks[:, :-offset], (0, 0, 0, 0, offset, 0))
            kernel = base[offset].reshape(1, 1, width // self.group_size, self.group_size)
            output = output + kernel * values
            output = torch.addcmul(output, dynamic[:, :, offset, :, None], values)
        return output.reshape_as(hidden)

    def prepare(self, hidden):
        """Apply the first filter and return the second filter's dynamic
        coefficients."""
        dynamic = self.kernel_projection(hidden).reshape(*hidden.shape[:2], 2, self.kernel_size,
                                                        hidden.shape[-1] // self.group_size)
        return self._convolve(hidden, dynamic[:, :, 0], self.base_kernel[0]), dynamic[:, :, 1]

    def finish(self, hidden, dynamic):
        """Apply the second filter using coefficients saved by prepare."""
        return self._convolve(hidden, dynamic, self.base_kernel[1])


class CandidateSelector(nn.Module):
    """Successor-by-successor policy; not a maximum-score global path."""

    def __init__(self, config, dtype=None, device=None):
        """Allocate predecessor/successor codebooks and the hidden-state
        projection."""
        super().__init__()
        rank = config.dflash_config['selector_rank']
        self.top_k = config.dflash_config['selector_top_k']
        self.adaptive_verification = getattr(config, 'adaptive_verification', False)
        self.predecessor_codebook = nn.Parameter(torch.empty(config.vocab_size, rank, dtype=dtype, device=device),
                                                requires_grad=False)
        self.successor_codebook = nn.Parameter(torch.empty(config.vocab_size, rank, dtype=dtype, device=device),
                                              requires_grad=False)
        self.hidden_projection = nn.Linear(config.hidden_size, rank, bias=False, dtype=dtype, device=device)

    def select(self, hidden, logits, anchor_ids, temperature, is_greedy, seeds=None, offsets=None):
        """Select a conditional token path and retain its exact proposal
        probabilities.

        Hidden states and global logits have shapes (batch, steps, hidden_size) and (batch, steps, vocab_size). Anchors
        and sampling policies are per-row. Seeds, when supplied with offsets, select the request-owned stateless RNG
        path.

        Returns selected IDs (batch, steps), candidate IDs and conditional q (both batch, steps, top_k). Each step
        conditions on the previous selection; greedy rows use point-mass q for verification. Adaptive verification also
        receives the maximum-probability log odds before each draw, conditional on the preceding path.
        """
        # Sorted top-K gives a repeatable candidate-order tie rule. IDs are from
        # the global target logits API, not rank-local vocabulary shards.
        unary, candidates = logits.topk(self.top_k, dim=-1, sorted=True)
        return self.select_candidates(hidden, unary, candidates, anchor_ids, temperature, is_greedy, seeds, offsets)

    def select_candidates(self, hidden, unary, candidates, anchor_ids, temperature, is_greedy, seeds, offsets):
        """Condition each proposal on its predecessor using the sorted
        shortlist."""
        if self.top_k == 1:
            # Conditional scores and RNG cannot change a singleton choice.
            result = candidates.squeeze(-1), candidates, torch.ones_like(unary, dtype=torch.float32)
            if self.adaptive_verification:
                return (*result, self._confidence_feature(unary, temperature))
            return result
        projected = self.hidden_projection(hidden)
        predecessor = anchor_ids
        path, probabilities, conditional = [], [], []
        for position in range(hidden.shape[1]):
            edge = torch.einsum('br,bkr->bk',
                                F.embedding(predecessor, self.predecessor_codebook) * projected[:, position],
                                F.embedding(candidates[:, position], self.successor_codebook))
            scores = unary[:, position] + edge
            if self.adaptive_verification:
                conditional.append(scores)
            q = torch.softmax(scores.float() / temperature.clamp_min(1e-6)[:, None], dim=-1)
            greedy_index = scores.argmax(-1)
            if seeds is None:
                # Reference/CPU path; production uses request-owned stateless RNG.
                sampled_index = (q / torch.empty_like(q).exponential_()).argmax(-1)
            else:
                from lmdeploy.pytorch.nn.multinomial_sampling import multinomial_sampling
                # Keep the selector stream separate from target/bonus sampling.
                sorted_q, order = q.sort(dim=-1, descending=True)
                sampled_index = multinomial_sampling(sorted_q, seeds ^ 0xDFA52,
                                                       offsets * hidden.shape[1] + position, order)
            index = torch.where(is_greedy, greedy_index, sampled_index)
            point_mass = F.one_hot(greedy_index, self.top_k).float()
            q = torch.where(is_greedy[:, None], point_mass, q)
            predecessor = candidates[:, position].gather(-1, index[:, None]).squeeze(-1)
            path.append(predecessor)
            probabilities.append(q)
        result = torch.stack(path, dim=1), candidates, torch.stack(probabilities, dim=1)
        if self.adaptive_verification:
            return (*result, self._confidence_feature(torch.stack(conditional, dim=1), temperature))
        return result

    @staticmethod
    def _confidence_feature(scores, temperature):
        """Log odds of one maximum, retaining other ties in the denominator."""
        # vLLM's acceptance estimator scales pre-sampling scores only for
        # positive temperatures. The greedy point mass is never the feature.
        scale = torch.where(temperature > 0, temperature, 1.)
        scores = scores.float() / scale[:, None, None]
        maximum, index = scores.max(dim=-1, keepdim=True)
        # Never subtract from a rounded 1.0. For NaN, +inf and all -inf
        # preserve an invalid marker so the fit can skip the observation.
        other = (scores - maximum).exp().scatter_(-1, index, 0.).sum(dim=-1)
        feature = -other.log().clamp(-40., 40.)
        return feature.masked_fill(~maximum.squeeze(-1).isfinite(), float('nan'))


class DFlash2Qwen3DecoderLayer(DFlashQwen3DecoderLayer):
    """Wrap draft attention and MLP with block-local dynamic convolutions."""

    def __init__(self, config, layer_idx, dtype=None, device=None, prefix=''):
        """Build the draft decoder and its attention/MLP convolution pairs."""
        super().__init__(config, layer_idx, dtype=dtype, device=device, prefix=prefix)
        args = (config.hidden_size, config.dflash_config['conv_kernel_size'], config.dflash_config['conv_group_size'])
        self.attention_conv = DFlashGroupedConv(*args, dtype=dtype, device=device)
        self.mlp_conv = DFlashGroupedConv(*args, dtype=dtype, device=device)

    def forward(self, hidden_states, rotary_pos_emb, past_key_value, attn_metadata, residual=None):
        """Return hidden states and residuals using metadata-defined fixed
        query blocks."""
        # Metadata carries fixed query width for eager AND padded graph blocks.
        length = attn_metadata.max_q_seqlen
        shape = hidden_states.shape
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states, kernel = self.attention_conv.prepare(hidden_states.reshape(-1, length, shape[-1]))
        hidden_states = self.self_attn(hidden_states=hidden_states.reshape(shape), rotary_pos_emb=rotary_pos_emb,
                                      past_key_value=past_key_value, attn_metadata=attn_metadata)
        hidden_states = self.attention_conv.finish(hidden_states.reshape(-1, length, shape[-1]), kernel).reshape(shape)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states, kernel = self.mlp_conv.prepare(hidden_states.reshape(-1, length, shape[-1]))
        hidden_states = self.mlp(hidden_states.reshape(shape))
        hidden_states = self.mlp_conv.finish(hidden_states.reshape(-1, length, shape[-1]), kernel).reshape(shape)
        return hidden_states, residual


class DFlash2DraftModel(DFlashDraftModel):
    """DFlash draft with dynamic convolutions and conditional candidate
    selection."""

    decoder_layer_cls = DFlash2Qwen3DecoderLayer
    # Full GLM offload must not round every host tensor to a pinned allocator bucket.
    prefer_pageable_cpu_offload = True

    def __init__(self, config, ctx_mgr, dtype=None, device=None, prefix=''):
        """Build the DFlash2 decoder, selector and initially empty graph
        buckets."""
        super().__init__(config, ctx_mgr, dtype=dtype, device=device, prefix=prefix)
        self.candidate_selector = CandidateSelector(config, dtype=dtype, device=device)
        self.selector_graphs = {}

    def select_proposal(self, hidden, logits, anchor_ids, temperature, is_greedy, seeds=None, offsets=None):
        """Use the smallest captured batch bucket that fits, or select
        eagerly."""
        for batch, graph in sorted(self.selector_graphs.items()):
            if batch >= hidden.size(0) and graph.graph is not None:
                return graph.replay(hidden, logits, anchor_ids, temperature, is_greedy, seeds, offsets)
        return self.candidate_selector.select(hidden, logits, anchor_ids, temperature, is_greedy, seeds, offsets)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """Load one checkpoint shard, checking convolution and selector shapes.

        Track normalized names across shards; the post-load hook checks completeness only after all shards have been
        loaded.
        """
        required = {name for name, _ in self.named_parameters()
                    if '_conv.' in name or name.startswith('candidate_selector.')}
        # ModelWeightLoader invokes this method once per checkpoint shard.
        # Validate completeness only at the existing post-load model hook.
        if not hasattr(self, '_loaded_weight_names'):
            self._loaded_weight_names = set()
        params = dict(self.named_parameters())

        def normalized():
            """Yield normalized checkpoint entries and record their names for
            completeness checks."""
            for name, weight in weights:
                name = _normalize_dflash_weight_name(name)
                if name is None:
                    continue
                if name.startswith('candidate_selector.') and name.endswith('_codebook.weight'):
                    name = name[:-len('.weight')]
                if name in required:
                    if params[name].shape != weight.shape:
                        raise ValueError(f'DFlash2 shape mismatch for {name}: {weight.shape} != {params[name].shape}')
                self._loaded_weight_names.add(name)
                yield name, weight

        super().load_weights(normalized())

    def process_weights_after_loading(self):
        """Check the whole checkpoint after all shards have been consumed."""
        expected = set()
        for name, _ in self.named_parameters():
            if name == 'mask_embedding' or name.startswith('embed_tokens.'):
                continue
            if '.qkv_proj.' in name:
                expected.update(name.replace('.qkv_proj.', f'.{part}_proj.') for part in ('q', 'k', 'v'))
            elif '.gate_up_proj.' in name:
                expected.update(name.replace('.gate_up_proj.', f'.{part}_proj.') for part in ('gate', 'up'))
            else:
                expected.add(name)
        seen = getattr(self, '_loaded_weight_names', set())
        # A subsequent complete load must not inherit coverage from this one.
        self._loaded_weight_names = set()
        if missing := expected - seen:
            raise ValueError(f'DFlash2 missing required weights: {sorted(missing)}')


class DFlash2SelectorGraph:
    """Shape-bucketed selector graph with replay inputs, not captured
    policies."""

    def __init__(self, selector, batch, steps, hidden_size, vocab_size, dtype, logit_dtype, device):
        """Allocate fixed-shape input and policy buffers for one selector graph
        bucket."""
        self.selector = selector
        self.hidden = torch.zeros(batch, steps, hidden_size, dtype=dtype, device=device)
        if selector.adaptive_verification:
            # Write the shared head’s top-K
            # directly into stable graph inputs, skipping the vocabulary
            # copy and selection on padded rows. Keep inactive IDs valid.
            shape = (batch, steps, selector.top_k)
            self.unary = torch.zeros(shape, dtype=logit_dtype, device=device)
            self.candidates = torch.zeros(shape, dtype=torch.long, device=device)
            self.logits = None
        else:
            self.logits = torch.zeros(batch, steps, vocab_size, dtype=logit_dtype, device=device)
        self.anchors = torch.zeros(batch, dtype=torch.long, device=device)
        self.temperature = torch.ones(batch, dtype=torch.float32, device=device)
        self.greedy = torch.ones(batch, dtype=torch.bool, device=device)
        self.seeds = torch.zeros(batch, dtype=torch.long, device=device)
        self.offsets = torch.zeros_like(self.seeds)
        self.graph = None

    def _run(self):
        """Run selection using the graph-owned input and sampling-policy
        buffers."""
        if self.logits is None:
            return self.selector.select_candidates(self.hidden, self.unary, self.candidates, self.anchors,
                                                   self.temperature, self.greedy, self.seeds, self.offsets)
        return self.selector.select(self.hidden, self.logits, self.anchors, self.temperature, self.greedy,
                                    self.seeds, self.offsets)

    def capture(self):
        """Warm up selection on a side stream, then capture its CUDA graph."""
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._run()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.outputs = self._run()

    def replay(self, hidden, logits, anchors, temperature, greedy, seeds=None, offsets=None):
        """Copy live inputs, replay selection and return cloned live-row
        outputs.

        Clones prevent the next replay from overwriting retained proposal state. Seeds and offsets must be supplied
        together; omitting them resets both RNG buffers to zero.
        """
        batch = hidden.size(0)
        if hidden.size(1) != self.hidden.size(1) or logits.shape[:2] != hidden.shape[:2]:
            raise ValueError('DFlash2 selector graph and proposal width differ.')
        self.hidden[:batch].copy_(hidden)
        if self.logits is None:
            # Match the original copy's dtype conversion before ranking.
            torch.topk(logits.to(self.unary.dtype), self.selector.top_k, dim=-1, sorted=True,
                       out=(self.unary[:batch], self.candidates[:batch]))
        else:
            self.logits[:batch].copy_(logits)
        self.anchors[:batch].copy_(anchors)
        self.temperature[:batch].copy_(temperature)
        self.greedy[:batch].copy_(greedy)
        if seeds is not None:
            self.seeds[:batch].copy_(seeds)
            self.offsets[:batch].copy_(offsets)
        else:
            self.seeds.zero_()
            self.offsets.zero_()
        self.graph.replay()
        # Graph output storage must not escape into the next proposal's state.
        return tuple(value[:batch].clone() for value in self.outputs)
