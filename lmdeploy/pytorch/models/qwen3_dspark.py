# Copyright (c) OpenMMLab. All rights reserved.
"""Qwen/DFlash-backbone DSpark draft model."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from lmdeploy.pytorch.nn.embedding import ParallelLMHead
from lmdeploy.pytorch.nn.linear import BlockedF8Linear
from lmdeploy.pytorch.weight_loader.model_weight_loader import load_weight

from .dspark_heads import build_dspark_head, compute_dspark_proposal_ids
from .qwen3_dflash import DFlashDraftModel, _normalize_dflash_weight_name


class Qwen3DSparkModel(DFlashDraftModel):
    """DFlash Qwen draft backbone plus a sequential DSpark head."""

    # Pageable context KV may retain rejected tails outside logical history.
    supports_full_context_materialization = True
    _accepts_sampling_inputs = True

    def __init__(self, config, ctx_mgr, dtype=None, device=None, prefix: str = ''):
        super().__init__(config, ctx_mgr, dtype=dtype, device=device, prefix=prefix)
        self.draft_vocab_size = config.draft_vocab_size
        self.dspark_sample_from_anchor = config.dspark_sample_from_anchor
        self.dspark_draft_query_len = config.dspark_draft_query_len
        self.dspark_num_speculative_tokens = config.dspark_num_speculative_tokens
        self.draft_sample_method = str(getattr(config, 'dspark_draft_sample_method', None) or 'greedy').lower()
        self.markov_head = build_dspark_head(config, dtype=dtype, device=device)
        # External Speculators checkpoints may either ship an lm_head or omit
        # it and rely on the target head.  Always construct the checkpoint
        # shape so the loader can accept either form, then replace a missing
        # full-vocabulary head with the target module in ``set_output_head``.
        self.output_head: nn.Module = ParallelLMHead(
            self.draft_vocab_size,
            config.hidden_size,
            bias=False,
            dtype=dtype,
            device=device,
            is_tp=False)
        self.has_own_output_head = False
        self._loaded_dspark_weights: set[str] = set()
        if self.draft_vocab_size != int(config.vocab_size):
            self.draft_id_to_target_id = nn.Parameter(
                torch.zeros(self.draft_vocab_size,
                            dtype=torch.long,
                            device=device),
                requires_grad=False)
        else:
            self.register_parameter('draft_id_to_target_id', None)

    def set_output_head(self, output_head: nn.Module | None):
        """Share the full-vocabulary target head when the draft omits one."""
        if self.has_own_output_head:
            return
        if self.draft_vocab_size != int(self.config.vocab_size):
            raise RuntimeError('Reduced-vocabulary DSpark checkpoint is missing lm_head.weight.')
        if output_head is None:
            raise RuntimeError('DSpark requires a target output head when the draft omits lm_head.weight.')
        self.output_head = output_head

    def compute_base_logits(self, hidden_states: torch.Tensor):
        """Project draft hidden states to logits before Markov correction."""
        return self.output_head(hidden_states.to(dtype=self.output_head.weight.dtype))

    def init_sequential_state(self, batch_size: int, dtype: torch.dtype,
                              device: torch.device):
        """Initialize the selected Markov head for a new proposal block."""
        return self.markov_head.init_state(batch_size, dtype, device)

    def sequential_head_step(self, prev_token_ids: torch.Tensor,
                             hidden_states: torch.Tensor,
                             state: torch.Tensor | None):
        """Return the Markov bias and next state for one proposal position."""
        return self.markov_head.step(prev_token_ids, hidden_states, state)

    def map_draft_to_target(self, draft_ids: torch.Tensor):
        """Map draft IDs to target IDs using checkpoint offsets when
        present."""
        if self.draft_id_to_target_id is None:
            return draft_ids
        return draft_ids + self.draft_id_to_target_id[draft_ids]

    def sample_proposal(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        temperature: torch.Tensor | float = 1.0,
        is_greedy: torch.Tensor | None = None,
        return_draft_probs: bool = False,
        draft_probs_out: torch.Tensor | None = None,
        sync_output: dict | None = None,
        sampling_inputs=None,
    ) -> tuple[torch.Tensor, None, torch.Tensor | None]:
        """Run sequential DSpark sampling and optionally return target-vocab
        proposal probabilities."""
        del sync_output
        from types import SimpleNamespace

        from ..distributed import get_tp_world_rank
        from ..spec_decode.proposers.base import sample_draft_tokens_and_probs

        query_len = self.dspark_draft_query_len
        num_spec_tokens = self.dspark_num_speculative_tokens
        if hidden_states.dim() == 3 and hidden_states.size(0) == 1:
            hidden_states = hidden_states[0]
        batch_size = input_ids.numel() // query_len
        if batch_size == 0:
            return input_ids.new_empty((0, num_spec_tokens), dtype=torch.long), None, None
        hidden_states = hidden_states.reshape(batch_size, query_len, *hidden_states.shape[1:])
        sample_hidden = hidden_states if self.dspark_sample_from_anchor else hidden_states[:, 1:]
        if sample_hidden.size(1) != num_spec_tokens:
            raise RuntimeError(
                'DSpark sampled hidden-row count does not match the configured '
                f'width: {sample_hidden.size(1)} vs {num_spec_tokens}.'
            )

        # Must run on all TP ranks when sharing a TP ParallelLMHead with the target.
        base_logits = self.compute_base_logits(sample_hidden)
        if get_tp_world_rank('attn')[1] != 0:
            return input_ids.new_zeros((batch_size, num_spec_tokens), dtype=torch.long), None, None

        sample_method = getattr(self, 'draft_sample_method', 'greedy')
        use_prob = (
            sample_method == 'probabilistic'
            and not (sampling_inputs is not None and getattr(sampling_inputs, 'max_top_k', None) == 1)
        )
        eff_si = sampling_inputs
        if eff_si is None and use_prob:
            top_k = None
            has_greedy = False
            if is_greedy is not None:
                has_greedy = True
                top_k = torch.where(
                    is_greedy.to(device=sample_hidden.device, dtype=torch.bool),
                    torch.ones((batch_size,), device=sample_hidden.device, dtype=torch.long),
                    torch.zeros((batch_size,), device=sample_hidden.device, dtype=torch.long),
                )
            eff_si = SimpleNamespace(
                temperature=temperature,
                max_top_k=0,
                has_greedy=has_greedy,
                top_k=top_k,
                random_seeds=None,
                random_offsets=None,
            )

        vocab_size = int(self.config.vocab_size)
        draft_probs: torch.Tensor | None = None
        if use_prob and return_draft_probs:
            if (
                draft_probs_out is not None
                and draft_probs_out.shape[0] >= batch_size
                and draft_probs_out.shape[1] >= num_spec_tokens
                and draft_probs_out.shape[2] >= vocab_size
            ):
                draft_probs = draft_probs_out[:batch_size, :num_spec_tokens, :vocab_size]
            else:
                draft_probs = torch.empty(
                    (batch_size, num_spec_tokens, vocab_size),
                    dtype=torch.float32,
                    device=sample_hidden.device,
                )
        d2t_target_ids = None
        if draft_probs is not None and self.draft_id_to_target_id is not None:
            d2t_target_ids = (
                torch.arange(self.draft_vocab_size, device=sample_hidden.device, dtype=torch.long)
                + self.draft_id_to_target_id
            )

        prev = input_ids.reshape(batch_size, query_len)[:, 0]
        state = self.init_sequential_state(batch_size, sample_hidden.dtype, sample_hidden.device)
        proposal_ids = torch.empty((batch_size, num_spec_tokens), dtype=torch.long, device=sample_hidden.device)
        for idx in range(num_spec_tokens):
            bias, state = self.sequential_head_step(prev, sample_hidden[:, idx], state)
            step_logits = base_logits[:, idx] + bias
            if use_prob:
                draft_ids, q_draft = sample_draft_tokens_and_probs(
                    step_logits,
                    eff_si,
                    step_offset=idx,
                    num_steps=num_spec_tokens,
                    rng_salt=0xD5A4C,
                )
                if draft_probs is not None:
                    if d2t_target_ids is None:
                        draft_probs[:, idx].copy_(q_draft)
                    else:
                        draft_probs[:, idx].zero_()
                        draft_probs[:, idx].scatter_add_(
                            -1,
                            d2t_target_ids.unsqueeze(0).expand(batch_size, -1),
                            q_draft,
                        )
            else:
                draft_ids = step_logits.argmax(dim=-1)
            prev = self.map_draft_to_target(draft_ids)
            proposal_ids[:, idx].copy_(prev)
        return proposal_ids, None, draft_probs

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor,
                past_key_values: list[list[torch.Tensor]], attn_metadata,
                inputs_embeds: torch.Tensor | None = None, **kwargs):
        """Run the draft backbone and captured sequential proposal epilogue."""
        hidden_states = super().forward(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=past_key_values,
            attn_metadata=attn_metadata,
            inputs_embeds=inputs_embeds,
            **kwargs)
        if not attn_metadata.is_decoding or getattr(self, 'draft_sample_method', 'greedy') == 'probabilistic':
            return hidden_states
        draft_token_ids = compute_dspark_proposal_ids(
            self, hidden_states, input_ids)
        return dict(hidden_states=hidden_states,
                    draft_token_ids=draft_token_ids)

    def get_outputs_cudagraph(self, output_buffers: dict[str, torch.Tensor],
                              input_ids: torch.Tensor, **kwargs):
        """Return only live proposal rows from the captured batch bucket."""
        outputs = super().get_outputs_cudagraph(
            output_buffers, input_ids, **kwargs)
        draft_token_ids = output_buffers.get('draft_token_ids')
        if draft_token_ids is not None:
            batch_size = input_ids.numel() // self.dspark_draft_query_len
            outputs['draft_token_ids'] = draft_token_ids[:batch_size]
        return outputs

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """Load backbone, Markov head, optional output head and vocabulary
        offsets."""
        backbone_weights = []
        own_params = dict(self.named_parameters())
        for raw_name, loaded_weight in weights:
            name = _normalize_dflash_weight_name(raw_name)
            if name is None or 'confidence_head.' in name or 't2d' in name:
                continue
            if 'd2t' in name:
                if self.draft_id_to_target_id is not None:
                    load_weight(self.draft_id_to_target_id, loaded_weight)
                    self._loaded_dspark_weights.add('d2t')
                continue
            if name.startswith(('markov_head.', 'fc.')):
                load_weight(own_params[name], loaded_weight)
                self._loaded_dspark_weights.add(name)
                if (name == 'fc.weight' and isinstance(self.fc, BlockedF8Linear)
                        and self.fc.generates_weight_scale(loaded_weight)):
                    self._loaded_dspark_weights.add('fc.weight_scale_inv')
                continue
            if name == 'lm_head.weight':
                load_weight(self.output_head.weight, loaded_weight)
                self.has_own_output_head = True
                continue
            backbone_weights.append((name, loaded_weight))
        super().load_weights(backbone_weights)


    def process_weights_after_loading(self):
        """Check DSpark-specific weights once all checkpoint shards are
        loaded."""
        required = {f'markov_head.{name}' for name, _ in self.markov_head.named_parameters()}
        if self.draft_id_to_target_id is not None:
            required.add('d2t')
            if not self.has_own_output_head:
                required.add('lm_head.weight')
        required.update(f'fc.{name}' for name, _ in self.fc.named_parameters())
        missing = required - self._loaded_dspark_weights
        if missing:
            raise ValueError(f'DSpark checkpoint is missing required weights: {", ".join(sorted(missing))}.')


# Raw Speculators checkpoints use this architecture alias.
DSparkDraftModel = Qwen3DSparkModel
