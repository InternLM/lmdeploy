# Copyright (c) OpenMMLab. All rights reserved.

from copy import copy

import torch
from torch import distributed as dist

from ...distributed import get_dist_group, get_tp_world_rank
from ...model_inputs import ModelInputs
from ...strategies.ar_spec.model_agent import ARSpecExtraInputs
from .base import SPEC_PROPOSERS, BaseSpecProposer, sample_draft_tokens_and_probs


@SPEC_PROPOSERS.register_module(name='deepseek_mtp')
class DeepseekMTP(BaseSpecProposer):

    def _get_quant_config(self):
        """Expand MTP exclusions on a copy of the draft config."""
        from ...models.utils.model import DeployModelMixin

        # Bundled MTP wrappers do not inherit DeployModelMixin.
        return DeployModelMixin.update_quant_config(copy(super()._get_quant_config()))

    def build_model(self, empty_init: bool, target_model: torch.nn.Module = None, build_model_ctx=None):
        """Build the draft model and bind the target embedding."""
        super().build_model(empty_init, target_model=target_model, build_model_ctx=build_model_ctx)
        draft_model = self.model
        if (getattr(draft_model, 'uses_dsa_topk_buffer', False)
                or getattr(draft_model, 'uses_shared_input_embeddings', False)) and hasattr(
                    draft_model, 'set_input_embeddings'):
            draft_model.set_input_embeddings(target_model.get_input_embeddings())

    async def get_outputs(
        self,
        model_outputs: dict[str, torch.Tensor],
        model_inputs: ModelInputs,
        extra_inputs: ARSpecExtraInputs = None,
        guided_processors: dict | None = None,
        *,
        sampling_inputs=None,
        step_offset: int = 0,
        num_steps: int = 1,
    ):
        """Get outputs."""
        self._last_step_draft_probs = None
        hidden_states = model_outputs['hidden_states']
        model_metas = model_outputs['model_metas']
        draft_model = self.model.get_model() if hasattr(self.model, 'get_model') else self.model
        uses_topk_buffer = getattr(draft_model, 'uses_dsa_topk_buffer', False)

        if extra_inputs is not None:
            last_token_loc = extra_inputs.last_token_indices
            hidden_states = hidden_states[:, last_token_loc]
            if uses_topk_buffer:
                draft_model.compact_topk_indices(last_token_loc)

        if hasattr(draft_model, 'prepare_hidden_states_for_logits'):
            hidden_states = draft_model.prepare_hidden_states_for_logits(hidden_states)
            draft_head = getattr(draft_model, 'draft_head', None)
            project = draft_head if draft_head is not None else self.target_model.get_logits
            logits = project(hidden_states)
        else:
            logits = self.get_logits(hidden_states)
        target_hidden_states = hidden_states

        if uses_topk_buffer:
            model_metas = model_metas or [None] * hidden_states.size(1)
            model_metas = [dict(meta or {}, skip_topk=True) for meta in model_metas]
        logits = logits[0]

        guided_bitmask = await self.guided_helper.prepare_bitmask(logits, guided_processors)
        if guided_bitmask is not None:
            self.guided_helper.apply_bitmask(logits, guided_bitmask)

        sample_method = getattr(getattr(self, 'specdecode_config', None), 'draft_sample_method', None) or 'greedy'
        is_inactive = bool(
            getattr(model_inputs, 'is_dummy', False)
            or (getattr(model_inputs, 'is_chunk', False) and not getattr(model_inputs, 'is_last_chunk', True))
        )
        if sample_method == 'probabilistic' and not is_inactive:
            tp_world, tp_rank = get_tp_world_rank('attn')
            eff_batch = (
                min(logits.size(0), int(sampling_inputs.batch_size))
                if sampling_inputs is not None and getattr(sampling_inputs, 'batch_size', None) is not None
                else logits.size(0)
            )
            if tp_rank == 0:
                chosen, q_step = sample_draft_tokens_and_probs(
                    logits[:eff_batch],
                    sampling_inputs,
                    step_offset=step_offset,
                    num_steps=num_steps,
                    rng_salt=0xDFA50,
                )
                if sampling_inputs is None or getattr(sampling_inputs, 'max_top_k', None) != 1:
                    self._last_step_draft_probs = q_step
                if logits.size(0) > eff_batch:
                    chosen = torch.cat([chosen, logits[eff_batch:].argmax(dim=-1)], dim=0)
                draft_token_ids = chosen.unsqueeze(-1)
            else:
                draft_token_ids = logits.new_zeros((logits.size(0), 1), dtype=torch.long)
            if tp_world > 1 and dist.is_initialized():
                tp_grp = get_dist_group('attn').gpu_group
                if tp_grp is not None:
                    dist.broadcast(draft_token_ids, src=dist.get_global_rank(tp_grp, 0), group=tp_grp)
        else:
            draft_token_ids = logits.argmax(dim=-1, keepdim=True)
        await self.guided_helper.accept_draft_tokens(draft_token_ids, guided_processors)

        return draft_token_ids, model_metas, target_hidden_states
