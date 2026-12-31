# Copyright (c) OpenMMLab. All rights reserved.
"""Fixed-window DSpark block proposer."""

from dataclasses import replace

import torch

from lmdeploy.utils import get_logger

from ...config import CacheConfig, ModelConfig
from ...engine.cache_engine import CacheEngine
from ...model_inputs import ModelInputs
from ...strategies.ar_spec.model_agent import ARSpecExtraInputs
from ..block_parallel import prepare_query
from .base import (
    SPEC_PROPOSERS,
    BaseSpecProposer,
    ProposalWarmupCase,
    ProposalWarmupPlan,
)
from .dflash import DFlash

logger = get_logger('lmdeploy')


@SPEC_PROPOSERS.register_module(name='dspark')
class DSpark(DFlash):
    """DFlash-family proposal with sequential DSpark logit correction."""

    # Inherit DFlash.propose so deterministic DSpark tokens use the common
    # one-hot rejection path for both greedy and non-greedy target sampling.

    def build_model(self, empty_init: bool, target_model: torch.nn.Module = None,
                    build_model_ctx=None):
        """Build the draft and attach target embeddings and a shareable output
        head."""
        if target_model is None:
            raise RuntimeError('DSpark requires the target model for shared modules.')
        if build_model_ctx is not None:
            # External DSpark checkpoints own their quantization and layer exclusions.
            build_model_ctx = replace(build_model_ctx, quant_config=self.specdecode_config.model_config.quant_config,
                                      enable_return_routed_experts=False)
        # A frozen actor only streams the target. Bootstrap the bundled
        # draft from its own shards even when the target starts empty.
        if empty_init and getattr(getattr(self.specdecode_config, 'dspark', None), 'bundled_draft', False):
            from lmdeploy.pytorch.envs import is_v41_mtp_frozen
            empty_init = not is_v41_mtp_frozen()
        BaseSpecProposer.build_model(self,
                                     empty_init,
                                     target_model=target_model,
                                     build_model_ctx=build_model_ctx)
        self._validate_context_materialization()
        if hasattr(self.model, 'sync_shared_target_weights'):
            self.model.sync_shared_target_weights(target_model)
        else:
            self.model.set_input_embeddings(target_model.get_input_embeddings())
            output_head = getattr(target_model, 'head', None)
            if output_head is None:
                output_head = getattr(target_model, 'lm_head', None)
            self.model.set_output_head(output_head)
        logger.info('Using target embeddings and %s output head for DSpark draft.',
                    'draft' if self.model.has_own_output_head else 'target')

    @property
    def draft_query_len(self) -> int:
        """Return the fixed query width resolved from the checkpoint layout."""
        return self.specdecode_config.dspark.draft_query_len

    def _validate_context_materialization(self):
        if not getattr(self.model, 'supports_full_context_materialization', False):
            raise ValueError('DSpark requires a validated full-context cache geometry.')

    def get_warmup_plan(self,
                        max_batches: int,
                        target_model_config: ModelConfig,
                        capture_batch_sizes: list[int],
                        cache_config: CacheConfig) -> ProposalWarmupPlan:
        """Plan context prefill and fixed-width query warmup for each graph
        bucket."""
        if cache_config is None:
            raise RuntimeError('DSpark warmup requires a draft cache configuration.')
        target_hidden_size = self.get_target_hidden_size(target_model_config)
        cache_block_size = max(1, int(cache_config.block_size))
        prefill_budget = max(1, int(cache_config.max_prefill_token_num))
        prefill_q_len = min(cache_block_size, prefill_budget)
        prefill_batch = min(max_batches, max(1, prefill_budget // prefill_q_len))
        cases = [ProposalWarmupCase(prefill_batch,
                                    is_decoding=False,
                                    max_q_seqlen=prefill_q_len,
                                    target_hidden_size=target_hidden_size)]
        cases.extend(ProposalWarmupCase(batch_size,
                                        is_decoding=True,
                                        max_q_seqlen=self.draft_query_len,
                                        target_hidden_size=target_hidden_size)
                     for batch_size in capture_batch_sizes)
        return ProposalWarmupPlan(tuple(cases))

    def prepare_warmup_forward(self, inputs: ModelInputs, cache_engine: CacheEngine):
        # The plan starts with exactly one context-only prefill. The remaining
        # cases capture fixed-width draft queries, not verifier context sizes.
        if self._is_bundled() and not inputs.is_decoding and inputs.input_ids.is_cuda:
            eager = getattr(getattr(self.model, 'backend_config', None), 'eager_mode', False)
            self._draft_model().warmup_decode(cache_engine, inputs.input_ids.device, eager_mode=eager)
        return super().prepare_warmup_forward(inputs, cache_engine)

    def __init__(self, specdecode_config, device=None):
        super().__init__(specdecode_config, device=device)
        self.skip_nonfinal_context = self._is_bundled()

    @property
    def context_window(self):
        if not self._is_bundled():
            return 0
        from ...consts import V41_WINDOW_SIZE
        return V41_WINDOW_SIZE

    def _can_skip_context(self, inputs, cache_engine):
        if self._is_bundled() and (inputs.swa_force_exact or inputs.state_save_dst_slots is not None
                                   or getattr(cache_engine.cache_config, 'has_store_checkpoints', False)):
            return False
        return super()._can_skip_context(inputs, cache_engine)

    def materialize_context(self, model_inputs, extra_inputs, cache_engine):
        if not self._is_bundled():
            return super().materialize_context(model_inputs, extra_inputs, cache_engine)
        if self._can_skip_context(model_inputs, cache_engine) or model_inputs.is_dummy:
            return
        context, hidden, lengths, _ = self._prepare_context_materialization(model_inputs, extra_inputs)
        self._materialize_context(context, hidden, cache_engine, accepted_lengths=lengths)

    def _is_bundled(self) -> bool:
        return getattr(getattr(self.specdecode_config, 'dspark', None), 'bundled_draft', False)

    def _materialize_context(self, context_inputs, target_hidden, cache_engine, accepted_lengths=None):
        if self._is_bundled():
            eager = getattr(getattr(self.model, 'backend_config', None), 'eager_mode', False)
            return self._draft_model().materialize_context_direct(
                context_inputs, target_hidden, cache_engine, accepted_lengths=accepted_lengths, eager_mode=eager)
        return super()._materialize_context(context_inputs, target_hidden, cache_engine)

    def _prepare_context_materialization(self, model_inputs: ModelInputs, extra_inputs: ARSpecExtraInputs):
        context, hidden, lengths, starts = super()._prepare_context_materialization(model_inputs, extra_inputs)
        if self._is_bundled():
            context.state_offsets = model_inputs.state_offsets
            # DFlash normally labels materialization as prefill. The direct
            # bundled path needs the true phase to exclude host tail slicing.
            context.is_decoding = model_inputs.is_decoding
        return context, hidden, lengths, starts

    def _query_start_positions(self, model_inputs: ModelInputs, context_lengths: torch.Tensor):
        # Without overrides the draft history is already history + accepted.
        # Let StepContext derive positions and defer metadata on graph replay.
        if self._is_bundled() and model_inputs.dp_meta is None and model_inputs.target_position_ids is None:
            return None
        return super()._query_start_positions(model_inputs, context_lengths)

    def _build_query_inputs(self,
                            model_inputs: ModelInputs,
                            context_lengths: torch.Tensor,
                            next_token_ids: torch.Tensor,
                            *,
                            query_start_positions: torch.Tensor | None = None):
        batch_size = model_inputs.seq_length.numel()
        query_len = self.draft_query_len
        query_ids = model_inputs.input_ids.new_full(
            (batch_size, query_len), int(self.specdecode_config.mask_token_id))
        query_ids[:, 0] = next_token_ids
        query_history = model_inputs.history_lengths + context_lengths
        query_positions = None
        if query_start_positions is not None or not self._is_bundled() or model_inputs.dp_meta is not None:
            if query_start_positions is None:
                query_start_positions = query_history
            query_positions = (query_start_positions[:, None] + torch.arange(
                query_len, device=query_history.device)[None, :]).reshape(1, -1)
        return model_inputs.clone(
            input_ids=query_ids.reshape(1, -1),
            seq_length=model_inputs.seq_length.new_full((batch_size,), query_len),
            history_lengths=query_history,
            max_q_seqlen=query_len,
            max_kv_seqlen=model_inputs.max_kv_seqlen + query_len,
            sum_kv_seqlen=model_inputs.sum_kv_seqlen + batch_size * query_len,
            is_decoding=True,
            target_hidden_states=None,
            target_position_ids=query_positions,
            target_inputs_embeds=None,
            state_offsets=model_inputs.state_offsets if self._is_bundled() else None, ssm_state_meta=None,
            ssm_prefill_meta=None, ssm_source_state_ids=None, state_save_dst_slots=None, state_save_offsets=None,
        )

    async def propose_block(self, model_inputs: ModelInputs, extra_inputs: ARSpecExtraInputs,
                            cache_engine: CacheEngine, sampling_inputs=None):
        """Materialize context and return owned proposal IDs with DP padding
        removed."""
        if cache_engine is None:
            raise RuntimeError('DSpark requires a draft cache engine.')
        if extra_inputs.next_token_ids is None:
            raise RuntimeError('DSpark requires target next_token_ids as anchors.')

        context_inputs, target_hidden, context_lengths, query_starts = \
            self._prepare_context_materialization(model_inputs, extra_inputs)
        query_inputs = self._build_query_inputs(model_inputs, context_lengths, extra_inputs.next_token_ids,
                                                query_start_positions=query_starts)
        if not model_inputs.is_dummy and not self._can_skip_context(model_inputs, cache_engine):
            self._materialize_context(context_inputs, target_hidden, cache_engine,
                                      **({'accepted_lengths': context_lengths} if self._is_bundled() else {}))
        query_inputs = prepare_query(self, query_inputs, cache_engine)
        outputs = self._forward(query_inputs, cache_engine=cache_engine)
        from ...models.deepseek_v41.dspark import run_dspark_propose_epilogue
        return run_dspark_propose_epilogue(self, model_inputs, extra_inputs, query_inputs, outputs, sampling_inputs)

    async def propose(self, model_inputs, extra_inputs, sampling_inputs, proposal_ctx=None):
        # A skipped query must never inherit the previous step's proof.
        extra_inputs.draft_tokens_tp_synced = False
        extra_inputs.draft_probs = None
        res = await super().propose(model_inputs, extra_inputs, sampling_inputs, proposal_ctx=proposal_ctx)
        res.draft_tokens_tp_synced = self._is_bundled() and extra_inputs.draft_tokens_tp_synced
        res.draft_confidences = getattr(extra_inputs, 'draft_confidences', None)
        res.draft_probs, res._draft_probs_base = (
            getattr(extra_inputs, 'draft_probs', None), getattr(extra_inputs, '_draft_probs_base', None))
        return res
