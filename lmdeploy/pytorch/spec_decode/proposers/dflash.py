# Copyright (c) OpenMMLab. All rights reserved.

import torch
from torch.profiler import record_function

from lmdeploy.utils import get_logger

from ...config import CacheConfig, ModelConfig
from ...distributed import get_tp_world_rank
from ...engine.cache_engine import CacheEngine
from ...model_inputs import ModelInputs, step_ctx_manager
from ...strategies.ar_spec.model_agent import ARSpecExtraInputs
from ..block_parallel import context_inputs as prepare_context_inputs
from ..block_parallel import prepare_query
from ..packed_verification import PackedVerification, median_latency
from ..proposal import CandidateProposal
from .base import (
    SPEC_PROPOSERS,
    BaseSpecProposer,
    ProposalContext,
    ProposalMethod,
    ProposalWarmupCase,
    ProposalWarmupPlan,
)

logger = get_logger('lmdeploy')


@SPEC_PROPOSERS.register_module(name='dflash')
class DFlash(BaseSpecProposer):
    """DFlash proposer with one-shot block drafting."""

    proposal_method = ProposalMethod.DIFFUSION
    _context_kv = None
    _draft_aliases = None

    def reset_graph_state(self):
        """Drop derived GPU state captured against the previous weights."""
        self._context_kv = None
        self._draft_aliases = None

    def build_model(self, empty_init: bool, target_model: torch.nn.Module = None, build_model_ctx=None):
        if target_model is None:
            raise RuntimeError('DFlash requires the target model for shared input embeddings.')
        super().build_model(empty_init, target_model=target_model, build_model_ctx=build_model_ctx)
        if not hasattr(self.model, 'set_input_embeddings'):
            raise RuntimeError('DFlash draft model must implement set_input_embeddings().')
        logger.info('Using embed_tokens from target model for DFlash draft.')
        self.model.set_input_embeddings(target_model.get_input_embeddings())
        if self.model.get_input_embeddings() is None:
            raise RuntimeError('DFlash target input embeddings are not available.')
        if hasattr(self.model, 'select_proposal'):
            # Qualification uses runtime TP-sharded tensors, not checkpoint size.
            unique = {id(t): t for model in (target_model, self.model)
                      for t in (*model.parameters(), *model.buffers())}
            sizes = [t.numel() * t.element_size() for t in unique.values() if t.numel()]
            logger.info('DFlash2 rank-local offload bytes: exact=%d pinned_bucket_upper_bound=%d; pageable=True',
                        sum(sizes), sum(1 << (n - 1).bit_length() for n in sizes))
            head = target_model.lm_head.weight
            embed = self.model.get_input_embeddings().weight
            if head.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                raise ValueError('DFlash2 requires an unquantized shared target head.')
            logger.info('DFlash2 target=%s draft=%s head=%s embedding=%s draft_dtype=%s '
                        'draft_quant=%s draft_rope=%s draft_attention=%s; selector=not-yet-warmed',
                        type(target_model).__name__, type(self.model).__name__, head.dtype, embed.dtype,
                        self.model.dtype, getattr(self.model.config, 'quantization_config', None),
                        getattr(self.model.config, 'rope_parameters', None),
                        type(self.model.layers[0].self_attn.attn_fwd.impl).__name__)
            quant = getattr(target_model.config, 'quantization_config', {}) or {}
            quant = {key: quant.get(key) for key in ('quant_method', 'activation_scheme', 'weight_block_size', 'fmt')}
            logger.info('DFlash2 target dtype=%s quantization=%s rope=%s', target_model.config.dtype, quant,
                        getattr(target_model.config, 'rope_parameters', None))

    def get_target_hidden_size(self, model_config):
        """Get concatenated DFlash target hidden size."""
        return model_config.hidden_size * len(self.specdecode_config.target_layer_ids)

    def get_warmup_plan(self,
                        max_batches: int,
                        target_model_config: ModelConfig,
                        capture_batch_sizes: list[int],
                        cache_config: CacheConfig) -> ProposalWarmupPlan:
        """Declare materialization shapes and fixed block-query graph cases."""
        if cache_config is None:
            raise RuntimeError('DFlash warmup requires a draft cache configuration.')
        target_hidden_size = self.get_target_hidden_size(target_model_config)
        cache_block_size = max(1, int(cache_config.block_size))
        prefill_token_budget = max(1, int(cache_config.max_prefill_token_num))
        prefill_q_len = min(cache_block_size, prefill_token_budget)
        prefill_batch_size = min(max_batches, max(1, prefill_token_budget // prefill_q_len))
        decode_q_len = self.num_speculative_tokens + 1
        cases = [
            ProposalWarmupCase(prefill_batch_size,
                               is_decoding=False,
                               max_q_seqlen=prefill_q_len,
                               target_hidden_size=target_hidden_size)
        ]
        cases.extend(
            ProposalWarmupCase(batch_size,
                               is_decoding=True,
                               max_q_seqlen=decode_q_len,
                               target_hidden_size=target_hidden_size) for batch_size in capture_batch_sizes)
        return ProposalWarmupPlan(cases=tuple(cases))

    def prepare_warmup_forward(self, inputs: ModelInputs, cache_engine: CacheEngine) -> ModelInputs | None:
        """Materialize target features and return only production query
        inputs."""
        if cache_engine is None:
            raise RuntimeError('DFlash warmup requires a draft cache engine.')
        cache_block_size = max(1, int(cache_engine.cache_config.block_size))
        required_blocks = (inputs.max_q_seqlen + cache_block_size - 1) // cache_block_size
        if inputs.block_offsets.size(1) < required_blocks:
            inputs.block_offsets = torch.nn.functional.pad(inputs.block_offsets,
                                                           (0, required_blocks - inputs.block_offsets.size(1)),
                                                           value=0)

        batch_size = inputs.seq_length.numel()
        extra_inputs = ARSpecExtraInputs(
            next_token_ids=inputs.input_ids.new_zeros(batch_size),
            target_hidden_states=inputs.target_hidden_states,
        )
        context_inputs, target_hidden, context_lengths, query_start_positions = \
            self._prepare_context_materialization(inputs, extra_inputs)
        if inputs.is_decoding:
            from .context_kv import ContextKV
            model = self._draft_model()
            # Fixtures and removed-cache runners may expose no draft KV cache.
            cache = getattr(cache_engine, 'gpu_cache', None)
            if cache and (self._context_kv is None or not self._context_kv.matches(model, cache)) \
                    and ContextKV.supported(model, cache):
                self._context_kv = ContextKV(model, cache)
                logger.info('DFlash2 fused context KV enabled')
            eager = getattr(getattr(getattr(self, 'model', None), 'backend_config', None), 'eager_mode', False)
            if (not eager and cache and self._context_kv is not None and self._context_kv.fused_kernel
                    and self._context_kv.matches(model, cache)):
                from ..swa import ring_from
                self._context_kv.capture(model, context_inputs, target_hidden,
                                         ring_from(cache_engine.cache_config))
        self._materialize_context(context_inputs, target_hidden, cache_engine)
        if not inputs.is_decoding:
            return None
        query_inputs = self._build_query_inputs(inputs, context_lengths, extra_inputs.next_token_ids,
                                                query_start_positions=query_start_positions)
        if self.specdecode_config.enable_adaptive_verification:
            # Apply the history to the final query, before DP discards dummy
            # rows. Its width already includes the anchor.
            query_inputs = PackedVerification.profile_kv(query_inputs, cache_engine.cache_config,
                                                         self.specdecode_config.model_config)
        return prepare_query(self, query_inputs, cache_engine)

    def _draft_model(self):
        """Return the underlying draft nn.Module when graph runner wraps it."""
        if hasattr(self.model, 'get_model'):
            return self.model.get_model()
        return self.model

    def _flatten_target_hidden(self, extra_inputs: ARSpecExtraInputs) -> torch.Tensor:
        """Return flattened target aux hidden states."""
        target_hidden = extra_inputs.target_hidden_states
        if target_hidden is None:
            raise RuntimeError('DFlash requires target aux hidden states from the main model.')
        if target_hidden.dim() == 3:
            target_hidden = target_hidden[0]
        if target_hidden.dim() != 2:
            raise RuntimeError(f'DFlash expected target hidden states with shape [N, H], got {target_hidden.shape}.')
        return target_hidden

    def _context_lengths(self, model_inputs: ModelInputs, extra_inputs: ARSpecExtraInputs):
        """Resolve committed context lengths visible to DFlash."""
        context_lengths = model_inputs.seq_length
        if extra_inputs.num_rejected_tokens is not None:
            context_lengths = context_lengths - extra_inputs.num_rejected_tokens.to(context_lengths)
        return context_lengths

    def _query_start_positions(self, model_inputs: ModelInputs, context_lengths: torch.Tensor):
        """Resolve DFlash query start positions without ragged compaction.

        Decode verifier inputs are fixed-width ``[batch, max_q_seqlen]``
        blocks, while prefill inputs are packed by their real per-request
        lengths.  In both cases the draft context materialization may write
        rejected tail positions into KV cache, but subsequent draft queries
        expose only the accepted prefix through ``history_lengths`` and these
        query positions.  Use fixed-size gather/index-select arithmetic instead
        of compacting position ids with boolean indexing/nonzero.
        """
        query_history = model_inputs.history_lengths + context_lengths
        target_position_ids = model_inputs.target_position_ids
        if target_position_ids is None:
            return query_history
        if target_position_ids.dim() == 2 and target_position_ids.size(0) == 1:
            target_position_ids = target_position_ids[0]
        if target_position_ids.dim() != 1:
            raise RuntimeError('DFlash supports only 1D target_position_ids for draft query positioning, '
                               f'got shape={tuple(target_position_ids.shape)}.')

        last_offsets = context_lengths.clamp_min(1) - 1
        if model_inputs.is_decoding:
            batch_size = model_inputs.seq_length.numel()
            query_len = model_inputs.max_q_seqlen
            target_position_ids = target_position_ids.reshape(batch_size, query_len)
            last_positions = target_position_ids.gather(1, last_offsets[:, None]).squeeze(1)
        else:
            starts = model_inputs.seq_length.cumsum(0) - model_inputs.seq_length
            last_positions = target_position_ids.index_select(0, starts + last_offsets)
        return last_positions + 1

    def _build_query_inputs(self,
                            model_inputs: ModelInputs,
                            context_lengths: torch.Tensor,
                            next_token_ids: torch.Tensor,
                            *,
                            query_start_positions: torch.Tensor | None = None):
        """Build one DFlash query block per request: [next, mask, ...]."""
        batch_size = model_inputs.seq_length.numel()
        query_len = self.num_speculative_tokens + 1
        query_ids = model_inputs.input_ids.new_full((batch_size, query_len), int(self.specdecode_config.mask_token_id))
        query_ids[:, 0] = next_token_ids
        query_history = model_inputs.history_lengths + context_lengths
        if query_start_positions is None:
            query_start_positions = query_history
        query_positions = query_start_positions[:, None] + torch.arange(query_len, device=query_history.device)[None, :]
        return model_inputs.clone(
            input_ids=query_ids.reshape(1, -1),
            seq_length=model_inputs.seq_length.new_full((batch_size, ), query_len),
            history_lengths=query_history,
            max_q_seqlen=query_len,
            max_kv_seqlen=model_inputs.max_kv_seqlen + query_len,
            sum_kv_seqlen=model_inputs.sum_kv_seqlen + batch_size * query_len,
            # DFlash queries are fixed-size speculative blocks over paged
            # context.  Mark them as decoding so FA3 reads the block table
            # directly instead of flattening the full KV history as prefill.
            is_decoding=True,
            target_hidden_states=None,
            target_position_ids=query_positions.reshape(1, -1),
            target_inputs_embeds=None,
            # These identities belong to the target's recurrent state, not
            # the stateless draft. Inheriting them also changes graph mode
            # relative to the draft's stateless warmup inputs.
            state_offsets=None,
            ssm_state_meta=None,
            ssm_prefill_meta=None,
            ssm_source_state_ids=None,
        )

    @record_function('dflash_context_materialize')
    def _materialize_context(
        self,
        context_inputs: ModelInputs,
        target_hidden: torch.Tensor,
        cache_engine: CacheEngine,
        valid: torch.Tensor | None = None,
    ):
        """Project target aux hidden states into the draft KV cache."""
        if target_hidden.numel() == 0:
            return
        if context_inputs.is_dummy and context_inputs.dp_meta is not None:
            # No request state to commit. Query participation is independent.
            return
        kv_caches = cache_engine.gpu_cache
        plan = self._context_kv
        if (plan is not None and plan.fused_kernel and valid is not None
                and target_hidden.shape == (valid.numel() * context_inputs.max_q_seqlen, plan.fc_in_features)
                and target_hidden.dtype == torch.bfloat16 and plan.matches(self._draft_model(), kv_caches)):
            # Local projection only. Do not build attention or target DP/SSM metadata.
            return plan.run(self._draft_model(), context_inputs, target_hidden, valid, cache_engine.cache_config)
        context_inputs = prepare_context_inputs(context_inputs)
        ctx_mgr = self.model.ctx_mgr
        with step_ctx_manager(ctx_mgr):
            context = ctx_mgr.build_context(
                inputs=context_inputs,
                model_config=self.specdecode_config.model_config,
                cache_config=cache_engine.cache_config,
                kv_caches=kv_caches,
            )
            with ctx_mgr.context(context):
                self._draft_model().precompute_and_store_context_kv(
                    target_hidden=target_hidden,
                    position_ids=context.position_ids.flatten(),
                    past_key_values=kv_caches,
                    attn_metadata=context.attn_metadata,
                    max_q_seqlen=context_inputs.max_q_seqlen,
                )

    def _prepare_context_materialization(self, model_inputs: ModelInputs, extra_inputs: ARSpecExtraInputs):
        """Build inputs and target states for DFlash context K/V
        materialization."""
        target_hidden = self._flatten_target_hidden(extra_inputs)
        context_lengths = self._context_lengths(model_inputs, extra_inputs)
        if model_inputs.is_decoding:
            layout = getattr(extra_inputs, 'verification_layout', None)
            if layout is not None:
                # The target produced no hidden states for unverified
                # suffixes. Materialize precisely the packed query ranges;
                # rejected trial KV is hidden by the committed history.
                context_inputs = model_inputs.clone(
                    input_ids=(layout.context_ids if layout.context_ids is not None
                               else layout.pack_tokens(model_inputs.input_ids)),
                    seq_length=(layout.context_lengths if layout.context_lengths is not None else layout.verified + 1),
                    is_decoding=False,
                    target_hidden_states=None,
                    target_inputs_embeds=None,
                    state_offsets=None,
                    ssm_state_meta=None,
                    ssm_prefill_meta=None,
                    ssm_source_state_ids=None)
                starts = self._query_start_positions(model_inputs, context_lengths)
                return context_inputs, target_hidden, context_lengths, starts
            # The decode verifier always provides a fixed speculative block.
            # Avoid compacting per-row accepted prefixes with boolean indexing:
            # that lowers to aten::nonzero and forces cudaStreamSynchronize.
            # Instead write the full verifier block into the draft KV cache and
            # expose only accepted prefixes through the next query's
            # history_lengths/query positions.
            query_start_positions = self._query_start_positions(model_inputs, context_lengths)
            context_inputs = model_inputs.clone(
                is_decoding=False,
                target_hidden_states=None,
                target_inputs_embeds=None,
                state_offsets=None,
                ssm_state_meta=None,
                ssm_prefill_meta=None,
                ssm_source_state_ids=None,
            )
            return context_inputs, target_hidden, context_lengths, query_start_positions

        # Prefill inputs are already packed by ``model_inputs.seq_length``.
        # Avoid ragged accepted-prefix compaction here as well: boolean indexing
        # lowers through ``aten::nonzero`` and can synchronize the CUDA stream.
        # It is safe to materialize the full prefill block; if a caller carries
        # shorter ``context_lengths`` (for example from rejected speculative
        # tails), subsequent query history/positions expose only the committed
        # prefix.
        query_start_positions = self._query_start_positions(model_inputs, context_lengths)
        context_inputs = model_inputs.clone(
            is_decoding=False,
            target_hidden_states=None,
            target_inputs_embeds=None,
            state_offsets=None,
            ssm_state_meta=None,
            ssm_prefill_meta=None,
            ssm_source_state_ids=None,
        )
        return context_inputs, target_hidden, context_lengths, query_start_positions

    def _prefill_windows(self, inputs, hidden, cache_engine):
        from ...model_inputs import StepContext
        from ..swa import install_aliases, materialize, ring_from
        model = self._draft_model()
        cache = cache_engine.gpu_cache
        ring = ring_from(cache_engine.cache_config)
        plan = self._context_kv
        if plan is None or not plan.matches(model, cache):
            # Rebuild on demand: graph reset after a weight update clears the
            # plan, and runners without prefill warmup never re-capture it.
            from .context_kv import ContextKV
            if not ContextKV.weights_supported(model, cache):
                raise RuntimeError('DFlash2 SWA requires fused context KV weights')
            plan = self._context_kv = ContextKV(model, cache)
        _, pos = StepContext.get_mask_and_position_ids(inputs)
        with record_function('dflash_swa_prefill'):
            materialize(model, cache, hidden, pos, inputs.draft_windows, ring)
            pool = getattr(cache_engine.cache_config, 'draft_swa', None)
            if pool is not None:
                if self._draft_aliases is None:
                    self._draft_aliases = hidden.new_full((pool.slots, ring.pages, 2), -1, dtype=torch.long)
                install_aliases(self._draft_aliases, inputs.draft_windows)

    def materialize_context(
        self,
        model_inputs: ModelInputs,
        extra_inputs: ARSpecExtraInputs,
        cache_engine: CacheEngine,
    ):
        """Materialize DFlash context K/V without running the mask-query
        draft."""
        if cache_engine is None:
            raise RuntimeError('DFlash requires a draft cache engine for context K/V materialization.')

        context_inputs, target_hidden, context_lengths, _ = self._prepare_context_materialization(
            model_inputs, extra_inputs)
        if getattr(getattr(cache_engine, 'cache_config', None), 'draft_swa', None) and not model_inputs.is_dummy:
            if not model_inputs.is_decoding:
                self._prefill_windows(context_inputs, target_hidden, cache_engine)
            elif model_inputs.state_offsets is not None:
                from ..swa import remap, ring_from
                ring = ring_from(cache_engine.cache_config)
                self._materialize_context(
                    remap(context_inputs, model_inputs.state_offsets, self._draft_aliases, ring),
                    target_hidden,
                    cache_engine,
                    context_lengths,
                )
            else:
                self._materialize_context(context_inputs, target_hidden, cache_engine)
        else:
            self._materialize_context(context_inputs, target_hidden, cache_engine)

    def _project_masks(self, hidden_states, batch, length):
        """Project only the mask positions, excluding the anchor of each
        block."""
        width = hidden_states.size(-1)
        masks = hidden_states.reshape(batch, length + 1, width)[:, 1:].reshape(1, batch * length, width)
        with record_function('dflash_shared_head'):
            logits = self.get_logits(masks)[0]
        return masks.view(batch, length, width), logits.reshape(batch, length, -1)

    def profile_head(self, hidden_states, batch, length):
        """Time the shared head and owner-only selection outside the draft
        graph."""
        owner = get_tp_world_rank('attn')[1] == 0
        anchors = hidden_states.new_zeros(batch, dtype=torch.long)
        temperature = hidden_states.new_ones(batch, dtype=torch.float32)
        greedy = hidden_states.new_ones(batch, dtype=torch.bool)

        def project():
            # The projection contains TP collectives even on non-owner ranks.
            return self._project_masks(hidden_states, batch, length)

        project()
        projection = median_latency(project)
        # Keep just one set of logits alive during selector profiling.
        masks, logits = project()
        if not owner:
            return projection, 0.

        # Selection runs after trimming the EP padding to the local batch.
        def select():
            self._draft_model().select_proposal(
                masks, logits, anchors, temperature, greedy, anchors, anchors,
                adaptive=self.specdecode_config.enable_adaptive_verification)

        select()
        return projection, median_latency(select)

    async def propose_block(
        self,
        model_inputs: ModelInputs,
        extra_inputs: ARSpecExtraInputs,
        cache_engine: CacheEngine,
        guided_processors: dict | None = None,
        sampling_inputs=None,
    ):
        """Run a one-shot DFlash draft proposal."""
        if guided_processors:
            raise NotImplementedError('DFlash guided decoding is not implemented yet.')
        if cache_engine is None:
            raise RuntimeError('DFlash requires a draft cache engine for context K/V materialization.')
        if extra_inputs.next_token_ids is None:
            raise RuntimeError('DFlash requires sampled next_token_ids from the target model.')

        context_inputs, target_hidden, context_lengths, query_start_positions = self._prepare_context_materialization(
            model_inputs, extra_inputs)
        query_inputs = self._build_query_inputs(model_inputs, context_lengths, extra_inputs.next_token_ids,
                                                query_start_positions=query_start_positions)

        proposal_history = query_inputs.history_lengths
        if getattr(getattr(cache_engine, 'cache_config', None), 'draft_swa', None) and not model_inputs.is_dummy:
            from ..swa import remap, ring_from
            ring = ring_from(cache_engine.cache_config)
            slots = model_inputs.state_offsets
            if model_inputs.is_decoding:
                self._materialize_context(remap(context_inputs, slots, self._draft_aliases, ring),
                                          target_hidden, cache_engine, context_lengths)
            else:
                self._prefill_windows(context_inputs, target_hidden, cache_engine)
            query_inputs = remap(query_inputs, slots, self._draft_aliases, ring)
        elif self._context_kv is not None and model_inputs.is_decoding:
            self._materialize_context(context_inputs, target_hidden, cache_engine, context_lengths)
        else:
            self._materialize_context(context_inputs, target_hidden, cache_engine)
        local_batch = model_inputs.seq_length.numel()
        active = not model_inputs.is_dummy and not (model_inputs.is_chunk and not model_inputs.is_last_chunk)
        query_inputs = prepare_query(self, query_inputs, cache_engine)
        with record_function('dflash_query_forward'):
            outputs = self._forward(query_inputs, cache_engine=cache_engine)
        batch_size = query_inputs.seq_length.numel()
        length = self.num_speculative_tokens
        # Both policies project the same EP-padded rows before discarding padding.
        mask_hidden_states, logits = self._project_masks(outputs['hidden_states'], batch_size, length)
        # Inactive ranks never consume sampling policies or publish q.
        if not active:
            return extra_inputs.next_token_ids.new_zeros(local_batch, length)
        mask_hidden_states = mask_hidden_states[:local_batch]
        logits = logits[:local_batch]
        batch_size = local_batch
        draft_model = self._draft_model()
        if hasattr(draft_model, 'select_proposal'):
            # get_logits above MUST run on all ranks for ParallelLMHead collectives.
            if get_tp_world_rank('attn')[1] != 0:
                if self.specdecode_config.enable_adaptive_verification:
                    # Only the owner fits acceptance. Peers only need a
                    # shape-compatible placeholder through merges/reindex.
                    extra_inputs.draft_features = logits.new_zeros((batch_size, length), dtype=torch.float32)
                return extra_inputs.next_token_ids.new_zeros(batch_size, length)
            if sampling_inputs is None:
                raise RuntimeError('DFlash2 selector requires owner-rank sampling policy.')
            if sampling_inputs.sequence_ids is None:
                raise RuntimeError('DFlash2 selector requires sequence identity.')
            temperature = sampling_inputs.temperature
            if temperature is None:
                temperature = logits.new_ones(batch_size, dtype=torch.float32)
            if sampling_inputs.max_top_k == 1:
                greedy = torch.ones(batch_size, device=logits.device, dtype=torch.bool)
            elif sampling_inputs.has_greedy:
                greedy = sampling_inputs.top_k == 1
            else:
                greedy = torch.zeros(batch_size, device=logits.device, dtype=torch.bool)
            with record_function('dflash2_selector'):
                adaptive = self.specdecode_config.enable_adaptive_verification
                selected = draft_model.select_proposal(
                    mask_hidden_states, logits,
                    extra_inputs.next_token_ids, temperature, greedy,
                    sampling_inputs.random_seeds, sampling_inputs.random_offsets, adaptive=adaptive)
                draft_token_ids, candidates, probs = selected[:3]
                if adaptive:
                    # Like vLLM, score each conditional distribution before
                    # that position's draw. Prefix allocation may use these
                    # current scores; the host total uses only stale scores.
                    extra_inputs.draft_features = selected[3]
            extra_inputs.proposal = CandidateProposal(
                candidates, probs, draft_token_ids.clone(), extra_inputs.next_token_ids.clone(),
                proposal_history[:local_batch].clone(),
                torch.full((batch_size,), not model_inputs.is_dummy, device=logits.device, dtype=torch.bool),
                sequence_ids=sampling_inputs.sequence_ids.clone())
            return draft_token_ids
        draft_token_ids = logits.argmax(dim=-1).view(batch_size, length)
        return draft_token_ids[:local_batch]

    async def propose(self,
                      model_inputs: ModelInputs,
                      extra_inputs: ARSpecExtraInputs,
                      sampling_inputs,
                      proposal_ctx: ProposalContext | None = None):
        """Produce all DFlash draft tokens in one block proposal."""
        if proposal_ctx is None:
            raise RuntimeError('DFlash requires ProposalContext with a draft cache engine.')
        orig_processors = self.guided_helper.get_processors(
            sampling_inputs.session_ctx if sampling_inputs else None,
            sampling_inputs.response_formats if sampling_inputs else None)
        # AV reserves the guided rows on the target. Keep the draft's
        # proposal distribution intact for rejection sampling.
        if orig_processors and not self.specdecode_config.enable_adaptive_verification:
            raise NotImplementedError('DFlash guided decoding is not implemented yet.')

        extra_inputs.proposal = None
        extra_inputs.draft_features = None
        plan = model_inputs.dp_meta.block_plan if model_inputs.dp_meta is not None else None
        skip_query = (not plan.run_query if plan is not None else
                      model_inputs.is_dummy or (model_inputs.is_chunk and not model_inputs.is_last_chunk))
        if skip_query:
            self.materialize_context(model_inputs, extra_inputs, proposal_ctx.cache_engine)
            output_draft_ids = model_inputs.input_ids.new_zeros(model_inputs.seq_length.size(0),
                                                                self.num_speculative_tokens)
        else:
            kwargs = dict(sampling_inputs=sampling_inputs) if hasattr(self._draft_model(), 'select_proposal') else {}
            output_draft_ids = await self.propose_block(model_inputs, extra_inputs, proposal_ctx.cache_engine, **kwargs)

        return ARSpecExtraInputs(
            output_draft_token_ids=output_draft_ids,
            draft_features=extra_inputs.draft_features,
            next_token_ids=extra_inputs.next_token_ids,
            num_rejected_tokens=extra_inputs.num_rejected_tokens,
            output_token_ids=extra_inputs.output_token_ids,
            logprobs=extra_inputs.logprobs,
            proposal=extra_inputs.proposal,
        )

    async def get_outputs(self,
                    model_outputs: dict[str, torch.Tensor],
                    model_inputs: ModelInputs,
                    extra_inputs: ARSpecExtraInputs = None,
                    guided_processors: dict | None = None):
        """Get DFlash draft outputs."""
        raise NotImplementedError('DFlash requires the block-proposal hook; the autoregressive draft loop is invalid '
                                  'because context K/V must be materialized before a one-shot mask query forward.')
