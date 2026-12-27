# Copyright (c) OpenMMLab. All rights reserved.

from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist
from torch.profiler import record_function

from lmdeploy.utils import get_logger

from ..backends import get_backend
from ..config import BackendConfig, CacheConfig, MiscConfig, ModelConfig, SpecDecodeConfig
from ..distributed import DistContext, get_dist_manager
from ..engine.cache_engine import CacheEngine, StateCacheEngine
from ..engine.cache_engine.collector import collect_block_cache_requests
from ..engine.cache_engine.plan import build_block_cache_plan
from ..engine.logits_process import FusedLogitsProcessor, SamplingInputs, _torch_topk
from ..engine.model_agent.agent import BatchedLogProbs
from ..model_inputs import DPMeta, ModelInputs
from ..strategies.ar_spec.model_agent import ARSpecExtraInputs
from ..strategies.base.model_agent import ExtraInputs
from .base import BaseSpecModelAgent
from .guided_spec_helper import GuidedSpecHelper
from .proposers.base import (
    ProposalContext,
    ProposalMethod,
    build_specdecode_proposer,
)
from .reject_sampler import RejectionSampler

if TYPE_CHECKING:
    pass

logger = get_logger('lmdeploy')

# Fields that hold a single scalar value shared across the expanded batch.
_SCALAR_FIELDS = frozenset({
    'max_top_k', 'has_greedy', 'min_top_p', 'max_num_logprobs',
    'max_repetition_ngram_size',
})
# Fields that are global (not per-batch-element) and should not be
# repeated when expanding sampling inputs.
_GLOBAL_FIELDS = frozenset({
    'session_to_cleanup',
})


def _expand_sampling_inputs(sampling_inputs: SamplingInputs, num_tokens: int) -> SamplingInputs:
    """Expand per-batch SamplingInputs to per-token by repeating each batch
    element num_tokens times via repeat_interleave.

    Args:
        sampling_inputs: SamplingInputs with batch_size elements.
        num_tokens: Number of tokens per batch element.

    Returns:
        New SamplingInputs with batch_size * num_tokens elements.
    """
    if num_tokens == 1:
        return sampling_inputs

    from dataclasses import fields
    out_dict = {}
    for f in fields(sampling_inputs):
        k = f.name
        v = getattr(sampling_inputs, k)
        if isinstance(v, torch.Tensor):
            v = v.repeat_interleave(num_tokens, dim=0)
            if k == 'random_offsets':
                # Each token position needs a different offset for
                # reproducible but distinct random sampling
                arange = torch.arange(num_tokens, device=v.device)
                v = v + arange.repeat(sampling_inputs.batch_size)
            elif k == 'num_ignore_eos':
                v = v - torch.arange(num_tokens, device=v.device).repeat(sampling_inputs.batch_size)
        elif k in _SCALAR_FIELDS or k in _GLOBAL_FIELDS:
            pass
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == sampling_inputs.batch_size:
            v = np.repeat(v, num_tokens, axis=0)
        elif isinstance(v, (list, tuple)) and len(v) == sampling_inputs.batch_size:
            v = type(v)(_item for elem in v for _item in [elem] * num_tokens)
        out_dict[k] = v

    out_dict['batch_size'] = sampling_inputs.batch_size * num_tokens
    return SamplingInputs(**out_dict)


class SpecModelAgent(BaseSpecModelAgent):
    """Speculative model agent."""

    def __init__(
        self,
        specdecode_config: SpecDecodeConfig,
        backend_config: BackendConfig,
        inputs_strategy,
        agent_strategy,
        misc_config: MiscConfig,
        dist_ctx: DistContext,
        device: str = 'cuda',
        guided_decoding_manager=None,
    ):
        super().__init__(specdecode_config,
                         backend_config,
                         inputs_strategy,
                         agent_strategy,
                         misc_config,
                         dist_ctx,
                         device,
                         )

        self.guided_helper = GuidedSpecHelper(guided_decoding_manager)
        self.rejection_sampler = RejectionSampler(backend_config.device_type)
        self.proposer = build_specdecode_proposer(specdecode_config, device=device)
        self.proposer.model_loader_extra_config = backend_config.model_loader_extra_config
        from ..models.deepseek_v41.dspark_av import maybe_build_dspark_av
        self.adaptive_verification = maybe_build_dspark_av(specdecode_config, self.cache_config, device, dist_ctx)
        self.proposer.guided_helper = self.guided_helper

        # make dummy meta
        self.make_dummy_meta = self.inputs_strategy.create_make_dummy_meta(self.model_config)
        self._draft_probs_scratch = None

    @staticmethod
    def _shift_packed_prefill_inputs(input_tensor: torch.Tensor,
                                     seq_length: torch.Tensor,
                                     next_token_ids: torch.Tensor,
                                     replacement_indices: torch.Tensor | None =
                                     None) -> torch.Tensor:
        """Shift each packed request independently for EAGLE prefill.

        Target states at token ``t`` are paired with the input for token
        ``t + 1``. Packed requests must be shifted within their own boundaries.
        During verification, ``replacement_indices`` identifies the row that
        receives each request's replacement or bonus token.
        """
        if input_tensor.dim() not in (2, 3):
            raise ValueError(
                f'packed prefill shift expects [1, T] or [1, T, H], got '
                f'{tuple(input_tensor.shape)}')
        shifted = input_tensor.clone()
        if replacement_indices is not None:
            if replacement_indices.numel() != seq_length.numel():
                raise ValueError(
                    'replacement_indices must contain one entry per packed '
                    'request')
        last_indices = seq_length.cumsum(0) - 1
        shifted[:, :-1] = input_tensor[:, 1:]
        # Restore request boundaries before writing replacement tokens. This
        # matters when verification replaces a position before the true end.
        shifted[:, last_indices] = input_tensor[:, last_indices]
        write_indices = (
            last_indices
            if replacement_indices is None else replacement_indices)
        shifted[:, write_indices] = next_token_ids
        return shifted

    @contextmanager
    def draft_context(self):
        """Draft-local dist context."""
        dist_mgr = get_dist_manager()
        with dist_mgr.context(self.draft_dist_ctx):
            yield

    def set_cache_config(self, cache_config: CacheConfig):
        """Set all cache config."""
        self.cache_config = cache_config

    def set_model_config(self, model_config: ModelConfig):
        """Set model config."""
        self.model_config = model_config
        self.specdecode_config.model_config = model_config
        if model_config is not None:
            # make dummy meta
            self.make_dummy_meta = self.inputs_strategy.create_make_dummy_meta(self.model_config)

    def build_model(self, empty_init: bool, target_model=None, build_model_ctx=None):
        """Build draft model."""
        with self.draft_context():
            self.proposer.build_model(empty_init, target_model=target_model, build_model_ctx=build_model_ctx)
            from ..models.deepseek_v41.dspark import alloc_dspark_draft_probs_scratch
            alloc_dspark_draft_probs_scratch(self)
            if hasattr(self.proposer.model, 'select_proposal'):
                from lmdeploy.pytorch.distributed import get_tp_world_rank
                if get_tp_world_rank('attn')[1] == 0:
                    # Reserve dense verification scratch before cache-memory profiling.
                    self._draft_probs_scratch = torch.empty(
                        self.cache_config.max_batches, self.num_spec_tokens, self.model_config.vocab_size,
                        dtype=torch.float32, device=self.device)
                    if not self.backend_config.eager_mode:
                        from lmdeploy.pytorch.backends.cuda.graph_runner.runner import _get_capture_batch_size_impl
                        from lmdeploy.pytorch.models.qwen3_dflash2 import DFlash2SelectorGraph
                        buckets = (self.cache_config.cudagraph_capture_batch_sizes
                                   or _get_capture_batch_size_impl(self.cache_config.max_batches))
                        draft = self.proposer.model
                        for batch in buckets:
                            draft.selector_graphs[batch] = DFlash2SelectorGraph(
                                draft.candidate_selector, batch, self.num_spec_tokens, self.model_config.hidden_size,
                                self.model_config.vocab_size, self.model_config.dtype,
                                target_model.lm_head.weight.dtype,
                                self.device)

    def build_graph_runner(self):
        """Build graph runner."""
        with self.draft_context():
            backend = get_backend()
            self.proposer.model = backend.build_graph_runner(self.proposer.model,
                                                             model_config=self.model_config,
                                                             cache_config=self.cache_config,
                                                             backend_config=self.backend_config,
                                                             device=self.device)

    def build_cache_plan(self, cache_config: CacheConfig | None) -> int:
        """Build and retain the rank-local draft cache plan."""
        if cache_config is None:
            self.block_cache_plan = None
            return 0
        with self.draft_context():
            draft_tp = self.draft_dist_ctx.dist_config.attn_tp
            cache_request_model = self.proposer.model
            # Ray may recollect plans after the model has been graph-wrapped.
            if not isinstance(cache_request_model, torch.nn.Module):
                cache_request_model = cache_request_model.get_model()
            request_collector = partial(collect_block_cache_requests, cache_request_model)
            self.block_cache_plan = build_block_cache_plan(
                self.model_config,
                cache_config,
                draft_tp,
                request_collector=request_collector,
            )
            return self.block_cache_plan.logical_block_nbytes

    def build_cache_engine(self, cache_stream: torch.cuda.Stream):
        """Build cache engine."""
        if self.cache_config is not None:
            with self.draft_context():
                draft_tp = self.draft_dist_ctx.dist_config.attn_tp
                self.cache_engine = CacheEngine(self.cache_config,
                                                rank=0 if draft_tp == 1 else self.dist_ctx.rank,
                                                tp_rank=self.draft_dist_ctx.attn_tp_group.rank,
                                                cache_stream=cache_stream,
                                                block_cache_plan=self.block_cache_plan)
                if self.cache_config.states_shapes:
                    self.state_cache_engine = StateCacheEngine(self.cache_config, self.model_config)
                    self.cache_engine.state_cache_engine = self.state_cache_engine

    def _build_dp_meta_from_main(self, input_ids: torch.Tensor, dp_meta: DPMeta | None):
        """Build DP meta for draft inputs after MTP input shifting."""
        if dp_meta is None:
            return None

        all_num_tokens = dp_meta.dp_draft_num_tokens
        if all_num_tokens is None:
            return dp_meta

        all_num_tokens = list(all_num_tokens)
        with self.draft_context():
            draft_dp_meta = DPMeta.build(input_ids.numel(), all_num_tokens)
        draft_dp_meta.dp_batches = dp_meta.dp_batches
        draft_dp_meta.dp_is_decoding = dp_meta.dp_is_decoding
        return draft_dp_meta

    def _prepare_inputs_from_main(self, model_inputs: ModelInputs, extra_inputs: ExtraInputs):
        """Update inputs from main model inputs."""
        next_token_ids = extra_inputs.next_token_ids
        if model_inputs.is_chunk and not model_inputs.is_last_chunk:
            # Complete the MTP row at the target boundary using the next known
            # prompt token. The chunk planner keeps multimodal spans with their
            # preceding row, so this lookahead has an ordinary token embedding.
            assert model_inputs.prefill_next_token_ids is not None
            next_token_ids = model_inputs.prefill_next_token_ids
        last_token_indices = extra_inputs.last_token_indices
        replacement_indices = last_token_indices if model_inputs.is_decoding else None
        input_ids = self._shift_packed_prefill_inputs(
            model_inputs.input_ids, model_inputs.seq_length, next_token_ids, replacement_indices)
        target_inputs_embeds = extra_inputs.target_inputs_embeds
        if target_inputs_embeds is not None:
            target_inputs_embeds = self._shift_packed_prefill_inputs(
                target_inputs_embeds, model_inputs.seq_length,
                self.proposer.embed_input_ids(next_token_ids), replacement_indices)

        # Keep draft model local decoding state; DP-global state stays in dp_meta.
        is_decoding = model_inputs.is_decoding
        dp_meta = self._build_dp_meta_from_main(input_ids, model_inputs.dp_meta)

        new_model_inputs = ModelInputs(
            input_ids=input_ids,
            seq_length=model_inputs.seq_length,
            max_kv_seqlen=model_inputs.max_kv_seqlen,
            max_q_seqlen=model_inputs.max_q_seqlen,
            sum_kv_seqlen=model_inputs.sum_kv_seqlen,
            history_lengths=model_inputs.history_lengths.clone(),
            block_offsets=model_inputs.block_offsets,
            num_ignored_history=model_inputs.num_ignored_history,
            is_decoding=is_decoding,
            target_hidden_states=extra_inputs.target_hidden_states,
            target_position_ids=extra_inputs.target_position_ids,
            target_inputs_embeds=target_inputs_embeds,
            mrope_pos_ids=model_inputs.mrope_pos_ids,
            is_chunk=model_inputs.is_chunk,
            is_first_chunk=model_inputs.is_first_chunk,
            is_last_chunk=model_inputs.is_last_chunk,
            is_dummy=model_inputs.is_dummy,
            dp_meta=dp_meta,
        )

        # update if dp > 1
        if dp_meta is not None:
            if new_model_inputs.global_is_decoding():
                padding_batch_size = max(dp_meta.dp_batches)
                meta = self.proposer.model.get_meta()
                meta.padding_batch_size = padding_batch_size
            new_model_inputs = self.proposer.model.update_inputs(new_model_inputs)

        new_extra_inputs = extra_inputs.clone(
            target_hidden_states=None,
            target_inputs_embeds=None,
            target_position_ids=None,
            last_token_indices=last_token_indices,
        )
        return new_model_inputs, new_extra_inputs

    async def _rejection_sampling(self, model_inputs: ModelInputs, extra_inputs: ARSpecExtraInputs,
                                  sampling_inputs: SamplingInputs):
        """Do rejection sampling."""

        @torch.inference_mode()
        def __compute_logprobs(raw_logprobs: torch.Tensor, token_ids: torch.LongTensor,
                               max_num_logprobs: int):
            """Compute logprobs."""
            if raw_logprobs is None or max_num_logprobs <= 0:
                return None

            indices = token_ids.reshape(-1, 1)
            # Compute top-k before restoring AV rows. Never expand the
            # complete vocabulary to the padded rectangular verification width.
            top_vals, top_ids = _torch_topk(raw_logprobs, max_num_logprobs, dim=-1)
            if layout is None:
                selected = raw_logprobs.gather(1, indices.clamp_min(0))
            else:
                rows = layout.restore.flatten()
                selected = raw_logprobs[rows, indices.flatten().clamp_min(0)][:, None]
                top_vals = top_vals.index_select(0, rows)
                top_ids = top_ids.index_select(0, rows)
            result = BatchedLogProbs(vals=torch.cat([selected, top_vals], dim=-1),
                                     indices=torch.cat([indices, top_ids], dim=-1).int())
            result.mask_invalid_(indices.flatten() < 0)
            return result

        target_logits = extra_inputs.target_logits
        batch_size = model_inputs.seq_length.size(0)
        num_rejected_tokens = torch.zeros_like(model_inputs.seq_length)
        last_token_indices = model_inputs.seq_length.cumsum(0) - 1

        if model_inputs.is_dummy:
            # skip rejection sampling for dummy inputs
            next_token_ids = model_inputs.input_ids.new_zeros(batch_size)
            output_len = 1 + self.num_spec_tokens if model_inputs.is_decoding else 1
            output_token_ids = model_inputs.input_ids.new_zeros(batch_size, output_len)
            new_extra_inputs = extra_inputs.clone(
                next_token_ids=next_token_ids,
                last_token_indices=last_token_indices,
                num_rejected_tokens=num_rejected_tokens,
                output_token_ids=output_token_ids,
                target_logits=None,  # clear for next step
                logprobs=None,
                )
            return new_extra_inputs

        layout = getattr(extra_inputs, 'verification_layout', None)
        guided_helper = self.guided_helper
        guided_helper.cleanup_sessions(sampling_inputs.session_to_cleanup)
        guided_processors = guided_helper.get_processors(
            sampling_inputs.session_ctx, sampling_inputs.response_formats)
        from ..models.deepseek_v41.dspark_av import expand_spec_sampling_inputs, try_pure_greedy_rejection_sample
        if (fast_greedy := try_pure_greedy_rejection_sample(
                self, model_inputs, extra_inputs, sampling_inputs, layout, guided_processors)) is not None:
            return fast_greedy
        num_expand_sampling = 1 if not model_inputs.is_decoding else self.num_spec_tokens + 1
        expanded_sampling_inputs = expand_spec_sampling_inputs(
            sampling_inputs, num_expand_sampling, layout if model_inputs.is_decoding else None,
            extra_inputs.output_draft_token_ids if model_inputs.is_decoding else None, _expand_sampling_inputs)

        if model_inputs.is_decoding:
            if guided_processors:
                if layout is not None:
                    raise NotImplementedError('Adaptive verification does not support packed guided decoding.')
                # Position-serial grammar mask via forked matchers;
                # original matchers are NOT modified.
                processed_logits, raw_logprobs = await self._guided_spec_logits_process(
                    target_logits, expanded_sampling_inputs, guided_helper,
                    guided_processors, batch_size, num_expand_sampling,
                    draft_token_ids=extra_inputs.output_draft_token_ids)
            else:
                logits_processor = FusedLogitsProcessor(
                    expanded_sampling_inputs,
                    logprobs_mode=self.misc_config.logprobs_mode,
                )
                processed_logits, raw_logprobs = await logits_processor(target_logits)

            if layout is None:
                processed_logits = processed_logits.view(batch_size, num_expand_sampling, -1)
            sampler_kwargs = {}
            if extra_inputs.proposal is not None:
                extra_inputs.proposal.validate(extra_inputs.output_draft_token_ids,
                                              model_inputs.input_ids.reshape(batch_size, -1),
                                              model_inputs.history_lengths, sampling_inputs.sequence_ids)
                if expanded_sampling_inputs.max_top_k != 1:
                    sampler_kwargs['draft_probs'] = extra_inputs.proposal.dense(
                        processed_logits.size(-1), getattr(self, '_draft_probs_scratch', None))
            elif getattr(extra_inputs, 'draft_probs', None) is not None and expanded_sampling_inputs.max_top_k != 1:
                sampler_kwargs['draft_probs'] = extra_inputs.draft_probs.contiguous()
            else:
                from .dflash_utils import is_dflash2
                if is_dflash2(getattr(getattr(self.specdecode_config, 'model_config', None), 'hf_config', None)):
                    raise RuntimeError('DFlash2 verification is missing its matching proposal q.')
            if layout is not None:
                sampler_kwargs.update(layout=layout, request_inputs=sampling_inputs)
            output_token_ids, num_rejected_tokens, next_token_ids = (
                self.rejection_sampler(
                    processed_logits,
                    extra_inputs.output_draft_token_ids,
                    expanded_sampling_inputs,
                    **sampler_kwargs,
                ))
            last_token_indices = (layout.offsets[:-1] + (self.num_spec_tokens - num_rejected_tokens).clamp_min(0)
                                  if layout is not None else last_token_indices - num_rejected_tokens)

            # Guided: accept final tokens on original matchers.
            # Forked matchers were used during processing, so originals are still
            # at pre-step state.  Accept rejection-sampled output + bonus token
            # to bring originals to the correct state for the next step.
            await guided_helper.accept_rejection_sampled_tokens(
                guided_processors,
                num_rejected_tokens,
                output_token_ids,
                next_token_ids,
                self.num_spec_tokens,
            )
        else:
            # Prefill path — handle guided decoding manually (same pattern as
            # the decode path) to keep accept_token in asyncio.to_thread and
            # avoid the double-accept bug that occurs when
            # FusedLogitsProcessor.sampling() also calls accept_token.
            logits_processor = FusedLogitsProcessor(
                expanded_sampling_inputs,
                logprobs_mode=self.misc_config.logprobs_mode,
            )
            if model_inputs.is_chunk and not model_inputs.is_last_chunk:
                # dummy output, no need to sampling or compute logprobs for non-last chunk
                next_token_ids = num_rejected_tokens
                output_token_ids = num_rejected_tokens.unsqueeze(-1)
                raw_logprobs = None
            else:
                bonus_logits, raw_logprobs = await logits_processor(target_logits)
                # Apply guided bitmask (no fork needed — single position)
                guided_bitmask = await guided_helper.prepare_bitmask(bonus_logits, guided_processors)
                guided_helper.apply_bitmask(bonus_logits, guided_bitmask)
                if (guided_processors and raw_logprobs is not None
                        and self.misc_config.logprobs_mode == 'processed_logprobs'):
                    raw_logprobs = logits_processor.processed_logprobs(bonus_logits)
                next_token_ids = logits_processor.sampling(bonus_logits)  # [batch_size]
                output_token_ids = next_token_ids.unsqueeze(-1)
                # Accept the sampled token on original grammar matchers
                await guided_helper.accept_rejection_sampled_tokens(
                    guided_processors,
                    torch.zeros(next_token_ids.shape,
                                dtype=next_token_ids.dtype),
                    output_token_ids,
                    next_token_ids,
                    0,  # num_spec_tokens=0, only bonus accepted
                )

        logprobs = __compute_logprobs(raw_logprobs, output_token_ids, sampling_inputs.max_num_logprobs)

        new_extra_inputs = extra_inputs.clone(
            next_token_ids=next_token_ids,
            last_token_indices=last_token_indices,
            num_rejected_tokens=num_rejected_tokens,
            output_token_ids=output_token_ids,
            target_logits=None,  # clear for next step
            logprobs=logprobs,
            proposal=None,  # consumed; proposer must publish a fresh distribution
            draft_probs=None, verification_layout=None,
        )
        return new_extra_inputs

    async def _guided_spec_logits_process(
        self,
        target_logits: torch.Tensor,
        expanded_sampling_inputs: SamplingInputs,
        guided_helper: GuidedSpecHelper,
        guided_processors: dict,
        batch_size: int,
        num_expand: int,
        draft_token_ids: torch.LongTensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply position-serial grammar mask to target logits for spec decode.

        Uses forked GrammarMatchers so that the original matchers are NOT
        modified.  The caller is responsible for accepting the final tokens
        on the original matchers after rejection sampling.

        All ``num_expand`` positions (including the bonus position) are masked.
        """
        logits_processor = FusedLogitsProcessor(
            expanded_sampling_inputs,
            logprobs_mode=self.misc_config.logprobs_mode,
        )
        scores, raw_logprobs = await logits_processor(target_logits)

        if not guided_processors:
            return scores, raw_logprobs

        scores_3d = scores.view(batch_size, num_expand, -1)
        await guided_helper.apply_serial_bitmask(
            scores_3d, guided_processors, draft_token_ids, self.num_spec_tokens)

        scores = scores_3d.view(batch_size * num_expand, -1)
        if raw_logprobs is not None and self.misc_config.logprobs_mode == 'processed_logprobs':
            raw_logprobs = logits_processor.processed_logprobs(scores)
        return scores, raw_logprobs

    def _forward_impl(self, inputs: ModelInputs):
        """Forward impl."""
        with self.draft_context():
            output = self.proposer._forward(inputs, cache_engine=self.cache_engine)
        return output

    async def async_sampling_logits(self, model_inputs: ModelInputs, extra_inputs: ARSpecExtraInputs,
                                    sampling_inputs: SamplingInputs):
        """Sample target logits and run rejection sampling."""
        with record_function('spec_rejection_sampling'):
            return await self._rejection_sampling(model_inputs, extra_inputs, sampling_inputs)

    async def _async_autoregressive_model_forward(self, inputs: ModelInputs, extra_inputs: ARSpecExtraInputs,
                                                  sampling_inputs: SamplingInputs):
        """Default autoregressive draft model forward.

        Args:
            inputs (dict): The input data comes from _make_inputs.
        """
        def __build_dp_meta(inputs: ModelInputs):
            """Prepare for dp."""
            # update inputs for draft model
            dp_meta = inputs.dp_meta
            padding_batch_size = None
            if dp_meta is None:
                return dp_meta, None

            padding_batch_size = max(dp_meta.dp_batches)
            new_dpmeta = DPMeta.build(inputs.input_ids.numel(), dp_meta.dp_batches)
            # The first draft keeps the target's global phase. All ranks have
            # switched to single-token AR decoding before rebuilding this meta.
            new_dpmeta.dp_is_decoding = True
            return new_dpmeta, padding_batch_size

        def _update_dp_model_inputs(inputs: ModelInputs, dp_meta: DPMeta, padding_batch_size: int | None):
            if dp_meta is None:
                return inputs

            inputs.dp_meta = dp_meta
            meta = self.proposer.model.get_meta()
            meta.padding_batch_size = padding_batch_size
            logger.debug(f'SpecAgent rank={self.rank} padding_batch_size={padding_batch_size} dp_meta={dp_meta}')
            # update dp meta
            inputs = self.proposer.model.update_inputs(inputs)
            return inputs

        outputs = self._forward_impl(inputs)
        if inputs.dp_meta is None and inputs.is_chunk and not inputs.is_last_chunk:
            # DP=1 non-last chunks do not consume draft tokens, so skip the
            # remaining speculative forwards.
            output_draft_ids = inputs.input_ids.new_zeros(inputs.seq_length.size(0), self.num_spec_tokens)
        else:
            # Fork guided processors for draft model.
            draft_guided_processors = None
            orig_processors = self.guided_helper.get_processors(
                sampling_inputs.session_ctx if sampling_inputs else None,
                sampling_inputs.response_formats if sampling_inputs else None)
            if orig_processors:
                draft_guided_processors = {idx: proc.fork()
                                           for idx, proc in orig_processors.items()
                                           if not self.guided_helper.manager.is_terminated(proc)}

            loop_count = self.num_spec_tokens - 1
            draft_token_ids, model_metas, target_hidden_states = await self.proposer.get_outputs(
                outputs, inputs, extra_inputs,
                guided_processors=draft_guided_processors)
            draft_tokens_li = [draft_token_ids]
            if loop_count > 0:
                inputs = self.proposer.update_inputs_decoding(inputs, extra_inputs, draft_token_ids.transpose(0, 1),
                                                              target_hidden_states, model_metas)
                # set last_token_indices to None for decoding
                extra_inputs.last_token_indices = None
                # for dp > 1, need to update dp_meta and model inputs for next loop
                dp_meta, padding_batch_size = __build_dp_meta(inputs)
                # pad block_offsets for non-last chunks dummy run when dp>1
                if dp_meta is not None and inputs.is_chunk and not inputs.is_last_chunk:
                    inputs.block_offsets = torch.nn.functional.pad(inputs.block_offsets, (0, 1), value=0)
                for loop_idx in range(loop_count):
                    inputs = _update_dp_model_inputs(inputs, dp_meta, padding_batch_size)
                    outputs = self._forward_impl(inputs)
                    draft_token_ids, model_metas, target_hidden_states = await self.proposer.get_outputs(
                        outputs, inputs,
                        guided_processors=draft_guided_processors)
                    draft_tokens_li.append(draft_token_ids)
                    if loop_idx < loop_count - 1:
                        step_seqlens = inputs.seq_length.new_ones(inputs.seq_length.size(0))
                        inputs = inputs.step(draft_token_ids.transpose(0, 1), step_seqlens)
                        inputs.model_metas = model_metas
                        inputs.target_hidden_states = target_hidden_states
                        if inputs.target_position_ids is not None:
                            inputs.target_position_ids += 1

            output_draft_ids = torch.cat(draft_tokens_li, dim=-1)

        # create new extra inputs
        extra_inputs = ARSpecExtraInputs(
            output_draft_token_ids=output_draft_ids,
            next_token_ids=extra_inputs.next_token_ids,
            num_rejected_tokens=extra_inputs.num_rejected_tokens,
            output_token_ids=extra_inputs.output_token_ids,
            stop_pos=getattr(extra_inputs, 'stop_pos', None),
            effective_accepted=getattr(extra_inputs, 'effective_accepted', None),
            swa_stopped=getattr(extra_inputs, 'swa_stopped', None),
            logprobs=extra_inputs.logprobs,
        )
        return extra_inputs

    async def async_model_forward(
        self,
        model_inputs: ModelInputs,
        extra_inputs: ExtraInputs,
        sampling_inputs: SamplingInputs,
    ):
        """Draft model forward."""
        proposal_method = getattr(self.proposer, 'proposal_method', ProposalMethod.AUTOREGRESSIVE)
        if proposal_method == ProposalMethod.AUTOREGRESSIVE:
            draft_model_inputs, draft_extra_inputs = self._prepare_inputs_from_main(model_inputs, extra_inputs)
            return await self._async_autoregressive_model_forward(draft_model_inputs, draft_extra_inputs,
                                                                  sampling_inputs)
        if proposal_method == ProposalMethod.DIFFUSION:
            proposal_ctx = ProposalContext(
                cache_engine=self.cache_engine,
            )
            with self.draft_context():
                result = await self.proposer.propose(model_inputs, extra_inputs, sampling_inputs,
                                                     proposal_ctx=proposal_ctx)
            if getattr(result, 'draft_tokens_tp_synced', False) is True:
                result.draft_tokens_tp_synced = (
                    self.method == 'dspark' and model_inputs.is_decoding and not model_inputs.is_dummy
                    and not model_inputs.is_chunk and self._same_draft_tp_group())
            return result
        raise RuntimeError(f'Unsupported speculative proposal method: {proposal_method!r}.')

    def _same_draft_tp_group(self) -> bool:
        """Require every target TP participant to own the same draft collective."""
        target = self.dist_ctx
        draft = self.draft_dist_ctx
        group = target.attn_tp_group.gpu_group
        # build_spec_agent omits proposers on follower ranks for draft tp=1.
        return (draft.dist_config.tp == target.dist_config.tp > 1
                and draft.dist_config.attn_tp == target.dist_config.attn_tp > 1
                and group is not None and draft.attn_tp_group.gpu_group is group
                and group.size() == target.dist_config.attn_tp)
    def _build_warmup_dp_meta(self, inputs: ModelInputs):
        """Build dp_meta for warmup dummy inputs.

        During warmup all ranks use the same dummy batch size, so the local token count can be broadcast to every rank
        entry in num_tokens. Must be called inside draft_context so DPMeta.build uses the correct dist groups.
        """
        draft_dist_config = self.draft_dist_ctx.dist_config
        if draft_dist_config.dp > 1:
            num_tokens = inputs.input_ids.numel()
            batch_size = inputs.seq_length.numel()
            with self.draft_context():
                inputs.build_dp_meta([num_tokens] * draft_dist_config.world_size)
            inputs.dp_meta.dp_batches = [batch_size] * draft_dist_config.world_size
            inputs.dp_meta.dp_is_decoding = inputs.is_decoding

    def warmup(self, max_batches: int, target_model_config: ModelConfig):
        """warmup."""

        with self.draft_context():
            dist_config = self.draft_dist_ctx.dist_config
            if dist_config.dp > 1:
                dist.barrier(group=self.draft_dist_ctx.cpu_group)

            av = getattr(self, 'adaptive_verification', None)
            if av is not None:
                tp_group = getattr(self.dist_ctx, 'attn_tp_group', None)
                av.warmup(getattr(tp_group, 'cpu_group', None))
            capture_batch_sizes = self.proposer.model.get_capture_batch_sizes()
            capture_batch_sizes = sorted(capture_batch_sizes, reverse=True)

            def _make_dummy(batch_size: int,
                            is_decoding: bool,
                            max_q_seqlen: int,
                            target_hidden_size: int):
                return self.inputs_strategy.make_dummy(batch_size,
                                                       is_decoding=is_decoding,
                                                       device='cuda',
                                                       vocab_size=self.model_config.vocab_size,
                                                       max_q_seqlen=max_q_seqlen,
                                                       target_hidden_size=target_hidden_size,
                                                       target_dtype=self.model_config.dtype,
                                                       meta=self.make_dummy_meta)

            cache_engine = getattr(self, 'cache_engine', None)
            get_warmup_plan = getattr(self.proposer, 'get_warmup_plan', None)
            warmup_plan = None
            if get_warmup_plan is not None:
                warmup_plan = get_warmup_plan(max_batches,
                                              target_model_config,
                                              capture_batch_sizes,
                                              cache_engine.cache_config if cache_engine is not None else None)
            if warmup_plan is not None:
                draft_model = self.proposer._draft_model() if hasattr(self.proposer, '_draft_model') else None
                selector_graphs = getattr(draft_model, 'selector_graphs', {})
                for graph in selector_graphs.values():
                    graph.capture()
                if hasattr(draft_model, 'select_proposal'):
                    from lmdeploy.pytorch.distributed import get_tp_world_rank
                    if get_tp_world_rank('attn')[1] != 0:
                        execution = 'skipped (owner-rank only)'
                    else:
                        execution = f'CUDA graph buckets {sorted(selector_graphs)}' if selector_graphs else 'eager'
                    logger.info('DFlash2 selector execution: %s', execution)
                for case in warmup_plan.cases:
                    inputs = _make_dummy(case.batch_size,
                                         is_decoding=case.is_decoding,
                                         max_q_seqlen=case.max_q_seqlen,
                                         target_hidden_size=case.target_hidden_size)
                    self._build_warmup_dp_meta(inputs)
                    forward_inputs = self.proposer.prepare_warmup_forward(inputs, cache_engine)
                    if forward_inputs is not None:
                        self._forward_impl(forward_inputs)
                    torch.cuda.synchronize()
                return

            target_hidden_size = self.proposer.get_target_hidden_size(target_model_config)

            inputs = _make_dummy(max_batches,
                                 is_decoding=False,
                                 max_q_seqlen=1,
                                 target_hidden_size=target_hidden_size)
            self._build_warmup_dp_meta(inputs)

            # warmup prefill
            self._forward_impl(inputs)
            torch.cuda.synchronize()

            # warmup decode
            for batch_size in capture_batch_sizes:
                # decode with num_spec_tokens + 1 per seq
                inputs = _make_dummy(batch_size,
                                     is_decoding=True,
                                     max_q_seqlen=self.num_spec_tokens + 1,
                                     target_hidden_size=target_hidden_size)
                self._build_warmup_dp_meta(inputs)
                self._forward_impl(inputs)
                torch.cuda.synchronize()
                # decode 1 tokens per sequence
                inputs = _make_dummy(batch_size,
                                     is_decoding=True,
                                     max_q_seqlen=1,
                                     target_hidden_size=self.model_config.hidden_size)
                self._build_warmup_dp_meta(inputs)
                self._forward_impl(inputs)
                torch.cuda.synchronize()

    def sync_shared_target_weights(self, target_model: torch.nn.Module) -> None:
        draft = self.get_model()
        sync = getattr(draft, 'sync_shared_target_weights', None)
        if sync is None:
            return
        sync(target_model)
        self.proposer.target_model = target_model
        self.reset_runtime_state()

    def on_level2_sleep_prepare(self) -> bool:
        if not self.shares_target_weights:
            return False
        draft = self.get_model()
        if draft is None:
            return False
        draft.detach_shared_target_weights()
        self.proposer.target_model = None
        return self.allows_frozen_weight_skip() and draft._weights_materialized

    def on_cache_wakeup(self) -> None:
        if self.method == 'dspark':
            from ..models.deepseek_v41.dspark import alloc_dspark_draft_probs_scratch
            alloc_dspark_draft_probs_scratch(self)

    def release_shared_weights(self) -> None:
        if (av := getattr(self, 'adaptive_verification', None)) is not None:
            av.close()
        if self.shares_target_weights:
            self.proposer.model = None
            self.proposer.target_model = None

    def on_level2_wakeup_restore(self, target_model: torch.nn.Module) -> None:
        """Restore the pre-sleep module before rebuilding cache plans and graph runners."""
        with self.draft_context():
            draft = self.get_model()
            self.proposer.model = draft
            draft.to(device=self.device, non_blocking=False)
            draft.on_wakeup()
            self.sync_shared_target_weights(target_model)

    def reset_graph_runner(self):
        """Reset graph runner."""
        with self.draft_context():
            clear = getattr(self.get_model(), 'clear_context_materialize_graphs', None)
            if clear is not None:
                clear()
            if hasattr(self.proposer, '_draft_model'):
                for graph in getattr(self.proposer._draft_model(), 'selector_graphs', {}).values():
                    graph.graph = None
                    if hasattr(graph, 'outputs'):
                        del graph.outputs
            if self.proposer.model is not None and hasattr(self.proposer.model, 'reset'):
                self.proposer.model.reset()

    def reset_runtime_state(self):
        if (av := getattr(self, 'adaptive_verification', None)) is not None:
            av.reset_runtime_state()

    def get_model(self):
        """Get model."""
        model = self.proposer.model
        return model.get_model() if hasattr(model, 'get_model') else model
