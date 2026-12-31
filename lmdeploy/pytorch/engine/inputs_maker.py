# Copyright (c) OpenMMLab. All rights reserved.
"""Engine-loop input construction for the LMDeploy PyTorch backend.

This module converts scheduler decisions into model-agent inputs.  Most helpers
build tensor fields for full-batch ``ModelInputs``; ``InputsMakerAsync`` is the
coordinator that chooses prefill/chunk/decode work, attaches per-forward
metadata, dispatches it to the executor, and updates local running state.
"""
import asyncio
import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.profiler import record_function

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.long_context import (
    get_long_context_chunk_capacity,
    get_long_context_chunk_limit,
    has_long_context_multimodal,
    limit_long_context_checkpoint,
    plan_long_context_chunk,
    refresh_store_checkpoint_split,
    sort_long_context_multimodals,
)
from lmdeploy.pytorch.messages import MessageStatus
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta, VisionModelInputs
from lmdeploy.pytorch.strategies.ar.engine import AREngineStrategy
from lmdeploy.pytorch.strategies.ar_spec.engine import ARSpecEngineStrategy
from lmdeploy.pytorch.trace import begin_prefill, discard_prefill
from lmdeploy.trace import ENABLED as TRACE_ENABLED
from lmdeploy.utils import get_logger

from .cache_inputs import CacheCheckpointInputs, StateCacheCopyPlan
from .logits_process import SamplingInputs

if TYPE_CHECKING:
    from lmdeploy.pytorch.adapter.adapter import AdapterManager
    from lmdeploy.pytorch.messages import SchedulerSequence
    from lmdeploy.pytorch.multimodal.data_type import MultiModalInputs
    from lmdeploy.pytorch.paging import Scheduler
    from lmdeploy.pytorch.paging.block_trie.checkpoint_lifecycle import StateCheckpointLifecycle
    from lmdeploy.pytorch.paging.compact_state import SSMStateManager
    from lmdeploy.pytorch.strategies.base.engine import EngineStrategy
    from lmdeploy.pytorch.strategies.base.model_agent import ModelAgentStrategy
    from lmdeploy.pytorch.strategies.base.sampling import SamplingStrategy

    from .engine import Engine, SeqList
    from .executor import ExecutorBase

logger = get_logger('lmdeploy')


def _tensorlize_block_offsets(block_offsets, dtype=torch.int32):
    """Tensorlize block_offsets."""
    # copy on numpy is faster than torch.nn.utils.rnn.pad_sequence
    batch_size = len(block_offsets)
    max_len = max([len(off) for off in block_offsets])
    out = np.zeros((batch_size, max_len), dtype=block_offsets[0].dtype)

    for idx, off in enumerate(block_offsets):
        off_len = len(off)
        out[idx, :off_len] = off
    return torch.as_tensor(out, dtype=dtype)


def _make_state_checkpoint_copy_plan(
        pairs: Sequence[tuple[int, int]]) -> StateCacheCopyPlan | None:
    """Transpose logical owner pairs into the compact engine carrier."""
    if len(pairs) == 0:
        return None
    src_offsets, dst_offsets = zip(*pairs)
    return tuple(src_offsets), tuple(dst_offsets)


def fill_logits_indices(model_inputs: ModelInputs, messages: list['SchedulerSequence'], query_lengths: list[int]):
    """Build ordered source-hidden indices and per-sequence output rows.

    Non-final long-prefill chunks still project their final source row, but
    that row is emitted by the next chunk through ModelAgent's
    ``_prev_chunk_last_logit`` carry.
    """
    if not any(msg.logprob_start_pos >= 0 for msg in messages):
        model_inputs.logits_indices = None
        model_inputs.seq_logit_length = None
        return model_inputs

    indices = []
    row_counts = []
    base = 0
    for msg, query_len in zip(messages, query_lengths, strict=True):
        chunk_start = msg.num_history_ids
        chunk_end = chunk_start + query_len
        logprob_start = msg.logprob_start_pos
        input_end = msg.input_end_pos

        range_start = max(chunk_start, logprob_start) if logprob_start >= 0 else chunk_end
        range_end = min(chunk_end, input_end - 1)
        num_projected_rows = max(0, range_end - range_start)
        indices.extend(range(base + range_start - chunk_start, base + range_end - chunk_start))

        has_prev_chunk_logit = (logprob_start >= 0 and msg.input_start_pos < chunk_start
                                and logprob_start < chunk_start and chunk_start < input_end)
        stash_current_last_logit = (range_end == chunk_end and num_projected_rows > 0
                                    and chunk_end < input_end)
        if stash_current_last_logit:
            assert len(messages) == 1, 'long-prefill cross-chunk logit carry requires a single request'
        row_count = num_projected_rows
        if has_prev_chunk_logit:
            row_count += 1
        if stash_current_last_logit:
            row_count -= 1
        row_counts.append(row_count)
        base += query_len

    model_inputs.logits_indices = torch.tensor(indices, dtype=torch.long)
    model_inputs.seq_logit_length = torch.tensor(row_counts, dtype=torch.long)
    return model_inputs


@dataclass
class InputsMakerConfig:
    """Input maker config.

    This config is added for Dependency Injection
    """
    max_batches: int
    max_prefill_token_num: int
    role: EngineRole
    block_size: int
    kernel_block_size: int
    window_size: int
    enable_prefix_caching: bool
    prefix_cache_decode_state_interval: int
    is_ssm: bool = False
    enable_decode_checkpoints: bool = False
    dp: int = 1
    spec_decoding: bool = False
    enable_chunked_prefill: bool = False
    use_mrope: bool = False
    prefill_interval: int = 16
    enable_replayssm: bool = False
    interleaved_prefill_tokens: int = 0
    requires_single_prefill: bool = False
    dp_prefill_period: int = 0
    enable_prefill_delayer: bool = False
    prefill_delayer_max_delay_passes: int = 6
    prefill_delayer_token_usage_low_watermark: float | None = None
    prefill_delayer_min_trigger_ranks: int | None = None
    prefill_delayer_queue_min_ratio: float | None = None
    enable_metrics: bool = False
    internal_prefill_checkpoint_stride: int = 0
    engram_prefix_lookback: int = 0
    engram_prefix_pad_id: int = 0
    swa_alignment: int = 0
    swa_window_size: int = 0
    hot_swa_enabled: bool = False
    swa_allow_approx_in_exact: bool = False

    @staticmethod
    def from_engine(engine: 'Engine'):
        cache_config = engine.cache_config
        model_config = engine.model_config
        single_prefill = getattr(cache_config, 'requires_single_prefill', False)
        engine_config = engine.engine_config
        prefill_interval = engine_config.prefill_interval
        kwargs = dict()
        if prefill_interval is not None:
            if not isinstance(prefill_interval, int) or prefill_interval <= 0:
                raise ValueError('engine.engine_config.prefill_interval must be a positive int '
                                f'or None, but got {prefill_interval!r}')
            kwargs['prefill_interval'] = prefill_interval
        dp = int(getattr(getattr(engine, 'dist_config', None), 'dp', 1) or 1)
        return InputsMakerConfig(
            enable_metrics=getattr(engine.engine_config, 'enable_metrics', False),
            spec_decoding=engine.specdecode_config is not None,
            max_batches=cache_config.max_batches,
            max_prefill_token_num=cache_config.max_prefill_token_num,
            role=cache_config.role,
            block_size=cache_config.block_size,
            kernel_block_size=cache_config.kernel_block_size,
            window_size=cache_config.window_size,
            enable_prefix_caching=cache_config.enable_prefix_caching,
            prefix_cache_decode_state_interval=cache_config.prefix_cache_decode_state_interval,
            is_ssm=len(cache_config.states_shapes) > 0,
            enable_decode_checkpoints=cache_config.enable_decode_checkpoints,
            dp=dp,
            enable_chunked_prefill=engine.misc_config.enable_chunked_prefill,
            requires_single_prefill=single_prefill,
            interleaved_prefill_tokens=0 if single_prefill else max(0, _envs.interleaved_prefill_tokens),
            dp_prefill_period=(max(0, _envs.dp_prefill_period)
                               if dp > 1 and cache_config.role == EngineRole.Hybrid else 0),
            enable_prefill_delayer=getattr(engine.misc_config, 'enable_prefill_delayer', False),
            prefill_delayer_max_delay_passes=getattr(engine_config, 'prefill_delayer_max_delay_passes', 6),
            prefill_delayer_token_usage_low_watermark=getattr(
                engine_config, 'prefill_delayer_token_usage_low_watermark', None),
            prefill_delayer_min_trigger_ranks=getattr(engine.misc_config, 'prefill_delayer_min_trigger_ranks', None),
            prefill_delayer_queue_min_ratio=getattr(engine_config, 'prefill_delayer_queue_min_ratio', None),
            use_mrope=model_config.use_mrope,
            engram_prefix_lookback=getattr(model_config, 'engram_prefix_lookback', 0),
            engram_prefix_pad_id=getattr(model_config, 'engram_prefix_pad_id', 0),
            swa_alignment=getattr(cache_config, 'swa_alignment', 0),
            swa_window_size=getattr(cache_config, 'swa_window_size', 0),
            hot_swa_enabled=getattr(cache_config, 'hot_swa_enabled', False),
            swa_allow_approx_in_exact=getattr(cache_config, 'swa_allow_approx_in_exact', False),
            enable_replayssm=model_config.enable_replayssm,
            internal_prefill_checkpoint_stride=int(getattr(cache_config, 'internal_prefill_checkpoint_stride', 0) or 0),
            **kwargs,
        )


class LongContextChunker:
    """Split a single long prefill into model-safe chunks.

    Multimodal spans, together with any preceding draft input dependency,
    are indivisible, so a span larger than
    ``max_prefill_token_num`` temporarily raises the chunk limit.  Prefix-cache
    restore can skip over the span itself, but the enlarged limit still needs
    to be derived from the whole request history so the remaining text tail is
    chunked the same way as the no-cache path.
    """

    def __init__(self, max_prefill_token_num: int):
        self.max_prefill_token_num = max_prefill_token_num

        # long prefill seq
        self.clear()

    def enabled(self):
        """Is enabled."""
        return self.seq is not None

    def is_long_context(self, seq: 'SchedulerSequence', token_budget: int | None = None):
        """Is long context."""
        capacity = self.max_prefill_token_num if token_budget is None else token_budget
        limit = get_long_context_chunk_limit(seq, capacity)
        if seq._seq_meta.prefill_save_alignment:
            plan = plan_long_context_chunk(seq, limit, include_multimodals=False)
            return not plan.is_last_chunk
        return seq.num_token_ids > min(capacity, limit)

    def set_seq(self, seq: 'SchedulerSequence', token_budget: int | None = None):
        """Set the sequence currently being chunked."""
        self.seq = seq
        self.next_step = seq.num_history_ids
        self.entry_step = self.next_step

        input_mm = seq.get_input_multimodals()
        # Only remaining multimodals are emitted by next_chunk_size().
        self.multimodals = sort_long_context_multimodals(input_mm)
        # Input/restore happens before set_seq; each new turn or re-admission
        # rebuilds this capacity. Only history/checkpoint cuts vary while active.
        capacity = self.max_prefill_token_num if token_budget is None else token_budget
        self.max_prefill_num = get_long_context_chunk_capacity(seq, capacity)
        self.has_multimodal = has_long_context_multimodal(self.multimodals)

    def next_chunk_size(self):
        """Get the next chunk size and its remaining multimodal payloads."""
        seq = self.seq
        if seq is None:
            return 0, None

        limit = limit_long_context_checkpoint(seq, self.max_prefill_num)
        plan = plan_long_context_chunk(seq, limit, self.multimodals)
        return plan.chunk_size, plan.multimodals

    def is_last_chunk(self):
        """Is last chunk."""
        if self.seq is None:
            return True
        limit = limit_long_context_checkpoint(self.seq, self.max_prefill_num)
        if self.seq._seq_meta.prefill_save_alignment:
            return plan_long_context_chunk(self.seq, limit, self.multimodals,
                                           include_multimodals=False).is_last_chunk
        return self.seq.num_token_ids <= limit

    def clear(self):
        """Clear."""
        self.seq: SchedulerSequence = None
        self.multimodals: MultiModalInputs = defaultdict(list)
        self.next_step: int = 0
        self.entry_step = 0
        self.max_prefill_num: int = self.max_prefill_token_num
        self.has_multimodal = False

    def update_step(self, inputs: ModelInputs):
        """Step chunker."""
        if self.seq is None:
            return
        if self.is_last_chunk():
            # last chunk should be treated as normal prefill
            return
        assert inputs.is_chunk
        chunk_size = inputs.max_q_seqlen
        self.next_step += chunk_size
        self.seq.set_step(self.next_step)

        # remove used multimodals
        for mms in self.multimodals.values():
            while len(mms) > 0 and mms[0].end <= self.next_step:
                mms.pop(0)
        self.multimodals = dict((k, v) for k, v in self.multimodals.items() if len(v) > 0)

    def check_enable(self):
        if not self.enabled():
            return
        if self.seq.status != MessageStatus.RUNNING:
            # A stopped long request no longer has a valid continuation.  We do
            # not send a cleanup-only worker forward here. Avoiding a no-work
            # forward also keeps DP ranks aligned.
            self.clear()


@dataclass
class _ForwardInputsState:
    """Mutable branch state for one ``_ForwardInputsTask.run()`` call.

    ``_ForwardInputsTask`` may try several mutually exclusive work sources
    before it produces a forward payload: active long-context continuation,
    waiting prefill, decode, and retry paths after a deferred long chunk. These
    flags record which branches have already been attempted so the fallback
    checks can preserve the original scheduling order without threading many
    local variables through the helper calls.

    Args:
        prefill: Caller-selected top-level mode from ``do_prefill()``. Decode
            fallback sets this to ``False`` after a decode turn is chosen.
        enable_empty: Forwarded from prefetch/send code for parity with the
            existing call signature. It is currently diagnostic only and does
            not allow empty payloads.
        active_chunk_deferred: Whether an active long-context chunk yielded at
            the start of this task and may be retried after decode or a
            short-prefill opportunity.
        tried_long_work: Whether this task has already tried a
            long-context continuation or a waiting-long-prefill lane.
        tried_short_prefill: Whether this task has already called
            ``_try_short_prefill()``. Here "short" means the non-long-prefill
            lane selected with ``allow_long_prefill=False``.
        active_chunk_blocked_by_kv: Whether active chunk reservation failed
            because KV is pinned by running work. In that case the task should
            let decode drain resources instead of admitting short prefill.
    """

    prefill: bool
    enable_empty: bool = False
    active_chunk_deferred: bool = False
    tried_long_work: bool = False
    tried_short_prefill: bool = False
    active_chunk_blocked_by_kv: bool = False


@dataclass
class _ForwardInputsResult:
    """Selected work and payload fragments for one executor forward."""

    running: 'SeqList' = field(default_factory=list)
    inputs: ModelInputs | None = None
    delta: ModelInputsDelta | None = None
    cache_inputs: CacheCheckpointInputs | None = None
    extra_inputs: object | None = None
    swap_in_map: dict = field(default_factory=dict)
    swap_out_map: dict = field(default_factory=dict)
    # In-flight KV I/O may need a connector-only executor step to make
    # progress even when the scheduler selected no model work.
    kv_connector_metadata: object | None = None

    def is_empty(self):
        return (
            self.inputs is None
            and self.delta is None
            and self.kv_connector_metadata is None
        )

    def set_work(self,
                 running: 'SeqList',
                 inputs: ModelInputs | None,
                 delta: ModelInputsDelta | None,
                 extra_inputs: object | None,
                 cache_inputs: CacheCheckpointInputs | None = None):
        """Replace forward work while preserving scheduler swap maps."""
        self.running = running
        self.inputs = inputs
        self.delta = delta
        self.cache_inputs = cache_inputs
        self.extra_inputs = extra_inputs


class _ForwardInputsTask:
    """Per-call state machine for selecting the next forward payload."""

    def __init__(self,
                 maker: 'InputsMakerAsync',
                 prefill: bool,
                 enable_empty: bool = False,
                 token_budget: int | None = None):
        self.maker = maker
        self.scheduler = maker.scheduler
        self.state = _ForwardInputsState(prefill=prefill, enable_empty=enable_empty)
        self.result = _ForwardInputsResult()
        self.token_budget = token_budget
        self.budget_args = {} if token_budget is None else dict(token_budget=token_budget)

    def run(self):
        """Select one executor forward while preserving scheduling order.

        The branch order is part of the opt-TTFT long-context policy:
        1. Pick the primary lane from the active chunker or ``do_prefill()``.
        2. Let failed waiting-long work fall back to short prefill, while
           active-chunk KV pressure falls through to decode.
        3. Try decode when no prefill/chunk payload was selected.
        4. For deferred active chunks, decode gets the first chance. If decode
           produces no payload, spend the still-unused short-prefill chance
           before retrying the chunk.
        """
        maker = self.maker
        state = self.state
        logger.debug(f'Make forward inputs with prefill={state.prefill}, '
                     f'enable_empty={state.enable_empty}')

        # 1. Pick the primary lane for this loop. Active chunks are
        # engine-local runnable work, so they are considered before waiting
        # scheduler prefill. Without an active chunk, honor do_prefill().
        imported = self.scheduler.schedule_pd_decode() if maker.config.role == EngineRole.Decode else []
        maker.long_context_chunker.check_enable()
        if imported:
            inputs = maker.create_model_inputs(imported, False)
            delta, maker.running_seqs, _ = maker.create_model_inputs_delta_valid_only()
            carrier = CacheCheckpointInputs(pd_first_token_ids=tuple(int(seq.generated_ids[0]) for seq in imported))
            self.result.set_work(imported, inputs, delta,
                                 maker.model_agent_strategy.make_extra_inputs(imported, inputs), cache_inputs=carrier)
            for seq in imported:
                seq.pd_decode_pending = False
        elif maker.long_context_chunker.enabled():
            seq = maker.long_context_chunker.seq
            if seq._seq_meta.store_checkpoint_interval:
                refresh_store_checkpoint_split(seq, self.scheduler.kv_connector)
            self._select_active_chunk_work()
        elif state.prefill:
            self._select_prefill_work()

        # 2. Waiting-long admission failure can still fall back to short
        # prefill. Active chunk reservation failure means KV is pinned by
        # running work; let decode drain blocks instead of admitting more
        # prefill.
        if self._can_fallback_to_short_prefill():
            self._try_short_prefill()

        # 3. If no prefill/chunk payload was selected, run decode so active
        # requests make progress and can release cache pressure.
        if self._can_try_decode():
            self._try_decode()

        # 4. Stage 1 only marked the active chunk as deferred; it did not try
        # short prefill. Stage 3 gave decode the first chance. If decode
        # produced no payload and the long-work turn is still not due, spend
        # the still-unused short/normal-prefill chance before retrying the
        # deferred chunk.
        if self._can_try_short_after_defer():
            self._try_short_prefill()

        if self._can_retry_deferred_chunk():
            self._try_active_chunk()

        # A non-decode payload satisfies the prefill side of the starvation
        # guard, so future do_prefill() calls can count decode rounds again.
        if self.result.inputs is not None and not self.result.inputs.is_decoding:
            maker._decode_count = 0

        result = self.result
        connector_token_lens = ()
        connector_state_ids = ()
        connector_enabled = maker.scheduler.has_kv_connector()
        if (connector_enabled and result.inputs is not None
                and not result.inputs.is_decoding and not result.inputs.is_dummy):
            connector_token_lens = self._get_connector_token_lens(result.inputs)
            cache_cfg = getattr(self.scheduler, 'cache_config', None)
            if connector_token_lens and getattr(cache_cfg, 'has_store_checkpoints', False):
                connector_state_ids = tuple(result.inputs.state_offsets.tolist())
        if connector_enabled and maker.compact_state_manager is not None:
            # Compact saves must name the actual producer reserved by binding,
            # not a runtime slot snapshotted before that transaction.
            return self._build_payload(compact_connector_token_lens=connector_token_lens)
        # Build metadata even without model work: a pending load/save still
        # needs executor steps to submit work and poll asynchronous completion.
        result.kv_connector_metadata = self.scheduler.build_connector_meta(
            result.running,
            connector_token_lens=connector_token_lens,
            connector_state_ids=connector_state_ids,
        )
        if result.kv_connector_metadata is not None:
            state_copies = result.kv_connector_metadata.get_state_save_copies()
            if state_copies:
                cache_inputs = result.cache_inputs or CacheCheckpointInputs()
                src, dst = _make_state_checkpoint_copy_plan(state_copies)
                end_offsets = cache_inputs.state_save_end_offsets
                if cache_inputs.state_save_plan is not None:
                    prev_src, prev_dst = cache_inputs.state_save_plan
                    src, dst = prev_src + src, prev_dst + dst
                if end_offsets is not None:
                    end_offsets = end_offsets + (0, ) * len(state_copies)
                result.cache_inputs = replace(cache_inputs,
                                              state_save_plan=(src, dst),
                                              state_save_end_offsets=end_offsets)
        if result.is_empty():
            return None
        return self._build_payload()

    def _get_connector_token_lens(self, inputs: ModelInputs):
        """Get the safe prefill boundary for connector saves.

        Non-final chunks fill the last MTP row using the next known prompt token; final chunks use the target's sampled
        token. Both caches are complete at the target boundary before the connector saves them.
        """
        if (self.maker.spec_decoding and inputs.logits_indices is not None
                and inputs.seq_logit_length is not None):
            # Input-logprob forwards intentionally skip the speculative model;
            # do not send an MTP-inclusive save with stale draft rows.
            return ()
        token_lens = inputs.history_lengths + inputs.seq_length
        return tuple(token_lens.tolist())

    def _select_active_chunk_work(self):
        if self._should_defer_active_chunk():
            self.state.active_chunk_deferred = True
        elif self._should_try_short_prefill_first():
            # After a decode turn, keep the short/normal prefill quota in front
            # of active long chunks; otherwise decode -> long can repeat and
            # small waiting requests remain gated by the active chunker even
            # while the long-work turn is not due.
            self._try_short_prefill()
            if self.result.is_empty():
                self._try_active_chunk()
        else:
            self._try_active_chunk()

    def _should_defer_active_chunk(self):
        """Check whether the active long-context chunk should yield this
        loop."""
        maker = self.maker
        if maker.config.role == EngineRole.Prefill:
            return False
        if not maker.long_context_chunker.enabled():
            return False
        if maker._delayer_should_release():
            return False
        if maker.long_context_chunker.is_last_chunk():
            if len(maker.running_seqs) == 0:
                return False
            return not self.state.prefill
        return maker.protect_decode_turn() or getattr(maker, '_last_forward_kind', None) == 'long_context_chunk'

    def _should_try_short_prefill_first(self):
        """Allow short/normal prefill quota before an active non-final
        chunk."""
        maker = self.maker
        if maker.long_context_chunker.is_last_chunk():
            return False
        if not self.scheduler.has_waiting():
            return False
        return not maker._is_long_context_chunk_turn_due()

    def _select_prefill_work(self):
        maker = self.maker
        has_waiting_long_prefill = self.scheduler.has_waiting_long_prefill(**self.budget_args)
        if has_waiting_long_prefill and not maker._is_long_context_chunk_turn_due():
            self._try_short_prefill()
            if self.result.is_empty():
                self.state.tried_long_work = True
                self.result = self._schedule_prefill(prefer_long_prefill=True)
        else:
            self.result = self._schedule_prefill(prefer_long_prefill=has_waiting_long_prefill)
            self.state.tried_long_work = has_waiting_long_prefill

    def _can_fallback_to_short_prefill(self):
        if self.state.active_chunk_blocked_by_kv and not self.state.tried_long_work:
            logger.warning('Unexpected forward-input state: active long-context chunk is marked '
                           'KV-blocked before long work was attempted.')
        if self.state.active_chunk_deferred and self.state.tried_long_work:
            logger.warning('Unexpected forward-input state: active long-context chunk was both '
                           'deferred and attempted in the primary lane.')
        if not self.result.is_empty():
            return False
        if not self.state.tried_long_work:
            return False
        if self.state.active_chunk_blocked_by_kv:
            return False
        if self.state.tried_short_prefill:
            return False
        return self.scheduler.has_waiting()

    def _can_try_decode(self):
        maker = self.maker
        if self.result.inputs is not None:
            return False
        if self.result.delta is not None:
            logger.warning('Unexpected forward-input state: decode fallback reached after a '
                           'delta-only payload was already selected.')
            return False
        if len(maker.running_seqs) == 0:
            return False
        return maker.config.role != EngineRole.Prefill

    def _can_try_short_after_defer(self):
        if not self.result.is_empty():
            return False
        if not self.state.active_chunk_deferred:
            return False
        if self.state.tried_short_prefill:
            logger.warning('Unexpected forward-input state: deferred active chunk is trying '
                           'short prefill after short/normal prefill was already attempted.')
            return False
        if self.state.active_chunk_blocked_by_kv:
            logger.warning('Unexpected forward-input state: deferred active chunk is also '
                           'marked KV-blocked.')
            return False
        if self.maker._is_long_context_chunk_turn_due():
            return False
        return self.scheduler.has_waiting()

    def _can_retry_deferred_chunk(self):
        if not self.result.is_empty():
            return False
        if not self.state.active_chunk_deferred:
            return False
        if not self.maker.long_context_chunker.enabled():
            logger.warning('Unexpected forward-input state: active long-context chunk was '
                           'deferred but the chunker is no longer enabled.')
            return False
        return True

    def _try_short_prefill(self):
        self.state.tried_short_prefill = True
        self.result = self._schedule_prefill(allow_long_prefill=False)
        if not self.result.is_empty():
            self.maker._short_prefill_turns_since_long_chunk += 1

    def _try_active_chunk(self):
        self.state.tried_long_work = True
        result = self._build_active_chunk()
        self.state.active_chunk_blocked_by_kv = result.is_empty()
        self.result.set_work(result.running,
                             result.inputs,
                             result.delta,
                             result.extra_inputs,
                             cache_inputs=result.cache_inputs)

    def _try_decode(self):
        maker = self.maker
        self.state.prefill = False
        delta, running, invalid_seqs = maker.create_model_inputs_delta()
        maker.to_evict_seqs = invalid_seqs
        cache_inputs = maker._make_decode_cache_inputs(running, delta)
        self.result.set_work(running, None, delta, None, cache_inputs=cache_inputs)

    def _schedule_prefill(self,
                          allow_long_prefill: bool = True,
                          prefer_long_prefill: bool = False):
        maker = self.maker
        if maker.config.role == EngineRole.Prefill:
            prealloc_size = maker.engine_strategy.get_prealloc_size(False)
        else:
            prealloc_size = maker.engine_strategy.get_prealloc_size(True)
        scheduler_output = self.scheduler.schedule(is_prefill=True,
                                                   prealloc_size=prealloc_size,
                                                   allow_long_prefill=allow_long_prefill,
                                                   prefer_long_prefill=prefer_long_prefill,
                                                   **self.budget_args)
        running = scheduler_output.running
        result = _ForwardInputsResult(running=running,
                                      swap_in_map=scheduler_output.swap_in_map,
                                      swap_out_map=scheduler_output.swap_out_map)

        # Check scheduler metadata on the host before constructing any partial model input.
        if getattr(maker.config, 'requires_single_prefill', False) and any(
                seq.kv_token_limit is not None or seq.num_history_ids for seq in running):
            raise RuntimeError('Noncausal Decision cannot prefill chunks or reuse history')

        # Only a non-final KV reservation starts a chunk chain. A final
        # prefix-hit tail must leave the active request in the chunker.
        if len(running) == 1 and running[0].kv_token_limit is not None:
            maker.long_context_chunker.set_seq(running[0], self.token_budget)
            chunk_size, multimodals = maker.long_context_chunker.next_chunk_size()
            (result.inputs, result.extra_inputs,
             result.cache_inputs) = self._build_chunk_inputs(running, chunk_size, multimodals)
            # Drop the previous turn's decode row before this chunk reactivates it.
            result.delta, maker.running_seqs, _ = maker.create_model_inputs_delta_valid_only()
            result.inputs.is_first_chunk = True
            result.inputs.is_chunk_multimodal = maker.long_context_chunker.has_multimodal
            maker._short_prefill_turns_since_long_chunk = 0
        elif len(running) > 0:
            (result.inputs, result.delta, result.extra_inputs,
             result.cache_inputs) = self._build_prefill_inputs(running)
        return result

    def _build_active_chunk(self):
        maker = self.maker
        seq = maker.long_context_chunker.seq
        chunk_size, multimodals = maker.long_context_chunker.next_chunk_size()
        is_last_chunk = maker.long_context_chunker.is_last_chunk()
        is_chunk_multimodal = maker.long_context_chunker.has_multimodal
        if not self._reserve_chunk(seq, chunk_size, is_last_chunk):
            return _ForwardInputsResult()

        running = [seq]
        if is_last_chunk:
            inputs, delta, extra_inputs, cache_inputs = self._build_prefill_inputs(running)
            inputs.is_chunk = True
            inputs.is_last_chunk = True
            maker.long_context_chunker.clear()
        else:
            inputs, extra_inputs, cache_inputs = self._build_chunk_inputs(running, chunk_size, multimodals)
            delta = None
        inputs.is_first_chunk = False
        inputs.is_chunk_multimodal = is_chunk_multimodal
        maker._short_prefill_turns_since_long_chunk = 0
        return _ForwardInputsResult(running=running,
                                    inputs=inputs,
                                    delta=delta,
                                    cache_inputs=cache_inputs,
                                    extra_inputs=extra_inputs)

    def _reserve_chunk(self,
                       seq: 'SchedulerSequence',
                       chunk_size: int,
                       is_last_chunk: bool):
        maker = self.maker
        if is_last_chunk:
            prealloc_size = maker.engine_strategy.get_prealloc_size(maker.config.role != EngineRole.Prefill)
        else:
            prealloc_size = 0
        return self.scheduler.reserve_long_context_chunk(seq,
                                                         chunk_size,
                                                         prealloc_size=prealloc_size,
                                                         is_last_chunk=is_last_chunk)

    def _build_prefill_inputs(self, seqs: 'SeqList'):
        assert all(seq.kv_token_limit is None for seq in seqs), (
            'Non-final chunks must use exclusive chunk inputs, not full prefill')
        maker = self.maker
        inputs = maker.create_model_inputs(seqs, True)
        has_internal_stride = (
            getattr(maker, 'compact_state_manager', None) is None
            and any(getattr(getattr(seq, '_seq_meta', None), 'internal_prefill_checkpoint_stride', 0) for seq in seqs)
        )
        if has_internal_stride:
            planned_steps: list[int] = []
            for seq in seqs:
                if getattr(getattr(seq, '_seq_meta', None), 'internal_prefill_checkpoint_stride', 0):
                    plan = plan_long_context_chunk(seq, seq.num_token_ids, include_multimodals=False)
                    planned_steps.append(plan.checkpoint_step)
                else:
                    planned_steps.append(seq.num_valid_ids)
            cache_inputs = maker._prepare_prefill_cache_inputs(
                seqs, save_steps=tuple(planned_steps), model_inputs=inputs
            )
        else:
            cache_inputs = maker._prepare_prefill_cache_inputs(seqs)
        delta, valid_seqs, _ = maker.create_model_inputs_delta_valid_only()
        maker.running_seqs = valid_seqs
        extra_inputs = maker.model_agent_strategy.make_extra_inputs(seqs, inputs)
        return inputs, delta, extra_inputs, cache_inputs

    def _build_chunk_inputs(self,
                            running: 'SeqList',
                            chunk_size: int,
                            multimodals: 'MultiModalInputs|None'):
        maker = self.maker
        inputs = maker.create_model_inputs_long_context(running[0], chunk_size, multimodals)
        seq = running[0]
        has_internal_stride = (
            getattr(maker, 'compact_state_manager', None) is None
            and bool(getattr(getattr(seq, '_seq_meta', None), 'internal_prefill_checkpoint_stride', 0))
        )
        if has_internal_stride:
            plan = plan_long_context_chunk(seq, chunk_size, include_multimodals=False)
            cache_inputs = maker._prepare_prefill_cache_inputs(
                running, save_steps=(plan.checkpoint_step, ), model_inputs=inputs
            )
        else:
            save_step = seq.num_history_ids + chunk_size
            cache_inputs = maker._prepare_prefill_cache_inputs(running, save_steps=(save_step, ))
        extra_inputs = maker.model_agent_strategy.make_extra_inputs(running, inputs)
        return inputs, extra_inputs, cache_inputs

    def _need_logits(self):
        if self.maker.spec_decoding:
            return True
        return any(seq.return_logits for seq in self.result.running)

    def _need_routed_experts(self):
        return any(seq.return_routed_experts for seq in self.result.running)

    def _need_ce_loss(self):
        return any(seq.return_ce_loss for seq in self.result.running)

    def _build_payload(self, compact_connector_token_lens=None):
        maker = self.maker
        result = self.result
        has_model_work = result.inputs is not None or result.delta is not None
        if result.inputs is not None or not has_model_work:
            maker._invalidate_decode_cache()
        if not has_model_work:
            sampling_inputs = None
        elif result.inputs is None and getattr(result.delta, 'is_identity', False):
            sampling_inputs = maker._make_decode_sampling_inputs(result.running)
        else:
            maker._last_sampling_sig = None
            sampling_inputs = maker.sampling_strategy.make_sampling_inputs(result.running)
        if result.inputs is not None:
            stopping_criteria = maker.model_agent_strategy.make_stopping_criteria(result.running)
        else:
            stopping_criteria = None

        payload = dict(
            running=result.running,
            inputs=result.inputs,
            delta=result.delta,
            cache_inputs=result.cache_inputs,
            swap_in_map=result.swap_in_map,
            swap_out_map=result.swap_out_map,
            sampling_inputs=sampling_inputs,
            stopping_criteria=stopping_criteria,
            return_logits=self._need_logits(),
            extra_inputs=result.extra_inputs,
            return_routed_experts=self._need_routed_experts(),
            return_ce_loss=self._need_ce_loss(),
            kv_connector_metadata=result.kv_connector_metadata,
        )
        # Take holds last: sampling/stopping/layout preparation can still fail,
        # and no worker has seen this payload yet. Dispatch failures thereafter
        # must retain holds until all workers are proven quiescent.
        if maker.compact_state_manager is not None:
            if compact_connector_token_lens is None:
                maker._bind_compact_state(payload)
            else:
                maker._bind_compact_state(payload, connector_token_lens=compact_connector_token_lens)
        if not has_model_work and payload['kv_connector_metadata'] is None:
            return None
        return payload


class InputsMakerAsync:
    """Coordinate prefill, decode, and long-context input dispatch.

    ``Scheduler`` owns admission, ordering, and cache/KV resources.  This class
    consumes the scheduler result and builds tensors only after resources have
    been granted.  Prefill-like work is represented by full ``ModelInputs``:
    prompt prefill, final long-context chunks, and eager non-final long chunks.
    Decode is represented by ``ModelInputsDelta`` and reuses persistent
    model-agent/strategy ``StepInputs`` that were created by earlier prefill and
    decode forwards.

    ``running_seqs`` is local engine-loop state, not the scheduler's source of
    truth.  It tracks sequences already sent to the executor so this class can
    build decode deltas, evict invalid decode requests, and update the local
    view after outputs return.  Every dispatched forward also carries the
    strategy-specific ``extra_inputs``, sampling inputs, and stopping criteria
    expected by the model agent.

    Long-context chunking is coordinated here because it spans scheduling
    policy and input construction.  ``LongContextChunker`` tracks one active
    long prefill and selects model-safe chunk boundaries, including indivisible
    multimodal spans.  Before tensors are created for each chunk, the scheduler
    reserves the chunk's KV ownership.  Non-final chunks are eager chunk
    forwards with no user-visible output; the final chunk is treated as normal
    prefill so it can merge into persistent decode state.

    The current first-slice chunked-prefill policy intentionally uses separate
    forwards instead of one mixed decode+prefill tensor batch.  After a
    non-final chunk, runnable decode is preferred and remains on the existing
    delta/CUDAGraph path; at most one eager non-final long chunk is sent after
    decode gets a chance to run.  Preserve chunk flags such as
    ``is_chunk_multimodal`` and ``is_last_chunk`` because VLM and speculative
    decoding paths interpret them downstream.
    """

    def __init__(
        self,
        executor: 'ExecutorBase',
        scheduler: 'Scheduler',
        state_checkpoints: 'StateCheckpointLifecycle',
        adapter_manager: 'AdapterManager',
        engine_strategy: 'EngineStrategy',
        sampling_strategy: 'SamplingStrategy',
        model_agent_strategy: 'ModelAgentStrategy',
        config: InputsMakerConfig,
        compact_state_manager: 'SSMStateManager | None' = None,
    ):
        self.executor = executor
        self.scheduler = scheduler
        self.state_checkpoints = state_checkpoints
        self.compact_state_manager = compact_state_manager
        self.adapter_manager = adapter_manager
        self.config = config
        self.spec_decoding = config.spec_decoding
        self.kernel_blocks_per_kv = config.block_size // config.kernel_block_size
        self.kernel_block_arange = torch.arange(self.kernel_blocks_per_kv, dtype=self.torch_int_dtype)

        # strategies
        self.engine_strategy = engine_strategy
        self.sampling_strategy = sampling_strategy
        self.model_agent_strategy = model_agent_strategy

        self._init_do_prefill(config)

        self._short_prefill_turns_per_long_chunk = max(1, _envs.opt_ttft_short_turns)
        self._init_runtime_state()

    # Monotonic per maker, including across sleep and failed submissions.
    _block_table_version = 0
    _sampling_epoch = 0
    _last_decode_block_sig = None
    _last_sampling_sig = None

    def _invalidate_decode_cache(self):
        self._last_sampling_sig = self._last_decode_block_sig = None

    def _make_decode_sampling_inputs(self, running: 'SeqList') -> SamplingInputs:
        # Request policies are immutable during a decode run. Only counters
        # and history advance, both owned by the worker's sampling delta.
        strategy = self.sampling_strategy
        eligible = (not getattr(strategy, 'session_to_cleanup', None)
                    and all(seq.num_new_tokens >= seq.sampling_param.min_new_tokens
                            and not seq.sampling_param.logits_processors and seq.sampling_param.response_format is None
                            and seq.sampling_param.repetition_penalty == 1.0
                            and seq.sampling_param.repetition_ngram_size == 0 for seq in running))
        sig = tuple(seq.seq_id for seq in running) if eligible else None
        if sig is not None and sig == self._last_sampling_sig:
            return SamplingInputs(reuse_static=True, batch_size=len(running), static_cache_epoch=self._sampling_epoch)

        self._last_sampling_sig = None
        sampling = strategy.make_sampling_inputs(running)
        if (eligible and isinstance(sampling, SamplingInputs) and sampling.generated_ids_cpu is None
                and sampling.generated_ids is None and sampling.repetition_penalty is None
                and not sampling.max_repetition_ngram_size and not any(sampling.logits_processors or ())
                and not sampling.session_to_cleanup
                and not any(f is not None for f in sampling.response_formats or ())):
            self._sampling_epoch += 1
            sampling.static_cache_epoch = self._sampling_epoch
            self._last_sampling_sig = sig
        return sampling

    def _init_runtime_state(self):
        """Initialize request-local scheduling state."""
        self._decode_count = 0
        self._decode_turn_pending = False
        self._next_dp_round = None
        self._dp_prefill_target_round: int | None = None
        self._dp_last_unheld_round = 0
        self._deferred_prefill_rounds = 0
        self._last_forward_kind = None
        self._invalidate_decode_cache()
        self._last_compact_decode_banks = None
        self._short_prefill_turns_since_long_chunk = 0
        self.next_is_prefill = True
        self.forward_inputs = None
        self.running_seqs: list[SchedulerSequence] = []
        self.to_evict_seqs: list[SchedulerSequence] = []
        self.long_context_chunker = LongContextChunker(self.config.max_prefill_token_num)

    def reset_runtime_state(self):
        """Discard request-local scheduling state after sleep cancels
        sessions."""
        self._decode_count = 0
        self._decode_turn_pending = False
        self.observe_dp_round(None)
        self._dp_last_unheld_round = 0
        self._deferred_prefill_rounds = 0
        self._last_forward_kind = None
        self._invalidate_decode_cache()
        self._last_compact_decode_banks = None
        self._short_prefill_turns_since_long_chunk = 0
        self.next_is_prefill = True
        self.forward_inputs = None
        self.running_seqs = []
        self.to_evict_seqs.clear()
        self.long_context_chunker.clear()

    def _init_do_prefill(self, config: InputsMakerConfig):
        if config.role == EngineRole.Prefill:
            self.do_prefill = self.do_prefill_pnode
        elif config.enable_chunked_prefill:
            self.do_prefill = self.do_prefill_chunked
        else:
            self.do_prefill = self.do_prefill_default

    def _has_pending_last_long_context_chunk(self):
        """Check whether a running long context has only its final chunk
        left."""
        return self.long_context_chunker.enabled() and self.long_context_chunker.is_last_chunk()

    def has_pending_long_context_chunk(self):
        """Check whether engine-local long-context chunk work can run."""
        self.long_context_chunker.check_enable()
        return self.long_context_chunker.enabled()

    def _is_long_context_chunk_turn_due(self):
        """Check if active long chunk should run before another short
        prefill."""
        return self._short_prefill_turns_since_long_chunk >= self._short_prefill_turns_per_long_chunk

    def _forward_kind(self, inputs: 'ModelInputs|None', delta: 'ModelInputsDelta|None'):
        """Classify a queued forward for long-context interleaving policy."""
        if inputs is None:
            if delta is not None:
                return 'decode'
            return None
        if inputs.is_chunk and not inputs.is_last_chunk:
            return 'long_context_chunk'
        if inputs.is_chunk:
            return 'last_long_context_chunk'
        if inputs.is_decoding:
            return 'decode'
        return 'prefill'

    def _create_vision_model_inputs(self, messages: 'SeqList', model_inputs: ModelInputs):
        """Create vision model inputs."""
        batch_size = len(messages)

        def __get_vlm_embeddings():
            """Get vlm input embeddings and indexings."""
            max_q_seq_length = model_inputs.seq_length.max().item()
            input_embeddings = [[
                emb.embeddings if isinstance(emb.embeddings, torch.Tensor) else torch.as_tensor(emb.embeddings)
                for emb in msg.input_embeddings
            ] for msg in messages]
            input_embedding_ranges = [
                torch.tensor([[emb.start, emb.end] for emb in msg.input_embeddings]) for msg in messages
            ]
            input_embedding_indexing = torch.zeros((batch_size, max_q_seq_length), dtype=torch.bool)
            for msg_id, msg in enumerate(messages):
                num_history_ids = msg.num_history_ids
                for emb in msg.input_embeddings:
                    # make slice index relative to embeddings
                    emb_start = emb.start - num_history_ids
                    emb_end = emb.end - num_history_ids
                    input_embedding_indexing[msg_id][emb_start:emb_end] = True
            return (input_embeddings, input_embedding_indexing, input_embedding_ranges)

        def __has_values(input_multimodals):
            for input_mm in input_multimodals:
                for val in input_mm.values():
                    if len(val) > 0:
                        return True
            return False

        has_embedding = any([len(msg.history_embeddings) > 0 for msg in messages])
        if has_embedding:
            has_embedding = any([len(msg.input_embeddings) > 0 for msg in messages])

        has_multimodal = any([not msg.history_multimodals.empty() for msg in messages])
        input_multimodals = None
        if has_multimodal:
            input_multimodals = [msg.get_input_multimodals() for msg in messages]
            has_multimodal = __has_values(input_multimodals)
            if not has_multimodal:
                # no multimodal inputs
                input_multimodals = None

        if not has_embedding and not has_multimodal:
            # no vision inputs
            return None

        if has_embedding:
            # for inputs with embeddings
            (input_embeddings, input_embedding_indexing, input_embedding_ranges) = __get_vlm_embeddings()
        else:
            input_embeddings = None
            input_embedding_indexing = None
            input_embedding_ranges = None

        history_lengths = model_inputs.history_lengths
        vision_embedding_inputs = VisionModelInputs(history_lengths=history_lengths,
                                                    input_embeddings=input_embeddings,
                                                    input_embedding_indexing=input_embedding_indexing,
                                                    input_embedding_ranges=input_embedding_ranges,
                                                    input_multimodals=input_multimodals)
        return vision_embedding_inputs

    @property
    def torch_int_dtype(self):
        """Return int32 for cuda, int64 for others."""
        if self.executor.device_type == 'cuda':
            return torch.int32
        return torch.int64

    def _set_swa_prefill(self, inputs: ModelInputs, messages: 'SeqList') -> None:
        alignment = getattr(self.config, 'swa_alignment', 0)
        if not alignment:
            return
        from lmdeploy.pytorch.paging.block_trie.hot_swa import requires_exact
        inputs.swa_force_exact = any(requires_exact(seq, self.config.swa_allow_approx_in_exact) for seq in messages)
        floors = [seq.prefix_cache.swa_write_floor for seq in messages]
        lengths = inputs.swa_q_lengths = tuple(inputs.seq_length.tolist())
        starts = inputs.swa_start_pos = tuple(seq.num_history_ids for seq in messages)
        read_floors = [seq.prefix_cache.swa_kv_floor for seq in messages]
        window = getattr(self.config, 'swa_window_size', 0) or alignment
        inputs.swa_sum_uncompressed_kv = sum(
            q + min(max(h - f, 0), window) for q, h, f in zip(lengths, starts, read_floors))
        chunker = getattr(self, 'long_context_chunker', None)

        def first_chunk(seq):
            if getattr(chunker, 'seq', None) is seq:
                return chunker.entry_step == seq.num_history_ids
            return not getattr(inputs, 'is_chunk', False) or getattr(inputs, 'is_first_chunk', False)

        for seq, start, floor in zip(messages, starts, floors):
            pc = seq.prefix_cache
            restored = (floor or pc.swa_kv_floor or pc.hot_swa_restore is not None
                        or getattr(getattr(pc, 'restore', None), 'is_selected', False))
            if restored and first_chunk(seq) and (start | floor) & 1:
                raise ValueError('Ratio-2 prefix restore requires even start_pos and write_floor.')
        if any(floors):
            inputs.swa_write_floor = torch.tensor(floors, dtype=torch.int32)
            inputs.swa_kv_floor = torch.tensor(read_floors, dtype=torch.int32)
            inputs.swa_skip_lengths = tuple(min(q, max(0, floor - seq.num_history_ids))
                                            for seq, q, floor in zip(messages, lengths, floors))
        decoder_starts = [seq.prefix_cache.swa_decoder_start for seq in messages]
        if any(decoder_starts):
            inputs.swa_decoder_start = torch.tensor(decoder_starts, dtype=torch.int32)
        if self.config.hot_swa_enabled:
            # Chunk flags are finalized by the scheduling task after construction.
            # The active chunker already knows the first step, including on the last chunk.
            positions = []
            for seq in messages:
                pc = seq.prefix_cache
                if first_chunk(seq) or pc.swa_prefill_entry_pos < 0:
                    entry = pc.swa_prefill_entry_pos = int(seq.num_history_ids)
                    pc.swa_prefill_live_ring = not pc.swa_prefill_inflight and (
                        pc.hot_swa_restore is not None
                        or (entry > 0 and seq.logical_state >= 0 and pc.match_start_step == entry))
                    end = max(seq.input_end_pos, seq.num_valid_ids)
                    step = max(0, end - 1) // alignment * alignment
                    covered = entry <= step - alignment or (pc.swa_prefill_live_ring and entry <= step)
                    pc.swa_prefill_attach_step = step if covered else 0
                positions.append(pc.swa_prefill_attach_step)
            inputs.swa_attach_pos = torch.tensor(positions, dtype=torch.int64)

    @staticmethod
    def _plan_hot_swa(hot, running, inputs, carrier):
        flush = tuple(hot.pending)
        restores, commits, writes, seeds = [], [], [], []
        if inputs is not None and inputs.swa_attach_pos is not None and not inputs.is_dummy:
            final = not inputs.is_chunk or inputs.is_last_chunk
            seed_pos = []
            for row, (seq, step) in enumerate(zip(running, inputs.swa_attach_pos.tolist(), strict=True)):
                pc = seq.prefix_cache
                valid = 0 < step <= seq.num_valid_ids and step == pc.swa_prefill_attach_step
                if final and valid and getattr(inputs, 'swa_q_lengths', None) is not None:
                    valid = step <= seq.num_history_ids + inputs.swa_q_lengths[row]
                seed = (valid and (not inputs.is_chunk or inputs.is_first_chunk)
                        and pc.swa_prefill_live_ring and pc.hot_swa_restore is None
                        and step - hot.trie.swa_config.swa_alignment < pc.swa_prefill_entry_pos <= step)
                seed_pos.append(step if seed else 0)
                runtime = int(seq.logical_state)
                if pc.hot_swa_restore is not None:
                    slot, boundary, _ = pc.hot_swa_restore
                    restores.append((slot, runtime, boundary))
                    if valid and step == boundary:
                        seeds.append(restores[-1])
                    pc.hot_swa_restore = None  # dispatch plan now owns the pin
                if valid:
                    writes.append(runtime)
                    if final:
                        pair = hot.reserve(seq, step, prefill=True)
                        if pair is not None:
                            commits.append(pair)
            inputs.swa_seed_replica = any(seed_pos)
            inputs.swa_seed_pos = torch.tensor(seed_pos, dtype=torch.int64) if inputs.swa_seed_replica else None
        if not (flush or restores or commits or writes):
            return carrier
        plan = replace(carrier or CacheCheckpointInputs(), hot_swa_flush_plan=flush,
                       hot_swa_restore_plan=tuple(restores), hot_swa_commit_plan=tuple(commits),
                       hot_swa_write_slots=tuple(writes), hot_swa_seed_plan=tuple(seeds))
        hot.pending.clear()
        return plan

    def _set_engram_prefix(self, inputs: ModelInputs, messages: 'SeqList') -> None:
        """Seed each prefill chunk from absolute history, including partially
        overlapping images."""
        width = getattr(self.config, 'engram_prefix_lookback', 0)
        if width <= 0:
            return
        ids = np.full((len(messages), width), getattr(self.config, 'engram_prefix_pad_id', 0), dtype=np.int32)
        lengths = np.zeros(len(messages), dtype=np.int32)
        image_mask = np.zeros_like(ids, dtype=np.bool_)
        for b, seq in enumerate(messages):
            start = seq.num_history_ids
            if start == 0:
                continue
            first = max(0, start - width)
            lengths[b] = start - first
            ids[b, width - lengths[b]:] = seq.history_cache[first:start]
            # Full payload token types take precedence over coarse PD spans.
            covered = np.zeros(width, dtype=np.bool_)
            for image in seq.history_multimodals.multimodals.get('image', ()):
                lo, hi = max(first, image.start), min(start, image.end)
                if lo >= hi:
                    continue
                types = (getattr(image, 'meta', None) or {}).get('token_types')
                region = slice(width + lo - start, width + hi - start)
                covered[region] = True
                image_mask[b, region] = (True if types is None else
                                         np.asarray(types[lo - image.start:hi - image.start]) >= 0)
            for span in getattr(getattr(seq, 'prefix_cache', None), 'multimodal_spans', ()):
                if span.modality == 'image':
                    lo, hi = max(first, span.start), min(start, span.end)
                    if lo < hi:
                        region = slice(width + lo - start, width + hi - start)
                        image_mask[b, region] |= ~covered[region]
        inputs.engram_prefix_ids = torch.from_numpy(ids)
        inputs.engram_prefix_len = torch.from_numpy(lengths)
        inputs.engram_prefix_image_mask = torch.from_numpy(image_mask)

    def _set_adapter_ids(self, model_inputs: ModelInputs, messages: 'SeqList'):
        """Set adapter ids to model inputs."""
        if self.adapter_manager.num_adapters() <= 1:
            return
        adapter_names = [msg.adapter_name for msg in messages]
        local_adapter_ids = self.adapter_manager.get_adapter_ids(adapter_names)
        local_adapter_ids = model_inputs.seq_length.new_tensor(local_adapter_ids)
        model_inputs.local_adapter_ids = local_adapter_ids

    def _map_to_kernel_block_offsets(self, block_offsets: torch.Tensor):
        """Converts manager block_offsets to kernel block_offsets.

        Example:

            # block_manager block size: 32 tokens,
            # Kernel block size: 16 tokens
            # kernel_blocks_per_kv = 2
            >>> block_manager block offsets = [0, 1, 3]
            >>> Result kernel block offsets = [0, 1, 2, 3, 6, 7]

            # Each block_manager block id maps to 2 kernel block id:
            # block_manager block id 0 -> kernel block id [0, 1]
            # block_manager block id 1 -> kernel block id [2, 3]
            # block_manager block id 3 -> kernel block id [6, 7]
        """
        if self.kernel_blocks_per_kv == 1:
            return block_offsets
        batch_size = block_offsets.shape[0]
        block_offsets = (block_offsets[:, :, None] * self.kernel_blocks_per_kv +
                         self.kernel_block_arange[None, None, :]).reshape(batch_size, -1)
        return block_offsets

    def _make_kv_prefix_cache_copy_plan(
            self, logical_pairs: Sequence[tuple[int, int]]) -> torch.LongTensor:
        """Resolve paging ids and build one host KV-block copy plan."""
        logical_ids = np.asarray(logical_pairs, dtype=np.int64).reshape(-1, 2)
        block_offsets = self.scheduler.resolve_gpu_block_offsets(logical_ids.reshape(-1))
        block_offsets = block_offsets.reshape(-1, 2)
        src_offsets = block_offsets[:, 0]
        dst_offsets = block_offsets[:, 1]
        if len(np.unique(dst_offsets)) != len(dst_offsets):
            raise ValueError('KV copy destinations must be unique.')
        if not set(src_offsets.tolist()).isdisjoint(dst_offsets.tolist()):
            raise ValueError('KV copy sources and destinations must not overlap.')
        return torch.from_numpy(block_offsets.T.copy())

    def _ssm_prefix_cache_enabled(self):
        """Check whether this input maker emits SSM checkpoint operations."""
        return (self.config.is_ssm and self.config.enable_prefix_caching
                and not getattr(getattr(self, 'scheduler', None), 'hot_swa', None))

    def _bind_compact_state(self, payload, *, connector_token_lens=None):
        """Bind final CPU metadata, then take exact whole-forward owner holds.

        Compact sources are one-forward overrides. Checkpoints are direct kernel destinations outside private banks,
        never state-copy plans. No GPU work can observe this payload until the transaction succeeds.
        """
        # Delta packets are delivered in order. The previous decode already
        # advanced its current ID and planned outputs; an identical bank does
        # not need a second planning kernel. Never infer this across a failed
        # binding, prefill/merge, checkpoint, or reset.
        previous_banks = self._last_compact_decode_banks
        self._last_compact_decode_banks = None
        inputs, delta = payload['inputs'], payload['delta']
        if (inputs is None and delta is None) or (inputs is not None and inputs.is_dummy):
            if connector_token_lens is not None:
                payload['kv_connector_metadata'] = self.scheduler.build_connector_meta([])
            return
        owner = self.compact_state_manager
        running = payload['running']
        if not running:
            raise ValueError('Compact model work requires admitted request banks.')
        carrier = payload['cache_inputs'] or CacheCheckpointInputs()
        if (payload['kv_connector_metadata'] is not None or carrier.state_restore_plan is not None
                or carrier.state_save_plan is not None):
            raise NotImplementedError('Compact checkpoint/connector state-copy binding is not supported.')
        if (carrier.ssm_state_access_id is not None
                or (inputs is not None and
                    (inputs.ssm_prefill_meta is not None or inputs.ssm_source_state_ids is not None))
                or (delta is not None and delta.ssm_checkpoint_state_ids is not None)):
            raise ValueError('Compact forward carrier must not be bound twice.')
        banks = tuple(owner.bank_for(seq) for seq in running)
        steps = carrier.ssm_checkpoint_steps
        if steps is not None and len(steps) != len(banks):
            raise ValueError('Compact checkpoint boundaries require matching model rows.')
        if any(bank.pending_checkpoint is not None and bank.pending_checkpoint.phase == 'reserved' for bank in banks):
            raise ValueError('Compact prefill must own its checkpoint reservation transaction.')
        loaded_inputs = tuple(bank.loaded_input for bank in banks)
        if any(loaded_inputs) and inputs is None:
            raise ValueError('A Store-loaded compact input must resume with a prefill.')
        submitted_banks = tuple(bank.unit_ids for bank in banks)
        bank_signature = tuple((seq.seq_id, bank.auxiliary_id, ids)
                               for seq, bank, ids in zip(running, banks, submitted_banks))
        unchanged_decode = inputs is None and steps is None and bank_signature == previous_banks
        bank_ids = (None if inputs is not None or unchanged_decode else
                    torch.tensor(submitted_banks, dtype=torch.int64))
        state = None
        prefill = None
        if inputs is not None:
            if inputs.ssm_state_meta is not None:
                raise ValueError('Fresh compact packets must be unbound.')
            # First-token IDs identify a migrated request's first decode dispatch.
            if inputs.is_decoding and carrier.pd_first_token_ids is None:
                raise ValueError('Only migrated requests can initialize fresh decode inputs.')
            if (inputs.state_offsets is None or inputs.state_offsets.device.type != 'cpu'
                    or inputs.state_offsets.tolist() != [bank.auxiliary_id for bank in banks]):
                raise ValueError('Compact prefill auxiliary IDs must match admitted request order.')
            if inputs.seq_length.device.type != 'cpu' or inputs.history_lengths.device.type != 'cpu':
                raise ValueError('Compact prefill layout must be built from host lengths, without device readback.')
            lengths, histories = inputs.seq_length.tolist(), inputs.history_lengths.tolist()
            for seq, loaded, history in zip(running, loaded_inputs, histories):
                if loaded is not None and (loaded[1] != history or seq.prefix_cache.restore.is_selected):
                    raise ValueError('Store-loaded input must match history and cannot also restore a trie checkpoint.')
            if steps is not None:
                if any(length <= 0 for length in lengths):
                    raise ValueError('Compact checkpoint prefills require positive token consumption.')
                for seq, history in zip(running, histories):
                    restore = seq.prefix_cache.restore
                    if restore.is_selected:
                        checkpoint = restore.node.state_checkpoint
                        if checkpoint is None or checkpoint.step != history:
                            raise ValueError('Compact source boundary must equal the prefill history length.')
            offsets = None if steps is None else [step - history if step else 0
                                                  for step, history in zip(steps, histories)]
            # Validate every export BEFORE reserving units, binding sources or
            # pinning KV. Actual unit IDs replace these validation placeholders.
            if not inputs.is_decoding:
                prefill = SSMPrefillMetadata.from_lengths(
                    lengths, histories, checkpoint_ids=None if steps is None else [int(step > 0) for step in steps],
                    checkpoint_offsets=offsets)
            if prefill is not None and prefill.cu_seqlens.numel() != len(banks) + 1:
                raise ValueError('Compact prefill lengths must match admitted request count.')
        elif ((delta.block_offsets.size(0) if delta.block_offsets is not None else delta.batch_size) != len(banks)
              or delta.ssm_state_ids is not None):
            raise ValueError('Compact decode delta must match admitted request count and be unbound.')
        if inputs is None and steps is not None:
            if self.spec_decoding or delta.max_q_seqlen != 1 or owner.capacity.max_update_tokens != 1:
                raise ValueError('Compact decode checkpoint planning requires single-token AR.')
            for seq, bank, step in zip(running, banks, steps):
                expected = seq.num_valid_ids + sum(bool(access.bank_ids) for access in bank.accesses)
                if step and step != expected:
                    raise ValueError('Compact decode checkpoint boundary disagrees with queued target consumption.')
        bound, checkpoints, decode_reservations = [], (), ()
        store_only = []
        store_skipped = []
        metadata = None
        access = None
        try:
            source_ids = decode_ids = None
            if steps is not None and inputs is None:
                decode_reservations = self.state_checkpoints.prepare_decode(running, steps)
                if decode_reservations:
                    by_bank = {reservation.bank.auxiliary_id: reservation.reference
                               for reservation in decode_reservations}
                    checkpoints = tuple(by_bank.get(bank.auxiliary_id) for bank in banks)
                    decode_ids = torch.tensor([ref.unit_id if ref is not None else -1 for ref in checkpoints],
                                              dtype=torch.int64)
            elif steps is not None:
                if carrier.kv_restore_plan is not None or carrier.kv_save_plan is not None:
                    raise ValueError('Compact checkpoint planning owns its KV-tail copy plans.')
                # A newly selected source must not overwrite a still-bound
                # logical input; completion clears it after private progress.
                for seq, bank in zip(running, banks):
                    if seq.prefix_cache.restore.is_selected and bank.input_ref is not None:
                        raise ValueError('Compact restore requires an unbound request input.')
                # Acquire selected sources before save reservation: a new
                # partial checkpoint can share the same mutable trie anchor.
                sources = []
                for seq, bank in zip(running, banks):
                    restore = seq.prefix_cache.restore
                    if not restore.is_selected:
                        sources.append(-1)
                        continue
                    checkpoint, was_pinned = restore.node.state_checkpoint, restore.pinned
                    sources.append(self.state_checkpoints.bind_restore(seq))
                    bound.append((bank, restore, checkpoint, was_pinned))
                restore_pairs, save_pairs = self.state_checkpoints.prepare_prefill(running, steps)
                checkpoints = tuple(seq.prefix_cache.pending_save.node.state_checkpoint.state_reference
                                    if seq.prefix_cache.pending_save.is_pending else None for seq in running)
                if connector_token_lens is not None:
                    store_steps = self.scheduler.kv_connector.plan_compact_save_steps(
                        running, connector_token_lens, steps, skipped=store_skipped)
                    checkpoints = list(checkpoints)
                    for row, (bank, step) in enumerate(zip(banks, store_steps)):
                        if step and checkpoints[row] is None and bank.pending_checkpoint is None:
                            if not owner.get_num_free_optional():
                                store_skipped.append((int(running[row].seq_id), step, 'unit'))
                                continue
                            reference = owner.reserve_checkpoint(bank, step)
                            checkpoints[row] = reference
                            store_only.append(reference)
                    checkpoints = tuple(checkpoints)
                ids = [reference.unit_id if reference is not None else -1 for reference in checkpoints]
                prefill = replace(prefill, checkpoint_ids=torch.tensor(ids, dtype=torch.int64))
                source_ids = torch.tensor(sources, dtype=torch.int64)
                carrier = replace(carrier,
                                  kv_restore_plan=(self._make_kv_prefix_cache_copy_plan(restore_pairs)
                                                   if restore_pairs else None),
                                  kv_save_plan=(self._make_kv_prefix_cache_copy_plan(save_pairs)
                                                if save_pairs else None))
            if any(loaded_inputs):
                if source_ids is None:
                    source_ids = torch.full((len(banks),), -1, dtype=torch.int64)
                for row, loaded in enumerate(loaded_inputs):
                    if loaded is not None:
                        source_ids[row] = loaded[0]
            carrier = replace(carrier, ssm_checkpoint_steps=None)
            if inputs is not None:
                bank_ids = torch.tensor(
                    [bank.unit_ids + (-1,) * (owner.capacity.bank_width - len(bank.unit_ids)) for bank in banks],
                    dtype=torch.int64)
                state = SSMStateMetadata(bank_ids, torch.full((len(banks),), -1, dtype=torch.int64),
                                           torch.full((len(banks), inputs.max_q_seqlen if inputs.is_decoding else 1),
                                                      -1, dtype=torch.int64),
                                           partial_bank=not inputs.is_decoding)
                access = (owner.submit_decode(banks) if inputs.is_decoding else
                          owner.submit_prefill(banks, checkpoints=checkpoints))
            else:
                access = owner.submit_decode(banks, checkpoints=checkpoints)
            carrier = replace(carrier, ssm_state_access_id=access.access_id)
            if connector_token_lens is not None:
                # Store eligibility is independent of local APC admission and
                # credit. Only selected Store rows retain this shared producer.
                store_references = (tuple(ref if step else None for ref, step in zip(checkpoints, store_steps))
                                    if inputs is not None and steps is not None else ())
                metadata = self.scheduler.build_connector_meta(
                    running, connector_token_lens=connector_token_lens,
                    compact_state_references=store_references)
            if decode_reservations:
                self.state_checkpoints.attach_forward(access, running, final_checkpoints=checkpoints,
                                                      decode_reservations=decode_reservations)
            elif steps is not None and inputs is not None:
                # c=e uses one immutable producer as BOTH checkpoint and
                # final, never exposing it in the next writable bank. Capture
                # old input holds before binding the new final read identity.
                final_checkpoints = tuple(reference if step == history + length else None
                                          for reference, step, history, length in zip(
                                              checkpoints, steps, histories, lengths))
                self.state_checkpoints.attach_forward(access, running, final_checkpoints=final_checkpoints)
        except Exception:
            # This is a local preparation rollback, NOT RPC failure completion.
            if metadata is not None:
                self.scheduler.rollback_compact_connector_meta(metadata)
            if access is not None:
                owner.complete(access, success=False)
            for reference in store_only:
                if reference.phase == 'reserved':
                    owner.cancel_checkpoint(reference)
                else:
                    owner.release_reference(reference)
            for bank, restore, checkpoint, was_pinned in reversed(bound):
                owner.clear_input(bank)
                if not was_pinned:
                    checkpoint.pin_count -= 1
                    restore.pinned = False
            self.state_checkpoints.discard_decode(decode_reservations)
            if steps is not None and inputs is not None:
                for seq in running:
                    self.state_checkpoints.discard_save(seq)
            raise
        if store_skipped:
            self.scheduler.kv_connector.record_compact_save_skips(store_skipped)
        # Store-only reservation ownership transfers to its I/O access and,
        # for c=e, the request's immutable final input. No TrieNode is required.
        for reference in store_only:
            owner.release_reference(reference)
        if connector_token_lens is not None:
            payload['kv_connector_metadata'] = metadata
        if any(loaded_inputs):
            owner.consume_loaded_inputs(access)
        if state is not None:
            inputs.ssm_state_meta = state
            inputs.ssm_prefill_meta = prefill
            inputs.ssm_source_state_ids = source_ids
        else:
            delta.ssm_state_ids = bank_ids
            delta.ssm_checkpoint_state_ids = decode_ids
        payload['cache_inputs'] = carrier
        if inputs is None and steps is None:
            # This is the submitted snapshot, not bank.unit_ids after a later
            # freeze. Keep only host values; every dispatch still takes holds.
            self._last_compact_decode_banks = bank_signature

    def _prepare_prefill_cache_restore(
            self, messages: 'SeqList') -> tuple[torch.LongTensor | None, StateCacheCopyPlan | None]:
        """Acquire checkpoints and build prefill restore plans."""
        copy_plan = self.state_checkpoints.prepare_restore_batch(messages)
        state_restore_plan = _make_state_checkpoint_copy_plan(copy_plan.state_pairs)
        if state_restore_plan is None:
            return None, None

        kv_restore_plan = None
        if copy_plan.kv_block_pairs:
            kv_restore_plan = self._make_kv_prefix_cache_copy_plan(copy_plan.kv_block_pairs)
        return kv_restore_plan, state_restore_plan

    def _prepare_prefill_cache_save(
        self,
        messages: 'SeqList',
        save_steps: tuple[int, ...] | None,
    ) -> tuple[torch.LongTensor | None, StateCacheCopyPlan | None]:
        """Reserve checkpoints and build prefill save plans."""
        if self.spec_decoding and any(msg.logprob_start_pos >= 0 for msg in messages):
            # Scoring-only batches skip MTP, so cannot publish a checkpoint
            # containing both target and MTP KV.
            return None, None
        copy_plan = self.state_checkpoints.reserve_prefill_save_batch(messages, save_steps)
        state_save_plan = _make_state_checkpoint_copy_plan(copy_plan.state_pairs)
        kv_save_plan = None
        if copy_plan.kv_block_pairs:
            kv_save_plan = self._make_kv_prefix_cache_copy_plan(copy_plan.kv_block_pairs)
        return kv_save_plan, state_save_plan

    def _prepare_prefill_cache_inputs(self,
                                      messages: 'SeqList',
                                      save_steps: tuple[int, ...] | None = None,
                                      model_inputs: ModelInputs | None = None):
        """Acquire and reserve one-forward prefill checkpoint operations."""
        if not self._ssm_prefix_cache_enabled():
            if (self.compact_state_manager is None
                    or self.scheduler.cache_config.num_store_state_caches <= 0):
                return None
        if save_steps is not None and len(save_steps) != len(messages):
            raise ValueError('save_steps must have one entry per prefill sequence.')

        if self.compact_state_manager is not None:
            steps = save_steps if save_steps is not None else tuple(seq.num_valid_ids for seq in messages)
            planned_steps = []
            for seq, end in zip(messages, steps):
                if seq._seq_meta.compact_prefill_checkpoint_stride:
                    plan = plan_long_context_chunk(seq, end - seq.num_history_ids, include_multimodals=False)
                    if plan.chunk_end != end:
                        raise ValueError('Compact checkpoint planning disagrees with the scheduled forward end.')
                    planned_steps.append(plan.checkpoint_step)
                else:
                    planned_steps.append(end)
            steps = tuple(planned_steps)
            if self.spec_decoding and any(seq.logprob_start_pos >= 0 for seq in messages):
                steps = (0,) * len(messages)
            # No resources are acquired here: sampling/stopping preparation may
            # still fail. The final binder owns the checkpoint transaction.
            return CacheCheckpointInputs(ssm_checkpoint_steps=steps)

        kv_restore_plan, state_restore_plan = self._prepare_prefill_cache_restore(messages)
        kv_save_plan, state_save_plan = self._prepare_prefill_cache_save(messages, save_steps)

        state_save_end_offsets: tuple[int, ...] | None = None
        if (state_save_plan is not None and model_inputs is not None and any(
                getattr(getattr(seq, '_seq_meta', None), 'internal_prefill_checkpoint_stride', 0)
                for seq in messages)):
            bsz = len(messages)
            dst_slots = torch.full((bsz, ), -1, dtype=torch.int64)
            save_offsets = torch.zeros((bsz, ), dtype=torch.int64)
            end_offsets_list: list[int] = []
            has_internal = False
            q_lens = [int(v) for v in model_inputs.seq_length.tolist()]
            hist_lens = [int(v) for v in model_inputs.history_lengths.tolist()]
            for idx, seq in enumerate(messages):
                pending = getattr(getattr(seq, 'prefix_cache', None), 'pending_save', None)
                if pending is None or not pending.is_pending:
                    continue
                q_len = q_lens[idx]
                hist_len = hist_lens[idx]
                seq_end = hist_len + q_len
                save_step = int(pending.step)
                tail_delta = seq_end - save_step
                if tail_delta < 0 or tail_delta >= q_len:
                    raise ValueError(
                        f'Invalid internal prefill checkpoint offset: save_step={save_step}, '
                        f'history={hist_len}, q_len={q_len}.'
                    )
                end_offsets_list.append(tail_delta)
                if tail_delta > 0:
                    has_internal = True
                    dst_slots[idx] = int(pending.slot)
                    save_offsets[idx] = save_step - hist_len
            if has_internal:
                if len(end_offsets_list) != len(state_save_plan[0]):
                    raise ValueError(
                        'Internal prefill checkpoint plan length mismatch: '
                        f'got {len(end_offsets_list)} pending saves for {len(state_save_plan[0])} planned entries.'
                    )
                state_save_end_offsets = tuple(end_offsets_list)
                model_inputs.state_save_dst_slots = dst_slots
                model_inputs.state_save_offsets = save_offsets
                if getattr(self.config, 'swa_alignment', 0):
                    model_inputs.swa_save_offsets = tuple(save_offsets.tolist())

        if (kv_restore_plan is None and kv_save_plan is None and state_restore_plan is None
                and state_save_plan is None):
            return None
        return CacheCheckpointInputs(kv_restore_plan=kv_restore_plan,
                                     kv_save_plan=kv_save_plan,
                                     state_restore_plan=state_restore_plan,
                                     state_save_plan=state_save_plan,
                                     state_save_end_offsets=state_save_end_offsets)

    def _make_decode_cache_inputs(self, valid_seqs: 'SeqList', delta: ModelInputsDelta | None):
        """Keep direct compact outputs for the absolute-interval AR policy.

        Save-first, speculative and Store checkpoints require the accepted-output coordinator instead.
        """
        owner = self.compact_state_manager
        if owner is None or delta is None or len(valid_seqs) == 0 or not self._ssm_prefix_cache_enabled():
            return None

        decode_state_interval = self.config.prefix_cache_decode_state_interval
        if (decode_state_interval <= 0 or self.spec_decoding or delta.max_q_seqlen != 1):
            return None

        meta = valid_seqs[0]._seq_meta
        if (owner.capacity.max_update_tokens != 1 or meta.prefix_cache_decode_save_first
                or meta.enable_mooncake_store):
            return None
        # CPU token append follows the previous output event. Each queued
        # single-token target forward contributes one not-yet-appended token.
        steps = tuple(seq.num_valid_ids + sum(bool(access.bank_ids) for access in owner.bank_for(seq).accesses)
                      for seq in valid_seqs)
        steps = tuple(step if step % decode_state_interval == 0 else 0 for step in steps)
        return CacheCheckpointInputs(ssm_checkpoint_steps=steps) if any(steps) else None

    @torch.inference_mode()
    @record_function('create_model_inputs')
    def create_model_inputs(self, messages: 'SeqList', is_prefill: bool):
        """Create model inputs from messages.

        Args:
            messages (SeqList): The input messages.
        """
        batch_size = len(messages)
        # history lengths
        history_lengths = torch.tensor([msg.num_history_ids for msg in messages])

        # input ids
        token_ids = [msg.token_ids for msg in messages]

        input_ids = torch.as_tensor(np.concatenate(token_ids))[None]

        # seqlens
        is_decoding = not is_prefill
        if not is_decoding:
            seq_length = [len(tokens) for tokens in token_ids]
            seq_length = torch.tensor(seq_length, dtype=torch.long)
            max_q_seqlen = seq_length.max().item()
        else:
            max_q_seqlen = len(token_ids[0])
            seq_length = torch.full((batch_size, ), max_q_seqlen, dtype=torch.long)
        kv_seqlens = seq_length + history_lengths
        max_kv_seqlen = kv_seqlens.max().item()
        sum_kv_seqlen = kv_seqlens.sum().item()

        # block offsets
        block_offsets = self.scheduler.get_block_tables(messages)
        block_offsets = _tensorlize_block_offsets(block_offsets, dtype=self.torch_int_dtype)
        block_offsets = self._map_to_kernel_block_offsets(block_offsets)

        # num_ignored_history
        num_ignored_history = torch.tensor([msg.num_ignored_history for msg in messages])

        # model_metas
        model_metas = [msg.model_meta for msg in messages]

        # create model inputs for all required fields
        model_inputs = ModelInputs(
            input_ids=input_ids,
            seq_length=seq_length,
            history_lengths=history_lengths,
            block_offsets=block_offsets,
            is_decoding=is_decoding,
            num_ignored_history=num_ignored_history,
            max_q_seqlen=max_q_seqlen,
            max_kv_seqlen=max_kv_seqlen,
            sum_kv_seqlen=sum_kv_seqlen,
            model_metas=model_metas,
        )
        if is_prefill:
            model_inputs.merge_into_decode = any(
                getattr(getattr(seq, 'sampling_param', None), 'max_new_tokens', 1) > 0 for seq in messages)
            self._set_engram_prefix(model_inputs, messages)
            self._set_swa_prefill(model_inputs, messages)
            model_inputs = fill_logits_indices(model_inputs, messages, [len(ids) for ids in token_ids])
        model_inputs.may_cross_swa_boundary = is_decoding and self._may_cross_swa_boundary(messages, max_q_seqlen)

        # adapters
        self._set_adapter_ids(model_inputs, messages)

        # vision inputs
        vision_model_inputs = self._create_vision_model_inputs(messages, model_inputs)
        model_inputs.vision_inputs = vision_model_inputs

        # ssm
        if self.config.is_ssm:
            state_offsets = torch.tensor([msg.logical_state for msg in messages])
            model_inputs.state_offsets = state_offsets

        if self.config.use_mrope:
            mrope_pos_ids = [msg.mrope_pos_ids for msg in messages]
            mrope_pos_ids = torch.as_tensor(np.concatenate(mrope_pos_ids)).T
            model_inputs.mrope_pos_ids = mrope_pos_ids

        return model_inputs

    @torch.inference_mode()
    @record_function('create_model_inputs_long_context')
    def create_model_inputs_long_context(self,
                                         seq: 'SchedulerSequence',
                                         chunk_size: int,
                                         multimodals: 'MultiModalInputs|None' = None):
        """Create model inputs for long context messages."""
        token_ids = seq.token_ids[:chunk_size]
        input_ids = torch.as_tensor(token_ids)[None]
        q_seqlens = torch.tensor([chunk_size])
        history_lens = torch.tensor([seq.num_history_ids])

        # block offsets
        block_offsets = self.scheduler.get_block_tables([seq])
        block_offsets = torch.as_tensor(block_offsets[0], dtype=self.torch_int_dtype)[None]
        block_offsets = self._map_to_kernel_block_offsets(block_offsets)

        # num_ignored_history
        num_ignored_history = torch.tensor([seq.num_ignored_history])

        # model_metas
        model_metas = [seq.model_meta]

        kv_seqlens = q_seqlens + history_lens
        max_kv_seqlen = kv_seqlens.item()
        sum_kv_seqlen = max_kv_seqlen

        model_inputs = ModelInputs(
            input_ids=input_ids,
            seq_length=q_seqlens,
            history_lengths=history_lens,
            block_offsets=block_offsets,
            is_decoding=False,
            num_ignored_history=num_ignored_history,
            max_q_seqlen=q_seqlens.item(),
            max_kv_seqlen=max_kv_seqlen,
            sum_kv_seqlen=sum_kv_seqlen,
            model_metas=model_metas,
            is_chunk=True,
            may_cross_swa_boundary=False,
            merge_into_decode=getattr(getattr(seq, 'sampling_param', None), 'max_new_tokens', 1) > 0,
            prefill_next_token_ids=(torch.as_tensor(seq.token_ids[chunk_size:chunk_size + 1])
                                    if seq.prefill_input_shift else None),
        )
        self._set_engram_prefix(model_inputs, [seq])
        self._set_swa_prefill(model_inputs, [seq])
        model_inputs = fill_logits_indices(model_inputs, [seq], [chunk_size])

        # adapters
        self._set_adapter_ids(model_inputs, [seq])

        # vision inputs
        if multimodals is not None and len(multimodals) > 0:
            vision_model_inputs = VisionModelInputs(
                history_lengths=model_inputs.history_lengths,
                input_multimodals=[multimodals],
            )
            model_inputs.vision_inputs = vision_model_inputs

        # ssm
        if self.config.is_ssm:
            model_inputs.state_offsets = torch.tensor([seq.logical_state])

        # mrope
        if self.config.use_mrope:
            mrope_pos_ids = seq.mrope_pos_ids[:chunk_size]
            mrope_pos_ids = torch.as_tensor(mrope_pos_ids).T
            model_inputs.mrope_pos_ids = mrope_pos_ids

        return model_inputs

    def _may_cross_swa_boundary(self, seqs, max_q: int) -> bool:
        align = getattr(getattr(self, 'config', None), 'swa_alignment', 0)
        # The host history can lag the worker by one prefetched verify.
        return bool(align and any(
            seq.num_history_ids % align + 2 * max_q >= align
            or (getattr(seq, 'num_token_ids', 0) > max_q and seq.num_valid_ids % align + max_q >= align)
            for seq in seqs))

    def _decode_block_table(self, valid_seqs: 'SeqList', identity: bool):
        """Return the changed table and any proven append from the previous
        dispatch."""
        sig = None
        if identity:
            sig = tuple((seq.seq_id, blocks._uid, blocks.version, len(blocks))
                        for seq in valid_seqs if (blocks := getattr(seq, 'logical_blocks', None)) is not None)
            if len(sig) != len(valid_seqs):
                sig = None
        prev = self._last_decode_block_sig if getattr(self, '_last_forward_kind', None) == 'decode' else None
        if sig is not None and sig == prev:
            return None, 0, 0

        parent_version = copy_start = 0
        if sig is not None and prev is not None and len(prev) == len(sig):
            # A shorter row can grow into existing padding without changing
            # the table width. Find the earliest changed kernel column.
            starts = []
            for seq, old, new in zip(valid_seqs, prev, sig):
                if old[:2] != new[:2] or seq.logical_blocks.last_remap_version > old[2] or new[3] < old[3]:
                    break
                if new[3] > old[3]:
                    starts.append(old[3])
            else:
                if starts:
                    parent_version = self._block_table_version
                    copy_start = min(starts) * self.kernel_blocks_per_kv
        tables = self.scheduler.get_block_tables(valid_seqs)
        block_offsets = self._map_to_kernel_block_offsets(_tensorlize_block_offsets(tables, self.torch_int_dtype))
        self._block_table_version += 1
        self._last_decode_block_sig = sig
        return block_offsets, parent_version, copy_start

    @staticmethod
    def _history_bounds(seqs, max_step_tokens: int) -> tuple[int, int]:
        """Bound worker histories using survivors only, never a device
        length."""
        generated = total = 0
        penalty = ngram = False
        for seq in seqs:
            valid = getattr(seq, 'num_valid_ids', None)
            if valid is None:
                valid = seq.num_all_ids
            generated = max(generated, getattr(seq, 'num_new_tokens', valid))
            total = max(total, valid)
            policy = getattr(seq, 'sampling_param', None)
            penalty |= getattr(policy, 'repetition_penalty', 1.) not in (None, 1.)
            ngram |= bool(getattr(policy, 'repetition_ngram_size', 0))
        # Repetition penalty needs every generated token. Only n-gram has
        # a sliding window. Custom processors consume the full prompt too.
        if ngram and not penalty and _envs.repetition_window_size > 0:
            generated = min(generated, _envs.repetition_window_size)
        # The host may still be consuming the previous output when it
        # dispatches this step. Reserve both full verification widths.
        slack = 2 * max_step_tokens
        return int(generated + slack), int(total + slack)

    @torch.inference_mode()
    @record_function('create_model_inputs_delta')
    def create_model_inputs_delta(self):
        """Create model inputs delta from messages."""
        batch_size = len(self.running_seqs)
        assert batch_size > 0
        num_decode_tokens = self.engine_strategy.get_num_decode_tokens()
        num_required_tokens = self.engine_strategy.get_num_required_tokens()
        max_q_seqlen = num_decode_tokens
        prealloc_size = self.engine_strategy.get_prealloc_size(True)
        valid_mask = self.scheduler.schedule_running(self.running_seqs,
                                                     num_required_tokens=num_required_tokens,
                                                     prealloc_size=prealloc_size)

        identity = isinstance(self.engine_strategy, (AREngineStrategy, ARSpecEngineStrategy)) and all(valid_mask)
        if identity:
            indices_cpu = None
            valid_seqs, invalid_seqs = list(self.running_seqs), []
        else:
            self._invalidate_decode_cache()
            indices_cpu = np.flatnonzero(valid_mask)
            valid_seqs = [self.running_seqs[i] for i in indices_cpu]
            invalid_seqs = [seq for seq, valid in zip(self.running_seqs, valid_mask) if not valid]
            if not valid_seqs:
                return None, valid_seqs, invalid_seqs

        block_offsets, parent_version, copy_start = self._decode_block_table(valid_seqs, identity)
        if self.config.window_size > 0:
            num_ignored_history = torch.tensor([msg.num_ignored_history for msg in valid_seqs])
        elif identity:
            num_ignored_history = None
        else:
            num_ignored_history = torch.zeros(len(valid_seqs), dtype=torch.long)

        # num_all_ids can be one decode step stale here: EngineLoop prefetches
        # the next inputs before _finish_forward_output() advances the sequence,
        # so +max_q_seqlen recovers this forward's kv length. The bug was adding
        # max_q_seqlen AGAIN in the reductions, plus using batch_size (which
        # counts scheduler-dropped invalid seqs) instead of reducing over the
        # valid seqs only (#4024).
        kv_seqlens = [seq.num_all_ids + max_q_seqlen for seq in valid_seqs]
        sum_kv_seqlen = sum(kv_seqlens)
        max_kv_seqlen = max(kv_seqlens)

        max_generated_len, max_all_len = self._history_bounds(valid_seqs, max_q_seqlen)
        output = ModelInputsDelta(
            max_generated_len=max_generated_len,
            max_all_len=max_all_len,
            indices=None,
            block_offsets=block_offsets,
            indice_cpu=indices_cpu,
            max_q_seqlen=max_q_seqlen,
            max_kv_seqlen=max_kv_seqlen,
            sum_kv_seqlen=sum_kv_seqlen,
            num_ignored_history=num_ignored_history,
            may_cross_swa_boundary=self._may_cross_swa_boundary(valid_seqs, max_q_seqlen),
            is_identity=identity,
            batch_size=len(valid_seqs),
            block_table_version=self._block_table_version,
            block_table_parent_version=parent_version,
            block_copy_col_start=copy_start,
        )
        return output, valid_seqs, invalid_seqs

    def create_model_inputs_delta_valid_only(self):
        """Create model inputs delta for valid running seqs only.

        Only check validation, no resources will be scheduled.
        """
        from lmdeploy.pytorch.messages import MessageStatus
        batch_size = len(self.running_seqs)

        valid_mask = [seq.status == MessageStatus.RUNNING for seq in self.running_seqs]
        if all(valid_mask):
            return None, self.running_seqs, []

        valid_mask = np.array(valid_mask, dtype=bool)
        indices_cpu = np.arange(0, batch_size)[valid_mask]
        valid_seqs: list[SchedulerSequence] = [self.running_seqs[i] for i in indices_cpu]
        invalid_seqs: list[SchedulerSequence] = [self.running_seqs[i] for i in range(batch_size) if not valid_mask[i]]

        num_decode_tokens = self.engine_strategy.get_num_decode_tokens()
        max_q_seqlen = num_decode_tokens
        # Keep +max_q_seqlen (num_all_ids may be one decode step stale), but do
        # not add it a second time in the reductions or use batch_size (#4024).
        kv_seqlens = [seq.num_all_ids + max_q_seqlen for seq in valid_seqs]
        if len(kv_seqlens) == 0:
            sum_kv_seqlen = 0
            max_kv_seqlen = 0
        else:
            sum_kv_seqlen = sum(kv_seqlens)
            max_kv_seqlen = max(kv_seqlens)

        max_generated_len, max_all_len = self._history_bounds(valid_seqs, max_q_seqlen)
        output = ModelInputsDelta(
            max_generated_len=max_generated_len,
            max_all_len=max_all_len,
            indices=None,
            block_offsets=None,
            indice_cpu=indices_cpu,
            max_q_seqlen=max_q_seqlen,
            max_kv_seqlen=max_kv_seqlen,
            sum_kv_seqlen=sum_kv_seqlen,
            num_ignored_history=None,
            may_cross_swa_boundary=self._may_cross_swa_boundary(valid_seqs, max_q_seqlen),
            batch_size=len(valid_seqs),
        )

        return output, valid_seqs, invalid_seqs

    def update_running_seqs(self, running: 'SeqList', inputs: 'ModelInputs|None'):
        """Update running seqs."""
        is_decoding = inputs is None
        if self.long_context_chunker.enabled() and not is_decoding and inputs.is_chunk:
            # long context chunk does not need to update running seqs
            if (not getattr(self.config, 'swa_alignment', 0)
                    or self.long_context_chunker.seq.status == MessageStatus.RUNNING):
                self.long_context_chunker.update_step(inputs)
            else:
                self.long_context_chunker.clear()
            return

        # Prefill workers must advance chunk history above, but must not add
        # completed prefills to the decode-running list.
        if self.config.role == EngineRole.Prefill:
            return

        if is_decoding:
            self.running_seqs = running
        else:
            for seq in running:
                if seq.sampling_param.max_new_tokens > 0:
                    self.running_seqs.append(seq)

    def preempt_invalid_decode_seqs(self):
        """Return decode sequences rejected during prefetch to waiting."""
        to_evict_seqs = self.to_evict_seqs
        if len(to_evict_seqs) == 0:
            return
        self._invalidate_decode_cache()
        # A prefill fallback can already have readmitted a rejected decode or
        # moved it to media/remote I/O in this same prefetch turn. Its new owner
        # must not be evicted by the old decode rejection list.
        self.scheduler.preempt_seqs([
            seq for seq in to_evict_seqs
            if seq.status in (MessageStatus.RUNNING, MessageStatus.WAITING, MessageStatus.STOPPED)
        ])
        self.to_evict_seqs.clear()

    @torch.inference_mode()
    @record_function('make_forward_inputs')
    def _make_forward_inputs(self, prefill: bool, enable_empty: bool = False):
        """Make forward inputs for ModelAgent._async_step_background()"""
        return _ForwardInputsTask(self, prefill, enable_empty, self.busy_prefill_budget()).run()

    def _interleaved_prefill_enabled(self):
        return getattr(self.config, 'interleaved_prefill_tokens', 0) > 0 and self.config.role == EngineRole.Hybrid

    def _has_runnable_decode(self) -> bool:
        return getattr(self.config, 'role', EngineRole.Hybrid) == EngineRole.Hybrid and any(
            seq.status == MessageStatus.RUNNING for seq in self.running_seqs)

    def busy_prefill_budget(self) -> int | None:
        """Limit admission and first-chunk allocation only while real decode
        rows exist."""
        if not self._interleaved_prefill_enabled():
            return None
        if not self._has_runnable_decode():
            return None
        return min(self.config.interleaved_prefill_tokens, self.config.max_prefill_token_num)

    def observe_dp_round(self, round_id: int | None, prefetched_running: 'SeqList | None' = None, *,
                         target_round: int | None = None):
        """Estimate the next round from the last nonempty collective on the
        worker."""
        if round_id is None:
            self._next_dp_round = None
            self._dp_prefill_target_round = None
            return
        # None means no prefetch. An empty list means a queued connector
        # poll: only the workers know whether another rank supplied real work.
        if prefetched_running == []:
            self._next_dp_round = None
        else:
            self._next_dp_round = round_id + 1 + int(prefetched_running is not None)
        if target_round is not None:
            self._dp_prefill_target_round = max(getattr(self, '_dp_prefill_target_round', None) or 0, target_round)
        if getattr(self, '_deferred_prefill_rounds', 0) == 0:
            self._dp_last_unheld_round = max(getattr(self, '_dp_last_unheld_round', 0), round_id)

    def _prefill_delayer_active(self) -> bool:
        return (bool(getattr(self.config, 'enable_prefill_delayer', False))
                and getattr(self.config, 'role', EngineRole.Hybrid) == EngineRole.Hybrid
                and getattr(self.config, 'dp', 1) > 1)

    def _dp_period_active(self) -> bool:
        return (getattr(self.config, 'dp_prefill_period', 0) > 1
                and getattr(self.config, 'role', EngineRole.Hybrid) == EngineRole.Hybrid)

    def _dp_alignment_enabled(self) -> bool:
        return self._dp_period_active() or self._prefill_delayer_active()

    def _has_reclaimable_gpu_blocks(self) -> bool:
        scheduler = self.scheduler
        bm = getattr(scheduler, 'block_manager', None)
        if bm is None or bm.get_num_free_gpu_blocks() > 0:
            return True
        block_trie = getattr(scheduler, 'block_trie', None)
        if block_trie is not None and getattr(block_trie, 'enabled', False) and block_trie.has_evictable_blocks():
            return True
        load_coord = getattr(scheduler, 'kv_load_coordinator', None)
        for seq in getattr(scheduler, 'hanging', ()):
            if getattr(seq, 'num_blocks', 0) > 0 and (load_coord is None or not load_coord.is_remote_ready(seq)):
                return True
        return False

    def _active_gpu_block_usage(self) -> float | None:
        scheduler = self.scheduler
        bm = getattr(scheduler, 'block_manager', None)
        if bm is None:
            return None
        reserved = int(getattr(getattr(scheduler, 'cache_config', None), 'num_reserved_gpu_blocks', 0) or 0)
        capacity = bm.num_gpu_blocks - reserved
        if capacity <= 0:
            return 0.0
        block_trie = getattr(scheduler, 'block_trie', None)
        has_cached_or_stopped = (
            (block_trie is not None and getattr(block_trie, 'enabled', False))
            or any(getattr(seq, 'num_blocks', 0) > 0 for seq in getattr(scheduler, 'hanging', ()))
        )
        if has_cached_or_stopped and hasattr(scheduler, '_get_request_cache_blocks'):
            return scheduler._get_request_cache_blocks() / capacity
        return (capacity - bm.get_num_free_gpu_blocks()) / capacity

    def _has_prefillable_work(self) -> bool:
        if self.has_pending_long_context_chunk() or bool(getattr(self, 'mixed_chunks', None)):
            return True
        scheduler = self.scheduler
        if not scheduler.has_waiting() or scheduler.num_ready() + scheduler.num_running() >= self.config.max_batches:
            return False
        return self._has_reclaimable_gpu_blocks()

    def _delayer_should_release(self) -> bool:
        """A shared target overrides local interval, occupancy and chunk
        gates."""
        if not self._prefill_delayer_active():
            return False
        upcoming = getattr(self, '_next_dp_round', None)
        target = getattr(self, '_dp_prefill_target_round', None)
        return upcoming is not None and upcoming == target and self._has_prefillable_work()

    def _delayer_should_hold(self) -> bool:
        if (not self._prefill_delayer_active() or not self._has_runnable_decode()
                or self._delayer_should_release() or not self._has_prefillable_work()):
            return False
        # Allow one bootstrap decode to learn the clock. Once synchronized,
        # bound extra deferrals if feedback is late or a target is missed.
        if getattr(self, '_next_dp_round', None) is None:
            return self._deferred_prefill_rounds < 1
        return self._deferred_prefill_rounds < getattr(self.config, 'prefill_delayer_max_delay_passes', 6) + 4

    def protect_decode_turn(self) -> bool:
        """Keep a submitted prompt or prefix chunk from repeatedly displacing
        decode."""
        if self._prefill_delayer_active():
            if self._delayer_should_release():
                return False
            if self._delayer_should_hold():
                return True
            return getattr(self, '_decode_turn_pending', False) and self.busy_prefill_budget() is not None
        period = getattr(self.config, 'dp_prefill_period', 0)
        upcoming = getattr(self, '_next_dp_round', None)
        if self._dp_period_active() and upcoming is not None:
            # Delay only when the rank can do useful decode work. A local
            # bound still admits a waiter if asynchronous input delivery
            # repeatedly misses the shared phase.
            return upcoming % period != 0 and self._deferred_prefill_rounds < period and self._has_runnable_decode()
        return getattr(self, '_decode_turn_pending', False) and self.busy_prefill_budget() is not None

    def do_prefill_pnode(self):
        return True

    def do_prefill_default(self):
        # decoding if no waiting
        scheduler = self.scheduler
        pending_last_chunk = self._has_pending_last_long_context_chunk()

        if self._delayer_should_release():
            return True
        # do decoding if not waiting
        if not scheduler.has_waiting() and not pending_last_chunk:
            self._decode_count = 0
            return False
        if self.protect_decode_turn():
            return False
        if pending_last_chunk:
            return True

        ssm_prefix_cache = (
            bool(getattr(self.config, 'internal_prefill_checkpoint_stride', 0))
            and getattr(self.config, 'enable_prefix_caching', False)
        )
        if ssm_prefix_cache:
            eff_interval = (
                max(2, self.config.prefill_interval // 4)
                if getattr(self, 'spec_decoding', False)
                else self.config.prefill_interval
            )
            if self._decode_count >= eff_interval:
                return True
            num_active = scheduler.num_ready() + scheduler.num_running()
            max_batches = self.config.max_batches
            num_waiting = len(scheduler.waiting)
            if num_active < min(16, max_batches * 0.5) or num_waiting >= max(8, int(max_batches * 0.25)):
                return True
            # Steady-state decode protection: waiting seq.num_token_ids is a raw
            # pre-trie-match length (often 30K-245K when >90% is cached), so wait
            # until _decode_count reaches eff_interval to coalesce waiting turns.
            if not self._interleaved_prefill_enabled():
                self._decode_count += 1
            return False

        # force prefill if too many consecutive decode rounds
        if self._decode_count >= self.config.prefill_interval:
            return True

        # do prefill if too much tokens
        waiting = scheduler.waiting
        token_count = 0
        for seq in waiting:
            token_count += seq.num_token_ids
            if token_count >= self.config.max_prefill_token_num:
                return True

        # prefill if no enough running
        num_ready = scheduler.num_ready()
        num_running = scheduler.num_running()
        max_batches = self.config.max_batches
        if num_ready + num_running < max_batches * 0.5:
            return True

        # Interleaving counts decode after the executor accepts the submission.
        if not self._interleaved_prefill_enabled():
            self._decode_count += 1
        return False

    def do_prefill_chunked(self):
        """Chunked prefill strategy.

        both dp=1 and dp>1 are supported.
        """
        if self._delayer_should_release():
            return True
        return not self.scheduler.has_ready() and not self.protect_decode_turn()

    def _add_delayer_signals(self, forward_inputs: dict, kind: str):
        """Report the wait before charging this submission to the delay
        budget."""
        # A newly admitted chunk is still READY until the engine activates it.
        # Checking its liveness now would clear the continuation before dispatch.
        has_waiting = kind == 'long_context_chunk' or self._has_prefillable_work()
        must = False
        if has_waiting and kind == 'decode':
            low_wm = getattr(self.config, 'prefill_delayer_token_usage_low_watermark', None)
            below_wm = False
            if low_wm is not None:
                usage = self._active_gpu_block_usage()
                below_wm = usage is not None and usage < low_wm

            upcoming = getattr(self, '_next_dp_round', None)
            target = getattr(self, '_dp_prefill_target_round', None)
            # Workers echo the last target, including zero before arming.
            # Only a target missed during this wait should trigger a retry.
            missed_target = (upcoming is not None and target is not None and upcoming > target
                             and target > getattr(self, '_dp_last_unheld_round', 0)
                             and self._deferred_prefill_rounds > 0)
            max_passes = getattr(self.config, 'prefill_delayer_max_delay_passes', 6)
            # Include this decode and the one that may already be prefetched.
            must = self._deferred_prefill_rounds + 2 >= max_passes or below_wm or missed_target
        forward_inputs['dp_has_waiting_prefill'] = bool(has_waiting)
        forward_inputs['dp_must_prefill'] = bool(must)

    async def _send_next_inputs_impl(self, enable_empty: bool = False):
        try:
            return await self._dispatch_inputs(enable_empty)
        except BaseException:
            # Neither local preparation failures nor failed/cancelled RPCs
            # establish a worker-side predecessor for either cache.
            self._invalidate_decode_cache()
            raise

    async def _dispatch_inputs(self, enable_empty: bool):
        self.scheduler.resume_completed_migrations()
        prefill = self.do_prefill()
        forward_inputs = self._make_forward_inputs(prefill, enable_empty)
        hot = self.scheduler.hot_swa if getattr(self.config, 'hot_swa_enabled', False) else None
        if forward_inputs is None:
            if not hot or not hot.pending:
                return None, None
            forward_inputs = dict(running=[], inputs=None, delta=None, kv_connector_metadata=None, cache_inputs=None)
        next_running = forward_inputs.pop('running')
        inputs = forward_inputs['inputs']
        if (inputs is not None and not inputs.is_dummy and (not inputs.is_chunk or inputs.is_last_chunk)
                and any(seq.pd_prompt_tokens is not None for seq in next_running)):
            carrier = forward_inputs['cache_inputs'] or CacheCheckpointInputs()
            forward_inputs['cache_inputs'] = replace(carrier, pd_export=True)
        if logger.level <= logging.DEBUG and inputs is not None:
            logger.debug(f'Sending forward inputs: {inputs.log_info()}')
            session_ids = [seq.session_id for seq in next_running]
            logger.debug(f'Forward session_ids: {session_ids}')
        if self.config.enable_decode_checkpoints:
            carrier = forward_inputs['cache_inputs'] or CacheCheckpointInputs()
            snapshot = self.scheduler.decode_checkpoints.prepare(
                next_running, inputs, forward_inputs['delta'], access_id=carrier.ssm_state_access_id)
            if snapshot is not None:
                batch_id, plan = snapshot
                forward_inputs['cache_inputs'] = replace(carrier, decode_save_plan=plan, decode_save_id=batch_id)
        kind = self._forward_kind(inputs, forward_inputs['delta'])
        delayer = self._prefill_delayer_active()
        if delayer and kind is not None and (inputs is None or not inputs.is_dummy):
            self._add_delayer_signals(forward_inputs, kind)
        width = 0
        if hot is not None and hot.index.capacity:
            forward_inputs['cache_inputs'] = self._plan_hot_swa(
                hot, next_running, inputs, forward_inputs['cache_inputs'])
            if inputs is None and forward_inputs['delta'] is not None:
                width = forward_inputs['delta'].max_q_seqlen
                for seq in next_running:
                    seq.prefix_cache.swa_inflight_tokens += width
        swa_prefill = (getattr(self.config, 'swa_alignment', 0) and inputs is not None
                       and not inputs.is_dummy and not getattr(inputs, 'is_decoding', False))
        if swa_prefill:
            for seq in next_running:
                seq.prefix_cache.swa_prefill_inflight += 1
        if next_running and getattr(self.config, 'role', None) == EngineRole.Decode:
            # Session cancellation can run during forward_async. The new
            # forward already owns its block table at that point.
            forward_id = self.scheduler.sequence_lifecycle.submit_pd_forward(next_running)
            carrier = forward_inputs['cache_inputs'] or CacheCheckpointInputs()
            forward_inputs['cache_inputs'] = replace(carrier, pd_forward_id=forward_id)
        observe = TRACE_ENABLED or getattr(self.config, 'enable_metrics', False)
        trace_batch = begin_prefill(next_running, inputs, observe=observe)
        try:
            receipt = await self.executor.forward_async(forward_inputs)
        except BaseException as exc:
            # Failed/cancelled dispatch cannot establish a retained table.
            # Its physical holds still require the existing worker drain.
            uncertain = getattr(self.executor, 'may_partially_submit', False) is True
            if swa_prefill and not uncertain:
                for seq in next_running:
                    pc = seq.prefix_cache
                    pc.swa_prefill_inflight = max(0, pc.swa_prefill_inflight - 1)
            self._last_compact_decode_banks = None
            if hot is not None:
                plan = forward_inputs['cache_inputs'] or CacheCheckpointInputs()
                hot.rollback_dispatch(plan.hot_swa_commit_plan, plan.hot_swa_restore_plan, plan.hot_swa_flush_plan,
                                      running=next_running, width=width,
                                      uncertain=uncertain)
            discard_prefill(trace_batch, 'submit', type(exc).__name__)
            raise
        if hot is not None and (carrier := forward_inputs['cache_inputs']) is not None:
            if asyncio.isfuture(receipt):
                # Driver-only metadata. Do not mutate a worker's input dict.
                forward_inputs = dict(forward_inputs, hot_swa_receipt=receipt)
            else:
                hot.dispatched(carrier.hot_swa_flush_plan + carrier.hot_swa_commit_plan, carrier.hot_swa_restore_plan)
        self._last_forward_kind = kind
        if self._interleaved_prefill_enabled():
            self._record_interleaved_dispatch(inputs)
        elif self._dp_period_active() or delayer:
            self._record_dp_alignment_dispatch(inputs)
        self.scheduler.tick()
        self.forward_inputs = forward_inputs
        if trace_batch is not None:
            # Do not mutate the payload retained by the executor or send
            # observer state to model workers.
            forward_inputs = dict(forward_inputs, prefill_trace=trace_batch)
        return forward_inputs, next_running

    def _has_deferred_prefill_work(self) -> bool:
        if self._prefill_delayer_active():
            return self._has_prefillable_work()
        chunker = getattr(self, 'long_context_chunker', None)
        return (self.scheduler.has_waiting() or (chunker is not None and chunker.enabled())
                or bool(getattr(self, 'mixed_chunks', None)))

    def _record_dp_alignment_dispatch(self, inputs: ModelInputs | None) -> bool:
        """Advance the local estimate only for accepted, nonempty forwards."""
        if self._last_forward_kind is None or (inputs is not None and inputs.is_dummy):
            self._next_dp_round = None
            return False
        if self._last_forward_kind == 'decode' and self._dp_alignment_enabled() and self._has_deferred_prefill_work():
            self._deferred_prefill_rounds += 1
        else:
            self._deferred_prefill_rounds = 0
        if getattr(self, '_next_dp_round', None) is not None:
            if not self._deferred_prefill_rounds:
                self._dp_last_unheld_round = self._next_dp_round
            self._next_dp_round += 1
        return True

    def _record_interleaved_dispatch(self, inputs: ModelInputs | None):
        """Only interleaving moves decode interval accounting to dispatch."""
        if not self._record_dp_alignment_dispatch(inputs):
            return
        self._decode_turn_pending = self._last_forward_kind != 'decode'
        if not self._decode_turn_pending and self.scheduler.has_waiting():
            self._decode_count += 1

    async def send_next_inputs(self):
        result = await self._send_next_inputs_impl()
        if (result[1] is None and (self._interleaved_prefill_enabled() or self._dp_alignment_enabled())
                and self.to_evict_seqs and self.scheduler.has_waiting()):
            # No earlier forward is in flight on this entry point. Finish the
            # rejected decode rows before admitting any of them again. During
            # prefetch the engine must wait for the current output to do this.
            self.preempt_invalid_decode_seqs()
            result = await self._send_next_inputs_impl()
        return result

    async def prefetch_next_inputs(self):
        # send next forward
        logger.debug('Prefetching next forward inputs.')
        return await self._send_next_inputs_impl(enable_empty=True)


def build_inputs_maker(engine: 'Engine'):
    """Build inputs makers."""
    from lmdeploy.pytorch.paging.compact_state import SSMStateManager

    config = InputsMakerConfig.from_engine(engine)
    return InputsMakerAsync(
        executor=engine.executor,
        scheduler=engine.scheduler,
        state_checkpoints=engine.scheduler.state_checkpoints,
        adapter_manager=engine.adapter_manager,
        engine_strategy=engine.engine_strategy,
        sampling_strategy=engine.sampling_strategy,
        model_agent_strategy=engine.model_agent_strategy,
        config=config,
        compact_state_manager=(engine.scheduler.state_manager
                               if isinstance(engine.scheduler.state_manager, SSMStateManager) else None),
    )
