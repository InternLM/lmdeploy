# Copyright (c) OpenMMLab. All rights reserved.
"""Engine-loop input construction for the LMDeploy PyTorch backend.

This module converts scheduler decisions into model-agent inputs.  Most helpers
build tensor fields for full-batch ``ModelInputs``; ``InputsMakerAsync`` is the
coordinator that chooses prefill/chunk/decode work, attaches per-forward
metadata, dispatches it to the executor, and updates local running state.
"""
import logging
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.profiler import record_function

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata
from lmdeploy.pytorch.config import MixedPrefillConfig, ModelCapabilities, compute_mixed_prefill_budget
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.long_context import (
    get_long_context_chunk_capacity,
    get_long_context_chunk_limit,
    has_long_context_multimodal,
    limit_long_context_checkpoint,
    mixed_chunk_budget,
    mixed_prefill_eligible,
    plan_long_context_chunk,
    refresh_store_checkpoint_split,
    sort_long_context_multimodals,
)
from lmdeploy.pytorch.messages import MessageStatus
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta, PrefillLayout, VisionModelInputs
from lmdeploy.pytorch.trace import begin_prefill, discard_prefill
from lmdeploy.trace import ENABLED as TRACE_ENABLED
from lmdeploy.utils import get_logger

from .cache_inputs import CacheCheckpointInputs, StateCacheCopyPlan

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
class InputsMakerConfig(MixedPrefillConfig):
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
    max_active_prefills: int = 4
    enable_microbatch: bool = False
    model_paradigm: str = 'ar'

    @staticmethod
    def from_engine(engine: 'Engine'):
        cache_config = engine.cache_config
        model_config = engine.model_config
        single_prefill = getattr(cache_config, 'requires_single_prefill', False)
        prefill_interval = engine.engine_config.prefill_interval
        kwargs = dict()
        if prefill_interval is not None:
            if not isinstance(prefill_interval, int) or prefill_interval <= 0:
                raise ValueError('engine.engine_config.prefill_interval must be a positive int '
                                f'or None, but got {prefill_interval!r}')
            kwargs['prefill_interval'] = prefill_interval
        capabilities = getattr(model_config, 'capabilities', ModelCapabilities())
        enabled = (getattr(cache_config, 'enable_mixed_prefill_decode', False)
                   or getattr(engine.engine_config, 'enable_mixed_prefill_decode', False)
                   or (capabilities.default_mixed_prefill_decode
                       and not getattr(engine.engine_config, '_mixed_explicit', False)))
        return InputsMakerConfig(
            capabilities=capabilities,
            enable_mixed_prefill_decode=(enabled and capabilities.supports_mixed_prefill_decode
                                         and getattr(engine.dist_config, 'dcp', 1) == 1
                                         and not getattr(engine.misc_config, 'memdecode_config', None)
                                         and getattr(cache_config, 'device_type', 'cuda') == 'cuda'),
            max_mixed_prefill_tokens=getattr(cache_config, 'max_mixed_prefill_tokens', 0),
            mixed_prefill_target_step_ms=getattr(cache_config, 'mixed_prefill_target_step_ms', 16.0),
            mixed_prefill_min_final_chunk_tokens=capabilities.mixed_prefill_min_final_chunk_tokens,
            mixed_prefill_chunk_alignment=capabilities.mixed_prefill_chunk_alignment,
            enable_microbatch=getattr(engine.dist_config, 'enable_microbatch', False),
            model_paradigm=getattr(model_config, 'model_paradigm', 'ar'),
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
            dp=engine.dist_config.dp,
            enable_chunked_prefill=engine.misc_config.enable_chunked_prefill,
            requires_single_prefill=single_prefill,
            interleaved_prefill_tokens=0 if single_prefill else max(0, _envs.interleaved_prefill_tokens),
            dp_prefill_period=max(0, _envs.dp_prefill_period),
            use_mrope=model_config.use_mrope,
            enable_replayssm=model_config.enable_replayssm,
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

    def __init__(self, max_prefill_token_num: int, min_final_chunk_tokens: int = 0, chunk_alignment: int = 0):
        self.tail_floor = min_final_chunk_tokens
        self.tail_kwargs = dict(min_final_chunk_tokens=min_final_chunk_tokens, chunk_alignment=chunk_alignment)
        self.max_prefill_token_num = max_prefill_token_num

        # long prefill seq
        self.clear()

    def enabled(self):
        """Is enabled."""
        return self.seq is not None

    def is_long_context(self, seq: 'SchedulerSequence', token_budget: int | None = None):
        """Is long context."""
        capacity = self.max_prefill_token_num if token_budget is None else token_budget
        limit = get_long_context_chunk_limit(seq, capacity, self.tail_floor)
        if seq._seq_meta.prefill_save_alignment:
            plan = plan_long_context_chunk(seq, limit, include_multimodals=False, **self.tail_kwargs)
            return not plan.is_last_chunk
        return seq.num_token_ids > min(capacity, limit)

    def set_seq(self, seq: 'SchedulerSequence', token_budget: int | None = None):
        """Set the sequence currently being chunked."""
        self.seq = seq
        self.next_step = seq.num_history_ids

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

        limit = limit_long_context_checkpoint(seq, self.max_prefill_num, self.tail_floor)
        plan = plan_long_context_chunk(seq, limit, self.multimodals, **self.tail_kwargs)
        return plan.chunk_size, plan.multimodals

    def is_last_chunk(self):
        """Is last chunk."""
        if self.seq is None:
            return True
        limit = limit_long_context_checkpoint(self.seq, self.max_prefill_num, self.tail_floor)
        if self.seq._seq_meta.prefill_save_alignment:
            return plan_long_context_chunk(self.seq, limit, self.multimodals,
                                           include_multimodals=False, **self.tail_kwargs).is_last_chunk
        return self.seq.num_token_ids <= limit

    def clear(self):
        """Clear."""
        self.seq: SchedulerSequence = None
        self.multimodals: MultiModalInputs = defaultdict(list)
        self.next_step: int = 0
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


class MixedPrefillCapacityError(RuntimeError):
    """A quiescent prompt cannot fit even after dropping all of its KV."""

    def __init__(self, seq):
        super().__init__(f'Insufficient KV cache for prompt in session {seq.session_id} after reclamation')
        self.seq = seq


class MixedChunkQueue:
    """Round-robin active prompts.

    The sequence owns the absolute cursor.
    """

    def __init__(self):
        self.rows = deque()
        self.keys = {}
        self.serial = 0
        # Hold the next exclusive turn through the last active chunk. Admission
        # must not reopen when a new arrival changes the head of WAITING.
        self.deferred_waiter = None

    def __len__(self):
        return len(self.rows)

    def check_enable(self):
        if self.deferred_waiter is not None and self.deferred_waiter.status != MessageStatus.WAITING:
            self.deferred_waiter = None
        for seq in tuple(self.rows):
            if seq.status != MessageStatus.RUNNING:
                self.remove(seq)

    def prioritize_tail(self, budget, floor, alignment, capacity):
        """Let the first finishable protected tail take a full turn before
        sharing."""
        if 0 < floor <= budget:
            for index, seq in enumerate(self.rows):
                if seq.num_history_ids and 0 < seq.num_token_ids < 2 * floor:
                    if seq.num_token_ids <= mixed_chunk_budget(seq, budget, floor, alignment, capacity):
                        self.rows.rotate(-index)
                        return

    def key(self, seq):
        if seq.seq_id not in self.keys:
            self.serial += 1
            return (seq.seq_id, self.serial)
        return self.keys[seq.seq_id]

    def add(self, seq, key):
        if seq.seq_id not in self.keys:
            self.rows.append(seq)
            self.keys[seq.seq_id] = key

    def remove(self, seq):
        if self.keys.pop(seq.seq_id, None) is not None:
            self.rows = deque(s for s in self.rows if s is not seq)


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
        self.decode_admitted = False
        selected = self._select_mixed_work()
        if imported:
            inputs = maker.create_model_inputs(imported, False)
            delta, maker.running_seqs, _ = maker.create_model_inputs_delta_valid_only()
            carrier = CacheCheckpointInputs(pd_first_token_ids=tuple(int(seq.generated_ids[0]) for seq in imported))
            self.result.set_work(imported, inputs, delta,
                                 maker.model_agent_strategy.make_extra_inputs(imported, inputs), cache_inputs=carrier)
            for seq in imported:
                seq.pd_decode_pending = False
        elif not selected and maker.long_context_chunker.enabled():
            seq = maker.long_context_chunker.seq
            if seq._seq_meta.store_checkpoint_interval:
                refresh_store_checkpoint_split(seq, self.scheduler.kv_connector)
            self._select_active_chunk_work()
        elif not selected and state.prefill:
            self._select_prefill_work()

        # 2. Waiting-long admission failure can still fall back to short
        # prefill. Active chunk reservation failure means KV is pinned by
        # running work; let decode drain blocks instead of admitting more
        # prefill.
        if not selected and self._can_fallback_to_short_prefill():
            self._try_short_prefill()

        # 3. If no prefill/chunk payload was selected, run decode so active
        # requests make progress and can release cache pressure.
        if not selected and not self.decode_admitted and self._can_try_decode():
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
            if connector_token_lens and maker.config.is_ssm:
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
                if cache_inputs.state_save_plan is not None:
                    prev_src, prev_dst = cache_inputs.state_save_plan
                    src, dst = prev_src + src, prev_dst + dst
                result.cache_inputs = replace(cache_inputs, state_save_plan=(src, dst))
        if result.is_empty():
            return None
        return self._build_payload()

    def _select_mixed_work(self):
        maker = self.maker
        cfg = maker.config
        if not getattr(cfg, 'enable_mixed_prefill_decode', False) or maker.long_context_chunker.enabled():
            return False
        if not maker.can_mix():
            return False
        queue = maker.mixed_chunks
        queue.check_enable()
        scheduler = self.scheduler
        waiting = scheduler.waiting
        if not queue and not waiting:
            maker._zero_budget_rounds = 0
            maker._mixed_rounds = 0
            return False
        live = [s for s in maker.running_seqs if s.status == MessageStatus.RUNNING]
        # After an exclusive turn, give pending mixed work at least one
        # opportunity even when prefill_interval is one. If an overdue
        # compatible waiter now has both a free slot and positive token room,
        # do not let another exclusive waiter jump ahead of it.
        decode_width = maker.engine_strategy.get_num_decode_tokens()
        has_room = cfg.max_prefill_token_num - len(live) * decode_width > 0
        has_slot = bool(queue) or scheduler.num_ready() + scheduler.num_running() < cfg.max_batches
        compat_due = (maker._zero_budget_rounds >= cfg.prefill_interval and has_room and has_slot
                      and (bool(queue) or any(map(mixed_prefill_eligible, waiting))))
        if not compat_due and queue.deferred_waiter is None and maker._mixed_rounds >= max(1, cfg.prefill_interval - 1):
            queue.deferred_waiter = next((s for s in waiting if not mixed_prefill_eligible(s)), None)
        if not compat_due and queue.deferred_waiter is not None and not queue:
            if live and maker._dp_mixed_phase_deferred():
                self._try_decode()
                return True
            self.result = self._schedule_prefill(priority_seq=queue.deferred_waiter)
            if self.result.running:
                queue.deferred_waiter = None
                maker._mixed_rounds = 0
            elif live:
                self._try_decode()
            return True
        release_fn = getattr(maker, '_delayer_should_release', None)
        release = bool(release_fn()) if callable(release_fn) else False
        if not has_room and has_slot and not (live and maker._dp_mixed_phase_deferred()):
            due = release or queue.deferred_waiter is not None or maker._zero_budget_rounds >= cfg.prefill_interval
            if due and (self.state.prefill or maker._last_forward_kind == 'decode' or release):
                # Decide before reserving decode blocks. A saturated verifier
                # can only release a new waiter on a standalone prefill turn.
                if not queue and waiting:
                    maker._zero_budget_rounds = 0
                    self.state.prefill = True
                    return False
                if queue and self._drain_mixed_chunk():
                    maker._zero_budget_rounds = 0
                    return True
        if not live:
            self.state.prefill = True
            if queue:
                self._drain_mixed_chunk()
                return True
            return False
        if not all(map(mixed_prefill_eligible, live)):
            if not queue:
                return False
            if not maker._dp_mixed_phase_deferred() and (
                    self.state.prefill or maker._last_forward_kind == 'decode' or release):
                if self._drain_mixed_chunk():
                    return True
            self._try_decode()
            return True

        delta, decode, invalid = maker.create_model_inputs_delta()
        self.decode_admitted = True
        maker.to_evict_seqs = invalid
        if not decode:
            self.state.prefill = True
            if queue:
                self._drain_mixed_chunk()
                return True
            return False

        self.result.set_work(decode, None, delta, None)
        k = len(decode)
        budget, capacity = self._mixed_budget(decode, delta, queue, waiting)
        if not budget:
            return True

        # Reserve a share for new arrivals while rotating the first active row.
        max_new = max(0, min(cfg.max_active_prefills, cfg.max_batches - k) - len(queue))
        waiting_slots = 0 if (queue.deferred_waiter is not None and (queue or not compat_due)) else min(
            max_new, len(waiting))
        floor = cfg.mixed_prefill_min_final_chunk_tokens
        queue.prioritize_tail(budget, floor, cfg.mixed_prefill_chunk_alignment, capacity)
        rows = []
        blocked = False
        for i in range(len(queue)):
            if not budget:
                break
            seq = queue.rows[0]
            queue.rows.rotate(-1)
            share = max(1, budget // (len(queue) - i + waiting_slots))
            row_budget = budget
            if floor and seq.num_token_ids < 2 * floor:
                # Borrow only for the row that needs it. A failed reservation
                # must leave the ordinary budget intact for other rows.
                row_budget = mixed_chunk_budget(seq, budget, floor, cfg.mixed_prefill_chunk_alignment, capacity)
                if seq.num_token_ids <= row_budget:
                    share = seq.num_token_ids
                elif rows and seq.num_history_ids and seq.num_token_ids - share < floor:
                    # Leave a protected suffix intact for the next full turn.
                    continue
            plan = maker.plan_active_chunk(seq, share, capacity)
            if plan.chunk_size <= 0 or plan.chunk_size > row_budget:
                continue
            if not self._reserve_chunk(seq, plan.chunk_size, plan.is_last_chunk):
                blocked = True
                continue
            rows.append(seq)
            budget = max(0, budget - plan.chunk_size)
            capacity -= plan.chunk_size
        if waiting_slots and budget and not blocked:
            # A failed decode allocation may already have returned the old
            # request to WAITING. Never readmit it in this same forward.
            excluded = {id(s) for s in invalid if s.status == MessageStatus.WAITING}
            rows.extend(scheduler.schedule_mixed_prefill(
                budget, max_new, prealloc_size=maker.engine_strategy.get_prealloc_size(True),
                min_prealloc_size=maker.engine_strategy.get_num_required_tokens(),
                min_final_chunk_tokens=cfg.mixed_prefill_min_final_chunk_tokens,
                chunk_alignment=cfg.mixed_prefill_chunk_alignment, token_capacity=capacity,
                eligible_fn=lambda seq: id(seq) not in excluded))
        if not rows:
            return True
        inputs = maker.create_mixed_prefill_inputs(rows, k)
        steps = tuple(s.num_history_ids + n for s, n in zip(rows, inputs.prefill_layout.lengths))
        cache = maker._prepare_prefill_cache_inputs(rows, save_steps=steps)
        extra = maker.model_agent_strategy.make_extra_inputs(rows, inputs)
        self.result.set_work(decode + rows, inputs, delta, extra, cache_inputs=cache)
        return True

    def _mixed_budget(self, decode, delta, queue, waiting):
        """Return the soft prefill budget and the physical ceiling for a
        protected tail."""
        maker = self.maker
        cfg = maker.config
        k = len(decode)
        room = cfg.max_prefill_token_num - k * delta.max_q_seqlen
        has_compat = bool(queue) or any(map(mixed_prefill_eligible, waiting))
        if not has_compat:
            maker._zero_budget_rounds = 0
            maker._mixed_rounds += 1
            return 0, 0
        has_slot = bool(queue) or self.scheduler.num_ready() + self.scheduler.num_running() < cfg.max_batches
        if room <= 0 or not has_slot:
            # Do not burn compatible wait age or award exclusive credit while
            # an in-flight turn occupies the last batch slot.
            maker._zero_budget_rounds += 1
            if room <= 0:
                maker._mixed_rounds += 1
            return 0, 0
        if maker._dp_mixed_phase_deferred():
            return 0, 0
        maker._mixed_rounds += 1
        budget = compute_mixed_prefill_budget(
            decode, queue.rows[0] if queue else waiting[0], max_batches=cfg.max_batches,
            max_mixed_prefill_tokens=cfg.max_mixed_prefill_tokens,
            max_prefill_token_num=cfg.max_prefill_token_num, decode_width=delta.max_q_seqlen,
            target_step_ms=cfg.mixed_prefill_target_step_ms, capabilities=cfg.capabilities)
        if not budget:
            # The estimate can round to zero despite available physical room.
            maker._zero_budget_rounds += 1
            release_fn = getattr(maker, '_delayer_should_release', None)
            release = bool(release_fn()) if callable(release_fn) else False
            if k >= cfg.max_batches or (not release and maker._zero_budget_rounds < cfg.prefill_interval):
                return 0, 0
            budget = min(room, cfg.max_mixed_prefill_tokens or room,
                         max(cfg.block_size, cfg.mixed_prefill_min_final_chunk_tokens))
        maker._zero_budget_rounds = 0
        floor = cfg.mixed_prefill_min_final_chunk_tokens
        capacity = budget
        if 0 < floor <= budget:
            # A short protected tail may exceed the soft turn budget, but
            # never the physical room left after reserving all verifier rows.
            capacity = min(room, max(budget, 2 * floor - 1))
        return budget, capacity

    def _drain_mixed_chunk(self):
        """A decode batch may disappear between chunks.

        Drain one prompt in prefill mode.
        """
        maker = self.maker
        queue = maker.mixed_chunks
        for _ in range(len(queue)):
            seq = queue.rows[0]
            queue.rows.rotate(-1)
            plan = maker.plan_active_chunk(seq, maker.config.max_prefill_token_num)
            if not self._reserve_chunk(seq, plan.chunk_size, plan.is_last_chunk):
                continue
            inputs = maker.create_mixed_prefill_inputs([seq], 0)
            inputs.is_chunk = True
            inputs.is_last_chunk = plan.is_last_chunk
            delta, maker.running_seqs, _ = maker.create_model_inputs_delta_valid_only()
            cache = maker._prepare_prefill_cache_inputs([seq], save_steps=(plan.chunk_end,))
            extra = maker.model_agent_strategy.make_extra_inputs([seq], inputs)
            self.result.set_work([seq], inputs, delta, extra, cache_inputs=cache)
            return True
        if len(queue) > 1 and self._reclaim_queued_prompt():
            return self._drain_mixed_chunk()
        if len(queue) == 1 and not self.scheduler.has_ready() and self.scheduler.num_running() == 1:
            return self._retry_lone_prompt(queue.rows[0])
        return False

    def _retry_lone_prompt(self, seq):
        """Break an ancestor pin once, at a boundary with no outstanding
        forward."""
        # Normal reservation already reclaimed all available leaves. Releasing
        # our own refs can expose a private suffix's canonical ancestors.
        pages = seq.num_blocks + len(seq.prefix_cache.recompute_overlap.trie_block_map)
        if not self._reclaim_queued_prompt():
            return False
        self.scheduler.block_trie.evict(pages)
        minimum = self.maker.engine_strategy.get_num_required_tokens() if seq.sampling_param.max_new_tokens else 0
        if not self.scheduler.block_manager.can_allocate(seq, minimum):
            seq.state.stop()
            raise MixedPrefillCapacityError(seq)
        # Single-owner replay cannot cycle back through the mixed queue.
        self.result = self._schedule_prefill(priority_seq=seq)
        return bool(self.result.running)

    def _reclaim_queued_prompt(self):
        """Recompute a queued prompt only at a quiescent, decode-free
        boundary."""
        maker = self.maker
        queue = getattr(maker, 'mixed_chunks', None)
        if not queue or self.state.enable_empty or any(s.status == MessageStatus.RUNNING for s in maker.running_seqs):
            return False
        queue.check_enable()
        if not queue:
            return False
        victim = queue.rows[-1]
        self.scheduler.preempt_seqs([victim])
        victim.state.release_paging_resources()
        queue.remove(victim)
        return True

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
                          prefer_long_prefill: bool = False,
                          priority_seq=None):
        maker = self.maker
        # Never put a second owner of partially populated KV beside the queue.
        if getattr(maker, 'mixed_chunks', None):
            allow_long_prefill = False
        options = dict(self.budget_args) if priority_seq is None else dict(priority_seq=priority_seq)
        minimum = self._minimum_prealloc()
        if minimum is not None:
            options['min_prealloc_size'] = minimum
        if maker.config.role == EngineRole.Prefill:
            prealloc_size = maker.engine_strategy.get_prealloc_size(False)
        else:
            prealloc_size = maker.engine_strategy.get_prealloc_size(True)
        scheduler_output = self.scheduler.schedule(is_prefill=True,
                                                   prealloc_size=prealloc_size,
                                                   allow_long_prefill=allow_long_prefill,
                                                   prefer_long_prefill=prefer_long_prefill,
                                                   **options)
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
            maker.long_context_chunker.set_seq(running[0], options.get('token_budget'))
            chunk_size, multimodals = maker.long_context_chunker.next_chunk_size()
            (result.inputs, result.extra_inputs,
             result.cache_inputs) = self._build_chunk_inputs(running, chunk_size, multimodals)
            # Drop the previous turn's decode row before this chunk reactivates it.
            result.delta, maker.running_seqs, _ = maker.create_model_inputs_delta_valid_only()
            result.inputs.is_first_chunk = True
            result.inputs.is_chunk_multimodal = maker.long_context_chunker.has_multimodal
            if (getattr(maker.config, 'enable_mixed_prefill_decode', False)
                    and maker.can_mix() and mixed_prefill_eligible(running[0])):
                result.inputs = maker.create_mixed_prefill_inputs(running, 0)
                result.inputs.is_chunk = result.inputs.is_first_chunk = True
                maker.long_context_chunker.clear()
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
        while not self._reserve_chunk(seq, chunk_size, is_last_chunk):
            if not self._reclaim_queued_prompt():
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

    def _minimum_prealloc(self) -> int | None:
        """Keep verifier and draft writes safe when interval lookahead cannot
        fit."""
        cfg = self.maker.config
        if (cfg.role == EngineRole.Hybrid and getattr(cfg, 'model_paradigm', None) in ('ar', 'ar_spec')
                and cfg.enable_mixed_prefill_decode):
            return self.maker.engine_strategy.get_num_required_tokens()
        return None

    def _reserve_chunk(self,
                       seq: 'SchedulerSequence',
                       chunk_size: int,
                       is_last_chunk: bool):
        maker = self.maker
        if is_last_chunk:
            prealloc_size = maker.engine_strategy.get_prealloc_size(maker.config.role != EngineRole.Prefill)
        else:
            prealloc_size = 0
        reserve = self.scheduler.reserve_long_context_chunk
        if reserve(seq, chunk_size, prealloc_size=prealloc_size, is_last_chunk=is_last_chunk):
            return True
        if not is_last_chunk or not prealloc_size:
            return False
        minimum = self._minimum_prealloc()
        if minimum is None:
            return False
        if seq.sampling_param.max_new_tokens == 0:
            minimum = 0
        return minimum < prealloc_size and reserve(seq, chunk_size, prealloc_size=minimum, is_last_chunk=True)

    def _build_prefill_inputs(self, seqs: 'SeqList'):
        assert all(seq.kv_token_limit is None for seq in seqs), (
            'Non-final chunks must use exclusive chunk inputs, not full prefill')
        maker = self.maker
        inputs = maker.create_model_inputs(seqs, True)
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
        save_step = running[0].num_history_ids + chunk_size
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
        emit_rows = result.running
        stop_rows = result.running
        if getattr(result.inputs, 'is_mixed_batch', False):
            k = result.inputs.num_decode_seqs
            stop_rows = [result.running[k + j] for j in result.inputs.prefill_layout.final_rows]
            emit_rows = result.running[:k] + stop_rows
        if has_model_work:
            sampling_inputs = maker.sampling_strategy.make_sampling_inputs(emit_rows)
        else:
            sampling_inputs = None
        if result.inputs is not None:
            stopping_criteria = maker.model_agent_strategy.make_stopping_criteria(stop_rows) if stop_rows else None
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

    def _init_runtime_state(self):
        """Initialize request-local scheduling state."""
        self._decode_count = 0
        self._decode_turn_pending = False
        self._next_dp_round = None
        self._deferred_prefill_rounds = 0
        self._last_forward_kind = None
        self._last_compact_decode_banks = None
        self._short_prefill_turns_since_long_chunk = 0
        self.next_is_prefill = True
        self.forward_inputs = None
        self.running_seqs: list[SchedulerSequence] = []
        self.to_evict_seqs: list[SchedulerSequence] = []
        self.long_context_chunker = LongContextChunker(
            self.config.max_prefill_token_num, getattr(self.config, 'mixed_prefill_min_final_chunk_tokens', 0),
            getattr(self.config, 'mixed_prefill_chunk_alignment', 0))
        self.mixed_chunks = MixedChunkQueue()
        self._mixed_rounds = 0
        self._zero_budget_rounds = 0

    def reset_runtime_state(self):
        """Discard request-local scheduling state after sleep cancels
        sessions."""
        self._decode_count = 0
        self._decode_turn_pending = False
        self._next_dp_round = None
        self._deferred_prefill_rounds = 0
        self._last_forward_kind = None
        self._last_compact_decode_banks = None
        self._short_prefill_turns_since_long_chunk = 0
        self.next_is_prefill = True
        self.forward_inputs = None
        self.running_seqs = []
        self.to_evict_seqs.clear()
        self.long_context_chunker.clear()
        self.mixed_chunks = MixedChunkQueue()
        self._mixed_rounds = 0
        self._zero_budget_rounds = 0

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
        queue = getattr(self, 'mixed_chunks', None)
        if queue is not None:
            queue.check_enable()
        return self.long_context_chunker.enabled() or bool(queue)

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
        if getattr(inputs, 'is_mixed_batch', False):
            return 'mixed'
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
        return self.config.is_ssm and self.config.enable_prefix_caching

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
        elif delta.block_offsets.shape[0] != len(banks) or delta.ssm_state_ids is not None:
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
                                      save_steps: tuple[int, ...] | None = None):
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

        if (kv_restore_plan is None and kv_save_plan is None and state_restore_plan is None
                and state_save_plan is None):
            return None
        return CacheCheckpointInputs(kv_restore_plan=kv_restore_plan,
                                     kv_save_plan=kv_save_plan,
                                     state_restore_plan=state_restore_plan,
                                     state_save_plan=state_save_plan)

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
            lengths = [len(ids) for ids in token_ids]
            model_inputs = fill_logits_indices(model_inputs, messages, lengths)
            if getattr(self.config, 'enable_mixed_prefill_decode', False):
                # Pure-prefill ranks also supply post-cut counts in a mixed DP round.
                emit = tuple(i for i, seq in enumerate(messages) if seq.sampling_param.max_new_tokens > 0)
                model_inputs.prefill_layout = PrefillLayout(tuple(lengths), emit, (0,) * batch_size)
                model_inputs.remaining_prompt_tokens = torch.zeros_like(seq_length)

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
        token_ids = seq.token_ids
        input_ids = torch.as_tensor(token_ids[:chunk_size])[None]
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
            prefill_next_token_ids=(torch.as_tensor(token_ids[chunk_size:chunk_size + 1])
                                    if seq.prefill_input_shift else None),
        )
        remaining = max(0, getattr(seq, 'num_token_ids', len(token_ids)) - chunk_size)
        emits = remaining == 0 and getattr(getattr(seq, 'sampling_param', None), 'max_new_tokens', 1) > 0
        model_inputs.remaining_prompt_tokens = torch.tensor([remaining], dtype=torch.long)
        model_inputs.prefill_layout = PrefillLayout((chunk_size,), (0,) if emits else (), (remaining,))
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

        valid_mask = np.array(valid_mask)
        indices_cpu = np.arange(0, batch_size)[valid_mask]
        valid_seqs: list[SchedulerSequence] = [self.running_seqs[i] for i in indices_cpu]
        invalid_seqs: list[SchedulerSequence] = [self.running_seqs[i] for i in range(batch_size) if not valid_mask[i]]
        if len(valid_seqs) == 0:
            return None, valid_seqs, invalid_seqs

        # block offsets
        block_offsets = self.scheduler.get_block_tables(valid_seqs)
        block_offsets = _tensorlize_block_offsets(block_offsets, dtype=self.torch_int_dtype)
        block_offsets = self._map_to_kernel_block_offsets(block_offsets)

        # sliding window
        if self.config.window_size > 0:
            num_ignored_history = torch.tensor([msg.num_ignored_history for msg in valid_seqs])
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

        output = ModelInputsDelta(
            indices=None,
            block_offsets=block_offsets,
            indice_cpu=indices_cpu,
            max_q_seqlen=max_q_seqlen,
            max_kv_seqlen=max_kv_seqlen,
            sum_kv_seqlen=sum_kv_seqlen,
            num_ignored_history=num_ignored_history,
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

        output = ModelInputsDelta(
            indices=None,
            block_offsets=None,
            indice_cpu=indices_cpu,
            max_q_seqlen=max_q_seqlen,
            max_kv_seqlen=max_kv_seqlen,
            sum_kv_seqlen=sum_kv_seqlen,
            num_ignored_history=None,
        )

        return output, valid_seqs, invalid_seqs

    def can_mix(self):
        cfg = self.config
        caps = cfg.capabilities
        return (cfg.enable_mixed_prefill_decode and caps.supports_mixed_prefill_decode
                and cfg.role == EngineRole.Hybrid and cfg.model_paradigm in ('ar', 'ar_spec')
                and not cfg.requires_single_prefill and not cfg.enable_microbatch
                and not cfg.enable_replayssm and self.compact_state_manager is None
                and not cfg.enable_decode_checkpoints and not cfg.use_mrope
                and (not cfg.is_ssm or caps.supports_stateful_mixed_prefill_decode)
                and not self.scheduler.has_kv_connector())

    def plan_active_chunk(self, seq, budget, capacity=None):
        cfg = self.config
        floor = cfg.mixed_prefill_min_final_chunk_tokens
        if capacity is None:
            capacity = cfg.max_prefill_token_num
        budget = mixed_chunk_budget(seq, budget, floor, cfg.mixed_prefill_chunk_alignment, capacity)
        return plan_long_context_chunk(
            seq, get_long_context_chunk_limit(seq, budget, floor), include_multimodals=False,
            min_final_chunk_tokens=floor, chunk_alignment=cfg.mixed_prefill_chunk_alignment)

    def create_mixed_prefill_inputs(self, rows, k):
        """Pack only fresh prompt bytes.

        Decode tokens stay on the worker.
        """
        ends = [s.kv_token_limit if s.kv_token_limit is not None else (s.num_history_ids + s.num_token_ids)
                for s in rows]
        lengths = tuple(e - s.num_history_ids for s, e in zip(rows, ends))
        remaining = tuple(s.num_token_ids - n for s, n in zip(rows, lengths))
        finals = tuple(j for j, n in enumerate(remaining) if n == 0)
        layout = PrefillLayout(lengths, finals, remaining, tuple(self.mixed_chunks.key(s) for s in rows),
                               tuple(self.mixed_chunks.keys.values()))
        token_ids = np.concatenate([s.token_ids[:n] for s, n in zip(rows, lengths)])
        block_offsets = _tensorlize_block_offsets(self.scheduler.get_block_tables(rows), self.torch_int_dtype)
        lookahead = None
        if self.spec_decoding:
            lookahead = torch.tensor([int(s.token_ids[n]) if left else 0
                                      for s, n, left in zip(rows, lengths, remaining)])
        inputs = ModelInputs(
            input_ids=torch.as_tensor(token_ids)[None],
            seq_length=torch.tensor(lengths),
            history_lengths=torch.tensor([s.num_history_ids for s in rows]),
            block_offsets=self._map_to_kernel_block_offsets(block_offsets),
            num_ignored_history=torch.tensor([s.num_ignored_history for s in rows]),
            is_decoding=False, is_mixed_batch=k > 0, num_decode_seqs=k,
            max_q_seqlen=max(lengths), max_kv_seqlen=max(ends), sum_kv_seqlen=sum(ends),
            model_metas=[s.model_meta for s in rows],
            prefill_is_last_chunk=torch.tensor([n == 0 for n in remaining]),
            seq_emits_token_mask=torch.tensor([n == 0 for n in remaining]),
            remaining_prompt_tokens=torch.tensor(remaining), prefill_layout=layout,
            prefill_next_token_ids=lookahead,
            state_offsets=torch.tensor([s.logical_state for s in rows]) if self.config.is_ssm else None)
        self._set_adapter_ids(inputs, rows)
        return inputs

    def update_running_seqs(self, running: 'SeqList', inputs: 'ModelInputs|None'):
        """Update running seqs."""
        is_decoding = inputs is None
        layout = getattr(inputs, 'prefill_layout', None)
        if layout is not None and (layout.keys or inputs.is_mixed_batch):
            k = inputs.num_decode_seqs
            if k:
                self.running_seqs = running[:k]
            for j, seq in enumerate(running[k:]):
                if j in layout.final_rows:
                    self.mixed_chunks.remove(seq)
                    if seq.sampling_param.max_new_tokens > 0:
                        self.running_seqs.append(seq)
                elif seq.status == MessageStatus.RUNNING:
                    seq.set_step(int(inputs.history_lengths[j]) + layout.lengths[j])
                    self.mixed_chunks.add(seq, layout.keys[j] if layout.keys else self.mixed_chunks.key(seq))
            return
        if self.long_context_chunker.enabled() and not is_decoding and inputs.is_chunk:
            # long context chunk does not need to update running seqs
            self.long_context_chunker.update_step(inputs)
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

    def busy_prefill_budget(self) -> int | None:
        """Limit admission and first-chunk allocation only while real decode
        rows exist."""
        if not self._interleaved_prefill_enabled():
            return None
        if not any(seq.status == MessageStatus.RUNNING for seq in self.running_seqs):
            return None
        return min(self.config.interleaved_prefill_tokens, self.config.max_prefill_token_num)

    def observe_dp_round(self, round_id: int | None, prefetched_running: 'SeqList | None' = None):
        """Estimate the next round from the last nonempty collective on the
        worker."""
        # None means no prefetch. An empty list means a queued connector
        # poll: only the workers know whether another rank supplied real work.
        if round_id is None or prefetched_running == []:
            self._next_dp_round = None
        else:
            self._next_dp_round = round_id + 1 + int(prefetched_running is not None)

    def _dp_mixed_phase_deferred(self) -> bool:
        """Align mixed P+D admissions across DP ranks onto shared periodic
        rounds."""
        delayer_active = getattr(self, '_prefill_delayer_active', None)
        if callable(delayer_active) and delayer_active():
            hold_fn = getattr(self, '_delayer_should_hold', None)
            return bool(hold_fn()) if callable(hold_fn) else False
        period = getattr(self.config, 'dp_prefill_period', 0)
        upcoming = getattr(self, '_next_dp_round', None)
        if period <= 1 or upcoming is None:
            return False
        return upcoming % period != 0 and self._deferred_prefill_rounds < period

    def protect_decode_turn(self) -> bool:
        """Keep a submitted prompt or prefix chunk from repeatedly displacing
        decode."""
        period = getattr(self.config, 'dp_prefill_period', 0)
        upcoming = getattr(self, '_next_dp_round', None)
        if period > 1 and upcoming is not None:
            # Delay only when the rank can do useful decode work. A local
            # bound still admits a waiter if asynchronous input delivery
            # repeatedly misses the shared phase.
            return (upcoming % period != 0 and self._deferred_prefill_rounds < period
                    and self.busy_prefill_budget() is not None)
        return getattr(self, '_decode_turn_pending', False) and self.busy_prefill_budget() is not None

    def do_prefill_pnode(self):
        return True

    def do_prefill_default(self):
        # decoding if no waiting
        scheduler = self.scheduler
        pending_last_chunk = self._has_pending_last_long_context_chunk()

        # do decoding if not waiting
        if not scheduler.has_waiting() and not pending_last_chunk:
            self._decode_count = 0
            return False
        if self.protect_decode_turn():
            return False
        if pending_last_chunk:
            return True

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
        return not self.scheduler.has_ready() and not self.protect_decode_turn()

    async def _send_next_inputs_impl(self, enable_empty: bool = False):
        self.scheduler.resume_completed_migrations()
        prefill = self.do_prefill()
        forward_inputs = self._make_forward_inputs(prefill, enable_empty)
        if forward_inputs is None:
            return None, None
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
        if next_running and getattr(self.config, 'role', None) == EngineRole.Decode:
            # Session cancellation can run during forward_async. The new
            # forward already owns its block table at that point.
            forward_id = self.scheduler.sequence_lifecycle.submit_pd_forward(next_running)
            carrier = forward_inputs['cache_inputs'] or CacheCheckpointInputs()
            forward_inputs['cache_inputs'] = replace(carrier, pd_forward_id=forward_id)
        trace_rows = next_running[inputs.num_decode_seqs:] if getattr(inputs, 'is_mixed_batch', False) else next_running
        trace_batch = begin_prefill(trace_rows, inputs) if TRACE_ENABLED else None
        try:
            await self.executor.forward_async(forward_inputs)
        except BaseException as exc:
            # Failed/cancelled dispatch cannot establish a retained table.
            # Its physical holds still require the existing worker drain.
            self._last_compact_decode_banks = None
            discard_prefill(trace_batch, 'submit', type(exc).__name__)
            raise
        self._last_forward_kind = self._forward_kind(inputs, forward_inputs['delta'])
        if self._interleaved_prefill_enabled():
            self._record_interleaved_dispatch(inputs)
        elif (getattr(self.config, 'dp_prefill_period', 0) > 1
              and getattr(self.config, 'enable_mixed_prefill_decode', False)):
            self._record_dp_mixed_dispatch(inputs)
        self.scheduler.tick()
        self.forward_inputs = forward_inputs
        if trace_batch is not None:
            # Do not mutate the payload retained by the executor or send
            # observer state to model workers.
            forward_inputs = dict(forward_inputs, prefill_trace=trace_batch)
        return forward_inputs, next_running

    def _record_dp_mixed_dispatch(self, inputs: ModelInputs | None):
        """Track shared DP schedule phase for periodic mixed-batch
        alignment."""
        if self._last_forward_kind is None or (inputs is not None and inputs.is_dummy):
            self._next_dp_round = None
            return
        if self._next_dp_round is not None:
            self._next_dp_round += 1
        if self._last_forward_kind == 'decode' and (self.scheduler.has_waiting() or bool(self.mixed_chunks)):
            self._deferred_prefill_rounds += 1
        else:
            self._deferred_prefill_rounds = 0

    def _record_interleaved_dispatch(self, inputs: ModelInputs | None):
        """Charge real work only after the executor accepts the forward."""
        if self._last_forward_kind is None or (inputs is not None and inputs.is_dummy):
            self._next_dp_round = None
            return
        if self._next_dp_round is not None:
            self._next_dp_round += 1
        if self._last_forward_kind == 'mixed':
            self._decode_turn_pending = False
            self._deferred_prefill_rounds = 0
        elif self._last_forward_kind == 'decode':
            self._decode_turn_pending = False
            waiting = self.scheduler.has_waiting()
            if waiting:
                self._decode_count += 1
            if self.config.dp_prefill_period > 1 and (
                    waiting or self.long_context_chunker.enabled() or bool(self.mixed_chunks)):
                self._deferred_prefill_rounds += 1
            else:
                self._deferred_prefill_rounds = 0
        else:
            self._decode_turn_pending = True
            self._deferred_prefill_rounds = 0

    async def send_next_inputs(self):
        result = await self._send_next_inputs_impl()
        if (result[1] is None and self._interleaved_prefill_enabled()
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
