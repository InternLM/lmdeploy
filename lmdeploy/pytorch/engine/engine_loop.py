# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import torch
from torch.profiler import record_function

from lmdeploy.messages import RequestMetrics
from lmdeploy.pytorch.disagg.config import PD_RENEW_INTERVAL, PD_SHUTDOWN_TIMEOUT, EngineRole
from lmdeploy.pytorch.disagg.conn.protocol import PDControlRequest
from lmdeploy.pytorch.disagg.messages import MigrationExecutionBatch, PDTransferResult
from lmdeploy.pytorch.messages import MessageStatus, UpdateTokenMode
from lmdeploy.pytorch.trace import complete_prefill, discard_prefill, is_pd_import
from lmdeploy.pytorch.utils import cancel_async_tasks, wait_for_async_tasks
from lmdeploy.trace import ENABLED as TRACE_ENABLED
from lmdeploy.utils import get_logger

from .engine import InferOutput, ResponseType, response_reqs
from .inputs_maker import MixedPrefillCapacityError

if TYPE_CHECKING:
    from lmdeploy.pytorch.disagg.conn.engine_conn import EngineP2PConnection
    from lmdeploy.pytorch.engine.model_agent import BatchedOutputs
    from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta
    from lmdeploy.pytorch.paging import Scheduler
    from lmdeploy.pytorch.paging.block_trie.checkpoint_lifecycle import StateCheckpointLifecycle
    from lmdeploy.pytorch.paging.compact_state import SSMStateManager
    from lmdeploy.pytorch.strategies.base.sequence import SequenceStrategy

    from .engine import Engine, SeqList
    from .executor import ExecutorBase
    from .inputs_maker import InputsMakerAsync
    from .request import RequestManager

logger = get_logger('lmdeploy')
_EMPTY_TOKEN = np.empty((0, ), dtype=np.int64)
_PREFILL_STALL_WARNING_DELAY = 5.0
_PREFILL_STALL_WARNING_INTERVAL = 30.0


class CounterEvent(asyncio.Event):

    def __init__(self):
        super().__init__()
        self._counter = 0

    def set(self):
        if self._counter > 0:
            self._counter -= 1
        if self._counter == 0:
            super().set()

    def clear(self):
        if self._counter == 0 and super().is_set():
            super().clear()
        self._counter += 1


class RunableEventAsync:
    """Awaitable async runable event."""

    def __init__(self, scheduler: 'Scheduler', extra_runable_checker: Callable[[], bool] | None = None):
        self.scheduler = scheduler
        self.extra_runable_checker = extra_runable_checker
        self.event = asyncio.Event()

    def has_unfinished(self):
        """Check whether scheduler or engine-local state has runnable work."""
        if self.scheduler.has_unfinished():
            return True
        return self.extra_runable_checker is not None and self.extra_runable_checker()

    async def wait(self):
        """Wait event."""
        await self.event.wait()

    def set(self):
        """Set event."""
        if self.has_unfinished():
            self.event.set()
        else:
            self.event.clear()


def build_runable_event(scheduler: 'Scheduler', extra_runable_checker: Callable[[], bool] | None = None):
    """Build runable event."""
    return RunableEventAsync(scheduler, extra_runable_checker)


@dataclass
class EngineLoopConfig:
    """Engine loop config.

    This config is added for Dependency Injection
    """
    role: EngineRole
    num_speculative_tokens: int | None = None
    enable_metrics: bool = False
    enable_transfer_obj_ref: bool = False
    attn_tp: int = 1
    defer_decode_store_save: bool = False

    @staticmethod
    def from_engine(engine: 'Engine'):
        """Create engine loop config from engine."""
        if engine.specdecode_config is None:
            num_speculative_tokens = None
        else:
            num_speculative_tokens = engine.specdecode_config.num_speculative_tokens

        return EngineLoopConfig(
            role=engine.engine_config.role,
            num_speculative_tokens=num_speculative_tokens,
            enable_metrics=engine.engine_config.enable_metrics,
            enable_transfer_obj_ref=engine.engine_config.enable_transfer_obj_ref,
            attn_tp=engine.dist_config.attn_tp,
            defer_decode_store_save=engine.cache_config.defer_decode_store_save,
        )


class EngineLoop:
    """Engine loop manager should be created in an async context."""

    def __init__(self,
                 req_manager: 'RequestManager',
                 scheduler: 'Scheduler',
                 state_checkpoints: 'StateCheckpointLifecycle',
                 executor: 'ExecutorBase',
                 seq_strategy: 'SequenceStrategy',
                 inputs_maker: 'InputsMakerAsync',
                 config: EngineLoopConfig,
                 engine_conn: Optional['EngineP2PConnection'] = None,
                 compact_state_manager: 'SSMStateManager | None' = None):
        self.req_manager = req_manager
        self.scheduler = scheduler
        self.state_checkpoints = state_checkpoints
        self.compact_state_manager = compact_state_manager
        self.executor = executor
        self.seq_strategy = seq_strategy
        self.inputs_maker = inputs_maker
        self.config = config
        self.engine_conn = engine_conn
        self._pd_receive_tasks: set[asyncio.Task] = set()
        self._pd_native_jobs: set[asyncio.Task] = set()
        self.forward_started_at: float | None = None
        # (first failed scheduling attempt, next warning deadline). Model
        # output or an idle/lookup wait ends this continuous pressure episode.
        self._prefill_stall: tuple[float, float] | None = None

        # tasks and control events
        self.tasks: set[asyncio.Task] = set()
        self.stop_event = asyncio.Event()
        self.resp_queue = asyncio.Queue()
        self.forward_event = CounterEvent()
        self.migration_event = asyncio.Event()
        # Active long-context chunks are owned by InputsMaker, not the
        # scheduler WAITING/READY queues, so include them in the runnable gate.
        self.has_runable_event = RunableEventAsync(self.scheduler, self.inputs_maker.has_pending_long_context_chunk)
        # Sleep uses a small handshake with the scheduling loops:
        # 1. sleep() sets _sleep_requested and waits for main/migration drain events.
        # 2. main_loop and migration_loop reach safe boundaries, acknowledge
        #    drain, then wait on _sleep_resume_event.
        # 3. wakeup() sets _sleep_resume_event so scheduling can continue.
        self._sleep_requested = False
        self._main_sleep_drain_event = asyncio.Event()
        self._main_sleep_drain_event.set()
        self._migration_sleep_drain_event = asyncio.Event()
        self._migration_sleep_drain_event.set()
        self._sleep_resume_event = asyncio.Event()
        self._sleep_resume_event.set()

        # check init
        if self.config.role != EngineRole.Hybrid:
            assert self.engine_conn is not None, 'Engine connection must be provided for non-hybrid engine role.'

    async def preprocess_loop(self):
        """Preprocess request."""
        while not self.stop_event.is_set():
            await self.req_manager.step()
            self.scheduler.prefetch_kv_lookups()
            self.has_runable_event.set()

    async def pd_maintenance_loop(self):
        while not self.stop_event.is_set():
            owner = self.scheduler.pd_coordinator
            for sequence in owner.expire_exports(time.monotonic()):
                self.scheduler.end_session(sequence.session_id)
            notifications, owner.notifications = owner.notifications, []
            for peer, request in notifications:
                self.engine_conn.queue_control(peer, request)
            await asyncio.sleep(1)

    def _pd_native_done(self, job):
        self._pd_native_jobs.discard(job)
        if not job.cancelled():
            # A job may outlive its timed-out transaction. Its late result must
            # not re-enter paging or release a newer request's allocations.
            job.exception()

    async def drain_for_sleep(self):
        """Pause scheduling after the current forward step drains."""
        if self._sleep_requested:
            logger.info('EngineLoop sleep drain already requested; waiting for drain point.')
            await self._main_sleep_drain_event.wait()
            if self.config.role != EngineRole.Hybrid:
                await self._migration_sleep_drain_event.wait()
            return
        logger.info('EngineLoop sleep drain requested.')
        self._sleep_requested = True
        self._main_sleep_drain_event.clear()
        if self.config.role != EngineRole.Hybrid:
            self._migration_sleep_drain_event.clear()
        self._sleep_resume_event.clear()
        # Wake main_loop if it is idle waiting for runnable work, so it can
        # observe _sleep_requested and acknowledge the drain.
        self.has_runable_event.event.set()
        # Wake migration_loop if it is idle on migration_event; it has its own
        # drain acknowledgement because migration can also touch KV resources.
        if self.config.role != EngineRole.Hybrid:
            self.migration_event.set()
        await self._main_sleep_drain_event.wait()
        if self.config.role != EngineRole.Hybrid:
            await self._migration_sleep_drain_event.wait()
        logger.info('EngineLoop reached sleep drain point.')

    def resume_from_sleep(self):
        """Resume scheduling after wakeup restores engine resources."""
        logger.info('EngineLoop resumes scheduling after wakeup.')
        self._sleep_requested = False
        self._sleep_resume_event.set()
        # On resume, respect scheduler state instead of forcing the runnable
        # event. If sleep ended every session, this should remain cleared.
        self.has_runable_event.set()

    def reset_runtime_state(self):
        """Discard request-local scheduling state after sleep cancels
        sessions."""
        self.inputs_maker.reset_runtime_state()
        self._prefill_stall = None

    @staticmethod
    def _append_input_logprobs(batched_outputs: 'BatchedOutputs', running: 'SeqList',
                               model_inputs: 'ModelInputs | None'):
        """Append compact prefill rows to their request-owned response."""
        if model_inputs is None or model_inputs.is_decoding or model_inputs.logits_indices is None:
            return
        compact = batched_outputs.logprobs
        row_counts = model_inputs.seq_logit_length.tolist()
        num_rows = sum(row_counts)
        if (compact is None or compact.vals.shape != compact.indices.shape
                or num_rows != compact.vals.shape[0]):
            raise RuntimeError('input-logprob compact output mismatch')

        def _requested_ids(msg):
            sampling_param = getattr(msg, 'sampling_param', None)
            return getattr(sampling_param, 'logprob_extra_token_ids', None) or ()

        # Rows end with the batch union of logprob_extra_token_ids (see ARSamplingStrategy);
        # each request keeps only the columns it asked for.
        #
        # This projects a batch-wide column layout back onto per-request ones.
        # It is needed whenever a request naming extra ids shares a batch with a
        # request that names none or fewer: the other caller of input logprobs is
        # /generate, which may run on the same engine as /v1/decisions. Without
        # the projection those responses would silently carry extra columns whose
        # token ids mean nothing to them.
        extra_ids = sorted(set().union(*(_requested_ids(msg) for msg in running)))
        num_base_cols = compact.vals.shape[1] - len(extra_ids)
        if extra_ids and num_rows > 0 and (num_base_cols < 1
                                           or compact.indices[0, num_base_cols:].tolist() != extra_ids):
            raise RuntimeError('input-logprob requested-token columns mismatch')

        offset = 0
        for msg, row_count in zip(running, row_counts, strict=True):
            end = offset + row_count
            # A cancelled sequence may have been removed after this batch was submitted.
            if row_count > 0 and msg.resp is not None:
                if msg.resp._input_logprobs is None:
                    msg.resp._input_logprobs = []
                vals = compact.vals[offset:end]
                indices = compact.indices[offset:end]
                own = set(_requested_ids(msg))
                if len(own) < len(extra_ids):
                    keep = list(range(num_base_cols))
                    keep += [num_base_cols + k for k, token_id in enumerate(extra_ids) if token_id in own]
                    keep = torch.tensor(keep, device=vals.device)
                    vals, indices = vals.index_select(1, keep), indices.index_select(1, keep)
                msg.resp._input_logprobs.extend(zip(vals.tolist(), indices.tolist(), strict=True))
            offset = end

    @staticmethod
    def _log_resps(outputs: list[InferOutput]):
        """Log resps."""
        if logger.level <= logging.DEBUG:
            session_ids = [out.session_id for out in outputs]
            logger.debug(f'Response sessions: {session_ids}')
            logger.debug(f'Response: num_outputs={len(outputs)}.')

    def _send_resp(self, out: InferOutput):
        """Send response."""
        logprobs = None if out.resp.data is None else out.resp.data.get('logprobs', None)
        if out.finish:
            resp_type = ResponseType.FINISH
        elif out.resp.is_done:
            resp_type = out.resp.type
        else:
            resp_type = ResponseType.SUCCESS
        response_reqs(self.req_manager,
                      out.resp,
                      resp_type,
                      data=dict(token_ids=out.token_ids,
                                logits=out.logits,
                                cache_block_ids=out.cache_block_ids,
                                pd_handoff=out.pd_handoff,
                                req_metrics=out.req_metrics,
                                routed_experts=out.routed_experts,
                                logprobs=logprobs,
                                input_multimodals_request=out.input_multimodals_request,
                                ce_loss=out.ce_loss))

    @staticmethod
    def _update_logprobs(step_outputs: list[InferOutput]):
        for out in step_outputs:
            cur_logprobs = out.logprobs
            if cur_logprobs is None:
                continue

            if out.resp.data is None:
                out.resp.data = dict()
            out.resp.data.setdefault('logprobs', [])
            # logprobs to dict
            cur_logprobs = [dict(zip(indices, vals)) for vals, indices in cur_logprobs]
            logprobs = out.resp.data['logprobs']
            logprobs.extend(cur_logprobs)

    def _send_resps(self, step_outputs: list[InferOutput]):
        """Send response callback."""
        self._log_resps(step_outputs)
        self._update_logprobs(step_outputs)

        is_done = set()
        for out in reversed(step_outputs):
            if out.session_id in is_done:
                continue
            is_done.add(out.session_id)
            self._send_resp(out)

    async def send_response_loop(self):
        """Send response to client."""
        que = self.resp_queue
        while not self.stop_event.is_set():
            num_outs = que.qsize()
            if num_outs > 0:
                resps = []
                for _ in range(num_outs):
                    resps += que.get_nowait().values()
            else:
                resps = (await que.get()).values()
            self._send_resps(resps)

    def _make_mixed_outputs(self, out, running, inputs, delta):
        """Use each sequence strategy's native decode and prefill update
        contract."""
        from ..strategies.ar.model_inputs import select_prompt_rows
        k = inputs.num_decode_seqs
        layout = inputs.prefill_layout
        finals = layout.final_rows
        width = delta.max_q_seqlen
        routes = out.all_routed_experts
        logits = out.logits
        tail_logits = logits[k * width:].split(layout.lengths) if logits is not None else None
        tail_routes = routes[k * width:].split(layout.lengths) if routes is not None else None
        for j, seq in enumerate(running[k:]):
            if j in finals or seq.status != MessageStatus.RUNNING:
                continue
            if seq.prefix_cache.swa_prefill_inflight:
                seq.prefix_cache.swa_prefill_inflight -= 1
            if tail_logits is not None:
                seq.append_logits(tail_logits[j])
            if tail_routes is not None:
                seq.append_routed_experts(tail_routes[j])
            self.scheduler.cache_routed_experts([seq])

        def partition(decode):
            rows = slice(k) if decode else slice(k, None)
            tokens = out.next_token_ids[rows]
            if not decode and tokens.ndim == 2:
                tokens = tokens[:, :1]
            logs = out.logprobs
            if logs is not None:
                log_rows = slice(k * width) if decode else slice(k * width, None, width)
                logs = replace(logs, vals=logs.vals[log_rows], indices=logs.indices[log_rows])
            extra = out.extra_outputs
            if getattr(extra, 'draft_token_ids', None) is not None:
                extra = replace(extra, draft_token_ids=extra.draft_token_ids[rows])
            metas = out.model_metas
            if metas is not None:
                metas = metas[:k] if decode else [metas[k + j] for j in finals]
            experts = None
            if routes is not None:
                experts = routes[:k * width] if decode else torch.cat([tail_routes[j] for j in finals])
            full_logits = None
            if logits is not None:
                full_logits = logits[:k * width] if decode else torch.cat([tail_logits[j] for j in finals])
            return replace(out, next_token_ids=tokens, stopped=out.stopped[rows], logits=full_logits,
                           stop_pos=out.stop_pos[rows] if out.stop_pos is not None else None,
                           logprobs=logs, extra_outputs=extra, model_metas=metas, all_routed_experts=experts)

        result = self._make_infer_outputs(partition(True), running[:k], None, delta)
        if finals:
            final_inputs, _ = select_prompt_rows(inputs)
            final_seqs = [running[k + j] for j in finals]
            result.update(self._make_infer_outputs(partition(False), final_seqs, final_inputs, None))
        return result

    @record_function('make_infer_outputs')
    def _make_infer_outputs(
        self,
        batched_outputs: 'BatchedOutputs',
        running: 'SeqList',
        model_inputs: 'ModelInputs',
        delta: 'ModelInputsDelta',
    ):
        """Make infer output."""
        if getattr(model_inputs, 'is_mixed_batch', False):
            return self._make_mixed_outputs(batched_outputs, running, model_inputs, delta)

        def __get_logit(msg, logits: torch.Tensor, seq_length: list[int], idx: int):
            logit = logits.split(seq_length)[idx]
            if len(msg.all_logits) > 0:
                # for chunked long context
                msg.append_logits(logit)
                logit = msg.logits
                msg.all_logits.resize(0)

            return logit

        def __get_logprobs(logprobs, stop_positions, batch_size: int):
            """Get valid logprobs."""
            if logprobs is None:
                return None
            num_decode_tokens = logprobs.indices.shape[0] // batch_size
            results = [[] for _ in range(batch_size)]
            range_tensor = torch.arange(num_decode_tokens, device=logprobs.indices.device)

            for idx in range(batch_size):
                start = idx * num_decode_tokens
                end = (idx + 1) * num_decode_tokens
                mask = logprobs.indices[start:end][:, 0] >= 0
                stop_pos = stop_positions[idx] if stop_positions is not None else -1
                # only apply when stopped
                if stop_pos > -1:
                    mask = torch.logical_and(mask, stop_pos >= range_tensor)
                indices = logprobs.indices[start:end][mask].tolist()
                vals = logprobs.vals[start:end][mask].tolist()
                results[idx] = list(zip(vals, indices))
            return results

        logits = batched_outputs.logits
        all_routed_experts = batched_outputs.all_routed_experts
        ce_loss = batched_outputs.ce_loss
        logprobs = batched_outputs.logprobs
        is_prefill_logprobs_mode = (model_inputs is not None and not model_inputs.is_decoding
                                    and not getattr(model_inputs, 'is_mixed_batch', False)
                                    and model_inputs.logits_indices is not None)
        if is_prefill_logprobs_mode:
            self._append_input_logprobs(batched_outputs, running, model_inputs)
            # Packed scoring rows do not enter generated-row splitting below.
            logprobs = None

        alignment = getattr(getattr(self.scheduler, 'cache_config', None), 'swa_alignment', 0)
        swa_prefill = (isinstance(alignment, int) and alignment > 0 and model_inputs is not None
                       and not model_inputs.is_decoding)
        if model_inputs is not None and (model_inputs.is_chunk and not model_inputs.is_last_chunk):
            # chunk long context does not need to update seqs and outputs
            seq = running[0]
            if swa_prefill:
                if seq.status != MessageStatus.RUNNING:
                    return {}
                # Chunker advanced the host cursor before prefetch, but the
                # matching GPU output has only now been consumed.
                pc = seq.prefix_cache
                if pc.swa_prefill_inflight and seq.num_history_ids >= (
                        int(model_inputs.history_lengths[0]) + int(model_inputs.seq_length[0])):
                    pc.swa_prefill_inflight -= 1
            seq.append_routed_experts(all_routed_experts)
            seq.append_logits(logits)
            seq.append_ce_loss(ce_loss, finish=False)
            self.scheduler.cache_routed_experts([seq])
            return dict()

        new_token_timestamp = batched_outputs.new_token_timestamp

        all_logprobs = __get_logprobs(logprobs, batched_outputs.stop_pos, len(running))

        seq_length = [seq.num_token_ids for seq in running] if logits is not None else None
        is_run = [seq.status == MessageStatus.RUNNING for seq in running]
        hot = getattr(getattr(self, 'scheduler', None), 'hot_swa', None)
        hot_cap = getattr(getattr(hot, 'index', None), 'capacity', 0)
        capture = isinstance(hot_cap, int) and hot_cap > 0 and (model_inputs is None or model_inputs.is_decoding)
        if capture or swa_prefill:
            previous = [seq.num_history_ids for seq in running]
        self.seq_strategy.update_running(running=running,
                                         batched_outputs=batched_outputs,
                                         model_inputs=model_inputs,
                                         delta=delta)
        if swa_prefill:
            for seq, start, active in zip(running, previous, is_run):
                pc = seq.prefix_cache
                if active and pc.swa_prefill_inflight and seq.num_history_ids > start:
                    pc.swa_prefill_inflight -= 1
        self.scheduler.cache_routed_experts(running)
        if capture:
            alignment = self.scheduler.cache_config.swa_alignment
            for seq, prev, active in zip(running, previous, is_run):
                if not active:
                    continue
                end = seq.num_history_ids
                if prev // alignment < end // alignment:
                    seq.prefix_cache.swa_replica_step = end // alignment * alignment
                    hot.finish(seq)

        # Count the already-transferred verification rows once for the whole batch.
        accepted = None
        if self.config.num_speculative_tokens is not None and model_inputs is None and self.config.enable_metrics:
            tokens = batched_outputs.next_token_ids.numpy().reshape(len(running), -1)
            accepted = np.count_nonzero(tokens >= 0, axis=1) - 1

        # Generate output and freeze newly accepted owner blocks before a
        # response can release its session, including when local APC is off.
        outputs: dict[int, InferOutput] = dict()
        for idx, msg in enumerate(running):
            if not is_run[idx]:
                continue
            token_ids = msg.generated_ids
            finish = msg.status == MessageStatus.STOPPED or msg.status == MessageStatus.TO_BE_MIGRATED
            if finish and getattr(getattr(self.scheduler, 'cache_config', None), 'bounded_swa', False) is True:
                self.scheduler.finish_swa(msg)
            input_logprobs = msg.resp._input_logprobs
            if input_logprobs is None:
                if not finish and len(token_ids) == 0:
                    continue
                resp_data = msg.resp.data
                if (resp_data is not None and 'token_ids' in resp_data
                        and len(resp_data['token_ids']) == len(token_ids)):
                    # no new tokens
                    continue
            session_id = msg.session_id
            if msg.resp_cache:
                cache_block_ids = self.scheduler.get_block_tables([msg])[0].tolist()
            else:
                cache_block_ids = None

            # logprobs
            num_logprobs = msg.sampling_param.num_logprobs
            cur_logprobs = None
            if logprobs is not None and num_logprobs >= 0:
                cur_logprobs = list([_dat[:num_logprobs + 1] for _dat in vals_indices]
                                    for vals_indices in all_logprobs[idx])
            if input_logprobs is not None:
                cur_logprobs = input_logprobs

            # get spec stats info
            spec_info = None
            num_draft_tokens = self.config.num_speculative_tokens
            if accepted is not None:
                spec_info = dict(num_draft_tokens=num_draft_tokens, num_accepted_tokens=max(0, int(accepted[idx])))
                verified_lengths = getattr(batched_outputs, 'verified_lengths', None)
                if verified_lengths is not None:
                    spec_info['num_verified_tokens'] = int(verified_lengths[idx])
            # Preserve the first native timestamp even if API reads coalesce outputs.
            if (TRACE_ENABLED or self.config.enable_metrics) and len(token_ids) and not msg.resp.first_token_timestamp:
                msg.resp.first_token_timestamp = new_token_timestamp
            cached_tokens = msg.cached_tokens
            if msg.remote_prefill_cached_tokens is not None:
                cached_tokens = msg.remote_prefill_cached_tokens
            # Prefetch can preempt a completed prefill before its output is
            # consumed. Only rows admitted by is_run may freeze the summary.
            # The service may complete a content stop before native FINISH.
            # Retain the summary on the response until its first API read, so
            # coalesced SUCCESS outputs cannot discard it.
            prefill_trace = msg.prefill_trace if TRACE_ENABLED or self.config.enable_metrics else None
            if prefill_trace is not None:
                if model_inputs is not None and not model_inputs.is_decoding:
                    prefill_trace.accept(pd_import=is_pd_import(msg))
                if prefill_trace.summary is not None and not prefill_trace.published:
                    msg.resp.prefill_summary = prefill_trace.summary
                    prefill_trace.published = True
            req_metrics = RequestMetrics(new_token_timestamp,
                                         msg.engine_events,
                                         spec_info=spec_info,
                                         cached_tokens=cached_tokens,
                                         first_token_timestamp=msg.resp.first_token_timestamp)
            if msg.remote_prefill_cached_tokens is not None:
                msg.resp.req_metrics = req_metrics
            out = InferOutput(session_id=session_id,
                              resp=msg.resp,
                              finish=finish,
                              token_ids=token_ids,
                              cache_block_ids=cache_block_ids,
                              req_metrics=req_metrics,
                              logprobs=cur_logprobs,
                              routed_experts=msg.routed_experts)
            outputs[session_id] = out

            if msg.return_ce_loss:
                if ce_loss is not None:
                    msg.append_ce_loss(ce_loss[idx], finish=True)
                if finish:
                    outputs[session_id].ce_loss = msg.ce_loss

            if msg.return_logits:
                logit = __get_logit(msg, logits, seq_length, idx)
                outputs[session_id].logits = logit
        return outputs

    def _request_pd_media_recompute(self):
        """Ask the frontend to materialize media only when an import needs
        replay."""
        if self.config.role != EngineRole.Decode:
            return
        for seq in self.scheduler.take_multimodal_requests():
            logger.info('PD multimodal recompute requested: session=%s seq=%s generated=%s',
                        seq.session_id, seq.seq_id, seq.num_new_tokens)
            # A coalesced media request carries prior tokens. Keep their original timing.
            output = InferOutput(session_id=seq.session_id, resp=seq.resp,
                                 token_ids=seq.generated_ids.copy(), input_multimodals_request=seq.seq_id,
                                 req_metrics=seq.resp.req_metrics)
            self.resp_queue.put_nowait({seq.session_id: output})
        self.has_runable_event.set()

    async def _main_loop_try_send_next_inputs(self):
        """Try send next inputs."""
        if not self.has_runable_event.has_unfinished():
            self._prefill_stall = None
            # Peers can run arbitrarily many collectives while this host waits.
            self.inputs_maker.observe_dp_round(None)
            await self.has_runable_event.wait()
        if self._sleep_requested:
            return None, None

        self.forward_started_at = time.monotonic()
        try:
            result = await self.inputs_maker.send_next_inputs()
        except MixedPrefillCapacityError as error:
            response_reqs(self.req_manager, error.seq.resp, ResponseType.OUT_OF_MEMORY, err_msg=str(error))
            self.has_runable_event.set()
            return None, None
        finally:
            self.forward_started_at = None
        self._request_pd_media_recompute()
        return result

    async def _prefetch_next_inputs(self):
        """Prefetch the next batch unless sleep has started."""
        if self._sleep_requested:
            return None, None
        result = await self.inputs_maker.prefetch_next_inputs()
        self._request_pd_media_recompute()
        # Refill after selection, while the already queued forward executes.
        self.scheduler.prefetch_kv_lookups()
        return result

    async def _wait_for_schedulable_prefill(self):
        """Wait for source releases, with a fallback for other admission
        gates."""
        scheduler = self.scheduler
        if not self.has_runable_event.has_unfinished():
            self._prefill_stall = None
            return
        if scheduler.last_schedule_had_pending_lookup:
            # A pending remote lookup is normal transient I/O, not cache
            # exhaustion. Poll promptly without emitting the misleading cache
            # warning or adding the full pressure backoff to TTFT.
            self._prefill_stall = None
            await asyncio.sleep(0.001)
            return
        now = time.monotonic()
        if self._prefill_stall is None:
            self._prefill_stall = (now, now + _PREFILL_STALL_WARNING_DELAY)
            if logger.isEnabledFor(logging.DEBUG):
                self._log_prefill_stall(logging.DEBUG, 0.0)
        started, warn_at = self._prefill_stall
        if now >= warn_at:
            self._log_prefill_stall(logging.WARNING, now - started)
            self._prefill_stall = (started, now + _PREFILL_STALL_WARNING_INTERVAL)

        released = scheduler.pd_coordinator.exports_released
        # Consume after waiting: a release during input construction must not
        # be lost by clearing the event before the wait. A stale signal costs
        # at most one retry; only real releases set it again.
        try:
            await asyncio.wait_for(released.wait(), timeout=0.1)
        except asyncio.TimeoutError:
            pass
        finally:
            released.clear()

    def _log_prefill_stall(self, level: int, stalled_s: float):
        """Report resource pressure without equating KV usage with state
        use."""
        scheduler = self.scheduler
        state = scheduler.state_manager if scheduler.is_ssm else None
        free_slots = state.get_num_free_runtime_slots() if state is not None else None
        free_runtime = state.get_num_free_runtime() if state is not None else None
        free_units = state.get_num_free() if state is not None else None
        free_blocks = scheduler.block_manager.get_num_free_gpu_blocks()
        exports = len(scheduler.pd_coordinator.exports)
        if free_slots == 0:
            pressure = 'state_slots_exhausted'
        elif free_runtime == 0:
            pressure = 'state_pool_exhausted'
        elif free_blocks == 0:
            pressure = 'kv_blocks_exhausted'
        else:
            # Nonzero capacity may still be too small for a candidate, or
            # admission may be waiting on I/O/policy rather than capacity.
            pressure = 'admission_blocked'
        logger.log(level, 'No schedulable prefill request: pressure=%s stalled_s=%.3f '
                   'waiting=%s ready=%s remote_loading=%s running=%s migration_waiting=%s '
                   'pd_exports=%s free_state_slots=%s free_runtime_states=%s free_state_units=%s '
                   'free_gpu_blocks=%s gpu_cache_usage=%.1f%%',
                   pressure, stalled_s, scheduler.num_waiting(), scheduler.num_ready(),
                   scheduler.num_remote_loading(), scheduler.num_running(), len(scheduler.migration_waiting),
                   exports, free_slots, free_runtime, free_units, free_blocks,
                   scheduler.schedule_metrics.cache_usage * 100, extra={'skip_duplicate_filter': True})

    def _finish_forward_output(self,
                               out: 'BatchedOutputs | None',
                               running: 'SeqList',
                               model_inputs: 'ModelInputs | None',
                               delta: 'ModelInputsDelta | None'):
        """Apply connector progress and return the completed model
        responses."""
        if out is None:
            return
        # Connector-only polls have no token output; apply completions before
        # returning.
        self.scheduler.update_connector_output(out.kv_connector_output)
        if out.next_token_ids is None:
            return
        self._prefill_stall = None
        step_outputs = self._make_infer_outputs(out, running=running, model_inputs=model_inputs, delta=delta)
        # _make_infer_outputs advances history; only then can soft reservations
        # be released.
        self.scheduler.release_completed_prefill_reservations(running)
        return step_outputs

    async def _main_loop_get_outputs(
        self,
        running: 'SeqList',
        forward_inputs: dict[str, Any],
    ):
        """Get outputs and prefetch."""
        self.forward_started_at = time.monotonic()
        model_inputs = forward_inputs['inputs']
        delta = forward_inputs['delta']
        trace_batch = forward_inputs.get('prefill_trace')
        receipt = forward_inputs.get('hot_swa_receipt')
        cache_inputs = forward_inputs['cache_inputs']
        ssm_state_access_id = cache_inputs.ssm_state_access_id if cache_inputs is not None else None
        has_compact_checkpoints = (
            (delta is not None and delta.ssm_checkpoint_state_ids is not None) or
            (model_inputs is not None and model_inputs.ssm_prefill_meta is not None
             and model_inputs.ssm_prefill_meta.checkpoint_ids is not None))
        # Connector-only work shares the executor queue to preserve ordering,
        # but owns neither model sequence state nor checkpoint pin transitions.
        has_model_work = model_inputs is not None or delta is not None
        if ssm_state_access_id is not None and (not has_model_work or self.compact_state_manager is None):
            raise ValueError('Compact completion requires model work and its host state owner.')
        if has_model_work:
            self.inputs_maker.update_running_seqs(running, model_inputs)
        has_state_checkpoint_save = (cache_inputs is not None
                                     and cache_inputs.state_save_plan is not None)

        # ModelAgent executes queued forwards in send order.  Once the current
        # input is queued, matched checkpoints can be published before waiting
        # for GPU output; save checkpoints keep a producer pin until the output
        # event boundary so prefetch cannot evict/reuse their destination slots.
        if has_model_work and ssm_state_access_id is None:
            self.state_checkpoints.finish_forward_dispatch(
                running,
                has_save_plan=has_state_checkpoint_save,
            )
        if has_compact_checkpoints:
            self.state_checkpoints.publish_forward(ssm_state_access_id)
        try:
            # A speculative next forward could cross another boundary after a
            # stop and destroy the only uncommitted replica. Defer that prefetch
            # until this output establishes which rows are still runnable.
            hot = getattr(getattr(self, 'scheduler', None), 'hot_swa', None)
            hot_cap = getattr(getattr(hot, 'index', None), 'capacity', 0)
            hot_active = isinstance(hot_cap, int) and hot_cap > 0
            protect = False
            if hot_active and delta is not None:
                k = len(running) if model_inputs is None else model_inputs.num_decode_seqs
                align = self.scheduler.cache_config.swa_alignment
                protect = any(seq.prefix_cache.swa_replica_step > seq.prefix_cache.swa_committed_step
                              and seq.num_history_ids % align + 2 * delta.max_q_seqlen >= align
                              for seq in running[:k])
            forward_inputs, next_running = (None, None) if protect else await self._prefetch_next_inputs()
            if receipt is not None:
                await asyncio.shield(receipt)
                hot.dispatched(cache_inputs.hot_swa_flush_plan + cache_inputs.hot_swa_commit_plan,
                               cache_inputs.hot_swa_restore_plan)
            out = await self.executor.get_output_async()
        except BaseException as exc:
            discard_prefill(trace_batch, 'output', type(exc).__name__)
            # A successful prefetch may also have queued a forward that will
            # not be consumed after this failure/cancellation.
            if forward_inputs is not None:
                discard_prefill(forward_inputs.get('prefill_trace'), 'output', type(exc).__name__)
            raise
        if trace_batch is not None:
            if out is None:
                discard_prefill(trace_batch, 'output', 'MissingOutput')
            else:
                # An executor completion envelope need not carry generated tokens.
                complete_prefill(trace_batch)
        observed_round = getattr(out, 'dp_schedule_round', None)
        if observed_round is not None:
            # One forward can already be prefetched behind this result.
            # This is an admission hint, never a collective ordering contract.
            self.inputs_maker.observe_dp_round(observed_round, next_running)
        completed_access_id = out.ssm_state_access_id if out is not None else None
        if completed_access_id != ssm_state_access_id:
            raise RuntimeError('Compact completion does not match the submitted forward access.')
        pd_forward_id = cache_inputs.pd_forward_id if cache_inputs is not None else None
        if pd_forward_id is not None:
            if out is None or out.pd_forward_id != pd_forward_id:
                raise RuntimeError('PD completion does not match the submitted forward.')
            released = self.scheduler.sequence_lifecycle.complete_pd_forward(pd_forward_id)
            if released and self.scheduler.has_migration_waiting():
                self.migration_event.set()
        if ssm_state_access_id is not None:
            # Executor has crossed all required rank events. Prefetch retains
            # its own access; never release through a mutable request/node ID.
            if (model_inputs is None and delta is not None and out.next_token_ids is not None
                    and self.compact_state_manager.needs_input_consumption(ssm_state_access_id)):
                # AR consumes its input token. ARSpec advances by W-rejected,
                # which is the count of nonnegative returned target tokens,
                # including the bonus token (NOT accepted drafts alone).
                # These tokens already crossed the normal D2H/result path.
                tokens = out.next_token_ids
                if (not isinstance(tokens, torch.Tensor) or tokens.device.type != 'cpu'
                        or tokens.dtype not in (torch.int32, torch.int64)
                        or tokens.ndim not in (1, 2) or not running or tokens.shape[0] != len(running)
                        or delta.max_q_seqlen <= 0):
                    raise ValueError('Compact decode consumption requires matching completed host token rows.')
                consumed = tuple((tokens.reshape(len(running), -1) >= 0).any(dim=1).tolist())
                self.compact_state_manager.acknowledge(ssm_state_access_id, consumed_inputs=consumed)
            else:
                self.compact_state_manager.acknowledge(ssm_state_access_id)
            if has_compact_checkpoints:
                self.state_checkpoints.complete_forward(ssm_state_access_id)
        elif has_model_work:
            self.state_checkpoints.unpin_saves(running)
        if hot_active and delta is not None:
            k = len(running) if model_inputs is None else model_inputs.num_decode_seqs
            for seq in running[:k]:
                pc = seq.prefix_cache
                pc.swa_inflight_tokens = max(0, pc.swa_inflight_tokens - delta.max_q_seqlen)
        step_outputs = self._finish_forward_output(out, running, model_inputs, delta)
        if step_outputs and out.pd_state_ids is not None:
            for index, seq in enumerate(running):
                response = step_outputs.get(seq.session_id)
                if response is not None and response.finish and seq.pd_prompt_tokens is not None:
                    ids = out.pd_state_ids[:, index].tolist() if out.pd_state_ids.numel() else []
                    drafts = (out.extra_outputs.draft_token_ids[index].tolist()
                              if self.config.num_speculative_tokens else [])
                    handoff = self.scheduler.pd_coordinator.publish(
                        seq, self.engine_conn.cache_schema, ids,
                        attn_tp=self.config.attn_tp,
                        draft_token_ids=drafts, first_token_logprobs=response.logprobs)
                    response.pd_handoff = handoff.model_dump()
        # A producer may have stopped in this forward while a borrower
        # advances. Keep its final save eligible through confirmation.
        final_saves = {}
        if step_outputs and self.config.defer_decode_store_save:
            for seq in running:
                response = step_outputs.get(seq.session_id)
                if response is not None and response.finish and seq.status == MessageStatus.STOPPED:
                    final_saves[seq.seq_id] = seq
        if cache_inputs is not None and cache_inputs.decode_save_id is not None:
            self.scheduler.decode_checkpoints.finish(
                cache_inputs.decode_save_id, out.decode_checkpoint_mask if out is not None else None,
                finishing_ids=final_saves.keys())
        # Queue before the response can release the session, even when
        # this forward produced no new checkpoint.
        for seq in final_saves.values():
            self.scheduler.decode_checkpoints.save_last(seq)
        if protect:
            forward_inputs, next_running = await self._prefetch_next_inputs()
        if step_outputs is not None:
            self.resp_queue.put_nowait(step_outputs)
        # out might come from shared memory, need to explicitly delete to release memory in time
        del out
        self.forward_started_at = None

        return forward_inputs, next_running

    async def main_loop(self):
        """Main loop of the engine.

        Each engine instance would communicate with the engine by queue.
        """
        has_runable_event = self.has_runable_event
        scheduler = self.scheduler
        forward_inputs = None
        next_running = None

        while not self.stop_event.is_set():
            if self._sleep_requested:
                # Drop prefetched work from before sleep. Sleep ends scheduler
                # sessions and releases KV cache, so any saved next batch is
                # stale after the drain point.
                forward_inputs = None
                next_running = None
                # Acknowledge that no new forward input will be scheduled until
                # wakeup resumes this loop.
                self._main_sleep_drain_event.set()
                await self._sleep_resume_event.wait()
                continue

            if next_running is None:
                forward_inputs, next_running = await self._main_loop_try_send_next_inputs()
                if next_running is None:
                    if self._sleep_requested:
                        continue
                    await self._wait_for_schedulable_prefill()
                    continue

            scheduler.activate_seqs(next_running)
            forward_inputs, next_running = await self._main_loop_get_outputs(
                running=next_running,
                forward_inputs=forward_inputs,
            )
            self.inputs_maker.preempt_invalid_decode_seqs()
            has_runable_event.set()

    def update_running_migration(self, running: 'SeqList', next_token_ids: np.ndarray, stopped: torch.Tensor,
                                 model_metas: list[dict[str, Any]]):
        """Update scheduler."""
        if model_metas is None:
            model_metas = [None] * len(running)
        for token, msg, stop, model_meta in zip(next_token_ids, running, stopped, model_metas):
            if msg.status != MessageStatus.MIGRATION_RUNNING:
                continue
            update_token = token

            # fill token
            msg.update_token_ids(update_token, model_meta=model_meta, mode=UpdateTokenMode.PREFILL)
            if stop:
                update_token = _EMPTY_TOKEN
                msg.update_token_ids(update_token, model_meta=model_meta, mode=UpdateTokenMode.PREFILL)
                msg.finish()

    async def _migration_loop_migrate(self, migration_ready: 'SeqList'):
        """Migration loop migrate."""
        for msg in migration_ready:
            # skip dummy prefill migration
            if msg.migration_request.is_dummy_prefill:
                continue

            migration_execution_requests: list[tuple[int, list[tuple[int, int]]]] = []
            migration_request = msg.migration_request
            prefill_block_ids = migration_request.remote_block_ids
            decode_block_ids = list(self.scheduler.get_block_tables([msg])[0])

            assert len(prefill_block_ids) == len(decode_block_ids), (
                f'#prefill block ids ({len(prefill_block_ids)}) must equal to '
                f'#decode block ids ({len(decode_block_ids)})'
                f'all id length: {msg.num_token_ids}')
            migration_execution_requests.append((
                migration_request.remote_engine_id,
                list(zip(prefill_block_ids, decode_block_ids)),
            ))
            migration_inputs = MigrationExecutionBatch(protocol=migration_request.protocol,
                                                       requests=migration_execution_requests)
            logger.info(f'migrating session: {msg.session_id} begin')
            await self.executor.migrate(migration_inputs)
            logger.info(f'migrating session: {msg.session_id} done')
            await self.engine_conn.zmq_send(remote_engine_id=migration_request.remote_engine_id,
                                            remote_session_id=migration_request.remote_session_id)

    async def _migration_loop_get_outputs(self, migration_ready: 'SeqList'):
        """Migration loop get outputs."""
        outputs: dict[int, InferOutput] = dict()
        for _, msg in enumerate(migration_ready):
            if msg.resp is None:  # Session removed while awaiting migration.
                continue
            session_id = msg.session_id
            msg.resp.type = ResponseType.SUCCESS
            token_ids = [msg.migration_request.remote_token_id]
            # MUST be a wall-clock time
            new_token_timestamp = time.time()
            msg.resp.first_token_timestamp = new_token_timestamp
            req_metrics = RequestMetrics(new_token_timestamp, msg.engine_events,
                                         first_token_timestamp=new_token_timestamp)
            out = InferOutput(
                session_id=session_id,
                resp=msg.resp,
                finish=False,
                token_ids=np.array(token_ids),
                req_metrics=req_metrics,
            )
            outputs[session_id] = out
            self.update_running_migration([msg], np.array([token_ids]), [False], [None])
        self.resp_queue.put_nowait(outputs)

    async def _migration_loop_process_ready(self, migration_ready: 'SeqList'):
        """Process migration ready."""
        legacy = []
        for seq in migration_ready:
            if seq.migration_request.handoff is None:
                legacy.append(seq)
        if legacy:
            await self._migration_loop_migrate(legacy)

            with self.scheduler.seqs_migration_activation(legacy):
                await self._migration_loop_get_outputs(legacy)
        self.has_runable_event.set()

    def start_pd_receive(self, seq):
        """Start the lease at arrival, independently of model batch
        admission."""
        try:
            self.scheduler.pd_coordinator.enqueue_receive(seq)
        except ValueError:
            migration = seq.migration_request
            handoff = migration.handoff
            self.engine_conn.queue_control(migration.remote_engine_id, PDControlRequest(
                action='revoke_unclaimed', transfer_id=handoff.transfer_id, engine_epoch=handoff.engine_epoch,
                reason='Decode could not enqueue the PD receive.'))
            raise
        task = asyncio.create_task(self._receive_handoff(seq))
        self._pd_receive_tasks.add(task)
        task.add_done_callback(self._pd_receive_tasks.discard)

    async def _receive_handoff(self, seq):
        owner = self.scheduler.pd_coordinator
        receive = owner.receives[seq.seq_id]
        request = receive.request
        handoff = request.handoff
        control = dict(transfer_id=handoff.transfer_id, engine_epoch=handoff.engine_epoch,
                       receiver_epoch=owner.epoch, receiver_seq_id=seq.seq_id,
                       receiver_engine_id=self.engine_conn.local_engine_id)
        result = None
        job = None
        claim_attempted = False
        renew_at = 0.0
        reported = False
        overdue_reported = False
        while True:
            now = time.monotonic()
            waiting = receive.logical_blocks is None
            if waiting and now >= receive.queued_at + owner.queue_timeout:
                owner.quarantine_receive(seq, 'PD receive exceeded its queue deadline.')
            if not waiting and time.time() >= request.deadline:
                owner.quarantine_receive(seq, 'PD transfer exceeded its progress deadline.')
            if receive.lease_deadline and now >= receive.lease_deadline:
                owner.quarantine_receive(seq, 'Prefill lease expired before renewal was acknowledged.')
            # Native tickets keep running after logical cancellation. Keep their
            # source lease alive until all ranks report drain, independently of output.
            needs_lease = (not receive.quarantined if job is None else not job.done())
            if needs_lease and now >= renew_at:
                action = 'renew' if claim_attempted and receive.lease_deadline else 'claim'
                renew_at = now + PD_RENEW_INTERVAL
                claim_attempted = True
                try:
                    # Start the local deadline before sending: an ACK may be delayed.
                    deadline = receive.lease_deadline or receive.queued_at + owner.release_timeout
                    timeout = owner.release_timeout
                    if not receive.quarantined:
                        deadline = min(deadline, receive.queued_at + owner.queue_timeout if waiting
                                       else now + max(0, request.deadline - time.time()))
                        timeout = max(0, deadline - now)
                    await asyncio.wait_for(self.engine_conn.control(
                        request.remote_engine_id, PDControlRequest(action=action, **control)), timeout=timeout)
                    acknowledged_at = time.monotonic()
                    if not receive.quarantined and acknowledged_at >= deadline:
                        owner.quarantine_receive(seq, 'PD lease acknowledgment arrived after its deadline.')
                    receive.lease_deadline = now + owner.release_timeout
                    renew_at = acknowledged_at + PD_RENEW_INTERVAL
                    self.migration_event.set()
                    logger.debug('PD receive lease acknowledged: transfer_id=%s session_id=%s phase=%s',
                                 handoff.transfer_id, seq.session_id,
                                 'queued' if receive.logical_blocks is None else 'receiving')
                except ValueError as error:
                    renew_at = float('inf')
                    owner.quarantine_receive(seq, f'Prefill {action} rejected: {error}')
                except (asyncio.TimeoutError, ConnectionError) as error:
                    # A lost ACK can mean P granted the claim. Retry with the same
                    # identity. Native drain continues while a renewal is retried.
                    deadline = receive.lease_deadline or receive.queued_at + owner.release_timeout
                    if time.monotonic() >= deadline:
                        owner.quarantine_receive(seq, f'Prefill lease renewal failed: {error}')
                    renew_at = time.monotonic() + 5
                    logger.warning('PD lease retry: transfer_id=%s session_id=%s action=%s error=%s',
                                   handoff.transfer_id, seq.session_id, action, error)
                except Exception as error:
                    renew_at = float('inf')
                    owner.quarantine_receive(seq, f'PD {action} failed with a non-retryable error: {error}')
                    logger.exception('PD control failed: transfer_id=%s session_id=%s action=%s',
                                     handoff.transfer_id, seq.session_id, action)
                # Admission/cancellation may have happened during the RPC.
                continue

            if receive.logical_blocks is None and not receive.quarantined:
                receive.changed.clear()
                timeout = min(renew_at, receive.queued_at + owner.queue_timeout) - time.monotonic()
                if receive.lease_deadline:
                    timeout = min(timeout, receive.lease_deadline - time.monotonic())
                try:
                    await asyncio.wait_for(receive.changed.wait(), timeout=max(0, timeout))
                except asyncio.TimeoutError:
                    pass
                continue

            if result is None:
                result = PDTransferResult(transfer_id=handoff.transfer_id, status='failed_drained')
                if not receive.quarantined:
                    try:
                        seq.state.activate()
                        if handoff.valid_token_count:
                            batch = MigrationExecutionBatch(protocol=seq.migration_request.protocol, receives=[request])
                            job = asyncio.create_task(self.executor.migrate(batch))
                            self._pd_native_jobs.add(job)
                            job.add_done_callback(self._pd_native_done)
                            result.status = 'completion_unknown'
                        else:
                            result.status = 'completed'
                    except Exception as error:
                        logger.exception('PD receive start failed: session_id=%s seq_id=%s transfer_id=%s '
                                         'remote_engine_id=%s', seq.session_id, seq.seq_id, handoff.transfer_id,
                                         request.remote_engine_id)
                        result.error = str(error)
            if job is not None and job.done():
                try:
                    result, = job.result()
                    if result.transfer_id != handoff.transfer_id:
                        raise ValueError('Native result belongs to a different PD transfer.')
                except (Exception, asyncio.CancelledError) as error:
                    logger.error('PD native receive task raised: session_id=%s seq_id=%s transfer_id=%s '
                                 'remote_engine_id=%s error=%s', seq.session_id, seq.seq_id,
                                 handoff.transfer_id, request.remote_engine_id, error, exc_info=True)
                    result = PDTransferResult(transfer_id=handoff.transfer_id, status='completion_unknown',
                                              error=str(error))
                job = None
            if job is None:
                action = owner.finish_receive(seq, result)
                if action != 'quarantined':
                    break
            if receive.quarantined:
                if not reported:
                    response_reqs(self.req_manager, seq.resp, ResponseType.INTERNAL_ENGINE_ERROR,
                                  err_msg=receive.error)
                    reported = True
                    self.engine_conn.queue_control(
                        request.remote_engine_id, PDControlRequest(action='revoke', reason=receive.error, **control))
                    logger.warning('PD receive quarantined: session_id=%s seq_id=%s transfer_id=%s '
                                   'remote_engine_id=%s status=%s prompt_tokens=%s external_tokens=%s '
                                   'release_timeout_s=%.0f error=%s',
                                   seq.session_id, seq.seq_id, handoff.transfer_id, request.remote_engine_id,
                                   result.status, handoff.valid_token_count, receive.external_tokens,
                                   owner.release_timeout, receive.error)
                remaining = receive.failed_at + owner.release_timeout - time.monotonic()
                if remaining <= 0 and not overdue_reported:
                    overdue_reported = True
                    logger.warning('PD receive still awaiting native drain; retaining destination cache: '
                                   'session_id=%s seq_id=%s transfer_id=%s remote_engine_id=%s',
                                   seq.session_id, seq.seq_id, handoff.transfer_id, request.remote_engine_id)
                if job is None:
                    # The executor returned unknown without a recoverable native outcome.
                    # Keep destinations quarantined. Without further renewals P
                    # eventually reclaims its source under the lease fallback.
                    if overdue_reported:
                        return
                    await asyncio.sleep(remaining)
                    continue
            if job is not None:
                await asyncio.wait([job], timeout=1)

        if action == 'stale':
            return
        self.engine_conn.queue_control(
            request.remote_engine_id, PDControlRequest(action='release' if claim_attempted else 'revoke', **control))
        if action == 'ready':
            # Publish only completed immutable full blocks. The exact loaded
            # recurrent state is a one-shot input, never an invented checkpoint.
            self.scheduler.block_trie.allocate(seq, token_limit=handoff.valid_token_count)
            seq.state.deactivate()
            finished = (seq.sampling_param.max_new_tokens <= 1
                        or handoff.first_token_id in seq.sampling_param.stop_words)
            # This token is generated by P. Anchor both ends of D's TPOT on D's local clock.
            first = time.time()
            seq.resp.first_token_timestamp = first
            seq.resp.req_metrics = RequestMetrics(first, seq.engine_events, first_token_timestamp=first,
                                                  cached_tokens=seq.remote_prefill_cached_tokens)
            output = InferOutput(session_id=seq.session_id, resp=seq.resp, finish=finished,
                                 token_ids=seq.generated_ids.copy(), logprobs=handoff.first_token_logprobs,
                                 req_metrics=seq.resp.req_metrics)
            self.resp_queue.put_nowait({seq.session_id: output})
            if finished:
                seq.pd_decode_pending = False
                seq.state.stop()
            self.has_runable_event.set()
            self.migration_event.set()
            return
        if not reported:
            error_msg = result.error or receive.error or f'PD receive {action}'
            logger.error('PD receive failed: session_id=%s seq_id=%s transfer_id=%s remote_engine_id=%s '
                         'status=%s action=%s prompt_tokens=%s external_tokens=%s error=%s',
                         seq.session_id, seq.seq_id, handoff.transfer_id, request.remote_engine_id,
                         result.status, action, handoff.valid_token_count, receive.external_tokens, error_msg)
            response_reqs(self.req_manager, seq.resp, ResponseType.INTERNAL_ENGINE_ERROR, err_msg=error_msg)
        if action == 'stop':
            seq.state.release_paging_resources()
            seq.state.stop()
        else:
            self.scheduler.end_session(seq.session_id)
        self.migration_event.set()

    async def migration_loop(self):
        """Async loop migration."""
        while not self.stop_event.is_set():
            if self._sleep_requested:
                self.migration_event.clear()
                self._migration_sleep_drain_event.set()
                await self._sleep_resume_event.wait()
                continue

            migration_ready = self.scheduler.schedule_migration()
            if not migration_ready and not self.scheduler.has_migration_waiting():
                # Receive completion also signals this event. Consume that
                # notification before waiting, otherwise an idle loop spins.
                self.migration_event.clear()
                await self.migration_event.wait()
            elif migration_ready:
                self.migration_event.clear()
                await self._migration_loop_process_ready(migration_ready)
            else:
                # A claim ACK or completed decode can make a queued receive
                # admissible immediately; retain a bounded capacity fallback.
                self.migration_event.clear()
                try:
                    await asyncio.wait_for(self.migration_event.wait(), timeout=.5)
                except asyncio.TimeoutError:
                    pass

    def start(self, event_loop: asyncio.AbstractEventLoop):
        """Create async tasks."""
        # start executor
        logger.info('Starting executor.')
        self.executor.start(self.forward_event)
        # start owned loops
        self.tasks.add(event_loop.create_task(self.executor.wait_tasks(), name='MainLoopWaitExecutor'))
        logger.info('Starting async task MainLoopPreprocessMessage.')
        self.tasks.add(event_loop.create_task(self.preprocess_loop(), name='MainLoopPreprocessMessage'))
        logger.info('Starting async task MainLoopResponse.')
        self.tasks.add(event_loop.create_task(self.send_response_loop(), name='MainLoopSendResponse'))
        logger.info('Starting async task MainLoop.')
        self.tasks.add(event_loop.create_task(self.main_loop(), name='MainLoopMain'))
        if self.config.role != EngineRole.Hybrid:
            logger.info('Starting async task MigrationLoop.')
            self.tasks.add(event_loop.create_task(self.migration_loop(), name='MainLoopMigration'))
            self.tasks.add(event_loop.create_task(self.pd_maintenance_loop(), name='PDExportExpiry'))

        for task in self.tasks:
            task.add_done_callback(self.tasks.discard)

    async def wait_tasks(self):
        """Wait for all tasks to finish."""
        if not self.tasks:
            return

        # copy the tasks so callback of tasks would not update it
        tasks = self.tasks.copy()
        try:
            await wait_for_async_tasks(tasks)
        except asyncio.CancelledError:
            logger.info('EngineLoop wait_tasks cancelled.')
            raise
        except BaseException:
            logger.error('EngineLoop wait_tasks failed.')
            raise
        finally:
            logger.debug('EngineLoop wait_tasks cleanup.')
            # Make sure task finished/cancelled here.
            # Error might happen if executor release before executor wait_tasks finish.
            await cancel_async_tasks(tasks)

    async def drain_pd_transfers(self, timeout=PD_SHUTDOWN_TIMEOUT):
        """Let cancelled requests renew and finish before stopping their
        workers.

        A timeout leaves every hold intact. The caller must terminate isolated workers or retain the in-process engine.
        asyncio.wait does not cancel native jobs when the grace period expires.
        """
        owner = self.scheduler.pd_coordinator
        deadline = time.monotonic() + timeout
        while owner.has_pending() or self._pd_receive_tasks or self._pd_native_jobs:
            for seq in owner.expire_exports(time.monotonic()):
                self.scheduler.end_session(seq.session_id)
            notifications, owner.notifications = owner.notifications, []
            for peer, request in notifications:
                self.engine_conn.queue_control(peer, request)
            tasks = {task for task in self._pd_receive_tasks | self._pd_native_jobs if not task.done()}
            if not owner.has_pending() and not tasks:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                transfers = list(owner.exports) + [r.request.handoff.transfer_id for r in owner.receives.values()]
                logger.error('PD shutdown drain timed out: native_jobs=%d transfers=%s status=%s. '
                             'Retaining cache holds; worker process termination is required.',
                             len(self._pd_native_jobs), transfers[:8], owner.snapshot())
                raise RuntimeError('PD shutdown timed out; cache holds require worker process termination.')
            if tasks:
                await asyncio.wait(tasks, timeout=min(remaining, 0.1))
            else:
                await asyncio.sleep(min(remaining, 0.1))

    def stop(self):
        """Stop all loops."""
        if self.stop_event.is_set():
            # Already stopped, avoid calling executor.stop() multiple times
            return
        self.executor.stop()
        self.stop_event.set()
        self.cancel()

    def cancel(self):
        """Cancel all loops."""
        for task in self.tasks | self._pd_receive_tasks:
            if not task.done():
                task.cancel()
        self.tasks.clear()


def build_engine_loop(engine: 'Engine'):
    """Build engine loop."""
    from lmdeploy.pytorch.paging.compact_state import SSMStateManager

    from .inputs_maker import build_inputs_maker

    config = EngineLoopConfig.from_engine(engine)
    inputs_maker = build_inputs_maker(engine)
    return EngineLoop(
        req_manager=engine.req_manager,
        scheduler=engine.scheduler,
        state_checkpoints=engine.scheduler.state_checkpoints,
        executor=engine.executor,
        seq_strategy=engine.seq_strategy,
        inputs_maker=inputs_maker,
        config=config,
        engine_conn=engine.engine_conn,
        compact_state_manager=(engine.scheduler.state_manager
                               if isinstance(engine.scheduler.state_manager, SSMStateManager) else None),
    )
