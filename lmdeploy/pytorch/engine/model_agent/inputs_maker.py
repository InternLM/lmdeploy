# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import contextlib
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from lmdeploy.pytorch.disagg.config import EngineRole

from .dp_utils import wait_dist_work

if TYPE_CHECKING:
    from .agent import BaseModelAgent


# Polling is only used inside the worker actor while a real input is in the
# CPU-side preprocess queue but has not reached the CUDA-ready queue yet.
_PREPROCESS_POLL_INTERVAL = 0.001

# Ray actor delivery of forward_async may lag behind the background forward
# loop by a few event-loop turns. Yield briefly before falling back to dummy
# inputs so just-scheduled real inputs can reach _pre_in_que.
_FORWARD_RPC_YIELD_TURNS = 2

# After a real step that could not be 1-step prefetched (e.g., chunked prefill,
# prefill-to-decode, or back-to-back P-pool prefills), _ready_event completes at
# the same instant as get_output_async. Waiting briefly on wake_event lets
# engine_loop finish its round-trip instead of slipping into a spurious dummy
# step that can lock DP ranks into anti-phase waves.
_FOLLOWUP_INPUT_GRACE_INTERVAL = 0.003


def _create_ready_event():
    """Create a blocking CUDA event, falling back when unsupported by
    backend."""
    try:
        return torch.cuda.Event(blocking=True)
    except TypeError:
        return torch.cuda.Event()


class DefaultForwardInputsMaker:
    """Default forward inputs maker."""

    def __init__(self, model_agent: 'BaseModelAgent'):
        self._in_que = model_agent._in_que

    async def get(self):
        """get."""
        return await self._in_que.get()

    def step(self):
        """step."""
        # No-op for default maker
        pass

    def close(self):
        """Release any resources owned by this maker."""
        pass


class DPForwardInputsMaker:
    """DP forward inputs maker.

    DP workers must enter a forward step even when a rank has no local request,
    so this maker creates dummy inputs as a fallback. Real inputs arrive in two
    stages: ``set_forward_inputs`` enqueues CPU-side data into ``_pre_in_que``,
    then the preprocess task moves CUDA-ready data to ``_in_que``. A non-empty
    ``_pre_in_que`` is therefore pending real work and should delay dummy
    fallback, except while the model agent is sleeping because those queued
    items may be stale across sleep/wakeup.
    """

    _dummy_meta = None
    _dummy_signature = None

    def __init__(self, model_agent: 'BaseModelAgent'):
        self.model_agent = model_agent
        self.dist_ctx = model_agent.dist_ctx
        self.model_config = model_agent.model_config
        self.cache_config = model_agent.cache_config
        self.inputs_strategy = model_agent.inputs_strategy
        self.device = model_agent.device
        self._pre_in_que = model_agent._pre_in_que
        self._in_que = model_agent._in_que

        # maker metas
        self._ready_event = _create_ready_event()
        self._ready_event.record()
        self._ready_event_executor: ThreadPoolExecutor | None = None
        self._ready_event_future: tuple[Any, asyncio.Future] | None = None
        self._use_ready_event_executor = True
        self._prev_step_real = False
        self.clear_dummy_cache()
        model_agent._inputs_maker = self

    def clear_dummy_cache(self):
        """Release all tensor templates, including speculative draft IDs."""
        self._dummy_cache = {}
        self._dummy_meta = None
        self._dummy_signature = None

    def _make_dummy_forward_inputs(self):
        """Reuse read-only tensor storage, never the mutable per-step
        wrappers."""
        cache_config = getattr(self.model_agent, 'cache_config', self.cache_config)
        is_decoding = cache_config.role != EngineRole.Prefill
        dist_config = self.dist_ctx.dist_config
        batch_size = 2 if dist_config.enable_microbatch else 1
        batch_size = min(cache_config.max_batches, batch_size)
        meta = self.model_agent.make_dummy_meta
        return_logits = self.model_agent.spec_agent.is_enabled()
        key = (id(meta), batch_size, is_decoding, return_logits)
        # KV wakeup can replace the metadata and build_cache_engine can then
        # change the compact layout in place. Hold meta itself to pin its id.
        signature = (getattr(meta, 'use_ssm', None), getattr(meta, 'use_mrope', None),
                     getattr(meta, 'compact_bank_width', None), getattr(meta, 'compact_auxiliary_runtime', None))
        sleeping = self._is_sleeping()
        if self._dummy_meta is not meta or self._dummy_signature != signature:
            self.clear_dummy_cache()
        cached = self._dummy_cache.get(key)
        if cached is None:
            config = getattr(self.model_agent, 'model_config', self.model_config)
            inputs = self.inputs_strategy.make_dummy(batch_size,
                                                      is_decoding,
                                                      device=self.device,
                                                      vocab_size=config.vocab_size,
                                                      meta=meta)
            extra = self.inputs_strategy.make_dummy_extra_inputs(inputs, meta=meta)
            if not sleeping:
                self._dummy_meta = meta
                self._dummy_signature = signature
                self._dummy_cache[key] = (inputs, extra)
        else:
            inputs, extra = cached
        # _prepare_dp_v1 assigns dp_meta and enable_microbatch. Speculation
        # replaces fields on extra, and the background loop pops transfer metadata.
        return dict(inputs=copy(inputs), extra_inputs=copy(extra), return_logits=return_logits)

    def _is_sleeping(self):
        """Whether the model agent is entering sleep."""
        state = getattr(self.model_agent, 'state', None)
        sleeping = getattr(state, 'is_sleeping', False) is True
        if sleeping and self._dummy_signature is not None:
            self.clear_dummy_cache()
        return sleeping

    def _has_pending_real_inputs(self):
        """Whether real inputs are waiting for preprocessing or ready.

        ``_pre_in_que`` matters even when ``_in_que`` is empty: H2D transfer and
        lightweight preprocessing happen between those queues, and replacing
        that pending real input with a dummy would waste a DP forward step.
        """
        if self._is_sleeping():
            return False
        return self._in_que.qsize() > 0 or self._pre_in_que.qsize() > 0

    def _get_input_wake_event(self) -> asyncio.Event | None:
        event = getattr(self.model_agent, '_input_wake_event', None)
        return event if isinstance(event, asyncio.Event) else None

    @staticmethod
    def _consume_superseded_future(fut: asyncio.Future) -> None:
        if fut.done() and not fut.cancelled():
            with contextlib.suppress(BaseException):
                fut.exception()

    def _clear_ready_event_future(self) -> None:
        cached = getattr(self, '_ready_event_future', None)
        if cached is None:
            return
        self._ready_event_future = None
        _, fut = cached
        if fut.done():
            self._consume_superseded_future(fut)
        else:
            fut.add_done_callback(self._consume_superseded_future)

    def _get_ready_event_future(self, loop: asyncio.AbstractEventLoop) -> asyncio.Future | None:
        if not getattr(self, '_use_ready_event_executor', False):
            return None
        event = self._ready_event
        synchronize = getattr(event, 'synchronize', None)
        if not callable(synchronize):
            return None
        cached = getattr(self, '_ready_event_future', None)
        if cached is not None:
            cached_event, cached_fut = cached
            if cached_event is event and not cached_fut.cancelled():
                return cached_fut
            self._clear_ready_event_future()
        executor = getattr(self, '_ready_event_executor', None)
        if executor is None:
            initializer = None
            event_cls = torch.cuda.Event
            if isinstance(event_cls, type) and isinstance(event, event_cls) and torch.cuda.is_available():
                device_idx = torch.cuda.current_device()
                initializer = lambda d=device_idx: torch.cuda.set_device(d)  # noqa: E731
            executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix='dp_ready_event',
                initializer=initializer,
            )
            self._ready_event_executor = executor
        fut = loop.run_in_executor(executor, synchronize)
        self._ready_event_future = (event, fut)
        return fut

    async def _wait_preprocessed_real_inputs(self):
        """Wait until queued real inputs are ready for forward.

        Keep checking the sleep state while waiting so sleep/wakeup can ignore stale queued inputs and let the normal
        dummy/sleep metadata path run.
        """
        wake_event = self._get_input_wake_event()
        while not self._is_sleeping() and self._in_que.qsize() == 0 and self._pre_in_que.qsize() > 0:
            if wake_event is None:
                await asyncio.sleep(_PREPROCESS_POLL_INTERVAL)
                continue
            wake_event.clear()
            if self._is_sleeping() or self._in_que.qsize() > 0 or self._pre_in_que.qsize() == 0:
                break
            await wake_event.wait()

    async def _yield_to_forward_rpc(self):
        """Let scheduled worker RPCs enqueue inputs before dummy fallback.

        The scheduler may have already issued ``worker.forward_async.remote``,
        while the worker actor has not yet executed ``set_forward_inputs``.
        A few zero-time yields reduce dummy forwards caused by this async
        delivery gap without making the loop block when no real work exists.
        """
        if self._is_sleeping():
            return
        for _ in range(_FORWARD_RPC_YIELD_TURNS):
            if self._has_pending_real_inputs():
                return
            await asyncio.sleep(0)

    async def _gather_input_state(self, has_inputs: bool, is_sleeping: bool):
        """Agree on real work and sleep before leaving the attention-TP phase.

        Sleep RPCs reach TP workers independently. Even a sleeping rank must enter this collective, or its peer can wait
        here while it enters the world-wide DP metadata collective. A local sleep transition makes the whole attention-
        TP group use dummy inputs until DP sleep rendezvous.
        """
        attn_tp_group = self.dist_ctx.attn_tp_group
        attn_tp = self.dist_ctx.dist_config.attn_tp
        if attn_tp == 1:
            return has_inputs, is_sleeping

        group = attn_tp_group.cpu_group
        state = torch.tensor((int(has_inputs), int(is_sleeping)))
        handle = dist.all_reduce(state, op=dist.ReduceOp.SUM, group=group, async_op=True)
        await wait_dist_work(handle)
        return bool(state[0]), bool(state[1])

    async def _get_inputs(self):
        await self._wait_preprocessed_real_inputs()

        # Do not consume stale queued data once this worker starts sleeping.
        is_sleeping = self._is_sleeping()
        forward_inputs = None
        if not is_sleeping:
            try:
                forward_inputs = self._in_que.get_nowait()
            except asyncio.QueueEmpty:
                pass

        has_inputs, any_sleeping = await self._gather_input_state(forward_inputs is not None, is_sleeping)
        if any_sleeping:
            return None
        if has_inputs and forward_inputs is None:
            forward_inputs = await self._in_que.get()

        return forward_inputs

    async def _wait_for_inputs_or_ready_event(self):
        """Wait until real inputs arrive, the worker sleeps, or the previous
        GPU step completes."""
        wake_event = self._get_input_wake_event()
        while not self._is_sleeping() and not self._has_pending_real_inputs() and not self._ready_event.query():
            if wake_event is None:
                await asyncio.sleep(_PREPROCESS_POLL_INTERVAL)
                continue
            loop = asyncio.get_running_loop()
            ready_fut = self._get_ready_event_future(loop)
            if ready_fut is None:
                await asyncio.sleep(_PREPROCESS_POLL_INTERVAL)
                continue
            wake_event.clear()
            if self._is_sleeping() or self._has_pending_real_inputs() or self._ready_event.query():
                break
            wake_task = loop.create_task(wake_event.wait())
            try:
                done, _ = await asyncio.wait((wake_task, ready_fut), return_when=asyncio.FIRST_COMPLETED)
                if ready_fut in done:
                    ready_fut.result()
                    break
            finally:
                if not wake_task.done():
                    wake_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await wake_task

    async def _wait_for_followup_real_input(self):
        """Give engine_loop a brief event-driven grace window after a real
        step."""
        if not getattr(self, '_prev_step_real', False):
            return
        if self._is_sleeping() or self._has_pending_real_inputs():
            return
        wake_event = self._get_input_wake_event()
        if wake_event is None or _FOLLOWUP_INPUT_GRACE_INTERVAL <= 0:
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _FOLLOWUP_INPUT_GRACE_INTERVAL
        while not self._is_sleeping() and not self._has_pending_real_inputs():
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            wake_event.clear()
            if self._is_sleeping() or self._has_pending_real_inputs():
                break
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(wake_event.wait(), timeout=remaining)

    async def get(self):
        """get."""
        await self._wait_for_inputs_or_ready_event()

        await self._wait_for_followup_real_input()

        await self._yield_to_forward_rpc()

        # try get inputs
        forward_inputs = await self._get_inputs()

        # Make dummy inputs. Connector-only steps must still join the global
        # DP forward rendezvous while preserving their connector metadata.
        if forward_inputs is None:
            self._prev_step_real = False
            forward_inputs = self._make_dummy_forward_inputs()
        elif forward_inputs['inputs'] is None and forward_inputs['delta'] is None:
            self._prev_step_real = False
            if forward_inputs.get('kv_connector_metadata') is None:
                # Pure local cache flushes do not enter world collectives or consume a DP round.
                cache_inputs = forward_inputs.get('cache_inputs')
                assert bool(getattr(cache_inputs, 'hot_swa_flush_plan', None))
            else:
                forward_inputs = {**forward_inputs, **self._make_dummy_forward_inputs()}
        else:
            inputs = forward_inputs.get('inputs')
            self._prev_step_real = not (inputs is not None and getattr(inputs, 'is_dummy', False))

        return forward_inputs

    def step(self):
        """step."""
        self._clear_ready_event_future()
        self._ready_event.wait()
        self._ready_event = _create_ready_event()
        self._ready_event.record()

    def close(self):
        """Shut down the background event-synchronization executor if
        created."""
        self.clear_dummy_cache()
        if getattr(self.model_agent, '_inputs_maker', None) is self:
            self.model_agent._inputs_maker = None
        self._clear_ready_event_future()
        self._use_ready_event_executor = False
        executor = getattr(self, '_ready_event_executor', None)
        if executor is not None:
            self._ready_event_executor = None
            executor.shutdown(wait=False, cancel_futures=True)


def build_inputs_maker(model_agent: 'BaseModelAgent'):
    """Build inputs maker."""
    dist_config = model_agent.dist_ctx.dist_config
    if dist_config.dp > 1:
        return DPForwardInputsMaker(model_agent)
    else:
        return DefaultForwardInputsMaker(model_agent)
