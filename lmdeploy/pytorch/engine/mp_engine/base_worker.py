# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from lmdeploy.messages import EngineOutput, ResponseType
from lmdeploy.pytorch.disagg.conn.protocol import (
    DistServeConnectionRequest,
    DistServeDropConnectionRequest,
    DistServeInitRequest,
)
from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')

if TYPE_CHECKING:
    from lmdeploy.pytorch.engine.engine import Engine


@dataclass(frozen=True)
class StreamError:
    """Serializable error raised by a remote streaming producer."""

    type_name: str
    message: str

    @classmethod
    def from_exception(cls, error: BaseException):
        """Build a transport-safe error description."""
        try:
            error_type = type(error)
            type_name = f'{error_type.__module__}.{error_type.__qualname__}'
        except BaseException:
            type_name = '<unknown exception type>'
        try:
            # A custom __str__ can itself raise or return an unpicklable str subclass.
            message = str.__str__(str(error))
        except BaseException:
            message = '<unprintable exception>'
        return cls(type_name=type_name, message=message)


class MPStreamError(RuntimeError):
    """Error propagated by an MP streaming transport."""

    def __init__(self, error: StreamError):
        self.remote_error = error
        super().__init__(f'{error.type_name}: {error.message}')


@dataclass
class StreamPollResult:
    """Atomic snapshot returned by an MP stream poll."""

    output: Any = None
    has_output: bool = False
    done: bool = False
    error: StreamError | None = None


@dataclass
class StreamMailbox:
    """Single-slot coalescing mailbox shared by MP stream backends."""

    event: asyncio.Event = field(default_factory=asyncio.Event)
    output: Any = None
    pending: bool = False
    done: bool = False
    error: StreamError | None = None
    _waiter: Callable[[], None] | None = None

    def _notify_waiter(self):
        waiter = self._waiter
        if waiter is not None:
            self._waiter = None
            waiter()

    def publish(self, output: Any):
        """Publish or replace the pending coalesced output."""
        if self.done:
            raise RuntimeError('Cannot publish output after stream completion.')
        self.output = output
        self.pending = True
        self.event.set()
        self._notify_waiter()

    def finish(self):
        """Mark the producer complete without touching pending output."""
        self.done = True
        self.event.set()
        self._notify_waiter()

    def fail(self, error: StreamError | BaseException):
        """Record a producer failure without overwriting pending output."""
        self.error = error if isinstance(error, StreamError) else StreamError.from_exception(error)
        self.done = True
        self.event.set()
        self._notify_waiter()

    def drain(self):
        """Atomically transfer pending output and terminal state."""
        poll_result = StreamPollResult(
            output=self.output if self.pending else None,
            has_output=self.pending,
            done=self.done,
            error=self.error,
        )
        self.output = None
        self.pending = False
        self.error = None
        self.event.clear()
        return poll_result


def iter_stream_poll_outputs(poll_result: StreamPollResult, method: str):
    """Apply common Ray/ZMQ output and error delivery semantics."""
    if poll_result.has_output:
        yield poll_result.output
    if poll_result.error is not None:
        error = poll_result.error
        error_msg = f'{error.type_name}: {error.message}'
        if method == 'instance_async_stream_infer':
            yield EngineOutput(ResponseType.INTERNAL_ENGINE_ERROR, [], error_msg=error_msg)
        else:
            raise MPStreamError(error)


class EngineInstancePool:
    """Engine Instance Pool."""

    def __init__(self, engine):
        from lmdeploy.pytorch.engine import Engine
        self.engine: Engine = engine
        # enlarge `num_instance`, otherwise an sequence cannot be stopped in time
        self.num_instance = self.engine.engine_config.max_batch_size * 2
        self.pool = None
        self.pd_instances = {}

    def create_instance_pool(self, num_instance: int):
        """Create instance pool."""
        pool = asyncio.Queue(maxsize=num_instance)
        for _ in range(num_instance):
            instance = self.engine.create_instance()
            pool.put_nowait(instance)
        return pool

    @asynccontextmanager
    async def instance(self, *, pd_receive=False):
        """Get an instance from the pool."""
        if pd_receive:
            from lmdeploy.pytorch.envs import pd_max_pending_receives

            if len(self.pd_instances) >= pd_max_pending_receives:
                raise RuntimeError('PD engine instance limit exceeded.')
            instance = self.engine.create_instance()
            self.pd_instances[id(instance)] = instance
            try:
                yield instance
            finally:
                del self.pd_instances[id(instance)]
            return
        # lazy create pool
        if self.pool is None:
            self.pool = self.create_instance_pool(self.num_instance)
        instance = await self.pool.get()
        try:
            yield instance
        finally:
            self.pool.put_nowait(instance)

    async def async_end(self, session_id: int):
        """End the given session."""
        async with self.instance() as instance:
            return await instance.async_end(session_id)

    async def async_cancel(self, session_id: int):
        """Stop current streaming inference."""
        async with self.instance() as instance:
            return await instance.async_cancel(session_id)

    async def async_stream_infer(self, session_id, input_ids, gen_config=None, **kwargs):
        """Send stream inference request."""
        migration = gen_config.migration_request if gen_config is not None else None
        async with self.instance(pd_receive=migration is not None and migration.handoff is not None) as instance:
            async for result in instance.async_stream_infer(session_id, input_ids, gen_config=gen_config, **kwargs):
                yield result


class EngineWorkerBase:
    """Base class for engine worker."""

    def __init__(self, engine: 'Engine'):
        engine.start_loop()
        self.engine = engine
        self.instance_pool = EngineInstancePool(engine)

    def end_session(self, session_id: int):
        """End session."""
        return self.engine.end_session(session_id)

    def get_engine_config(self):
        """Get engine config."""
        return self.engine.get_engine_config()

    def get_vocab_size(self) -> int:
        """Get the loaded model's output vocabulary size."""
        return self.engine.vocab_size

    def get_schedule_metrics(self):
        """Get schedule metrics."""
        return self.engine.get_schedule_metrics()

    def get_health_status(self):
        """Get engine health status."""
        return self.engine.get_local_health_status()

    def p2p_initialize(self, conn_request: DistServeInitRequest):
        """Init rdma link."""
        return self.engine.p2p_initialize(conn_request)

    def get_pd_engine_info(self):
        return self.engine.get_pd_engine_info()

    def pd_control(self, request):
        return self.engine.pd_control(request)

    def p2p_connect(self, conn_request: DistServeConnectionRequest):
        """rdma_connect."""
        return self.engine.p2p_connect(conn_request)

    def p2p_drop_connect(self, drop_conn_request: DistServeDropConnectionRequest):
        """Drop connection.

        1. drop engine connection (zmq connection)
        2. TODO(JimyMa) drop RDMA Connection.
        """
        return self.engine.p2p_drop_connect(drop_conn_request)

    async def get_sleep_error(self, level: int = 1) -> str | None:
        """Forward the side-effect-free sleep capability query."""
        return await self.engine.get_sleep_error(level)

    async def can_reuse_weight_version(self, weight_version: str) -> bool:
        """Check whether this engine can reuse the requested Store version."""
        return await self.engine.can_reuse_weight_version(weight_version)

    async def sleep(self, level: int = 1, weight_version: str | None = None):
        """sleep."""
        if weight_version is None:
            await self.engine.sleep(level)
        else:
            await self.engine.sleep(level, weight_version=weight_version)

    def wakeup(self, tags: list[str] | None = None):
        """Wakeup."""
        return self.engine.wakeup(tags)

    def update_params(self, request: Any):
        """Update params."""
        return self.engine.update_params(request)

    async def get_checkpoint_engine_status(self):
        """Get checkpoint-engine readiness."""
        return await self.engine.get_checkpoint_engine_status()

    async def update_weights_from_ipc(self, request: Any, reject_reason: str | None = None):
        """Receive weights through checkpoint-engine CUDA IPC."""
        return await self.engine.update_weights_from_ipc(request, reject_reason)

    def complete_weights_update(self):
        """Record a successful external weights update."""
        return self.engine.complete_weights_update()

    async def init_weights_update_group(self, request: Any):
        """Init disaggregated weights-update process group."""
        return await self.engine.init_weights_update_group(request)

    async def update_weights_from_distributed(self, request: Any):
        """Receive weights through the disaggregated process group."""
        return await self.engine.update_weights_from_distributed(request)

    async def destroy_weights_update_group(self, request: Any):
        """Tear down a previously initialized weights-update process group."""
        return await self.engine.destroy_weights_update_group(request)

    def close(self) -> None:
        """Close engine worker."""
        self.engine.close()

    async def trim_routed_experts(self, key: str, num_rows: int) -> str:
        from ..engine_instance import EngineInstance
        return await EngineInstance.trim_routed_experts(key, num_rows)

    async def instance_async_end(self, session_id: int):
        """End the given session."""
        return await self.instance_pool.async_end(session_id)

    async def instance_resume_multimodal(self, session_id: int, seq_id: int, inputs: dict):
        # Streaming requests may occupy every pooled instance while waiting for media.
        # A short-lived control sender must not wait for one of those requests to finish.
        instance = self.engine.create_instance()
        return await instance.async_resume_multimodal(session_id, seq_id, inputs)

    async def instance_async_cancel(self, session_id: int):
        """Stop current streaming inference."""
        return await self.instance_pool.async_cancel(session_id)

    async def instance_async_stream_infer(self, *args, **kwargs):
        """Send stream inference request."""
        async for result in self.instance_pool.async_stream_infer(*args, **kwargs):
            yield result


class EngineOutputGather:
    """Helper class to gather incremental engine output."""

    def __init__(self):
        self._output = dict()

    def get(self, stream_id):
        if stream_id not in self._output:
            self._output[stream_id] = EngineOutput(status=None, token_ids=[], logprobs=None)
        return self._output[stream_id]

    def add(self, stream_id, result):
        if isinstance(result, EngineOutput):
            self._extend(self.get(stream_id), result)

    @staticmethod
    def _extend(output: EngineOutput, result: EngineOutput):
        output.token_ids.extend(result.token_ids or [])
        metrics = result.req_metrics
        if (metrics is not None and getattr(metrics, 'prefill', None) is not None
                and (output.req_metrics is None or getattr(output.req_metrics, 'prefill', None) is None)):
            output.req_metrics = metrics
        if result.logprobs is not None:
            if output.logprobs is None:
                output.logprobs = []
            output.logprobs.extend(result.logprobs)

    def pop(self, stream_id, result):
        if not isinstance(result, EngineOutput):
            return result
        output = self._output.pop(stream_id, None)
        if output is None:
            return result
        return self._apply(output, result)

    @staticmethod
    def _apply(output: EngineOutput, result: EngineOutput):
        result.token_ids = output.token_ids
        result.logprobs = output.logprobs
        if getattr(output.req_metrics, 'prefill', None) is not None:
            if result.req_metrics is None:
                result.req_metrics = output.req_metrics
            else:
                result.req_metrics.prefill = output.req_metrics.prefill
        return result

    @classmethod
    def merge(cls, previous: EngineOutput, result: EngineOutput) -> EngineOutput:
        """Reuse owned lists while keeping the newest status and metadata."""
        cls._extend(previous, result)
        return cls._apply(previous, result)

    def discard(self, stream_id):
        """Discard gathered output for a stream."""
        self._output.pop(stream_id, None)
