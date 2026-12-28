# Copyright (c) OpenMMLab. All rights reserved.
import asyncio

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
from lmdeploy.pytorch.ray import RayContext, get_device_str, get_resource_kwargs
from lmdeploy.utils import get_logger

from .base import MPEngine
from .base_worker import EngineOutputGather, EngineWorkerBase, StreamMailbox, StreamPollResult, iter_stream_poll_outputs

logger = get_logger('lmdeploy')


async def _discard_abandoned_poll(ref):
    """Observe the original RPC, not a second poll of the already drained
    mailbox."""
    try:
        result = await ref
        key = getattr(result.output, 'routed_experts', None)
        if isinstance(key, str):
            from ..engine_instance import discard_routed_experts
            store = await asyncio.to_thread(ray.get_actor, 'shared_store', namespace='lmdeploy')
            discard_routed_experts(key, store)
    except Exception:
        logger.exception('Ray MP abandoned stream poll cleanup failed.')


class RayEngineWorker(EngineWorkerBase):

    def __init__(self,
                 model_path: str,
                 engine_config: PytorchEngineConfig = None,
                 log_level: int = 30,
                 **kwargs) -> None:
        """Initialize Ray engine worker."""
        from lmdeploy.pytorch.engine.engine import Engine
        logger.setLevel(log_level)
        # create engine
        if engine_config is not None:
            engine_config.enable_mp_engine = False
        engine = Engine.from_pretrained(model_path, engine_config=engine_config, **kwargs)
        super().__init__(engine)

        self._stream_id = 0
        self._stream_aiter = dict()
        self._stream_task = dict()
        self._engine_output_gather = EngineOutputGather()

    async def _stream_task_wrapper(self, stream_id: int, init_event: asyncio.Event, func: str, *args, **kwargs):
        """Create a stream task."""
        method = getattr(self, func)
        stream_state = self._stream_aiter[stream_id]

        # notify after add msg
        def _notify_add_msg():
            nonlocal init_event
            init_event.set()

        if func == 'instance_async_stream_infer':
            kwargs['notify_add_msg_func'] = _notify_add_msg

        try:
            generator = method(*args, **kwargs)
            async for result in generator:
                self._engine_output_gather.add(stream_id, result)
                stream_state.publish(result)
        except asyncio.CancelledError:
            stream_state.finish()
            raise
        except Exception as error:
            logger.exception(f'Stream task {stream_id} failed.')
            stream_state.fail(error)
        else:
            stream_state.finish()
        finally:
            if not init_event.is_set():
                init_event.set()

    async def create_stream_task(self, func, *args, **kwargs):
        """Create a stream task."""
        stream_id = self._stream_id
        self._stream_id += 1
        event_loop = asyncio.get_event_loop()
        self._stream_aiter[stream_id] = StreamMailbox()
        init_event = asyncio.Event()
        task = event_loop.create_task(self._stream_task_wrapper(stream_id, init_event, func, *args, **kwargs))
        self._stream_task[stream_id] = task
        await init_event.wait()

        return stream_id

    async def get_stream_task_result(self, stream_id: int):
        """Get the result of a stream task."""
        stream_out = self._stream_aiter.get(stream_id)
        if stream_out is None:
            return StreamPollResult(done=True)
        await stream_out.event.wait()
        poll_result = stream_out.drain()

        if poll_result.has_output:
            poll_result.output = self._engine_output_gather.pop(stream_id, poll_result.output)
        elif poll_result.done:
            self._engine_output_gather.discard(stream_id)

        if poll_result.done:
            self._stream_aiter.pop(stream_id, None)
            self._stream_task.pop(stream_id, None)
        return poll_result

    async def drop_stream_task(self, stream_id: int):
        """Drop an abandoned stream task."""
        stream_out = self._stream_aiter.get(stream_id, None)
        task = self._stream_task.get(stream_id, None)
        if task is not None and task.done():
            try:
                exc = task.exception()
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception(f'Ray MP abandoned stream task state check failed: stream_id={stream_id}.')
            else:
                if exc is not None:
                    logger.error(
                        f'Ray MP abandoned stream task finished with exception: stream_id={stream_id}.',
                        exc_info=(type(exc), exc, exc.__traceback__))
        elif task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception(f'Ray MP abandoned stream task failed during drop: stream_id={stream_id}.')
        if stream_out is not None:
            # Registration may already have finished, but the caller never polled the terminal output.
            key = getattr(stream_out.output, 'routed_experts', None)
            if isinstance(key, str):
                from ..engine_instance import discard_routed_experts
                discard_routed_experts(key)
            stream_out.finish()
        self._stream_aiter.pop(stream_id, None)
        self._stream_task.pop(stream_id, None)
        self._engine_output_gather.discard(stream_id)


def _update_runtime_envs(runtime_env: dict):
    """Update runtime envs."""
    new_envs = _envs.get_all_envs()
    env_vars: dict = runtime_env.get('env_vars', {})
    env_vars.update(new_envs)
    runtime_env['env_vars'] = env_vars
    return runtime_env


class RayMPEngine(MPEngine):

    def __init__(self, model_path: str, engine_config: PytorchEngineConfig = None,
                 trust_remote_code: bool = False, **kwargs) -> None:
        """Initialize mp engine."""
        self.ray_ctx = self._init_ray(engine_config)
        placement_group = self.ray_ctx.get_placement_group()
        self.placement_group = placement_group

        self.worker = self._create_worker(model_path, engine_config, log_level=logger.level,
                                          trust_remote_code=trust_remote_code, **kwargs)
        super().__init__()

    def _init_ray(self, engine_config: PytorchEngineConfig = None):
        """Initialize Ray."""
        if engine_config is None:
            engine_config = PytorchEngineConfig()

        dist_config = ConfigBuilder.build_dist_config(engine_config)
        ray_ctx = RayContext(dist_config.attn_tp, dp=dist_config.dp, device_type=engine_config.device_type)
        return ray_ctx

    def _create_worker(self, model_path: str, engine_config: PytorchEngineConfig = None, **kwargs):
        """Create a Ray worker."""
        bundle_id = 0 if len(_envs.ray_external_pg_bundles) == 0 else _envs.ray_external_pg_bundles[0]
        scheduling_strategy = PlacementGroupSchedulingStrategy(
            placement_group=self.placement_group,
            placement_group_capture_child_tasks=True,
            placement_group_bundle_index=bundle_id,
        )

        runtime_env = dict()
        _update_runtime_envs(runtime_env)
        device_str = get_device_str(engine_config.device_type)
        resource_kwargs = get_resource_kwargs(device_str=device_str, resource_used=0.01)
        worker = ray.remote(
            num_cpus=0,
            **resource_kwargs,
            scheduling_strategy=scheduling_strategy,
            runtime_env=runtime_env,
        )(RayEngineWorker).remote(model_path, engine_config, **kwargs)

        return worker

    def _collective_rpc(self, func, *args, **kwargs):
        """Collective rpc call."""
        method = getattr(self.worker, func)
        return ray.get(method.remote(*args, **kwargs))

    async def _collective_rpc_async(self, func, *args, **kwargs):
        """Collective rpc call."""
        method = getattr(self.worker, func)
        ref = method.remote(*args, **kwargs)
        try:
            return await ref
        except asyncio.CancelledError:
            # Ray cancels the local waiter, not the RPC. The worker may already have removed the stream.
            if func == 'get_stream_task_result':
                asyncio.create_task(_discard_abandoned_poll(ref))
            raise

    async def _collective_rpc_streaming_async(self, func: str, init_done: asyncio.Event, *args, **kwargs):
        """Collective rpc call."""
        # ray generator would try cache every result, which is too verbose.
        stream_task = asyncio.create_task(self._collective_rpc_async('create_stream_task', func, *args, **kwargs))
        # The startup task captured kwargs; avoid retaining tensors in this streaming wrapper.
        kwargs.pop('multimodal', None)

        def _mark_init_done(task: asyncio.Task):
            init_done.set()
            if task.cancelled():
                return
            try:
                exc = task.exception()
            except Exception:
                logger.exception(f'Ray MP stream startup task exception check failed: func={func}.')
                return
            if exc is not None:
                logger.error(f'Ray MP stream startup failed before init: func={func}.',
                             exc_info=(type(exc), exc, exc.__traceback__))

        async def _drop_remote_stream(_stream_id: int):
            try:
                await self._collective_rpc_async('drop_stream_task', _stream_id)
            except Exception:
                logger.exception(f'Ray MP abandoned stream drop failed: stream_id={_stream_id}, func={func}.')

        async def _drop_abandoned_stream(task: asyncio.Task):
            try:
                _stream_id = await task
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception(f'Ray MP stream startup task failed before abandoned drop: func={func}.')
                return

            await _drop_remote_stream(_stream_id)

        stream_task.add_done_callback(_mark_init_done)
        stream_id = None
        stopped = False
        try:
            stream_id = await asyncio.shield(stream_task)
            while not stopped:
                poll_result = await self._collective_rpc_async('get_stream_task_result', stream_id)
                stopped = poll_result.done
                for output in iter_stream_poll_outputs(poll_result, func):
                    yield output
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(f'Ray MP stream call failed: func={func}, stream_id={stream_id}.')
            raise
        finally:
            if stream_id is not None and not stopped:
                drop_task = asyncio.create_task(_drop_remote_stream(stream_id), name='RayMPEngine.drop_stream_task')
                try:
                    await asyncio.shield(drop_task)
                except asyncio.CancelledError:
                    pass
            elif stream_id is None:
                asyncio.create_task(_drop_abandoned_stream(stream_task), name='RayMPEngine.drop_stream_task')

    def close(self) -> None:
        """Close mp engine."""
        logger.info('Closing mp engine.')
        self._collective_rpc('close')
        self.ray_ctx.shutdown()

    def start_loop(self) -> None:
        """Start mp engine loop."""
