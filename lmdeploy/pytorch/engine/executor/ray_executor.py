# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import contextlib
import copy
import os
from collections import deque
from typing import Any

import ray
import ray.exceptions
import torch
from ray.util.placement_group import PlacementGroup
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.backends.selector import init_backend
from lmdeploy.pytorch.config import BackendConfig, CacheConfig, DistConfig, MiscConfig, ModelConfig, SpecDecodeConfig
from lmdeploy.pytorch.devices import DeviceContext, get_device_manager
from lmdeploy.pytorch.disagg.conn.protocol import DistServeInitRequest, DistServeKVTransferEndpointInfo
from lmdeploy.pytorch.disagg.messages import MigrationExecutionBatch
from lmdeploy.pytorch.engine.weight_update import WeightUpdateState, aggregate_weight_update_state
from lmdeploy.pytorch.kv_connector import KVConnectorOutputAggregator
from lmdeploy.pytorch.ray import WORKER_CUDA_PEERS, RayContext, get_device_str
from lmdeploy.pytorch.utils import wait_for_async_tasks
from lmdeploy.utils import get_logger, get_model, get_runai_model_uri, try_import_deeplink

from .base import ExecutorBase, _WorkerCachePlanSizes
from .base_worker import WorkerWrapperBase
from .dist_utils import find_available_port
from .ray_local_ipc import LocalIPCServer, LocalIPCWorker, is_local_ipc_supported

logger = get_logger('lmdeploy')

_DEFAULT_WORKER_RELEASE_TIMEOUT = 5.0
_KV_CONNECTOR_WORKER_RELEASE_TIMEOUT = 45.0


def _get_master_addr():
    """Get master addr."""
    addr = _envs.dist_master_addr
    if addr is not None:
        return addr
    gcs_addr = ray.get_runtime_context().gcs_address
    master_addr = gcs_addr.split(':')[0]
    return master_addr


def _get_master_port():
    """Get master port."""
    port = _envs.dist_master_port
    if port is not None:
        return port
    return find_available_port()


def _update_env_cuda_alloc_conf(env_vars: dict):
    """Update runtime env for CUDA alloc conf."""
    cuda_alloc_conf = os.getenv('PYTORCH_CUDA_ALLOC_CONF', None)
    if cuda_alloc_conf is None:
        return

    # check and update conf, skip expandable_segments
    cuda_alloc_conf = cuda_alloc_conf.split(',')
    new_cuda_alloc_conf = []
    for conf in cuda_alloc_conf:
        if 'expandable_segments' in conf:
            if 'True' in conf:
                logger.warning('"expandable_segments:True" is not supported.')
            continue
        new_cuda_alloc_conf.append(conf)
    if len(new_cuda_alloc_conf) == 0:
        new_cuda_alloc_conf = ['expandable_segments:False']
    cuda_alloc_conf = ','.join(new_cuda_alloc_conf)

    # update env_vars
    env_vars['PYTORCH_CUDA_ALLOC_CONF'] = cuda_alloc_conf


def _update_runtime_envs(runtime_env: dict, include_runai: bool = False):
    """Update runtime envs."""
    new_envs = dict(_envs.get_all_envs())
    if include_runai:
        # Ray actors need S3 settings, but credentials must stay out of Ray's job spec.
        s3_keys = {
            'AWS_ENDPOINT_URL', 'AWS_ENDPOINT_URL_S3', 'AWS_DEFAULT_REGION', 'AWS_REGION', 'AWS_PROFILE',
            'AWS_EC2_METADATA_DISABLED', 'AWS_S3_ADDRESSING_STYLE', 'AWS_CA_BUNDLE',
            'AWS_CONFIG_FILE', 'AWS_SHARED_CREDENTIALS_FILE',
            'RUNAI_STREAMER_S3_ENDPOINT', 'RUNAI_STREAMER_S3_UNSIGNED',
            'RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING', 'RUNAI_STREAMER_CONCURRENCY',
            'RUNAI_STREAMER_MEMORY_LIMIT', 'RUNAI_STREAMER_NO_BOTO3_SESSION',
            'LMDEPLOY_RUNAI_CACHE_DIR', 'NO_PROXY', 'no_proxy',
        }
        new_envs.update({key: value for key, value in os.environ.items()
                         if key in s3_keys})
    env_vars: dict = runtime_env.get('env_vars', {})
    env_vars.update(new_envs)
    _update_env_cuda_alloc_conf(env_vars)
    runtime_env['env_vars'] = env_vars
    return runtime_env


def _prepare_runai_worker_paths(model_path, specdecode_config, runai_model_uri, runai_draft_uri):
    """Resolve S3 metadata in each Ray worker's own filesystem."""
    if runai_model_uri is not None:
        cache_dir = os.path.dirname(model_path)
        model_path = get_model(runai_model_uri, download_dir=cache_dir)
    if runai_draft_uri is not None:
        specdecode_config = copy.copy(specdecode_config)
        cache_dir = os.path.dirname(specdecode_config.model)
        specdecode_config.model = get_model(runai_draft_uri, download_dir=cache_dir)
    return model_path, specdecode_config


def _update_runtime_env_nsys(runtime_env: dict):
    """Update runtime env for nsys."""
    nsight_env = {
        't': 'cuda,cudnn,cublas,nvtx',
        'o': "'worker_process_%p'",
        'stop-on-exit': 'true',
    }
    prefix_path = _envs.ray_nsys_output_prefix
    if prefix_path is not None:
        nsight_env['o'] = f'{prefix_path}%p'
    runtime_env['nsight'] = nsight_env
    return runtime_env


class RemoteLogger:
    """Remote logger."""

    def __init__(self):
        self._records = dict()
        self._next_handle = 0

    def start(self, msg: str):
        """Start remote log."""
        record = torch.profiler.record_function(msg)
        record.__enter__()
        handle = self._next_handle
        self._records[handle] = record
        self._next_handle += 1
        return handle

    def end(self, handle: int):
        """End remote log."""
        record = self._records.pop(handle, None)
        if record is not None:
            record.__exit__(None, None, None)


class RayWorkerWrapper(WorkerWrapperBase):
    """Worker wrapper."""

    def __init__(
        self,
        model_path: str,
        cache_config: CacheConfig,
        backend_config: BackendConfig,
        model_config: ModelConfig,
        dist_config: DistConfig,
        misc_config: MiscConfig,
        adapters: dict[str, str] = None,
        device_type: str = 'cuda',
        dtype: str = 'auto',
        log_level: int = 30,
        specdecode_config: SpecDecodeConfig = None,
        trust_remote_code: bool = False,
        runai_model_uri: str = None,
        runai_draft_uri: str = None,
    ):
        init_backend(device_type)
        try_import_deeplink(device_type)

        model_path, specdecode_config = _prepare_runai_worker_paths(model_path, specdecode_config,
                                                                    runai_model_uri, runai_draft_uri)

        super().__init__(
            model_path=model_path,
            cache_config=cache_config,
            backend_config=backend_config,
            model_config=model_config,
            dist_config=dist_config,
            misc_config=misc_config,
            adapters=adapters,
            device_type=device_type,
            log_level=log_level,
            specdecode_config=specdecode_config,
            trust_remote_code=trust_remote_code
        )
        self.node_ip = ray.util.get_node_ip_address()
        self._remote_logger = RemoteLogger()
        self._local_ipc: LocalIPCWorker | None = None

    def common_prefill_budget(self, local_budget: int) -> int:
        # Ray DP frontends calibrate their workers independently. All EP ranks
        # need the same scheduling, warmup, and MoE fallback boundary.
        budget = torch.tensor(local_budget, dtype=torch.int64, device='cpu')
        torch.distributed.all_reduce(budget, op=torch.distributed.ReduceOp.MIN, group=self.dist_ctx.cpu_group)
        return int(budget.item())

    def set_device(self, local_rank):
        """Set worker local rank."""
        torch.cuda.set_device(local_rank)

    def set_assigned_cuda_device(self):
        """Select Ray's assigned GPU when it does not rewrite visibility."""
        gpu_ids = ray.get_runtime_context().get_accelerator_ids().get('GPU', [])
        if len(gpu_ids) != 1:
            raise RuntimeError(f'Expected one Ray-assigned GPU per worker, got {gpu_ids}.')
        physical_device_id = str(gpu_ids[0])
        visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES')
        peer_devices = os.environ.get(WORKER_CUDA_PEERS)
        if peer_devices is not None:
            peers = peer_devices.split(',')
            if physical_device_id not in peers:
                raise RuntimeError(f'Ray-assigned GPU {physical_device_id!r} is absent from the CUDA '
                                   f'peer list {peer_devices!r} (CUDA_VISIBLE_DEVICES={visible_devices!r}).')
            if visible_devices is not None and not set(peers).issubset(visible_devices.split(',')):
                raise RuntimeError(f'CUDA peers {peer_devices!r} must all be visible to the Ray worker, '
                                   f'got CUDA_VISIBLE_DEVICES={visible_devices!r}.')
        # An already-initialized Ray job can retain the node's device order.
        # CUDA ordinals always index the actor's actual mask.
        try:
            local_rank = (visible_devices.split(',').index(physical_device_id)
                          if visible_devices is not None else int(physical_device_id))
        except ValueError as e:
            raise RuntimeError(f'Cannot bind Ray-assigned GPU {physical_device_id!r} '
                               f'with CUDA_VISIBLE_DEVICES={visible_devices!r}.') from e
        self.set_device(local_rank)
        return {
            'node_ip': self.node_ip,
            'ray_gpu_ids': [str(gpu_id) for gpu_id in gpu_ids],
            'cuda_visible_devices': visible_devices,
            'current_device': torch.cuda.current_device(),
        }

    def set_env(self, envs: dict[str, str]):
        for key, value in envs.items():
            os.environ[key] = value

    def get_node_ip(self):
        """Get worker ip."""
        return self.node_ip

    def warmup_dist(self):
        # None default CUDA_VISIBLE_DEVICES might leads to slow first time all_reduce
        # WHY?
        logger.debug('Warmup all_reduce.')
        import torch

        from lmdeploy.pytorch.distributed import all_reduce, get_dist_manager
        with get_dist_manager().context(self.dist_ctx):
            group = self.dist_ctx.tp_group.gpu_group
            tmp = torch.empty((1, ), device='cuda')
            all_reduce(tmp, group=group)

    def pack_output(self, output: dict):
        """Pack output."""
        return output.to_numpy()

    def remote_log_start(self, msg: str):
        """Remote log start."""
        return self._remote_logger.start(msg)

    def remote_log_end(self, handle: int):
        """Remote log end."""
        return self._remote_logger.end(handle)

    async def attach_local_ipc(self, sock_path: str, rank: int, token: bytes, epoch: int):
        """Attach the worker to the driver's same-node AF_UNIX data plane."""
        await self.detach_local_ipc()
        self._local_ipc = LocalIPCWorker(
            sock_path=sock_path,
            rank=rank,
            token=token,
            epoch=epoch,
            on_input=self.model_agent.set_forward_inputs,
            get_output=self.model_agent.get_output_async,
        )

    async def resume_local_ipc(self, epoch: int):
        """Resume local IPC input handling and output push after wakeup."""
        if self._local_ipc is not None:
            await self._local_ipc.resume(epoch)

    async def detach_local_ipc(self):
        """Detach and close the worker's local IPC endpoint."""
        local_ipc = self._local_ipc
        if local_ipc is not None:
            self._local_ipc = None
            await local_ipc.close()

    async def sleep(self, level: int = 1, weight_version: str | None = None):
        """Pause local IPC output push before sleep, then pause inputs after
        sleep settles."""
        local_ipc = self._local_ipc
        if local_ipc is not None:
            await local_ipc.pause_outputs()
        try:
            await super().sleep(level, weight_version=weight_version)
        except BaseException:
            state = getattr(self.model_agent, 'state', None)
            if local_ipc is not None and self._local_ipc is local_ipc and not getattr(state, 'is_sleeping', False):
                with contextlib.suppress(BaseException):
                    await local_ipc.resume(local_ipc.epoch)
            raise
        if local_ipc is not None and self._local_ipc is local_ipc:
            await local_ipc.pause()

    async def stop_async(self):
        """Close local IPC before cancelling model agent tasks."""
        await self.detach_local_ipc()
        await super().stop_async()

    def release(self):
        """Close local IPC and release model agent resources."""
        if self._local_ipc is not None:
            self._local_ipc.close_nowait()
            self._local_ipc = None
        super().release()

    def exit(self):
        """Exit actor."""
        if self._local_ipc is not None:
            self._local_ipc.close_nowait()
            self._local_ipc = None
        ray.actor.exit_actor()


class RayExecutor(ExecutorBase):
    """Ray executor."""

    @staticmethod
    def _get_worker_release_timeout(cache_config: CacheConfig | None) -> float:
        """Allow external buffer registrations to be released before killing
        workers."""
        if cache_config is not None:
            transfer_config = cache_config.kv_transfer_config
            if transfer_config is not None and transfer_config.is_kv_transfer_instance:
                return _KV_CONNECTOR_WORKER_RELEASE_TIMEOUT
        return _DEFAULT_WORKER_RELEASE_TIMEOUT

    def __init__(
        self,
        model_path: str,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        backend_config: BackendConfig,
        dist_config: DistConfig,
        misc_config: MiscConfig,
        adapters: dict[str, str] = None,
        device_type: str = 'cuda',
        dtype: str = 'auto',
        specdecode_config: SpecDecodeConfig = None,
        trust_remote_code: bool = False,
    ):
        """Initialize Executor."""
        super().__init__(
            model_path=model_path,
            model_config=model_config,
            cache_config=cache_config,
            backend_config=backend_config,
            dist_config=dist_config,
            misc_config=misc_config,
            adapters=adapters,
            device_type=device_type,
            specdecode_config=specdecode_config,
            trust_remote_code=trust_remote_code,
        )

        device_ctx = DeviceContext(device_type)
        with get_device_manager().context(device_ctx):
            self._needs_symm_mem_device_setup = False
            self._cuda_peer_devices = None
            if device_type == 'cuda':
                from lmdeploy.pytorch.backends.cuda.comm.policy import requires_cuda_peer_visibility

                self._needs_symm_mem_device_setup = requires_cuda_peer_visibility(
                    dist_config, backend_config.moe_backend, model_config=self.model_config)
                if self._needs_symm_mem_device_setup:
                    self._cuda_peer_devices = os.environ.get(_envs.CUDA_PEER_DEVICES_ENV)
            logger.info('Init ray cluster.')
            attn_tp = dist_config.attn_tp
            self.ray_ctx = RayContext(attn_tp, dp=dist_config.dp, device_type=device_type)
            placement_group = self.ray_ctx.get_placement_group()
            self.placement_group = placement_group

            if self.dp == 1:
                self.master_addr = _get_master_addr()
                self.master_port = _get_master_port()
            else:
                self.master_addr = _envs.dp_master_addr
                self.master_port = _envs.dp_master_port
                if self.master_addr is None or self.master_port is None:
                    raise RuntimeError('DP > 1 requires "LMDEPLOY_DP_MASTER_ADDR" and "LMDEPLOY_DP_MASTER_PORT".')

            # create workerwrapper actors
            worker_kwargs = dict(
                model_path=model_path,
                runai_model_uri=get_runai_model_uri(model_path),
                runai_draft_uri=(get_runai_model_uri(specdecode_config.model)
                                 if specdecode_config is not None and specdecode_config.model else None),
                cache_config=cache_config,
                model_config=model_config,
                backend_config=backend_config,
                dist_config=dist_config,
                misc_config=misc_config,
                adapters=adapters,
                device_type=device_type,
                dtype=dtype,
                log_level=logger.level,
                specdecode_config=specdecode_config,
                trust_remote_code=trust_remote_code
            )

            logger.info('Init ray workers.')
            self.workers = self._init_workers_ray(placement_group, worker_kwargs)
            self.dag = None
            self._prev_inputs = None
            self._prev_out = None
            self.may_partially_submit = False
            self._local_ipc: LocalIPCServer | None = None
            self._prefetch_task: asyncio.Task = None
            self.remote_outs: asyncio.Queue = None
            # Forwards and outputs are consumed in FIFO order. Remember which
            # queued steps need all TP outputs instead of only the TP leader's.
            self._output_steps: deque[tuple[bool, int | None]] = deque()
            # Rank-local connector completions may arrive on different steps.
            # Keep partial reports here until every worker has reported an ID.
            self._kv_output_aggregator = KVConnectorOutputAggregator(len(self.workers))

            logger.info('Init distributed environment by device.')
            self.rank_offset = dist_config.dp_rank * attn_tp
            self._init_distributed_environment_by_device(device_type)

            logger.info('Init distributed process group.')
            ray.get([
                worker.init_process_group.remote(rank + self.rank_offset, self.master_addr, self.master_port)
                for rank, worker in enumerate(self.workers)
            ])

            if self.dist_config.world_size > 1:
                logger.info('Warming up distribute environment, this might take long time, please waiting...')
                ray.get([worker.warmup_dist.remote() for worker in self.workers])

    def init(self):
        """Initialize workers and abort all of them if initialization fails."""
        try:
            super().init()
        except BaseException:
            for worker in self.workers:
                with contextlib.suppress(Exception):
                    ray.kill(worker)
            with contextlib.suppress(Exception):
                self._close_local_ipc()
                self.ray_ctx.shutdown()
            raise

    def collective_rpc(self,
                       method: str,
                       args: tuple[Any] = None,
                       kwargs: dict[str, Any] = None,
                       timeout: float = None):
        """Collective rpc."""
        if args is None:
            args = list()
        if kwargs is None:
            kwargs = dict()
        return ray.get([getattr(worker, method).remote(*args, **kwargs) for worker in self.workers], timeout=timeout)

    async def collective_rpc_async(self,
                                   method: str,
                                   args: tuple[Any] = None,
                                   kwargs: dict[str, Any] = None):
        """Collective async rpc."""
        if args is None:
            args = list()
        if kwargs is None:
            kwargs = dict()
        tasks = [getattr(worker, method).remote(*args, **kwargs) for worker in self.workers]
        return await asyncio.gather(*tasks)

    def build_model(self):
        """Build model."""
        self.collective_rpc('build_model')

    def gather_free_mem(self):
        """Gather available memory."""
        return self.collective_rpc('get_free_mem')

    def set_cache_config(self, cache_config: CacheConfig, spec_cache_config: CacheConfig = None):
        """Set all cache config."""
        if self.backend_config.moe_backend == 'deepgemm_mega_moe':
            budget = self.collective_rpc('common_prefill_budget', (cache_config.max_prefill_token_num,))[0]
            cache_config.max_prefill_token_num = budget
            if spec_cache_config is not None:
                spec_cache_config.max_prefill_token_num = budget
        self.collective_rpc('set_cache_config', (cache_config, spec_cache_config))

    def set_model_config(self, model_config: ModelConfig, spec_model_config: ModelConfig = None):
        """Set all model config."""
        self.collective_rpc('set_model_config', (model_config, spec_model_config))

    def _prepare_worker_cache_plans(self, cache_config: CacheConfig,
                                    spec_cache_config: CacheConfig | None = None) -> list[_WorkerCachePlanSizes]:
        """Prepare and size rank-local cache plans on every worker."""
        worker_sizes = self.collective_rpc('build_cache_plans', (cache_config, spec_cache_config))
        return [_WorkerCachePlanSizes(*sizes) for sizes in worker_sizes]

    def build_graph_runner(self):
        """Build graph runner."""
        self.collective_rpc('build_graph_runner')

    def build_cache_engine(self):
        """Build cache engine."""
        self.collective_rpc('build_cache_engine')

    def update_params(self, request: Any):
        """Update params."""
        self.collective_rpc('update_params', (request, ))

    def get_weight_update_state(self) -> WeightUpdateState:
        """Return dirty state, committed epoch and outstanding transaction
        owner."""
        return aggregate_weight_update_state(self.collective_rpc('get_weight_update_state'))

    def has_dirty_weight_update(self) -> bool:
        """Whether any worker may have uncommitted in-place writes."""
        return any(self.collective_rpc('has_dirty_weight_update'))

    def get_checkpoint_engine_status(self):
        """Get checkpoint-engine readiness from all workers."""
        return self.collective_rpc('get_checkpoint_engine_status')

    def update_weights_from_ipc(self, request: Any, reject_reason: str | None = None):
        """Receive weights through checkpoint-engine CUDA IPC."""
        results = self.collective_rpc('update_weights_from_ipc', (request, reject_reason))
        return self._reduce_worker_status(results, 'update_weights_from_ipc')

    def _reduce_worker_status(self, results: list[tuple[bool, str]], op_name: str) -> tuple[bool, str]:
        """Reduce worker status results."""
        from ..weight_update import reduce_worker_status
        return reduce_worker_status(results, op_name)

    def init_weights_update_group(self, request: Any):
        """Init disaggregated weights-update process group."""
        results = self.collective_rpc('init_weights_update_group', (request, ))
        return self._reduce_worker_status(results, 'init_weights_update_group')

    def update_weights_from_distributed(self, request: Any, reject_reason: str | None = None):
        """Receive weights through the disaggregated process group."""
        results = self.collective_rpc('update_weights_from_distributed', (request, reject_reason))
        return self._reduce_worker_status(results, 'update_weights_from_distributed')

    def destroy_weights_update_group(self, request: Any):
        """Tear down a previously initialized weights-update process group."""
        results = self.collective_rpc('destroy_weights_update_group', (request, ))
        return self._reduce_worker_status(results, 'destroy_weights_update_group')

    def warmup(self):
        """Build cache engine."""
        self.collective_rpc('warmup')

    async def can_reuse_weight_version(self, weight_version: str) -> bool:
        """Allow reuse only if every worker confirms the requested version."""
        votes = await self.collective_rpc_async('can_reuse_weight_version', (weight_version, ))
        return bool(votes) and all(votes)

    async def sleep(self, level: int = 1, weight_version: str | None = None):
        """Sleep."""
        if getattr(self, '_prev_out', None) is not None:
            await asyncio.gather(*self._prev_out, return_exceptions=True)
            self._prev_out = None
            self._prev_inputs = None
        args = (level, ) if weight_version is None else (level, weight_version)
        await self.collective_rpc_async('sleep', args)
        # Workers pause their IPC push loops and drain their queues while
        # sleeping. Advance the epoch only after sleep succeeds so a failed RPC
        # cannot desynchronize driver and worker epochs, and drop any stale
        # frames already buffered on the driver socket.
        self._output_steps.clear()
        self._prev_out = None
        self._prev_inputs = None
        self._kv_output_aggregator.clear()
        local_ipc = getattr(self, '_local_ipc', None)
        if local_ipc is not None:
            local_ipc.bump_epoch()

    def wakeup(self, tags: list[str] | None = None):
        """Wakeup."""
        if tags is None or 'kv_cache' in tags:
            self.update_configs()
        capacities = self.collective_rpc('wakeup', (tags, ))
        if (tags is None or 'kv_cache' in tags) and getattr(self.cache_config, 'bounded_swa', False):
            expected = self.cache_config.hot_swa_pool_slots if self.cache_config.hot_swa_enabled else 0
            if any(slots != expected for slots in capacities):
                raise RuntimeError(f'Hot SWA wakeup capacity mismatch: driver={expected}, workers={capacities}')
        local_ipc = getattr(self, '_local_ipc', None)
        if local_ipc is not None and (tags is None or 'kv_cache' in tags):
            self.collective_rpc('resume_local_ipc', (local_ipc.epoch, ))

    def get_input_processor(self):
        """Build cache engine."""
        return ray.get(self.workers[0].get_input_processor.remote())

    def _prefetch_task_callback(self, task: asyncio.Task):
        try:
            task.result()
        except asyncio.CancelledError:
            logger.debug(f'{task.get_name()} cancelled.')
        except KeyboardInterrupt:
            logger.debug(f'{task.get_name()} KeyboardInterrupt.')
        except BaseException:
            logger.debug(f'{task.get_name()} task failed.')

    def _try_start_local_ipc(self):
        """Attach a same-node AF_UNIX data plane when all workers share the
        driver host."""
        self._close_local_ipc()
        if not _envs.ray_local_ipc or not is_local_ipc_supported() or not self.workers:
            return
        try:
            driver_ip = ray.util.get_node_ip_address()
            worker_ips = ray.get([worker.get_node_ip.remote() for worker in self.workers], timeout=10.0)
        except Exception as exc:
            logger.debug('Skipping Ray local IPC (could not query node IPs): %s', exc)
            return
        if any(ip != driver_ip for ip in worker_ips):
            logger.info('Ray workers span multiple nodes; keeping Ray RPC data plane.')
            return
        server = LocalIPCServer(len(self.workers))
        try:
            sock_path, token = server.prepare_listen()
            server.accept_all(
                token,
                lambda: ray.get([
                    worker.attach_local_ipc.remote(sock_path, rank, token, server.epoch)
                    for rank, worker in enumerate(self.workers)
                ], timeout=10.0),
            )
        except Exception as exc:
            logger.warning('Failed to establish Ray local IPC (%s); falling back to Ray RPC.', exc)
            server.close()
            with contextlib.suppress(Exception):
                ray.get([worker.detach_local_ipc.remote() for worker in self.workers], timeout=5.0)
            return
        self._local_ipc = server
        logger.info('Enabled RayExecutor local AF_UNIX IPC for %d local worker(s).', len(self.workers))

    def _close_local_ipc(self):
        """Close the driver-side local IPC server if active."""
        local_ipc = getattr(self, '_local_ipc', None)
        if local_ipc is not None:
            self._local_ipc = None
            local_ipc.close()

    def start(self, forward_event: asyncio.Event):
        """Start engine loop."""
        self.forward_event = forward_event
        self.collective_rpc('start')
        self._try_start_local_ipc()

        self.remote_outs = asyncio.Queue()
        if getattr(self, '_local_ipc', None) is None:
            logger.info('Starting async task RayPrefetchOutput loop.')

    async def wait_tasks(self):
        """Wait tasks."""
        dp_rank = self.dist_config.dp_rank
        tasks_to_cancel = set()
        event_loop = asyncio.get_event_loop()

        async def _wait_single_worker(worker):
            try:
                task = worker.wait_tasks.remote()
                tasks_to_cancel.add(task)
                await task
            except ray.exceptions.ActorDiedError:
                # It is safe to ignore wait tasks on died actor
                logger.info('RayExecutor worker has been killed before finish wait_tasks.')

        tasks = [
            event_loop.create_task(_wait_single_worker(worker), name=f'WorkerWaitTasks_{idx}')
            for idx, worker in enumerate(self.workers)
        ]
        if self._prefetch_task is not None:
            tasks.append(self._prefetch_task)
        try:
            await wait_for_async_tasks(tasks)
        except asyncio.CancelledError:
            logger.info(f'RayExecutor DP[{dp_rank}] wait_tasks cancelled.')
            raise
        except BaseException:
            logger.error(f'RayExecutor DP[{dp_rank}] wait_tasks failed.')
            raise
        finally:
            logger.debug(f'RayExecutor DP[{dp_rank}] wait_tasks cleanup.')
            for task in tasks_to_cancel:
                try:
                    ray.cancel(task)
                except ray.exceptions.ActorDiedError:
                    logger.debug('RayExecutor worker has been killed before finish cancel task.')
                except Exception as e:
                    logger.error(f'RayExecutor DP[{dp_rank}] Cancel wait_tasks failed: {e}')

    def stop(self):
        """Stop engine loop."""
        # TODO: For dp > 1 we currently rely on external teardown (e.g. Ray actor
        # destruction) instead of explicitly stopping worker loops here. Implementing
        # coordinated shutdown across multiple dp ranks is non-trivial, especially
        # when some ranks may have already failed. The explicit stop_async RPC is
        # therefore only issued when dp == 1.
        local_ipc = getattr(self, '_local_ipc', None)
        if local_ipc is not None:
            local_ipc.mark_closing()
        if self.dp == 1:
            try:
                # add timeout might disable dump profile
                # hope this will not lead to hanging
                self.collective_rpc('stop_async')
            except ray.exceptions.ActorDiedError:
                logger.info('RayExecutor worker has been killed before finish stop_async.')
            logger.debug('RayExecutor workers stopped.')
        self._close_local_ipc()
        if self._prefetch_task is not None:
            self._prefetch_task.cancel()

    async def drain_for_shutdown(self):
        # A timeout/dead rank is not a drain proof. The caller must retain leases.
        await asyncio.wait_for(self.collective_rpc_async('drain_for_shutdown'),
                               timeout=self._get_worker_release_timeout(self.cache_config))

    def release(self):
        """release."""
        if _envs.ray_timeline_enable:
            ray.timeline(_envs.ray_timeline_output_path)

        local_ipc = getattr(self, '_local_ipc', None)
        if local_ipc is not None:
            local_ipc.mark_closing()
        if self.dp == 1:
            release_timeout = self._get_worker_release_timeout(self.cache_config)
            try:
                self.collective_rpc('release', timeout=release_timeout)
                logger.debug('RayExecutor workers released.')
            except ray.exceptions.ActorDiedError:
                logger.info('RayExecutor worker has been killed before finish release.')
                [ray.kill(worker) for worker in self.workers]
            except ray.exceptions.GetTimeoutError:
                logger.info('Ray release timeout after %.1f seconds, killing workers.', release_timeout)
                [ray.kill(worker) for worker in self.workers]
        else:
            transfer_config = self.cache_config.kv_transfer_config
            if transfer_config is not None and transfer_config.is_kv_transfer_instance:
                release_timeout = self._get_worker_release_timeout(self.cache_config)
                try:
                    self.collective_rpc('shutdown_kv_connector', timeout=release_timeout)
                    logger.debug('RayExecutor DP worker connectors shut down.')
                except ray.exceptions.ActorDiedError:
                    logger.info('RayExecutor worker died before connector shutdown finished.')
                except ray.exceptions.GetTimeoutError:
                    logger.info(
                        'Ray connector shutdown timeout after %.1f seconds, killing workers.',
                        release_timeout,
                    )
            [ray.kill(worker) for worker in self.workers]

        self._close_local_ipc()
        self.ray_ctx.shutdown()

    def terminate(self):
        """Destroy workers whose native PD completion could not be
        established."""
        for worker in self.workers:
            ray.kill(worker, no_restart=True)
        self._close_local_ipc()
        self.ray_ctx.shutdown()

    def _compile_dag(self):
        """Compile dag."""
        from ray.dag.input_node import InputNode
        from ray.dag.output_node import MultiOutputNode
        with InputNode() as input_data:
            outputs = [worker.forward_async.bind(input_data) for worker in self.workers]
            output = MultiOutputNode(outputs)

        return output

    async def forward_async(self, inputs):
        """Start forward."""
        # Failure while joining N-1 proves N was never submitted.
        self.may_partially_submit = False
        local_ipc = getattr(self, '_local_ipc', None)
        if local_ipc is not None:
            self.may_partially_submit = True
            local_ipc.send_all(inputs)
        else:
            if self.dag is None:
                self.dag = self._compile_dag()
                self._prev_inputs = None
                self._prev_out = None

            if self._prev_out is not None:
                try:
                    # Await (instead of blocking ray.get) so the engine event loop is yielded while the
                    # previous forward runs. Blocking here stalls the whole loop, starving co-located
                    # async tasks such as the health probe.
                    await asyncio.gather(*self._prev_out)
                except (SystemExit, ray.exceptions.RayActorError):
                    logger.error('Ray worker exited.')
                    raise
                finally:
                    # free ray.put inputs
                    try:
                        ray.internal.free(self._prev_inputs, local_only=False)
                    except Exception as e:
                        logger.warning(f'Free input ref failed: {e}')

            self._prev_inputs = ray.put(inputs)
            # non-compiled dag would add input object ref, and the ref can not be released in python
            self.may_partially_submit = True
            self._prev_out = [
                worker.forward_async.remote(self._prev_inputs) for worker in self.workers
            ]
        cache_inputs = inputs.get('cache_inputs')
        access_id = cache_inputs.ssm_state_access_id if cache_inputs is not None else None
        collect_ranks = (inputs.get('kv_connector_metadata') is not None
                         or (cache_inputs is not None and (cache_inputs.pd_export
                                                           or cache_inputs.pd_forward_id is not None)))
        self._output_steps.append((collect_ranks, access_id))
        if (getattr(self, '_local_ipc', None) is None and self._prev_out is not None
                and cache_inputs is not None
                and (cache_inputs.hot_swa_commit_plan or cache_inputs.hot_swa_flush_plan
                     or cache_inputs.hot_swa_restore_plan)):
            # Keep the normal one-batch overlap. The driver also joins this
            # receipt when consuming the last output with no next dispatch.
            receipt = asyncio.gather(*self._prev_out)
            self._prev_out = [receipt]
            return receipt

    async def get_output_async(self):
        """Get output async."""
        local_ipc = getattr(self, '_local_ipc', None)
        connector_step, access_id = self._output_steps.popleft()
        if not connector_step and access_id is None:
            if local_ipc is not None:
                ret = await local_ipc.get(0)
            else:
                ret = (await self.workers[0].get_outputs.remote()).to_tensor()
            if ret.ssm_state_access_id is not None:
                raise RuntimeError('Unexpected compact completion on a legacy worker step.')
            return ret

        if local_ipc is not None:
            outputs = list(await asyncio.gather(*[local_ipc.get(rank) for rank in range(len(self.workers))]))
        else:
            outputs = await asyncio.gather(*[
                worker.get_outputs.remote()
                for worker in self.workers
            ])
            outputs = [output.to_tensor() for output in outputs]
        if any(output.ssm_state_access_id != access_id for output in outputs):
            raise RuntimeError('Compact access completion identity mismatch across workers.')
        # Each worker get_outputs has crossed its own CUDA event. Return the
        # owner identity only after every shard completes; dispatch RPCs and
        # leader-only D2H do not establish this condition.
        output = outputs[0]
        if any(rank.pd_forward_id != output.pd_forward_id for rank in outputs):
            raise RuntimeError('PD forward completion identity mismatch across workers.')
        if output.pd_state_ids is not None:
            output.pd_state_ids = torch.cat([rank.pd_state_ids for rank in outputs], dim=0)
        if connector_step:
            output.kv_connector_output = self._kv_output_aggregator.aggregate([
                rank_output.kv_connector_output for rank_output in outputs
            ])
        return output

    @contextlib.contextmanager
    def remote_log(self, msg: str):
        """Send log for debugging.

        Do not use it in production.
        """
        handle_ref = self.workers[0].remote_log_start.remote(msg)
        yield
        handle = ray.get(handle_ref)
        ray.get(self.workers[0].remote_log_end.remote(handle))

    def _sort_workers(self, driver_ip: str, workers: list[RayWorkerWrapper]):
        """Sort workers."""
        # External bundle handling is only applicable when lmdeploy does NOT own
        # the placement group. If lmdeploy owns the PG, we should continue to
        # sort workers even if external bundle indices are specified.
        if (not _envs.ray_external_pg_bundles) or self.ray_ctx.owned_pg:
            return self._sort_workers_by_driver_then_worker_ip(driver_ip, workers)
        else:
            # do not sort when external bundle indices are specified and the
            # placement group is externally managed
            return workers

    def _sort_workers_by_driver_then_worker_ip(self, driver_ip: str, workers: list[RayWorkerWrapper]):
        """Sort workers by ip."""
        worker_ips = ray.get([worker.get_node_ip.remote() for worker in workers])

        ip_counts: dict[str, int] = {}
        for ip in worker_ips:
            ip_counts[ip] = ip_counts.get(ip, 0) + 1

        worker_ip_map = list(zip(workers, worker_ips))

        def sort_by_driver_then_worker_ip(item):
            """Sort the workers based on 3 properties:

            1. If the worker is on the same node as the driver (vllm engine),
                it should be placed first.
            2. Then, if the worker is on a node with fewer workers, it should
                be placed first.
            3. Finally, if the work is on a node with smaller IP address, it
                should be placed first.
            """
            ip = item[1]
            return (0 if ip == driver_ip else 1, ip_counts[ip], ip)

        # After sorting, the workers on the same node will be
        # close to each other, and the workers on the driver
        # node will be placed first.
        sorted_worker_ip_map = sorted(worker_ip_map, key=sort_by_driver_then_worker_ip)
        workers = [item[0] for item in sorted_worker_ip_map]
        return workers

    def _sort_workers_by_ip(self, ips, workers: list[RayWorkerWrapper]):
        worker_ips = ray.get([worker.get_node_ip.remote() for worker in workers])

        if len(ips) != len(workers):
            raise ValueError(f'The length of the ips list does not match the workers, '
                             f'ips length: {len(ips)}, workers length: {len(workers)}')

        # Check if all elements in ips are present in worker_ips and vice versa (ignoring order)
        if set(ips) != set(worker_ips):
            raise ValueError(f'The IP addresses in the ips list do not match the worker IPs. '
                             f'ips: {ips}, worker_ips: {worker_ips}')

        worker_ip_map = list(zip(workers, worker_ips))
        ip_priority = {ip: idx for idx, ip in enumerate(ips)}

        def get_priority(ip):
            return ip_priority.get(ip)

        sorted_worker_ip_map = sorted(worker_ip_map, key=lambda x: get_priority(x[1]))
        sorted_workers = [item[0] for item in sorted_worker_ip_map]
        return sorted_workers

    def _init_workers_ray(self, placement_group: PlacementGroup, worker_kwargs: dict):
        """Init worker ray."""
        include_runai = bool(worker_kwargs.get('runai_model_uri') or worker_kwargs.get('runai_draft_uri'))
        device_str = get_device_str()
        bundle_indices = []
        if not _envs.ray_external_pg_bundles:
            for bundle_id, bundle in enumerate(placement_group.bundle_specs):
                if bundle.get(device_str, 0):
                    bundle_indices.append(bundle_id)
        else:
            # use external specified bundle indices，keep the order as well
            bundle_indices = _envs.ray_external_pg_bundles.copy()
            # validate external bundle indices
            num_bundles = len(placement_group.bundle_specs)
            for bundle_id in bundle_indices:
                if bundle_id < 0 or bundle_id >= num_bundles:
                    raise ValueError(f'External bundle index {bundle_id} is out of range. '
                                     f'Placement group has {num_bundles} bundles (valid indices: 0-{num_bundles - 1}).')
                bundle = placement_group.bundle_specs[bundle_id]
                if not bundle.get(device_str, 0):
                    raise ValueError(
                        f'External bundle index {bundle_id} does not have required resource: {device_str}. '
                        f'Available resources in this bundle: {dict(bundle)}')
        attn_tp = self.dist_config.attn_tp
        if len(bundle_indices) < attn_tp:
            raise ValueError(f'Not enough bundle indices for attention tensor parallelism. '
                             f'Required: {attn_tp}, Provided: {len(bundle_indices)} '
                             f'(bundle_indices: {bundle_indices}).')
        bundle_indices = bundle_indices[:attn_tp]

        workers = list()
        for _, bundle_id in enumerate(bundle_indices):
            scheduling_strategy = PlacementGroupSchedulingStrategy(
                placement_group=placement_group,
                placement_group_capture_child_tasks=True,
                placement_group_bundle_index=bundle_id,
            )

            if device_str == 'GPU':
                runtime_env = dict()
                runtime_env = _update_runtime_envs(runtime_env, include_runai=include_runai)
                if self._needs_symm_mem_device_setup or worker_kwargs.get('device_type') == 'maca':
                    # Symmetric-memory IPC and MetaX MACA keep peer GPUs visible
                    # and bind each actor to its Ray-assigned GPU below.
                    runtime_env['env_vars']['RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES'] = '1'
                if self._cuda_peer_devices is not None:
                    runtime_env['env_vars'][WORKER_CUDA_PEERS] = self._cuda_peer_devices
                if _envs.ray_nsys_enable:
                    runtime_env = _update_runtime_env_nsys(runtime_env)
                worker = ray.remote(
                    num_cpus=0,
                    num_gpus=0.01,
                    scheduling_strategy=scheduling_strategy,
                    runtime_env=runtime_env,
                )(RayWorkerWrapper).remote(**worker_kwargs)
            else:
                runtime_env = dict()
                runtime_env = _update_runtime_envs(runtime_env, include_runai=include_runai)
                worker = ray.remote(
                    num_cpus=0,
                    num_gpus=0,
                    resources={device_str: 0.01},
                    scheduling_strategy=scheduling_strategy,
                    runtime_env=runtime_env,
                )(RayWorkerWrapper).remote(**worker_kwargs)
            workers.append(worker)
        return workers

    def _init_distributed_environment_by_device(self, device_str: str):
        """Init distributed environment."""
        driver_ip = _get_master_addr()
        if device_str == 'cuda':
            self.workers = self._sort_workers(driver_ip, self.workers)
            if self._needs_symm_mem_device_setup:
                # Ray did not narrow CUDA visibility, so select each actor's
                # placement-group assignment before distributed initialization.
                bindings = ray.get([
                    worker.set_assigned_cuda_device.remote()
                    for worker in self.workers
                ])
                device_keys = {
                    (binding['node_ip'], binding['current_device'])
                    for binding in bindings
                }
                if len(device_keys) != len(bindings):
                    raise RuntimeError('Ray symmetric-memory workers must bind unique CUDA '
                                       f'devices on each node, got: {bindings}')

        elif device_str == 'ascend':
            self._init_ascend_distributed_environment(driver_ip)
        elif device_str == 'maca':
            self.workers = self._sort_workers(driver_ip, self.workers)
            bindings = ray.get([
                worker.set_assigned_cuda_device.remote()
                for worker in self.workers
            ])
            device_keys = {
                (binding['node_ip'], binding['current_device'])
                for binding in bindings
            }
            if len(device_keys) != len(bindings):
                raise RuntimeError('Ray MACA workers must bind unique GPU '
                                   f'devices on each node, got: {bindings}')
        elif device_str == 'camb':
            self.workers = self._sort_workers(driver_ip, self.workers)
            ray.get([worker.set_device.remote(idx) for idx, worker in enumerate(self.workers)])
        else:
            raise ValueError(f'Unsupported device type: {device_str}')

    def _init_ascend_distributed_environment(self, driver_ip):
        """Init ascend distributed environment."""
        from collections import defaultdict

        set_rt_visable_devices_by_ray = _envs.ascend_set_rt_visable_devices_by_ray
        self.workers = self._sort_workers(driver_ip, self.workers)

        if set_rt_visable_devices_by_ray:
            # Ray populated ASCEND_RT_VISIBLE_DEVICES per actor; no set_device.
            return

        worker_ips = ray.get([w.get_node_ip.remote() for w in self.workers])
        is_multi_node_pg = len(set(worker_ips)) > 1

        if is_multi_node_pg:
            # Cross-node TP: each worker uses its index within its own node.
            local_indices: list[int] = []
            counts: dict[str, int] = defaultdict(int)
            for ip in worker_ips:
                local_indices.append(counts[ip])
                counts[ip] += 1
            ray.get([w.set_device.remote(local_indices[idx]) for idx, w in enumerate(self.workers)])
            return

        # Single-node PG below.
        if 'ASCEND_RT_VISIBLE_DEVICES' in os.environ:
            ray.get([w.set_device.remote(idx + self.rank_offset) for idx, w in enumerate(self.workers)])
        else:
            local_npu_count = torch.npu.device_count()
            if local_npu_count <= 0:
                raise RuntimeError(
                    'torch.npu.device_count() returned a non-positive value; '
                    'cannot derive local NPU offset. Please set '
                    'ASCEND_RT_VISIBLE_DEVICES explicitly.')
            local_offset = self.rank_offset % local_npu_count
            ray.get([w.set_device.remote(idx + local_offset) for idx, w in enumerate(self.workers)])

    """ PD Disaggregation API Begin """

    def p2p_initialize(self, init_request: DistServeInitRequest):
        return self.collective_rpc('p2p_initialize', (init_request, ))

    def p2p_connect(self, remote_engine_id: str, conn_request: list[DistServeKVTransferEndpointInfo]):
        """Rdma connect."""
        return self.collective_rpc('p2p_connect', (
            remote_engine_id,
            conn_request,
        ))

    async def migrate(self, batch: MigrationExecutionBatch):
        from lmdeploy.pytorch.disagg.runtime import aggregate_transfer_results
        jobs = [worker.migrate.remote(batch) for worker in self.workers]
        results = await asyncio.gather(*jobs, return_exceptions=True)
        if batch.receives:
            return aggregate_transfer_results(results, [r.handoff.transfer_id for r in batch.receives])
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return results

    """ PD Disaggregation API Begin """
