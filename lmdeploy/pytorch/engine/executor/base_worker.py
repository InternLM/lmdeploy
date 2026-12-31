# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import gc
from typing import Any

import torch

from lmdeploy.pytorch.backends.selector import get_backend
from lmdeploy.pytorch.config import BackendConfig, CacheConfig, DistConfig, MiscConfig, ModelConfig, SpecDecodeConfig
from lmdeploy.pytorch.devices import DeviceContext
from lmdeploy.pytorch.disagg.conn.protocol import DistServeInitRequest, DistServeKVTransferEndpointInfo
from lmdeploy.pytorch.disagg.messages import MigrationExecutionBatch
from lmdeploy.pytorch.distributed import DistContext
from lmdeploy.pytorch.engine.model_agent import build_model_agent
from lmdeploy.utils import get_logger

from .dist_utils import init_process_group, setup_master_addr

logger = get_logger('lmdeploy')


class WorkerWrapperBase:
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
        log_level: int = 30,
        specdecode_config: SpecDecodeConfig = None,
        trust_remote_code: bool = False
    ):
        self.model_path = model_path
        self.model_config = model_config
        self.cache_config = cache_config
        self.backend_config = backend_config
        self.dist_config = dist_config
        self.misc_config = misc_config
        self.adapters = adapters
        self.device_type = device_type
        self.log_level = log_level
        self.dp = dist_config.dp
        self.tp = dist_config.tp
        self.world_size = dist_config.world_size
        self.device_type = device_type
        self.specdecode_config = specdecode_config
        self.trust_remote_code = trust_remote_code
        logger.setLevel(log_level)
        self.out_que: asyncio.Queue = None

        # frequently gc would cause latency spike
        # default threshold (700, 10, 10)
        gc.set_threshold(10000, 100, 100)

    def init_process_group(self, rank: int, master_addr: str = None, master_port: str = None):
        """Initialize process group."""
        self.rank = rank
        if self.world_size > 1:
            if master_addr is not None and master_port is not None:
                setup_master_addr(master_addr, master_port)

            init_process_group(rank, self.world_size)

        backend = get_backend(self.device_type)
        ep_device = None
        if self.device_type == 'cuda' and self.dist_config.ep > 1:
            from lmdeploy.pytorch.backends.cuda.comm.policy import requires_ep_device_binding

            if requires_ep_device_binding(
                self.dist_config,
                self.backend_config.moe_backend,
                model_config=getattr(self, 'model_config', None),
            ):
                # MegaMoE calls an EP barrier without a device before DeepEP
                # exchanges tensors. Ray's local CUDA index can differ from rank.
                ep_device = torch.device('cuda', torch.cuda.current_device())
                logger.info('Binding the MegaMoE EP group for rank %d to %s.', rank, ep_device)
        self.dist_ctx = DistContext.build(
            rank=self.rank,
            dist_config=self.dist_config,
            ccl_backend=backend.ccl_backend(),
            communicator_builder=backend.build_communicator,
            ep_device=ep_device,
        )

    def pack_output(self, output: dict):
        """Pack output."""
        return output

    async def get_outputs(self):
        """Get outputs."""
        return await self.get_output_async()

    def build_model(self):
        """Build model."""
        self.device_ctx = DeviceContext(device_type=self.device_type)

        self.model_agent = build_model_agent(
            model_path=self.model_path,
            model_config=self.model_config,
            cache_config=self.cache_config,
            backend_config=self.backend_config,
            misc_config=self.misc_config,
            device_ctx=self.device_ctx,
            dist_ctx=self.dist_ctx,
            adapters=self.adapters,
            specdecode_config=self.specdecode_config,
            trust_remote_code=self.trust_remote_code
        )
        self.model_agent.build_model()

    def get_free_mem(self):
        """Gather free mem."""
        return self.model_agent.get_free_mem()

    def set_cache_config(self, cache_config: CacheConfig, spec_cache_config: CacheConfig = None):
        """Set all cache config."""
        self.model_agent.set_cache_config(cache_config, spec_cache_config)

    def set_model_config(self, model_config: ModelConfig, spec_model_config: ModelConfig = None):
        """Set all model config."""
        self.model_agent.set_model_config(model_config, spec_model_config)

    def build_cache_plans(self, cache_config: CacheConfig,
                          spec_cache_config: CacheConfig | None = None) -> tuple[int, int, int]:
        """Build this worker's model-local cache plans."""
        return self.model_agent.build_cache_plans(cache_config, spec_cache_config)

    def build_graph_runner(self):
        """Build graph runner."""
        self.model_agent.build_graph_runner()

    def build_cache_engine(self):
        """Build cache engine."""
        self.model_agent.build_cache_engine()

    def update_params(self, request: Any):
        """Update params."""
        from ..weight_update import WeightUpdateRejected
        try:
            self.model_agent.update_params(request)
        except Exception as exc:
            if (getattr(self.model_agent, '_weight_update_mutated', True)
                    or not getattr(self.model_agent, '_weight_update_store_untouched', True)):
                raise
            return WeightUpdateRejected(False, str(exc))

    def get_checkpoint_engine_status(self):
        """Get local checkpoint-engine readiness."""
        return self.model_agent.get_checkpoint_engine_status()

    def update_weights_from_ipc(self, request: Any, reject_reason: str | None = None):
        """Receive weights through checkpoint-engine CUDA IPC."""
        return self.model_agent.update_weights_from_ipc(request, reject_reason)

    def init_weights_update_group(self, request: Any):
        """Init disaggregated weights-update process group."""
        return self.model_agent.init_weights_update_group(request)

    def update_weights_from_distributed(self, request: Any, reject_reason: str | None = None):
        """Receive weights through the disaggregated process group."""
        return self.model_agent.update_weights_from_distributed(request, reject_reason)

    def destroy_weights_update_group(self, request: Any):
        """Tear down a previously initialized weights-update process group."""
        return self.model_agent.destroy_weights_update_group(request)

    def warmup(self):
        """warmup."""
        self.model_agent.warmup()

    def can_reuse_weight_version(self, weight_version: str) -> bool:
        """Check the committed Store version on this worker."""
        return self.model_agent.can_reuse_weight_version(weight_version)

    async def sleep(self, level: int = 1, weight_version: str | None = None):
        """Sleep."""
        if weight_version is None:
            await self.model_agent.sleep(level)
        else:
            await self.model_agent.sleep(level, weight_version=weight_version)

    def wakeup(self, tags: list[str] | None = None):
        """Wakeup."""
        self.model_agent.wakeup(tags)
        if tags is None or 'kv_cache' in tags:
            hot = getattr(getattr(self.model_agent, 'state_cache_engine', None), 'hot_swa', None)
            return hot.pool_slots if hot is not None else 0

    def get_input_processor(self):
        """Build cache engine."""
        return self.model_agent.get_input_processor()

    def start(self):
        """Start engine loop."""
        self.model_agent.start()
        self.out_que = asyncio.Queue()

    async def wait_tasks(self):
        """Wait tasks."""
        try:
            await self.model_agent.wait_tasks()
        except asyncio.CancelledError:
            logger.debug('WorkerWrapper wait_tasks cancelled.')
            raise
        except BaseException:
            # we want to keep logs in both ray logs and engine logs
            msg = f'WorkerWrapper rank[{self.rank}] wait_tasks failed.'
            logger.exception(msg)
            raise

    def stop(self):
        """Stop engine loop."""
        self.model_agent.stop()

    async def stop_async(self):
        await self.model_agent.stop_async()

    async def forward_async(self, inputs):
        """Start forward."""
        self.model_agent.set_forward_inputs(inputs)

    async def get_output_async(self):
        """Get output async."""
        ret = await self.model_agent.get_output_async()
        ret = self.pack_output(ret)
        return ret

    async def drain_for_shutdown(self):
        await self.model_agent.drain_for_shutdown()

    def shutdown_kv_connector(self):
        """Drain and close the worker-local KV connector."""
        self.model_agent.shutdown_kv_connector()

    def release(self):
        """Stop engine loop."""
        self.model_agent.release()

    """ PD Disaggregation API Begin """

    def p2p_initialize(self, init_request: DistServeInitRequest):
        return (self.model_agent.pd_runtime or self.model_agent.cache_engine).p2p_initialize(init_request)

    def p2p_connect(self, remote_engine_id: str, conn_request: list[DistServeKVTransferEndpointInfo]):
        runtime = self.model_agent.pd_runtime or self.model_agent.cache_engine
        return runtime.p2p_connect(remote_engine_id, conn_request)

    async def migrate(self, inputs: MigrationExecutionBatch):
        return await (self.model_agent.pd_runtime or self.model_agent.cache_engine).migrate(inputs)

    """ PD Disaggregation API End """
