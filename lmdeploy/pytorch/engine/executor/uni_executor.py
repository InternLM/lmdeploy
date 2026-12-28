# Copyright (c) OpenMMLab. All rights reserved.
import asyncio

from lmdeploy.pytorch.config import BackendConfig, CacheConfig, DistConfig, MiscConfig, ModelConfig, SpecDecodeConfig
from lmdeploy.pytorch.devices import DeviceContext
from lmdeploy.pytorch.disagg.conn.protocol import DistServeInitRequest, DistServeKVTransferEndpointInfo
from lmdeploy.pytorch.disagg.messages import MigrationExecutionBatch
from lmdeploy.pytorch.engine.model_agent import build_model_agent
from lmdeploy.pytorch.engine.weight_update import WeightUpdateState
from lmdeploy.utils import get_logger

from .base import ExecutorBase, _WorkerCachePlanSizes

logger = get_logger('lmdeploy')


class UniExecutor(ExecutorBase):
    """Single node single device Executor."""

    def __init__(
        self,
        model_path: str,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        backend_config: BackendConfig,
        misc_config: MiscConfig,
        adapters: dict[str, str] = None,
        device_type: str = 'cuda',
        specdecode_config: SpecDecodeConfig = None,
        trust_remote_code: bool = False
    ):
        """Initialize Executor."""
        super().__init__(model_path=model_path,
                         model_config=model_config,
                         cache_config=cache_config,
                         backend_config=backend_config,
                         dist_config=DistConfig(
                             enable_deterministic=getattr(backend_config, 'enable_deterministic', False)),
                         misc_config=misc_config,
                         adapters=adapters,
                         device_type=device_type,
                         specdecode_config=specdecode_config,
                         trust_remote_code=trust_remote_code)

        self.device_ctx = DeviceContext(device_type=device_type)
        self.model_agent = build_model_agent(
            model_path=model_path,
            model_config=model_config,
            cache_config=cache_config,
            backend_config=backend_config,
            misc_config=misc_config,
            device_ctx=self.device_ctx,
            adapters=adapters,
            specdecode_config=specdecode_config,
            trust_remote_code=trust_remote_code,
        )

    def download_models(self):
        """Download model."""
        raise NotImplementedError('Not Implemented.')

    def build_model(self):
        """Build model."""
        self.model_agent.build_model()

    def gather_free_mem(self):
        """Gather available memory."""
        return [self.model_agent.get_free_mem()]

    def set_cache_config(self, cache_config: CacheConfig, spec_cache_config: CacheConfig = None):
        """Set all cache config."""
        self.model_agent.set_cache_config(cache_config, spec_cache_config)

    def set_model_config(self, model_config: ModelConfig, spec_model_config: ModelConfig):
        """Set all cache config."""
        self.model_agent.set_model_config(model_config, spec_model_config)

    def _prepare_worker_cache_plans(self, cache_config: CacheConfig,
                                    spec_cache_config: CacheConfig | None = None) -> list[_WorkerCachePlanSizes]:
        """Prepare the local model agent's cache plans."""
        sizes = self.model_agent.build_cache_plans(cache_config, spec_cache_config)
        return [_WorkerCachePlanSizes(*sizes)]

    def build_graph_runner(self):
        """Build graph runner."""
        self.model_agent.build_graph_runner()

    def build_cache_engine(self):
        """Build cache engine."""
        self.model_agent.build_cache_engine()

    def get_weight_update_state(self) -> WeightUpdateState:
        """Return dirty state, committed epoch and outstanding transaction
        owner."""
        return self.model_agent.get_weight_update_state()

    def has_dirty_weight_update(self) -> bool:
        """Whether any worker may have uncommitted in-place writes."""
        return self.model_agent.has_dirty_weight_update()

    def get_checkpoint_engine_status(self):
        """Get checkpoint-engine readiness."""
        return [self.model_agent.get_checkpoint_engine_status()]

    def update_weights_from_ipc(self, request, reject_reason: str | None = None):
        """Receive weights through checkpoint-engine CUDA IPC."""
        return self.model_agent.update_weights_from_ipc(request, reject_reason)

    def update_weights_from_distributed(self, request, reject_reason: str | None = None):
        return self.model_agent.update_weights_from_distributed(request, reject_reason)

    def warmup(self):
        self.model_agent.warmup()

    def start(self, forward_event: asyncio.Event):
        """Start engine loop."""
        self.model_agent.start(forward_event)

    async def wait_tasks(self):
        """Wait tasks."""
        await self.model_agent.wait_tasks()

    def stop(self):
        """Stop engine loop."""
        self.model_agent.stop()

    async def drain_for_shutdown(self):
        await self.model_agent.drain_for_shutdown()

    def release(self):
        """Release resources."""
        self.model_agent.release()

    async def forward_async(self, inputs):
        """Start forward."""
        self.model_agent.set_forward_inputs(inputs)
        # switch to task: ModelAgent._async_loop_inputs_preprocess
        await asyncio.sleep(0)

    async def get_output_async(self, dp_rank: int = 0):
        """Get output async."""
        assert dp_rank == 0
        return await self.model_agent.get_output_async()

    async def can_reuse_weight_version(self, weight_version: str) -> bool:
        """Check the requested Store version on the local model agent."""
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

    def get_input_processor(self):
        """Get input processor."""
        return self.model_agent.get_input_processor()

    """ PD Disaggregation API Begin """

    def p2p_initialize(self, init_request: DistServeInitRequest):
        """Init rdma link.

        note: return list to be composible with multiprocess executor like ray.
        """
        return [(self.model_agent.pd_runtime or self.model_agent.cache_engine).p2p_initialize(init_request)]

    def p2p_connect(self, remote_engine_id: str, conn_request: list[DistServeKVTransferEndpointInfo]):
        """rdma_connect."""
        (self.model_agent.pd_runtime or self.model_agent.cache_engine).p2p_connect(remote_engine_id, conn_request)

    async def migrate(self, batch: MigrationExecutionBatch):
        """KV Cache Migration."""
        return await (self.model_agent.pd_runtime or self.model_agent.cache_engine).migrate(batch)

    """ PD Disaggregation API End """
