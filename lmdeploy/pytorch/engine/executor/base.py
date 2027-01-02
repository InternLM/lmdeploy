# Copyright (c) OpenMMLab. All rights reserved.
# Inspired by vLLM: https://github.com/vllm-project/vllm
import asyncio
import contextlib
import math
from pathlib import PurePosixPath
from typing import Any, NamedTuple

from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.backends import get_backend
from lmdeploy.pytorch.config import (
    BackendConfig,
    CacheConfig,
    DistConfig,
    MiscConfig,
    ModelConfig,
    SpecDecodeConfig,
    SSMStateCapacity,
)
from lmdeploy.pytorch.consts import (
    GDN_REPLAY_BETA_CACHE_NAME,
    GDN_REPLAY_G_CACHE_NAME,
    GDN_REPLAY_RAW_K_CACHE_NAME,
    GDN_REPLAY_RAW_V_CACHE_NAME,
)
from lmdeploy.pytorch.disagg.config import EngineRole, MigrationBackend
from lmdeploy.pytorch.disagg.conn.protocol import DistServeInitRequest, DistServeKVTransferEndpointInfo
from lmdeploy.pytorch.disagg.messages import MigrationExecutionBatch
from lmdeploy.pytorch.engine.weight_update import WeightUpdateState
from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')


class _WorkerCachePlanSizes(NamedTuple):
    """Per-plan bytes for one logical cache block on one worker."""

    target: int
    spec: int = 0
    memory: int = 0
    # Exact retained worker compact-pool bytes plus current-ID ledger. None
    # keeps the legacy sizing path; this is not a per-KV-block component.
    compact_state: int | None = None

    @property
    def total(self) -> int:
        """Total cache block size."""
        return self.target + self.spec + self.memory


class ExecutorBase:
    """Executor base class."""

    supports_suspend_sleep: bool = True

    def __init__(self,
                 model_path: str,
                 model_config: ModelConfig,
                 cache_config: CacheConfig,
                 backend_config: BackendConfig,
                 dist_config: DistConfig,
                 misc_config: MiscConfig,
                 adapters: dict[str, str] = None,
                 specdecode_config: SpecDecodeConfig = None,
                 device_type: str = 'cuda',
                 trust_remote_code: bool = False):
        """Initialize Executor."""
        cache_config.window_size = model_config.sliding_window
        self.model_config = model_config
        self.cache_config = cache_config
        self.backend_config = backend_config
        self.dist_config = dist_config
        if getattr(backend_config, 'enable_deterministic', False) and hasattr(dist_config, 'enable_deterministic'):
            dist_config.enable_deterministic = True
        self.misc_config = misc_config
        self.dp = dist_config.dp
        self.world_size = dist_config.world_size
        self.device_type = device_type
        self.specdecode_config = specdecode_config
        # MTP prefix identity includes the next token consumed by the draft.
        cache_config.prefix_cache_token_lookahead = int(
            specdecode_config is not None
            and specdecode_config.method in ('deepseek_mtp', 'qwen3_5_mtp', 'hy3_mtp'))
        dspark_bundled = (specdecode_config is not None and specdecode_config.method == 'dspark'
                          and bool(getattr(getattr(specdecode_config, 'dspark', None), 'bundled_draft', False)))
        if getattr(model_config, 'swa_alignment', 0):
            cache_config.swa_require_exact |= bool(
                getattr(backend_config, 'enable_deterministic', False)
                or getattr(misc_config, 'enable_return_routed_experts', False)
                or (getattr(cache_config.kv_transfer_config, 'kv_connector_extra_config', None)
                    or {}).get('store_routed_experts', False))
            self._adjust_block_size()
            if dspark_bundled and (cache_config.enable_prefix_caching or cache_config.use_mooncake_store):
                logger.info('Bundled draft prefix recovery uses %s with %s.', cache_config.swa_recovery_policy,
                            'tail reconstruction' if cache_config.bounded_swa else 'paired state checkpoints')
        specs = getattr(model_config, 'state_cache_specs', None)
        if specs or (specs is not None and not getattr(model_config, 'states_shapes', ())):
            cache_config.bind_store_state_specs(specs)
        self._validate_compact_state_config()
        cache_config.validate_decode_store_layout()
        from lmdeploy.pytorch.spec_decode.dflash_utils import (
            uses_paired_dflash2_store,
            validate_dflash2_prefix_config,
            validate_packed_dflash2_target,
        )
        validate_packed_dflash2_target(model_config, specdecode_config)
        if validate_dflash2_prefix_config(model_config, cache_config, dist_config, specdecode_config):
            # The target builder cannot see the external draft architecture.
            # Replace its conservative method-only rejection after pair validation.
            model_config.prefix_caching_unsupported_reason = None
        from lmdeploy.pytorch.spec_decode.dspark_utils import validate_dspark_prefix_config
        # Defer budget check until update_configs() when a model cache-config hook
        # populates prefix_cache_state_budget (e.g. DeepSeek-V4.1 default=1024).
        if not self._has_cache_update_hook() or cache_config.prefix_cache_state_budget > 0:
            validate_dspark_prefix_config(model_config, cache_config, specdecode_config, dist_config)
        elif (specdecode_config is not None and specdecode_config.method == 'dspark'
              and (cache_config.enable_prefix_caching or (cache_config.use_mooncake_store
                                                          and model_config.states_shapes))):
            from lmdeploy.pytorch.models.deepseek_v41.dspark import (
                is_deepseek_v41_bundled_dspark,
                validate_v41_dspark_prefix_config,
            )
            if is_deepseek_v41_bundled_dspark(getattr(specdecode_config.model_config, 'hf_config', None)):
                validate_v41_dspark_prefix_config(
                    model_config, cache_config, specdecode_config, dist_config, check_state_budget=False
                )
            else:
                validate_dspark_prefix_config(model_config, cache_config, specdecode_config, dist_config)
        store = cache_config.use_mooncake_store
        # CacheConfig.states_shapes is bound later; use the resolved target here.
        checkpoints_enabled = store or (cache_config.enable_prefix_caching and (
            cache_config.prefix_cache_decode_save_first or cache_config.prefix_cache_decode_state_interval > 0))
        has_checkpoints = (cache_config.has_store_checkpoints if cache_config.store_state_specs is not None
                           else bool(getattr(model_config, 'states_shapes', ())) and not cache_config.bounded_swa)
        needs_state_checkpoints = checkpoints_enabled and has_checkpoints
        dspark_store = store and specdecode_config is not None and specdecode_config.method == 'dspark'
        dflash2_store = uses_paired_dflash2_store(model_config, cache_config, specdecode_config)
        if (specdecode_config is not None and needs_state_checkpoints
                and not (dspark_store or dspark_bundled or dflash2_store)):
            supported_mtp = (specdecode_config.method == 'qwen3_5_mtp'
                             or (specdecode_config.method == 'deepseek_mtp'
                                 and model_config.hf_config.model_type == 'glm5_next'))
            if (not supported_mtp or not model_config.is_gated_delta
                    or specdecode_config.model_config.states_shapes or specdecode_config.model_config.num_layers != 1):
                raise ValueError('Hybrid Store and decode checkpoints require Qwen3.5 with qwen3_5_mtp '
                                 'or GLM-5.3 with deepseek_mtp, a gated-delta target, '
                                 'and one MTP layer without state caches')
        if (needs_state_checkpoints and model_config.is_gated_delta and device_type == 'cuda'
                and cache_config.compact_state_capacity is None):
            from lmdeploy.pytorch.backends.cuda.utils import has_tilelang
            if not has_tilelang():
                raise RuntimeError('Hybrid prefix-cache restore requires TileLang causal convolution on CUDA: '
                                   'the Dao backend does not restore prefill initial states')
        self._maybe_disable_unsupported_prefix_caching(check_window=not self._has_cache_update_hook())

    def _validate_compact_state_config(self):
        """Validate compact state before building workers/pools."""
        cache, model = self.cache_config, self.model_config
        capacity = cache.compact_state_capacity
        if capacity is None:
            return
        if not model.states_shapes:
            if capacity != SSMStateCapacity(0, 0):
                raise ValueError('Stateless compact selection must have zero capacity.')
            cache.compact_state_capacity = None
            return
        if (capacity.runtime_is_auxiliary and cache.enable_decode_checkpoints
                and (cache.prefix_cache_decode_save_first or cache.use_mooncake_store
                     or self.specdecode_config is not None)):
            raise NotImplementedError('ReplaySSM decode checkpoints currently require AR interval mode without '
                                      'Mooncake Store. Disable prefix_cache_decode_save_first and set '
                                      'prefix_cache_decode_state_interval=0 for MTP/Store.')
        if (self.device_type != 'cuda' or model.model_paradigm not in ('ar', 'ar_spec')
                or not model.state_cache_is_indexed):
            raise NotImplementedError('Compact state requires an adapted CUDA Qwen3.5/GLM5.3 AR/MTP target.')
        if self.misc_config.memdecode_config is not None:
            raise NotImplementedError('Compact state does not support MemDecode.')
        if cache.role != EngineRole.Hybrid and cache.migration_backend != MigrationBackend.Mooncake:
            raise NotImplementedError('Compact PD requires the Mooncake migration backend.')
        if (cache.kv_transfer_config is not None and cache.kv_transfer_config.is_kv_transfer_instance
                and not cache.use_mooncake_store):
            raise NotImplementedError('Compact state supports only the Mooncake Store connector.')
        if cache.num_cpu_blocks > 0:
            raise ValueError('Compact state does not support CPU KV paging.')
        if cache.num_gpu_blocks < 0:
            raise ValueError('Compact state requires non-negative num_gpu_blocks (0 selects automatic sizing).')
        spec = self.specdecode_config
        if spec is not None:
            expected_method = 'deepseek_mtp' if model.hf_config.model_type == 'glm5_next' else 'qwen3_5_mtp'
            # DFlash owns only attention KV; target verification uses the same
            # indexed state banks and accepted-token advancement as MTP. Its
            # independent, stateless draft need not have exactly one layer.
            target_type = model.hf_config.model_type
            dflash_target = (target_type in ('qwen3_5', 'qwen3_5_moe')
                             or (target_type == 'glm5_next' and 'DFlash2DraftModel' in
                                 (getattr(spec.model_config.hf_config, 'architectures', None) or ())))
            dflash = spec.method == 'dflash' and dflash_target and not model.enable_replayssm
            block_draft = spec.method == 'dspark' or dflash
            if (spec.model_config.states_shapes
                    or (spec.cache_config is not None and spec.cache_config.compact_state_capacity is not None)):
                raise NotImplementedError('Compact state requires a stateless draft without its own compact pool.')
            if not block_draft and (spec.method != expected_method or spec.model_config.num_layers != 1):
                raise NotImplementedError('Compact state requires the matching stateless single-layer MTP draft.')
        width = 1 if spec is None else 1 + spec.num_speculative_tokens
        expected = SSMStateCapacity.from_cache_config(cache, width, runtime_is_auxiliary=model.enable_replayssm)
        if capacity != expected:
            raise ValueError('Compact state capacity must preserve configured M/B/S and the target update width.')

    def _validate_decode_snapshot_backend(self):
        """Check snapshot support before planning worker caches."""
        cache = self.cache_config
        if not cache.enable_decode_checkpoints:
            return
        # Save-first can snapshot an aligned prompt on the final prefill forward.
        # Interval-only checkpoints start strictly after the prompt.
        if cache.role == EngineRole.Prefill and not cache.prefix_cache_decode_save_first:
            return
        backend = get_backend(self.device_type).get_cache_backend()
        if not backend.supports_decode_snapshots:
            raise NotImplementedError(
                f'{backend.__name__} does not support decode state checkpoints. Use the CUDA cache backend '
                'or disable --prefix-cache-decode-save-first and set --prefix-cache-decode-state-interval 0.')

    def _has_cache_update_hook(self):
        """Return whether the model may normalize cache config later."""
        return getattr(self.model_config, 'update_cache_config_func', None) is not None

    def _maybe_disable_unsupported_prefix_caching(self, *, check_window: bool = True):
        """Disable prefix caching for unsupported executor/cache modes."""
        if not getattr(self.cache_config, 'enable_prefix_caching', False):
            return
        unsupported_reason = getattr(
            self.model_config, 'prefix_caching_unsupported_reason', None)
        if unsupported_reason:
            raise ValueError(
                'Prefix caching is not supported for this model: '
                f'{unsupported_reason} Set enable_prefix_caching=False.')
        if check_window and self.cache_config.window_size is not None and self.cache_config.window_size > 0:
            # do not support generic sliding window prefix caching
            logger.warning('Sliding window prefix caching is not supported.')
            self.cache_config.enable_prefix_caching = False
            return
        if (self.cache_config.role != EngineRole.Hybrid
                and self.cache_config.migration_backend != MigrationBackend.Mooncake):
            logger.warning('PD prefix caching is not supported.')
            self.cache_config.enable_prefix_caching = False

    def download_models(self):
        """Download model."""
        raise NotImplementedError('Not Implemented.')

    def build_model(self):
        """Build model."""
        raise NotImplementedError('Not Implemented.')

    def gather_free_mem(self):
        """Gather available memory."""
        raise NotImplementedError('Not Implemented.')

    def set_cache_config(self, cache_config: CacheConfig, spec_cache_config: CacheConfig = None):
        """Set all cache config."""
        raise NotImplementedError('Not Implemented.')

    def set_model_config(self, model_config: ModelConfig, spec_model_config: ModelConfig = None):
        """Set all model config."""
        raise NotImplementedError('Not Implemented.')

    def build_graph_runner(self):
        """Build graph runner."""
        raise NotImplementedError('Not Implemented.')

    def build_cache_engine(self):
        """Build cache engine."""
        raise NotImplementedError('Not Implemented.')

    def warmup(self):
        """warmup."""
        raise NotImplementedError('Not Implemented.')

    async def can_reuse_weight_version(self, weight_version: str) -> bool:
        """Check the expected Store version without changing sleep or session
        state."""
        raise NotImplementedError

    async def sleep(self, level: int = 1, weight_version: str | None = None):
        """Sleep."""
        raise NotImplementedError('Not Implemented.')

    def wakeup(self, tags: list[str] | None = None):
        """Wakeup."""
        raise NotImplementedError('Not Implemented.')

    def update_params(self, request: Any):
        """Update params."""
        raise NotImplementedError('Not Implemented.')

    def get_weight_update_state(self) -> WeightUpdateState:
        """Return dirty state, committed epoch and outstanding transaction
        owner."""
        raise NotImplementedError('Not Implemented.')

    def has_dirty_weight_update(self) -> bool:
        """Whether any worker may have uncommitted in-place writes."""
        raise NotImplementedError('Not Implemented.')

    def get_checkpoint_engine_status(self):
        """Get checkpoint-engine readiness from every local worker."""
        raise NotImplementedError('Not Implemented.')

    def update_weights_from_ipc(self, request: Any, reject_reason: str | None = None):
        """Receive weights through checkpoint-engine CUDA IPC."""
        raise NotImplementedError('Not Implemented.')

    def init_weights_update_group(self, request: Any):
        """Init disaggregated weights-update process group."""
        raise NotImplementedError('Not Implemented.')

    def update_weights_from_distributed(self, request: Any, reject_reason: str | None = None):
        """Receive weights through the disaggregated process group."""
        raise NotImplementedError('Not Implemented.')

    def destroy_weights_update_group(self, request: Any):
        """Tear down a previously initialized weights-update process group."""
        raise NotImplementedError('Not Implemented.')

    def get_input_processor(self):
        """Get input processor."""
        raise NotImplementedError('Not Implemented.')

    def start(self, forward_event: asyncio.Event):
        """Start engine loop."""
        raise NotImplementedError('Not Implemented.')

    async def wait_tasks(self):
        """Wait tasks."""
        raise NotImplementedError('Not Implemented.')

    def stop(self):
        """Stop engine loop."""
        raise NotImplementedError('Not Implemented.')


    async def drain_for_shutdown(self):
        """Prove all model producers and connector I/O have stopped."""
        raise NotImplementedError('Shutdown drain is not supported by this executor.')

    def release(self):
        """Release resources."""
        raise NotImplementedError('Not Implemented.')

    def terminate(self):
        """Stop isolated workers without releasing live allocations in-
        process."""
        raise RuntimeError('Cannot terminate an in-process executor with live PD holds; stop the host process.')

    # A failed/cancelled RPC can still be executing on a subset of workers.
    may_partially_submit = True

    async def forward_async(self, inputs):
        """Start forward."""
        raise NotImplementedError('Not Implemented')

    async def get_output_async(self):
        """Get output async."""
        raise NotImplementedError('Not Implemented')

    """ PD Disaggregation API Begin """

    def p2p_initialize(self, remote_engine_config: DistServeInitRequest):
        """Init rdma link."""
        raise NotImplementedError('Not implemented')

    def p2p_connect(self, conn_request: list[DistServeKVTransferEndpointInfo]):
        """rdma_connect."""
        raise NotImplementedError('Not Implemented')

    async def migrate(self, batch: MigrationExecutionBatch):
        """KV Cache Migration."""
        raise NotImplementedError('Not Implemented')

    """ PD Disaggregation API End """

    @staticmethod
    def _get_num_gpu_blocks(available_mem: int, cache_block_size: int, spec_cache_block_size: int = 0) -> int:
        """Get the number of GPU blocks fitting in available memory."""
        total_cache_block_size = cache_block_size + spec_cache_block_size
        if total_cache_block_size <= 0:
            raise RuntimeError('No enough gpu memory for kv cache.')
        # `available_mem` is already an integer byte budget. Keep the division
        # integral as well so cache sizing never depends on float rounding.
        num_gpu_blocks = available_mem // total_cache_block_size
        if num_gpu_blocks <= 2:
            raise RuntimeError('No enough gpu memory for kv cache.')
        return num_gpu_blocks

    @staticmethod
    def _get_min_num_gpu_blocks(available_mems: list[int], cache_block_sizes: list[int]) -> int:
        """Get the minimum GPU blocks fitting on all ranks."""
        if len(available_mems) != len(cache_block_sizes):
            raise ValueError('Free-memory and cache-plan results must contain the same worker ranks.')
        # All ranks must use the same logical num_gpu_blocks, even if their
        # per-rank cache footprint differs. The smallest rank capacity wins.
        num_gpu_blocks = [
            ExecutorBase._get_num_gpu_blocks(available_mem, cache_block_size)
            for available_mem, cache_block_size in zip(available_mems, cache_block_sizes)
        ]
        return min(num_gpu_blocks)

    @staticmethod
    def _get_rank_cache_block_sizes(cache_block_sizes: list[_WorkerCachePlanSizes]) -> list[int]:
        """Get per-rank KV cache block sizes."""
        return [cache_block_size.total for cache_block_size in cache_block_sizes]

    def _get_dsa_score_workspace_size(self) -> int:
        """Return the bounded sparse-indexer score workspace in bytes."""
        if (getattr(self.model_config, 'mla_index_topk', None) is None
                and not getattr(self.model_config, 'reserve_dsa_score_workspace', False)):
            return 0
        return _envs.dsa_indexer_max_logits_mb * (1 << 20)

    def _get_dcp_workspace_size(self, num_prefill_tokens: int) -> int:
        """Get the backend's DCP workspace estimate for KV-cache sizing."""
        if self.cache_config.dcp <= 1:
            return 0

        from lmdeploy.pytorch.backends.cp_utils import get_dcp_kv_width, get_dcp_workspace_size

        config = self.cache_config
        model = self.model_config
        num_decode_tokens = config.max_batches
        if self.specdecode_config is not None:
            # Verification includes draft tokens plus one target token.
            num_decode_tokens *= self.specdecode_config.num_speculative_tokens + 1
        return get_dcp_workspace_size(
            num_prefill_tokens=num_prefill_tokens,
            num_decode_tokens=num_decode_tokens,
            batch_size=config.max_batches,
            num_heads=model.num_attention_heads // self.dist_config.attn_tp,
            head_dim=model.head_dim,
            dtype=model.dtype,
            block_size=config.block_size,
            dcp_size=config.dcp,
            topk=model.mla_index_topk,
            score_workspace_bytes=self._get_dsa_score_workspace_size(),
            kv_width=get_dcp_kv_width(model),
        )

    def _will_capture_dflash2_piecewise(self) -> bool:
        # Serving falls back to eager for missing plans and never captures.
        return getattr(self.cache_config, 'dflash2_piecewise', False) and not _envs.skip_warmup

    def _get_dflash2_piecewise_size(self, num_tokens: int) -> int:
        """Estimate private graph pools retained by all target plans on one
        rank."""
        if not self._will_capture_dflash2_piecewise():
            return 0
        from lmdeploy.pytorch.spec_decode.dflash_utils import get_dflash2_piecewise_token_sizes

        cap = min(num_tokens, self.backend_config.piecewise_cudagraph_max_tokens)
        sizes = get_dflash2_piecewise_token_sizes(cap, dp=self.dist_config.dp)
        # Each bucket owns its pool even while another bucket is replayed.
        # Budget BF16 residuals, their FP32 conversion and a second BF16
        # stream set. Also count embeddings, projection, normalization,
        # output and both the feature snapshots and their concatenation.
        text = self.model_config.hf_config.text_config
        hidden = self.model_config.hidden_size
        streams = text.hc_mult
        features = len(self.specdecode_config.target_layer_ids)
        hidden_bytes = streams * (2 + 4 + 2) + 2 * (4 + 2 * features)
        # The TP2 estimate includes one hidden width per KDA projection.
        # At TP1 account for wider BF16 QKV, both gates and the norm output.
        linear = text.linear_attn_config
        kda_width = linear['num_heads'] // self.dist_config.attn_tp * linear['head_dim']
        extra_kda_bytes = max(0, kda_width - hidden) * (3 + 2 + 1) * 2
        # Static input and position IDs are int64. Round each independent
        # estimate to a CUDA large-allocation segment.
        row_bytes = hidden * hidden_bytes + extra_kda_bytes + 2 * 8
        segment = 2 << 20
        # On H200 even the 96-row private pool uses 30 MiB. Allow for
        # executable graphs (~20 MiB/plan) and allocator rounding across
        # multiple segments in addition to the row-dependent storage.
        min_pool = 32 << 20
        overhead = 24 << 20
        pools = sum(max(min_pool, (rows * row_bytes + segment - 1) // segment * segment) + overhead
                    for rows in sizes)
        # All plans share BF16 output bridges for KDA, KPool and MoE.
        bridges = max(sizes, default=0) * (kda_width + 2 * hidden) * 2
        return pools + bridges

    def _get_dflash2_runtime_size(self, num_tokens):
        """Estimate transient DFlash2 memory and retained graph pools in bytes.

        Resident weights and persistent proposal buffers are excluded because they are already reflected in free memory.
        """
        from lmdeploy.pytorch.spec_decode.dflash_utils import is_dflash2
        spec = getattr(self, 'specdecode_config', None)
        model_config = getattr(spec, 'model_config', None)
        if model_config is None or not is_dflash2(model_config.hf_config):
            return 0
        # Selected snapshots plus concatenation coexist before materialization.
        # Replicated weights and persistent q/selector inputs are already resident
        # when free memory is sampled. Reserve transient activations/graph pools.
        tokens = max(num_tokens, self.cache_config.max_batches * (spec.num_speculative_tokens + 1))
        aux = 2 * tokens * len(spec.target_layer_ids) * self.model_config.hidden_size * 2
        selection = self.cache_config.max_batches * spec.num_speculative_tokens * self.model_config.vocab_size * 8
        return aux + selection + self._get_dflash2_piecewise_size(num_tokens)

    def _get_runtime_size(self, free_mems: list[int], cache_block_sizes: list[_WorkerCachePlanSizes],
                          vocab_size: int) -> tuple[int, int]:
        """Find best prefill num."""
        cache_max_entry_count = self.cache_config.cache_max_entry_count
        max_prefill_token_num = self.cache_config.max_prefill_token_num
        max_batches = self.cache_config.max_batches
        rank_cache_block_sizes = self._get_rank_cache_block_sizes(cache_block_sizes)
        replay_workspace = self._get_replayssm_workspace_size()
        dsa_score_workspace = self._get_dsa_score_workspace_size()
        runtime_cache_size = 0
        while max_prefill_token_num > 0:
            # Runtime buffers scale mostly with the prefill token budget and
            # logits/vocab size. They are not pageable KV cache, so reserve
            # them before applying the KV cache memory ratio.
            runtime_cache_size = int((max_prefill_token_num + max_batches * 2) * vocab_size * 2)
            # The DCP phase estimate already includes indexer scores.
            runtime_cache_size += max(dsa_score_workspace, self._get_dcp_workspace_size(max_prefill_token_num))
            runtime_cache_size += replay_workspace
            runtime_cache_size += self._get_dflash2_runtime_size(max_prefill_token_num)
            available_mems = [int((free_mem - runtime_cache_size) * cache_max_entry_count) for free_mem in free_mems]
            # Keep at least a small number of KV blocks after runtime reserve.
            # If not possible, reduce the prefill token budget and try again.
            # The initial private pools can exceed free memory. Let the
            # prefill search retry before the block-count check would raise.
            if self._will_capture_dflash2_piecewise():
                if all(mem >= 16 * size for mem, size in zip(available_mems, rank_cache_block_sizes, strict=True)):
                    break
            elif self._get_min_num_gpu_blocks(available_mems, rank_cache_block_sizes) >= 16:
                break
            max_prefill_token_num = max_prefill_token_num // 2
        return runtime_cache_size, max_prefill_token_num

    def _adjust_block_size(self):
        """Adjust block_size."""
        if self.model_config.update_cache_config_func is not None:
            self.model_config.update_cache_config_func(self.cache_config)
            # TODO: Remove this mirror after graph and warmup metadata consume
            # CacheConfig.block_size directly.
            self.model_config.block_size = self.cache_config.block_size
            return
        if self.model_config.use_flash_mla is True:
            if self.cache_config.block_size != 64:
                raise ValueError('Please set block_size to 64 for flash_mla.')
            return
        # head_dim=256 requires block_size=128 on ascend.
        # Other models keep the user-provided block size.
        if (self.cache_config.device_type == 'ascend' and self.model_config.k_head_dim == 256 and
                (self.cache_config.block_size != 128 or self.cache_config.kernel_block_size != 128)):
            logger.warning(
                'Force `block_size=128` and `kernel_block_size=128` '
                f'(was block_size={self.cache_config.block_size}, '
                f'kernel_block_size={self.cache_config.kernel_block_size}) '
                'for head_dim=256 on ascend.')
            self.cache_config.block_size = 128
            self.cache_config.kernel_block_size = 128
            return
        # TODO: support kernel with both large head dim and large block size.
        if self.model_config.k_head_dim >= 512 and self.cache_config.block_size > 32:
            self.cache_config.block_size = 32
            self.cache_config.kernel_block_size = 32
            logger.warning(
                f'Update `block_size={self.cache_config.block_size}` for large `head_dim={self.model_config.k_head_dim}`.'  # noqa
            )

    def _get_state_cache_mem(self, states_shapes=None, cache_config=None, model_config=None):
        """Get state cache mem usage."""
        cache_config = cache_config or self.cache_config
        if cache_config.compact_state_capacity is not None:
            raise ValueError('Compact state bytes must come from retained worker plans, not legacy slot estimates.')
        states_shapes = states_shapes if states_shapes is not None else cache_config.states_shapes
        if len(states_shapes) == 0:
            return 0

        from lmdeploy.pytorch.engine.cache_engine import StateCacheEngine

        num_state_caches = cache_config.num_state_caches
        if num_state_caches is None:
            # One state slot is reserved for system use. Active sequences need
            # max_batches runtime slots plus one spare for rolling prefill;
            # prefix-cache checkpoints use an explicitly configured extra budget.
            # TODO: Share memory between state cache and pageable cache
            num_state_caches = int(cache_config.max_batches + 2 + cache_config.prefix_cache_state_budget
                                   + cache_config.num_store_state_caches)
            cache_config.num_state_caches = num_state_caches

        if model_config is None:
            model_config = getattr(self, 'model_config', None)
        state_specs = getattr(model_config, 'state_cache_specs', None)
        mems = StateCacheEngine.get_state_slot_nbytes(states_shapes, state_specs=state_specs)
        if (getattr(model_config, 'enable_replayssm', False)
                and not getattr(self, '_replayssm_memory_logged', False)):
            from lmdeploy.pytorch.consts import (
                GDN_CONV_STATE_CACHE_NAME,
                GDN_REPLAY_CHECKPOINT_CACHE_NAME,
            )
            base_names = {GDN_CONV_STATE_CACHE_NAME, GDN_REPLAY_CHECKPOINT_CACHE_NAME}
            base_specs = [spec for spec in state_specs if spec.name in base_names]
            base_slot = StateCacheEngine.get_state_slot_nbytes(
                [(spec.shape, spec.dtype) for spec in base_specs], state_specs=base_specs)
            extra_slot = mems - base_slot
            logger.info(
                'ReplaySSM state cache: mode=%s L=%d aligned_bytes_per_slot=%d '
                'base_conv_checkpoint_bytes_per_slot=%d non_base_state_bytes_per_slot=%d '
                'num_state_caches=%d total_bytes=%d '
                '(attention TP shards GDN state; EP does not).',
                'mtp' if model_config.model_paradigm == 'ar_spec' else 'standard',
                model_config.replayssm_buffer_len,
                mems,
                base_slot,
                extra_slot,
                num_state_caches,
                mems * num_state_caches,
            )
            self._replayssm_memory_logged = True
        mems *= num_state_caches
        if getattr(cache_config, 'hot_swa_enabled', False) and model_config is self.model_config:
            from lmdeploy.pytorch.engine.cache_engine.state import V41HotSWAStorage
            count = num_state_caches
            if cache_config.hot_swa_pool_backend == 'hbm':
                count += cache_config.hot_swa_pool_slots
            mems += count * V41HotSWAStorage.slot_bytes(cache_config.hot_swa_layers)

        return mems

    def _get_mem_state_cache_mem(self) -> int:
        """Get memory-model state cache mem usage for memdecode."""
        memdecode_config = self.misc_config.memdecode_config
        if memdecode_config is None:
            return 0
        memory_model_config = memdecode_config.memory_model_config
        if len(memory_model_config.states_shapes) == 0:
            return 0
        return self._get_state_cache_mem(memory_model_config.states_shapes, self.cache_config, memory_model_config)

    def _validate_memdecode_configs(self):
        """Validate MemDecode config compatibility."""
        memdecode_config = self.misc_config.memdecode_config
        if memdecode_config is None:
            return
        memory_model_config = memdecode_config.memory_model_config

        if self.specdecode_config is not None:
            raise ValueError('MemDecode and speculative decoding cannot be enabled together.')

        base_has_states = bool(self.model_config.states_shapes)
        memory_has_states = bool(memory_model_config.states_shapes)
        if base_has_states != memory_has_states:
            raise ValueError('Base and memory model must both use SSM state caches or both not use them.')

        base_vocab_size = self.model_config.vocab_size
        memory_vocab_size = memory_model_config.vocab_size
        if memory_vocab_size != base_vocab_size:
            logger.warning(
                f'Memory model vocab_size ({memory_vocab_size}) differs from base vocab_size ({base_vocab_size}); '
                'fusion logits will be aligned to the base vocab before sampling.'
            )

    def _sync_spec_cache_block_size(self) -> None:
        """Keep spec cache block sizes aligned with target cache."""
        if self.specdecode_config and self.specdecode_config.cache_config:
            # The executor may adjust target block sizes after engine config
            # construction. Keep spec cache layout compatible with that final
            # target layout before estimating or allocating caches.
            spec_cache_config = self.specdecode_config.cache_config
            spec_cache_config.block_size = self.cache_config.block_size
            spec_cache_config.kernel_block_size = self.cache_config.kernel_block_size

    def _get_free_gpu_mems(self) -> list[int]:
        """Get free GPU memory across workers."""
        free_mems = self.gather_free_mem()
        logger.debug(f'minimal free gpu memory: {min(free_mems) >> 20} mb')
        return free_mems

    def _reserve_state_cache_mem(self, free_mems: list[int],
                                 cache_plan_sizes: list[_WorkerCachePlanSizes] | None = None,
                                 spec_cache_config: CacheConfig | None = None,
                                 spec_model_config: ModelConfig | None = None) -> list[int]:
        """Reserve non-pageable state cache memory from free memory."""
        if self.cache_config.compact_state_capacity is not None:
            if (cache_plan_sizes is None or len(cache_plan_sizes) != len(free_mems)
                    or any(plan.compact_state is None or plan.compact_state <= 0 for plan in cache_plan_sizes)):
                raise ValueError('Compact memory sizing requires every retained worker state plan.')
            free_mems = [free_mem - plan.compact_state for free_mem, plan in zip(free_mems, cache_plan_sizes)]
            if min(free_mems) <= 0:
                raise RuntimeError('Compact state does not fit at the unchanged request capacity.')
            return free_mems
        state_cache_mem = self._get_state_cache_mem() + self._get_mem_state_cache_mem()
        if spec_cache_config is not None and spec_model_config is not None and spec_cache_config.states_shapes:
            if self.cache_config.states_shapes:
                spec_cache_config.num_state_caches = self.cache_config.num_state_caches
                spec_cache_config.prefix_cache_state_budget = self.cache_config.prefix_cache_state_budget
            state_cache_mem += self._get_state_cache_mem(
                cache_config=spec_cache_config,
                model_config=spec_model_config,
            )
        # State cache is allocated as a separate pool and is not governed by
        # cache_max_entry_count, so subtract it from every rank first.
        free_mems = [free_mem - state_cache_mem for free_mem in free_mems]
        assert min(free_mems) > 0, 'No enough gpu memory for state cache. Please reduce max_batch_size.'
        return free_mems

    def _get_spec_configs(self) -> tuple[CacheConfig | None, ModelConfig | None]:
        """Get spec model and cache configs if enabled."""
        if self.specdecode_config is None:
            return None, None
        return self.specdecode_config.cache_config, self.specdecode_config.model_config

    def _prepare_worker_cache_plans(self, cache_config: CacheConfig,
                                    spec_cache_config: CacheConfig | None = None) -> list[_WorkerCachePlanSizes]:
        """Ask each worker to retain its cache plans and return byte sizes."""
        raise NotImplementedError('Not Implemented.')

    def _get_replayssm_workspace_size(self) -> int:
        """Bound all retained power-of-two snapshot capacities on one worker.

        Named specs already contain attention-TP-local geometry. Each layer keeps four separate allocations per
        capacity, rounded to CUDA allocator's 512 B minimum block. Include every bucket, even with sparse graph capture
        sizes: eager/mixed-phase forwards can visit intermediate capacities too.
        """
        model_config = self.model_config
        max_batches = self.cache_config.max_batches
        if not model_config.enable_replayssm or model_config.model_paradigm != 'ar_spec':
            return 0
        names = {GDN_REPLAY_RAW_V_CACHE_NAME, GDN_REPLAY_RAW_K_CACHE_NAME,
                 GDN_REPLAY_G_CACHE_NAME, GDN_REPLAY_BETA_CACHE_NAME}
        specs = [spec for spec in model_config.state_cache_specs if spec.name in names]
        if len(specs) != len(names):
            raise ValueError('MTP ReplaySSM requires all four raw-history workspace specs.')
        total = 0
        for exponent in range((max_batches - 1).bit_length() + 1):
            capacity = 1 << exponent
            for spec in specs:
                size = capacity * math.prod(spec.shape) * spec.dtype.itemsize
                total += ((size + 511) // 512 * 512) * len(spec.layer_ids)
        return total

    def _reserve_runtime_mem(self, free_mems: list[int], cache_block_sizes: list[_WorkerCachePlanSizes],
                             spec_cache_config: CacheConfig | None) -> list[int]:
        """Reserve runtime memory and update prefill token limit if needed."""
        replay_workspace = self._get_replayssm_workspace_size()
        if replay_workspace:
            logger.info('Reserve %d bytes for retained ReplaySSM MTP snapshot workspaces.', replay_workspace)
        dsa_score_workspace = self._get_dsa_score_workspace_size()
        if dsa_score_workspace > 0:
            logger.info('Reserve %d MiB for DSA prefill score workspace.',
                        dsa_score_workspace >> 20)
        runtime_mem, max_prefill_token_num = self._get_runtime_size(free_mems, cache_block_sizes,
                                                                    self.model_config.vocab_size)
        if self.cache_config.max_prefill_token_num != max_prefill_token_num:
            if self.cache_config.compact_state_capacity is not None:
                if self._will_capture_dflash2_piecewise():
                    raise RuntimeError('Compact state cannot preserve the configured prefill budget. '
                                       'Reduce piecewise_cudagraph_max_tokens to retain the current state layout.')
                raise RuntimeError('Compact state cannot preserve the configured prefill budget.')
            if max_prefill_token_num <= 0:
                raise RuntimeError('No enough gpu memory for runtime.')
            self.cache_config.max_prefill_token_num = max_prefill_token_num
            logger.warning(f'No enough memory. Update max_prefill_token_num={max_prefill_token_num}')

        if spec_cache_config is not None:
            spec_cache_config.max_prefill_token_num = max_prefill_token_num

        piecewise_mem = self._get_dflash2_piecewise_size(max_prefill_token_num)
        if piecewise_mem:
            logger.info('Reserve %d MiB per rank for retained DFlash2 piecewise graphs.', piecewise_mem >> 20)
        free_mems = [free_mem - runtime_mem for free_mem in free_mems]
        logger.debug(f'estimated max runtime memory: {runtime_mem >> 20} mb')
        return free_mems

    def _update_num_gpu_blocks(self, free_mems: list[int], cache_block_sizes: list[_WorkerCachePlanSizes],
                               spec_cache_config: CacheConfig | None) -> None:
        """Update target and spec GPU block counts from remaining memory."""
        if self.cache_config.num_gpu_blocks != 0:
            # User supplied an explicit block count. Do not resize it from the
            # current free-memory snapshot.
            piecewise = self._will_capture_dflash2_piecewise()
            if self.cache_config.compact_state_capacity is not None or piecewise:
                sizes = self._get_rank_cache_block_sizes(cache_block_sizes)
                if any(free < size * self.cache_config.num_gpu_blocks for free, size in zip(free_mems, sizes)):
                    if piecewise:
                        raise RuntimeError('Explicit KV capacity exceeds the DFlash2 piecewise memory budget.')
                    raise RuntimeError('Compact state cannot preserve the explicit baseline KV capacity.')
            if spec_cache_config is not None:
                spec_cache_config.num_gpu_blocks = self.cache_config.num_gpu_blocks
            return

        available_mems = [int(free_mem * self.cache_config.cache_max_entry_count) for free_mem in free_mems]
        rank_cache_block_sizes = self._get_rank_cache_block_sizes(cache_block_sizes)
        self.cache_config.num_gpu_blocks = self._get_min_num_gpu_blocks(available_mems, rank_cache_block_sizes)
        if self.cache_config.num_gpu_blocks <= 2:
            raise RuntimeError('No enough gpu memory for kv cache.')
        if spec_cache_config is not None:
            spec_cache_config.num_gpu_blocks = self.cache_config.num_gpu_blocks

    @staticmethod
    def _read_host_mem_available_bytes() -> int | None:
        limits = []
        try:
            with open('/proc/meminfo', encoding='utf-8') as meminfo:
                for line in meminfo:
                    if line.startswith('MemAvailable:'):
                        limits.append(int(line.split()[1]) * 1024)
                        break
        except (OSError, ValueError, IndexError):
            pass
        # A job's tightest constraint can be any ancestor of the process,
        # even when the worker's own cgroup has an unlimited memory.max.
        paths = {1: PurePosixPath('.'), 2: PurePosixPath('.')}
        try:
            with open('/proc/self/cgroup', encoding='utf-8') as groups:
                for line in groups:
                    parts = line.strip().split(':', 2)
                    if len(parts) != 3:
                        continue
                    hierarchy, controllers, name = parts
                    path = PurePosixPath(name.lstrip('/'))
                    if '..' in path.parts:
                        continue
                    if hierarchy == '0' and not controllers:
                        paths[2] = path
                    elif 'memory' in controllers.split(','):
                        paths[1] = path
        except OSError:
            pass

        for version, base, limit_file, usage_file in (
            (2, '/sys/fs/cgroup', 'memory.max', 'memory.current'),
            (1, '/sys/fs/cgroup/memory', 'memory.limit_in_bytes', 'memory.usage_in_bytes'),
        ):
            leaf = paths[version]
            for relative in (leaf, *leaf.parents):
                directory = PurePosixPath(base) / relative
                try:
                    with open(str(directory / limit_file), encoding='utf-8') as f:
                        limit = int(f.read().strip())  # v2 "max" is unbounded
                    if limit < 0 or limit >= 1 << 60:  # v1 PAGE_COUNTER_MAX
                        continue
                    with open(str(directory / usage_file), encoding='utf-8') as f:
                        limits.append(max(0, limit - int(f.read().strip())))
                except (OSError, ValueError):
                    continue
        return min(limits, default=None)

    def _cap_hot_swa_pool(self, ranks: int) -> None:
        cfg = self.cache_config
        if not getattr(cfg, 'hot_swa_enabled', False) or cfg.hot_swa_pool_backend != 'host':
            return
        from lmdeploy.pytorch.engine.cache_engine.state import V41HotSWAStorage
        available = self._read_host_mem_available_bytes()
        if available is None:
            logger.warning('MemAvailable unavailable, leaving the configured Hot SWA budget unchanged.')
            return
        cap = available // (4 * max(1, ranks) * V41HotSWAStorage.slot_bytes(cfg.hot_swa_layers))
        if cap < cfg.hot_swa_pool_slots:
            logger.warning('Capping Hot SWA host pool from %d to %d slots across %d ranks.',
                           cfg.hot_swa_pool_slots, cap, ranks)
            cfg.hot_swa_pool_slots = cap

    def update_configs(self) -> None:
        """Update cache config."""
        self._adjust_block_size()
        self._maybe_disable_unsupported_prefix_caching()
        from lmdeploy.pytorch.spec_decode.dspark_utils import validate_dspark_prefix_config
        validate_dspark_prefix_config(self.model_config, self.cache_config, self.specdecode_config, self.dist_config)
        self._sync_spec_cache_block_size()
        self._validate_memdecode_configs()
        self.cache_config.states_shapes = self.model_config.states_shapes
        if getattr(self.model_config, 'state_cache_specs', None):
            self.cache_config.bind_store_state_specs(self.model_config.state_cache_specs)
        self._validate_compact_state_config()
        self._validate_decode_snapshot_backend()
        if (self.cache_config.has_store_checkpoints and self.cache_config.needs_prefix_cache_identity
                and self.cache_config.prefill_save_alignment % self.cache_config.block_size != 0):
            raise ValueError('prefill_save_alignment must be a multiple of block_size')
        # Model/backend hooks may change block size after constructor validation.
        if self.cache_config.prefix_cache_decode_state_interval % self.cache_config.block_size != 0:
            raise ValueError('prefix_cache_decode_state_interval must be a multiple of block_size')

        spec_cache_config, spec_model_config = self._get_spec_configs()
        if spec_cache_config is not None and spec_model_config is not None:
            spec_cache_config.states_shapes = spec_model_config.states_shapes
            if spec_cache_config.states_shapes and self.cache_config.states_shapes:
                # Target and bundled draft share one state-slot namespace for prefix checkpoints.
                self._get_state_cache_mem()
                spec_cache_config.num_state_caches = self.cache_config.num_state_caches
                spec_cache_config.prefix_cache_state_budget = self.cache_config.prefix_cache_state_budget
        cache_block_sizes = self._prepare_worker_cache_plans(self.cache_config, spec_cache_config)
        self._cap_hot_swa_pool(max(len(cache_block_sizes), getattr(self, 'world_size', 1)))

        free_mems = self._get_free_gpu_mems()
        free_mems = self._reserve_state_cache_mem(
            free_mems, cache_block_sizes, spec_cache_config=spec_cache_config, spec_model_config=spec_model_config
        )
        free_mems = self._reserve_runtime_mem(free_mems, cache_block_sizes, spec_cache_config)
        self._update_num_gpu_blocks(free_mems, cache_block_sizes, spec_cache_config)
        if self.cache_config.max_session_len is None:
            self.cache_config.max_session_len = self.cache_config.resolve_session_len(None)
        if spec_cache_config is not None:
            spec_cache_config.max_session_len = self.cache_config.max_session_len

        self.set_cache_config(self.cache_config, spec_cache_config)
        self.set_model_config(self.model_config, spec_model_config)

    def _log_kv_cache_capacity(self) -> None:
        """Log usable token capacity across DCP shards, excluding reserved
        blocks."""
        config = self.cache_config
        num_gpu_blocks = config.num_gpu_blocks - config.num_reserved_gpu_blocks
        num_tokens = num_gpu_blocks * config.block_size * config.dcp
        logger.info(f'GPU KV cache capacity: {num_tokens:,} tokens '
                    f'({num_gpu_blocks:,} usable blocks/rank, DCP={config.dcp}).')

    def init(self):
        """init."""
        logger.info('Building Model.')
        self.build_model()
        logger.info('Updating configs.')
        self.update_configs()
        logger.info('Building GraphRunner and warmup ops, please waiting.')
        self.build_graph_runner()
        if self.misc_config.empty_init:
            logger.info('Skip building KV cache and warming up model during empty init.')
            return
        logger.info(f'Building CacheEngine with config: \n{self.cache_config}.')
        if self.specdecode_config:
            if spec_cache_config := self.specdecode_config.cache_config:
                logger.info(f'Building Spec CacheEngine with config: \n{spec_cache_config}.')
        if self.misc_config.memdecode_config is not None:
            logger.info('Building MemDecode memory KV/state cache engines.')
        self.build_cache_engine()
        self._log_kv_cache_capacity()
        logger.info('Warming up model.')
        self.warmup()

    @contextlib.contextmanager
    def remote_log(self, msg: str):
        """Send log for debugging.

        Do not use it in production.
        """
        # Different executor may have different log sending logic.
        yield
