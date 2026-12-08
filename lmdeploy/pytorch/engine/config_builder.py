# Copyright (c) OpenMMLab. All rights reserved.
import copy
import json
import os
from pathlib import Path

from lmdeploy.messages import PytorchEngineConfig, SpeculativeConfig
from lmdeploy.pytorch import envs as _envs
from lmdeploy.pytorch.backends.selector import apply_backend_policy
from lmdeploy.pytorch.config import (
    BackendConfig,
    CacheConfig,
    DistConfig,
    MemDecodeConfig,
    MiscConfig,
    ModelConfig,
    SchedulerConfig,
    normalize_cudagraph_capture_batch_sizes,
)
from lmdeploy.utils import get_logger, get_max_batch_size, get_model


class ConfigBuilder:

    @staticmethod
    def prepare_cuda_mode(config, *, claim=True):
        if config.device_type == 'cuda':
            from lmdeploy.pytorch.backends.cuda.batch_invariant import prepare_cuda_engine_mode
            prepare_cuda_engine_mode(bool(config.enable_batch_invariant or _envs.enable_batch_invariant), claim=claim)

    @staticmethod
    def update_engine_config(engine_config: PytorchEngineConfig):
        """Update pytorch engine config."""
        logger = get_logger('lmdeploy')

        # make sure engine exits
        if engine_config is None:
            engine_config = PytorchEngineConfig()
        else:
            engine_config = copy.deepcopy(engine_config)

        if _envs.enable_batch_invariant:
            if engine_config.device_type != 'cuda':
                raise ValueError('LMDEPLOY_ENABLE_BATCH_INVARIANT is currently supported only for CUDA backend.')
            engine_config.enable_batch_invariant = True

        if engine_config.enable_batch_invariant:
            if engine_config.moe_backend != 'default':
                logger.warning('Batch-invariant inference uses the canonical MoE backend; '
                               'overriding moe_backend=%s to default.', engine_config.moe_backend)
                engine_config.moe_backend = 'default'
            unsupported = []
            transfer = engine_config.kv_transfer_config
            if transfer is not None and transfer.kv_connector == 'MooncakeStoreConnector':
                # Remote KV/state keys do not encode BI arithmetic history.
                # Reject both producers and consumers before accessing the Store.
                unsupported.append('MooncakeStoreConnector (unversioned arithmetic history)')
            if engine_config.ep > 1:
                ep_supported = (engine_config.dp == engine_config.ep and engine_config.dp in (4, 8)
                                and engine_config.tp == 1
                                and engine_config.attn_tp_size in (None, 1)
                                and engine_config.mlp_tp_size in (None, 1)
                                and engine_config.moe_tp_size in (None, 1)
                                and not engine_config.enable_microbatch)
                if not ep_supported:
                    unsupported.append('EP outside matching DP4/EP4 or DP8/EP8, attention/dense TP1 without microbatch')
            if engine_config.enable_microbatch:
                unsupported.append('microbatch (requires execution without microbatch)')
            if engine_config.dp > 1 and engine_config.ep == 1:
                # Normalize layer-specific TP sizes before checking DP-TP collectives.
                if engine_config.tp > 1 or any(size and size > 1 for size in (
                        engine_config.attn_tp_size, engine_config.mlp_tp_size, engine_config.moe_tp_size)):
                    topology = DistConfig.from_engine_config(engine_config)
                    if max(topology.attn_tp, topology.mlp_tp, topology.moe_tp) > 1:
                        unsupported.append('combined DP and TP without EP')
            if engine_config.enable_eplb:
                unsupported.append('EPLB')
            if engine_config.dcp > 1:
                unsupported.append('decode context parallelism (dcp > 1)')
            if engine_config.quant_policy != 0:
                unsupported.append('quantized KV cache')
            if unsupported:
                unsupported_features = ', '.join(unsupported)
                raise ValueError(f'enable_batch_invariant currently does not support {unsupported_features}.')
            backend_config = ConfigBuilder.build_backend_config(engine_config)
            apply_backend_policy(engine_config.device_type, backend_config)
        else:
            # A config-only OFF query does not own a process, but must not
            # advertise OFF after ON has installed the irreversible policy.
            ConfigBuilder.prepare_cuda_mode(engine_config, claim=False)
        if engine_config.max_batch_size is None:
            engine_config.max_batch_size = get_max_batch_size(engine_config.device_type)

        if engine_config.dllm_block_length is not None:
            max_prefill_token_num = engine_config.max_prefill_token_num
            max_batch_size = engine_config.max_batch_size
            if max_batch_size * engine_config.dllm_block_length > max_prefill_token_num:
                engine_config.max_batch_size = max_prefill_token_num // engine_config.dllm_block_length
                logger.warning(f'Update max_batch_size to {engine_config.max_batch_size} '
                               f'since dllm_block_length({engine_config.dllm_block_length}) * max_batch_size '
                               f'({max_batch_size}) > max_prefill_token_num ({max_prefill_token_num}).')

        capture_sizes = engine_config.cudagraph_capture_batch_sizes
        if capture_sizes is not None:
            engine_config.cudagraph_capture_batch_sizes = normalize_cudagraph_capture_batch_sizes(
                capture_sizes, engine_config.max_batch_size)

        return ConfigBuilder.normalize_dp(engine_config)

    @staticmethod
    def normalize_dp(engine_config: PytorchEngineConfig):
        """Apply the engine's DP fallback before allocating workers."""
        if engine_config.dp > 1 and engine_config.tp == engine_config.ep == 1:
            get_logger('lmdeploy').warning('Data parallelism is enabled but tensor parallelism and '
                                          'expert parallelism are not enabled. Setting dp=1.')
            engine_config = copy.copy(engine_config)
            engine_config.dp = 1
            engine_config.dp_rank = 0
        return engine_config

    @staticmethod
    def build_scheduler_config(engine_config: PytorchEngineConfig):
        """Build scheduler config."""
        scheduler_config = SchedulerConfig(max_batches=engine_config.max_batch_size,
                                           max_session_len=engine_config.session_len,
                                           prefill_interval=engine_config.prefill_interval)
        return scheduler_config

    @staticmethod
    def build_cache_config(engine_config: PytorchEngineConfig):
        """Build cache config."""
        cache_config = CacheConfig(
            max_batches=engine_config.max_batch_size,
            block_size=engine_config.block_size,
            kernel_block_size=engine_config.kernel_block_size,
            dcp=engine_config.dcp,
            num_cpu_blocks=engine_config.num_cpu_blocks,
            num_gpu_blocks=engine_config.num_gpu_blocks,
            cache_max_entry_count=engine_config.cache_max_entry_count,
            max_prefill_token_num=engine_config.max_prefill_token_num,
            cudagraph_capture_batch_sizes=engine_config.cudagraph_capture_batch_sizes,
            enable_prefix_caching=engine_config.enable_prefix_caching,
            prefix_cache_state_budget=engine_config.prefix_cache_state_budget,
            prefix_cache_decode_state_interval=engine_config.prefix_cache_decode_state_interval,
            prefix_cache_decode_save_first=engine_config.prefix_cache_decode_save_first,
            prefill_save_alignment=engine_config.prefill_save_alignment,
            prefill_save_last_only=engine_config.prefill_save_last_only,
            mooncake_state_save_slots=engine_config.mooncake_state_save_slots,
            enable_replayssm=engine_config.enable_replayssm,
            replayssm_buffer_len=engine_config.replayssm_buffer_len,
            quant_policy=engine_config.quant_policy,
            device_type=engine_config.device_type,
            migration_backend=engine_config.migration_backend,
            role=engine_config.role,
            # reserve 1 blocks for dummy input and padding
            num_reserved_gpu_blocks=1,
            kv_transfer_config=copy.deepcopy(engine_config.kv_transfer_config))
        return cache_config

    @staticmethod
    def build_backend_config(engine_config: PytorchEngineConfig):
        """Build backend config."""
        backend_config = BackendConfig(
            enable_batch_invariant=engine_config.enable_batch_invariant,
            eager_mode=engine_config.eager_mode,
            device_type=engine_config.device_type,
            piecewise_cudagraph_max_tokens=engine_config.piecewise_cudagraph_max_tokens,
            moe_backend=engine_config.moe_backend,
            model_loader_extra_config=engine_config.model_loader_extra_config,
        )
        return backend_config

    @staticmethod
    def build_dist_config(engine_config: PytorchEngineConfig):
        """Build dist config."""
        dist_config = DistConfig.from_engine_config(engine_config=engine_config)
        if dist_config.dp * dist_config.attn_tp != dist_config.world_size:
            raise ValueError(f'attn_tp_size ({dist_config.attn_tp}) times dp ({dist_config.dp}) '
                             f'must equal world_size ({dist_config.world_size})')
        return dist_config

    @staticmethod
    def build_misc_config(engine_config: PytorchEngineConfig):
        """Build misc config."""
        misc_config = MiscConfig.from_engine_config(engine_config)
        return misc_config

    @staticmethod
    def build_memdecode_config(target_model,
                               engine_config: PytorchEngineConfig,
                               cache_config: CacheConfig,
                               dist_config: DistConfig,
                               trust_remote_code: bool = False,
                               ):
        """Build MemDecode config from engine HF overrides."""
        hf_overrides = engine_config.hf_overrides
        if hf_overrides is None:
            return None

        memory_model_path = hf_overrides.pop('memory_model_path', None)
        if memory_model_path is None:
            return None

        memdecode_keys = (
            'lambda_value',
            'adaptive_router',
            'router_name',
            'lambda_base_only_threshold',
        )
        explicit_options = {key: hf_overrides.pop(key) for key in memdecode_keys if key in hf_overrides}

        if not os.path.exists(memory_model_path):
            memory_model_path = get_model(memory_model_path, engine_config.download_dir, engine_config.revision)

        fusion_dir = Path(memory_model_path) / 'memory_fusion'
        fusion_config_path = fusion_dir / 'config.json'
        packaged_options = {}
        packaged_keys = set(memdecode_keys) | {'default_router', 'routers'}
        if fusion_config_path.exists():
            with fusion_config_path.open() as f:
                packaged_options = json.load(f)
            if not isinstance(packaged_options, dict):
                raise ValueError(f'{fusion_config_path} must contain a JSON object.')
            unknown_keys = set(packaged_options) - packaged_keys
            if unknown_keys:
                unknown_keys = ', '.join(sorted(unknown_keys))
                raise ValueError(f'{fusion_config_path} contains unsupported keys: {unknown_keys}')

        fusion_options = {
            'lambda_value': 1.0,
            'adaptive_router': True,
            'lambda_base_only_threshold': -1.0,
            'default_router': None,
            'routers': {},
        }
        fusion_options.update(packaged_options)
        fusion_options.update(explicit_options)

        lambda_value = fusion_options['lambda_value']
        adaptive_router = fusion_options['adaptive_router']
        lambda_base_only_threshold = fusion_options['lambda_base_only_threshold']
        router_name = fusion_options.get('router_name')
        routers = fusion_options.get('routers')
        if not isinstance(routers, dict):
            raise ValueError(f'{fusion_config_path} field "routers" must be a JSON object.')

        selected_router_dir = None
        if adaptive_router:
            router_name = router_name or fusion_options.get('default_router')
            if router_name is None:
                raise ValueError(
                    'router_name or default_router is required when multiple MemDecode routers are packaged.')
            if router_name not in routers:
                raise ValueError(f'unknown MemDecode router_name: {router_name}')
            router_entry = routers[router_name]
            if not isinstance(router_entry, dict) or 'path' not in router_entry:
                raise ValueError(f'{fusion_config_path} routers.{router_name} must contain a path field.')
            selected_router_dir = Path(router_entry['path'])
            if not selected_router_dir.is_absolute():
                selected_router_dir = fusion_dir / selected_router_dir
            selected_router_dir = str(selected_router_dir)

        memory_model_config = ModelConfig.from_pretrained(
            memory_model_path,
            trust_remote_code=trust_remote_code,
            dtype=engine_config.dtype,
            dist_config=dist_config,
            model_format=None,
            device_type=engine_config.device_type,
            block_size=cache_config.block_size,
        )
        return MemDecodeConfig(
            memory_model_path=memory_model_path,
            memory_model_config=memory_model_config,
            lambda_value=lambda_value,
            adaptive_router=adaptive_router,
            router_path=selected_router_dir,
            lambda_base_only_threshold=lambda_base_only_threshold,
        )

    @staticmethod
    def build_specdecode_config(target_model,
                                speculative_config: SpeculativeConfig,
                                engine_config: PytorchEngineConfig,
                                cache_config: CacheConfig,
                                dist_config: DistConfig,
                                trust_remote_code: bool = False):
        """Delegate speculative model policy to its owning module."""
        from lmdeploy.pytorch.spec_decode.config import build_specdecode_config
        return build_specdecode_config(target_model, speculative_config, engine_config,
                                       cache_config, dist_config, trust_remote_code)
