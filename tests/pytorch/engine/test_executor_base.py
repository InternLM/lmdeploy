# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.messages import KVTransferConfig, PytorchEngineConfig, QuantPolicy
from lmdeploy.pytorch.config import CacheConfig, DistConfig, SpecDecodeConfig, SSMStateCapacity, StateCacheSpec
from lmdeploy.pytorch.configurations.deepseek_v4 import update_cache_config as update_deepseek_v4_cache_config
from lmdeploy.pytorch.disagg.config import EngineRole, MigrationBackend
from lmdeploy.pytorch.engine.cache_engine import StateCacheEngine
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
from lmdeploy.pytorch.engine.executor import _finalize_sparse_mla_cache_policy
from lmdeploy.pytorch.engine.executor import base as executor_base
from lmdeploy.pytorch.engine.executor import ray_executor as ray_executor_module
from lmdeploy.pytorch.engine.executor.base import ExecutorBase, _WorkerCachePlanSizes
from lmdeploy.pytorch.engine.executor.ray_executor import RayExecutor
from lmdeploy.pytorch.engine.executor.uni_executor import UniExecutor
from lmdeploy.pytorch.paging.state_manager import build_state_manager


@pytest.mark.parametrize(('local_cache', 'store'), [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize('method', ['deepseek_mtp', 'hy3_mtp', 'qwen3_5_mtp', 'eagle', 'eagle3'])
def test_spec_config_selects_exact_mtp_cache_identity(monkeypatch, local_cache, store, method):
    from argparse import ArgumentParser

    from lmdeploy.cli.utils import ArgumentHelper, get_speculative_config
    from lmdeploy.pytorch.config import ModelConfig, SchedulerConfig
    from lmdeploy.pytorch.messages import SequenceMeta
    from lmdeploy.pytorch.paging.scheduler import Scheduler
    from lmdeploy.pytorch.strategies.ar_spec import ARSpecStrategyFactory

    parser = ArgumentParser()
    ArgumentHelper.add_spec_group(parser)
    speculative_config = get_speculative_config(parser.parse_args(['--speculative-algorithm', method]))
    model = SimpleNamespace(bos_token_id=0, sliding_window=-1, states_shapes=[])
    monkeypatch.setattr(ModelConfig, 'from_pretrained', lambda *args, **kwargs: model)
    dist_config = DistConfig(tp=2)
    cache = CacheConfig(max_batches=1, block_size=16, num_cpu_blocks=0, num_gpu_blocks=8,
                        enable_prefix_caching=local_cache,
                        kv_transfer_config=(KVTransferConfig(kv_connector='MooncakeStoreConnector',
                                                             kv_role='kv_consumer') if store else None))
    config = ConfigBuilder.build_specdecode_config(
        target_model='target', speculative_config=speculative_config, engine_config=PytorchEngineConfig(tp=2),
        cache_config=cache, dist_config=dist_config)
    ExecutorBase('', model, cache, SimpleNamespace(), dist_config, SimpleNamespace(), specdecode_config=config)
    strategy = ARSpecStrategyFactory(config.model_config, config).build_sequence_strategy()
    paging = Scheduler(SchedulerConfig(max_batches=1, max_session_len=64), cache,
                       seq_meta=SequenceMeta(16, strategy=strategy))
    seq = paging.add_session(0).add_sequence(range(33))
    mtp = method in ('deepseek_mtp', 'hy3_mtp', 'qwen3_5_mtp')
    assert seq._seq_meta.prefix_cache_token_lookahead == int(mtp)
    assert seq.prefix_cache.recompute_overlap.recompute_blocks == (0 if mtp else 1)
    paging.shutdown()


@pytest.mark.parametrize('config', [PytorchEngineConfig, CacheConfig])
def test_decode_store_last_only_preserves_positional_config(config):
    from inspect import Parameter, signature

    params = signature(config).parameters
    assert params['prefix_cache_decode_store_last_only'].kind is Parameter.KEYWORD_ONLY
    positional = [name for name, param in params.items() if param.kind is Parameter.POSITIONAL_OR_KEYWORD]
    assert positional[positional.index('prefill_save_alignment') - 1] == 'prefix_cache_decode_save_first'


@pytest.mark.parametrize('slots', [1, 8, 16])
def test_mooncake_state_budget_is_deployable_and_excluded_from_runtime(slots):
    from argparse import ArgumentParser

    from lmdeploy.cli.utils import ArgumentHelper
    parser = ArgumentParser()
    ArgumentHelper.prefill_save_alignment(parser)
    ArgumentHelper.prefill_save_last_only(parser)
    ArgumentHelper.prefix_cache_decode_save_first(parser)
    ArgumentHelper.prefix_cache_decode_store_last_only(parser)
    ArgumentHelper.prefix_cache_decode_state_interval(parser)
    ArgumentHelper.mooncake_state_save_slots(parser)
    defaults = parser.parse_args([])
    assert defaults.prefill_save_alignment == PytorchEngineConfig().prefill_save_alignment == 1024
    assert CacheConfig.prefill_save_alignment == 1024
    assert defaults.mooncake_state_save_slots == 8
    assert not defaults.prefill_save_last_only
    assert not defaults.prefix_cache_decode_save_first
    assert not defaults.prefix_cache_decode_store_last_only
    args = parser.parse_args(['--mooncake-state-save-slots', str(slots), '--prefill-save-alignment', '4096',
                              '--prefill-save-last-only', '--prefix-cache-decode-save-first',
                              '--prefix-cache-decode-state-interval', '1024', '--prefix-cache-decode-store-last-only'])
    config = ConfigBuilder.build_cache_config(PytorchEngineConfig(
        max_batch_size=2, prefix_cache_state_budget=1,
        kv_transfer_config=KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_producer'),
        **vars(args)))
    config.states_shapes = [((2,), torch.float32)]
    executor = object.__new__(ExecutorBase)
    executor.cache_config = config
    size = executor._get_state_cache_mem()
    assert config.prefill_save_alignment == 4096
    assert config.prefill_save_last_only
    assert config.prefix_cache_decode_save_first
    assert config.prefix_cache_decode_store_last_only
    assert config.enable_decode_checkpoints
    assert config.state_lookup_alignment == 1024
    assert config.num_state_caches == 5 + slots
    assert size == config.num_state_caches * StateCacheEngine.get_state_slot_nbytes(config.states_shapes)
    manager = build_state_manager(config)
    runtime = [manager.allocate_state() for _ in range(3)]
    checkpoint = manager.allocate_checkpoint_state()
    assert set(runtime + [checkpoint]) == {1, 2, 3, 4}
    assert manager.get_num_free() == 0


def test_mooncake_rejects_unsupported_hybrid_configuration():
    transfer = KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_producer')
    config = ConfigBuilder.build_cache_config(PytorchEngineConfig(
        max_batch_size=1, kv_transfer_config=transfer, prefix_cache_decode_state_interval=64))
    assert config.prefix_cache_decode_state_interval == 64
    for option in ('mooncake_state_save_slots', 'prefill_save_alignment'):
        with pytest.raises(AssertionError, match=option):
            PytorchEngineConfig(**{option: 0})


@pytest.mark.parametrize('store', [False, True])
@pytest.mark.parametrize(('model_type', 'method', 'draft_states', 'draft_layers', 'error'), [
    ('qwen3_5', 'qwen3_5_mtp', [], 1, None),
    ('glm5_next', 'deepseek_mtp', [], 1, None),
    ('qwen3_5', 'eagle3', [], 1, 'Qwen3.5 with qwen3_5_mtp'),
    ('qwen3_5', 'deepseek_mtp', [], 1, 'GLM-5.3 with deepseek_mtp'),
    ('qwen3_5', 'qwen3_5_mtp', [((2,), torch.float32)], 1, 'one MTP layer without state caches'),
    ('qwen3_5', 'qwen3_5_mtp', [], 2, 'one MTP layer without state caches'),
    ('glm5_next', 'deepseek_mtp', [((2,), torch.float32)], 1, 'one MTP layer without state caches'),
    ('glm5_next', 'deepseek_mtp', [], 2, 'one MTP layer without state caches'),
])
def test_hybrid_checkpoints_validate_mtp_layout(store, model_type, method, draft_states, draft_layers, error):
    config = ConfigBuilder.build_cache_config(PytorchEngineConfig(
        max_batch_size=1, enable_prefix_caching=not store, prefix_cache_decode_save_first=not store,
        kv_transfer_config=KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_producer')
        if store else None))
    model = SimpleNamespace(sliding_window=-1, states_shapes=[((2,), torch.float32)], is_gated_delta=True,
                            hf_config=SimpleNamespace(model_type=model_type))
    spec = SpecDecodeConfig(model='draft', method=method,
                            model_config=SimpleNamespace(states_shapes=draft_states, num_layers=draft_layers))
    args = ('', model, config, SimpleNamespace(), SimpleNamespace(dp=1, world_size=1), SimpleNamespace())
    if error:
        with pytest.raises(ValueError, match=error):
            ExecutorBase(*args, specdecode_config=spec, device_type='cpu')
    else:
        ExecutorBase(*args, specdecode_config=spec, device_type='cpu')


@pytest.mark.parametrize('store', [False, True])
def test_hybrid_checkpoints_require_a_conv_backend_that_restores_prefill_state(monkeypatch, store):
    from lmdeploy.pytorch.backends.cuda import utils

    monkeypatch.setattr(utils, 'has_tilelang', lambda: False)
    config = ConfigBuilder.build_cache_config(PytorchEngineConfig(
        max_batch_size=1, enable_prefix_caching=not store, prefix_cache_decode_save_first=not store,
        kv_transfer_config=KVTransferConfig(kv_connector='MooncakeStoreConnector', kv_role='kv_producer')
        if store else None))
    model = SimpleNamespace(sliding_window=-1, states_shapes=[((2,), torch.float32)], is_gated_delta=True)
    with pytest.raises(RuntimeError, match='requires TileLang'):
        ExecutorBase('', model, config, SimpleNamespace(), SimpleNamespace(dp=1, world_size=1), SimpleNamespace())


class _RecordingExecutor(ExecutorBase):

    def __init__(self, empty_init: bool):
        super().__init__(
            model_path='',
            model_config=SimpleNamespace(sliding_window=None, states_shapes=None),
            cache_config=CacheConfig(max_batches=1, block_size=64, num_cpu_blocks=0, num_gpu_blocks=16),
            backend_config=SimpleNamespace(),
            dist_config=SimpleNamespace(dp=1, world_size=1),
            misc_config=SimpleNamespace(empty_init=empty_init, memdecode_config=None),
        )
        self.calls = []

    def build_model(self):
        self.calls.append('build_model')

    def update_configs(self):
        self.calls.append('update_configs')

    def build_graph_runner(self):
        self.calls.append('build_graph_runner')

    def build_cache_engine(self):
        self.calls.append('build_cache_engine')

    def warmup(self):
        self.calls.append('warmup')


def test_finalize_sparse_mla_cache_policy_before_executor_build():
    model_config = SimpleNamespace(mla_index_topk=2048, mla_kv_cache_dtype='bfloat16')
    cache_config = SimpleNamespace(quant_policy=QuantPolicy.FP8)

    _finalize_sparse_mla_cache_policy([model_config], cache_config)

    assert model_config.mla_kv_cache_dtype == 'fp8_ds_mla'
    assert cache_config.quant_policy == QuantPolicy.NONE


@pytest.mark.parametrize('quant_policy',
                         [QuantPolicy.INT4, QuantPolicy.INT8, QuantPolicy.FP8_E5M2, QuantPolicy.TURBO_QUANT])
def test_finalize_sparse_mla_cache_policy_rejects_other_quantization(quant_policy):
    model_config = SimpleNamespace(mla_index_topk=2048, mla_kv_cache_dtype='bfloat16')
    cache_config = SimpleNamespace(quant_policy=quant_policy)

    with pytest.raises(ValueError, match='Sparse MLA does not support quant_policy'):
        _finalize_sparse_mla_cache_policy([model_config], cache_config)


def test_init_warms_up_model_by_default():
    executor = _RecordingExecutor(empty_init=False)

    executor.init()

    assert executor.calls == [
        'build_model',
        'update_configs',
        'build_graph_runner',
        'build_cache_engine',
        'warmup',
    ]


def test_init_skips_model_warmup_for_empty_init():
    executor = _RecordingExecutor(empty_init=True)

    executor.init()

    assert executor.calls == [
        'build_model',
        'update_configs',
        'build_graph_runner',
    ]


def test_ray_executor_aborts_workers_after_failed_init(monkeypatch):
    executor = object.__new__(RayExecutor)
    workers = [object(), object()]
    executor.workers = workers
    shutdown_calls = []
    killed_workers = []
    logged = []
    order = []
    init_error = RuntimeError('injected init failure')

    def fail_init(_):
        raise init_error

    def log_error(fmt, *args):
        order.append('log')
        logged.append(fmt % args)

    def kill_worker(worker):
        order.append('kill')
        killed_workers.append(worker)
        if worker is workers[0]:
            raise RuntimeError('injected kill failure')

    def shutdown():
        order.append('shutdown')
        shutdown_calls.append(True)
        raise RuntimeError('injected shutdown failure')

    executor.ray_ctx = SimpleNamespace(shutdown=shutdown)
    monkeypatch.setattr(ExecutorBase, 'init', fail_init)
    monkeypatch.setattr(ray_executor_module.ray, 'kill', kill_worker)
    monkeypatch.setattr(ray_executor_module.logger, 'error', log_error)

    with pytest.raises(RuntimeError, match='injected init failure') as exc_info:
        executor.init()

    assert exc_info.value is init_error
    assert order == ['log', 'kill', 'kill', 'shutdown']
    assert len(logged) == 1
    assert logged[0].startswith('RayExecutor init failed:\nTraceback (most recent call last):')
    assert logged[0].rstrip('\n').endswith('RuntimeError: injected init failure')
    assert killed_workers == workers
    assert shutdown_calls == [True]


def test_get_num_gpu_blocks_without_spec_cache():
    available_mem = 4096
    cache_block_size = 256

    num_gpu_blocks = ExecutorBase._get_num_gpu_blocks(available_mem, cache_block_size)

    assert num_gpu_blocks == 16


def test_get_num_gpu_blocks_with_spec_cache():
    available_mem = 4096
    cache_block_size = 256
    spec_cache_block_size = 256

    num_gpu_blocks = ExecutorBase._get_num_gpu_blocks(available_mem, cache_block_size, spec_cache_block_size)

    assert num_gpu_blocks == 8


def test_get_num_gpu_blocks_rejects_empty_cache_block():
    with pytest.raises(RuntimeError, match='No enough gpu memory for kv cache.'):
        ExecutorBase._get_num_gpu_blocks(available_mem=4096, cache_block_size=0)


def test_dsa_score_workspace_uses_configured_logits_budget(monkeypatch):
    monkeypatch.setattr(executor_base._envs, 'dsa_indexer_max_logits_mb', 7)
    executor = object.__new__(ExecutorBase)
    executor.model_config = SimpleNamespace(mla_index_topk=2048, enable_replayssm=False)

    assert executor._get_dsa_score_workspace_size() == 7 << 20

    executor.model_config.mla_index_topk = None
    assert executor._get_dsa_score_workspace_size() == 0


def test_runtime_size_reserves_dsa_score_workspace(monkeypatch):
    monkeypatch.setattr(executor_base._envs, 'dsa_indexer_max_logits_mb', 1)
    executor = object.__new__(ExecutorBase)
    executor.model_config = SimpleNamespace(mla_index_topk=2048, enable_replayssm=False)
    executor.cache_config = SimpleNamespace(
        cache_max_entry_count=1.0,
        max_prefill_token_num=16,
        max_batches=2,
        dcp=1,
    )
    executor.specdecode_config = None

    runtime_size, max_prefill_token_num = executor._get_runtime_size(
        [4 << 20], [_WorkerCachePlanSizes(target=1024)], vocab_size=100)

    generic_runtime_size = (16 + 2 * 2) * 100 * 2
    assert runtime_size == (1 << 20) + generic_runtime_size
    assert max_prefill_token_num == 16


def test_get_min_num_gpu_blocks_rejects_worker_count_mismatch():
    with pytest.raises(ValueError, match='same worker ranks'):
        ExecutorBase._get_min_num_gpu_blocks([4096, 4096], [256])


@pytest.mark.parametrize(('draft_tokens', 'topk', 'score_mb', 'dtype'), [
    (0, None, 1, torch.bfloat16), (0, None, 1, torch.float32),
    (0, 2048, 1, torch.bfloat16), (9, 2048, 1, torch.float16),
    (0, 2048, 128, torch.bfloat16), (9, 2048, 128, torch.bfloat16),
])
def test_runtime_size_reserves_dcp_peak_phase(monkeypatch, draft_tokens, topk, score_mb, dtype):
    monkeypatch.setattr(executor_base._envs, 'dsa_indexer_max_logits_mb', score_mb)
    executor = object.__new__(ExecutorBase)
    executor.model_config = SimpleNamespace(use_flash_mla=True, mla_index_topk=topk, enable_replayssm=False,
                                            head_dim=576, v_head_dim=0,
                                            num_attention_heads=64, dtype=dtype)
    executor.specdecode_config = SimpleNamespace(num_speculative_tokens=draft_tokens) if draft_tokens else None
    executor.dist_config = SimpleNamespace(attn_tp=8)
    executor.cache_config = SimpleNamespace(cache_max_entry_count=1.0,
                                            max_prefill_token_num=16,
                                            max_batches=2,
                                            dcp=4,
                                            block_size=64)
    runtime_size, num_tokens = executor._get_runtime_size([256 << 20], [_WorkerCachePlanSizes(target=1024)],
                                                          vocab_size=100)
    # Explicitly include MLA accumulators despite its empty standalone V cache.
    decode_rows = 2 * (draft_tokens + 1)
    output_bytes = 4 if dtype == torch.float32 else 2
    # Sparse output slices keep the 64-head backing allocation, not just 8 heads.
    workspace_heads = 64 if topk is not None else 8
    attention_bytes = (64 << 20) + 16 * workspace_heads * (3 * 576 * output_bytes + 12)
    workspace = attention_bytes
    if topk is not None:
        rows = max(16, decode_rows)
        indexer_bytes = (score_mb << 20) + rows * topk * (16 + 8 * 4)
        # Scores count once; phase-local buffers overlap in the reservation,
        # while final indices remain live through attention.
        workspace = rows * topk * 4 + max(indexer_bytes, attention_bytes)
    expected = (16 + 4) * 100 * 2 + workspace
    assert runtime_size == expected
    assert num_tokens == 16


def test_sync_spec_cache_block_size_updates_kernel_block_size():
    executor = object.__new__(ExecutorBase)
    executor.cache_config = CacheConfig(max_batches=1,
                                        block_size=32,
                                        num_reserved_gpu_blocks=1,
                                        kernel_block_size=16,
                                        num_cpu_blocks=0,
                                        num_gpu_blocks=128)
    spec_cache_config = CacheConfig(max_batches=1,
                                    block_size=64,
                                    kernel_block_size=64,
                                    num_cpu_blocks=0,
                                    num_gpu_blocks=128)
    executor.specdecode_config = SimpleNamespace(cache_config=spec_cache_config)

    executor._sync_spec_cache_block_size()

    assert spec_cache_config.block_size == 32
    assert spec_cache_config.kernel_block_size == 16
    assert executor.cache_config.num_reserved_gpu_blocks == 1
    assert spec_cache_config.num_reserved_gpu_blocks == 0
    assert executor.cache_config.num_gpu_blocks == spec_cache_config.num_gpu_blocks == 128


def test_adjust_block_size_uses_deepseek_v4_hook_and_syncs_model_config():
    executor = object.__new__(ExecutorBase)
    executor.cache_config = CacheConfig(max_batches=1,
                                        block_size=192,
                                        kernel_block_size=64,
                                        num_cpu_blocks=0,
                                        num_gpu_blocks=0)
    executor.model_config = SimpleNamespace(block_size=192,
                                            k_head_dim=512,
                                            use_flash_mla=False,
                                            update_cache_config_func=update_deepseek_v4_cache_config)

    executor._adjust_block_size()

    assert executor.cache_config.block_size == 256
    assert executor.cache_config.kernel_block_size == 256
    assert executor.cache_config.window_size == -1
    assert executor.model_config.block_size == 256


def test_executor_disables_prefix_cache_with_generic_sliding_window():
    cache_config = CacheConfig(max_batches=1,
                               block_size=64,
                               num_cpu_blocks=0,
                               num_gpu_blocks=0,
                               enable_prefix_caching=True)
    model_config = SimpleNamespace(sliding_window=4096, update_cache_config_func=None)

    ExecutorBase(model_path='',
                 model_config=model_config,
                 cache_config=cache_config,
                 backend_config=SimpleNamespace(),
                 dist_config=SimpleNamespace(dp=1, world_size=1),
                 misc_config=SimpleNamespace())

    assert cache_config.window_size == 4096
    assert not cache_config.enable_prefix_caching


def test_executor_keeps_prefix_cache_after_deepseek_v4_window_normalization():
    cache_config = CacheConfig(max_batches=1,
                               block_size=192,
                               kernel_block_size=64,
                               num_cpu_blocks=0,
                               num_gpu_blocks=0,
                               enable_prefix_caching=True)
    model_config = SimpleNamespace(sliding_window=4096,
                                   update_cache_config_func=update_deepseek_v4_cache_config)

    executor = ExecutorBase(model_path='',
                            model_config=model_config,
                            cache_config=cache_config,
                            backend_config=SimpleNamespace(),
                            dist_config=SimpleNamespace(dp=1, world_size=1),
                            misc_config=SimpleNamespace())

    assert cache_config.enable_prefix_caching

    executor._adjust_block_size()
    executor._maybe_disable_unsupported_prefix_caching()

    assert cache_config.block_size == 256
    assert cache_config.kernel_block_size == 256
    assert cache_config.window_size == -1
    assert cache_config.enable_prefix_caching


@pytest.mark.parametrize(('method', 'lookahead'), [
    (None, 0), ('deepseek_mtp', 1), ('hy3_mtp', 1), ('qwen3_5_mtp', 1),
    ('eagle', 0), ('eagle3', 0), ('dflash', 0),
])
def test_executor_configures_prefix_cache_lookahead(method, lookahead):
    # Pair-specific DFlash prefix admission is covered by the compact allocation tests.
    cache_config = CacheConfig(max_batches=1,
                               block_size=64,
                               num_cpu_blocks=0,
                               num_gpu_blocks=0,
                               enable_prefix_caching=method != 'dflash')
    model_config = SimpleNamespace(sliding_window=None)

    ExecutorBase(model_path='',
                 model_config=model_config,
                 cache_config=cache_config,
                 backend_config=SimpleNamespace(),
                 dist_config=SimpleNamespace(dp=1, world_size=1),
                 misc_config=SimpleNamespace(),
                 specdecode_config=(SpecDecodeConfig(model='draft', method=method, num_speculative_tokens=3)
                                    if method is not None else None))

    assert cache_config.enable_prefix_caching == (method != 'dflash')
    assert cache_config.prefix_cache_token_lookahead == lookahead


def test_executor_disables_prefix_cache_with_pd_role():
    cache_config = CacheConfig(max_batches=1,
                               block_size=64,
                               num_cpu_blocks=0,
                               num_gpu_blocks=0,
                               enable_prefix_caching=True,
                               role=EngineRole.Prefill)
    model_config = SimpleNamespace(sliding_window=None)

    ExecutorBase(model_path='',
                 model_config=model_config,
                 cache_config=cache_config,
                 backend_config=SimpleNamespace(),
                 dist_config=SimpleNamespace(dp=1, world_size=1),
                 misc_config=SimpleNamespace())

    assert not cache_config.enable_prefix_caching


def test_get_rank_cache_block_sizes_uses_worker_local_plans():
    plans = [
        _WorkerCachePlanSizes(target=256, spec=128),
        _WorkerCachePlanSizes(target=256),
        _WorkerCachePlanSizes(target=192, spec=96, memory=64),
    ]

    cache_block_sizes = ExecutorBase._get_rank_cache_block_sizes(plans)

    assert cache_block_sizes == [384, 256, 352]


def test_uni_executor_prepares_named_worker_cache_plan_sizes():
    executor = object.__new__(UniExecutor)
    cache_config = object()
    spec_cache_config = object()
    calls = []

    def build_cache_plans(received_cache_config, received_spec_cache_config):
        calls.append((received_cache_config, received_spec_cache_config))
        return 256, 128, 64

    executor.model_agent = SimpleNamespace(build_cache_plans=build_cache_plans)

    cache_block_sizes = executor._prepare_worker_cache_plans(cache_config, spec_cache_config)

    assert cache_block_sizes == [
        _WorkerCachePlanSizes(target=256, spec=128, memory=64),
    ]
    assert calls == [(cache_config, spec_cache_config)]


def test_validate_memdecode_configs_rejects_specdecode():
    executor = object.__new__(ExecutorBase)
    executor.misc_config = SimpleNamespace(
        memdecode_config=SimpleNamespace(memory_model_config=SimpleNamespace()))
    executor.specdecode_config = SimpleNamespace()

    with pytest.raises(ValueError, match='MemDecode and speculative decoding cannot be enabled together.'):
        executor._validate_memdecode_configs()


def test_validate_memdecode_configs_rejects_state_cache_mismatch():
    executor = object.__new__(ExecutorBase)
    executor.model_config = SimpleNamespace(states_shapes=[])
    executor.misc_config = SimpleNamespace(
        memdecode_config=SimpleNamespace(memory_model_config=SimpleNamespace(states_shapes=[(1, 2, 3)])))
    executor.specdecode_config = None

    with pytest.raises(ValueError, match='Base and memory model must both use SSM state caches or both not use them.'):
        executor._validate_memdecode_configs()


def test_update_num_gpu_blocks_can_be_limited_by_non_spec_rank():
    executor = object.__new__(ExecutorBase)
    executor.dist_config = SimpleNamespace(attn_tp=2)
    executor.cache_config = CacheConfig(max_batches=1,
                                        block_size=64,
                                        num_cpu_blocks=0,
                                        num_gpu_blocks=0,
                                        cache_max_entry_count=1.0)
    spec_cache_config = CacheConfig(max_batches=1, block_size=64, num_cpu_blocks=0, num_gpu_blocks=0)

    cache_block_sizes = [
        _WorkerCachePlanSizes(target=256, spec=256),
        _WorkerCachePlanSizes(target=256),
    ]
    executor._update_num_gpu_blocks([2048, 768], cache_block_sizes, spec_cache_config)

    assert executor.cache_config.num_gpu_blocks == 3
    assert spec_cache_config.num_gpu_blocks == 3


def test_get_state_cache_mem_uses_prefix_cache_state_budget():
    executor = object.__new__(ExecutorBase)
    state_shapes = [((2, ), torch.float32)]
    executor.cache_config = CacheConfig(max_batches=4,
                                        block_size=64,
                                        num_cpu_blocks=0,
                                        num_gpu_blocks=0,
                                        states_shapes=state_shapes,
                                        prefix_cache_state_budget=3)

    mem = executor._get_state_cache_mem()

    expected_num_state_caches = 4 + 2 + 3
    expected_mem = StateCacheEngine.get_state_slot_nbytes(state_shapes) * expected_num_state_caches
    assert executor.cache_config.num_state_caches == expected_num_state_caches
    assert mem == expected_mem


def test_get_mem_state_cache_mem_uses_memory_model_state_specs():
    executor = object.__new__(ExecutorBase)
    state_specs = [StateCacheSpec('memory_state', (96, ), torch.float32, layer_ids=[1, 3])]
    state_shapes = [(spec.shape, spec.dtype) for spec in state_specs]
    memory_model_config = SimpleNamespace(states_shapes=state_shapes, state_cache_specs=state_specs)
    executor.cache_config = CacheConfig(max_batches=1,
                                        block_size=64,
                                        num_cpu_blocks=0,
                                        num_gpu_blocks=0,
                                        num_state_caches=2)
    executor.misc_config = SimpleNamespace(
        memdecode_config=SimpleNamespace(memory_model_config=memory_model_config))

    mem = executor._get_mem_state_cache_mem()

    expected = StateCacheEngine.get_state_slot_nbytes(state_shapes, state_specs=state_specs) * 2
    assert mem == expected


def test_get_state_cache_mem_keeps_ssm_prefix_cache_enabled_without_extra_budget():
    executor = object.__new__(ExecutorBase)
    state_shapes = [((2, ), torch.float32)]
    executor.cache_config = CacheConfig(max_batches=4,
                                        block_size=64,
                                        num_cpu_blocks=0,
                                        num_gpu_blocks=0,
                                        states_shapes=state_shapes,
                                        enable_prefix_caching=True,
                                        prefix_cache_state_budget=0)

    executor._get_state_cache_mem()

    assert executor.cache_config.num_state_caches == 4 + 2
    assert executor.cache_config.enable_prefix_caching


def test_get_state_cache_mem_keeps_budgeted_ssm_prefix_cache_enabled():
    executor = object.__new__(ExecutorBase)
    state_shapes = [((2, ), torch.float32)]
    executor.cache_config = CacheConfig(max_batches=4,
                                        block_size=64,
                                        num_cpu_blocks=0,
                                        num_gpu_blocks=0,
                                        states_shapes=state_shapes,
                                        enable_prefix_caching=True,
                                        prefix_cache_state_budget=2)

    executor._get_state_cache_mem()

    assert executor.cache_config.num_state_caches == 4 + 2 + 2
    assert executor.cache_config.enable_prefix_caching


def test_get_state_cache_mem_leaves_non_ssm_prefix_cache_enabled():
    executor = object.__new__(ExecutorBase)
    executor.cache_config = CacheConfig(max_batches=4,
                                        block_size=64,
                                        num_cpu_blocks=0,
                                        num_gpu_blocks=0,
                                        enable_prefix_caching=True,
                                        prefix_cache_state_budget=0)

    mem = executor._get_state_cache_mem()

    assert mem == 0
    assert executor.cache_config.enable_prefix_caching


@pytest.mark.parametrize(('save_first', 'interval'), [(False, 0), (True, 0), (True, 64), (False, 64)])
def test_build_cache_config_carries_prefix_cache_policy(save_first, interval):
    engine_config = PytorchEngineConfig(max_batch_size=4,
                                        prefix_cache_state_budget=3,
                                        enable_prefix_caching=True,
                                        prefill_save_alignment=256,
                                        prefix_cache_decode_save_first=save_first,
                                        prefix_cache_decode_state_interval=interval)

    cache_config = ConfigBuilder.build_cache_config(engine_config)

    assert cache_config.prefix_cache_state_budget == 3
    assert cache_config.prefill_save_alignment == 256
    assert cache_config.prefix_cache_decode_save_first == save_first
    assert cache_config.prefix_cache_decode_state_interval == interval
    assert cache_config.state_lookup_alignment == (64 if interval else 256)
    assert not cache_config.enable_decode_checkpoints
    cache_config.states_shapes = [((2,), torch.float32)]
    assert cache_config.enable_decode_checkpoints == (save_first or interval > 0)
    cache_config.enable_prefix_caching = False
    assert not cache_config.enable_decode_checkpoints


def test_engine_config_rejects_unaligned_prefix_cache_decode_state_interval():
    with pytest.raises(AssertionError):
        PytorchEngineConfig(max_batch_size=4, prefix_cache_decode_state_interval=96)


def test_runtime_size_includes_replayssm_scratch_before_kv_sizing(monkeypatch):
    monkeypatch.setattr(ExecutorBase, '_get_replayssm_workspace_size', lambda self: 1 << 20)
    executor = object.__new__(ExecutorBase)
    executor.model_config = SimpleNamespace(mla_index_topk=None, vocab_size=100)
    executor.cache_config = SimpleNamespace(cache_max_entry_count=1.0, max_prefill_token_num=16,
                                            max_batches=2, dcp=1)
    executor.specdecode_config = None
    free = 4 << 20
    remaining = executor._reserve_runtime_mem([free], [_WorkerCachePlanSizes(target=1024)], None)
    assert remaining == [free - (1 << 20) - (16 + 2 * 2) * 100 * 2]


def test_replayssm_log_does_not_attribute_auxiliary_state_to_ring(monkeypatch):
    from lmdeploy.pytorch.consts import GDN_CONV_STATE_CACHE_NAME, GDN_REPLAY_CHECKPOINT_CACHE_NAME
    messages = []
    monkeypatch.setattr(executor_base.logger, 'info', lambda fmt, *args: messages.append(fmt % args))
    specs = [StateCacheSpec(GDN_CONV_STATE_CACHE_NAME, (2, 4), torch.bfloat16, layer_ids=[0]),
             StateCacheSpec(GDN_REPLAY_CHECKPOINT_CACHE_NAME, (2, 4, 4), torch.float32, layer_ids=[0]),
             StateCacheSpec('auxiliary_kpool_tail', (2, 4), torch.float32, layer_ids=[1])]
    shapes = [(spec.shape, spec.dtype) for spec in specs]
    executor = object.__new__(ExecutorBase)
    executor.cache_config = SimpleNamespace(states_shapes=shapes, num_state_caches=3, compact_state_capacity=None)
    executor.model_config = SimpleNamespace(state_cache_specs=specs, enable_replayssm=True,
                                            model_paradigm='ar',
                                            replayssm_buffer_len=16)
    total = executor._get_state_cache_mem()
    slot = StateCacheEngine.get_state_slot_nbytes(shapes, state_specs=specs)
    base_slot = StateCacheEngine.get_state_slot_nbytes(shapes[:2], state_specs=specs[:2])
    assert total == slot * 3
    assert f'non_base_state_bytes_per_slot={slot - base_slot}' in messages[0]
    assert ' ring_bytes_per_slot=' not in messages[0]


@pytest.mark.parametrize('channelwise', [False, True], ids=['gdn', 'kda'])
def test_workspace_budget_bounds_all_retained_capacities(channelwise):
    from lmdeploy.pytorch.config import StateCacheSpec
    from lmdeploy.pytorch.consts import (
        GDN_REPLAY_BETA_CACHE_NAME,
        GDN_REPLAY_G_CACHE_NAME,
        GDN_REPLAY_RAW_K_CACHE_NAME,
        GDN_REPLAY_RAW_V_CACHE_NAME,
    )
    from lmdeploy.pytorch.kernels.cuda.gated_delta_replayssm_spec import make_gdn_replayssm_spec_workspace

    h, hv, ring, k, v, layers = 2, 4, 16, 128, 64, 3
    shapes = [(hv, ring, v), (h, ring, k), (hv, ring, k) if channelwise else (hv, ring), (hv, ring)]
    dtypes = [torch.bfloat16, torch.bfloat16, torch.float32, torch.float32]
    names = [GDN_REPLAY_RAW_V_CACHE_NAME, GDN_REPLAY_RAW_K_CACHE_NAME,
             GDN_REPLAY_G_CACHE_NAME, GDN_REPLAY_BETA_CACHE_NAME]
    tensors = [torch.empty(1, *shape, dtype=dtype, device='meta') for shape, dtype in zip(shapes, dtypes)]
    state = SimpleNamespace(checkpoint=torch.empty(1, hv, v, k, device='meta'), cursor=SimpleNamespace(R=ring),
                            raw_v_ring=tensors[0], raw_k_ring=tensors[1], g_ring=tensors[2], beta_ring=tensors[3])
    config = SimpleNamespace(enable_replayssm=True, model_paradigm='ar_spec', state_cache_specs=[
        StateCacheSpec(name, shape, dtype, layer_ids=list(range(layers)))
        for name, shape, dtype in zip(names, shapes, dtypes)])
    actual = sum(((t.numel() * t.element_size() + 511) // 512) * 512 * layers
                 for capacity in (1, 2, 4, 8)
                 for t in make_gdn_replayssm_spec_workspace(state, capacity))
    executor = object.__new__(ExecutorBase)
    executor.model_config = config
    executor.cache_config = SimpleNamespace(max_batches=5)
    assert executor._get_replayssm_workspace_size() == actual
    config.model_paradigm = 'ar'
    assert executor._get_replayssm_workspace_size() == 0


def test_workspace_rejects_incomplete_enabled_spec_schema():
    import pytest


    config = SimpleNamespace(enable_replayssm=True, model_paradigm='ar_spec', state_cache_specs=[])
    executor = object.__new__(ExecutorBase)
    executor.model_config = config
    executor.cache_config = SimpleNamespace(max_batches=8)
    with pytest.raises(ValueError, match='all four raw-history'):
        executor._get_replayssm_workspace_size()
    config.enable_replayssm = False
    assert executor._get_replayssm_workspace_size() == 0


@pytest.mark.parametrize('option', ['prefill_save_alignment', 'prefix_cache_decode_state_interval'])
def test_checkpoint_alignment_uses_effective_block_size(option):
    def use_128_token_blocks(config):
        config.block_size = config.kernel_block_size = 128

    cache = ConfigBuilder.build_cache_config(PytorchEngineConfig(
        enable_prefix_caching=True, prefix_cache_decode_save_first=True, **{option: 192}))
    model = SimpleNamespace(sliding_window=None, states_shapes=[((2,), torch.float32)], is_gated_delta=False,
                            update_cache_config_func=use_128_token_blocks)
    executor = ExecutorBase('', model, cache, None, DistConfig(), SimpleNamespace(memdecode_config=None))
    with pytest.raises(ValueError, match=f'{option} must be a multiple of block_size'):
        executor.update_configs()


@pytest.mark.parametrize('device, stateful, save_first', [
    ('cuda', True, True),
    ('ascend', True, False),
    ('cuda', False, True),
])
def test_decode_store_last_only_requires_compact_layout_at_startup(device, stateful, save_first):
    cache = CacheConfig(max_batches=1, block_size=64, num_cpu_blocks=0, num_gpu_blocks=16, device_type=device,
                        enable_prefix_caching=True, prefix_cache_decode_save_first=save_first,
                        prefix_cache_decode_store_last_only=True, migration_backend=MigrationBackend.Mooncake,
                        kv_transfer_config=KVTransferConfig(kv_connector='MooncakeStoreConnector',
                                                           kv_role='kv_producer'))
    model = SimpleNamespace(sliding_window=None, states_shapes=[((2,), torch.float32)] if stateful else [])
    if not stateful:
        # The executor normalizes a stateless model's zero capacity to no layout.
        cache.compact_state_capacity = SSMStateCapacity(0, 0)
    with pytest.raises(ValueError, match='--prefix-cache-decode-store-last-only requires the compact state layout'):
        ExecutorBase('', model, cache, None, DistConfig(), SimpleNamespace(memdecode_config=None), device_type=device)


@pytest.mark.parametrize(('device', 'stateful', 'options', 'unsupported'), [
    pytest.param('ascend', True, dict(enable_prefix_caching=True, prefix_cache_decode_save_first=True),
                 True, id='local-save-first'),
    pytest.param('ascend', True, dict(role=EngineRole.Decode, prefix_cache_decode_state_interval=64,
                                      kv_transfer_config=KVTransferConfig(kv_connector='MooncakeStoreConnector',
                                                                          kv_role='kv_producer')),
                 True, id='store-only-interval'),
    pytest.param('ascend', True, dict(enable_prefix_caching=True, role=EngineRole.Prefill,
                                      prefix_cache_decode_save_first=True), True, id='aligned-prefill'),
    pytest.param('ascend', True, dict(enable_prefix_caching=True, role=EngineRole.Prefill,
                                      prefix_cache_decode_state_interval=64), False, id='prefill-interval'),
    pytest.param('ascend', False, dict(enable_prefix_caching=True, prefix_cache_decode_save_first=True),
                 False, id='stateless'),
    pytest.param('ascend', True, dict(prefix_cache_decode_state_interval=64), False, id='no-cache'),
    pytest.param('cuda', True, dict(enable_prefix_caching=True, prefix_cache_decode_save_first=True),
                 False, id='cuda'),
])
def test_decode_snapshot_backend_checked_before_cache_planning(device, stateful, options, unsupported, monkeypatch):
    cache = CacheConfig(max_batches=1, block_size=64, num_cpu_blocks=0, num_gpu_blocks=16, device_type=device,
                        migration_backend=MigrationBackend.Mooncake, **options)
    model = SimpleNamespace(sliding_window=None, states_shapes=[((2,), torch.float32)] if stateful else [],
                            is_gated_delta=False, update_cache_config_func=None, use_flash_mla=False, k_head_dim=128)
    executor = ExecutorBase('', model, cache, None, DistConfig(), SimpleNamespace(memdecode_config=None),
                            device_type=device)

    class CachePlanningReached(Exception):
        pass

    def stop_before_planning(*args):
        raise CachePlanningReached

    monkeypatch.setattr(executor, '_prepare_worker_cache_plans', stop_before_planning)
    if unsupported:
        with pytest.raises(NotImplementedError, match='AscendCacheBackend.*decode state checkpoints'):
            executor.update_configs()
    else:
        with pytest.raises(CachePlanningReached):
            executor.update_configs()
