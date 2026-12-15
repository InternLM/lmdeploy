# Copyright (c) OpenMMLab. All rights reserved.
"""PR-C1b-ii unified block pool routing, sizing, and e2e anchors (DESIGN v8).

Covers the three-state ``LMDEPLOY_UNIFIED_POOL`` router (§3.7), the executor
sizing split (§3.6: zero state-memory deduction, zero-block aware floor, pinned
rounding), and the single-backing-pool Scheme A contract on real
``CacheEngine``/``StateCacheEngine`` instances, including the §3.5 poison
regression (garbage in every unaddressed byte must not change greedy output).

The AR (width=1) poison parity runs the width=1 ring exactly like the
committed PR-C1b-i dual-run anchor (eager decode only supports
``max_seqlen_q == 1``). The spec (width>1) ring is covered by
``test_single_backing_pool_poison_regression_spec_width`` through the FA3
speculative decode path (``FA3Impl._decoding_speculative``) whenever a FA3
build is available.
"""
import math
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch import envs
from lmdeploy.pytorch.config import CacheConfig, ModelConfig, SSMStateCapacity, StateCacheSpec
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.executor.base import ExecutorBase, _WorkerCachePlanSizes
from lmdeploy.pytorch.paging.block_pool.geometry import (build_unified_pool_geometry, derive_state_families,
                                                        validate_state_capacity_for_pool)
from lmdeploy.pytorch.paging.block_pool.routing import ELIGIBLE_UNIFIED_POOL_MODELS, resolve_unified_pool_eligibility

# ---------------------------------------------------------------------------
# Shared fixtures.
# ---------------------------------------------------------------------------

KV_PAGE_BYTES = 16384  # one layer of (64, 2, 32) bf16 k/v
CONV_SHAPE, REC_SHAPE = (1, 512, 3), (1, 4, 64, 64)
BLOCK_BYTES, PAGES_PER_BLOCK = 32768, 2


def _state_specs():
    return [
        StateCacheSpec('state_0', CONV_SHAPE, torch.bfloat16, family='conv'),
        StateCacheSpec('state_1', REC_SHAPE, torch.bfloat16, family='rec'),
    ]


def _unified_model_config(**extra):
    config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type='qwen3_5'),
        llm_config=None,
        model_paradigm='ar',
        state_cache_is_indexed=True,
        state_cache_specs=_state_specs(),
        states_shapes=[(CONV_SHAPE, torch.bfloat16), (REC_SHAPE, torch.bfloat16)],
        enable_replayssm=False,
        sliding_window=-1,
        num_layers=1,
        k_head_dim=32,
        vocab_size=128,
        use_flash_mla=False,
        mla_index_topk=None,
        reserve_dsa_score_workspace=False,
        is_gated_delta=False,
        update_cache_config_func=None,
        prefix_caching_unsupported_reason=None,
    )
    for key, value in extra.items():
        setattr(config, key, value)
    return config


def _spec_decode(method, draft_states=(), draft_specs=()):
    return SimpleNamespace(method=method,
                          model_config=SimpleNamespace(states_shapes=list(draft_states),
                                                       state_cache_specs=list(draft_specs)))


def _routing_config(model_type='qwen3_5', **cache_extra):
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type=model_type),
        llm_config=None,
        model_paradigm='ar',
        state_cache_is_indexed=True,
        state_cache_specs=[SimpleNamespace(name='state_0', family='conv'),
                           SimpleNamespace(name='state_1', family='rec')],
        enable_replayssm=False,
    )
    cache_config = SimpleNamespace(window_size=-1,
                                   num_cpu_blocks=0,
                                   num_gpu_blocks=0,
                                   enable_replayssm=False,
                                   use_mooncake_store=False,
                                   kv_transfer_config=None,
                                   role=EngineRole.Hybrid,
                                   compact_state_capacity=SimpleNamespace())
    for key, value in cache_extra.items():
        setattr(model_config if key in ('enable_replayssm', 'model_paradigm', 'state_cache_is_indexed',
                                        'state_cache_specs') else cache_config, key, value)
    return model_config, cache_config


def _route(*args, **kwargs):
    kwargs.setdefault('mode', 'auto')
    return resolve_unified_pool_eligibility(*args, **kwargs)


# ---------------------------------------------------------------------------
# Routing matrix (DESIGN §3.7): off / auto / all over model families and
# hard exclusions.
# ---------------------------------------------------------------------------


def test_eligible_models_frozenset():
    assert ELIGIBLE_UNIFIED_POOL_MODELS == frozenset({'qwen3_5', 'qwen3_next', 'glm5_next'})


@pytest.mark.parametrize('model_type', ['qwen3_5', 'qwen3_next', 'glm5_next'])
def test_auto_eligible_families(model_type, monkeypatch):
    monkeypatch.setattr(envs, 'sparse_mla_backend', 'tilelang')
    enabled, reason = _route(*_routing_config(model_type))
    assert enabled, reason
    assert reason == f'eligible ({model_type}, mode=auto)'


@pytest.mark.parametrize('model_type', ['qwen3_5_moe', 'deepseek_v4', 'intern_s2_preview', 'llama', 'qwen3'])
def test_auto_rejects_non_v1_model_families(model_type):
    enabled, reason = _route(*_routing_config(model_type))
    assert not enabled
    assert f'model_type={model_type!r} not in v1 unified pool models' == reason


def test_off_mode_short_circuits_everything():
    for config in (_routing_config(), _routing_config('qwen3_5_moe')):
        enabled, reason = resolve_unified_pool_eligibility(*config, mode='off')
        assert not enabled
        assert reason == 'LMDEPLOY_UNIFIED_POOL=off'


def test_all_mode_raises_on_excluded_config():
    with pytest.raises(ValueError, match='LMDEPLOY_UNIFIED_POOL=all cannot enable unified pool'):
        _route(*_routing_config('deepseek_v4'), mode='all')
    with pytest.raises(ValueError, match='cannot enable unified pool'):
        _route(*_routing_config(window_size=8), mode='all')


def test_all_mode_accepts_eligible_config(monkeypatch):
    monkeypatch.setattr(envs, 'sparse_mla_backend', 'tilelang')
    enabled, reason = _route(*_routing_config('glm5_next'), mode='all')
    assert enabled, reason


def test_rejects_draft_engine_memdecode_and_replayssm():
    model_config, cache_config = _routing_config()
    assert _route(model_config, cache_config, is_draft_model=True) == (False, 'draft engine excluded')
    assert _route(model_config, cache_config, memdecode_config=SimpleNamespace()) == (False, 'memdecode excluded')
    model_config.enable_replayssm = True
    assert _route(model_config, cache_config) == (False, 'ReplaySSM excluded in v1')
    model_config.enable_replayssm = False
    cache_config.enable_replayssm = True
    assert _route(model_config, cache_config) == (False, 'ReplaySSM excluded in v1')


def test_rejects_non_cuda_device():
    assert _route(*_routing_config(), device_type='cpu') == (False, "device_type='cpu' requires cuda")


def test_rejects_sliding_window_cpu_paging_and_negative_blocks():
    assert _route(*_routing_config(window_size=8)) == \
        (False, 'sliding window (non-DefaultBlockManager) excluded')
    assert _route(*_routing_config(num_cpu_blocks=4)) == (False, 'CPU KV paging unsupported in unified mode')
    assert _route(*_routing_config(num_gpu_blocks=-3)) == (False, 'negative num_gpu_blocks')


def test_rejects_store_kv_transfer_and_pd_until_pr_d():
    assert _route(*_routing_config(use_mooncake_store=True)) == \
        (False, 'Mooncake Store temporarily excluded until PR-D')
    transfer = SimpleNamespace(is_kv_transfer_instance=True)
    assert _route(*_routing_config(kv_transfer_config=transfer)) == \
        (False, 'kv_transfer temporarily excluded until PR-D')
    assert _route(*_routing_config(role=EngineRole.Prefill)) == \
        (False, 'PD disaggregation temporarily excluded until PR-D')


@pytest.mark.parametrize('method', ['eagle', 'eagle3', 'deepseek_mtp', 'hy3_mtp'])
def test_rejects_spec_methods_outside_v1_matrix(method):
    model_config, cache_config = _routing_config()
    enabled, reason = _route(model_config, cache_config, specdecode_config=_spec_decode(method))
    assert not enabled
    assert method in reason and 'spec matrix' in reason


def test_accepts_stateless_v1_spec_methods():
    model_config, cache_config = _routing_config()
    for method in ('qwen3_5_mtp', 'dflash', 'dspark'):
        enabled, reason = _route(model_config, cache_config, specdecode_config=_spec_decode(method))
        assert enabled, reason


def test_rejects_stateful_spec_draft():
    draft_states = [((2, ), torch.float32)]
    enabled, reason = _route(*_routing_config(), specdecode_config=_spec_decode('qwen3_5_mtp', draft_states))
    assert not enabled
    assert reason == 'unified pool requires a stateless spec draft'


def test_glm5_next_sparse_backend_matrix(monkeypatch):
    monkeypatch.setattr(envs, 'sparse_mla_backend', 'tilelang')
    enabled, _reason = _route(*_routing_config('glm5_next'))
    assert enabled
    monkeypatch.setattr(envs, 'sparse_mla_backend', 'flashmla')
    enabled, reason = _route(*_routing_config('glm5_next'))
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 9:
        assert not enabled
        assert 'tilelang' in reason
    else:  # SM90+ may run the FlashMLA sparse decode.
        assert enabled, reason


def test_rejects_dllm_missing_indexed_specs_and_capacity():
    enabled, reason = _route(*_routing_config(model_paradigm='dllm'))
    assert not enabled
    assert "paradigm='dllm' excluded" == reason
    model_config, cache_config = _routing_config(state_cache_is_indexed=False)
    assert _route(model_config, cache_config) == \
        (False, 'model does not declare indexed compact state specs')
    model_config, cache_config = _routing_config(state_cache_specs=[SimpleNamespace(name='s0')])
    assert _route(model_config, cache_config) == (False, 'state_cache_specs missing family declaration')
    model_config, cache_config = _routing_config()
    cache_config.compact_state_capacity = None
    assert _route(model_config, cache_config) == (False, 'compact_state_capacity required')


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError, match="must be one of \\('off', 'auto', 'all'\\)"):
        _route(*_routing_config(), mode='bogus')


# ---------------------------------------------------------------------------
# Executor sizing integration (DESIGN §3.6): the unified pool equals what off
# mode spends on KV plus its separate state pool, floors to whole unified
# blocks, and pins round down with a clean error.
# ---------------------------------------------------------------------------


class _SizingExecutor(ExecutorBase):
    """ExecutorBase with stubbed workers: one rank, fixed plan sizes."""

    def __init__(self, model_config, cache_config, plan_sizes, free_mems=((10 << 20), )):
        self._plan_sizes = plan_sizes
        self._free_mems = list(free_mems)
        super().__init__('',
                         model_config,
                         cache_config,
                         SimpleNamespace(),
                         SimpleNamespace(dp=1, world_size=1),
                         SimpleNamespace(memdecode_config=None, empty_init=False),
                         device_type='cuda')

    def gather_free_mem(self):
        return self._free_mems

    def _prepare_worker_cache_plans(self, cache_config, spec_cache_config=None):
        return [self._plan_sizes] if isinstance(self._plan_sizes, _WorkerCachePlanSizes) else list(self._plan_sizes)

    def set_cache_config(self, cache_config, spec_cache_config=None):
        pass

    def set_model_config(self, model_config, spec_model_config=None):
        pass


def _update_configs_with_env(monkeypatch, executor, mode):
    monkeypatch.setattr(envs, 'unified_pool_mode', mode)
    executor.update_configs()
    return executor


def _legacy_stateful_cache_config(**extra):
    cache_config = CacheConfig(max_batches=2, block_size=64, num_cpu_blocks=0, num_gpu_blocks=0)
    for key, value in extra.items():
        setattr(cache_config, key, value)
    return cache_config


def _unified_cache_config(**extra):
    cache_config = _legacy_stateful_cache_config()
    capacity = SSMStateCapacity.from_cache_config(cache_config, 1)
    cache_config.compact_state_capacity = capacity
    for key, value in extra.items():
        setattr(cache_config, key, value)
    return cache_config


UNIFIED_STATE_BYTES = 4 * 35840  # off-mode state pool: num_state_caches(4) x aligned conv(3072)+rec(32768) slot


def _unified_plan(page_bytes=KV_PAGE_BYTES, spec_bytes=0):
    """Worker plan as ``build_cache_plans`` reports it in compact mode."""
    return _WorkerCachePlanSizes(page_bytes, spec_bytes, compact_state=UNIFIED_STATE_BYTES)


def _expected_free_mem(executor):
    """Mirror _reserve_runtime_mem arithmetic for the fixed stub inputs."""
    runtime = int((executor.cache_config.max_prefill_token_num + executor.cache_config.max_batches * 2)
                  * executor.model_config.vocab_size * 2)
    return [free_mem - runtime for free_mem in executor._free_mems]


def _has_cuda():
    return torch.cuda.is_available()


@pytest.mark.skipif(not _has_cuda(), reason='backend layout meta build requires the CUDA backend')
def test_unified_sizing_absorbs_off_state_pool_and_beats_off(monkeypatch):
    from lmdeploy.pytorch.backends.selector import init_backend

    init_backend('cuda')
    page_bytes, spec_bytes = KV_PAGE_BYTES, 0

    # Off mode: legacy stateful pool reserves a separate state cache first.
    off_model = _unified_model_config(state_cache_specs=[], state_cache_is_indexed=False)
    off_cache = _legacy_stateful_cache_config()
    executor = _update_configs_with_env(monkeypatch, _SizingExecutor(off_model, off_cache,
                                                                     _WorkerCachePlanSizes(page_bytes)), 'off')
    assert executor.cache_config.unified_pool_enabled is False
    assert executor.cache_config.unified_pool_geometry is None
    state_bytes = executor.cache_config.num_state_caches * 35840  # aligned conv (3072) + rec (32768) slot
    # Off mode deducts the state pool BEFORE the cache_max_entry_count ratio.
    free = _expected_free_mem(executor)[0]
    off_available = int((free - state_bytes) * executor.cache_config.cache_max_entry_count)
    off_blocks = off_available // page_bytes
    assert executor.cache_config.num_gpu_blocks == off_blocks

    # Unified mode: the shared pool is the off KV budget PLUS the off state pool
    # (state now lives inside it), floored to whole unified blocks after the
    # zero block. A bare ``free * ratio`` was only ~20% larger and let state
    # starve small budgets (L3 saturation gate).
    unified_model = _unified_model_config()
    unified_cache = _unified_cache_config()
    executor = _update_configs_with_env(
        monkeypatch, _SizingExecutor(unified_model, unified_cache, _unified_plan(page_bytes, spec_bytes)), 'auto')
    ratio = executor.cache_config.cache_max_entry_count
    available = int((free - UNIFIED_STATE_BYTES) * ratio) + UNIFIED_STATE_BYTES
    cache_config = executor.cache_config
    assert cache_config.unified_pool_enabled is True
    geom = cache_config.unified_pool_geometry
    assert geom is not None and geom.unified
    assert (geom.block_bytes, geom.pages_per_block) == (BLOCK_BYTES, PAGES_PER_BLOCK)
    expected_pages = ((available - BLOCK_BYTES) // BLOCK_BYTES) * PAGES_PER_BLOCK
    assert cache_config.num_gpu_blocks == expected_pages
    assert cache_config.num_gpu_blocks > off_blocks
    assert cache_config.num_gpu_blocks % PAGES_PER_BLOCK == 0
    assert geom.num_gpu_blocks == cache_config.num_gpu_blocks
    assert geom.kv_base_offset_bytes == BLOCK_BYTES  # Scheme A zero block
    assert [f.pool_family for f in geom.state_family_specs] == ['state_unit_conv', 'state_unit_rec']


@pytest.mark.skipif(not _has_cuda(), reason='backend layout meta build requires the CUDA backend')
def test_unified_sizing_floors_mid_block(monkeypatch):
    from lmdeploy.pytorch.backends.selector import init_backend

    init_backend('cuda')
    # 32768 extra free bytes land mid-unified-block after the ratio, the state
    # pool add-back and the zero block deduction; the page count must not grow
    # past the floor.
    executor = _update_configs_with_env(
        monkeypatch,
        _SizingExecutor(_unified_model_config(), _unified_cache_config(), _unified_plan(),
                        free_mems=((10 << 20) + BLOCK_BYTES, )), 'auto')
    free = _expected_free_mem(executor)[0]
    ratio = executor.cache_config.cache_max_entry_count
    available = int((free - UNIFIED_STATE_BYTES) * ratio) + UNIFIED_STATE_BYTES
    expected_pages = ((available - BLOCK_BYTES) // BLOCK_BYTES) * PAGES_PER_BLOCK
    assert executor.cache_config.num_gpu_blocks == expected_pages
    assert executor.cache_config.num_gpu_blocks % PAGES_PER_BLOCK == 0


@pytest.mark.skipif(not _has_cuda(), reason='backend layout meta build requires the CUDA backend')
def test_unified_pinned_num_gpu_blocks_rounds_and_raises(monkeypatch):
    from lmdeploy.pytorch.backends.selector import init_backend

    init_backend('cuda')

    # Pinned below one unified block: ValueError naming B/页 and the original value.
    executor = _SizingExecutor(_unified_model_config(), _unified_cache_config(num_gpu_blocks=1), _unified_plan())
    with pytest.raises(ValueError, match=r'num_gpu_blocks=1.*B/页=2'):
        _update_configs_with_env(monkeypatch, executor, 'auto')

    # Pinned between one and two unified blocks fails the minimum block count.
    executor = _SizingExecutor(_unified_model_config(), _unified_cache_config(num_gpu_blocks=5), _unified_plan())
    with pytest.raises(ValueError, match='unified blocks'):
        _update_configs_with_env(monkeypatch, executor, 'auto')

    # Pinned above the memory budget is rejected instead of silently resized.
    executor = _SizingExecutor(_unified_model_config(), _unified_cache_config(num_gpu_blocks=1 << 24),
                               _unified_plan())
    with pytest.raises(RuntimeError, match='exceeds the unified pool memory budget'):
        _update_configs_with_env(monkeypatch, executor, 'auto')

    # A clean pin survives unchanged (rounded value already a multiple).
    executor = _update_configs_with_env(
        monkeypatch,
        _SizingExecutor(_unified_model_config(), _unified_cache_config(num_gpu_blocks=8), _unified_plan()), 'auto')
    assert executor.cache_config.num_gpu_blocks == 8
    assert executor.cache_config.unified_pool_geometry.num_unified_blocks == 5

    # Non-uniform rank page bytes are rejected.
    executor = _SizingExecutor(
        _unified_model_config(), _unified_cache_config(),
        [_unified_plan(), _unified_plan(2 * KV_PAGE_BYTES)],
        free_mems=((10 << 20), (10 << 20)))
    with pytest.raises(ValueError, match='agree on the target KV page bytes'):
        _update_configs_with_env(monkeypatch, executor, 'auto')


# ---------------------------------------------------------------------------
# Single backing pool, zero block, and poison regression on real engines.
# ---------------------------------------------------------------------------

KV_PAGES, NUM_UNIFIED_BLOCKS, UNITS, BLOCK = 8, 19, 32, 64
FAMILIES = ('state_unit_conv', 'state_unit_rec')
PROMPT = torch.tensor([[3, 17, 5, 23, 11, 29, 7, 31, 13, 2, 19, 9, 27, 15, 21, 33] * 4], device='cuda')[:, :64]
TOK = PROMPT.numel()


def _tiny_hf():
    from transformers import Qwen3_5Config, Qwen3_5TextConfig

    text = Qwen3_5TextConfig(
        hidden_size=128, intermediate_size=256, vocab_size=128, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=64, linear_key_head_dim=32,
        linear_value_head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
        layer_types=['linear_attention', 'full_attention'], attn_output_gate=True,
        num_experts=1, num_experts_per_tok=1, moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_meta_moe_blocks=1, num_blocks=1, mtp_num_hidden_layers=1)
    return Qwen3_5Config(architectures=['Qwen3_5ForConditionalGeneration'], text_config=text.to_dict())


def _tiny_qwen35_model():
    """Real tiny Qwen3.5 with explicit, deterministic weights."""
    from lmdeploy.pytorch.model_inputs import BuildModelContext, StepContextManager
    from lmdeploy.pytorch.models.patch import build_model_context
    from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5ForConditionalGeneration

    hf = _tiny_hf()
    torch.manual_seed(42)
    ctx = BuildModelContext(language_model_only=True, state_cache_is_indexed=True)
    with build_model_context(ctx):
        model = Qwen3_5ForConditionalGeneration(hf, StepContextManager(ctx), dtype=torch.bfloat16, device='cuda')
    model = model.cuda().eval()
    with torch.inference_mode():
        for param in model.parameters():
            if param.dtype.is_floating_point:
                param.copy_(torch.randn(param.shape, device='cuda') * (0.02 if param.dim() > 1 else 1.0))
    model_config = ModelConfig.from_hf_config(hf, hf, dtype='bfloat16', enable_replayssm=False, num_spec_tokens=3)
    return model, model_config


def _build_init_tensors(model_config):
    conv_spec, rec_spec = model_config.state_cache_specs
    gen = torch.Generator(device='cuda').manual_seed(11)
    conv_init = torch.randn(UNITS, *conv_spec.shape, device='cuda', dtype=conv_spec.dtype, generator=gen) * 0.1
    rec_init = torch.randn(UNITS, *rec_spec.shape, device='cuda', dtype=rec_spec.dtype, generator=gen) * 0.05
    k_init = torch.randn(KV_PAGES, BLOCK, 2, 64, device='cuda', dtype=torch.bfloat16, generator=gen) * 0.1
    v_init = torch.randn_like(k_init)
    for init in (conv_init, rec_init, k_init, v_init):
        init[0].zero_()
    return conv_init, rec_init, k_init, v_init


def _apply_init(raw_pool, engines, conv_init, rec_init, k_init, v_init):
    """Copy deterministic init values into every addressed byte range."""
    conv_view = engines['state'].named_state_caches['state_0']
    rec_view = engines['state'].named_state_caches['state_1']
    table = engines['table']
    with torch.inference_mode():
        for slot in range(1, UNITS):
            conv_view[table.physical(slot)['state_unit_conv']].copy_(conv_init[slot])
            rec_view[table.physical(slot)['state_unit_rec']].copy_(rec_init[slot])
        k_view, v_view = engines['cache'].gpu_cache[0]
        k_view[1:KV_PAGES].copy_(k_init[1:])
        v_view[1:KV_PAGES].copy_(v_init[1:])


def _build_unified_engines(model_config, poison):
    """One raw pool -> real StateCacheEngine + CacheEngine (Scheme A)."""
    from lmdeploy.pytorch.backends.selector import init_backend

    init_backend('cuda')
    from lmdeploy.pytorch.engine.cache_engine import CacheEngine, StateCacheEngine
    from lmdeploy.pytorch.engine.cache_engine.layout import PageMajorBlockCacheLayout
    from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
    from lmdeploy.pytorch.engine.cache_engine.state import SSMStatePlan
    from lmdeploy.pytorch.engine.cache_engine.unified_guards import (assert_num_gpu_blocks_page_semantics,
                                                                     assert_zero_block_reservation)
    from lmdeploy.pytorch.paging.state_translation import StateTranslationTable

    cache_config = CacheConfig(max_batches=30, block_size=BLOCK, num_cpu_blocks=0,
                               num_gpu_blocks=(NUM_UNIFIED_BLOCKS - 1), num_reserved_gpu_blocks=1)
    cache_config.unified_pool_enabled = True
    capacity = SSMStateCapacity.from_cache_config(cache_config, 1)
    cache_config.compact_state_capacity = capacity
    assert capacity.num_units == UNITS
    compact_plan = SSMStatePlan.from_model_config(model_config, capacity)
    block_cache_plan = build_block_cache_plan(model_config, cache_config, 1)
    page_bytes = block_cache_plan.logical_block_nbytes
    state_families = derive_state_families(model_config.state_cache_specs)
    geom = build_unified_pool_geometry(page_bytes, state_families, cache_config.num_gpu_blocks)
    assert geom.num_unified_blocks == NUM_UNIFIED_BLOCKS
    validate_state_capacity_for_pool(capacity, geom)
    cache_config.unified_pool_geometry = geom

    pm_layout = PageMajorBlockCacheLayout(block_cache_plan.tensor_specs,
                                          num_layers=model_config.num_layers,
                                          kv_base_offset_bytes=geom.block_bytes,
                                          block_bytes=geom.block_bytes)
    raw_pool, gpu_alloc = pm_layout.allocate_with_backing(cache_config.num_gpu_blocks, 'cuda')

    # Scheme A single-pool contract.
    assert_zero_block_reservation(raw_pool, gpu_alloc, block_bytes=geom.block_bytes,
                                  num_reserved_gpu_blocks=cache_config.num_reserved_gpu_blocks)
    assert_num_gpu_blocks_page_semantics(
        cache_config.num_gpu_blocks,
        kv_view_pages=cache_config.num_gpu_blocks * block_cache_plan.kernel_blocks_per_logical_block,
        kernel_blocks_per_logical_block=block_cache_plan.kernel_blocks_per_logical_block,
        pages_per_unified_block=geom.pages_per_block,
        unified_mode=True)
    kv_pool = gpu_alloc.pools[0].tensor
    assert raw_pool.numel() == geom.block_bytes + kv_pool.numel() * kv_pool.element_size()
    assert kv_pool.data_ptr() == raw_pool.data_ptr() + geom.block_bytes

    if poison:
        # DESIGN §3.5: garbage in every byte of blocks >= 1 (including the
        # reserved KV page 0 dummy sink); block 0 stays all-zero.
        raw_pool[geom.block_bytes:].fill_(0x55)
        assert torch.count_nonzero(raw_pool[:geom.block_bytes]) == 0

    state_engine = StateCacheEngine(cache_config, model_config, compact_plan=compact_plan,
                                    unified_raw_pool=raw_pool, unified_geometry=geom)
    cache_engine = CacheEngine(cache_config, block_cache_plan=block_cache_plan, gpu_allocation=gpu_alloc)

    # Zero duplicate owning bytes; family views share the raw pool storage.
    assert state_engine.allocation.nbytes == 0
    assert state_engine.unit_allocation.pools == ()
    assert state_engine.auxiliary_allocation.pools == ()
    assert state_engine.allocation.tensor_views
    for view in state_engine.allocation.tensor_views:
        assert view.untyped_storage().data_ptr() == raw_pool.untyped_storage().data_ptr()

    # Per-family translation table over the geometry (blocks after the KV prefix).
    table = StateTranslationTable(UNITS, FAMILIES)
    binds = [dict() for _ in range(UNITS)]
    first_block = 1 + KV_PAGES
    for family in state_families:
        per_block = geom.slots_per_block(family.pool_family)
        family_blocks = math.ceil((UNITS - 1) / per_block)
        for slot in range(1, UNITS):
            binds[slot][family.pool_family] = geom.slot_unit_id(family.pool_family,
                                                                first_block + (slot - 1) // per_block,
                                                                (slot - 1) % per_block)
        first_block += family_blocks
    assert first_block <= NUM_UNIFIED_BLOCKS
    for slot in range(1, UNITS):
        table.bind(slot, binds[slot])
    table.check_invariants()

    return {
        'raw': raw_pool,
        'geom': geom,
        'cache': cache_engine,
        'state': state_engine,
        'table': table,
        'cache_config': cache_config,
    }


def _logical_meta(bank, source, width):
    from lmdeploy.pytorch.compact_state import SSMStateMetadata
    from lmdeploy.pytorch.kernels.cuda.compact_state import select_compact_state_ids

    inputs, outputs = select_compact_state_ids(bank, source, width)
    return SSMStateMetadata.identical(FAMILIES, bank, inputs, outputs)


def _translate(run, meta):
    from lmdeploy.pytorch.compact_state import SSMStateMetadata

    family0 = meta.family(0)
    state = torch.stack([run['table'].translate_tensor(fam, family0.state_ids.cpu()) for fam in FAMILIES])
    inputs = torch.stack([run['table'].translate_tensor(fam, family0.input_state_ids.cpu()) for fam in FAMILIES])
    outputs = torch.stack([run['table'].translate_tensor(fam, family0.output_state_ids.cpu()) for fam in FAMILIES])
    return SSMStateMetadata(FAMILIES, state.cuda().contiguous(), inputs.cuda().contiguous(),
                            outputs.cuda().contiguous())


def _translate_prefill(run, plan):
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata

    if plan.checkpoint_ids is None:
        return plan
    rows = [run['table'].translate_tensor(fam, plan.checkpoint_ids[0].cpu()) for fam in FAMILIES]
    return SSMPrefillMetadata(plan.cu_seqlens.cpu(), plan.seq_idx.cpu(), plan.chunk_indices.cpu(),
                              plan.chunk_offsets.cpu(), plan.is_init_token.cpu(), torch.stack(rows).contiguous(),
                              plan.checkpoint_offsets.cpu())


def _make_inputs(run, *, decode, bank, source, prefill_plan=None, chunked=(False, False, False), lengths=None,
                 history=0, ids=None):
    from lmdeploy.pytorch.model_inputs import ModelInputs

    width = bank.shape[1] - 1
    q_len = width if decode else sum(lengths)
    default_ids = PROMPT[:, -q_len:] if decode else PROMPT[:, :q_len]
    inputs = ModelInputs(
        input_ids=ids if ids is not None else default_ids,
        seq_length=torch.full((1, ), q_len, device='cuda'),
        history_lengths=torch.tensor([TOK if decode else history], device='cuda'),
        block_offsets=torch.tensor([[1, 2, 3, 4]], device='cuda'),
        num_ignored_history=torch.zeros(1, device='cuda', dtype=torch.long),
        is_decoding=decode,
        max_q_seqlen=q_len,
        max_kv_seqlen=TOK + 8,
        sum_kv_seqlen=TOK + 8,
        state_offsets=torch.tensor([1000], device='cuda'),
        ssm_state_meta=_translate(run, _logical_meta(bank, source, width)))
    if prefill_plan is not None:
        inputs.ssm_prefill_meta = _translate_prefill(run, prefill_plan).to_device('cuda')
    inputs.is_chunk, inputs.is_first_chunk, inputs.is_last_chunk = chunked
    return inputs


def _forward(run, model, model_config, inputs):
    from lmdeploy.pytorch.engine.model_agent.agent import model_forward

    output = model_forward(model, inputs, model_config, run['cache'], run['state'])
    return output['hidden_states']


def _run_greedy(model, model_config, run, conv_init, rec_init, k_init, v_init, steps=6):
    """Chunked prefill + ``steps`` AR width=1 greedy decode steps."""
    _apply_init(run, {'state': run['state'], 'cache': run['cache'], 'table': run['table']}, conv_init, rec_init,
                k_init, v_init)
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata

    outputs = []
    bank1 = torch.arange(2, device='cuda')[None] + 1
    source1 = torch.ones(1, device='cuda', dtype=torch.long)
    plan1 = SSMPrefillMetadata.from_lengths([32], [0], checkpoint_ids=[[5], [5]], checkpoint_offsets=[32])
    in1 = _make_inputs(run, decode=False, bank=bank1, source=source1, prefill_plan=plan1,
                       chunked=(True, True, False), lengths=[32], history=0)
    outputs.append(_forward(run, model, model_config, in1))
    bank2 = torch.tensor([[5, 6]], device='cuda')
    source2 = torch.tensor([5], device='cuda')
    plan2 = SSMPrefillMetadata.from_lengths([32], [32])
    in2 = _make_inputs(run, decode=False, bank=bank2, source=source2, prefill_plan=plan2,
                       chunked=(True, False, True), lengths=[32], history=32)
    outputs.append(_forward(run, model, model_config, in2))

    tokens = []
    cur_bank = torch.arange(2, device='cuda')[None] + 5
    cur_source = torch.tensor([5], device='cuda')
    for _ in range(steps):
        logits = _forward(run, model, model_config,
                          _make_inputs(run, decode=True, bank=cur_bank, source=cur_source, history=TOK))
        token = int(logits[0, -1].float().argmax(-1))
        tokens.append(token)
        nxt = torch.tensor([[token % 20 + 6, token % 20 + 7]], device='cuda')
        cur_bank = nxt.contiguous()
        cur_source = cur_bank[:, :1].reshape(-1).contiguous()
    return outputs, tokens


def _run_spec_ring(model, model_config, run, conv_init, rec_init, k_init, v_init, width, spec_calls):
    """Chunked prefill + six width=``width`` FA3 speculative decode steps.

    Identical ring shape to ``_run_greedy`` except each decode step feeds
    ``width`` queries (accepted token + draft tokens) through a bank of
    ``width + 1`` private slots: the step consumes slot ``s`` and plans its
    ``width`` next states into slots ``s+1 .. s+width``, then the ring
    rebinding continues from the last planned slot as if every draft was
    accepted. All reads stay on slots this ring wrote, so any poison leak
    through the strided unified-pool views must flip the outputs.
    """
    del spec_calls[:]
    _apply_init(run, {'state': run['state'], 'cache': run['cache'], 'table': run['table']}, conv_init, rec_init,
                k_init, v_init)
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata

    outputs = []
    bank1 = torch.arange(2, device='cuda')[None] + 1
    source1 = torch.ones(1, device='cuda', dtype=torch.long)
    plan1 = SSMPrefillMetadata.from_lengths([32], [0], checkpoint_ids=[[5], [5]], checkpoint_offsets=[32])
    in1 = _make_inputs(run, decode=False, bank=bank1, source=source1, prefill_plan=plan1,
                       chunked=(True, True, False), lengths=[32], history=0)
    outputs.append(_forward(run, model, model_config, in1))
    bank2 = torch.tensor([[5, 6]], device='cuda')
    source2 = torch.tensor([5], device='cuda')
    plan2 = SSMPrefillMetadata.from_lengths([32], [32])
    in2 = _make_inputs(run, decode=False, bank=bank2, source=source2, prefill_plan=plan2,
                       chunked=(True, False, True), lengths=[32], history=32)
    outputs.append(_forward(run, model, model_config, in2))
    torch.cuda.synchronize()
    assert spec_calls == [], 'prefill must not take the speculative decode path'

    steps = 6
    tokens = []
    source = 5
    cur_ids = torch.cat([PROMPT[:, -1:], 40 + 7 * torch.arange(1, width, device='cuda')[None]], dim=1)
    for _ in range(steps):
        bank = torch.arange(width + 1, device='cuda')[None] + source
        inputs = _make_inputs(run, decode=True, bank=bank, source=torch.tensor([source], device='cuda'),
                              history=TOK, ids=cur_ids)
        hidden = _forward(run, model, model_config, inputs)
        assert hidden.shape[:2] == (1, width)
        outputs.append(hidden)
        token = int(hidden[0, -1].float().argmax(-1))
        tokens.append(token)
        source += width
        cur_ids = (token + 7 * torch.arange(width, device='cuda')[None]) % model_config.vocab_size
    # Every one of this ring's decode steps ran FA3 speculative decoding with
    # exactly ``width`` queries; prefill never entered this path. Without
    # this guard the ring could silently fall back to eager/triton decoding
    # and lose its coverage value.
    assert spec_calls == [width] * steps
    return outputs, tokens


@pytest.mark.skipif(not _has_cuda(), reason='CUDA is required')
@pytest.mark.parametrize('width', [2, 4])
@torch.inference_mode()
def test_single_backing_pool_poison_regression_spec_width(width, monkeypatch):
    """Width>1 speculative decode poison parity over the unified pool.

    The ar_spec FA3 path (``FA3Impl._decoding_speculative``) serves every
    decode step from the strided page-major KV views and the translated
    compact state ids of the single backing pool: garbage in unaddressed
    bytes must not leak into the multi-token query reads (DESIGN §3.5).
    """
    pytest.importorskip('flash_attn_interface')
    from lmdeploy.pytorch.backends.cuda.attention import use_fa3
    if not use_fa3:
        pytest.skip('FlashAttention-3 is not available for speculative decoding')
    from lmdeploy.pytorch.backends.cuda.attention.fa3 import FA3Impl

    spec_calls = []
    original = FA3Impl._decoding_speculative

    def counting_speculative(self, query, k_cache, v_cache, attn_metadata, max_q_seqlen, **kwargs):
        spec_calls.append(max_q_seqlen)
        return original(self, query, k_cache, v_cache, attn_metadata, max_q_seqlen, **kwargs)

    monkeypatch.setattr(FA3Impl, '_decoding_speculative', counting_speculative)

    model, model_config = _tiny_qwen35_model()
    conv_init, rec_init, k_init, v_init = _build_init_tensors(model_config)

    clean = _build_unified_engines(model_config, poison=False)
    poisoned = _build_unified_engines(model_config, poison=True)
    assert torch.count_nonzero(poisoned['raw'][clean['geom'].block_bytes:]) > 0

    clean_out, clean_tokens = _run_spec_ring(model, model_config, clean, conv_init, rec_init, k_init, v_init,
                                             width, spec_calls)
    poison_out, poison_tokens = _run_spec_ring(model, model_config, poisoned, conv_init, rec_init, k_init, v_init,
                                               width, spec_calls)

    # Exact token parity and bit-exact hidden states across clean vs
    # poisoned pools, prefills and decodes alike.
    assert poison_tokens == clean_tokens
    for clean_hidden, poison_hidden in zip(clean_out, poison_out):
        torch.testing.assert_close(poison_hidden, clean_hidden, rtol=0, atol=0)

    # Block 0 stays all-zero after every forward in both pools.
    block_bytes = clean['geom'].block_bytes
    assert torch.count_nonzero(clean['raw'][:block_bytes]) == 0
    assert torch.count_nonzero(poisoned['raw'][:block_bytes]) == 0


@pytest.mark.skipif(not _has_cuda(), reason='CUDA is required')
@torch.inference_mode()
def test_single_backing_pool_zero_block_and_poison_regression():
    """One raw pool backs KV and state views; poison never leaks into reads."""
    model, model_config = _tiny_qwen35_model()
    conv_init, rec_init, k_init, v_init = _build_init_tensors(model_config)

    clean = _build_unified_engines(model_config, poison=False)
    poisoned = _build_unified_engines(model_config, poison=True)
    assert torch.count_nonzero(poisoned['raw'][clean['geom'].block_bytes:]) > 0

    clean_out, clean_tokens = _run_greedy(model, model_config, clean, conv_init, rec_init, k_init, v_init)
    poison_out, poison_tokens = _run_greedy(model, model_config, poisoned, conv_init, rec_init, k_init, v_init)

    # Exact greedy token parity and bit-exact hidden states: no unaddressed
    # poison byte was ever read (DESIGN §3.5 mask completeness).
    assert poison_tokens == clean_tokens
    assert len(set(clean_tokens)) > 0
    for clean_hidden, poison_hidden in zip(clean_out, poison_out):
        torch.testing.assert_close(poison_hidden, clean_hidden, rtol=0, atol=0)

    # Block 0 stays all-zero after every forward in both pools.
    block_bytes = clean['geom'].block_bytes
    assert torch.count_nonzero(clean['raw'][:block_bytes]) == 0
    assert torch.count_nonzero(poisoned['raw'][:block_bytes]) == 0

    # The 8th write entry: repurposing memset hits only the target block.
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    agent = object.__new__(BaseModelAgent)
    agent.unified_raw_pool = poisoned['raw']
    agent.cache_config = poisoned['cache_config']
    block_one_snapshot = poisoned['raw'][block_bytes:2 * block_bytes].clone()
    agent.zero_unified_blocks([2])
    assert torch.count_nonzero(poisoned['raw'][2 * block_bytes:3 * block_bytes]) == 0
    assert torch.count_nonzero(poisoned['raw'][:block_bytes]) == 0
    assert torch.equal(poisoned['raw'][block_bytes:2 * block_bytes], block_one_snapshot)
    with pytest.raises(ValueError, match='block 0 is the permanent zero block'):
        agent.zero_unified_blocks([0])
    with pytest.raises(ValueError, match='outside the allocatable range'):
        agent.zero_unified_blocks([poisoned['geom'].num_unified_blocks])
    agent.unified_raw_pool = None
    with pytest.raises(ValueError, match='requires an enabled unified block pool'):
        agent.zero_unified_blocks([1])


@pytest.mark.skipif(not _has_cuda(), reason='CUDA is required')
def test_unified_copy_decode_slots_copies_per_family_strided_views():
    """Unified decode-checkpoint freeze copies each family using its distinct
    gcd-strided physical source/destination ids without touching masked rows
    or Block 0."""
    from lmdeploy.pytorch.consts import FAMILY_STATE_UNIT_CONV, FAMILY_STATE_UNIT_REC

    model, model_config = _tiny_qwen35_model()
    del model
    env = _build_unified_engines(model_config, poison=False)
    geom = env['geom']
    state_engine = env['state']
    conv_view, rec_view = state_engine.state_caches

    conv_src = geom.slot_unit_id(FAMILY_STATE_UNIT_CONV, 2, 0)
    conv_dst = geom.slot_unit_id(FAMILY_STATE_UNIT_CONV, 2, 1)
    conv_skip = geom.slot_unit_id(FAMILY_STATE_UNIT_CONV, 2, 2)
    rec_src = geom.slot_unit_id(FAMILY_STATE_UNIT_REC, 3, 0)
    rec_dst = geom.slot_unit_id(FAMILY_STATE_UNIT_REC, 4, 0)
    rec_skip = geom.slot_unit_id(FAMILY_STATE_UNIT_REC, 5, 0)
    assert conv_src != rec_src and conv_dst != rec_dst

    conv_payload = torch.randn_like(conv_view[conv_src])
    rec_payload = torch.randn_like(rec_view[rec_src])
    conv_view[conv_src].copy_(conv_payload)
    rec_view[rec_src].copy_(rec_payload)
    conv_view[conv_skip].fill_(11.0)
    rec_view[rec_skip].fill_(22.0)

    # Per-family plan shape [2 + 2*F, N]: row, boundary, src_conv, dst_conv, src_rec, dst_rec.
    plan = torch.tensor(
        [[0, 0], [64, 128], [conv_src, conv_src], [conv_dst, conv_skip], [rec_src, rec_src], [rec_dst, rec_skip]],
        dtype=torch.int64,
        device='cuda',
    )
    copy_mask = torch.tensor([True, False], dtype=torch.bool, device='cuda')
    state_engine.copy_decode_slots(plan, copy_mask)
    torch.cuda.synchronize()

    assert torch.equal(conv_view[conv_dst], conv_payload)
    assert torch.equal(rec_view[rec_dst], rec_payload)
    assert torch.equal(conv_view[conv_skip], torch.full_like(conv_view[conv_skip], 11.0))
    assert torch.equal(rec_view[rec_skip], torch.full_like(rec_view[rec_skip], 22.0))
    assert torch.count_nonzero(env['raw'][:geom.block_bytes]) == 0
