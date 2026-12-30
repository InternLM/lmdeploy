# Copyright (c) OpenMMLab. All rights reserved.
"""DFlash2 target-only piecewise graph admission and request rebinding."""
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.messages import KVTransferConfig, PytorchEngineConfig, SpeculativeConfig
from lmdeploy.pytorch import envs
from lmdeploy.pytorch.backends.cuda import attention, kpool
from lmdeploy.pytorch.backends.cuda.graph_runner import piecewise, runner
from lmdeploy.pytorch.backends.cuda.graph_runner.standard import StandardDecoderPiecewiseGraphRuntime
from lmdeploy.pytorch.backends.cuda.step_metadata import CudaStepMetaPlan
from lmdeploy.pytorch.backends.graph_runner import prefill_preparation_scope
from lmdeploy.pytorch.config import BackendConfig, CacheConfig, DistConfig, SSMStateCapacity
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
from lmdeploy.pytorch.models import glm5_next
from lmdeploy.pytorch.spec_decode import config as spec_config


def _dist(dp=4, ep=8):
    return DistConfig(dp=dp, ep=ep, tp=ep // dp)


def _cache():
    return CacheConfig(16, 64, 0, 256, enable_prefix_caching=True, prefix_cache_state_budget=16,
                       cudagraph_capture_batch_sizes=[1, 8, 16])


@pytest.fixture(params=[4, 8])
def config(monkeypatch, tmp_path, request):
    dist = _dist(request.param)
    draft = SimpleNamespace(model_config=SimpleNamespace(
        hf_config=SimpleNamespace(architectures=['DFlash2DraftModel'], head_dim=128)), cache_config=_cache())
    draft.cache_config.enable_prefix_caching = False
    monkeypatch.setattr(spec_config.SpecDecodeConfig, 'from_config', lambda **kw: draft)
    monkeypatch.setattr(attention, '_enable_fa3', lambda *args: True)
    return dict(target_model='sage', speculative_config=SpeculativeConfig(
        method='dflash', model=str(tmp_path), num_speculative_tokens=7),
        engine_config=PytorchEngineConfig(dp=dist.dp, ep=8, tp=dist.attn_tp, piecewise_cudagraph_max_tokens=8192),
        cache_config=_cache(), dist_config=dist)


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('adaptive', [False, True])
@pytest.mark.parametrize('backend', ['default', 'deepgemm_mega_moe'])
def test_target_opt_in(config, enabled, adaptive, backend):
    config['engine_config'].moe_backend = backend
    config['speculative_config'].enable_adaptive_verification = adaptive
    if not enabled:
        config['engine_config'].piecewise_cudagraph_max_tokens = None
    result = spec_config.build_specdecode_config(**config)
    assert config['cache_config'].dflash2_piecewise is enabled
    assert not result.cache_config.dflash2_piecewise
    assert config['cache_config'].cudagraph_capture_batch_sizes == result.cache_config.cudagraph_capture_batch_sizes


@pytest.mark.parametrize('adaptive', [False, True])
def test_piecewise_rejects_lora_before_cache_sizing(config, adaptive):
    engine = config['engine_config']
    config['speculative_config'].enable_adaptive_verification = adaptive
    engine.adapters = {'lora': 'path'}
    with pytest.raises(ValueError, match='piecewise.*LoRA'):
        spec_config.build_specdecode_config(**config)
    assert not config['cache_config'].dflash2_piecewise

    # LoRA alone and an empty adapter map with PCG remain valid.
    cap = engine.piecewise_cudagraph_max_tokens
    engine.piecewise_cudagraph_max_tokens = None
    spec_config.build_specdecode_config(**config)
    assert not config['cache_config'].dflash2_piecewise
    engine.piecewise_cudagraph_max_tokens = cap
    engine.adapters = {}
    spec_config.build_specdecode_config(**config)
    assert config['cache_config'].dflash2_piecewise


@pytest.mark.parametrize('transfer,allowed', [
    (None, True),
    ({}, True),
    (KVTransferConfig(), True),
    ({'kv_connector': 'MooncakeStoreConnector', 'kv_role': 'kv_both'}, False),
], ids=['none', 'empty-dict', 'empty-config', 'active-store'])
def test_piecewise_kv_transfer(config, transfer, allowed):
    engine = replace(config['engine_config'], enable_prefix_caching=True, kv_transfer_config=transfer)
    config['engine_config'] = engine
    config['cache_config'] = ConfigBuilder.build_cache_config(engine)
    with nullcontext() if allowed else pytest.raises(ValueError, match='piecewise'):
        spec_config.build_specdecode_config(**config)
    assert config['cache_config'].dflash2_piecewise is allowed


@pytest.mark.parametrize('owner,field,value,error', [
    ('engine', 'device_type', 'cpu', 'piecewise'),
    ('engine', 'eager_mode', True, 'piecewise'),
    ('engine', 'enable_microbatch', True, 'microbatch'),
    ('engine', 'enable_replayssm', True, 'ReplaySSM'),
    ('engine', 'enable_return_routed_experts', True, 'piecewise'),
    ('engine', 'moe_backend', 'unsupported', 'piecewise'),
    ('cache', 'enable_prefix_caching', False, 'piecewise'),
    ('cache', 'num_cpu_blocks', 1, 'paging'),
    ('cache', 'role', EngineRole.Prefill, 'PD'),
    ('dist', 'moe_tp', 2, 'piecewise'),
    ('dist', 'dcp', 2, 'dcp'),
    ('speculative', 'num_speculative_tokens', 3, 'piecewise'),
])
def test_reject_unsupported_modes(config, owner, field, value, error):
    setattr(config[owner + '_config'], field, value)
    with pytest.raises(ValueError, match=error):
        spec_config.build_specdecode_config(**config)
    assert not config['cache_config'].dflash2_piecewise


def test_four_gpu_piecewise_requires_dp4(config):
    tp = config['dist_config'].attn_tp
    config['dist_config'] = DistConfig(dp=4 // tp, ep=4, tp=tp)
    config['engine_config'] = replace(config['engine_config'], dp=4 // tp, ep=4, tp=tp)
    with nullcontext() if tp == 1 else pytest.raises(ValueError, match='piecewise'):
        spec_config.build_specdecode_config(**config)
    assert config['cache_config'].dflash2_piecewise == (tp == 1)


def _runner(monkeypatch, cap=8192, prefill=8192, dp=4, ep=8):
    obj = object.__new__(runner.CUDAGraphRunner)
    model = glm5_next.Glm5NextForConditionalGeneration.__new__(glm5_next.Glm5NextForConditionalGeneration)
    torch.nn.Module.__init__(model)
    op = SimpleNamespace(supports_piecewise_cuda_graph=lambda: True, enable_piecewise_cuda_graph=lambda: None)
    model.ctx_mgr = SimpleNamespace(backend_step_meta_plan=CudaStepMetaPlan((), (), implementations=(op,)))
    obj.cache_config = _cache()
    obj.cache_config.max_prefill_token_num = prefill
    obj.cache_config.dflash2_piecewise = True
    obj._piecewise_graph_manager = runner._make_piecewise_graph_manager(
        model, SimpleNamespace(dist_config=_dist(dp, ep)), obj.cache_config,
        BackendConfig(eager_mode=False, piecewise_cudagraph_max_tokens=cap))
    obj.enable_graph = lambda **kw: True
    obj._forward_full_graph = lambda **kw: 'full'
    obj._forward_eager = lambda **kw: 'eager'
    monkeypatch.setattr(runner, '_update_deepep_mode', lambda context: None)
    context = SimpleNamespace(is_decoding=False, global_is_decoding=lambda: False, is_dummy=False,
                              enable_microbatch=False, local_adapter_ids=None, dp_meta=None,
                              q_seqlens=torch.tensor([96]))
    obj.ctx_mgr = SimpleNamespace(current_context=lambda: context)
    return obj, context


def _inputs(rows):
    return dict(input_ids=torch.zeros(1, rows, dtype=torch.long), position_ids=torch.arange(rows)[None],
                attn_metadata=SimpleNamespace(block_offsets=torch.zeros(1, 1, dtype=torch.int32)),
                return_input_embeds=True, kpool_all_fit=False, inputs_embeds=None)


def test_ascend_prefill_ignores_cuda_kpool_under_transfer_to_npu(monkeypatch):
    """The Ascend compatibility shim reports is_cuda on NPU tensors."""
    import sys

    class NpuTensor(torch.Tensor):
        is_cuda = True
        device = SimpleNamespace(type='npu')

    model = glm5_next.Glm5NextModel.__new__(glm5_next.Glm5NextModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(hc_mult=4, linear_conv_kernel_dim=4, index_kpool=4, index_topk=64)
    model.kpool_meta_builder = kpool.CudaKPoolMetadata(4, 64, lambda: None)
    model.gated_delta_meta_builder = lambda *args: None
    model.layers = torch.nn.ModuleList()
    model.norm = torch.nn.Identity()
    calls = []
    monkeypatch.setitem(sys.modules, 'lmdeploy.pytorch.backends.ascend.kpool',
                        SimpleNamespace(build_pool_key_metadata=lambda *args: calls.append(args)))
    meta = SimpleNamespace(is_decoding=False, max_kv_seq_len=3)
    embeds = torch.zeros(1, 3, 4).as_subclass(NpuTensor)
    model(None, None, [], meta, torch.tensor([0]), inputs_embeds=embeds)
    assert calls == [(meta, 3, 4, 64)]


def _profile_mixed_av(monkeypatch, dp, adapters=None, cap=8192, batches=None):
    from lmdeploy.pytorch import model_inputs
    from lmdeploy.pytorch.spec_decode.packed_verification import PackedVerification
    from lmdeploy.pytorch.strategies.ar_spec.model_inputs import ARSpecModelInputsStrategy

    obj, context = _runner(monkeypatch, cap=cap, dp=dp)
    obj.cache_config.cudagraph_capture_batch_sizes = batches
    manager = obj._piecewise_graph_manager
    runtime = manager._runtime
    replays = []
    probes = []

    def build(key, inputs, *_):
        static = runtime._make_bucket_inputs(inputs, key)

        def replay(bind, frame_inputs):
            static[0].fill_(-1)
            bind(static)
            replays.append(key.token_bucket)

        graph = SimpleNamespace(replay_with_input_binder=replay)
        plan = SimpleNamespace(graph=graph, descriptor=key, output_buffers={'hidden_states': static[0]})
        return piecewise.PiecewiseGraphBuild(plan, None)

    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: None)
    monkeypatch.setattr(runtime, 'warmup', lambda *args: None)
    monkeypatch.setattr(runtime, 'build', build)
    for rows in obj.get_prefill_warmup_token_sizes():
        if rows > 128:
            continue
        inputs = _inputs(rows)
        manager.prepare(manager.get_piecewise_graph_descriptor(context, inputs), inputs)

    agent = SimpleNamespace(patched_model=obj, adapters=adapters, cache_config=obj.cache_config,
                            device='cpu', dist_config=_dist(dp),
                            model_config=SimpleNamespace(vocab_size=32, hf_config=SimpleNamespace()),
                            inputs_strategy=ARSpecModelInputsStrategy(7), make_dummy_meta=None)
    monkeypatch.setattr(model_inputs, 'get_backend', lambda: SimpleNamespace(update_step_context=lambda ctx: ctx))
    monkeypatch.setattr(model_inputs.DPMeta, 'build', staticmethod(lambda n, counts: model_inputs.DPMeta()))
    policy = PackedVerification(8)

    def measure(agent, query, overrides):
        batch = query.dp_meta.dp_batches[0]
        packed = query.packed_q_lengths is not None
        probes.append((batch, packed))
        context = model_inputs.StepContext.new(query, agent.model_config, agent.cache_config)
        obj.ctx_mgr.current_context = lambda: context
        kwargs = _inputs(query.input_ids.numel())
        result = obj(**dict(kwargs, input_ids=query.input_ids, position_ids=context.position_ids))
        if result == 'eager':
            return query.input_ids.numel() / batch if packed else float(batch)
        torch.testing.assert_close(result['hidden_states'], query.input_ids)
        return float(17 - batch)

    monkeypatch.setattr(policy, '_measure_target', measure)
    policy._warmup_mixed_target(agent, sorted(obj.get_capture_batch_sizes(), reverse=True))
    return policy, replays, probes


@pytest.mark.parametrize('dp,adapters', [(4, None), (8, None), (8, {}), (8, {'lora': 'path'})])
def test_mixed_av_cost_profiles_use_prepared_plans(monkeypatch, dp, adapters):
    import numpy as np

    from lmdeploy.pytorch.spec_decode.packed_verification import _unpadded_budgets

    policy, replays, probes = _profile_mixed_av(monkeypatch, dp, adapters)
    # Default decode grid. Packed verification stays eager even at 112 tokens.
    assert [b for b, packed in probes if packed] == np.repeat([16, 8, 4, 2, 1], 3).tolist()
    assert [b for b, packed in probes if not packed] == [16, 15, 14, 13, 8, 4, 2, 1]
    assert replays == ([] if adapters else [128, 120, 112])
    assert policy.mixed_native[13:17].tolist() == ([13., 14., 15., 16.] if adapters else [13., 3., 2., 1.])
    for batch in (13, 14, 15, 16):
        # Only the first four drafts add expected gain. Native wins only on replay.
        expected = batch + np.minimum(np.arange(7 * batch + 1), 4 * batch)
        budgets = _unpadded_budgets(expected, batch, np.ones(17), policy.mixed_target[batch],
                                    policy.mixed_native[batch])
        assert budgets[batch - 1] == batch * (4 if adapters or batch == 13 else 7)


@pytest.mark.parametrize('cap,batches,replays,prices', [
    (96, None, [], [13., 14., 15., 16.]),
    (104, None, [104], [4., 14., 15., 16.]),
    (119, None, [112], [13., 3., 15., 16.]),
    (128, [16], [128, 120, 112], [13., 3., 2., 1.]),
])
def test_mixed_av_exact_cap_and_custom_grid(monkeypatch, cap, batches, replays, prices):
    # Only an exact, full-width plan can change the price of a native batch.
    policy, actual, _ = _profile_mixed_av(monkeypatch, 8, cap=cap, batches=batches)
    assert actual == replays
    assert policy.mixed_native[13:17].tolist() == prices


@pytest.mark.parametrize('dp,verify_sizes', [(4, [96, 112, 120, 128]), (8, [48, 56, 64, 96, 112, 120, 128])])
def test_mixed_round_and_full_graph_ownership(monkeypatch, dp, verify_sizes):
    obj, context = _runner(monkeypatch, dp=dp)
    sizes = obj.get_prefill_warmup_token_sizes()
    assert sizes == [*verify_sizes, 512, 1024, 2048, 4096, 8192]
    assert obj.get_capture_batch_sizes() == [1, 8, 16]
    manager = obj._piecewise_graph_manager
    runtime = manager._runtime
    events = []
    monkeypatch.setattr(runtime, 'warmup', lambda key, kw: events.append(key.token_bucket))
    monkeypatch.setattr(runtime, 'build', lambda key, *args: piecewise.PiecewiseGraphBuild(key, 'captured'))
    monkeypatch.setattr(runtime, 'replay', lambda key, kw: ('replay', key.token_bucket))
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: object())
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda device: 0)
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda device: 0)
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda: 0)
    obj.device = 'cpu'
    assert obj(**_inputs(128)) == 'eager'
    context.is_dummy = True
    with prefill_preparation_scope():
        for n in reversed(sizes):
            assert obj(**_inputs(n)) == 'captured'
    assert manager.plan_count == len(sizes) and events == sizes[::-1]
    assert obj(**_inputs(128)) == 'eager'
    context.is_dummy = False
    assert obj(**_inputs(8192)) == ('replay', 8192)
    assert obj(**_inputs(8191)) == 'eager'
    assert obj(**_inputs(7680)) == 'eager'
    assert obj(**_inputs(4096)) == ('replay', 4096)
    context.is_chunk_multimodal = True
    assert obj(**_inputs(8192)) == 'eager'
    context.is_chunk_multimodal = False
    context.is_decoding = True
    for n in verify_sizes:
        assert obj(**_inputs(n)) == (('replay', n) if n > 96 else 'eager')
    context.packed_q_lengths = torch.tensor([7] * 16)
    assert obj(**_inputs(112)) == 'eager'
    context.packed_q_lengths = None
    assert obj(**_inputs(119)) == 'eager'
    assert obj(**_inputs(40)) == 'eager'
    for extra in (dict(return_input_embeds=False), dict(kpool_all_fit=True), dict(vision_groups=[{}]),
                  dict(inputs_embeds=torch.empty(1, 128, 1))):
        assert obj(**(_inputs(128) | extra)) == 'eager'
    context.global_is_decoding = lambda: True
    for n in verify_sizes:
        assert obj(**_inputs(n)) == 'full'
    obj.enable_graph = lambda **kw: False
    assert obj(**_inputs(128)) == 'eager'
    context.global_is_decoding = lambda: False
    obj._forward_eager = lambda **kw: pytest.fail('must not repeat state writes')

    def fail(*args):
        raise RuntimeError('state written')

    monkeypatch.setattr(runtime, 'replay', fail)
    with pytest.raises(RuntimeError, match='state written'):
        obj(**_inputs(128))
    manager.reset()
    assert manager.plan_count == 0
    monkeypatch.setattr(runtime, 'build', fail)
    with prefill_preparation_scope(), pytest.raises(RuntimeError, match='state written'):
        obj(**_inputs(128))
    assert manager.plan_count == 0


def test_exact_non_power_of_two_cap(monkeypatch):
    obj, context = _runner(monkeypatch, 5632)
    sizes = obj.get_prefill_warmup_token_sizes()
    assert sizes == [96, 112, 120, 128, 512, 1024, 2048, 4096, 5632]
    for rows in (*sizes, 1536, 5631, 5633):
        desc = obj._get_piecewise_graph_descriptor(context, _inputs(rows))
        assert (desc.token_bucket if desc else None) == (rows if rows in sizes else None)


@pytest.mark.parametrize('dp,small', [(4, []), (8, [48, 56, 64])])
def test_cap_and_tiny_decode_guard(monkeypatch, dp, small):
    obj, context = _runner(monkeypatch, 119, dp=dp)
    assert obj.get_prefill_warmup_token_sizes() == [*small, 96, 112, 119]
    obj, context = _runner(monkeypatch, 16, dp=dp)
    assert obj._get_piecewise_graph_descriptor(context, _inputs(16)) is not None
    context.is_decoding = True
    assert obj._get_piecewise_graph_descriptor(context, _inputs(16)) is None


def _executor(cap, prefill, dp=4):
    from lmdeploy.pytorch.engine.executor.base import ExecutorBase

    executor = object.__new__(ExecutorBase)
    executor.dist_config = _dist(dp)
    executor.cache_config = _cache()
    executor.cache_config.num_gpu_blocks = 0
    executor.cache_config.dflash2_piecewise = True
    executor.cache_config.max_prefill_token_num = prefill
    executor.backend_config = BackendConfig(piecewise_cudagraph_max_tokens=cap)
    executor.model_config = SimpleNamespace(
        hidden_size=4096, vocab_size=128000, enable_replayssm=False,
        hf_config=SimpleNamespace(text_config=SimpleNamespace(
            hc_mult=4, linear_attn_config=dict(num_heads=64, head_dim=128))))
    executor.specdecode_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=['DFlash2DraftModel'])),
        target_layer_ids=[1, 3, 5], num_speculative_tokens=7)
    return executor


@pytest.mark.parametrize('dp', [4, 8])
@pytest.mark.parametrize('cap,prefill', [(16384, 16384), (8192, 16384), (16384, 8192), (64, 8192), (119, 8192),
                                        (128, 8192)])
def test_retained_pools_match_runner_buckets(monkeypatch, dp, cap, prefill):
    obj, _ = _runner(monkeypatch, cap, prefill, dp)
    sizes = obj.get_prefill_warmup_token_sizes()
    if cap == prefill == 16384:
        extra = [48, 56, 64] if dp == 8 else []
        assert sizes == [*extra, 96, 112, 120, 128, 512, 1024, 2048, 4096, 8192, 16384]
    if cap == 64:
        assert sizes == ([48, 56, 64] if dp == 8 else [64])
    executor = _executor(cap, prefill, dp)
    reserved = executor._get_dflash2_runtime_size(prefill)
    executor.cache_config.dflash2_piecewise = False
    transient = executor._get_dflash2_runtime_size(prefill)
    assert transient == 2 * prefill * 3 * 4096 * 2 + 16 * 7 * 128000 * 8
    # All four residual streams, FP32 conversion, intermediates, embeddings,
    # outputs and three feature taps with concatenation. Round per pool.
    segment = 2 << 20
    # TP1 adds six BF16 projection widths and doubles the KDA bridge.
    width_bytes = 64 if dp == 8 else 52
    expected = sum(max(32 << 20, ((n * (4096 * width_bytes + 16) + segment - 1) // segment) * segment) + (24 << 20)
                   for n in sizes)
    expected += max(sizes) * 4096 * (4 if dp == 8 else 3) * 2
    assert reserved - transient == expected
    executor.specdecode_config.model_config.hf_config.architectures = ['OtherDraft']
    assert executor._get_dflash2_runtime_size(prefill) == 0


@pytest.mark.parametrize('cap,pool_mib,bridge_mib', [(8192, 3840, 192), (16384, 7706, 384)])
def test_five_tap_glm_graph_budget_covers_h200_pools(monkeypatch, cap, pool_mib, bridge_mib):
    monkeypatch.setattr(envs, 'skip_warmup', False)
    executor = _executor(cap, cap)
    executor.specdecode_config.target_layer_ids = [1, 3, 5, 7, 9]
    # Sum the corresponding H200 private segments from the dense sweep,
    # shared bridges and an allowance for driver overhead per plan.
    obj, _ = _runner(monkeypatch, cap, cap)
    plan_count = len(obj.get_prefill_warmup_token_sizes())
    assert executor._get_dflash2_piecewise_size(cap) >= (pool_mib + bridge_mib + 20 * plan_count) << 20


@pytest.mark.parametrize('enabled', [False, True])
def test_dflash2_trims_idle_segments_between_synchronized_plans(monkeypatch, enabled):
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    agent = object.__new__(BaseModelAgent)
    agent.rank = 1
    agent.dist_config = SimpleNamespace(dp=1)
    agent.cache_config = SimpleNamespace(dflash2_piecewise=enabled)
    agent._make_prefill_warmup_inputs = lambda batch, tokens: tokens
    events = []
    agent._forward_impl = events.append
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: events.append('sync'))
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: events.append('trim'))
    agent._warmup_prefill([16384, 12288, 8192, 7680, 4096])
    expected = [16384, 'sync', 12288, 'sync', 'trim', 8192, 'sync', 7680, 'sync', 'trim', 4096, 'sync']
    assert events == [event for event in expected if enabled or event != 'trim']


def test_piecewise_memory_reserved_before_cache_sizing():
    from lmdeploy.pytorch.engine.executor.base import _WorkerCachePlanSizes

    executor = _executor(16384, 16384)
    cache = executor.cache_config
    plans = [_WorkerCachePlanSizes(target=2 << 20, spec=1 << 20)] * 2
    free = [80 << 30, 10 << 30]
    remaining = executor._reserve_runtime_mem(free, plans, None)
    assert cache.max_prefill_token_num == 8192
    expected = executor._get_dflash2_runtime_size(8192) + (8192 + 32) * 128000 * 2
    assert remaining == [value - expected for value in free]
    executor._update_num_gpu_blocks(remaining, plans, None)
    assert cache.num_gpu_blocks == int(min(remaining) * cache.cache_max_entry_count) // (3 << 20)
    cache.num_gpu_blocks = min(remaining) // (3 << 20) + 1
    with pytest.raises(RuntimeError, match='Explicit KV'):
        executor._update_num_gpu_blocks(remaining, plans, None)


@pytest.mark.parametrize('dp', [4, 8])
@pytest.mark.parametrize('prefill,blocks', [(8192, 7934), (16384, 7298)])
def test_skip_warmup_keeps_only_transient_budget(monkeypatch, dp, prefill, blocks):
    from lmdeploy.pytorch.engine.executor.base import _WorkerCachePlanSizes

    executor = _executor(prefill, prefill, dp)
    cache = executor.cache_config
    cache.compact_state_capacity = SSMStateCapacity.from_cache_config(cache, 8)
    plans = [_WorkerCachePlanSizes(target=2 << 20, spec=1 << 20, compact_state=512 << 20)] * 2
    free = executor._reserve_state_cache_mem([32 << 30] * 2, plans)
    cache.dflash2_piecewise = False
    expected = executor._reserve_runtime_mem(free, plans, None)
    executor._update_num_gpu_blocks(expected, plans, None)
    baseline = cache.num_gpu_blocks
    assert baseline == blocks

    cache.dflash2_piecewise = True
    cache.num_gpu_blocks = 0
    monkeypatch.setattr(envs, 'skip_warmup', True)
    assert executor._get_dflash2_piecewise_size(prefill) == 0
    assert executor._get_dflash2_runtime_size(prefill) > 0
    remaining = executor._reserve_runtime_mem(free, plans, None)
    executor._update_num_gpu_blocks(remaining, plans, None)
    assert remaining == expected
    assert cache.num_gpu_blocks == baseline
    assert cache.max_prefill_token_num == prefill


def test_compact_state_preserves_prefill_when_reducing_graph_cap(monkeypatch):
    from lmdeploy.pytorch.engine.executor.base import _WorkerCachePlanSizes

    monkeypatch.setattr(envs, 'skip_warmup', False)
    executor = _executor(16384, 16384)
    cache = executor.cache_config
    cache.compact_state_capacity = SSMStateCapacity.from_cache_config(cache, 8)
    plans = [_WorkerCachePlanSizes(target=2 << 20, spec=1 << 20)] * 2
    free = [80 << 30, 10 << 30]
    with pytest.raises(RuntimeError, match='Compact state.*piecewise_cudagraph_max_tokens'):
        executor._reserve_runtime_mem(free, plans, None)
    assert cache.max_prefill_token_num == 16384

    executor.backend_config.piecewise_cudagraph_max_tokens = 8192
    remaining = executor._reserve_runtime_mem(free, plans, None)
    executor._update_num_gpu_blocks(remaining, plans, None)
    assert cache.max_prefill_token_num == 16384
    assert cache.num_gpu_blocks == 422


@pytest.mark.parametrize('cap,expected_blocks', [(8192, 6929), (16384, 5347)])
def test_sparse_plans_fit_compact_state(monkeypatch, cap, expected_blocks):
    from lmdeploy.pytorch.engine.executor.base import _WorkerCachePlanSizes

    monkeypatch.setattr(envs, 'skip_warmup', False)
    executor = _executor(cap, cap)
    cache = executor.cache_config
    cache.compact_state_capacity = SSMStateCapacity.from_cache_config(cache, 8)
    plans = [_WorkerCachePlanSizes(target=2 << 20, spec=1 << 20, compact_state=512 << 20)] * 2
    free = executor._reserve_state_cache_mem([32 << 30] * 2, plans)
    remaining = executor._reserve_runtime_mem(free, plans, None)
    executor._update_num_gpu_blocks(remaining, plans, None)
    assert cache.max_prefill_token_num == cap
    assert cache.num_gpu_blocks == expected_blocks


@pytest.mark.parametrize('lengths,decode,mixed,phase,packed', [
    ([96], False, False, 'prefill', 0),
    ([34, 62], False, False, 'prefill', 1),
    ([34, 62], False, True, 'mixed_prefill', 1),
    ([8] * 12, True, True, 'mixed_decode', 0),
])
def test_trace_packed_prefill(monkeypatch, lengths, decode, mixed, phase, packed):
    from lmdeploy.pytorch import distributed

    obj, context = _runner(monkeypatch)
    context.q_seqlens = torch.tensor(lengths)
    context.is_decoding = decode
    context.dp_meta = SimpleNamespace(has_active_decode=mixed)
    monkeypatch.setattr(distributed, 'get_tp_world_rank', lambda layer: (2, 0))
    monkeypatch.setattr(distributed, 'get_dp_world_rank', lambda: (4, 1))
    lines = []
    logger = SimpleNamespace(info=lambda fmt, *args: lines.append(fmt % args))
    monkeypatch.setattr(runner, 'get_logger', lambda name: logger)
    obj._trace_piecewise(context, _inputs(96), 'replay')
    assert f'dp=1 phase={phase} tokens=96 packed={packed} outcome=replay' in lines[0]


def test_explicit_warmup_stream_orders_caller_and_capture(monkeypatch):
    from contextlib import nullcontext

    events = []
    caller = SimpleNamespace(wait_stream=lambda source: events.append('caller waits'))
    stream = SimpleNamespace(device='cuda:1', wait_stream=lambda source: events.append('capture waits'))
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda device: caller if device == stream.device else None)
    monkeypatch.setattr(torch.cuda, 'stream', lambda selected: nullcontext())
    runtime = SimpleNamespace(warmup=lambda *a: events.append('warmup'),
                              build=lambda *a: piecewise.PiecewiseGraphBuild('plan', events.append('build')))
    manager = piecewise.PiecewiseGraphManager(runtime, stream)
    manager.prepare(96, {})
    assert events == ['capture waits', 'warmup', 'caller waits', 'build']


def test_atomic_operator_installation():
    good = SimpleNamespace(supports_piecewise_cuda_graph=lambda: True,
                           enable_piecewise_cuda_graph=lambda: pytest.fail('partial installation'))
    assert not CudaStepMetaPlan((), (), implementations=(good, object())).enable_piecewise_cuda_graph()


def test_bucket_bind_overwrites_only_live_rows_and_clears_tail():
    runtime = StandardDecoderPiecewiseGraphRuntime(SimpleNamespace(), 128)
    context = SimpleNamespace(enable_microbatch=False, local_adapter_ids=None)
    key = runtime.get_piecewise_graph_descriptor(context, _inputs(128))
    buffers = (torch.full((1, 128), -1), torch.full((1, 128), -1))
    for n in (128, 73, 128):
        inputs = _inputs(n)
        runtime._fill_bucket_inputs(buffers, inputs, key)
        for buffer, name in zip(buffers, key.graph_input_names):
            assert torch.equal(buffer[:, :n], inputs[name])
            assert not buffer[:, n:].any()


@pytest.mark.parametrize('dp,ep', [(4, 4), (4, 8), (8, 8)])
@pytest.mark.parametrize('enabled,skip,conflict', [
    (False, True, 'dp'),
    (True, False, 'adaptive'),
    (False, False, 'eager_mode'),
    (True, False, 'moe_backend'),
    (True, False, 'custom_decode'),
    (True, False, 'capture_dp_plan'),
    (True, False, 'piecewise'),
    (False, False, 'piecewise'),
    (True, False, 'empty'),
    (True, False, 'prefill_sizes'),
    (True, False, 'decode_sizes'),
    (True, False, 'decode_variants'),
    (True, False, 'draft'),
    (True, False, 'invalid_sizes'),
    (True, False, 'skip'),
    (True, True, 'skip'),
    (True, True, 'max_batches'),
    (False, True, 'max_batches'),
    (True, True, 'decode_sizes'),
    (True, True, 'draft'),
    (True, True, 'invalid_sizes'),
    (False, True, None),
    (True, True, None),
    (False, False, None),
    (True, False, None),
])
def test_consistent_dp_warmup_before_expert_traffic(monkeypatch, dp, ep, enabled, skip, conflict):
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    agent = object.__new__(BaseModelAgent)
    agent.rank = 1
    agent.backend_config = BackendConfig(eager_mode=False)
    agent.dist_config = _dist(dp, ep)
    agent.dist_ctx = SimpleNamespace(cpu_group=object())
    model, _ = _runner(monkeypatch, cap=128, dp=dp, ep=ep)
    agent.patched_model = model
    agent.cache_config = model.cache_config
    agent.cache_config.dflash2_piecewise = enabled
    if not enabled or conflict == 'empty':
        model._piecewise_graph_manager = None
    agent.cache_config.cudagraph_capture_batch_sizes = [] if conflict == 'invalid_sizes' else [8, 1, 8, 32]
    variants = ({'kpool_all_fit': False}, {'kpool_all_fit': True})
    model.get_decode_warmup_variants = lambda: variants
    agent.model_config = SimpleNamespace(vocab_size=128000)
    draft = ([16, 8, 1], None)
    events = []
    agent.spec_agent = SimpleNamespace(
        method='dflash', model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=['DFlash2DraftModel'])),
        get_warmup_plan=lambda *args: draft, warmup=lambda *args: events.append(args[-1]))
    if conflict == 'eager_mode':
        agent.spec_agent.packed_verification = object()
    agent.stream = agent.make_dummy_meta = None
    agent.all_context = nullcontext

    def gather(plans, local, group):
        assert group is agent.dist_ctx.cpu_group and len(plans) == ep
        assert not events
        events.append('agreement')
        peer = local
        if conflict == 'invalid_sizes':
            assert isinstance(local, str)
        else:
            assert local.skip_warmup == skip
            assert local.max_batches == 16
            assert local.decode_sizes == [16, 8, 1]
            assert local.decode_variants == variants
            assert local.draft is draft
            assert local.dp == dp
            if conflict == 'dp':
                peer = replace(local, dp=4 if dp == 8 else 8)
            elif conflict == 'eager_mode':
                assert local.adaptive and not local.eager_mode
                peer = replace(local, eager_mode=True)
            elif conflict in ('adaptive', 'custom_decode', 'capture_dp_plan'):
                peer = replace(local, **{conflict: True})
            elif conflict == 'moe_backend':
                peer = replace(local, moe_backend='deepgemm_mega_moe')
            elif conflict == 'skip':
                peer = replace(local, skip_warmup=not skip)
            elif conflict == 'max_batches':
                peer = replace(local, max_batches=8)
            elif conflict == 'piecewise':
                peer = replace(local, piecewise=not enabled)
            elif conflict == 'prefill_sizes':
                peer = replace(local, prefill_sizes=[128])
            elif conflict == 'decode_sizes':
                peer = replace(local, decode_sizes=[16, 1])
            elif conflict == 'decode_variants':
                peer = replace(local, decode_variants=variants[::-1])
            elif conflict == 'draft':
                peer = replace(local, draft=([16, 1], None))
        tp = agent.dist_config.attn_tp
        plans[:] = [local] * (ep - tp) + [peer] * tp

    def dummy(batch, rows=1, **kwargs):
        return SimpleNamespace(input_ids=torch.empty(batch, rows), build_dp_meta=lambda counts: None,
                               dp_meta=SimpleNamespace())

    monkeypatch.setattr(envs, 'skip_warmup', skip)
    monkeypatch.setattr(torch.distributed, 'all_gather_object', gather)
    monkeypatch.setattr(torch.distributed, 'barrier', lambda group: events.append('barrier'))
    monkeypatch.setattr(torch.cuda, 'stream', lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    agent._make_prefill_warmup_inputs = dummy
    agent.inputs_strategy = SimpleNamespace(make_dummy=lambda batch, **kw: dummy(batch, 8))
    agent._forward_impl = lambda inputs, decode_warmup_kwargs=None: events.append(
        (inputs.input_ids.numel(), decode_warmup_kwargs))
    if conflict:
        with pytest.raises(RuntimeError, match='identical warmup|nonempty prefill'):
            agent.warmup()
        assert events == ['agreement']
        return

    agent.warmup()
    expected = ['agreement']
    if not skip:
        expected.append('barrier')
        sizes = [128, 120, 112, 96] + ([64, 56, 48] if dp == 8 else [])
        expected.extend((n, None) for n in (sizes if enabled else [16]))
        expected.extend((n, variant) for n in [128, 64, 8] for variant in variants)
        expected.append(draft)
    assert events == expected


def test_rebind_dense_sparse_and_decode_metadata(monkeypatch):
    """Trace real eager bindings with only the CUDA graph pieces disabled."""
    from lmdeploy.pytorch.backends.cuda import gated_delta_rule
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata

    monkeypatch.setattr(kpool, 'get_tp_world_rank', lambda layer: (2, 0))
    monkeypatch.setattr(kpool, 'kpool_prefill_metadata_cuda', lambda q, kv, blocks, *a, **kw: ('pre', blocks, kv))
    monkeypatch.setattr(kpool, 'kpool_decode_metadata_cuda',
                        lambda meta, *a, **kw: ('dec', meta.block_offsets, meta.kv_seqlens))

    context = SimpleNamespace(packed_q_lengths=None)
    monkeypatch.setattr(gated_delta_rule, 'get_step_ctx_manager',
                        lambda: SimpleNamespace(current_context=lambda: context))
    meta = gated_delta_rule.CudaGatedDeltaMetaImpl(indexed_state=True)
    meta.enable_piecewise_cuda_graph()

    def request(lengths, history, ids, decoding=False):
        q = torch.tensor(lengths)
        slots = torch.tensor(ids)
        width = 8 if decoding else 1
        bank = slots[:, None] * 10 + torch.arange(9)
        context.ssm_state_meta = SSMStateMetadata(bank, slots, bank[:, :width].contiguous())
        context.ssm_prefill_meta = None if decoding else SSMPrefillMetadata.from_lengths(
            lengths, [history] * len(ids))
        attention = SimpleNamespace(is_decoding=decoding, q_seqlens=q, kv_seqlens=q + history,
                                    max_kv_seqlen=history + max(lengths), block_offsets=slots[:, None] + 1)
        return dict(attn_metadata=attention, state_ids=slots)

    seen = []

    def consume(hidden, q_lora, query, key, value, *, kpool_metadata, kda, ids, optional):
        assert optional is None
        seen.append((kpool_metadata, kda, ids))
        return query + 1

    first = request([96], 0, [2])
    registered = []
    monkeypatch.setattr('lmdeploy.pytorch.backends.cuda.step_metadata.register_piecewise_graph_impl', registered.append)
    cache_reads = []

    def get_block_cache():
        cache_reads.append(True)
        return torch.empty(0, 16)

    producer = kpool.CudaKPoolMetadata(4, 2048, get_block_cache)
    consumer = kpool.CudaKPoolAttention(consume)
    assert registered == [producer, consumer]
    assert not CudaStepMetaPlan((), (), implementations=(*registered, object())).enable_piecewise_cuda_graph()
    assert producer._piecewise_forward is consumer._piecewise_forward is None
    metadata_plan = CudaStepMetaPlan((), (), implementations=tuple(registered))
    assert metadata_plan.enable_piecewise_cuda_graph()
    assert metadata_plan.enable_piecewise_cuda_graph()
    assert producer.forward(first['attn_metadata'], 96, False) is None
    tokens = torch.arange(96)

    def forward():
        pool = producer.forward(first['attn_metadata'], 96, False)
        kda = meta.forward(96, 4, first['state_ids'], first['attn_metadata'])
        return consumer.forward(tokens[None], tokens[None], tokens, tokens, tokens,
                                kpool_metadata=pool, kda=kda, ids=first['state_ids'], optional=None)

    builder = piecewise._CaptureBuilder(graph_pool=(0, 0), stream=None, bridge_pool=piecewise.ReusableBridgePool(),
                                        frame_inputs=first)
    monkeypatch.setattr(builder, '_begin_piece', lambda: None)
    monkeypatch.setattr(builder, '_finish_piece_and_replay', lambda: None)
    monkeypatch.setattr(piecewise, 'PiecewiseGraphPlan', SimpleNamespace)
    with piecewise.piecewise_graph_execution(96, 96):
        plan = builder.build(forward, ())
        assert len(plan.steps) == 3 and seen.pop()[0] is None
        assert not cache_reads
        for lengths, history, ids, decode in [
            ([34, 62], 16384, [4, 3], False),
            ([8] * 12, 4096, list(reversed(range(12))), True),
            ([12, 84], 2048, [3, 4], False),
            ([96], 1, [1], False),
        ]:
            frame = request(lengths, history, ids, decode)
            for step in plan.steps:
                step.run(frame)
            pool, kda, state_ids = seen.pop()
            assert state_ids is frame['state_ids']
            assert kda.ssm_state_meta is context.ssm_state_meta
            assert kda.ssm_prefill_meta is context.ssm_prefill_meta
            assert kda.is_decoding is decode
            if history > 1:
                assert pool[0] == ('dec' if decode else 'pre')
                assert pool[1] is frame['attn_metadata'].block_offsets
                assert pool[2] is frame['attn_metadata'].kv_seqlens
            else:
                assert pool is None
        assert len(cache_reads) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires real CUDA capture')
def test_cuda_kpool_replay_matches_eager_ring_and_output(monkeypatch):
    """Compare live KPool metadata and raw ring writes across one 96-row
    plan."""
    from lmdeploy.pytorch.kernels.cuda.kpool import update_raw_kpool, write_raw_ring

    monkeypatch.setattr(kpool, 'get_tp_world_rank', lambda layer: (2, 0))
    inputs = torch.arange(96 * 8, device='cuda').view(96, 8).to(torch.bfloat16)
    producer = kpool.CudaKPoolMetadata(4, 2048, lambda: inputs.view(-1, 16))
    rings = torch.zeros(2, 16, 12, 8, dtype=inputs.dtype, device='cuda')
    reference = rings.clone()

    def frame(lengths, history, ids, decoding=False):
        q = torch.tensor(lengths, device='cuda', dtype=torch.int32)
        starts = torch.nn.functional.pad(q.cumsum(0, dtype=q.dtype), (1, 0))
        slots = torch.tensor(ids, device='cuda')
        blocks = slots.int()[:, None] * 66 + torch.arange(66, dtype=q.dtype, device='cuda')
        attn = SimpleNamespace(is_decoding=decoding, q_seqlens=q, kv_seqlens=q + history,
                               cu_seqlens_q=starts, max_kv_seqlen=history + max(lengths), block_offsets=blocks)
        return dict(attn_metadata=attn, state_ids=slots)

    def apply(hidden, q_lora, query, key, value, *, attn_metadata, state_ids, kpool_metadata):
        m = attn_metadata
        if m.is_decoding:
            update_raw_kpool(key, value, *rings, state_ids, m.q_seqlens, m.kv_seqlens, m.cu_seqlens_q, 4)
        else:
            write_raw_ring(*rings, key, value, state_ids, m.kv_seqlens - m.q_seqlens, m.q_seqlens, m.cu_seqlens_q)
        if kpool_metadata is None:
            return query
        return query + kpool_metadata.seq_lens[:, None].to(query.dtype)

    consumer = kpool.CudaKPoolAttention(apply)
    assert CudaStepMetaPlan((), (), implementations=(producer, consumer)).enable_piecewise_cuda_graph()
    dummy = frame([96], 0, [15])

    def forward(tokens, request=dummy):
        key, value = tokens + 1, tokens + 2
        metadata = producer.forward(request['attn_metadata'], 96, False)
        return consumer.forward(tokens[None], tokens[None], tokens, key, value, **request, kpool_metadata=metadata) + 3

    with piecewise.piecewise_graph_execution(96, 96):
        plan = piecewise.trace_piecewise_cuda_graph(forward, (inputs,), frame_inputs=dummy)
    rings.zero_()
    for step, live in enumerate((frame([34, 62], 4096, [4, 3]), frame([8] * 12, 4097, list(range(12)), True),
                                 frame([62, 34], 4098, [3, 4]), frame([96], 0, [1]))):
        tokens = inputs + step * 16
        with piecewise.piecewise_graph_execution(96, 96):
            output = plan.replay_with_input_binder(lambda buffers: buffers[0].copy_(tokens), live).clone()
        actual = rings.clone()
        rings.copy_(reference)
        expected = forward(tokens, live)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual, rings, rtol=0, atol=0)
        reference.copy_(rings)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires real CUDA capture')
def test_cuda_replay_rebinds_outputs_and_releases_metadata():
    """Exercise actual graph pieces with a minimal live metadata boundary."""
    stream = torch.cuda.Stream()
    ids = torch.arange(96, device='cuda')[None]
    frame = dict(state_ids=torch.zeros(1, device='cuda', dtype=torch.long))

    @piecewise.eager_boundary(eager_only_output=True)
    def produce(slots):
        return SimpleNamespace(slots=slots)

    @piecewise.eager_boundary
    def consume(values, meta):
        return values + meta.slots[0]

    def forward(tokens):
        meta = produce(frame['state_ids'])
        aux = consume(tokens + 1, meta)
        return dict(hidden_states=aux + 1, aux_hidden_states=aux + 2, target_inputs_embeds=tokens + 3)

    plan = piecewise.trace_piecewise_cuda_graph(forward, (ids,), frame_inputs=frame, stream=stream)
    model = object.__new__(glm5_next.Glm5NextForConditionalGeneration)
    saved = []
    for step in (3, 7):
        live = dict(state_ids=torch.tensor([step], device='cuda'))
        result = plan.replay_with_input_binder(lambda buffers: buffers[0].copy_(ids + step), live)
        output = model.get_outputs_cudagraph(result, input_ids=ids)
        assert all(slot.current is None for slot in plan._eager_slots)
        saved.append({name: value.clone() for name, value in output.items()})
    for step, output in zip((3, 7), saved):
        assert torch.equal(output['hidden_states'], ids + 2 * step + 2)
        assert torch.equal(output['aux_hidden_states'], ids + 2 * step + 3)
        assert torch.equal(output['target_inputs_embeds'], ids + step + 3)


@pytest.mark.parametrize('peer', [
    dict(moe_backend='default'),
    dict(role=EngineRole.Prefill),
    dict(max_batches=8),
    dict(num_spec_tokens=3),
    dict(prefill_capacity=4096),
    dict(piecewise=False),
    {},
])
@pytest.mark.parametrize('ep', [4, 8])
def test_check_dflash2_before_workspace_allocation(monkeypatch, peer, ep):
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    agent = object.__new__(BaseModelAgent)
    agent.dist_config = _dist(ep, ep)
    agent.dist_ctx = SimpleNamespace(cpu_group=object())
    agent.cache_config = _cache()
    agent.cache_config.max_prefill_token_num = 8192
    agent.cache_config.dflash2_piecewise = True
    agent.backend_config = BackendConfig(moe_backend='deepgemm_mega_moe')
    agent.misc_config = SimpleNamespace(empty_init=False)
    agent.memdecode_agent = agent.build_model_ctx = agent.patched_model = None
    agent.all_context = nullcontext
    events = []
    agent.spec_agent = SimpleNamespace(
        method='dflash', num_spec_tokens=7,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=['DFlash2DraftModel'])),
        build_model=lambda *a, **kw: events.append('draft'))
    agent._build_model = lambda: events.append('target')

    def gather(configs, local, group):
        assert group is agent.dist_ctx.cpu_group and len(configs) == ep
        assert local['prefill_capacity'] == 8192 and local['max_batches'] == 16
        events.append('agreement')
        configs[:] = [local] * (ep - 1) + [dict(local, **peer)]

    monkeypatch.setattr(torch.distributed, 'all_gather_object', gather)
    monkeypatch.setattr(envs, 'skip_warmup', True)
    with pytest.raises(RuntimeError, match='identical model build settings') if peer else nullcontext():
        agent.build_model()
    assert events == (['agreement'] if peer else ['agreement', 'target', 'draft'])


@pytest.mark.parametrize('dp,hc_mult,enabled', [(4, 4, False), (8, 3, False), (8, 4, True)])
def test_pcg_hc_installed_per_topology(monkeypatch, dp, hc_mult, enabled):
    from lmdeploy.pytorch import distributed
    from lmdeploy.pytorch.backends.cuda.hc_prepost import TritonHCPrePostImpl
    manager = SimpleNamespace(current_context=lambda: SimpleNamespace(dist_config=_dist(dp)))
    monkeypatch.setattr(distributed, 'get_dist_manager', lambda: manager)
    impl = TritonHCPrePostImpl(hc_mult, 20, 1e-6)
    assert impl._graph_execution is None
    plan = CudaStepMetaPlan((), (), implementations=(impl,))
    assert plan.enable_piecewise_cuda_graph()
    assert (impl._graph_execution is not None) == enabled


@pytest.fixture
def hc_prefill_context():
    from lmdeploy.pytorch.model_inputs import BuildModelContext, StepContextManager, step_ctx_manager

    manager = StepContextManager(BuildModelContext(moe_backend='deepgemm_mega_moe', num_spec_tokens=7))
    cache = _cache()
    cache.dflash2_piecewise = True
    ctx = SimpleNamespace(is_decoding=False, cache_config=cache)
    with step_ctx_manager(manager), manager.context(ctx):
        yield manager


@pytest.mark.parametrize('raw,bucket,arch,tf32,contiguous,qualified', [
    (8192, 8192, 9, False, True, True),
    (8192, 8192, 9, False, False, False),
    (8191, 8192, 9, False, True, False),
    (8192, 16384, 9, False, True, False),
    (8192, 8192, 8, False, True, False),
    (8192, 8192, 9, True, True, False),
])
def test_pcg_hc_guards(monkeypatch, hc_prefill_context, raw, bucket, arch, tf32, contiguous, qualified):
    from lmdeploy.pytorch.backends.cuda import hc_prepost as hc
    impl = hc.TritonHCPrePostImpl(4, 20, 1e-6)
    impl._graph_execution = piecewise.get_piecewise_graph_execution
    x = SimpleNamespace(shape=(1, 8192, 16384), dtype=torch.bfloat16, device='cuda', is_cuda=True,
                        is_contiguous=lambda: contiguous)
    w = SimpleNamespace(shape=(24, 16384), dtype=torch.float32, device='cuda', is_contiguous=lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (arch, 0))
    monkeypatch.setattr(torch.backends.cuda, 'matmul', SimpleNamespace(allow_tf32=tf32))
    monkeypatch.setattr(hc, '_widen_and_mean_square', lambda x: ('wide', 'mean'))
    monkeypatch.setattr(torch.nn.functional, 'linear', lambda x, w: (x, w))
    monkeypatch.setattr(hc, '_scale_projection', lambda product, mean, eps: (product, mean, eps))
    assert impl.try_prefill_mixes(x, w, 1e-5) is None
    with piecewise.piecewise_graph_execution(raw, bucket):
        mixes = impl.try_prefill_mixes(x, w, 1e-5)
    assert mixes == ((('wide', w), 'mean', 1e-5) if qualified else None)
    if qualified:
        ctx = hc_prefill_context.current_context()
        build = hc_prefill_context.build_ctx
        for obj, attr, value in [(build, 'moe_backend', 'default'), (build, 'enable_deterministic', True),
                                 (ctx, 'is_decoding', True), (ctx.cache_config, 'dflash2_piecewise', False)]:
            with monkeypatch.context() as change, piecewise.piecewise_graph_execution(raw, bucket):
                change.setattr(obj, attr, value)
                assert impl.try_prefill_mixes(x, w, 1e-5) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@torch.inference_mode()
def test_pcg_hc_mixes_match_eager(hc_prefill_context):
    from lmdeploy.pytorch.backends.cuda.hc_prepost import TritonHCPrePostImpl
    from lmdeploy.pytorch.nn.hc_prepost import _cast_fp32
    from lmdeploy.pytorch.nn.norm import rms_scale
    if torch.cuda.get_device_capability() != (9, 0) or torch.backends.cuda.matmul.allow_tf32:
        pytest.skip('requires SM90 and FP32 arithmetic')
    impl = TritonHCPrePostImpl(4, 20, 1e-6)
    impl._graph_execution = piecewise.get_piecewise_graph_execution
    x = torch.randn(1, 8192, 16384, device='cuda', dtype=torch.bfloat16)
    weight = torch.randn(24, 16384, device='cuda', dtype=torch.float32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), piecewise.piecewise_graph_execution(8192, 8192):
        for _ in range(3):
            impl.try_prefill_mixes(x, weight, 1e-5)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = impl.try_prefill_mixes(x, weight, 1e-5)
        assert result is not None
        for _ in range(3):
            x.normal_()
            weight.normal_()
            graph.replay()
            full = _cast_fp32(x)
            ref = rms_scale(torch.nn.functional.linear(full, weight), full, eps=1e-5)
            assert torch.equal(result.view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.parametrize('dp,enabled,adaptive,mega,backend,expected', [
    (8, True, True, True, 'nccl', True),
    (8, True, True, True, 'gloo', False),
    (4, True, True, True, 'nccl', False),
    (8, True, True, False, 'nccl', False),
    (8, True, False, True, 'nccl', False),
    (8, False, True, True, 'nccl', False),
])
def test_dp_plan_graph_scope(monkeypatch, dp, enabled, adaptive, mega, backend, expected):
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    agent = object.__new__(BaseModelAgent)
    agent.dist_config = _dist(dp)
    agent.dist_ctx = SimpleNamespace(ep_gpu_group=object())
    agent.patched_model, _ = _runner(monkeypatch, dp=dp)
    agent.patched_model.get_decode_warmup_variants = lambda: ({},)
    agent.cache_config = agent.patched_model.cache_config
    agent.cache_config.dflash2_piecewise = enabled
    agent.backend_config = BackendConfig(moe_backend='deepgemm_mega_moe' if mega else 'default')
    agent.model_config = SimpleNamespace(vocab_size=128000)
    agent.spec_agent = SimpleNamespace(packed_verification=SimpleNamespace(width=8) if adaptive else None,
                                       get_warmup_plan=lambda *args: None)
    monkeypatch.setattr(torch.distributed, 'get_backend', lambda group: backend)
    assert agent._build_warmup_plan(include_draft=True).capture_dp_plan == expected
    assert not agent._build_warmup_plan(include_draft=False).capture_dp_plan


@pytest.mark.parametrize('peer_width', [4, 3, 5])
def test_dp_plan_replay_waits_for_all_ranks_and_owns_result(monkeypatch, peer_width):
    import asyncio

    from lmdeploy.pytorch.backends.cuda.graph_runner.dp_plan import DPPlanGraph

    called = []
    graph = object.__new__(DPPlanGraph)
    graph._input = torch.zeros(1, 5, dtype=torch.int64)
    graph._values = graph._input.numpy()[0]
    graph._output = torch.empty(8, 5, dtype=torch.int64)
    graph._stream = object()
    monkeypatch.setattr(torch.cuda, 'stream', lambda stream: nullcontext())

    def replay():
        called.append(True)
        graph._output.copy_(graph._input.expand(8, -1))
        graph._output[-1, 0] = peer_width

    graph._graph = SimpleNamespace(replay=replay)
    graph._event = SimpleNamespace(record=lambda: None, query=lambda: True)
    packet = [1, -1, 2, (1 << 62) + 1]
    if peer_width == 4:
        first = asyncio.run(graph.gather(packet))
        second = asyncio.run(graph.gather(packet[::-1]))
        assert first.tolist() == [packet] * 8
        assert second.tolist() == [packet[::-1]] * 8
        assert len(called) == 2
    else:
        with pytest.raises(RuntimeError, match='DP plan packets'):
            asyncio.run(graph.gather(packet))
        assert len(called) == 1
    with pytest.raises(RuntimeError, match='DP plan packets'):
        asyncio.run(graph.gather(packet + [0]))
    assert len(called) == (3 if peer_width == 4 else 2)


def test_dp_plan_dependencies_before_local_draft(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.graph_runner.dp_plan import DPPlanGraph

    graph = object.__new__(DPPlanGraph)
    waits = []
    graph._stream = SimpleNamespace(wait_stream=waits.append)
    for role in ('prefill', 'dummy', 'decode'):
        monkeypatch.setattr(torch.cuda, 'current_stream', lambda: role)
        graph.after_target()
    assert waits == ['prefill', 'dummy', 'decode']


def test_deferred_prefill_guard(monkeypatch, hc_prefill_context):
    import triton

    from lmdeploy.pytorch.backends.cuda.hc_prepost import TritonHCPrePostImpl
    impl = TritonHCPrePostImpl(4, 20, 1e-6)
    flat = SimpleNamespace(shape=(1, 8192, 16384), dtype=torch.bfloat16, device='cuda', is_cuda=True,
                           is_contiguous=lambda: True)
    residual = SimpleNamespace(shape=(1, 8192, 4, 4096), is_contiguous=lambda: True, flatten=lambda dim: flat)
    monkeypatch.setattr(torch, '__version__', '2.12.1+cu130')
    monkeypatch.setattr(triton, '__version__', '3.7.1')
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (9, 0))
    monkeypatch.setattr(torch.backends.cuda, 'matmul', SimpleNamespace(allow_tf32=False))
    with piecewise.piecewise_graph_execution(8192, 8192):
        assert not impl.supports_fused_prefill(residual)
    impl._graph_execution = piecewise.get_piecewise_graph_execution
    assert not impl.supports_fused_prefill(residual)
    with piecewise.piecewise_graph_execution(8191, 8192):
        assert not impl.supports_fused_prefill(residual)
    with piecewise.piecewise_graph_execution(8192, 8192):
        assert impl.supports_fused_prefill(residual)
        with monkeypatch.context() as scoped:
            scoped.setattr(triton, '__version__', '3.8.0')
            assert not impl.supports_fused_prefill(residual)
        with monkeypatch.context() as scoped:
            scoped.setattr(torch, '__version__', '2.11.0')
            assert not impl.supports_fused_prefill(residual)
        with monkeypatch.context() as scoped:
            scoped.setattr(hc_prefill_context.current_context(), 'is_decoding', True)
            assert not impl.supports_fused_prefill(residual)


def test_deferred_prefill_materializes_on_fallback(monkeypatch):
    from lmdeploy.pytorch.nn.hc_prepost import HcPrePost
    hc = HcPrePost.__new__(HcPrePost)
    torch.nn.Module.__init__(hc)
    hc.impl = SimpleNamespace(fused_post_pre=lambda *args: None)
    x = torch.ones(1, 3, 4)
    residual = torch.randn(1, 3, 4, 4)
    norm = SimpleNamespace(weight=torch.ones(4), eps=1e-6)
    expected = residual + x.unsqueeze(2)
    monkeypatch.setattr(hc, 'post_expand', lambda x, res, *_: res + x.unsqueeze(2))

    def pre(value, *unused, **kwargs):
        assert kwargs['x_fp32'] is None and torch.equal(value, expected)
        return value.sum(2), 'post', 'comb'

    monkeypatch.setattr(hc, 'pre', pre)
    state, y, post, comb = hc.pre_with_norm(x, None, None, None, norm, hc_state=(residual, None, None))
    assert torch.equal(expected, state) and torch.equal(expected.sum(2), y)
    assert (post, comb) == ('post', 'comb')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA graph replay')
def test_deferred_prefill_replay(hc_prefill_context):
    from lmdeploy.pytorch.backends.cuda.hc_prepost import TritonHCPrePostImpl, _widen_and_mean_square
    from lmdeploy.pytorch.kernels.cuda.dsv4.hc_post_prefill import hc_post_prefill

    impl = TritonHCPrePostImpl(4, 20, 1e-6)
    impl._graph_execution = piecewise.get_piecewise_graph_execution
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream), piecewise.piecewise_graph_execution(8192, 8192):
        residual = torch.randn(1, 8192, 4, 4096, device='cuda', dtype=torch.bfloat16)
        if not impl.supports_fused_prefill(residual):
            pytest.skip('requires the matching SM90 prefill kernels')
        x = torch.randn(1, 8192, 4096, device='cuda', dtype=torch.bfloat16)
        post = torch.randn(1, 8192, 4, device='cuda')
        comb = torch.randn(1, 8192, 4, 4, device='cuda')
        fn = torch.randn(24, 16384, device='cuda') / 128
        scale = torch.rand(3, device='cuda')
        base = torch.rand(24, device='cuda')
        norm = torch.randn(4096, device='cuda', dtype=torch.bfloat16)
        assert hc_post_prefill(x[:, :-1], residual, post, comb) is None
        assert hc_post_prefill(x, residual, post, comb.transpose(2, 3)) is None
        assert hc_post_prefill(x, residual, post.half(), comb) is None

        def run():
            return impl.fused_post_pre(x, residual, post, comb, fn, scale, base, norm, 1e-5)

        for _ in range(3):
            assert run() is not None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results = run()
            prepared = hc_post_prefill(x, residual, post, comb)
        for i in range(8):
            x.normal_().mul_(2.**(i - 4))
            residual.normal_()
            post.normal_()
            comb.normal_()
            if i % 2:
                post.sigmoid_()
                comb.copy_(comb.softmax(-1))
            graph.replay()
            state = impl.post_expand(x, residual, post, comb)
            wide, mean = _widen_and_mean_square(state.flatten(2))
            mixes = impl.try_prefill_mixes(state.flatten(2), fn, 1e-5)
            ref = impl.pre(state, mixes, scale, base, x.dtype, norm, 1e-5)
            expected = (state, wide, mean, state, *ref)
            actual = (*prepared, *results)
            assert len(actual) == len(expected)
            for slot, (a, b) in enumerate(zip(actual, expected)):
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (i, slot)


def test_dp_plan_yields_and_backs_off(monkeypatch):
    import asyncio

    from lmdeploy.pytorch.backends.cuda.graph_runner import dp_plan

    observed = []
    clock = iter((0., 0.0003, 0.0027, 0.0032))

    async def pause(seconds):
        observed.append(seconds)

    graph = object.__new__(dp_plan.DPPlanGraph)
    graph._values = torch.zeros(5, dtype=torch.int64).numpy()
    graph._stream = object()
    graph._output = torch.tensor([[1, 2, 0, 0, 0]] * 8)
    graph._graph = SimpleNamespace(replay=lambda: None)
    graph._event = SimpleNamespace(record=lambda: None, query=lambda: len(observed) == 3)
    monkeypatch.setattr(torch.cuda, 'stream', lambda stream: nullcontext())
    monkeypatch.setattr(dp_plan, 'asyncio', SimpleNamespace(sleep=pause))
    monkeypatch.setattr(dp_plan, 'time', SimpleNamespace(perf_counter=lambda: next(clock)))
    result = asyncio.run(graph.gather([2]))
    assert result.tolist() == [[2]] * 8
    assert observed == [0., 0., .001]
