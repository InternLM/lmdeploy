# Copyright (c) OpenMMLab. All rights reserved.
"""DFlash2 target-only piecewise graph admission and request rebinding."""
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.messages import PytorchEngineConfig, SpeculativeConfig
from lmdeploy.pytorch.backends.cuda import attention, kpool
from lmdeploy.pytorch.backends.cuda.graph_runner import piecewise, runner
from lmdeploy.pytorch.backends.cuda.graph_runner.standard import StandardDecoderPiecewiseGraphRuntime
from lmdeploy.pytorch.backends.cuda.step_metadata import CudaStepMetaPlan
from lmdeploy.pytorch.backends.graph_runner import prefill_preparation_scope
from lmdeploy.pytorch.config import BackendConfig, CacheConfig, DistConfig
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.models import glm5_next
from lmdeploy.pytorch.spec_decode import config as spec_config


def _dist():
    return DistConfig(dp=4, ep=8, tp=2)


def _cache():
    return CacheConfig(16, 64, 0, 256, enable_prefix_caching=True, prefix_cache_state_budget=16,
                       cudagraph_capture_batch_sizes=[1, 8, 16])


@pytest.fixture
def config(monkeypatch, tmp_path):
    draft = SimpleNamespace(model_config=SimpleNamespace(
        hf_config=SimpleNamespace(architectures=['DFlash2DraftModel'], head_dim=128)), cache_config=_cache())
    draft.cache_config.enable_prefix_caching = False
    monkeypatch.setattr(spec_config.SpecDecodeConfig, 'from_config', lambda **kw: draft)
    monkeypatch.setattr(attention, '_enable_fa3', lambda *args: True)
    return dict(target_model='sage', speculative_config=SpeculativeConfig(
        method='dflash', model=str(tmp_path), num_speculative_tokens=7),
        engine_config=PytorchEngineConfig(dp=4, ep=8, tp=2, piecewise_cudagraph_max_tokens=8192),
        cache_config=_cache(), dist_config=_dist())


@pytest.mark.parametrize('enabled', [False, True])
def test_target_opt_in(config, enabled):
    if not enabled:
        config['engine_config'].piecewise_cudagraph_max_tokens = None
    result = spec_config.build_specdecode_config(**config)
    assert config['cache_config'].dflash2_piecewise is enabled
    assert not result.cache_config.dflash2_piecewise
    assert config['cache_config'].cudagraph_capture_batch_sizes == result.cache_config.cudagraph_capture_batch_sizes


@pytest.mark.parametrize('owner,field,value,error', [
    ('engine', 'device_type', 'cpu', 'piecewise'),
    ('engine', 'eager_mode', True, 'piecewise'),
    ('engine', 'enable_microbatch', True, 'microbatch'),
    ('engine', 'enable_replayssm', True, 'ReplaySSM'),
    ('engine', 'enable_return_routed_experts', True, 'piecewise'),
    ('engine', 'moe_backend', 'deepgemm_mega_moe', 'piecewise'),
    ('cache', 'enable_prefix_caching', False, 'piecewise'),
    ('cache', 'num_cpu_blocks', 1, 'paging'),
    ('cache', 'role', EngineRole.Prefill, 'PD'),
    ('cache', 'kv_transfer_config', SimpleNamespace(is_kv_transfer_instance=True,
                                                   kv_connector='MooncakeStoreConnector'), 'piecewise'),
    ('dist', 'moe_tp', 2, 'piecewise'),
    ('dist', 'dcp', 2, 'dcp'),
    ('speculative', 'num_speculative_tokens', 3, 'piecewise'),
])
def test_reject_unsupported_modes(config, owner, field, value, error):
    setattr(config[owner + '_config'], field, value)
    with pytest.raises(ValueError, match=error):
        spec_config.build_specdecode_config(**config)
    assert not config['cache_config'].dflash2_piecewise


def test_four_gpu_pair_still_rejects_piecewise(config):
    config['dist_config'] = DistConfig(dp=2, ep=4, tp=2)
    with pytest.raises(ValueError, match='piecewise'):
        spec_config.build_specdecode_config(**config)


def _runner(monkeypatch, cap=8192, prefill=8192):
    obj = object.__new__(runner.CUDAGraphRunner)
    model = glm5_next.Glm5NextForConditionalGeneration.__new__(glm5_next.Glm5NextForConditionalGeneration)
    torch.nn.Module.__init__(model)
    op = SimpleNamespace(supports_piecewise_cuda_graph=lambda: True, enable_piecewise_cuda_graph=lambda: None)
    model.ctx_mgr = SimpleNamespace(backend_step_meta_plan=CudaStepMetaPlan((), (), implementations=(op,)))
    obj.cache_config = _cache()
    obj.cache_config.max_prefill_token_num = prefill
    obj.cache_config.dflash2_piecewise = True
    obj._piecewise_graph_manager = runner._make_piecewise_graph_manager(
        model, SimpleNamespace(dist_config=_dist()), obj.cache_config,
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


def test_mixed_round_and_full_graph_ownership(monkeypatch):
    obj, context = _runner(monkeypatch)
    sizes = obj.get_prefill_warmup_token_sizes()
    assert sizes == [96, 112, 120, 128, *range(512, 8193, 512)]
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
    context.is_chunk_multimodal = True
    assert obj(**_inputs(8192)) == 'eager'
    context.is_chunk_multimodal = False
    context.is_decoding = True
    for n in (128, 96, 120, 112):
        assert obj(**_inputs(n)) == ('replay', n)
    assert obj(**_inputs(119)) == 'eager'
    for extra in (dict(return_input_embeds=False), dict(kpool_all_fit=True), dict(vision_groups=[{}]),
                  dict(inputs_embeds=torch.empty(1, 128, 1))):
        assert obj(**(_inputs(128) | extra)) == 'eager'
    context.global_is_decoding = lambda: True
    assert obj(**_inputs(128)) == 'full'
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


def test_cap_and_tiny_decode_guard(monkeypatch):
    obj, context = _runner(monkeypatch, 119)
    assert obj.get_prefill_warmup_token_sizes() == [96, 112, 119]
    obj, context = _runner(monkeypatch, 16)
    assert obj._get_piecewise_graph_descriptor(context, _inputs(16)) is not None
    context.is_decoding = True
    assert obj._get_piecewise_graph_descriptor(context, _inputs(16)) is None


def _executor(cap, prefill):
    from lmdeploy.pytorch.engine.executor.base import ExecutorBase

    executor = object.__new__(ExecutorBase)
    executor.cache_config = _cache()
    executor.cache_config.num_gpu_blocks = 0
    executor.cache_config.dflash2_piecewise = True
    executor.cache_config.max_prefill_token_num = prefill
    executor.backend_config = BackendConfig(piecewise_cudagraph_max_tokens=cap)
    executor.model_config = SimpleNamespace(
        hidden_size=4096, vocab_size=128000, enable_replayssm=False,
        hf_config=SimpleNamespace(text_config=SimpleNamespace(hc_mult=4)))
    executor.specdecode_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=['DFlash2DraftModel'])),
        target_layer_ids=[1, 3, 5], num_speculative_tokens=7)
    return executor


@pytest.mark.parametrize('cap,prefill', [(16384, 16384), (8192, 16384), (16384, 8192), (119, 8192), (128, 8192)])
def test_retained_pools_match_runner_buckets(monkeypatch, cap, prefill):
    obj, _ = _runner(monkeypatch, cap, prefill)
    sizes = obj.get_prefill_warmup_token_sizes()
    if cap == prefill == 16384:
        assert len(sizes) == 36 and sum(sizes) == 270792
    executor = _executor(cap, prefill)
    reserved = executor._get_dflash2_runtime_size(prefill)
    executor.cache_config.dflash2_piecewise = False
    transient = executor._get_dflash2_runtime_size(prefill)
    assert transient == 2 * prefill * 3 * 4096 * 2 + 16 * 7 * 128000 * 8
    # All four residual streams, FP32 conversion, intermediates, embeddings,
    # outputs and three feature taps with concatenation. Round per pool.
    segment = 2 << 20
    expected = sum(((n * (4096 * 48 + 16) + segment - 1) // segment) * segment for n in sizes)
    assert reserved - transient == expected
    executor.specdecode_config.model_config.hf_config.architectures = ['OtherDraft']
    assert executor._get_dflash2_runtime_size(prefill) == 0


def test_piecewise_memory_reserved_before_cache_sizing():
    from lmdeploy.pytorch.engine.executor.base import _WorkerCachePlanSizes

    executor = _executor(16384, 16384)
    cache = executor.cache_config
    plans = [_WorkerCachePlanSizes(target=2 << 20, spec=1 << 20)] * 2
    free = [80 << 30, 32 << 30]
    remaining = executor._reserve_runtime_mem(free, plans, None)
    assert cache.max_prefill_token_num == 8192
    expected = executor._get_dflash2_runtime_size(8192) + (8192 + 32) * 128000 * 2
    assert remaining == [value - expected for value in free]
    executor._update_num_gpu_blocks(remaining, plans, None)
    assert cache.num_gpu_blocks == int(min(remaining) * cache.cache_max_entry_count) // (3 << 20)
    cache.num_gpu_blocks = min(remaining) // (3 << 20) + 1
    with pytest.raises(RuntimeError, match='Explicit KV'):
        executor._update_num_gpu_blocks(remaining, plans, None)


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


@pytest.mark.parametrize('enabled,sizes,peer,valid', [
    (True, [96, 128], (True, []), False),
    (True, [96, 128], (True, [96]), False),
    (True, [96, 128], (True, [96, 128]), False),
    (True, [96, 128], (True, [128, 96]), True),
    (True, [], (True, []), False),
    (True, [96, 128], (False, []), False),
    (False, [], (True, [128, 96]), False),
    (False, [], (True, []), False),
    (False, [], (False, []), True),
])
def test_consistent_dp_warmup_before_expert_traffic(monkeypatch, enabled, sizes, peer, valid):
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    agent = object.__new__(BaseModelAgent)
    agent.rank = 1
    agent.cache_config = _cache()
    agent.cache_config.dflash2_piecewise = enabled
    agent.spec_agent = SimpleNamespace(method='dflash', model_config=SimpleNamespace(
        hf_config=SimpleNamespace(architectures=['DFlash2DraftModel'])))
    agent.backend_config = BackendConfig()
    agent.dist_config = _dist()
    agent.dist_ctx = SimpleNamespace(cpu_group=object())
    agent.patched_model = SimpleNamespace(get_prefill_warmup_token_sizes=lambda: sizes)

    def gather(plans, local, group):
        assert group is agent.dist_ctx.cpu_group and len(plans) == 8
        assert local == (enabled, sorted(sizes, reverse=True))
        plans[:] = [local] * 7 + [peer]

    def dummy(batch, rows=1):
        assert batch == (1 if enabled else 16)
        return SimpleNamespace(input_ids=torch.empty(batch, rows), build_dp_meta=seen.append, dp_meta=SimpleNamespace())

    monkeypatch.setattr(torch.distributed, 'all_gather_object', gather)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    seen = []
    agent._make_prefill_warmup_inputs = dummy
    agent._forward_impl = lambda inputs: None
    if not valid:
        with pytest.raises(RuntimeError, match='identical piecewise'):
            agent._warmup_prefill()
        assert not seen
    else:
        agent._warmup_prefill()
        assert seen == ([[128] * 8, [96] * 8] if enabled else [[16] * 8])


def test_rebind_dense_sparse_and_decode_metadata(monkeypatch):
    """Trace real eager bindings with only the CUDA graph pieces disabled."""
    from lmdeploy.pytorch.backends.cuda import gated_delta_rule
    from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateMetadata

    monkeypatch.setattr(kpool, 'get_tp_world_rank', lambda layer: (2, 0))
    monkeypatch.setattr(kpool, 'kpool_prefill_metadata_cuda', lambda q, kv, blocks, *a, **kw: ('pre', blocks, kv))
    monkeypatch.setattr(kpool, 'kpool_decode_metadata_cuda',
                        lambda meta, *a, **kw: ('dec', meta.block_offsets, meta.kv_seqlens))

    context = SimpleNamespace()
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
    producer = kpool.CudaKPoolMetadata(4, 2048)
    consumer = kpool.CudaKPoolAttention(consume)
    assert registered == [producer, consumer]
    assert not CudaStepMetaPlan((), (), implementations=(*registered, object())).enable_piecewise_cuda_graph()
    assert producer._piecewise_forward is consumer._piecewise_forward is None
    metadata_plan = CudaStepMetaPlan((), (), implementations=tuple(registered))
    assert metadata_plan.enable_piecewise_cuda_graph()
    assert metadata_plan.enable_piecewise_cuda_graph()
    assert producer.forward(first['attn_metadata'], 96, 16, False) is None
    tokens = torch.arange(96)

    def forward():
        pool = producer.forward(first['attn_metadata'], 96, 16, False)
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires real CUDA capture')
def test_cuda_kpool_replay_matches_eager_ring_and_output(monkeypatch):
    """Compare live KPool metadata and raw ring writes across one 96-row
    plan."""
    from lmdeploy.pytorch.kernels.cuda.kpool import update_raw_kpool, write_raw_ring

    monkeypatch.setattr(kpool, 'get_tp_world_rank', lambda layer: (2, 0))
    producer = kpool.CudaKPoolMetadata(4, 2048)
    inputs = torch.arange(96 * 8, device='cuda').view(96, 8).to(torch.bfloat16)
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
        metadata = producer.forward(request['attn_metadata'], 96, 16, False)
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
