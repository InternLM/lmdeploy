# Copyright (c) OpenMMLab. All rights reserved.
"""CPU contracts for decode dispatch, worker retention and graph replay."""
import asyncio
import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch

from lmdeploy.pytorch import model_inputs as mi
from lmdeploy.pytorch.backends.cuda.graph_runner.runner import CUDAGraphRunner
from lmdeploy.pytorch.backends.cuda.op_backend import CudaOpsBackend
from lmdeploy.pytorch.block import LogicalTokenBlocks
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, InputsMakerConfig, _ForwardInputsTask
from lmdeploy.pytorch.engine.logits_process import SamplingInputs, SamplingInputsDelta
from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
from lmdeploy.pytorch.kernels.cuda.step_metadata import fill_graph_common_inputs as staging
from lmdeploy.pytorch.messages import MessageStatus, SamplingParam
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta, StepContext
from lmdeploy.pytorch.models.deepseek_v41.dspark import DeepseekV41DSparkModel
from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM
from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMeta
from lmdeploy.pytorch.paging.block_manager.default_block_manager import DefaultBlockManager
from lmdeploy.pytorch.strategies.ar.engine import AREngineStrategy
from lmdeploy.pytorch.strategies.ar.model_agent import ARStoppingCriteria
from lmdeploy.pytorch.strategies.ar.sampling import ARSamplingStrategy
from lmdeploy.pytorch.strategies.ar.step_inputs import ARStepInputs
from lmdeploy.pytorch.strategies.ar_spec.engine import ARSpecEngineStrategy
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs, ARSpecStoppingCriteria
from lmdeploy.pytorch.strategies.ar_spec.sampling import ARSpecSamplingStrategy
from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs
from lmdeploy.pytorch.utils import forbid_cuda_sync


def test_logical_blocks_version_and_swap():
    blocks = LogicalTokenBlocks()
    assert blocks.version == 0
    blocks.reserve(257)
    blocks.append(np.array([3, 4]))
    assert blocks.version == 1 and blocks.last_remap_version == 0
    clone = blocks.clone()
    assert clone._uid != blocks._uid
    blocks[0] = 8
    assert blocks.version == 2 and clone[0] == 3
    blocks.bump_version()
    assert blocks.version == blocks.last_remap_version == 3
    blocks.resize(1)
    assert blocks.version == 4
    blocks.reset()
    assert blocks.version == 5 and not len(blocks)

    manager = DefaultBlockManager(8, 8)
    seq = SimpleNamespace(logical_blocks=blocks)
    blocks.append(manager.allocator.allocate(2))
    assert manager.try_swap_out(seq)[0]
    assert blocks.version == blocks.last_remap_version == 7
    assert manager.try_swap_in(seq)[0]
    assert blocks.version == blocks.last_remap_version == 8
    manager.free(seq)
    assert blocks.version == 9


@pytest.fixture(params=[1, 6], ids=['ar', 'arspec'])
def maker(request):
    width = request.param
    cfg = InputsMakerConfig(max_batches=4, max_prefill_token_num=512, role=EngineRole.Hybrid,
                            block_size=64, kernel_block_size=32, window_size=-1, enable_prefix_caching=False,
                            prefix_cache_decode_state_interval=0, spec_decoding=width > 1)
    scheduler = Mock()
    scheduler.schedule_running.return_value = [True, True]
    scheduler.get_block_tables.side_effect = lambda seqs: [s.logical_blocks.get_real_blocks() for s in seqs]
    engine = AREngineStrategy(cfg, cfg) if width == 1 else ARSpecEngineStrategy(cfg, cfg, width - 1)
    sampling = ARSamplingStrategy(0) if width == 1 else ARSpecSamplingStrategy(0, width - 1)
    obj = InputsMakerAsync(SimpleNamespace(device_type='cuda'), scheduler, None, None, engine, sampling, Mock(), cfg)
    obj.running_seqs = [
        SimpleNamespace(seq_id=i, status=MessageStatus.RUNNING, logical_blocks=LogicalTokenBlocks(np.arange(i + 1)),
                        num_all_ids=12, num_valid_ids=10, num_new_tokens=2, session=SimpleNamespace(session_id=i),
                        sampling_param=SamplingParam(stop_words=[7], random_seed=i), return_logits=False,
                        return_ce_loss=False, return_routed_experts=False, pd_prompt_tokens=None)
        for i in range(2)
    ]
    return obj


def _inputs(lengths):
    n = len(lengths)
    return ModelInputs(input_ids=torch.arange(sum(lengths))[None], seq_length=torch.tensor(lengths),
                       history_lengths=torch.arange(n) * 10, block_offsets=torch.arange(n * 3).int().view(n, 3),
                       is_decoding=True, num_ignored_history=torch.zeros(n, dtype=torch.long),
                       max_q_seqlen=max(lengths), max_kv_seqlen=50, sum_kv_seqlen=100,
                       state_offsets=torch.arange(n) + 2)


def _next(maker):
    delta, _, _ = maker.create_model_inputs_delta()
    maker._last_forward_kind = 'decode'
    return delta.to_device('cpu')


def test_identity_cache_and_append_proof(maker):
    first = _next(maker)
    assert first.is_identity and first.indices is None and first.batch_size == 2
    assert first.block_offsets.shape == (2, 4)
    assert first.block_table_version > 0 and not first.block_table_parent_version
    same = _next(maker)
    assert same.block_offsets is None and same.block_table_version == first.block_table_version
    assert same.seq_length.tolist() == [first.max_q_seqlen] * 2 and 'batch_size=2' in same.log_info()
    same.record_stream(None)
    maker.scheduler.get_block_tables.assert_called_once()

    blocks = maker.running_seqs[0].logical_blocks
    blocks.append(np.array([7]))
    shorter = _next(maker)
    assert shorter.block_table_parent_version == first.block_table_version
    assert shorter.block_copy_col_start == 2 and shorter.block_offsets[0].tolist() == [0, 1, 14, 15]
    blocks.append(np.array([9]))
    wider = _next(maker)
    assert wider.block_table_parent_version == shorter.block_table_version
    assert wider.block_copy_col_start == 4 and wider.block_offsets.size(1) == 6
    blocks[0] = 4
    blocks.append(np.array([8]))
    rewritten = _next(maker)
    assert rewritten.block_table_version > wider.block_table_version and not rewritten.block_table_parent_version
    blocks.bump_version()
    assert not _next(maker).block_table_parent_version
    blocks.resize(1)
    blocks.append(np.array([3, 4, 5]))
    assert not _next(maker).block_table_parent_version
    maker.running_seqs[0].logical_blocks = blocks.clone()
    assert _next(maker).block_offsets is not None
    maker.running_seqs.reverse()
    assert not _next(maker).block_table_parent_version
    maker.scheduler.schedule_running.return_value = [False, True]
    delta = _next(maker)
    assert not delta.is_identity and delta.indices.tolist() == [1] and delta.block_offsets.size(0) == 1
    assert maker._last_decode_block_sig is None


def test_dispatch_reset_and_preempt_invalidate(maker):
    first = _next(maker)
    epoch = maker._make_decode_sampling_inputs(maker.running_seqs).static_cache_epoch
    task = _ForwardInputsTask(maker, prefill=True)
    task.result.set_work(maker.running_seqs, _inputs([1, 1]), None, None)
    task._build_payload()
    assert maker._last_sampling_sig is maker._last_decode_block_sig is None
    assert _next(maker).block_table_version > first.block_table_version
    maker._make_decode_sampling_inputs(maker.running_seqs)
    maker.to_evict_seqs = maker.running_seqs[:1]
    maker.preempt_invalid_decode_seqs()
    assert maker._last_sampling_sig is maker._last_decode_block_sig is None
    delta = _next(maker)
    maker._make_decode_sampling_inputs(maker.running_seqs)
    maker.executor.forward_async = AsyncMock(side_effect=RuntimeError('dispatch failed'))
    maker.do_prefill = lambda: False
    maker._make_forward_inputs = Mock(return_value=dict(running=maker.running_seqs, inputs=None, delta=delta))
    with pytest.raises(RuntimeError, match='dispatch failed'):
        asyncio.run(maker.send_next_inputs())
    assert maker._last_sampling_sig is maker._last_decode_block_sig is None
    seqs = maker.running_seqs
    last = _next(maker)
    maker._make_decode_sampling_inputs(seqs)
    maker.reset_runtime_state()
    assert maker._last_sampling_sig is maker._last_decode_block_sig is None
    maker.running_seqs = seqs
    assert _next(maker).block_table_version > last.block_table_version
    assert maker._make_decode_sampling_inputs(seqs).static_cache_epoch > epoch


def test_sampling_epoch_and_worker_graph_cache(maker):
    first = _next(maker)
    width = first.max_q_seqlen
    worker = BaseModelAgent.__new__(BaseModelAgent)
    worker.patched_model = SimpleNamespace(supports_deferred_step_meta=True)
    worker._decode_block_buffer = None
    worker.step_inputs = ARStepInputs() if width == 1 else ARSpecStepInputs(_num_spec_tokens=width - 1)
    worker.step_inputs.model_inputs = _inputs([width, width])
    worker.step_inputs.sampling_delta = SamplingInputsDelta(random_offsets=torch.tensor([20, 25]))
    meta = CudaGraphMeta(4, width * 4, 8, True, torch.device('cpu'))

    def dispatch(delta, sampling):
        inputs, _, _, policy = worker._get_inputs_from_delta(delta, sampling.to_device('cpu'))
        mode, start, prev, meta.block_table_key = meta.block_copy_plan(inputs, inputs.block_offsets)
        return policy, inputs, (mode, start, prev)

    static = maker._make_decode_sampling_inputs(maker.running_seqs)
    assert static.static_cache_epoch and not static.reuse_static and static.is_pure_greedy()
    assert static.has_ignore_eos is False and static.max_ignore_eos == 0
    cached, inputs, plan = dispatch(first, static)
    assert plan[0] == 2
    if width > 1:
        assert cached.sequence_ids.tolist() == [0, 1]
    marker = maker._make_decode_sampling_inputs(maker.running_seqs)
    assert marker.reuse_static and marker.static_cache_epoch == static.static_cache_epoch
    worker.step_inputs.sampling_delta.random_offsets = torch.tensor([22, 29])
    policy, _, plan = dispatch(_next(maker), marker)
    assert policy is cached and policy.random_offsets.tolist() == [22, 29] and plan[0] == 0
    maker.running_seqs[0].logical_blocks.append(np.array([7, 9]))
    policy, inputs, plan = dispatch(_next(maker), marker)
    assert plan == (1, 2, 4)
    assert inputs.block_offsets[0].tolist() == [0, 1, 14, 15, 18, 19]
    assert meta.block_copy_plan(inputs, inputs.block_offsets.clone())[0] == 2
    assert meta.block_copy_plan(inputs, inputs.block_offsets[:1])[0] == 2
    older_key = meta.block_table_key
    maker.running_seqs[0].logical_blocks.append(np.array([10]))
    dispatch(_next(maker), marker)
    maker.running_seqs[0].logical_blocks.append(np.array([11]))
    meta.block_table_key = older_key  # This graph missed a step while a different AV bucket ran.
    assert dispatch(_next(maker), marker)[2][0] == 2
    maker.running_seqs[0].logical_blocks[0] = 7
    assert dispatch(_next(maker), marker)[2][0] == 2
    marker.static_cache_epoch += 1
    with pytest.raises(RuntimeError, match='epoch mismatch'):
        dispatch(_next(maker), marker)


@pytest.mark.parametrize('reason', ['cleanup', 'min_tokens', 'response', 'processor', 'history'])
def test_dynamic_sampling_never_reuses(maker, reason):
    seq = maker.running_seqs[0]
    if reason == 'min_tokens':
        seq.sampling_param.min_new_tokens = 5
    elif reason == 'response':
        seq.sampling_param.response_format = 'json'
        seq.generated_ids = np.array([1, 2])
    elif reason == 'processor':
        seq.sampling_param.logits_processors = [lambda *_: None]
        for row in maker.running_seqs:
            row.valid_ids = np.arange(row.num_valid_ids)
    elif reason == 'history':
        seq.sampling_param.repetition_penalty = 1.1
        for row in maker.running_seqs:
            row.generated_ids = np.array([1, 2])
    for _ in range(2):
        if reason == 'cleanup':
            maker.sampling_strategy.on_session_end(123)
        policy = maker._make_decode_sampling_inputs(maker.running_seqs)
        assert not policy.reuse_static and not policy.static_cache_epoch
        if reason == 'min_tokens':
            assert policy.has_ignore_eos and policy.max_ignore_eos == 3 and not policy.is_pure_greedy()


def _buffers(lengths, pad):
    inputs = _inputs(lengths)
    batch = len(lengths)
    cap = batch + 2
    tokens = sum(lengths) + 2 * pad
    q = inputs.seq_length
    return dict(
        input_ids=inputs.input_ids, position_ids=torch.arange(sum(lengths))[None] + 5,
        block_offsets=inputs.block_offsets, q_start_loc=q.cumsum(0) - q, q_seqlens=q,
        kv_seqlens=inputs.history_lengths + q, graph_input_ids=torch.full((1, tokens), -9),
        graph_position_ids=torch.full((1, tokens), -9), graph_block_offsets=torch.full((cap, 7), 42, dtype=torch.int),
        qkv_lens=torch.empty((3, cap), dtype=torch.int), cu_seqlens=torch.empty((2, cap + 1), dtype=torch.int),
        pad_query_len=pad, state_ids=inputs.state_offsets, static_state_ids=torch.full((cap,), -9),
        dcp_size=3, dcp_rank=1, dcp_local_kv_seqlens=torch.empty(cap, dtype=torch.int))


@pytest.mark.parametrize('lengths,pad', [([1] * 3, 1), ([6] * 3, 6), ([1, 4, 2], 2)])
@pytest.mark.parametrize('mode', [0, 1, 2])
def test_graph_staging(lengths, pad, mode):
    data = _buffers(lengths, pad)
    staging.fill_v41_dspark_decode_graph_inputs(**data, block_copy_mode=mode, copy_col_start=1, prev_num_blocks=5)
    n = sum(lengths)
    for name in ('input_ids', 'position_ids'):
        assert torch.equal(data['graph_' + name][:, :n], data[name])
        assert not data['graph_' + name][:, n:].any()
    assert data['static_state_ids'].tolist() == [2, 3, 4, -1, -1]
    qkv = data['qkv_lens']
    for row, name in enumerate(('q_start_loc', 'q_seqlens', 'kv_seqlens')):
        assert torch.equal(qkv[row, :3], data[name])
        assert qkv[row, 3:].tolist() == [pad if row else 0] * 2
    assert not data['cu_seqlens'][:, 0].any()
    assert torch.equal(data['cu_seqlens'][:, 1:], qkv[1:].cumsum(1))
    assert torch.equal(data['dcp_local_kv_seqlens'], (qkv[2] + 1) // 3)
    expected = torch.full_like(data['graph_block_offsets'], 42)
    if mode == 2:
        expected.zero_()
        expected[:3, :3] = data['block_offsets']
    elif mode == 1:
        expected[:3, 1:3] = data['block_offsets'][:, 1:]
        expected[:3, 3:5] = 0
    assert torch.equal(data['graph_block_offsets'], expected)


@pytest.mark.parametrize('mode', [0, 1, 2])
def test_triton_launch_signature_and_grid(monkeypatch, mode):
    data = _buffers([1, 4, 2], 2)
    data['graph_block_offsets'] = torch.empty(5, 4096, dtype=torch.int)
    launches = []
    kernel = staging._fill_graph_common_inputs_kernel

    class Launch:
        def __getitem__(self, grid):
            def bind(*args, **kwargs):
                kwargs.pop('num_warps')
                bound = inspect.signature(kernel.fn).bind(*args, **kwargs).arguments
                launches.append((grid, bound))
            return bind

    monkeypatch.setattr(staging, '_fill_graph_common_inputs_kernel', Launch())
    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda self: self is data['graph_input_ids']))
    staging.fill_v41_dspark_decode_graph_inputs(**data, block_copy_mode=mode, copy_col_start=2, prev_num_blocks=2)
    [(grid, params)] = launches
    assert grid == ((81,) if mode == 2 else (2,))
    assert params['BLOCK_COPY_MODE'] == mode and params['BLOCK_BATCHES'] == 8
    assert params['static_state_ids'] is data['static_state_ids']
    assert params['DCP_SIZE'] == 3 and params['DCP_RANK'] == 1


def test_validate_graph_capacity():
    data = _buffers([1], 1)
    with pytest.raises(ValueError, match='copy range'):
        staging.fill_v41_dspark_decode_graph_inputs(**data, block_copy_mode=1, copy_col_start=4)
    data['graph_block_offsets'] = torch.empty(3, 0, dtype=torch.int)
    staging.fill_v41_dspark_decode_graph_inputs(**data, block_copy_mode=0)
    with pytest.raises(ValueError, match='capacity'):
        staging.fill_v41_dspark_decode_graph_inputs(**data, block_copy_mode=2)


@pytest.mark.parametrize('spec', [False, True])
def test_identity_and_zero_clone_decode(monkeypatch, spec):
    width = 6 if spec else 1
    inputs = _inputs([width, width])
    extra = ARSpecExtraInputs(num_rejected_tokens=torch.tensor([2, 4]),
                              output_draft_token_ids=torch.arange(10).view(2, 5)) if spec else None
    criteria = (ARSpecStoppingCriteria if spec else ARStoppingCriteria)(torch.tensor([5, 9]))
    clone = criteria.clone()
    clone.num_appendable_ids.zero_()
    assert criteria.num_appendable_ids.tolist() == [5, 9]
    sampling = SamplingInputsDelta(num_ignore_eos=torch.tensor([3, 2]), random_offsets=torch.tensor([3, 12]))
    step = ARSpecStepInputs(_num_spec_tokens=5) if spec else ARStepInputs()
    step.model_inputs, step.extra_inputs = inputs, extra
    step.stopping_criteria, step.sampling_delta = criteria, sampling
    offsets = torch.tensor([[4], [5]])
    delta = ModelInputsDelta(None, offsets, None, width, 80, 100, batch_size=2, is_identity=True,
                             block_table_version=4)
    step.reindex(delta)
    assert step.model_inputs is inputs and inputs.block_offsets is offsets and inputs.block_table_version == 4
    delta.block_offsets = None
    step.reindex(delta)
    assert inputs.block_offsets is offsets and step.extra_inputs is extra
    assert step.stopping_criteria is criteria and criteria.update(delta) is criteria
    assert step.sampling_delta is sampling
    if spec:
        assert extra.update(delta) is extra
    monkeypatch.setattr(criteria, 'clone', lambda: pytest.fail('clone during decode'))
    monkeypatch.setattr(mi, 'fields', lambda *_: pytest.fail('field reflection during decode'))
    step.step_decode(inputs, extra, criteria, sampling, torch.tensor([2, 3]), None, None)
    assert step.stopping_criteria is criteria
    assert step.model_inputs.block_table_version == 4
    assert step.model_inputs.history_lengths.tolist() == ([4, 12] if spec else [1, 11])
    assert sampling.random_offsets.tolist() == ([7, 14] if spec else [4, 13])
    delta.block_table_version = 3
    with pytest.raises(RuntimeError, match='missing block table'):
        step.reindex(delta)


@pytest.mark.parametrize('with_words', [False, True])
@pytest.mark.parametrize('width', [1, 6])
def test_spec_stopping_against_scalar_reference(with_words, width):
    rng = torch.Generator().manual_seed(5)
    batch = 67
    tokens = torch.randint(0, 8, (batch, width), generator=rng)
    rejected = torch.arange(batch) % width
    tokens[torch.arange(width) >= (width - rejected)[:, None]] = -1
    words = torch.tensor([[3, 5, -1], [-1, -1, -1], [0, 1, 2]] * 23)[:batch] if with_words else None
    remaining = torch.arange(batch) % 11 - 1
    extra = ARSpecExtraInputs(output_token_ids=tokens.flatten() if width == 1 else tokens,
                              num_rejected_tokens=rejected)
    stopped, positions, updated = ARSpecStoppingCriteria(remaining).step(None, words, extra_inputs=extra)
    for i, row in enumerate(tokens.tolist()):
        left = int(remaining[i]) - (width - int(rejected[i]))
        hits = [] if words is None else [j for j, tok in enumerate(row) if tok >= 0 and tok in words[i].tolist()]
        if left <= 0:
            hits.append(max(0, int(remaining[i]) - 1))
        assert bool(stopped[i]) == bool(hits)
        assert positions[i] == min(hits, default=-1)
        assert updated.num_appendable_ids[i] == (min(left, 0) if hits else left)


@pytest.fixture
def cuda_backend(monkeypatch):
    monkeypatch.setattr(mi, 'get_backend', lambda: CudaOpsBackend)
    monkeypatch.setattr('lmdeploy.pytorch.backends.get_backend', lambda: CudaOpsBackend)
    monkeypatch.setattr(CudaOpsBackend, '_resolve_step_meta_plan', lambda: None)
    return SimpleNamespace(model_paradigm='ar', use_flash_mla=False, is_gated_delta=False)


@pytest.mark.parametrize('lengths', [[1] * 3, [6] * 3, [1, 4, 2]])
def test_deferred_context_and_finalize(cuda_backend, lengths):
    inputs = _inputs(lengths)
    inputs.block_table_version = 11
    inputs.num_ignored_history[1:] = 3
    cache = SimpleNamespace(window_size=8)
    eager = StepContext.new(inputs, cuda_backend, cache)
    deferred = StepContext.new(inputs, cuda_backend, cache, skip_meta_prepare=True)
    assert deferred._deferred_meta and deferred.attention_mask is None
    assert deferred.attn_metadata.cu_seqlens_q is None and deferred.block_table_version == 11
    positions = [10 * i + j for i, n in enumerate(lengths) for j in range(n)]
    assert deferred.position_ids.tolist() == [positions]
    assert torch.equal(eager.q_start_loc, deferred.q_start_loc)
    assert torch.equal(eager.kv_seqlens, deferred.kv_seqlens)
    assert CudaOpsBackend.finalize_deferred_step_context(deferred) is deferred
    assert not deferred._deferred_meta
    torch.testing.assert_close(eager.attention_mask, deferred.attention_mask)
    for name in ('cu_seqlens_q', 'cu_seqlens_k', 'dcp_local_kv_seqlens'):
        torch.testing.assert_close(getattr(eager.attn_metadata, name), getattr(deferred.attn_metadata, name))
    original = deferred.attn_metadata
    CudaOpsBackend.finalize_deferred_step_context(deferred)
    assert deferred.attn_metadata is original
    for kw in (dict(target_position_ids=eager.position_ids), dict(dp_meta=mi.DPMeta()), dict(enable_microbatch=True),
               dict(is_decoding=False), dict(vision_inputs=SimpleNamespace(input_multimodals=None,
                                                                         input_embeddings=None))):
        assert not StepContext.new(inputs.clone(**kw), cuda_backend, cache, skip_meta_prepare=True)._deferred_meta


@pytest.mark.parametrize('path', ['capture', 'eager', 'replay'])
def test_runner_materializes_only_for_eager_or_capture(monkeypatch, cuda_backend, path):
    inputs = _inputs([1, 4, 2])
    ctx = StepContext.new(inputs, cuda_backend, SimpleNamespace(window_size=-1), skip_meta_prepare=True)
    runner = CUDAGraphRunner.__new__(CUDAGraphRunner)
    runner.model = SimpleNamespace(supports_deferred_step_meta=True, get_cudagraph_extra_key=lambda **kw: ())
    runner.ctx_mgr = SimpleNamespace(current_context=lambda: ctx)
    runner.get_meta = lambda: SimpleNamespace(padding_batch_size=None)
    runner._get_capture_tokens = lambda n: 4
    monkeypatch.setattr('lmdeploy.pytorch.backends.cuda.graph_runner.runner.get_step_ctx_manager',
                        lambda: runner.ctx_mgr)
    kwargs = dict(input_ids=ctx.input_ids, position_ids=ctx.position_ids, past_key_values=[],
                  attn_metadata=ctx.attn_metadata, inputs_embeds=None)
    key = runner.get_graph_key(**kwargs)
    assert runner._get_max_tokens(key, ctx.input_ids, ctx.q_seqlens) == 9
    runner._full_graph_runners = {key: SimpleNamespace(forward=lambda **kw: kw)} if path == 'replay' else {}
    runner.enable_graph = lambda **kw: path != 'eager'
    runner._piecewise_graph_manager = None
    runner._capture_full_graph = lambda key, kw: kw
    runner._forward_eager = lambda **kw: kw
    output = runner(**kwargs)
    assert output['attn_metadata'] is ctx.attn_metadata
    assert ctx._deferred_meta == (path == 'replay')
    assert (ctx.attn_metadata.cu_seqlens_q is None) == (path == 'replay')


@pytest.mark.parametrize('draft', [False, True])
def test_model_graph_wiring(monkeypatch, cuda_backend, draft):
    inputs = _inputs([1, 4, 2])
    inputs.block_table_version = 7
    ctx = StepContext.new(inputs, cuda_backend, SimpleNamespace(window_size=-1), skip_meta_prepare=True)
    model_type = DeepseekV41DSparkModel if draft else DeepseekV41ForCausalLM
    assert model_type.supports_deferred_step_meta
    model = model_type.__new__(model_type)
    model._in_online_weight_update = model._online_update_aborted = False
    model.layers = []
    model.ctx_mgr = SimpleNamespace(current_context=lambda: ctx)
    monkeypatch.setattr('lmdeploy.pytorch.models.utils.cudagraph.get_step_ctx_manager', lambda: model.ctx_mgr)
    meta = CudaGraphMeta(4, 9, 0 if draft else 2, True, torch.device('cpu'), is_ssm=True, decode_query_len=2)
    kwargs = dict(input_ids=ctx.input_ids, position_ids=ctx.position_ids, past_key_values=[],
                  attn_metadata=ctx.attn_metadata, state_ids=ctx.state_offsets, inputs_embeds=None)
    from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMixin
    meta.input_buffers = CudaGraphMixin.make_buffers_cudagraph(model, meta, **kwargs)
    if not draft:
        with pytest.raises(ValueError, match='bucket capacity'):
            model.fill_buffers_cudagraph(meta, **kwargs)
        ctx.dp_meta = mi.DPMeta(max_kv_seqlen=20)
        buf = meta.input_buffers['input_ids']
        model._graph_spec_txs = {buf.data_ptr(): ('rollback', buf)}
    staged = model.fill_buffers_cudagraph(meta, **kwargs)
    assert staged['state_ids'].tolist() == [2, 3, 4, -1]
    assert staged['attn_metadata'].cu_seqlens_q.tolist() == [0, 1, 5, 7, 9]
    if draft:
        assert meta.block_table_key is None and meta.input_buffers['block_offsets'].numel() == 0
    else:
        assert model._pending_spec_tx == 'rollback' and model._pending_spec_verify_input_ids is buf
        assert torch.equal(meta.input_buffers['block_offsets'][:3], inputs.block_offsets[:, :2])
        assert meta.block_table_key[0] == 7
        CudaGraphMixin.make_buffers_cudagraph(model, meta, **kwargs)
        assert meta.block_table_key is None


def test_bundled_query_defers_only_history_derived_positions(cuda_backend):
    from lmdeploy.pytorch.spec_decode.proposers.dspark import DSpark

    proposer = DSpark(SimpleNamespace(mask_token_id=99, num_speculative_tokens=5,
                                     dspark=SimpleNamespace(draft_query_len=5, bundled_draft=True)), device='cpu')
    inputs = _inputs([1, 4, 2])
    extra = ARSpecExtraInputs(target_hidden_states=torch.ones(7, 2), num_rejected_tokens=torch.tensor([5, 3, 4]))
    _, _, lengths, starts = proposer._prepare_context_materialization(inputs, extra)
    assert starts is None
    query = proposer._build_query_inputs(inputs, lengths, torch.ones(3, dtype=torch.long),
                                         query_start_positions=starts)
    assert query.target_position_ids is None
    ctx = StepContext.new(query, cuda_backend, SimpleNamespace(window_size=-1), skip_meta_prepare=True)
    assert ctx._deferred_meta and ctx.position_ids.view(3, 5)[:, 0].tolist() == [1, 13, 22]
    explicit = proposer._build_query_inputs(inputs, lengths, torch.ones(3, dtype=torch.long),
                                           query_start_positions=torch.tensor([100, 200, 300]))
    assert explicit.target_position_ids.view(3, 5)[:, 0].tolist() == [100, 200, 300]


def test_sampling_filters_and_cleanup_after_cache_hit(maker):
    seqs = maker.running_seqs
    for seq in seqs:
        seq.sampling_param.bad_words = [4, 8]
    policy = maker._make_decode_sampling_inputs(seqs)
    assert policy.bad_words_all_valid and not policy.is_pure_greedy()
    assert maker._make_decode_sampling_inputs(seqs).reuse_static
    maker.sampling_strategy.on_session_end(30)
    fresh = maker._make_decode_sampling_inputs(seqs)
    assert fresh.session_to_cleanup == [30] and not fresh.reuse_static
    assert not SamplingInputs(session_to_cleanup=[30]).is_pure_greedy()
    seqs[0].sampling_param.bad_words = []
    fresh = maker._make_decode_sampling_inputs(seqs)
    assert not fresh.bad_words_all_valid
    assert fresh.static_cache_epoch > policy.static_cache_epoch


@pytest.mark.parametrize('spec', [False, True])
@pytest.mark.parametrize('routed', [False, True])
def test_sequence_output_reads_lengths_only_for_experts(spec, routed):
    from lmdeploy.pytorch.engine.model_agent.agent import BatchedOutputs
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
    from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy

    class Delta:
        is_decoding = True

        @property
        def seq_length(self):
            assert routed
            return torch.tensor([3, 3] if spec else [1, 1])

    seqs = [SimpleNamespace(status=MessageStatus.RUNNING, update_token_ids=Mock(), finish=Mock()) for _ in range(2)]
    tokens = torch.tensor([[1, 2, -1], [3, 4, 5]]) if spec else torch.tensor([1, 3])
    experts = torch.arange(tokens.numel()) if routed else None
    outputs = BatchedOutputs(next_token_ids=tokens, stopped=torch.tensor([False, True]),
                             stop_pos=torch.tensor([-1, 0]), all_routed_experts=experts)
    strategy = ARSpecSequenceStrategy() if spec else ARSequenceStrategy()
    strategy.update_running(seqs, outputs, None, Delta())
    seqs[0].finish.assert_not_called()
    seqs[1].finish.assert_called_once()
    kwargs = seqs[1].update_token_ids.call_args.kwargs
    if spec:
        assert kwargs['stop_pos'] == 0
    if routed:
        assert kwargs['routed_experts'].tolist() == ([3, 4, 5] if spec else [1])
    else:
        assert kwargs['routed_experts'] is None


# Gate-1 and inter-step overlap contracts. CPU tensors stand in for device
# buffers so the producer tests can also run without a CUDA runtime.
def test_gate1_aligned_regions_and_padding():
    from lmdeploy.pytorch.models.deepseek_v41.dspark import (
        build_dspark_draft_sparse_indices,
        compute_v41_dspark_ring_capacity,
    )

    cap = compute_v41_dspark_ring_capacity(128, 5)
    assert cap == 144 and compute_v41_dspark_ring_capacity(128, 15) == 160
    assert cap * 584 == 84096 and cap * 584 % 128 == 0
    assert cap * 576 % 1024 == 0 and cap * 8 % 128 == 0
    # Two wraps and a partial context, including physical slot 0 and padding.
    history = torch.tensor([256, 287, 7, 20])
    slots = torch.tensor([0, 3, 2, -1])
    with forbid_cuda_sync(guard_all_tensors=True):
        indices, lens = build_dspark_draft_sparse_indices(history, slots, 5, 128, cap)
    for b, (pos, slot) in enumerate(zip(history.tolist(), slots.tolist())):
        for query in range(5):
            row = indices[5 * b + query, 0]
            if slot < 0:
                assert (row == -1).all()
                continue
            live = row[:lens[5 * b + query]] - slot * cap
            assert live.tolist() == [p % 128 for p in range(max(0, pos - 128), pos)] + list(range(128, 133))
            assert not (live >= 136).any()
            assert (row[live.numel():] == -1).all()


@pytest.mark.parametrize('call', [
    lambda t: t.item(), lambda t: t.tolist(), lambda t: t.cpu(), lambda t: t.numpy(),
    lambda t: t.to('cpu'), lambda t: t.to(device=torch.device('cpu')), bool, int, float,
    lambda t: torch.cuda.synchronize(), lambda t: torch.cuda.Event.synchronize(None),
    lambda t: torch.cuda.Stream.synchronize(None),
])
def test_guard_forbids_sync_and_restores_on_failure(call):
    value = torch.tensor([4])
    funcs = (torch.cuda.synchronize, torch.cuda.Stream.synchronize, torch.cuda.Event.synchronize, torch.Tensor.to)
    with pytest.raises(RuntimeError, match='Forbidden CUDA host synchronization in decode hot path'):
        with forbid_cuda_sync(strict_tensor_sync=True, guard_all_tensors=True):
            call(value)
    assert funcs == (torch.cuda.synchronize, torch.cuda.Stream.synchronize,
                     torch.cuda.Event.synchronize, torch.Tensor.to)
    assert value.to('cpu').numpy().tolist() == [4]


def test_guard_nested_and_debug_mode(monkeypatch):
    value = torch.tensor([3])
    modes = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_sync_debug_mode', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'set_sync_debug_mode', modes.append)
    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda self: self is value))
    for fail in (False, True):
        try:
            with forbid_cuda_sync():
                assert torch.tensor([2]).item() == 2
                assert value.to(torch.int32).dtype == torch.int32
                with forbid_cuda_sync(strict_tensor_sync=False):
                    assert value.item() == 3
                    with pytest.raises(RuntimeError, match='Forbidden CUDA'):
                        torch.cuda.synchronize()
                with pytest.raises(RuntimeError, match='Forbidden CUDA'):
                    value.tolist()
                if fail:
                    raise ValueError('guarded')
        except ValueError as exc:
            assert str(exc) == 'guarded'
        assert value.item() == 3
    assert modes == ['error', 1, 'error', 1]


@pytest.mark.parametrize('method', [None, 'deepseek_mtp', 'dspark'])
def test_dp_planned_draft_counts(method):
    from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent

    agent = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
    agent.method = method
    agent.specdecode_config = SimpleNamespace(dspark=SimpleNamespace(draft_query_len=5))
    inputs = _inputs([6, 6, 512, 512])
    assert agent.get_planned_draft_num_tokens(inputs) == inputs.input_ids.numel()
    inputs.is_decoding = False
    assert agent.get_planned_draft_num_tokens(inputs) == inputs.input_ids.numel()
    inputs.num_draft_seqs = 3
    assert agent.get_planned_draft_num_tokens(inputs) == (15 if method == 'dspark' else 1036)
    inputs.num_draft_seqs = 4
    assert agent.get_planned_draft_num_tokens(inputs) == (20 if method == 'dspark' else 1036)
    inputs.num_draft_seqs = 0
    assert agent.get_planned_draft_num_tokens(inputs) == (5 if method == 'dspark' else 1036)
    if method == 'dspark':
        inputs.num_draft_seqs = torch.empty(1, device='meta')
        with pytest.raises(ValueError, match='host'):
            agent.get_planned_draft_num_tokens(inputs)


def test_av_identity_slots_and_no_host_reads(monkeypatch):
    from lmdeploy.pytorch.backends.default.rejection_sampling import DefaultRejectionSamplingImpl
    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import (
        DSparkAdaptiveVerification,
        expand_sampling_inputs_packed,
        packed_rejection_sample,
        try_pure_greedy_rejection_sample,
    )

    worker = BaseModelAgent.__new__(BaseModelAgent)
    slots = worker._av_decode_slots_cpu = np.array([2, 3, 4])
    inputs = _inputs([6, 6, 6])
    delta = ModelInputsDelta(None, None, None, 6, 50, 100, is_identity=True, batch_size=3)
    drafts = torch.arange(15).view(3, 5)
    confs = torch.tensor([[0.01] * 5, [0.99, 0.98, 0.9, 0.01, 0.01], [0.7, 0.01, 0.01, 0.01, 0.01]])
    extra = ARSpecExtraInputs(output_draft_token_ids=drafts, draft_confidences=confs)
    av = DSparkAdaptiveVerification(5, max_slots=8, device='cpu', confidence_threshold=0.5)
    av.set_cost_curves([(1, 10.)], [(1, 1.), (20, 1.)])
    impl = DefaultRejectionSamplingImpl()
    sampler = SimpleNamespace(num_spec_tokens=5, specdecode_config=SimpleNamespace(model_config=None),
                              rejection_sampler=SimpleNamespace(_impl=impl))
    policy = SamplingInputs(batch_size=3, max_top_k=1, random_offsets=torch.arange(3),
                            sequence_ids=torch.arange(3), generated_ids_cpu=np.ones((3, 2), dtype=np.int64),
                            generated_ids=torch.ones((3, 2), dtype=torch.long), num_ignore_eos=torch.zeros(3),
                            response_formats=(None,) * 3, logits_processors=[None] * 3,
                            session_ctx=[{'seq': i} for i in range(3)], logprob_extra_token_ids=torch.tensor([99]))
    data = _buffers([1, 4, 2], 2)
    with forbid_cuda_sync(strict_tensor_sync=True, guard_all_tensors=True):
        for indices in (None, np.empty(0, dtype=np.int64)):
            delta.indice_cpu = indices
            worker._reindex_av_slots(delta)
            assert worker._av_decode_slots_cpu is slots
        av.record_confidences(confs, inputs.state_offsets)
        av.record_confidences(confs, inputs.state_offsets)  # Supersede the first proposal.
        packed, extra = av.pack_verify_inputs(inputs, extra, slots_cpu=slots)
        layout = extra.verification_layout
        assert layout.draft_budget == 3 and layout.rows.numel() == 6
        expanded = expand_sampling_inputs_packed(policy, layout, draft_token_ids=drafts)
        assert expanded.generated_ids_cpu is None and expanded.generated_ids.shape == (6, 7)
        assert expanded.logprob_extra_token_ids is policy.logprob_extra_token_ids
        assert torch.equal(expanded.sequence_ids, layout.rows)
        policy.generated_ids = None
        assert expand_sampling_inputs_packed(policy, layout).generated_ids_cpu is None
        logits = torch.arange(6 * 32, dtype=torch.float32).view(6, 32)
        extra.target_logits = logits
        result = try_pure_greedy_rejection_sample(sampler, packed, extra, policy, layout, {})
        ids, rejected, next_token = packed_rejection_sample(impl, logits, drafts, expanded, None, layout, policy)
        assert torch.equal(result.output_token_ids, ids)
        stopping = ARSpecStoppingCriteria(torch.tensor([1, 2, 3]))
        _, _, stopping = stopping.step(next_token, torch.tensor([[31], [-1], [6]]), extra_inputs=result)
        result.output_draft_token_ids = drafts
        step = ARSpecStepInputs(model_inputs=inputs, extra_inputs=result, _num_spec_tokens=5)
        step.reindex(delta)
        step.step_decode(inputs, result, stopping, policy.get_delta(), next_token, None, None)
        staging.fill_v41_dspark_decode_graph_inputs(**data)
    assert rejected.tolist() == [5, 5, 5] and step.model_inputs.history_lengths.tolist() == [1, 11, 21]
    worker._reindex_av_slots(ModelInputsDelta(None, None, np.array([2, 0]), 6, 50, 100))
    assert worker._av_decode_slots_cpu.tolist() == [4, 2]
    # No mirror on an imported CUDA request uses neutral predictions, never a device readback.
    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda self: self is inputs.state_offsets))
    with forbid_cuda_sync(guard_all_tensors=True):
        assert av.select_decode_budget(inputs) == 15
        with pytest.raises(ValueError, match='exact_total_tokens'):
            av.build_layout(inputs.state_offsets, torch.ones(3), 2)


def test_probabilistic_packed_sampling_under_guard(monkeypatch):
    from lmdeploy.pytorch.backends.default.multinomial_sampling import DefaultMultinomialSamplingImpl
    from lmdeploy.pytorch.backends.default.rejection_sampling import DefaultRejectionSamplingImpl
    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import (
        DSparkAdaptiveVerification,
        expand_sampling_inputs_packed,
        packed_rejection_sample,
    )

    monkeypatch.setattr('lmdeploy.pytorch.engine.logits_process._multinomial_sampling',
                        DefaultMultinomialSamplingImpl().forward)
    av = DSparkAdaptiveVerification(5, max_slots=4, device='cpu')
    confs = torch.tensor([[0.01] * 5, [0.9, 0.9, 0.9, 0.01, 0.01], [0.5, 0.01, 0.01, 0.01, 0.01]])
    policy = SamplingInputs(batch_size=3, max_top_k=4, random_offsets=torch.arange(3),
                            random_seeds=torch.arange(3) + 42, num_ignore_eos=torch.zeros(3))
    drafts = torch.arange(15).view(3, 5)
    with forbid_cuda_sync(guard_all_tensors=True):
        layout = av.build_layout(torch.arange(3), torch.full((3,), 5), 4,
                                 confidence_probs=confs, exact_total_tokens=7)
        expanded = expand_sampling_inputs_packed(policy, layout)
        ids, rejected, last = packed_rejection_sample(DefaultRejectionSamplingImpl(), torch.randn(7, 32), drafts,
                                                      expanded, torch.full((3, 5, 32), 1 / 32), layout, policy)
    assert layout.q_seqlens.tolist() == [1, 4, 2]
    assert torch.equal((ids >= 0).sum(1), 6 - rejected)
    assert torch.equal(ids.gather(1, (5 - rejected)[:, None]).flatten(), last)
    assert (6 - rejected <= layout.q_seqlens).all()


def test_zero_budget_consensus_even_when_followers_disagree(monkeypatch):
    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import DSparkAdaptiveVerification

    dist = torch.distributed
    av = DSparkAdaptiveVerification(5, max_slots=4, device='cpu', confidence_threshold=0.9)
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_world_size', lambda group: 2)
    monkeypatch.setattr(dist, 'get_global_rank', lambda group, rank: 4 + rank)
    rank, packets = 0, []
    monkeypatch.setattr(dist, 'get_rank', lambda group: rank)

    def broadcast(tensor, src, group):
        assert src == 4 and group == 'gloo' and tensor.device.type == 'cpu'
        if rank == 0:
            packets.append(tensor.clone())
        else:
            tensor.copy_(packets[0])

    monkeypatch.setattr(dist, 'broadcast', broadcast)
    with forbid_cuda_sync(guard_all_tensors=True):
        av.record_confidences(torch.zeros(1, 5), torch.tensor([0]))
        av.record_confidences(torch.zeros(1, 5), torch.tensor([0]))
        root = av.select_budget(np.array([5]), np.array([0]), tp_group='gloo')
        rank = 1
        av.record_confidences(torch.ones(1, 5), torch.tensor([0]))
        av.record_confidences(torch.ones(1, 5), torch.tensor([0]))
        follower = av.select_budget(np.array([5]), np.array([0]), tp_group='gloo')
        assert root == follower == (0, 1.)
        monkeypatch.setattr(dist, 'get_world_size', lambda group: 1)
        assert av.select_budget(np.array([5]), np.array([0]), tp_group='gloo')[0] > 0
        assert len(packets) == 1


def test_confidence_ring_backpressure_reset_and_padding():
    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import _StaleConfidenceRing

    ring = _StaleConfidenceRing(4, 2, torch.device('cpu'), ring_depth=3)
    ring._events = [Mock() for _ in range(3)]
    for ev in ring._events:
        ev.query.return_value = False
    slots = torch.tensor([0, -1, 2])
    with forbid_cuda_sync(guard_all_tensors=True):
        for value in (0.2, 0.4, 0.6):
            ring.record(torch.tensor([[value] * 2, [0.] * 2, [value] * 2]), slots)
        assert len(ring._pending) == 2
        assert np.allclose(ring.read_stale_np(np.array([0, 2])), 1.)
        assert torch.allclose(ring.live_gpu[0], torch.full((2,), 0.6))
        ring.reset_slots([2])
        ring._events[1].query.return_value = True
        assert np.allclose(ring.read_stale_np(np.array([0, 2])), [[0.2] * 2, [1.] * 2])
        ring._events[2].query.return_value = True
        assert np.allclose(ring.read_stale_np(np.array([0, 2])), [[0.4] * 2, [1.] * 2])
        for ev in ring._events:
            ev.synchronize.assert_not_called()


def _cpu_draft():
    """Use real sequential Markov sampling with a small CPU head and no CUDA
    transformer."""
    from lmdeploy.pytorch.models.deepseek_v41.dspark import DSparkConfidenceHead

    model = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
    torch.nn.Module.__init__(model)
    model.layers = torch.nn.ModuleList()
    model._in_online_weight_update = False
    model._load_buffers = {}
    model.args = SimpleNamespace(dim=8, vocab_size=32, window_size=128)
    model.dspark_draft_query_len = model.dspark_num_speculative_tokens = 5
    model.dspark_sample_from_anchor = True
    model.norm = torch.nn.Identity()
    model.set_output_head(torch.nn.Linear(8, 32))
    model.markov_head = SimpleNamespace(head_type='vanilla', markov_w1=torch.nn.Embedding(32, 4),
                                        markov_w2=torch.nn.Linear(4, 32), init_state=lambda *_: None)
    model.confidence_head = DSparkConfidenceHead(8, 4, with_markov=True, device='cpu')
    model._sample_work_f32 = None
    return model


def test_proposal_sampling_workspace_and_lifecycle():
    model = _cpu_draft()
    hidden = torch.randn(15, 8)
    ids = torch.arange(15)[None]
    probs = torch.empty(3, 5, 32)
    with forbid_cuda_sync(guard_all_tensors=True):
        greedy, _, _ = model.sample_proposal(hidden, ids)
        assert model._sample_work_f32 is None
        mixed, confidences, actual_probs = model.sample_proposal(
            hidden, ids, temperature=torch.ones(3), is_greedy=torch.tensor([True, False, False]),
            return_draft_probs=True, draft_probs_out=probs)
        buf = model._sample_work_f32
        assert buf.shape == (3, 32) and buf.dtype == torch.float32
        assert actual_probs.data_ptr() == probs.data_ptr() != buf.data_ptr()
        assert confidences.shape == (3, 5)
        model.sample_proposal(hidden[:5], ids[:, :5], temperature=0.85)
        assert model._sample_work_f32 is buf
        tmp = model._sample_probs_f32
        model.sample_proposal(hidden[:5], ids[:, :5], temperature=0.85)
        assert model._sample_probs_f32 is tmp
        model.sample_proposal(torch.randn(20, 8), torch.arange(20)[None], temperature=1.)
        assert model._sample_work_f32.shape == (4, 32)
    assert torch.equal(mixed[0], greedy[0])
    torch.testing.assert_close(probs.sum(-1), torch.ones(3, 5))
    model.on_sleep(1)
    assert model._sample_work_f32 is model._sample_probs_f32 is None
    model.sample_proposal(hidden, ids, temperature=1.)
    model.on_release()
    assert model._sample_work_f32 is model._sample_probs_f32 is None


def test_decode_materialization_never_slices_prefill(monkeypatch):
    model = _cpu_draft()
    model.num_stages = 0
    inputs = _inputs([1, 4, 2])
    inputs.max_q_seqlen = 256  # Overestimated bound must not select prefill slicing.
    inputs.history_lengths = torch.tensor([127, 254, 287])
    seen = {}
    monkeypatch.setattr(model, '_slice_prefill_context_with_internal_save',
                        lambda *a, **kw: pytest.fail('decode entered prefill host path'))

    def capture(hidden, pos, slot, ring, states):
        seen.update(pos=pos, slot=slot, ring=ring)

    monkeypatch.setattr(model, '_run_context_kv_proj_and_pack', capture)
    with forbid_cuda_sync(guard_all_tensors=True):
        model.materialize_context_direct(inputs, torch.randn(7, 8), SimpleNamespace(),
                                         accepted_lengths=torch.tensor([1, 2, 1]), eager_mode=True)
    assert seen['ring'].tolist() == [127, 126, 127, -1, -1, 31, -1]
    assert seen['slot'].tolist() == [2, 3, 3, -1, -1, 4, -1]


@pytest.mark.parametrize('lengths', [[1, 1, 1], [6, 6, 6], [1, 4, 2]])
def test_target_decode_geometry_under_guard(lengths, monkeypatch):
    from lmdeploy.pytorch.backends.cuda.attention import v41

    inputs = _inputs(lengths)
    inputs.history_lengths = torch.tensor([143, 144, 287])
    ctx = SimpleNamespace(is_decoding=True, cache_config=SimpleNamespace(block_size=64),
                          model_config=SimpleNamespace(v4_ring_storage_capacity=144),
                          sum_kv_seqlen=inputs.sum_kv_seqlen, input_ids=inputs.input_ids, max_q_seqlen=max(lengths))
    attn = SimpleNamespace(q_seqlens=inputs.seq_length, kv_seqlens=inputs.seq_length + inputs.history_lengths,
                           cu_seqlens_q=None, block_offsets=inputs.block_offsets)
    # Only replace device-specific sparse-index launchers. Execute the real
    # packed token mapping, slot offsets and compressed-length computation.
    def single(kv, start, padded, window, ring_capacity):
        assert (window, ring_capacity) == (128, 144)
        zeros = torch.zeros_like(kv).int()
        return zeros[:, None, None], zeros, start % ring_capacity, zeros[:, None, None], zeros

    def verify(kv, start, q, seq, pos, slot, window, *, ring_capacity, use_batch_as_slot, bidirectional):
        assert (window, ring_capacity) == (128, 144)
        assert not use_batch_as_slot and not bidirectional
        zeros = torch.zeros_like(pos).int()
        return (zeros[:, None, None], zeros, zeros, slot[seq], (start[seq] + pos) % ring_capacity,
                zeros[:, None, None], zeros, zeros.bool())

    monkeypatch.setattr(v41, 'build_decode_window_sparse_indices', single)
    monkeypatch.setattr(v41, 'build_decode_verify_window_sparse_indices', verify)
    with forbid_cuda_sync(guard_all_tensors=True):
        meta = v41.V41AttentionMetadata.from_step_context(attn, ctx, slot=inputs.state_offsets)
    assert meta.sum_q_seqlen == sum(lengths) and meta.ring_storage_capacity == 144
    assert meta.cu_q_seqlens.tolist() == [0, *np.cumsum(lengths)]
    if max(lengths) == 1:
        assert meta.decode_window.window_pos.tolist() == [143, 0, 143]
    else:
        assert not meta.decode_verify.needs_window_scratch
        assert meta.decode_verify.write_pos.tolist() == [
            (offset + i) % 144 for offset, n in zip([143, 144, 287], lengths) for i in range(n)]


def test_step_decode_ping_pong_buffers(monkeypatch):
    step = ARSpecStepInputs(_num_spec_tokens=5)
    step.model_inputs = _inputs([6, 6])
    extra = ARSpecExtraInputs(output_draft_token_ids=torch.arange(10).view(2, 5), num_rejected_tokens=torch.zeros(2))
    sampling = SamplingInputsDelta(torch.zeros(2), torch.zeros(2))
    outputs = []
    for turn in range(3):
        ids = torch.tensor([turn, turn + 1])
        old = step.model_inputs.input_ids
        before = old.clone()
        monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda self: self is ids))
        with forbid_cuda_sync(guard_all_tensors=True):
            step.step_decode(step.model_inputs, extra, None, sampling, ids, None, None)
        assembled = step.model_inputs.input_ids
        assert torch.equal(before, old)
        assert assembled.data_ptr() not in (ids.data_ptr(), extra.output_draft_token_ids.data_ptr(), old.data_ptr())
        assert torch.equal(assembled.view(2, 6)[:, 0], ids)
        outputs.append(assembled.data_ptr())
    assert outputs[0] == outputs[2]


def _output(spec, batch=2, offset=0):
    from lmdeploy.pytorch.engine.model_agent.agent import BatchedOutputs
    from lmdeploy.pytorch.strategies.ar.model_agent import ARExtraOutputs
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraOutputs

    ids = torch.arange(batch * 6).reshape(batch, 6) + offset if spec else torch.arange(batch) + offset
    extra = ARSpecExtraOutputs(draft_token_ids=ids[:, 1:].clone()) if spec else ARExtraOutputs()
    return BatchedOutputs(ids, torch.arange(batch) % 2 == 1, stop_pos=torch.arange(batch, dtype=torch.int32) - 1,
                          extra_outputs=extra, spec_state_committed=spec, ssm_state_access_id=17)


@pytest.fixture
def transfer_agent(monkeypatch):
    from contextlib import nullcontext

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.cache_config = SimpleNamespace(max_batches=4, compact_state_capacity=None)
    agent.dist_config = SimpleNamespace(dp=1)
    agent._pre_in_que = agent._in_que = None
    agent._out_que = asyncio.Queue()
    agent.out_stream, agent._d2h_stream = Mock(), Mock()
    agent._reset_d2h_buffers()
    agent._release_completed_h2d_transfers = Mock()
    agent.strategy_factory = SimpleNamespace(build_step_inputs=ARSpecStepInputs)
    agent.spec_agent = Mock()
    events, copies, recorded = [], [], []
    empty, copy = torch.empty, torch.Tensor.copy_

    def mock_event():
        event = Mock()
        event.query.return_value = True
        events.append(event)
        return event

    def pinned_empty(*args, **kwargs):
        assert kwargs.pop('pin_memory') and kwargs['device'] == 'cpu'
        return empty(*args, **kwargs)

    in_copy = False

    def capture_copy(dst, src, non_blocking=False):
        nonlocal in_copy
        if not in_copy:
            copies.append((src, non_blocking))
        in_copy = True
        try:
            return copy(dst, src)
        finally:
            in_copy = False

    monkeypatch.setattr(torch.cuda, 'Event', mock_event)
    monkeypatch.setattr(torch.cuda, 'stream', lambda stream: nullcontext())
    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda self: True))
    monkeypatch.setattr(torch.Tensor, 'record_stream', lambda t, stream: recorded.append((t, stream)))
    monkeypatch.setattr(torch.Tensor, 'copy_', capture_copy)
    monkeypatch.setattr(torch, 'empty', pinned_empty)
    return agent, events, copies, recorded


@pytest.mark.parametrize('spec', [False, True])
def test_output_stream_event_order_pool_and_ownership(transfer_agent, spec):
    agent, events, copies, recorded = transfer_agent
    output = _output(spec)
    agent._push_output(output)
    assert len(events) == 2 and len(copies) == (4 if spec else 3)
    events[0].record.assert_called_once_with()
    agent._d2h_stream.wait_event.assert_called_once_with(events[0])
    events[1].record.assert_called_once_with(agent._d2h_stream)
    assert all(nonblocking for _, nonblocking in copies)
    assert [id(t) for t, stream in recorded if stream is agent._d2h_stream] == [id(t) for t, _ in copies]
    agent.out_stream.wait_event.assert_not_called()
    pool = agent._d2h_spec_free_buffers if spec else agent._d2h_ar_free_buffers
    assert not pool
    buf = agent._d2h_slots[id(output)][0]
    events[1].query.return_value = False
    first = asyncio.run(agent.get_output_async())
    events[1].synchronize.assert_called_once()
    events[0].synchronize.assert_not_called()
    assert first.new_token_timestamp > 0 and first.ssm_state_access_id == 17
    assert first.spec_state_committed == spec
    assert pool[-1] is buf and not agent._d2h_slots
    agent._push_output(_output(spec, batch=1, offset=100))
    assert not pool
    second = asyncio.run(agent.get_output_async())
    events[-1].synchronize.assert_not_called()
    assert pool[-1] is buf
    for answer, original in ((first, _output(spec)), (second, _output(spec, batch=1, offset=100))):
        for field in ('next_token_ids', 'stopped', 'stop_pos'):
            tensor, expected = getattr(answer, field), getattr(original, field)
            assert tensor.dtype == expected.dtype and torch.equal(tensor, expected)
        if spec:
            assert torch.equal(answer.extra_outputs.draft_token_ids, original.extra_outputs.draft_token_ids)
            assert answer.extra_outputs.draft_token_ids.data_ptr() != buf[-1].data_ptr()
    # Two pending steps cannot ever borrow the same pinned slot.
    a, b = _output(spec), _output(spec)
    agent._push_output(a)
    agent._push_output(b)
    assert agent._d2h_slots[id(a)][0] is not agent._d2h_slots[id(b)][0]
    agent._clear_queues()
    assert agent._out_que.empty() and not agent._d2h_slots
    assert not agent._d2h_ar_free_buffers and not agent._d2h_spec_free_buffers


@pytest.mark.parametrize('action', ['reset', 'sleep', 'release'])
def test_output_pools_cleared_on_lifecycle(transfer_agent, action, monkeypatch):
    agent, _, _, _ = transfer_agent
    for spec in (False, True):
        agent._push_output(_output(spec))
        asyncio.run(agent.get_output_async())
    assert agent._d2h_ar_free_buffers and agent._d2h_spec_free_buffers
    agent._push_output(_output(False))
    agent._checkpoint_engine_zmq_ctx = agent.memdecode_agent = agent.pd_runtime = agent.kv_connector = None
    agent.reset_graph_runner = Mock()
    agent.state = SimpleNamespace(is_sleeping=False, to_sleep=asyncio.Event())
    agent.patched_model = Mock()
    agent._advance_rl_store_weight_version = Mock()
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(torch.cuda, 'empty_cache', Mock())
    if action == 'reset':
        agent.reset_runtime_state()
    elif action == 'sleep':
        asyncio.run(agent.sleep())
    else:
        agent.release()
    assert not agent._d2h_slots and not agent._d2h_ar_free_buffers and not agent._d2h_spec_free_buffers


@pytest.mark.parametrize('spec', [False, True])
def test_heavy_output_packs_controls_once(transfer_agent, spec, monkeypatch):
    from lmdeploy.pytorch.engine.model_agent.agent import BatchedLogProbs

    agent, events, copies, _ = transfer_agent
    out = _output(spec)
    out.logprobs = BatchedLogProbs(torch.randn(2, 3), torch.arange(6).view(2, 3))
    out.all_routed_experts = torch.arange(12).view(2, 6)
    agent._push_output(out)
    assert len(events) == 1 and not copies and not agent._d2h_slots
    original = torch.Tensor.cpu
    transfers = []

    def track_cpu(t):
        transfers.append(t.numel())
        return original(t)

    monkeypatch.setattr(torch.Tensor, 'cpu', track_cpu)
    actual = asyncio.run(agent.get_output_async())
    assert transfers[0] == out.next_token_ids.numel() + 4
    for field in ('next_token_ids', 'stopped', 'stop_pos', 'all_routed_experts'):
        a, b = getattr(actual, field), getattr(out, field)
        assert a.dtype == b.dtype and torch.equal(a, b)
    assert torch.equal(actual.logprobs.vals, out.logprobs.vals)
    assert torch.equal(actual.logprobs.indices, out.logprobs.indices)
    if spec:
        assert torch.equal(actual.extra_outputs.draft_token_ids, out.extra_outputs.draft_token_ids)


def test_confidence_copy_stream_does_not_overwrite_busy_slots(monkeypatch):
    from contextlib import nullcontext

    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import _StaleConfidenceRing

    ring = _StaleConfidenceRing(4, 2, torch.device('cpu'))
    ring.is_cuda = True
    ring._events = [Mock(), Mock()]
    ring._events[1].query.return_value = False
    ring._copy_stream = Mock()
    producer, copies, recorded = object(), [], []
    copy = torch.Tensor.copy_

    in_copy = False

    def capture(dst, src, non_blocking=False):
        nonlocal in_copy
        if not in_copy:
            copies.append((dst, src, non_blocking))
        in_copy = True
        try:
            return copy(dst, src)
        finally:
            in_copy = False

    monkeypatch.setattr(torch.cuda, 'current_stream', lambda device: producer)
    monkeypatch.setattr(torch.cuda, 'stream', lambda stream: nullcontext())
    monkeypatch.setattr(torch.Tensor, 'record_stream', lambda t, stream: recorded.append((t, stream)))
    monkeypatch.setattr(torch.Tensor, 'copy_', capture)
    with forbid_cuda_sync(guard_all_tensors=True):
        ring.record(torch.full((1, 2), 0.5), torch.tensor([1]))
        ring.record(torch.full((1, 2), 0.1), torch.tensor([1]))
        ring._copy_stream.wait_stream.assert_called_once_with(producer)
        ring._events[1].record.assert_called_once_with(ring._copy_stream)
        assert len(copies) == 2 and copies[1][0] is ring._cpu_slots[1] and copies[1][2]
        assert copies[1][1] is ring._gpu_staging[1] and recorded[0][1] is ring._copy_stream
        assert np.allclose(ring.read_stale_np(np.array([1])), 1.)
        ring.reset_all()
        ring._events[1].query.return_value = True
        assert np.allclose(ring.read_stale_np(np.array([1])), 1.)
        ring._events[1].synchronize.assert_not_called()


def test_cancelled_d2h_wait_never_recycles_unfinished_storage(transfer_agent, monkeypatch):
    agent, events, _, _ = transfer_agent
    packet = _output(True)
    agent._push_output(packet)
    buffers = agent._d2h_slots[id(packet)][0]
    events[-1].query.return_value = False

    async def cancel_wait(fn):
        assert fn is events[-1].synchronize
        raise asyncio.CancelledError()

    monkeypatch.setattr(asyncio, 'to_thread', cancel_wait)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(agent.get_output_async())
    assert not agent._d2h_slots and not agent._d2h_spec_free_buffers
    next_packet = _output(True)
    agent._push_output(next_packet)
    assert agent._d2h_slots[id(next_packet)][0] is not buffers


def test_flatten_uses_actual_slot_capacity(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda import v4_flatten_kv

    constants = []

    class Capture:
        def __getitem__(self, grid):
            return lambda *args, **kw: constants.append((kw['WINDOW_SIZE'], kw['RING_CAP']))

    monkeypatch.setattr(v4_flatten_kv, '_flatten_v4_kv_kernel', Capture())
    for cap in (128, 144):
        v4_flatten_kv.flatten_v4_kv(
            torch.zeros(2, cap, 584, dtype=torch.float8_e4m3fn), torch.zeros(1, 3, dtype=torch.int32),
            torch.tensor([256]), 128, 0, 128, 128, slot=torch.tensor([1]))
    assert constants == [(128, 128), (128, 144)]


def test_dp8_gathers_mixed_draft_plan_before_forward(monkeypatch):
    from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent
    from lmdeploy.pytorch.spec_decode.proposers.base import ProposalMethod

    class Gather:
        def __init__(self, values, size, device, group):
            assert size == 8 and device == 'cpu'
            self.rows = torch.tensor([values] * size)

        async def async_wait(self):
            return self.rows

    monkeypatch.setattr('lmdeploy.pytorch.engine.model_agent.agent.DistGatherScalar', Gather)
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank = agent._dp_schedule_round = 0
    agent.state = SimpleNamespace(is_sleeping=False)
    agent.dist_config = SimpleNamespace(world_size=8, dp=8)
    agent.dist_ctx = SimpleNamespace(cpu_group=None)
    agent.enable_microbatch = False
    agent.patched_model = SimpleNamespace(update_inputs=lambda x: x)
    spec = agent.spec_agent = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
    spec._enabled, spec.method = True, 'dspark'
    spec.specdecode_config = SimpleNamespace(dspark=SimpleNamespace(draft_query_len=5))
    spec.get_proposal_method = lambda: ProposalMethod.DIFFUSION
    inputs = _inputs([6, 6, 512, 512])
    inputs.is_decoding = False
    inputs.num_draft_seqs = 3
    result, _ = asyncio.run(agent._prepare_dp_v1(inputs))
    assert result.dp_meta.dp_draft_num_tokens == [15] * 8
