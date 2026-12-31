# Copyright (c) OpenMMLab. All rights reserved.
"""Gate-2 v6 transaction, admission and sampling regressions."""
import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor
from lmdeploy.pytorch.engine.request import RequestType
from lmdeploy.pytorch.nn.moe import v4_fp4
from lmdeploy.pytorch.utils import forbid_cuda_sync
from tests.pytorch.spec_decode import test_v41_dspark_gate2 as gate
from tests.pytorch.spec_decode.test_v41_dspark_gate2_v3 import _live_engine
from tests.pytorch.spec_decode.test_v41_dspark_rl_exactness_and_update import _params
from tests.pytorch.v41_checkpoint import build_tiny_model, checkpoint_tensors

worker = gate.worker


def _loaded(draft):
    model = build_tiny_model(draft)
    model.load_weights(checkpoint_tensors(model))
    model.process_weights_after_loading()
    assert model._weights_materialized and model._has_completed_initial_load
    return model


@pytest.mark.parametrize('draft', [False, True])
@pytest.mark.parametrize('rank', [0, 1])
def test_ep_cold_online_and_prewrite(monkeypatch, draft, rank):
    monkeypatch.setattr(v4_fp4, 'get_ep_world_rank', lambda: (2, rank))
    model = _loaded(draft)
    experts = model.layers[0].ffn.experts
    assert isinstance(experts.down, v4_fp4.V4ExpertWeights)
    assert experts.ep_size == 2 and experts.num_local_experts == experts.num_experts // 2
    local = rank * experts.num_local_experts
    foreign = (1 - rank) * experts.num_local_experts
    prefix = ('mtp' if draft else 'layers') + '.0.ffn.experts.'
    w = torch.full((256, 64), 19, dtype=torch.int8)
    s = torch.full((256, 4), 128, dtype=torch.uint8)
    assert torch.all(experts.down.weight[0] == 17)
    for bad, error in ((w.float(), TypeError), (w[:1], ValueError)):
        model.begin_weight_update()
        with pytest.raises(error):
            model.load_weights([(f'{prefix}{local}.w2.weight', bad)])
        assert model._online_write_generation == 0 and model._weights_materialized
        assert torch.all(experts.down.weight[0] == 17)
    model.begin_weight_update()
    model.load_weights([(f'{prefix}{foreign}.w2.weight', torch.empty(1))])
    assert model._online_write_generation == 0
    model.load_weights([(f'{prefix}{local}.w2.weight', w), (f'{prefix}{local}.w2.scale', s)])
    model.process_weights_after_loading()
    model.commit_weight_update()
    assert model._online_write_generation == 2 and model._weights_materialized
    assert torch.equal(experts.down.weight[0], w)
    assert torch.equal(experts.down.scale[0].view(torch.uint8), s)
    with pytest.raises(ValueError, match='out of range'):
        experts.validate_checkpoint_shard(w, experts.num_experts, 'down', is_scale=False)


@pytest.mark.parametrize('draft', [False, True])
def test_online_exact_shapes_dtypes_and_pairs(draft):
    model = _loaded(draft)
    prefix = 'mtp.0.' if draft else 'layers.0.'
    tensors = dict(checkpoint_tensors(model))
    names = [prefix + key for key in ('attn.wq_a.weight', 'attn.wkv.weight', 'attn.wq_b.weight',
                                      'attn.wo_b.weight', 'attn.wo_a.weight', 'ffn.shared_experts.w1.weight',
                                      'ffn.shared_experts.w2.weight', 'ffn.shared_experts.w3.weight')]
    names += [key[:-7] + '.scale' for key in names]
    names.extend([prefix + 'ffn.gate.weight', prefix + 'attn_norm.weight', prefix + 'hc_ffn_scale'])
    if draft:
        names += ['mtp.0.main_proj.weight', 'mtp.0.main_proj.scale', 'mtp.0.main_norm.weight', 'mtp.2.norm.weight',
                  'mtp.2.markov_head.embed.weight', 'mtp.2.markov_head.head.weight',
                  'mtp.2.confidence_head.proj.weight']
    else:
        names += ['head.weight', 'embed.weight', 'norm.weight', 'layers.1.attn.indexer.wq_b.weight']
    for name in names:
        tensor = tensors[name]
        bad = tensor[:1] if tensor.size(0) > 1 else tensor[:, :1]
        model.begin_weight_update()
        with pytest.raises(ValueError, match='[Ss]hape'):
            model.load_weights([(name, bad)])
        assert model._weights_materialized and model._has_completed_initial_load, name
        assert model._online_write_generation == 0 and not model._load_buffers
    key = prefix + 'attn.wq_b.weight'
    for name, bad in [(key, tensors[key].to(torch.float8_e5m2)),
                      (key + '_scale_inv', tensors[key[:-7] + '.scale']),
                      (key[:-7] + '.scale', tensors[key[:-7] + '.scale'].to(torch.int8))]:
        model.begin_weight_update()
        with pytest.raises(ValueError):
            model.load_weights([(name, bad)])
        assert model._online_write_generation == 0 and model._weights_materialized
    model.begin_weight_update()
    model.load_weights([(key, tensors[key])])
    with pytest.raises(RuntimeError, match='Unpaired .* FP8'):
        model.process_weights_after_loading()
    assert not model._weights_materialized and not model._has_completed_initial_load
    assert not model._online_fp8_weight_keys and not model._online_fp8_scale_keys


@pytest.mark.parametrize('draft', [False, True])
def test_duplicate_expert_and_wo_a_buffer_discard(draft):
    model = _loaded(draft)
    tensors = dict(checkpoint_tensors(model))
    layer = 'mtp.0.' if draft else 'layers.0.'
    wo = layer + 'attn.wo_a.weight'
    scale = wo[:-7] + '.scale'
    for key in (wo, scale):
        model.begin_weight_update()
        model.load_weights([(key, tensors[key])])
        assert model._online_write_generation == 0
        with pytest.raises(ValueError, match='Duplicate'):
            model.load_weights([(key, tensors[key])])
        assert not model._load_buffers and model._weights_materialized
        assert model._has_completed_initial_load and model._online_write_generation == 0
        model.begin_weight_update()
        model.load_weights([(key, tensors[key])])
        with pytest.raises(RuntimeError, match='Unpaired'):
            model.process_weights_after_loading()
        assert not model._load_buffers and model._weights_materialized
    model.begin_weight_update()
    model.load_weights([(scale, tensors[scale]), (wo, tensors[wo])])
    model.process_weights_after_loading()
    model.commit_weight_update()
    assert model._online_write_generation == 1
    expert = layer + 'ffn.experts.0.w2.'
    model.begin_weight_update()
    model.load_weights([(expert + f, tensors[expert + f]) for f in ('weight', 'scale')])
    with pytest.raises(ValueError, match='Duplicate .*routed expert'):
        model.load_weights([(expert + 'weight', torch.zeros_like(tensors[expert + 'weight']))])
    assert model._online_write_generation == 3 and not model._weights_materialized
    assert torch.all(model.layers[0].ffn.experts.down.weight[0] == 17)


def test_direct_merged_loader_rejects_broadcast_and_validates_both_wkv_destinations():
    model = _loaded(True)
    for mod in (model.layers[0].ffn.shared_experts.w13, model.layers[0].attn.wq_a_wkv, model.context_wkv_proj):
        for param in (mod.weight, mod.weight_scale_inv):
            before = param.view(torch.uint8).clone()
            with pytest.raises(ValueError, match='[Ss]hape'):
                mod.weight_loader(param, torch.zeros_like(param[:1]), 0)
            assert torch.equal(before, param.view(torch.uint8))
    model.begin_weight_update()
    model.context_wkv_proj.split_section[0] -= 1
    original = model.layers[0].attn.wq_a_wkv.weight.view(torch.uint8).clone()
    with pytest.raises(ValueError, match='[Ss]hape'):
        model.load_weights([('mtp.0.attn.wkv.weight', torch.ones(512, 256, dtype=torch.float8_e4m3fn))])
    assert torch.equal(original, model.layers[0].attn.wq_a_wkv.weight.view(torch.uint8))
    assert model._online_write_generation == 0 and model._weights_materialized


def _versioned(worker, draft, *, pending=False):
    worker.spec_agent.proposer.model.model = draft
    worker.cache_config.kv_transfer_config = SimpleNamespace(
        kv_connector='MooncakeStoreConnector',
        kv_connector_extra_config={'rl_weight_versioning': True, 'weight_version': 'v1'})
    worker.state.is_sleeping = True
    worker._rl_store_needs_commit = pending
    worker.build_cache_engine = Mock()


@pytest.mark.parametrize('pending', [False, True])
def test_store_clean_rejection_restores_exact_prior_state(worker, pending):
    draft = _loaded(True)
    _versioned(worker, draft, pending=pending)
    _params(worker, [('mtp.0.attn.wo_a.weight', torch.ones(256, 1024, dtype=torch.float8_e4m3fn))], finished=False)
    assert worker.get_weight_update_state() == (False, 0, ('update_params', None))
    assert not worker.can_reuse_weight_version('v1')
    with pytest.raises(ValueError, match='dtype'):
        _params(worker, [('mtp.0.main_proj.weight', torch.ones(256, 768, dtype=torch.float8_e5m2))])
    assert worker.get_weight_update_state() == (False, 0, None)
    assert worker.can_reuse_weight_version('v1') is not pending
    assert draft._weights_materialized and not draft._load_buffers
    if pending:
        with pytest.raises(RuntimeError, match='successful full weight commit'):
            worker.wakeup(['kv_cache'])
    else:
        worker.wakeup(['kv_cache'])
        worker.build_cache_engine.assert_called_once()


def _vote_prewrite(rank, rendezvous):
    import gc
    import os
    from datetime import timedelta

    import torch.distributed as dist

    os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo')
    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=45))
    agent = None
    try:
        with pytest.MonkeyPatch.context() as patch:
            agent = gate.worker.__wrapped__(patch)
            patch.setattr(v4_fp4, 'get_ep_world_rank', lambda: (2, rank))
            draft = _loaded(True)
            _versioned(agent, draft)
            agent.dist_config.world_size = 2
            agent.dist_ctx = SimpleNamespace(rank=rank, cpu_group=dist.group.WORLD, tp_group=SimpleNamespace(rank=rank))
            # An identical sparse checkpoint updates only the owner rank.
            # The other rank must still participate in the logical commit.
            _params(agent, [('mtp.0.ffn.experts.0.w2.weight', torch.ones((256, 64), dtype=torch.int8)),
                            ('mtp.0.ffn.experts.0.w2.scale', torch.ones((256, 4), dtype=torch.uint8))])
            initial = draft._online_write_generation
            assert initial == (2 if rank == 0 else 0)
            previous = agent.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version']
            assert agent.get_weight_update_state() == (False, 1, None)
            for one_writes in (False, True):
                if rank == 0:
                    bad = torch.ones(255, 768, dtype=torch.float8_e4m3fn)
                else:
                    bad = torch.ones(256, 768, dtype=torch.float8_e4m3fn if one_writes else torch.float8_e5m2)
                with pytest.raises(RuntimeError, match='rank 0: ValueError'):
                    _params(agent, [('mtp.0.main_proj.weight', bad)])
                assert agent.get_weight_update_state() == (one_writes, 1, None)
                assert draft._weights_materialized is not one_writes
                assert draft._has_completed_initial_load is not one_writes
                assert draft._online_write_generation == initial + int(one_writes and rank == 1)
                assert agent.can_reuse_weight_version(previous) is not one_writes
                if not one_writes:
                    agent.wakeup(['kv_cache'])
                    agent.state.is_sleeping = True
                else:
                    with pytest.raises(RuntimeError, match='successful full weight commit'):
                        agent.wakeup(['kv_cache'])
        dist.barrier()
    finally:
        if agent is not None:
            agent.dist_ctx = None
            agent = None
        gc.collect()
        if dist.is_initialized():
            dist.destroy_process_group()


def test_two_rank_store_zero_write_and_peer_dirty_vote(tmp_path):
    if not torch.distributed.is_gloo_available():
        pytest.skip('requires Gloo')
    torch.multiprocessing.spawn(_vote_prewrite, args=((tmp_path / 'prewrite').as_uri(),), nprocs=2)


@pytest.mark.parametrize('draft', [False, True])
def test_shape_rejection_resumes_clean_engine(worker, draft):
    model = _loaded(draft)
    if draft:
        worker.spec_agent.proposer.model.model = model
        name, shape = 'mtp.0.main_proj.weight', (255, 768)
    else:
        worker.patched_model.model = model
        name, shape = 'layers.0.attn.wq_b.weight', (4095, 64)

    async def check():
        engine = _live_engine(worker)
        payload = [(name, torch.ones(shape, dtype=torch.float8_e4m3fn))]
        engine.executor.update_params = lambda _: _params(worker, payload)
        with pytest.raises(ValueError, match='[Ss]hape'):
            await engine.async_update_params(SimpleNamespace(finished=True))
        assert engine.events == ['drain', 'resume']
        assert worker.get_weight_update_state() == (False, 0, None)
        assert model._weights_materialized and model._has_completed_initial_load and model._online_write_generation == 0
        assert not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)

    asyncio.run(check())


def test_destroy_rechecks_active_owner_after_lost_rpc_and_rejected_ipc(worker, monkeypatch):
    worker._model_update_group['B'] = object()
    monkeypatch.setattr(torch.distributed, 'destroy_process_group', Mock())
    worker._receive_checkpoint_weights = Mock(side_effect=RuntimeError('refused IPC'))

    async def check():
        engine = _live_engine(worker)
        engine.executor.destroy_weights_update_group = worker.destroy_weights_update_group
        engine.executor.update_weights_from_distributed = worker.update_weights_from_distributed
        engine.executor.update_weights_from_ipc = worker.update_weights_from_ipc
        a, b = (gate._wire_request([], group=name, finished=False) for name in ('test', 'B'))
        assert (await engine.update_weights_from_distributed(a))[0]
        assert not (await engine.update_weights_from_ipc(object(), 'not sleeping'))[0]
        assert worker.get_weight_update_state() == (False, 0, ('distributed', 'test'))
        assert engine.events == ['drain']
        engine.executor.get_weight_update_state = Mock(side_effect=RuntimeError('lost status RPC'))
        assert (await engine.destroy_weights_update_group(a))[0]
        assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        engine.executor.get_weight_update_state = worker.get_weight_update_state
        assert (await engine.update_weights_from_distributed(b))[0]
        assert engine._live_update_group == 'B'
        assert not (await engine.destroy_weights_update_group(a))[0]
        assert engine.events == ['drain'] and engine._live_update_group == 'B'
        assert (await engine.destroy_weights_update_group(b))[0]
        assert engine.events == ['drain', 'resume']
        assert not engine.req_manager.is_request_blocked(RequestType.ADD_SESSION)

    asyncio.run(check())


@pytest.mark.parametrize('sync', [True, False])
@pytest.mark.parametrize('failure', [True, False])
def test_prestart_admission_and_wakeup_guard(worker, sync, failure):
    async def check():
        engine = _live_engine(worker)
        engine._engine_loop = engine._loop_main = None
        engine.executor.update_params = lambda r: _params(worker, [('actor.weight', torch.tensor([5.]))], r.finished)

        async def send(final):
            req = SimpleNamespace(finished=final)
            if sync:
                engine.update_params(req)
            else:
                await engine.async_update_params(req)

        await send(False)
        assert worker.get_weight_update_state() == (True, 0, ('update_params', None))
        sender = engine.req_manager.build_sender()
        responses, queued = sender._gather_request([RequestType.ADD_MESSAGE], [{}])
        assert not queued and responses[0].is_done and engine.req_manager._loop_task is None
        for tags in (None, [], ['missing'], ['weights']):
            engine.wakeup(tags)
            assert engine.req_manager.is_request_blocked(RequestType.ADD_SESSION)
            assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        assert not engine.executor.wakeup_calls
        if failure:
            engine.executor.update_params = Mock(side_effect=RuntimeError('transport error'))
            with pytest.raises(RuntimeError, match='transport error'):
                await send(True)
            assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        else:
            await send(True)
            assert engine.events == ['invalidate']
            assert not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)

    asyncio.run(check())


def test_wakeup_of_unrelated_tags_and_active_live_pause(worker):
    async def check():
        engine = _live_engine(worker)
        await engine._pause_live_update()
        engine.wakeup(None)
        engine._sleeping_tags = {'weights'}
        engine.wakeup([])
        engine.wakeup(['kv_cache'])
        assert not engine.executor.wakeup_calls
        engine.wakeup(['weights'])
        assert engine.req_manager.is_request_blocked(RequestType.ADD_SESSION)
        assert 'resume' not in engine.events

    asyncio.run(check())


@pytest.mark.parametrize('fmt', [None, 'flattened_bucket'])
@pytest.mark.parametrize('broken', [False, True])
def test_failed_baseline_still_receives_bucket(worker, monkeypatch, fmt, broken):
    async def check():
        engine = _live_engine(worker)
        engine.executor.get_weight_update_state = Mock(side_effect=RuntimeError('status unavailable'))
        engine.executor.update_weights_from_distributed = worker.update_weights_from_distributed
        receive = Mock(side_effect=RuntimeError('broadcast failed') if broken else None)
        monkeypatch.setattr(torch.distributed, 'broadcast', receive)
        req = gate._wire_request(['actor.weight'])
        req.load_format = fmt
        ok, msg = await engine.update_weights_from_distributed(req)
        assert not ok and ('broadcast failed' if broken else 'status unavailable') in msg
        receive.assert_called_once()
        if not broken and not fmt:
            receive.return_value.wait.assert_called_once()
        assert ('test' in worker._model_update_group) is not broken
        assert worker.get_weight_update_state() == (False, 0, None)
        assert not engine.events and not worker.patched_model.model.aborted
        assert not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)

    asyncio.run(check())


def test_ngram_respects_minimum_length_before_forcing_stop():
    from lmdeploy.pytorch.strategies.ar.sampling import ARSamplingStrategy

    rows = [gate._policy_row(i, (7, 7), penalty=1., n=1) for i in range(3)]
    for row in rows:
        row.sampling_param.stop_words = [2]
        row.sampling_param.min_new_tokens = 4
    policy = ARSamplingStrategy(0).make_sampling_inputs(rows).to_device('cpu')
    policy.max_num_logprobs = 1
    policy.num_ignore_eos = torch.tensor([2, 1, 0])
    with forbid_cuda_sync(guard_all_tensors=True):
        logits, logp = asyncio.run(FusedLogitsProcessor(policy, logprobs_mode='processed_logprobs')(
            torch.arange(10).float().expand(3, -1).clone()))
        probs = torch.softmax(logits, dim=-1)
    assert torch.isfinite(logits).sum(1).tolist() == [9, 9, 1]
    assert logits[:2, 2].isneginf().all() and logits[2, 2] == 0
    assert not probs.isnan().any() and not logp.isnan().any()
    assert probs[:, 2].tolist() == [0., 0., 1.]
    torch.testing.assert_close(logp.exp(), probs)

def test_http_wakeup_without_tags_does_not_resume_live_tx(worker):
    import httpx
    from fastapi import APIRouter, FastAPI

    from lmdeploy.serve.core.async_engine import AsyncEngine
    from lmdeploy.serve.openai.endpoints.management import register

    async def check():
        engine = _live_engine(worker)
        engine.executor.update_params = lambda r: _params(worker, [('actor.weight', torch.ones(1))], finished=False)
        await engine.async_update_params(SimpleNamespace(finished=False))
        frontend = SimpleNamespace(engine=engine, sleeping_tags=set(), backend='pytorch')
        frontend.wakeup = AsyncEngine.wakeup.__get__(frontend)
        app, router = FastAPI(), APIRouter()
        register(router, SimpleNamespace(async_engine=frontend))
        app.include_router(router)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            response = await client.post('/wakeup', json={})
        assert response.status_code == 200
        assert engine.events == ['drain'] and not engine.executor.wakeup_calls
        assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)

    asyncio.run(check())


@pytest.mark.parametrize('is_draft', [True, False])
def test_buffered_wo_a_does_not_survive_sleep_across_transactions(worker, is_draft):
    """Gate-2 v7 P1-1: half wo_a buffered in tx A is dropped by on_sleep(1) so tx B cannot pair with it."""
    model = _loaded(is_draft)
    prefix = 'mtp.0.attn.wo_a' if is_draft else 'layers.0.attn.wo_a'
    w_shape = (model.args.o_groups * model.args.o_lora_rank,
               model.args.n_heads * model.args.head_dim // model.args.o_groups)
    s_shape = (w_shape[0] // 32, w_shape[1] // 32)
    if is_draft:
        worker.spec_agent.proposer.model.model = model
    else:
        worker.patched_model.model = model
    _params(worker, [(f'{prefix}.weight', torch.ones(w_shape, dtype=torch.float8_e4m3fn))], finished=False)
    assert model._load_buffers and model._in_online_weight_update
    assert model._online_write_generation == 0 and model._weights_materialized

    # Level-1 sleep (or level-2 frozen draft preservation) drops transient buffers without poisoning weights.
    model.on_sleep(1)
    assert not model._load_buffers and not model._in_online_weight_update
    assert model._weights_materialized and model._has_completed_initial_load

    # Tx B sending only .scale must NOT pair with tx A's discarded .weight.
    model.begin_weight_update()
    model.load_weights([(f'{prefix}.scale', torch.ones(s_shape, dtype=torch.float32))])
    assert model._online_write_generation == 0
    with pytest.raises(RuntimeError, match=r'Unpaired .*wo_a'):
        model.process_weights_after_loading()


def test_sparse_ep_nonfinal_bucket_blocks_kv_wakeup_on_nonowner_rank(worker, monkeypatch):
    """Gate-2 v7 P1-2: non-owner EP rank sets _bundled_update_pending from cross-rank vote and blocks KV wakeup."""
    from lmdeploy.pytorch.engine.weight_update import WeightManifest

    worker.dist_config.world_size = 2
    worker.dist_ctx.cpu_group = object()
    worker._has_distributed_error_vote = lambda: True
    worker.build_cache_engine = Mock()
    worker.warmup = Mock()
    # Both ranks received the same sparse EP draft bucket (canonical digest matches, local_keys=None for foreign).
    shared_digest = (2, b'canonical-ep-bucket', None)
    worker._weight_manifests = (WeightManifest(), SimpleNamespace(digest=lambda: shared_digest))
    peer_vote = ((False, True, None, shared_digest), None)
    monkeypatch.setattr(
        torch.distributed, 'all_gather_object',
        lambda votes, local, group: votes.__setitem__(0, peer_vote) or votes.__setitem__(1, local),
    )
    assert worker._gather_first_rank_error(None) is None
    assert worker._voted_touched == (False, True)
    assert worker._bundled_update_pending is True
    assert worker.has_dirty_weight_update() is True
    with pytest.raises(RuntimeError, match='committed target/draft weight update'):
        worker.wakeup(['kv_cache'])
    worker.build_cache_engine.assert_not_called()
    worker.warmup.assert_not_called()

    # Even with dirty=False, an active open tx uniformly rejects KV wakeup.
    worker._bundled_update_pending = False
    worker._voted_touched = (False, False)
    worker._active_weight_tx_source = ('distributed', 'test', (1, 123))
    with pytest.raises(RuntimeError, match='committed target/draft weight update'):
        worker.wakeup(['kv_cache'])
    worker.build_cache_engine.assert_not_called()


def test_target_peer_write_veto_after_local_prevalidation(worker):
    target = worker.patched_model.model = _loaded(False)
    target.begin_weight_update()
    with pytest.raises(ValueError, match='[Ss]hape'):
        target.load_weights([('embed.weight', torch.ones(1, 1))])
    assert target._weights_materialized and target._online_write_generation == 0
    worker._voted_touched = (True, False)
    worker._abort_updated_models()
    assert not target._weights_materialized and not target._has_completed_initial_load
    assert worker.get_weight_update_state() == (True, 0, None)
    target.begin_weight_update()
    with pytest.raises(RuntimeError, match='Missing'):
        target.process_weights_after_loading()


def test_p1_s2_1_and_2_spec_cudagraph_state_lifecycle_and_fail_closed(monkeypatch):
    """P1-S2-1 & P1-S2-2: zero-write reject preserves _graph_spec_txs,
    runner.reset() clears it, commit fails closed."""
    from lmdeploy.pytorch.backends.cuda.graph_runner.runner import CUDAGraphRunner

    target = _loaded(False)
    buf = torch.zeros((1, 6), dtype=torch.long)
    fake_tx = object()
    target._graph_spec_txs[int(buf.data_ptr())] = (fake_tx, buf)

    # Zero-write validation rejection must NOT wipe _graph_spec_txs while decode CUDA graphs survive.
    target.begin_weight_update()
    with pytest.raises(ValueError, match='[Ss]hape'):
        target.load_weights([('embed.weight', torch.ones(1, 1))])
    target.abort_weight_update(force=False)
    assert target._weights_materialized is True
    assert target._graph_spec_txs[int(buf.data_ptr())] == (fake_tx, buf)

    # CUDAGraphRunner.reset() (e.g. draft-only refresh) must clear _graph_spec_txs so stale GPU snapshots never leak.
    runner = CUDAGraphRunner.__new__(CUDAGraphRunner)
    runner.model = target
    runner._runner_meta = SimpleNamespace(padding_batch_size=1)
    runner._full_graph_runners = {1: object()}
    runner._piecewise_graph_manager = None
    monkeypatch.setattr('lmdeploy.pytorch.backends.cuda.graph_runner.runner._destroy_deepep_buffer', lambda: None)
    runner.reset()
    assert not runner._full_graph_runners and not target._graph_spec_txs

    # Fail-closed when expected multi-token verify snapshot is missing; single-token AR returns False cleanly.
    zeros = torch.zeros(1, dtype=torch.long)
    assert target.commit_spec_state({}, zeros, zeros, torch.tensor([1]), torch.tensor([1])) is False
    target._expect_spec_tx = True
    with pytest.raises(RuntimeError, match='missing its rollback snapshot'):
        target.commit_spec_state({}, zeros, zeros, torch.tensor([6]), torch.tensor([2]))


def _exercise_p1_s2_3_validate_before_tp_finalize(rank, rendezvous):
    import gc
    import os
    from contextlib import nullcontext
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from lmdeploy.pytorch.engine.model_agent import agent as agent_mod
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo')
    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=20))
    tp_pg = dist.new_group(backend='gloo')
    agent = None
    try:
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        agent.kv_connector = None
        agent.dist_config = SimpleNamespace(world_size=2)
        agent.dist_ctx = SimpleNamespace(
            rank=rank,
            cpu_group=dist.group.WORLD,
            tp_group=SimpleNamespace(rank=rank, cpu_group=tp_pg),
            attn_tp_group=SimpleNamespace(rank=rank, cpu_group=tp_pg),
        )
        agent.all_context = nullcontext
        agent.state = SimpleNamespace(is_sleeping=True)
        agent._clear_weight_round()
        tp_finalizes = 0
        aborts = 0

        class _Model(torch.nn.Module):
            def begin_weight_update(self):
                pass

            def validate_weight_update(self):
                if rank == 1:
                    raise RuntimeError('Unpaired FP8 scale on rank 1')

            def abort_weight_update(self, **kw):
                nonlocal aborts
                aborts += 1

        model = _Model()
        agent.patched_model = SimpleNamespace(get_model=lambda: model)
        agent.spec_agent = SimpleNamespace(
            get_model=lambda: None,
            shares_target_weights=False,
            allows_frozen_weight_skip=lambda: True,
        )
        agent._target_weights_touched = True

        def _tp_finalize(_target):
            nonlocal tp_finalizes
            tp_finalizes += 1
            out = [None, None]
            dist.all_gather_object(out, rank, group=tp_pg)

        with (
            patch.object(torch.cuda, 'synchronize'),
            patch.object(agent_mod, 'process_weights_after_loading', _tp_finalize),
        ):
            with pytest.raises(RuntimeError, match='Unpaired FP8 scale on rank 1'):
                agent._finalize_updated_weights()
        assert tp_finalizes == 0 and aborts == 1
        dist.barrier()
    finally:
        if agent is not None:
            agent.dist_ctx = None
            agent = None
        tp_pg = None
        gc.collect()
        if dist.is_initialized():
            dist.destroy_process_group()


def test_p1_s2_3_weight_manifest_includes_dtype_and_validates_before_tp_finalize(tmp_path):
    """P1-S2-3: WeightManifest hashes tensor dtype and local validate_weight_update() votes before TP finalize."""
    import torch.distributed as dist
    import torch.multiprocessing as mp

    from lmdeploy.pytorch.engine.weight_update import WeightManifest

    m0, m1 = WeightManifest(), WeightManifest()
    m0.extend(None, [('layers.0.attn.wq_b.weight', torch.zeros(2, 2, dtype=torch.bfloat16))])
    m1.extend(None, [('layers.0.attn.wq_b.weight', torch.zeros(2, 2, dtype=torch.float8_e4m3fn))])
    assert not WeightManifest.agree([m0.digest(), m1.digest()])
    m2 = WeightManifest()
    m2.extend(None, [('layers.0.attn.wq_b.weight', torch.zeros(2, 2, dtype=torch.bfloat16))])
    assert WeightManifest.agree([m0.digest(), m2.digest()])

    if not dist.is_gloo_available():
        pytest.skip('requires Gloo')
    mp.spawn(
        _exercise_p1_s2_3_validate_before_tp_finalize,
        args=((tmp_path / 'gloo_p1_s2_3').as_uri(),),
        nprocs=2,
    )


def _exercise_p1_s2_4_unfrozen_engram_ipc_and_update_params(rank, rendezvous):
    import base64
    import gc
    import os
    import pickle
    from contextlib import nullcontext
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    from lmdeploy.pytorch.engine.model_agent import agent as agent_mod
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.serve.openai.protocol import UpdateParamsRequest, UpdateWeightsFromIPCRequest

    os.environ['LMDEPLOY_V41_ENGRAM_FROZEN'] = '0'
    os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo')
    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=20))
    engram_pg = dist.new_group(backend='gloo')
    agent = None
    try:
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        agent.kv_connector = None
        agent.dist_config = SimpleNamespace(world_size=2)
        agent.dist_ctx = SimpleNamespace(
            rank=rank,
            cpu_group=dist.group.WORLD,
            tp_group=SimpleNamespace(rank=rank),
        )
        agent.all_context = nullcontext
        agent.state = SimpleNamespace(is_sleeping=True)
        agent._checkpoint_engine_zmq_ctx = object()
        agent._update_params_ipc_tensor = None
        agent._update_params_ipc_event = None
        agent.reset_graph_runner = lambda: None
        agent._clear_weight_round()

        engram_loads: list[list[str]] = []

        class _EngramTarget(torch.nn.Module):
            _engram_embed_names = frozenset({'layers.1.engram.embed.weight', 'layers.1.engram.embed.scale'})

            def __init__(self):
                super().__init__()
                self._online_write_generation = 0

            def begin_weight_update(self):
                pass

            def load_weights(self, weights):
                items = list(weights)
                embeds = [k for k, _ in items if k in self._engram_embed_names]
                if embeds:
                    # Simulate shared Engram collective: must be reached identically by both ranks!
                    gathered = [None, None]
                    dist.all_gather_object(gathered, embeds, group=engram_pg)
                    assert gathered[0] == gathered[1] == embeds
                    engram_loads.append(embeds)
                if items:
                    self._online_write_generation += 1

            def abort_weight_update(self, **kw):
                pass

            def commit_weight_update(self):
                pass

        class _Draft(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self._online_write_generation = 0

            def load_weights(self, weights):
                if list(weights):
                    self._online_write_generation += 1

        model = _EngramTarget()
        draft = _Draft()
        agent.patched_model = SimpleNamespace(get_model=lambda: model)
        agent.spec_agent = SimpleNamespace(
            get_model=lambda: draft,
            shares_target_weights=False,
            allows_frozen_weight_skip=lambda: True,
            split_updated_weights=lambda ws: (
                [(k, v) for k, v in ws if not k.startswith('mtp.')],
                [(k, v) for k, v in ws if k.startswith('mtp.')],
            ),
        )

        # 1. Rank-asymmetric IPC buckets (different splits + ordering): deferred Engram applies uniformly!
        w_eng = torch.ones(2, 2, dtype=torch.float8_e4m3fn)
        s_eng = torch.ones(2, 1, dtype=torch.uint8)
        w_main = torch.ones(2, 2, dtype=torch.bfloat16)
        w_mtp = torch.ones(2, 2, dtype=torch.bfloat16)
        buckets_by_rank = {
            0: [[('a.weight', w_main), ('b.weight', w_main)],
                [('mtp.w', w_mtp), ('layers.1.engram.embed.scale', s_eng), ('layers.1.engram.embed.weight', w_eng)]],
            1: [[('a.weight', w_main), ('layers.1.engram.embed.weight', w_eng)],
                [('b.weight', w_main), ('mtp.w', w_mtp), ('layers.1.engram.embed.scale', s_eng)]],
        }

        def _ipc_run(_ctx, _h, *, device_id, run, post_hook):
            for bucket in buckets_by_rank[rank]:
                run(bucket)

        ipc_req = UpdateWeightsFromIPCRequest(zmq_handles={'GPU-0': 'ep0', 'GPU-1': 'ep1'})
        with (
            patch.object(agent_mod.importlib, 'import_module',
                         return_value=SimpleNamespace(update_weights_from_ipc=_ipc_run)),
            patch.object(agent_mod, 'process_weights_after_loading', lambda _t: None),
            patch.object(torch.cuda, 'current_device', return_value=rank),
            patch.object(torch.cuda, 'get_device_properties', return_value=SimpleNamespace(uuid=rank)),
            patch.object(torch.cuda, 'synchronize'),
            patch.object(torch.cuda, 'empty_cache'),
        ):
            ok, msg = agent.update_weights_from_ipc(ipc_req)
            assert ok, msg
            assert engram_loads == [['layers.1.engram.embed.scale', 'layers.1.engram.embed.weight']]

            # 2. Asymmetric IPC missing Engram on rank 1 -> rejected in pre-vote BEFORE Engram collective!
            engram_loads.clear()
            asym = {
                0: [[('a.weight', w_main), ('layers.1.engram.embed.weight', w_eng)]],
                1: [[('a.weight', w_main)]],
            }

            def _ipc_asym(_ctx, _h, *, device_id, run, post_hook):
                for bucket in asym[rank]:
                    run(bucket)

            with patch.object(agent_mod.importlib, 'import_module',
                              return_value=SimpleNamespace(update_weights_from_ipc=_ipc_asym)):
                ok, msg = agent.update_weights_from_ipc(ipc_req)
            assert not ok and 'manifest' in msg and not engram_loads

            # 3. update_params deserialization failure on rank 1 while rank 0 has Engram -> no deadlock!
            agent._dirty_weight_roles = set()
            agent._clear_weight_round()
            engram_loads.clear()
            good_payload = base64.b64encode(pickle.dumps([('layers.1.engram.embed.weight', None)])).decode()
            bad_payload = 'corrupted-base64!!!'
            req = UpdateParamsRequest(serialized_named_tensors=[good_payload, bad_payload], finished=True)
            with patch.object(agent_mod, 'ForkingPickler') as mock_fp:
                if rank == 0:
                    mock_fp.loads.return_value = [('layers.1.engram.embed.weight', (lambda *a: w_eng, [0] * 7))]
                else:
                    mock_fp.loads.side_effect = ValueError('bad rank 1 pickle')
                with pytest.raises(Exception):
                    agent.update_params(req)
            assert not engram_loads
        dist.barrier()
    finally:
        if agent is not None:
            agent.dist_ctx = None
            agent = None
        engram_pg = None
        gc.collect()
        if dist.is_initialized():
            dist.destroy_process_group()


def test_p1_s2_4_unfrozen_engram_ipc_asymmetric_buckets_and_update_params_preflight(tmp_path):
    """P1-S2-4: Unfrozen Engram over rank-asymmetric IPC & failed update_params never deadlocks collectives."""
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_gloo_available():
        pytest.skip('requires Gloo')
    mp.spawn(
        _exercise_p1_s2_4_unfrozen_engram_ipc_and_update_params,
        args=((tmp_path / 'gloo_p1_s2_4').as_uri(),),
        nprocs=2,
    )


def test_p1_s2_01_cudagraph_capture_before_replay_and_cleared_tx_fail_closed(monkeypatch):
    """P1-S2-01: first-time capture succeeds before _graph_spec_txs is populated; replay fails closed if cleared."""
    from lmdeploy.pytorch.backends.cuda.graph_runner.full_graph import CUDASingleGraphRunner
    from lmdeploy.pytorch.models.utils.cudagraph import CudaGraphMeta, CudaGraphMixin

    target = _loaded(False)
    target.args = SimpleNamespace(window_size=128)
    target._has_r2_layers = False
    target.engram_layout = None
    target._pending_spec_tx = None
    target._pending_spec_verify_input_ids = None
    target._expect_spec_tx = False

    ctx = SimpleNamespace(dp_meta=None, is_dummy=False)
    target.ctx_mgr = SimpleNamespace(current_context=lambda: ctx)
    target.update_context_cudagraph = lambda meta, context: None

    in_ids_buf = torch.zeros((1, 6), dtype=torch.long)
    block_buf = torch.zeros((1, 4), dtype=torch.long)
    meta = CudaGraphMeta(
        max_batchs=1,
        max_tokens=6,
        num_blocks=4,
        is_decoding=True,
        device=torch.device('cpu'),
        input_buffers={'input_ids': in_ids_buf, 'block_offsets': block_buf},
        output_buffers={},
        block_size=64,
        decode_query_len=6,
    )

    def _stub_fill(self, graph_meta, input_ids, position_ids, past_key_values, attn_metadata, inputs_embeds, **kw):
        return {'input_ids': graph_meta.input_buffers['input_ids']}

    monkeypatch.setattr(CudaGraphMixin, 'fill_buffers_cudagraph', _stub_fill)

    runner = CUDASingleGraphRunner.__new__(CUDASingleGraphRunner)
    runner.model = target
    runner._ctx_mgr = target.ctx_mgr
    runner.meta = meta
    runner._graph = None
    runner._use_graph = True
    runner._moe_valid_token_count = None

    attn_meta = SimpleNamespace(block_offsets=torch.zeros((1, 2), dtype=torch.long))
    call_kwargs = dict(
        input_ids=torch.zeros((1, 6), dtype=torch.long),
        position_ids=torch.zeros((1, 6), dtype=torch.long),
        past_key_values=[],
        attn_metadata=attn_meta,
        inputs_embeds=torch.zeros((1, 6, 4)),
    )

    # 1. First-time capture (_graph is None, output_buffers empty): must NOT raise before forward() populates tx.
    padded = runner._bind_inputs(**call_kwargs)
    assert ctx._cudagraph_is_replay is False
    assert padded['input_ids'] is in_ids_buf
    assert target._pending_spec_tx is None and target._expect_spec_tx is False

    # 2. Capture forward() registers the static tx in _graph_spec_txs, and graph handle + output_buffers are installed.
    fake_tx = object()
    target._graph_spec_txs[int(in_ids_buf.data_ptr())] = (fake_tx, in_ids_buf)
    runner._graph = object()
    meta.output_buffers = {'hidden_states': torch.zeros((1, 6, 4))}

    # 3. Replay binds the registered tx cleanly.
    runner._bind_inputs(**call_kwargs)
    assert ctx._cudagraph_is_replay is True
    assert target._pending_spec_tx is fake_tx and target._expect_spec_tx is True

    # 4. If _graph_spec_txs is cleared without resetting the graph runner, replay must fail closed.
    target._graph_spec_txs.clear()
    with pytest.raises(RuntimeError, match='missing its speculative rollback snapshot'):
        runner._bind_inputs(**call_kwargs)


def test_p1_s2_02_empty_bucket_rank_cleans_up_in_online_weight_update_on_peer_failure():
    """P1-S2-02: validation-started zero-write rank closes _in_online_weight_update on peer failure."""
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    target = _loaded(False)
    # Mark target as unmaterialized so _select_updated_modules includes it despite zero local writes
    # (or non-bundled role where target is always selected).
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.cache_config = SimpleNamespace(kv_transfer_config=None)
    agent.kv_connector = None
    agent.dist_config = SimpleNamespace(world_size=2)
    agent.dist_ctx = SimpleNamespace(cpu_group=object())
    agent.patched_model = SimpleNamespace(get_model=lambda: target)
    agent.spec_agent = SimpleNamespace(get_model=lambda: None, shares_target_weights=False)
    agent._clear_weight_round()

    # Zero local writes occurred, then _prepare_and_validate_updated_modules calls begin_weight_update().
    assert 0 not in agent._started_weight_roles
    assert target._in_online_weight_update is False
    agent._prepare_and_validate_updated_modules()
    assert 0 in agent._started_weight_roles
    assert target._in_online_weight_update is True

    # A peer fails validation (voted_touched=(False, False)); _abort_updated_models must clear the open flag
    # without invalidating the untouched model's weights.
    agent._abort_updated_models()
    assert target._in_online_weight_update is False
    assert target._weights_materialized is True
    assert not agent.has_dirty_weight_update()
