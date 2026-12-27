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
    from datetime import timedelta

    import torch.distributed as dist
    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=45))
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
    finally:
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
