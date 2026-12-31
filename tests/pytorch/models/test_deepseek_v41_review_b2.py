# Copyright (c) OpenMMLab. All rights reserved.
"""Regressions for V4.1 prefix recovery, graph inputs and online weight
updates."""
import asyncio
import base64
import os
import pickle
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist

from lmdeploy.pytorch.backends.attention import AttentionMetadata, V41AttentionMetadata
from lmdeploy.pytorch.configurations.deepseek_v41 import update_cache_config
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
from lmdeploy.pytorch.engine.model_agent import agent as agent_module
from lmdeploy.pytorch.engine.weight_update import WeightUpdateRejected
from lmdeploy.pytorch.models.deepseek_v41 import engram_loader
from lmdeploy.pytorch.models.deepseek_v41.engram import EngramLayout, V41Engram
from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM, _V41ReplayBucket
from lmdeploy.pytorch.paging.block_trie.hot_swa import bounded_store_step, requires_exact
from lmdeploy.pytorch.paging.kv_load_coordinator import KVLoadAdmission
from lmdeploy.serve.openai.protocol import (
    UpdateParamsRequest,
    UpdateWeightsFromDistributedRequest,
    UpdateWeightsFromIPCRequest,
)
from lmdeploy.utils import FlattenedTensorBucket
from tests.pytorch.engine.test_model_agent import TestModelAgentWakeup as _Wakeup
from tests.pytorch.models.test_deepseek_v41_engram import _can_cuda_host_register_uva
from tests.pytorch.paging.test_v41_hot_swa_trie import _scheduler, _seed


def _model():
    model = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    torch.nn.Module.__init__(model)
    model.args = SimpleNamespace(n_layers=1, kv_source_layer_ids=[], index_source_layer_ids=[],
                                 n_routed_experts=4, window_size=128, max_position_embeddings=4096)
    model.config = SimpleNamespace()
    model.engram_layout = None
    model.has_vision = False
    model.enable_return_routed_experts = model._any_rank_return_routed_experts = False
    model.enable_deterministic = False
    model._loaded_external_keys = set()
    model._online_engram_invalidated_layers = set()
    model._are_weights_materialized = lambda: True
    return model


@pytest.mark.parametrize('ep,hook', [(1, False), (2, False), (2, True)])
def test_rank_local_checkpoint_manifest(ep, hook):
    model = _model()
    experts = SimpleNamespace(ep_size=ep, expert_offset=2 if ep > 1 else 0,
                              gate_up=SimpleNamespace(num_local_experts=4 // ep))
    if hook:
        experts.owns_expert = lambda eid: eid in (1, 3)
        experts.expert_offset = 0
    model.layers = [SimpleNamespace(ffn=SimpleNamespace(experts=experts))]
    expected = model.expected_checkpoint_weight_names()
    owned = {1, 3} if hook else ({2, 3} if ep > 1 else set(range(4)))
    for eid in range(4):
        for proj in ('w1', 'w2', 'w3'):
            for suffix in ('weight', 'scale'):
                name = f'layers.0.ffn.experts.{eid}.{proj}.{suffix}'
                assert (name in expected) == (eid in owned)
                assert (model.local_weight_update_key(name) is not None) == (name in expected)
    assert 'layers.0.ffn.shared_experts.w1.weight' in expected
    model._loaded_checkpoint_keys = expected
    assert not model.get_missing_checkpoint_weights()


@pytest.mark.parametrize('ready,placement,uva,allowed', [
    (False, 'gpu', False, False), (True, 'cpu', False, False), (True, 'cpu', True, True),
    (True, 'gpu', False, True),
])
def test_graph_gate_before_tp_padding(ready, placement, uva, allowed):
    model = _model()
    model._are_weights_materialized = lambda: ready
    store = SimpleNamespace(placement=placement, has_uva=uva)
    model.layers = [SimpleNamespace(engram=None), SimpleNamespace(engram=SimpleNamespace(store=store))]
    model.ctx_mgr = SimpleNamespace(current_context=lambda: SimpleNamespace(global_is_decoding=lambda: True))
    assert model.can_use_decode_cuda_graph(object()) is allowed
    assert model.support_cuda_graph(None, None, []) is allowed
    assert not model.support_cuda_graph(None, None, [], inputs_embeds=torch.ones(1))


def test_live_session_keeps_ring_floors_and_skips_store():
    scheduler = _scheduler()
    seq = scheduler.add_session(1).add_sequence(range(640))
    seq.set_step(301)
    seq.logical_state = 2
    pc = seq.prefix_cache
    pc.swa_kv_floor, pc.swa_write_floor, pc.swa_decoder_start = 128, 256, 256
    pc.hot_swa_restore = (0, 256, object())
    scheduler.block_trie.match(seq)
    assert (pc.swa_kv_floor, pc.swa_write_floor, pc.swa_decoder_start) == (128, 256, 256)
    assert pc.hot_swa_restore is not None
    loads = scheduler.kv_load_coordinator
    loads.lookup_enabled = True
    loads.connector = Mock()
    for target in (384, 448):
        assert loads._plan_load(seq, target - 301, 0) is None
    result = loads.try_load(seq, prealloc_size=0, evictable_seqs=[], eviction_helper=scheduler.eviction_helper)
    assert result == KVLoadAdmission.NO_LOAD
    loads.connector.get_num_new_matched_tokens.assert_not_called()
    assert (seq.num_history_ids, seq.logical_state) == (301, 2)
    # A fresh Turn-1 request with a local prefix hit (logical_state == -1) may still extend remotely.
    seq_fresh = scheduler.add_session(2).add_sequence(range(640))
    seq_fresh.set_step(128)
    assert seq_fresh.logical_state == -1
    assert loads._plan_load(seq_fresh, 256, 0).remote_step == 384


def test_remote_plan_checks_alignment_before_publication():
    scheduler = _scheduler()
    seq = scheduler.add_session(1).add_sequence(range(640))
    loads = scheduler.kv_load_coordinator
    assert loads._plan_load(seq, 64, 0) is None
    assert loads._plan_load(seq, 128, 0).remote_step == 128
    with patch('lmdeploy.pytorch.paging.kv_load_coordinator.bounded_store_step', return_value=64):
        assert loads._plan_load(seq, 256, 0) is None
    assert seq.num_blocks == 0 and seq.num_history_ids == 0


def test_replay_media_boundary_uses_window_not_lookup_stride():
    cfg = SimpleNamespace(encoder_swa_bounded_replay='compact', swa_allow_approx_in_exact=False,
                          swa_recovery_policy='always_bounded_replay', prefix_cache_token_lookahead=0,
                          lookup_alignment=256, swa_alignment=128)
    safe = Mock(side_effect=lambda step: step != 384)
    seq = SimpleNamespace(num_valid_ids=768, is_prefix_cache_boundary_safe=safe,
                          clamp_prefix_cache_match_step=lambda step, block_size: step // block_size * block_size)
    assert bounded_store_step(seq, cfg, 512) == 256
    assert [call.args[0] for call in safe.call_args_list] == [384, 128]


def test_replay_bucket_refresh_invalidates_old_columns():
    bucket = _V41ReplayBucket(256, 192, True)
    q = 132
    pages = torch.tensor([[8, 7, 6, 5]], dtype=torch.int32)
    live = dict(ps_token_seq=torch.zeros(q, dtype=torch.int32), cu_q_seqlens=torch.tensor([0, q]),
                kv_seqlens=torch.tensor([256]), block_offsets=pages, r1_idx_block_offsets=pages.expand(q, -1))
    buffers = bucket.copy_inputs(live, 256)
    live['kv_seqlens'].fill_(160)
    bucket.copy_inputs(live, 160, buffers)
    for name in ('block_offsets', 'r1_idx_block_offsets'):
        dst = buffers[name]
        assert dst[0].tolist() == [8, 7, 6, -1]
        assert (dst[:, 3] == -1).all()
        assert dst[-1].tolist() == [8, -1, -1, -1]


@pytest.mark.parametrize('mode', ['store', 'explicit', 'env', 'default', 'exact'])
@pytest.mark.parametrize('count', [-1, 0, 2])
def test_generation_swa_scheduler_to_worker(monkeypatch, mode, count):
    monkeypatch.delenv('LMDEPLOY_V41_EXACT_SWA_ON_LOGPROBS', raising=False)
    scheduler = _scheduler()
    cfg = scheduler.cache_config
    if mode == 'store':
        cfg.kv_transfer_config = SimpleNamespace(kv_connector_extra_config={'rl_weight_versioning': True})
    elif mode == 'explicit':
        cfg.swa_exact_on_logprobs = True
    elif mode == 'env':
        monkeypatch.setenv('LMDEPLOY_V41_EXACT_SWA_ON_LOGPROBS', '1')
    elif mode == 'exact':
        cfg.swa_recovery_policy = 'exact'
    update_cache_config(cfg)
    if mode != 'exact':
        _seed(scheduler, hot_step=256)
    seq = scheduler.add_session(2).add_sequence(range(384))
    seq.sampling_param.num_logprobs = count
    assert seq.logprob_start_pos < 0
    exact = mode == 'exact' or (mode != 'default' and count >= 0)
    assert requires_exact(seq, allow_approx=True) is exact
    if mode != 'exact':
        scheduler.block_trie.match(seq)
        assert seq.num_history_ids == (0 if exact else 256)
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = cfg
    packet = SimpleNamespace(seq_length=torch.tensor([seq.num_token_ids]))
    maker._set_swa_prefill(packet, [seq])
    assert packet.swa_force_exact is exact
    model = _model()
    expected = ('off', 'off') if exact else ('compact', 'compact')
    assert model._swa_modes(SimpleNamespace(cache_config=cfg, swa_force_exact=packet.swa_force_exact)) == expected
    assert model._swa_modes(SimpleNamespace(cache_config=cfg, max_num_logprobs=count)) == expected


@pytest.mark.parametrize('chunk', [False, True])
def test_batched_decoder_floors_reset_then_expire(chunk):
    model = _model()
    model._reset_decoder_floors()
    model._has_any_skipped_decoder_swa = True
    slots = torch.tensor([1, 2, 3, -1])
    meta = SimpleNamespace(is_decoding=False, start_pos=torch.tensor([256, 384, 0, 0]))
    ctx = SimpleNamespace(is_chunk=chunk, is_first_chunk=chunk)
    model._store_decoder_floors(slots, torch.tensor([128, 256, 128, 64]), 4)
    assert model._active_decoder_floor(ctx, meta, slots) is None
    assert model._decoder_swa_valid_floor.tolist() == [-1] * 5
    ctx.swa_decoder_start = torch.tensor([256, 0, 0, 0], dtype=torch.int32)
    active = model._active_decoder_floor(ctx, meta, slots)
    assert active.tolist() == [256, 0, 0, 0]
    model._finish_decoder_floor(slots, meta.start_pos + 32, active)
    ctx = SimpleNamespace(is_chunk=True, is_first_chunk=False)
    meta.start_pos += 32
    active = model._active_decoder_floor(ctx, meta, slots)
    assert active.tolist() == [256, 0, 0, 0]
    model._finish_decoder_floor(slots, meta.start_pos + 96, active)
    assert model._decoder_swa_valid_floor.tolist() == [-1] * 5


def test_no_local_prefix_cache_still_passes_rl_policy():
    from tests.pytorch.kv_connector.test_v41_mooncake_4owner_replay import _cache, _paging

    cfg = _cache(apc=False)
    cfg.kv_transfer_config.kv_connector_extra_config['rl_weight_versioning'] = True
    with _paging(cfg, hit=256) as (scheduler, store):
        seq = scheduler.add_session(1).add_sequence(range(384))
        seq.sampling_param.num_logprobs = 0
        assert requires_exact(seq)
        assert scheduler.schedule(is_prefill=True).running == [seq]
        store.client.lookup.assert_not_called()


def test_clear_replay_graphs_rearms_dummy_capture():
    model = _model()
    model._replay_tail_graphs = model._graph_spec_txs = {}
    model._retired_replay_pools = []
    model._replay_tail_graph_seen = set()
    model._replay_tail_graph_blacklist = set()
    model._replay_tail_warmed = True
    model._synced_replay_cg_enabled = True
    model._clear_replay_tail_graphs(synchronized=True)
    assert not model._replay_tail_warmed
    assert model.get_replay_tail_warmup_shape(SimpleNamespace(max_prefill_token_num=4096)) == (1, 1536)


def _agent():
    agent, *_ = _Wakeup._make_level2_agent((256, 128))
    agent.all_context = nullcontext
    agent.cache_config = SimpleNamespace(kv_transfer_config=None)
    agent.backend_config = SimpleNamespace(eager_mode=False)
    agent.state = SimpleNamespace(is_sleeping=True)
    agent.kv_connector = None
    agent.dist_config = SimpleNamespace(dp=1, world_size=1)
    agent.dist_ctx = SimpleNamespace(rank=0, tp_group=SimpleNamespace(rank=0))
    agent._model_update_group = {'trainer': object()}
    agent._pending_weight_group = None
    agent._split_updated_weights = lambda weights: (weights, [])
    agent._update_params_ipc_event = None
    agent.reset_graph_runner = Mock()
    return agent


def _receive_request(flat=False, finished=False):
    return UpdateWeightsFromDistributedRequest(group_name='trainer', names=['weight'], dtypes=['float32'],
                                                shapes=[[1]], load_format='flattened_bucket' if flat else None,
                                                finished=finished)


@pytest.mark.parametrize('flat', [True, False])
def test_dp_rejection_drains_only_trainer(monkeypatch, flat):
    agent = _agent()
    agent.dist_config = SimpleNamespace(dp=2, world_size=2)
    agent.state = SimpleNamespace(is_sleeping=False)
    agent._gather_first_rank_error = Mock(side_effect=AssertionError('unexpected vote'))
    agent._load_updated_weight_bucket = Mock(side_effect=AssertionError('unexpected write'))
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 'cpu')
    broadcast = Mock()
    monkeypatch.setattr(dist, 'broadcast', broadcast)
    result = agent.update_weights_from_distributed(_receive_request(flat, finished=True), 'busy')
    assert isinstance(result, WeightUpdateRejected) and result == (False, 'busy')
    broadcast.assert_called_once()
    assert broadcast.call_args.kwargs['group'] is agent._model_update_group['trainer']
    if not flat:
        broadcast.return_value.wait.assert_called_once()
    agent._gather_first_rank_error.assert_not_called()
    agent._load_updated_weight_bucket.assert_not_called()


def _params(agent, weights, finished):
    bucket = FlattenedTensorBucket(named_tensors=weights)
    if weights:
        agent._update_params_ipc_tensor = bucket.get_flattened_tensor()
    payload = base64.b64encode(pickle.dumps({'metadata': bucket.metadata})).decode()
    return UpdateParamsRequest(serialized_named_tensors=payload, load_format='flattened_bucket',
                               finished=finished, weight_version='new')


def test_empty_final_marker_only_commits_after_writes(monkeypatch):
    agent = _agent()
    extra = {'rl_weight_versioning': True, 'weight_version': 'original'}
    agent.cache_config.kv_transfer_config = SimpleNamespace(kv_connector='MooncakeStoreConnector',
                                                          kv_connector_extra_config=extra)
    agent._rl_store_needs_commit = True
    model = SimpleNamespace(_weights_materialized=True, begin_weight_update=Mock(),
                            load_weights=Mock(), commit_weight_update=Mock())
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    monkeypatch.setattr(agent_module, 'process_weights_after_loading', Mock())
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    agent.update_params(_params(agent, [], False))
    agent.update_params(_params(agent, [], True))
    assert extra['weight_version'] == 'original' and agent._rl_store_needs_commit
    model.begin_weight_update.assert_not_called()
    model.commit_weight_update.assert_not_called()
    agent.update_params(_params(agent, [('weight', torch.ones(1))], False))
    assert extra['weight_version'] == 'original'
    agent.update_params(_params(agent, [], True))
    assert extra['weight_version'] == 'new' and not agent._rl_store_needs_commit
    agent.update_params(_params(agent, [], True))
    model.commit_weight_update.assert_called_once()


def _engram(placement='cpu', layer_id=0):
    layout = EngramLayout(3, (layer_id,), (8,), (((2, 2), (2, 2)),), 2, 64)
    return V41Engram(layer_id, 0, layout, 32, 4, dtype=torch.bfloat16, device='cpu', placement=placement)


def test_gpu_copy_only_transfers_valid_shard(monkeypatch):
    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '0')
    eng = _engram('gpu')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    eng.store.set_tables(torch.empty(3, 64, dtype=torch.uint8, device=device),
                         torch.empty(3, 2, dtype=torch.uint8, device=device), 6, 9)
    source = torch.arange(8 * 64).view(8, 64).to(torch.uint8)
    transfers = []
    original = torch.Tensor.copy_
    in_copy = False

    def transfer(dst, src, *args, **kwargs):
        nonlocal in_copy
        if not in_copy:
            transfers.append((src.data_ptr(), tuple(src.shape)))
        in_copy = True
        try:
            return original(dst, src, *args, **kwargs)
        finally:
            in_copy = False

    with patch.object(torch.Tensor, 'copy_', transfer), patch.object(torch.Tensor, 'to', side_effect=AssertionError):
        eng.load_online_embed_tensor('weight', source)
    assert transfers == [(source[6:].data_ptr(), (2, 64))]
    assert torch.equal(eng.store.weight[:2].cpu(), source[6:])
    assert not eng.store.weight[2].any()


def test_unfrozen_engram_rebound_on_agent_wakeup(monkeypatch):
    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '0')
    monkeypatch.setenv('LMDEPLOY_ENGRAM_RELOAD_ON_WAKEUP', '1')
    agent = _agent()
    old, rebuilt = _model(), _model()
    old.register_parameter('placeholder', torch.nn.Parameter(torch.empty(0, device='meta')))
    eng = _engram()
    old.layers = [SimpleNamespace(layer_id=0, engram=eng)]
    rebuilt.layers = [SimpleNamespace(layer_id=0, engram=_engram())]
    rebuilt.load_external_weights = Mock(side_effect=AssertionError('stale checkpoint reload'))
    agent.patched_model = SimpleNamespace(get_model=lambda: old)
    agent.build_model = lambda: setattr(agent, 'patched_model', rebuilt)
    agent._external_weights_ctx = {'model_path': 'stale'}
    eng.load_online_embed_tensor('weight', torch.full((8, 64), 57, dtype=torch.uint8))
    eng.load_online_embed_tensor('scale', torch.full((8, 2), 126, dtype=torch.uint8))
    ptr = eng.store.weight.data_ptr()
    eng.on_sleep(2)
    assert eng.store._mutated_online and eng.store.is_loaded
    agent.wakeup(['weights'])
    assert agent._engram_mutated_online
    rebuilt.load_external_weights.assert_not_called()
    restored = rebuilt.layers[0].engram
    restored.on_wakeup()
    assert restored.store.weight.data_ptr() == ptr and restored.store._mutated_online
    assert (restored.store.weight == 57).all() and (restored.store.scale == 126).all()
    assert rebuilt._loaded_external_keys == set(eng.embed_tensor_names(0))
    restored.on_release()
    assert restored.store.weight is None and not restored.store._mutated_online


def _distributed_checks(rank, rendezvous):
    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=30))
    try:
        agent = _agent()
        agent.dist_config.world_size = 2
        agent.dist_ctx = SimpleNamespace(cpu_group=dist.group.WORLD, rank=rank, tp_group=SimpleNamespace(rank=rank))
        agent._abort_updated_models = Mock()
        # Same count and tensor shapes, different wire order. Neither peer
        # may enter the trainer group, even to receive the first tensor.
        request = UpdateWeightsFromDistributedRequest(
            group_name='trainer', names=['x', 'y'] if rank == 0 else ['y', 'x'],
            shapes=[[1], [1]], dtypes=['float32', 'float32'])
        with patch.object(torch.cuda, 'current_device', return_value='cpu'), patch.object(dist, 'broadcast') as send:
            result = agent.update_weights_from_distributed(request)
        assert isinstance(result, WeightUpdateRejected) and 'plans disagree' in result.message
        send.assert_not_called()

        # Only one peer is initialized. The other must veto an empty final marker.
        unloaded = SimpleNamespace(_weights_materialized=rank == 0, begin_weight_update=Mock())
        old_runner = agent.patched_model
        agent.patched_model = SimpleNamespace(get_model=lambda: unloaded)
        with pytest.raises(RuntimeError, match='rank 1.*unmaterialized'):
            agent.update_params(_params(agent, [], True))
        agent.patched_model = old_runner
        agent._abort_updated_models.reset_mock()

        # Fail just one rank on non-final RPCs. Both must abort without waiting for a final marker.
        os.environ['LMDEPLOY_V41_ENGRAM_FROZEN'] = '1'
        req = _params(agent, [], False)
        if rank == 1:
            req.serialized_named_tensors = 'invalid!'
        with pytest.raises(RuntimeError, match='rank 1'):
            agent.update_params(req)
        agent._abort_updated_models.assert_called_once()
        agent._abort_updated_models.reset_mock()

        def apply_bucket(weights, op_name):
            agent._weight_update_mutated = True
            if rank == 1:
                raise ValueError('bad shard')

        agent._load_updated_weight_bucket = apply_bucket
        with patch.object(torch.cuda, 'current_device', return_value='cpu'), patch.object(dist, 'broadcast'):
            ok, message = agent.update_weights_from_distributed(_receive_request())
        assert not ok and 'rank 1' in message and 'bad shard' in message
        agent._abort_updated_models.assert_called_once()

        # A failed CUDA transfer on one worker must veto publication on every worker.
        extra = dict(rl_weight_versioning=True, weight_version='original')
        agent.cache_config.kv_transfer_config = SimpleNamespace(kv_connector='MooncakeStoreConnector',
                                                               kv_connector_extra_config=extra)
        agent._pending_weight_version = 'candidate'
        agent._rl_store_needs_commit = True
        module = SimpleNamespace(to=Mock(side_effect=RuntimeError('repack failed') if rank else None),
                                 on_wakeup=Mock(), parameters=lambda: iter([torch.empty(1)]))
        agent.patched_model = SimpleNamespace(get_model=lambda: module)
        with patch.object(torch.cuda, 'current_device', return_value=0), patch.object(torch.cuda, 'synchronize'):
            with pytest.raises(RuntimeError, match='rank 1.*repack failed'):
                agent.wakeup(['weights'])
        module.on_wakeup.assert_not_called()
        assert extra['weight_version'] == 'original' and agent._rl_store_needs_commit

        os.environ['LMDEPLOY_V41_ENGRAM_FROZEN'] = '0'
        os.environ['LMDEPLOY_ENGRAM_CPU_BACKEND'] = 'shm'
        os.environ['LMDEPLOY_ENGRAM_CPU_UVA'] = '1'
        eng = _engram()
        w_name, s_name = eng.embed_tensor_names(0)
        with pytest.raises(RuntimeError, match='aborted'):
            eng.load_online_embed_tensor(w_name, torch.ones((8 - rank, 64), dtype=torch.uint8))
        assert eng.store.weight is None
        with patch('lmdeploy.pytorch.models.deepseek_v41.engram_loader.ShmTableHandle.register_uva',
                   return_value=(False, 0.)) as register:
            eng.load_online_embed_tensor(w_name, torch.full((8, 64), 42 + rank, dtype=torch.uint8))
            assert not eng.store.is_loaded
            eng.load_online_embed_tensor(s_name, torch.full((8, 2), 127 + rank, dtype=torch.uint8))
            register.assert_called_once()
        handle = eng.store._shm_handle
        assert handle.is_alive and handle.unlinked and eng.store._shm_world_size == 2
        assert eng.store.is_loaded and not eng.store.has_uva
        assert (eng.store.weight == 42).all() and (eng.store.scale == 127).all()
        eng.on_sleep(2)
        eng.on_wakeup()
        assert handle.is_alive and eng.store._mutated_online
        assert (eng.store.weight == 42).all() and (eng.store.scale == 127).all()
        eng.on_release()
        assert not handle.is_alive

        if torch.cuda.device_count() >= 2 and _can_cuda_host_register_uva():
            # Exercise real per-device registrations and GPU reads of the same host allocation.
            torch.cuda.set_device(rank)
            eng = _engram()
            eng.store.device = torch.device('cuda', rank)
            eng.load_online_embed_tensor(w_name, torch.full((8, 64), 60 + rank, dtype=torch.uint8, device='cuda'))
            eng.load_online_embed_tensor(s_name, torch.full((8, 2), 123 + rank, dtype=torch.uint8))
            try:
                assert eng.store.has_uva
                ptr = eng.store.uva_weight.data_ptr()
                eng.on_sleep(2)
                eng.on_wakeup()
                assert eng.store.uva_weight.data_ptr() == ptr
                assert (eng.store.uva_weight.clone().cpu() == 60).all()
                assert (eng.store.uva_scale.clone().cpu() == 123).all()
            finally:
                eng.on_release()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason='Gloo required')
def test_two_rank_bucket_votes_and_cold_shared_cpu_table(tmp_path):
    torch.multiprocessing.spawn(_distributed_checks, args=((tmp_path / 'init').as_uri(),), nprocs=2)


def test_live_dp_ipc_rejection_only_answers_sender(monkeypatch):
    agent = _agent()
    agent.dist_config = SimpleNamespace(dp=2, world_size=2)
    agent.state = SimpleNamespace(is_sleeping=False)
    agent._weight_update_mutated = True
    agent._checkpoint_engine_zmq_ctx = object()
    eng = _engram()
    eng.prepare_online_cpu_group = Mock(side_effect=AssertionError('unexpected host group setup'))
    model = SimpleNamespace(layers=[SimpleNamespace(engram=eng)], _engram_embed_names=set(eng.embed_tensor_names(0)))
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    agent._has_distributed_error_vote = Mock(side_effect=AssertionError('unexpected CPU group query'))
    agent._finalize_updated_weights = Mock(side_effect=AssertionError('unexpected final vote'))
    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '0')
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(uuid='test'))
    replies = []

    def receive(ctx, handle, *, device_id, run, post_hook):
        assert post_hook is None and device_id == 0
        with pytest.raises(RuntimeError, match='busy'):
            run([('weight', torch.ones(1))])
        replies.append(handle)

    worker = SimpleNamespace(update_weights_from_ipc=receive)
    monkeypatch.setattr(agent_module, 'importlib', SimpleNamespace(import_module=lambda _: worker))
    request = UpdateWeightsFromIPCRequest(zmq_handles={'GPU-test': 'local'})
    result = agent.update_weights_from_ipc(request, reject_reason='busy')
    assert isinstance(result, WeightUpdateRejected) and result == (False, 'busy')
    assert replies == ['local'] and agent._weight_update_mutated
    assert agent.update_params(_params(agent, [], True), reject_reason='busy') == result
    eng.prepare_online_cpu_group.assert_not_called()
    agent._has_distributed_error_vote.assert_not_called()
    agent._finalize_updated_weights.assert_not_called()


@pytest.mark.parametrize('field,different', [
    ('group_name', 'other'), ('finished', True), ('load_format', 'flattened_bucket'),
    ('names', ['bias']), ('dtypes', ['float16']), ('shapes', [[2]]),
])
def test_receive_plan_votes_on_all_wire_metadata(monkeypatch, field, different):
    agent = _agent()
    agent.dist_config.world_size = 2
    agent.dist_ctx.cpu_group = object()
    agent._has_distributed_error_vote = lambda: True
    other = _receive_request()
    setattr(other, field, different)
    peer = []

    def gather(votes, vote, group):
        assert group is agent.dist_ctx.cpu_group
        peer.append(vote)
        votes[:] = [vote, peer[0]]

    monkeypatch.setattr(dist, 'all_gather_object', gather)
    agent._vote_receive_plan(other, None)
    with pytest.raises(RuntimeError, match='plans disagree'):
        agent._vote_receive_plan(_receive_request(), None)


@pytest.mark.parametrize('condition', [
    'unmaterialized', 'initial_load', 'aborted', 'dirty', 'pending_group', 'uncommitted', 'buffered', 'pending_repack',
])
def test_empty_marker_cannot_clear_incomplete_round(condition):
    agent = _agent()
    model = SimpleNamespace(_weights_materialized=condition != 'unmaterialized',
                            _has_completed_initial_load=condition != 'initial_load',
                            _uncommitted_online_update=condition == 'uncommitted',
                            _load_buffers={'w': object()} if condition == 'buffered' else {},
                            begin_weight_update=Mock(), commit_weight_update=Mock())
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    agent._rl_store_needs_commit = True
    agent._weight_round_aborted = condition == 'aborted'
    if condition == 'dirty':
        agent.has_dirty_weight_update = lambda: True
    if condition == 'pending_group':
        agent._pending_weight_group = 'trainer'
    if condition == 'pending_repack':
        agent._pending_weight_version = 'awaiting-repack'
    with pytest.raises(RuntimeError, match='Empty weight update'):
        agent.update_params(_params(agent, [], True))
    assert agent._rl_store_needs_commit
    assert agent._weight_round_aborted == (condition == 'aborted')
    if condition == 'pending_repack':
        assert agent._pending_weight_version == 'awaiting-repack'
    model.commit_weight_update.assert_not_called()
    agent.reset_graph_runner.assert_not_called()


def test_wakeup_recovers_only_missing_cpu_engram_layers(tmp_path, monkeypatch):
    from tests.pytorch.models.test_deepseek_v41_engram import _write_synthetic_ckpt

    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '0')
    monkeypatch.setenv('LMDEPLOY_ENGRAM_RELOAD_ON_WAKEUP', '1')
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_BACKEND', 'shm')
    disk_weight, disk_scale, *_ = _write_synthetic_ckpt(tmp_path, num_rows=8, layer_id=1)
    agent = _agent()
    agent.device = 'cpu'
    old, rebuilt = _model(), _model()
    old.register_parameter('placeholder', torch.nn.Parameter(torch.empty(0, device='meta')))
    for model in (old, rebuilt):
        model.layers = [SimpleNamespace(layer_id=i, engram=_engram(layer_id=i)) for i in range(2)]
        model.engram_layout = SimpleNamespace(layer_ids=(0, 1))
        model.engram_hasher = object()
        model._engram_embed_names = {name for i in range(2) for name in V41Engram.embed_tensor_names(i)}

    updated = old.layers[0].engram
    updated.load_online_embed_tensor('weight', torch.full((8, 64), 9, dtype=torch.uint8))
    updated.load_online_embed_tensor('scale', torch.full((8, 2), 120, dtype=torch.uint8))
    old.layers[1].engram.load_embed_from_source(str(tmp_path), device='cpu')
    for layer in old.layers:
        layer.engram.on_sleep(2)
    assert not old.layers[1].engram.store.is_loaded
    agent.patched_model = SimpleNamespace(get_model=lambda: old)
    agent.build_model = lambda: setattr(agent, 'patched_model', rebuilt)
    agent._external_weights_ctx = {'model_path': str(tmp_path)}
    try:
        agent.wakeup(['weights'])
        assert rebuilt.layers[0].engram.store is updated.store and updated.store._mutated_online
        assert (updated.store.weight == 9).all() and (updated.store.scale == 120).all()
        recovered = rebuilt.layers[1].engram.store
        assert torch.equal(recovered.weight, disk_weight) and torch.equal(recovered.scale, disk_scale)
        assert rebuilt._loaded_external_keys == rebuilt._engram_embed_names
    finally:
        for layer in rebuilt.layers:
            layer.engram.on_release()


def test_single_rank_online_cpu_registration_and_lifetime(monkeypatch):
    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '0')
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_BACKEND', 'shm')
    monkeypatch.setenv('LMDEPLOY_ENGRAM_CPU_UVA', '1')
    eng = _engram()
    before = set(engram_loader._PERSISTENT_CPU_SHM_CACHE)
    if _can_cuda_host_register_uva():
        eng.store.device = torch.device('cuda', torch.cuda.current_device())
    else:
        # Emulate registered views while still allocating and releasing a real mapping.
        def register(handle, weight_shape, scale_shape, scale_offset, total_bytes, device):
            raw = handle.cpu_buffer()
            handle.uva_weight = raw[:512].view(weight_shape)
            handle.uva_scale = raw[scale_offset:scale_offset + 16].view(scale_shape)
            return True, 0.

        monkeypatch.setattr(engram_loader.ShmTableHandle, 'register_uva', register)
    with patch.object(dist, 'all_gather_object', side_effect=AssertionError('unexpected vote')), \
            patch.object(dist, 'barrier', side_effect=AssertionError('unexpected barrier')):
        monkeypatch.setattr('lmdeploy.pytorch.models.deepseek_v41.engram._resolve_chunk_bytes', lambda _: 192)
        source = torch.full((8, 64), 61, dtype=torch.uint8, device=eng.store.device)
        eng.load_online_embed_tensor('weight', source)
        handle = eng.store._owned_cpu_handle
        assert eng.store.has_uva and not eng.store.is_loaded
        eng.load_online_embed_tensor('scale', torch.full((8, 2), 122, dtype=torch.uint8))
    assert eng.store._shm_handle is None and handle.is_alive
    assert set(engram_loader._PERSISTENT_CPU_SHM_CACHE) == before
    try:
        eng.on_sleep(2)
        eng.on_wakeup()
        assert eng.store.has_uva and eng.store.is_loaded
        assert (eng.store.uva_weight.clone().cpu() == 61).all()
        assert (eng.store.uva_scale.clone().cpu() == 122).all()
    finally:
        eng.on_release()
    assert not handle.is_alive


@pytest.mark.parametrize('policy,force,versioned,count,expected', [
    ('exact', False, False, -1, True), ('auto', True, False, -1, True),
    ('auto', False, True, 0, True), ('auto', False, True, 2, True),
    ('auto', False, True, -1, False), ('auto', False, False, 0, False),
])
def test_forward_propagates_exact_prefill_metadata(monkeypatch, policy, force, versioned, count, expected):
    monkeypatch.delenv('LMDEPLOY_V41_EXACT_SWA_ON_LOGPROBS', raising=False)
    model = _model()
    cfg = SimpleNamespace(block_size=64, swa_recovery_policy=policy, rl_weight_versioning=versioned,
                          encoder_swa_bounded_replay='compact', decoder_swa_bounded_replay='compact')
    ctx = SimpleNamespace(is_decoding=False, cache_config=cfg, named_state_caches={}, block_caches={},
                          max_kv_seqlen=4096, sum_kv_seqlen=4096, max_q_seqlen=1,
                          swa_force_exact=force, num_logprobs=count)
    model.ctx_mgr = SimpleNamespace(current_context=lambda: ctx)
    model._has_r2_layers = False
    model._assert_weights_ready_for_inference = Mock()
    model._reject_image_inputs = Mock()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    metadata = V41AttentionMetadata
    if device == 'cuda':
        from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionMetadata as CudaMetadata
        metadata = CudaMetadata
    captured = []

    def build(*args, **kwargs):
        captured.append(metadata.from_step_context(*args, **kwargs))
        return captured[-1]

    model._attn_metadata_cls = SimpleNamespace(from_step_context=build, build_replay=metadata.build_replay)
    lengths = torch.tensor([1], dtype=torch.int32, device=device)
    slot = torch.tensor([0], device=device)
    raw = AttentionMetadata(is_decoding=False, block_offsets=torch.zeros(1, 64, dtype=torch.int32, device=device),
                            q_seqlens=lengths, kv_seqlens=lengths * 4096,
                            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device))
    # Stop after the policy and metadata have been computed, before launching a model layer.
    model._are_weights_materialized = lambda: False
    with pytest.raises(RuntimeError, match='not materialized'):
        model.forward(lengths[None], slot, state_ids=slot, attn_metadata=raw)
    meta, = captured
    tail = model._build_tail_meta(meta, lengths, slot, slot, 128, 1, 1, 1)
    assert meta.force_exact_swa is expected and tail.force_exact_swa is expected
    if device == 'cuda':
        from lmdeploy.pytorch.backends.cuda.attention.v41 import V41AttentionRunner
        monkeypatch.delenv('LMDEPLOY_V41_DETERMINISTIC_SWA_FP8', raising=False)
        runner = V41AttentionRunner(compress_ratio=1, deterministic=False)
        monkeypatch.setattr(runner, 'paged_prefill_enabled', lambda *a, **kw: True)
        q = torch.empty((1, 8, 512), dtype=torch.bfloat16, device=device)
        assert runner._should_use_paged_prefill(meta, q, object()) is not expected
        assert runner._deterministic_swa_fp8_enabled(meta) is expected


@pytest.mark.parametrize('failure,tags', [
    (None, None), (None, ['kv_cache']), (None, ['weights']),
    ('copy', None), ('repack', None), ('peer', ['kv_cache']), ('hook', None),
])
def test_sleep_one_publishes_only_after_collective_repack(monkeypatch, failure, tags):
    agent = _agent()
    agent.state = agent_module.SleepWakeupState()
    agent.shutdown_kv_connector = agent._close_pd_runtime = agent.reset_runtime_state = Mock()
    agent.warmup = Mock()
    agent.build_cache_engine = Mock()
    extra = {'rl_weight_versioning': True, 'weight_version': 'old'}
    agent.cache_config.kv_transfer_config = SimpleNamespace(kv_connector='MooncakeStoreConnector',
                                                           kv_connector_extra_config=extra)
    agent._rl_store_needs_commit = False
    events = []

    def move(device, **kwargs):
        if device == 'cpu':
            return
        assert extra['weight_version'] == 'old'
        events.append('move')
        if failure == 'copy':
            raise RuntimeError('copy failed')

    def wake():
        assert extra['weight_version'] == 'old'
        events.append('wake')
        if failure == 'hook':
            raise RuntimeError('hook failed')

    model = SimpleNamespace(to=move, parameters=lambda: iter([torch.empty(1)]), load_weights=Mock(),
                            begin_weight_update=Mock(), commit_weight_update=Mock(), abort_weight_update=Mock(),
                            on_wakeup=wake, has_deferred_weight_repack=lambda: failure == 'repack')
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    monkeypatch.setattr(agent_module, 'process_weights_after_loading', Mock())
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    asyncio.run(agent.sleep(level=1, weight_version='old'))
    agent.update_params(_params(agent, [('weight', torch.ones(1))], True))
    model.commit_weight_update.assert_not_called()
    assert agent._pending_weight_version == 'new' and extra['weight_version'] == 'old'
    assert not agent.can_reuse_weight_version('old') and not agent.can_reuse_weight_version('new')

    def vote(votes, local, group):
        assert extra['weight_version'] == 'old'
        events.append('vote')
        votes[:] = [local, local]
        if failure == 'peer':
            votes[1] = (local[0], 'peer repack failed')

    agent.dist_config.world_size = 2
    agent.dist_ctx.cpu_group = object()
    monkeypatch.setattr(dist, 'all_gather_object', vote)
    if failure is not None:
        with pytest.raises(RuntimeError, match='failed'):
            agent.wakeup(tags)
        assert extra['weight_version'] == 'old' and agent._rl_store_needs_commit
        assert agent._pending_weight_version is None and agent.has_dirty_weight_update()
        if failure != 'hook':
            assert 'wake' not in events
        model.abort_weight_update.assert_called_once()
        model.commit_weight_update.assert_not_called()
        agent.build_cache_engine.assert_not_called()
    else:
        agent.wakeup(tags)
        assert events == ['move', 'vote', 'wake', 'vote']
        assert agent._pending_weight_version is None and agent.can_reuse_weight_version('new')
        model.commit_weight_update.assert_called_once()
        if tags == ['weights']:
            agent.build_cache_engine.assert_not_called()
            agent.wakeup(['kv_cache'])
        agent.build_cache_engine.assert_called_once()


def test_empty_distributed_round_does_not_publish_weight_version(monkeypatch):
    agent = _agent()
    extra = {'rl_weight_versioning': True, 'rl_share_across_engines': True, 'weight_version': 'V1'}
    agent.cache_config.kv_transfer_config = SimpleNamespace(
        kv_connector='MooncakeStoreConnector',
        kv_connector_extra_config=extra,
    )
    agent._rl_store_needs_commit = False
    agent._model_update_group = {'trainer': object()}
    model = SimpleNamespace(
        _online_write_generation=0,
        _weights_materialized=True,
        begin_weight_update=Mock(),
        load_weights=Mock(),
        commit_weight_update=Mock(),
        abort_weight_update=Mock(),
    )
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    monkeypatch.setattr(agent_module, 'process_weights_after_loading', Mock())
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'empty_cache', Mock())
    monkeypatch.setattr(dist, 'broadcast', lambda *a, **kw: SimpleNamespace(wait=lambda: None))

    empty_start = UpdateWeightsFromDistributedRequest(
        names=[], dtypes=[], shapes=[], group_name='trainer', finished=False)
    empty_end = UpdateWeightsFromDistributedRequest(
        names=[], dtypes=[], shapes=[], group_name='trainer', finished=True, weight_version='V2')
    assert agent.update_weights_from_distributed(empty_start)[0] is True
    res = agent.update_weights_from_distributed(empty_end)
    assert isinstance(res, WeightUpdateRejected) and res[0] is False
    assert extra['weight_version'] == 'V1'
    assert not agent.can_reuse_weight_version('V2')

    # Skipped-only tensor (0 actual parameter writes) must also not publish V2.
    skipped_only = UpdateWeightsFromDistributedRequest(
        names=['rotary_emb.inv_freq'], dtypes=['float32'], shapes=[[1]],
        group_name='trainer', finished=True, weight_version='V2')
    monkeypatch.setattr(torch, 'empty', lambda shape, dtype=None, device=None: torch.zeros(shape, dtype=dtype))
    res_skip = agent.update_weights_from_distributed(skipped_only)
    assert isinstance(res_skip, WeightUpdateRejected) and res_skip[0] is False
    assert extra['weight_version'] == 'V1'
    assert not agent.can_reuse_weight_version('V2')


def test_aborted_engram_invalidated_layers_preserved_across_level2_rebuild(monkeypatch):
    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '0')
    monkeypatch.setenv('LMDEPLOY_ENGRAM_RELOAD_ON_WAKEUP', '0')
    agent = _agent()
    old, rebuilt = _model(), _model()
    old._online_engram_invalidated_layers = {0}
    rebuilt._online_engram_invalidated_layers = set()
    old.register_parameter('placeholder', torch.nn.Parameter(torch.empty(0, device='meta')))
    eng = _engram()
    eng.load_online_embed_tensor('weight', torch.full((8, 64), 57, dtype=torch.uint8))
    eng.load_online_embed_tensor('scale', torch.full((8, 2), 126, dtype=torch.uint8))
    eng.store._weight_populated = False
    eng.store._scale_populated = False
    eng.on_sleep(2)
    old.layers = [SimpleNamespace(layer_id=0, engram=eng)]
    rebuilt.layers = [SimpleNamespace(layer_id=0, engram=_engram())]
    agent.patched_model = SimpleNamespace(get_model=lambda: old)
    agent.build_model = lambda: setattr(agent, 'patched_model', rebuilt)

    agent.wakeup(['weights'])
    assert rebuilt._online_engram_invalidated_layers == {0}
    assert rebuilt.layers[0].engram.store is eng.store


def test_failed_offloaded_weight_restore_keeps_kv_wakeup_blocked(monkeypatch):
    from lmdeploy.pytorch.engine.engine import Engine

    agent = _agent()
    agent.state = agent_module.SleepWakeupState()
    agent.shutdown_kv_connector = agent._close_pd_runtime = agent.reset_runtime_state = Mock()
    agent.warmup = Mock()
    agent.build_cache_engine = Mock()

    def move(device, **kwargs):
        if device != 'cpu':
            raise RuntimeError('restore failed')

    model = SimpleNamespace(
        to=move,
        parameters=lambda: iter([torch.empty(1)]),
        load_weights=Mock(),
        begin_weight_update=Mock(),
        commit_weight_update=Mock(),
        abort_weight_update=Mock(),
    )
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    monkeypatch.setattr(agent_module, 'process_weights_after_loading', Mock())
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)

    asyncio.run(agent.sleep(level=1))
    agent.update_params(_params(agent, [('weight', torch.ones(1))], True))
    assert agent._pending_offloaded_restore

    engine = Engine.__new__(Engine)
    engine.executor = SimpleNamespace(
        wakeup=agent.wakeup,
        model_agent=agent,
        get_weight_update_state=agent.get_weight_update_state,
    )
    engine._sleeping_tags = {'weights', 'kv_cache'}
    engine._live_update_blocked = None
    engine._engine_loop = None
    engine.scheduler = None
    engine._refresh_hot_swa_capacity = Mock()
    engine._unblock_new_inputs = Mock()
    engine.req_manager = SimpleNamespace(unblock_request_types=Mock())

    engine.complete_weights_update()
    assert engine._sleeping_tags == {'kv_cache'}
    with pytest.raises(RuntimeError, match='restore failed'):
        engine._wakeup(['kv_cache'])
    assert agent.has_dirty_weight_update()
    assert engine._sleeping_tags == {'kv_cache'}

    with pytest.raises(RuntimeError, match=r'dirty weight update|committed target/draft weight update'):
        engine._wakeup(['kv_cache'])
    engine._unblock_new_inputs.assert_not_called()
    assert 'kv_cache' in engine._sleeping_tags


def _exercise_engram_wakeup_and_peer_ipc_vote(rank, rendezvous):
    """Verify _peer_vote_ok aborts peers on single-rank Engram failures."""
    import ctypes

    from lmdeploy.pytorch.models.deepseek_v41 import engram as engram_mod
    from lmdeploy.pytorch.models.deepseek_v41.engram import EngramTableStore
    from lmdeploy.pytorch.models.deepseek_v41.engram_loader import PeerTableHandle

    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=5))
    try:
        # 1. Single-rank shard-copy sync failure during on_wakeup_sync must not hang peer in barrier().
        store = EngramTableStore(num_embeddings=8, head_dim=64, block_size=32, placement='gpu', device='cpu')
        store._offloaded_weight = torch.ones((4, 64), dtype=torch.uint8)
        store._offloaded_scale = torch.ones((4, 2), dtype=torch.uint8)
        store._offloaded_peer_meta = (dist.group.WORLD, dist.group.WORLD, rank, 2, 4)

        barrier_calls = 0
        handle = PeerTableHandle(
            storage=None,
            symm_hdl=None,
            w_ptrs=torch.zeros(2, dtype=torch.int64),
            s_ptrs=torch.zeros(2, dtype=torch.int64),
            starts=torch.zeros(2, dtype=torch.int64),
            peer_gpu_pg=dist.group.WORLD,
            peer_cpu_pg=dist.group.WORLD,
            peer_rank=rank,
            peer_world_size=2,
            part_rows=4,
            device=torch.device('cpu'),
        )

        def _counting_barrier():
            nonlocal barrier_calls
            barrier_calls += 1

        handle.barrier = _counting_barrier

        def _fake_alloc(*_args, **_kwargs):
            return torch.zeros((4, 64), dtype=torch.uint8), torch.zeros((4, 2), dtype=torch.uint8), handle

        def _fake_sync(_dev=None):
            if rank == 1:
                raise RuntimeError('injected sync failure')

        with (
            patch.object(engram_mod, 'allocate_and_connect_peer_shard', _fake_alloc),
            patch.object(torch.cuda, 'synchronize', _fake_sync),
        ):
            expected = 'injected sync failure' if rank == 1 else 'Peer rank failed restoring offloaded GPU Engram shard'
            with pytest.raises(RuntimeError, match=expected):
                store.on_wakeup_sync()
        assert barrier_calls == 0
        assert handle._closed
        assert store._offloaded_weight is not None and store._offloaded_scale is not None

        # 2. Single-rank cudaMalloc failure in allocate_and_connect_peer_shard must not enter IPC all_gather_object.
        freed: list[int] = []
        ipc_gather_calls = 0
        orig_all_gather_object = dist.all_gather_object

        def _spy_all_gather_object(out, obj, group=None):
            nonlocal ipc_gather_calls
            if isinstance(obj, tuple):
                ipc_gather_calls += 1
            return orig_all_gather_object(out, obj, group=group)

        class _FakeCudart:

            def cudaMalloc(self, ptr_ref, _size):
                if rank == 1:
                    return 2
                ptr_ref._obj.value = 0x1234
                return 0

            def cudaIpcGetMemHandle(self, _buf, _ptr):
                return 0

            def cudaFree(self, ptr):
                val = int(ptr.value) if isinstance(ptr, ctypes.c_void_p) else int(ptr)
                freed.append(val)
                return 0

        with (
            patch.object(engram_loader, '_load_cudart', lambda: _FakeCudart()),
            patch.object(dist, 'all_gather_object', _spy_all_gather_object),
        ):
            expected_ipc = (
                r'cudaMalloc\(\d+\) failed with rc=2'
                if rank == 1 else 'Peer rank failed CUDA IPC buffer allocation'
            )
            with pytest.raises(RuntimeError, match=expected_ipc):
                engram_loader.allocate_and_connect_peer_shard(
                    part_rows=4,
                    head_dim=64,
                    scale_cols=2,
                    device=torch.device('cpu'),
                    peer_gpu_pg=dist.group.WORLD,
                    peer_cpu_pg=dist.group.WORLD,
                    rank=rank,
                    world_size=2,
                )
        assert ipc_gather_calls == 0
        assert freed == ([0x1234] if rank == 0 else [])
    finally:
        dist.destroy_process_group()


def test_engram_wakeup_and_peer_ipc_vote_before_collectives(tmp_path):
    """2-rank Gloo test for Engram wakeup and CUDA IPC peer votes."""
    import torch.multiprocessing as mp

    if not dist.is_gloo_available():
        pytest.skip('requires Gloo')
    mp.spawn(
        _exercise_engram_wakeup_and_peer_ipc_vote,
        args=((tmp_path / 'gloo_engram_vote').as_uri(),),
        nprocs=2,
    )
