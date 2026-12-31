# Copyright (c) OpenMMLab. All rights reserved.
"""Standalone PR #5532 hardening regressions for V4.1 checkpoint/weight-update
lifecycles, offloaded wakeup error voting, logits processing, Hot-SWA eviction,
multi-chunk MegaMoE, and Ray executor guards."""
import asyncio
import base64
import pickle
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
import torch
import torch.distributed as dist

from lmdeploy.pytorch.backends.cuda.moe.v41_mega_moe_fp4 import Sm90V41FP4MegaMoE
from lmdeploy.pytorch.engine.engine import Engine
from lmdeploy.pytorch.engine.executor.ray_executor import RayExecutor
from lmdeploy.pytorch.engine.logits_process import SamplingInputs, _process_bad_words_
from lmdeploy.pytorch.engine.model_agent import agent as agent_module
from lmdeploy.pytorch.engine.request import RequestManager, RequestType
from lmdeploy.pytorch.engine.weight_update import WeightUpdateRejected
from lmdeploy.pytorch.model_inputs import ModelInputs, StepContextManager
from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM, V41GroupedWoA, _plain_head_dtype
from lmdeploy.pytorch.models.patch import build_model_context
from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs
from lmdeploy.pytorch.utils import forbid_cuda_sync
from lmdeploy.serve.openai.protocol import (
    DestroyWeightsUpdateGroupRequest,
    InitWeightsUpdateGroupRequest,
    UpdateParamsRequest,
    UpdateWeightsFromDistributedRequest,
    UpdateWeightsFromIPCRequest,
)
from lmdeploy.utils import FlattenedTensorBucket
from tests.pytorch.engine.test_model_agent import TestModelAgentWakeup as _Wakeup
from tests.pytorch.models.test_deepseek_v41_model import (
    _build_ctx_for_config,
    _make_tiny_v41_config,
    _make_v41_checkpoint_tensors,
)
from tests.pytorch.paging.test_v41_hot_swa_trie import _scheduler, _seed


def _agent():
    """Build a minimal BaseModelAgent fixture for lifecycle and voting
    tests."""
    agent, *_ = _Wakeup._make_level2_agent((256, 128))
    agent.all_context = nullcontext
    agent.cache_config = SimpleNamespace(kv_transfer_config=None)
    agent.backend_config = SimpleNamespace(eager_mode=False)
    agent.kv_connector = None
    agent.dist_config = SimpleNamespace(dp=1, world_size=1)
    agent.dist_ctx = SimpleNamespace(rank=0, tp_group=SimpleNamespace(rank=0), cpu_group=None)
    agent.state = agent_module.SleepWakeupState()
    agent._model_update_group = {}
    agent._pending_weight_group = None
    agent._split_updated_weights = lambda weights: (weights, [])
    agent._update_params_ipc_event = None
    agent._update_params_ipc_tensor = None
    agent.shutdown_kv_connector = Mock()
    agent._close_pd_runtime = Mock()
    agent.reset_runtime_state = Mock()
    agent.reset_graph_runner = Mock()
    agent.warmup = Mock()
    agent.build_cache_engine = Mock()
    return agent


def _params(agent, weights, finished, weight_version=None):
    """Encode named tensors as a flattened UpdateParamsRequest."""
    bucket = FlattenedTensorBucket(named_tensors=weights)
    if weights:
        agent._update_params_ipc_tensor = bucket.get_flattened_tensor()
    payload = base64.b64encode(pickle.dumps({'metadata': bucket.metadata})).decode()
    return UpdateParamsRequest(
        serialized_named_tensors=payload,
        load_format='flattened_bucket',
        finished=finished,
        weight_version=weight_version,
    )


def _tiny_v41_model(*, quantized: bool = True, tie_word_embeddings: bool = False):
    """Build and materialize a tiny CPU DeepseekV41ForCausalLM."""
    cfg = _make_tiny_v41_config(num_layers=2, quantized=quantized)
    cfg.tie_word_embeddings = tie_word_embeddings
    bm_ctx = _build_ctx_for_config(cfg, enable_return_routed_experts=False, enable_deterministic=True)
    with build_model_context(bm_ctx):
        model = DeepseekV41ForCausalLM(cfg, StepContextManager(bm_ctx), dtype=torch.bfloat16, device='cpu')
    tensors = dict(_make_v41_checkpoint_tensors(model))
    model.load_weights(tensors.items())
    model.process_weights_after_loading()
    model.update_weights()
    assert model._has_completed_initial_load is True
    assert model._weights_materialized is True
    return model, tensors


@pytest.mark.parametrize('failure', [None, 'copy', 'repack'])
def test_non_versioned_sleep1_update_restores_on_kv_wakeup(monkeypatch, failure):
    """B-1: non-versioned sleep(1) + online update sets _pending_offloaded_restore
    so wakeup(['kv_cache']) restores CPU weights to CUDA and commits/aborts."""
    agent = _agent()
    events = []

    def move(device, **kwargs):
        if device == 'cpu':
            events.append('to_cpu')
            return
        events.append('to_cuda')
        if failure == 'copy':
            raise RuntimeError('cuda copy failed')

    model = SimpleNamespace(
        to=move,
        parameters=lambda: iter([torch.empty(1)]),
        load_weights=Mock(),
        begin_weight_update=Mock(),
        commit_weight_update=Mock(),
        abort_weight_update=Mock(),
        on_wakeup=Mock(side_effect=lambda: events.append('on_wakeup')),
        has_deferred_weight_repack=lambda: failure == 'repack',
    )
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    monkeypatch.setattr(agent_module, 'process_weights_after_loading', Mock())
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(torch.cuda, 'empty_cache', Mock())
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)

    asyncio.run(agent.sleep(level=1))
    assert agent._weights_offloaded is True
    assert agent._pending_offloaded_restore is False

    agent.update_params(_params(agent, [('weight', torch.ones(1))], True))
    assert agent._pending_offloaded_restore is True
    assert agent._pending_weight_version is None
    model.commit_weight_update.assert_not_called()

    if failure is None:
        agent.wakeup(['kv_cache'])
        assert events == ['to_cpu', 'to_cuda', 'on_wakeup']
        assert agent._weights_offloaded is False
        assert agent._pending_offloaded_restore is False
        model.commit_weight_update.assert_called_once()
        model.abort_weight_update.assert_not_called()
        agent.build_cache_engine.assert_called_once()
    else:
        with pytest.raises(RuntimeError, match='copy failed|repack is incomplete'):
            agent.wakeup(['kv_cache'])
        assert agent._weights_offloaded is True
        model.on_wakeup.assert_not_called()
        model.abort_weight_update.assert_called_once()
        model.commit_weight_update.assert_not_called()
        agent.build_cache_engine.assert_not_called()


def _distributed_b3_checks(rank, rendezvous):
    """Two-rank Gloo checks for S-2 wakeup voting, Phase-1 validation voting,
    and replay-tail shape consensus."""
    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=30))
    try:
        # 1. S-2: non-versioned sleep(1) single-rank .to(cuda) failure votes BEFORE on_wakeup.
        agent = _agent()
        agent.dist_config.world_size = 2
        agent.dist_ctx = SimpleNamespace(cpu_group=dist.group.WORLD, rank=rank, tp_group=SimpleNamespace(rank=rank))
        agent._weights_offloaded = True
        agent._pending_offloaded_restore = False
        module = SimpleNamespace(
            to=Mock(side_effect=RuntimeError('rank1 cuda oom') if rank == 1 else None),
            on_wakeup=Mock(),
            parameters=lambda: iter([torch.empty(1)]),
        )
        agent.patched_model = SimpleNamespace(get_model=lambda: module)
        with patch.object(torch.cuda, 'current_device', return_value=0):
            with pytest.raises(RuntimeError, match='GPU weight restore failed on rank 1.*rank1 cuda oom'):
                agent.wakeup(['weights'])
        module.on_wakeup.assert_not_called()
        assert agent._weights_offloaded is True

        # 2. S-2: single-rank on_wakeup() failure votes after on_wakeup so peer also raises.
        module2 = SimpleNamespace(
            to=Mock(),
            on_wakeup=Mock(side_effect=RuntimeError('rank1 wakeup boom') if rank == 1 else None),
            parameters=lambda: iter([torch.empty(1)]),
        )
        agent.patched_model = SimpleNamespace(get_model=lambda: module2)
        with patch.object(torch.cuda, 'current_device', return_value=0):
            with pytest.raises(RuntimeError, match='Model wakeup failed on rank 1.*rank1 wakeup boom'):
                agent.wakeup(['weights'])
        assert agent._weights_offloaded is True

        # 3. Committed-weight reuse sleep(1, weight_version='v1') -> wakeup(['weights', 'kv_cache'])
        # must not falsely mark _rl_store_needs_commit when voting in _restore_offloaded_weights.
        reuse_agent = _agent()
        reuse_agent.dist_config.world_size = 2
        reuse_agent.dist_ctx = SimpleNamespace(cpu_group=dist.group.WORLD, rank=rank,
                                               tp_group=SimpleNamespace(rank=rank))
        extra = {'rl_weight_versioning': True, 'weight_version': 'v1'}
        reuse_agent.cache_config.kv_transfer_config = SimpleNamespace(
            kv_connector='MooncakeStoreConnector',
            kv_connector_extra_config=extra,
        )
        reuse_agent._rl_store_needs_commit = False
        reuse_agent._weight_update_mutated = True  # stale flag from a prior committed round
        reuse_mod = SimpleNamespace(to=Mock(), on_wakeup=Mock(), parameters=lambda: iter([torch.empty(1)]))
        reuse_agent.patched_model = SimpleNamespace(get_model=lambda: reuse_mod)
        with patch.object(torch.cuda, 'synchronize'), patch.object(torch.cuda, 'empty_cache'), \
                patch.object(torch.cuda, 'current_device', return_value=0):
            asyncio.run(reuse_agent.sleep(level=1, weight_version='v1'))
            reuse_agent.wakeup(['weights', 'kv_cache'])
        assert not reuse_agent._rl_store_needs_commit
        assert not reuse_agent._weights_offloaded
        reuse_agent.build_cache_engine.assert_called_once()

        # 4. B-2: rank-1 unpaired FP8 weight fails in validate_weight_update() BEFORE Phase-1 vote
        # so NEITHER rank enters process_weights_after_loading().
        v_agent = _agent()
        v_agent.dist_config.world_size = 2
        v_agent.dist_ctx = SimpleNamespace(cpu_group=dist.group.WORLD, rank=rank, tp_group=SimpleNamespace(rank=rank))
        v_model, tensors = _tiny_v41_model(quantized=True)
        v_agent.patched_model = SimpleNamespace(get_model=lambda: v_model)
        with patch.object(agent_module, 'process_weights_after_loading') as pwal, \
                patch.object(torch.cuda, 'synchronize'), patch.object(torch.cuda, 'empty_cache'):
            v_agent.update_params(_params(v_agent, [('layers.0.attn.wq_b.weight',
                                                     tensors['layers.0.attn.wq_b.weight'])], False))
            scale_bucket = [('layers.0.attn.wq_b.scale', tensors['layers.0.attn.wq_b.scale'])] if rank == 0 else []
            with pytest.raises(RuntimeError, match='Unpaired DeepSeek-V4.1 FP8 projections'):
                v_agent.update_params(_params(v_agent, scale_bucket, True))
        pwal.assert_not_called()

        # 5. B-2: _vote_replay_tail_shape agrees on matching shapes and returns None on mismatch.
        g_agent = _agent()
        g_agent.dist_config.world_size = 2
        g_agent.dist_ctx = SimpleNamespace(cpu_group=dist.group.WORLD, rank=rank, tp_group=SimpleNamespace(rank=rank))
        assert g_agent._vote_replay_tail_shape((1, 1536)) == (1, 1536)
        assert g_agent._vote_replay_tail_shape((1, 1536) if rank == 0 else None) is None
        assert g_agent._vote_replay_tail_shape((1, 1536) if rank == 0 else (1, 1024)) is None

        # _refresh_updated_graphs clears private replay-tail graphs and avoids divergent _forward_impl.
        clear_calls = []
        g_agent.state.is_sleeping = False
        g_agent._forward_impl = Mock(side_effect=AssertionError('divergent replay warmup'))
        g_model = SimpleNamespace(
            _replay_tail_graphs={'k': object()},
            _clear_replay_tail_graphs=lambda: clear_calls.append(1),
            get_replay_tail_warmup_shape=lambda _cfg: (1, 1536) if rank == 0 else (1, 1024),
        )
        g_agent.patched_model = SimpleNamespace(get_model=lambda: g_model)
        g_agent._refresh_updated_graphs()
        assert clear_calls == [1]
        g_agent._forward_impl.assert_not_called()

        # 6. P1-4: rank-1 OOM inside V41GroupedWoA.on_wakeup() (on_wakeup_local) votes BEFORE
        # on_wakeup_sync() so rank 0 never enters _sync_distributed_capabilities() TP collective.
        w_agent = _agent()
        w_agent.dist_config.world_size = 2
        w_agent.dist_ctx = SimpleNamespace(cpu_group=dist.group.WORLD, rank=rank, tp_group=SimpleNamespace(rank=rank))
        w_agent._weights_offloaded = True
        w_agent._pending_offloaded_restore = False
        w_model, _ = _tiny_v41_model(quantized=True)
        assert isinstance(w_model.layers[0].attn.wo_a, V41GroupedWoA)
        sync_spy = Mock(side_effect=AssertionError('must not enter _sync_distributed_capabilities after local OOM'))
        sync_phase_spy = Mock(side_effect=w_model.on_wakeup_sync)
        w_model._sync_distributed_capabilities = sync_spy
        w_model.on_wakeup_sync = sync_phase_spy
        w_model.to = Mock(return_value=w_model)
        orig_wo_a_wakeup = w_model.layers[0].attn.wo_a.on_wakeup
        if rank == 1:
            w_model.layers[0].attn.wo_a.on_wakeup = Mock(
                side_effect=RuntimeError('CUDA out of memory in V41GroupedWoA.on_wakeup')
            )
        w_agent.patched_model = SimpleNamespace(get_model=lambda: w_model)
        with patch.object(torch.cuda, 'current_device', return_value=0):
            with pytest.raises(
                RuntimeError, match='GPU weight restore failed on rank 1.*CUDA out of memory in V41GroupedWoA.on_wakeup'
            ):
                w_agent.wakeup(['weights'])
        sync_spy.assert_not_called()
        sync_phase_spy.assert_not_called()
        assert w_agent._weights_offloaded is True

        # Once rank 1's local wakeup succeeds, both ranks proceed through on_wakeup_sync().
        sync_ok = Mock()
        w_model._sync_distributed_capabilities = sync_ok
        w_model.on_wakeup_sync = Mock(side_effect=lambda: DeepseekV41ForCausalLM.on_wakeup_sync(w_model))
        w_model.layers[0].attn.wo_a.on_wakeup = orig_wo_a_wakeup
        with patch.object(torch.cuda, 'current_device', return_value=0):
            w_agent.wakeup(['weights'])
        sync_ok.assert_called_once()
        assert w_agent._weights_offloaded is False
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason='Gloo required')
def test_distributed_wakeup_vote_fp8_validation_and_replay_shape_vote(tmp_path):
    """Run two-rank Gloo regressions for S-2, Phase-1 validation, and replay-
    tail shape voting."""
    torch.multiprocessing.spawn(_distributed_b3_checks, args=((tmp_path / 'init').as_uri(),), nprocs=2)


def test_zero_write_abort_preserves_materialized_state_on_unknown_key_and_half_wo_a(monkeypatch):
    """B-2: unknown key or half-buffered wo_a.weight fails with 0 writes,
    preserving _has_completed_initial_load and _weights_materialized."""
    model, tensors = _tiny_v41_model(quantized=True)
    before_gen = model._online_write_generation

    # 1. Unknown weight key during direct online load_weights preserves materialized state.
    model.begin_weight_update()
    with pytest.raises(ValueError, match='Unexpected DeepSeek-V4.1'):
        model.load_weights([('nonexistent.weight', torch.ones(4, 4, dtype=torch.bfloat16))])
    assert model._online_write_generation == before_gen
    assert model._has_completed_initial_load is True
    assert model._weights_materialized is True
    assert not model._in_online_weight_update
    assert not model._online_update_aborted

    # 2. Half-buffered wo_a.weight alone (0 writes) fails finalize cleanly without poisoning.
    model.begin_weight_update()
    model.load_weights([('layers.0.attn.wo_a.weight', tensors['layers.0.attn.wo_a.weight'])])
    assert 'layers.0.attn.wo_a.weight' in model._load_buffers
    assert model._online_write_generation == before_gen
    with pytest.raises(RuntimeError, match='Unpaired wo_a'):
        model.process_weights_after_loading()
    assert not model._load_buffers
    assert model._has_completed_initial_load is True
    assert model._weights_materialized is True
    assert not model._online_update_aborted

    # 3. Same half-buffered wo_a.weight through BaseModelAgent.update_params() preserves model state.
    agent = _agent()
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(torch.cuda, 'empty_cache', Mock())
    with pytest.raises(RuntimeError, match='Unpaired wo_a'):
        agent.update_params(_params(agent, [('layers.0.attn.wo_a.weight', tensors['layers.0.attn.wo_a.weight'])], True))
    assert not model._load_buffers
    assert model._has_completed_initial_load is True
    assert model._weights_materialized is True
    assert not model._online_update_aborted
    assert not agent.has_dirty_weight_update()

    # 4. Duplicate projection field in a single transaction is rejected.
    model.begin_weight_update()
    model.load_weights([('norm.weight', tensors['norm.weight'])])
    with pytest.raises(ValueError, match='Duplicate DeepSeek-V4.1'):
        model.load_weights([('norm.weight', tensors['norm.weight'])])
    model.abort_weight_update(force=True)


def test_tied_word_embeddings_online_update_lm_head_and_head_weight(monkeypatch):
    """B-2: tie_word_embeddings=True accepts both 'lm_head.weight' (via
    rename_weight) and 'head.weight' online even when named_parameters() omits
    the deduplicated head."""
    model, tensors = _tiny_v41_model(quantized=False, tie_word_embeddings=True)
    assert model.head.weight is model.embed.weight
    assert 'head.weight' not in dict(model.named_parameters())
    assert DeepseekV41ForCausalLM.rename_weight('lm_head.weight') == 'head.weight'
    assert DeepseekV41ForCausalLM.rename_weight('embed.weight') == 'embed.weight'

    # Online update using 'lm_head.weight'.
    w1 = torch.full_like(tensors['embed.weight'], 2.5)
    model.begin_weight_update()
    model.load_weights([('lm_head.weight', w1)])
    model.process_weights_after_loading()
    model.commit_weight_update()
    assert torch.equal(model.embed.weight, w1)
    assert torch.equal(model.head.weight, w1)

    # Online update using 'head.weight'.
    w2 = torch.full_like(tensors['embed.weight'], -1.25)
    model.begin_weight_update()
    model.load_weights([('head.weight', w2)])
    model.process_weights_after_loading()
    model.commit_weight_update()
    assert torch.equal(model.embed.weight, w2)
    assert torch.equal(model.head.weight, w2)

    # Sending both 'lm_head.weight' and 'head.weight' in one round is rejected as duplicate.
    model.begin_weight_update()
    with pytest.raises(ValueError, match='Duplicate DeepSeek-V4.1'):
        model.load_weights([('lm_head.weight', w1), ('head.weight', w2)])


def test_local_ep_touched_moe_layers_and_plain_head_dtype():
    """B-2: EP unowned experts do not mark _online_update_touched_moe_layers and
    _plain_head_dtype skips quantized heads."""
    model, tensors = _tiny_v41_model(quantized=True)
    experts = model.layers[0].ffn.experts
    experts.ep_size = 2
    experts.expert_offset = 2  # owns experts 2..3 only
    assert not experts.owns_expert(0) and experts.owns_expert(2)

    model.begin_weight_update()
    before_gen = model._online_write_generation
    model.load_weights([
        ('layers.0.ffn.experts.0.w1.weight', tensors['layers.0.ffn.experts.0.w1.weight']),
        ('layers.0.ffn.experts.0.w1.scale', tensors['layers.0.ffn.experts.0.w1.scale']),
    ])
    assert 0 not in model._online_update_touched_moe_layers
    assert model._online_write_generation == before_gen
    model.abort_weight_update(force=False)
    assert model._weights_materialized is True

    # _plain_head_dtype accepts plain float heads and rejects quantized/scaled heads.
    plain = SimpleNamespace(weight=torch.empty(2, 2, dtype=torch.float32))
    quant_scaled = SimpleNamespace(weight=torch.empty(2, 2, dtype=torch.bfloat16), weight_scale_inv=torch.ones(1))
    fp8_head = SimpleNamespace(weight=torch.empty(2, 2, dtype=torch.float8_e4m3fn))
    assert _plain_head_dtype(plain) is torch.float32
    assert _plain_head_dtype(quant_scaled) is None
    assert _plain_head_dtype(fp8_head) is None


def test_online_engram_invalidated_layers_blocks_stale_disk_autoload(tmp_path, monkeypatch):
    """B-2: aborting after an online Engram table write invalidates that layer
    so _maybe_autoload_engram never reloads stale disk weights for it."""
    from tests.pytorch.models.test_deepseek_v41_engram import _write_synthetic_ckpt
    from tests.pytorch.models.test_deepseek_v41_review_b2 import _engram

    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '0')
    monkeypatch.setenv('LMDEPLOY_ENGRAM_LOAD_ON_EMPTY_INIT', '1')
    _write_synthetic_ckpt(tmp_path, num_rows=8, layer_id=0)
    (tmp_path / 'tokenizer.json').write_text('{}', encoding='utf-8')

    model, _ = _tiny_v41_model(quantized=False)
    eng = _engram(layer_id=0)
    model.layers[0].engram = eng
    model.engram_layout = SimpleNamespace(layer_ids=(0,))
    model.engram_hasher = object()
    model._engram_embed_names = frozenset(eng.embed_tensor_names(0))
    model.set_external_weights_context({'model_path': str(tmp_path)})
    w_name, s_name = eng.embed_tensor_names(0)

    # Write only .weight (half pair) online, then fail validation and abort.
    model.begin_weight_update()
    model.load_weights([(w_name, torch.full((8, 64), 33, dtype=torch.uint8))])
    assert 0 in model._online_engram_touched_layers
    with pytest.raises(RuntimeError, match='Unpaired online Engram table'):
        model.validate_weight_update()
    model.abort_weight_update()
    assert 0 in model._online_engram_invalidated_layers
    assert not eng.store.is_loaded

    # _maybe_autoload_engram must skip invalidated layer 0 instead of pulling stale disk weights.
    load_ext = Mock(side_effect=AssertionError('must not autoload invalidated engram layer'))
    monkeypatch.setattr(model, 'load_external_weights', load_ext)
    model._maybe_autoload_engram()
    load_ext.assert_not_called()
    with pytest.raises(RuntimeError, match='external Engram weights are not loaded'):
        model.validate_external_weights_ready()

    # Re-updating both halves online clears invalidation upon commit.
    model.begin_weight_update()
    model.load_weights([
        (w_name, torch.full((8, 64), 44, dtype=torch.uint8)),
        (s_name, torch.full((8, 2), 120, dtype=torch.uint8)),
    ])
    model.validate_weight_update()
    model.validate_external_weights_ready()
    model.commit_weight_update()
    assert 0 not in model._online_engram_invalidated_layers
    eng.on_release()


def test_spec_agent_logprobs_zero_returns_sampled_token_only(monkeypatch):
    """B-3a: SpecModelAgent __compute_logprobs returns (N, 1) sampled-token
    logprobs when max_num_logprobs == 0 and masks invalid (-1) rows."""
    batch_size = 2
    num_spec_tokens = 2
    num_positions = num_spec_tokens + 1
    vocab_size = 8
    raw_lp = torch.arange(batch_size * num_positions * vocab_size, dtype=torch.float32).view(
        batch_size * num_positions, vocab_size
    )
    # Row 0 accepts all 3 positions; row 1 rejects position 2 (-1).
    sampled_ids = torch.tensor([[1, 2, 3], [4, 5, -1]], dtype=torch.long)

    class _FakeLogitsProcessor:

        def __init__(self, *args, **kwargs):
            pass

        async def __call__(self, logits):
            return logits, raw_lp

    class _GuidedHelper:

        def cleanup_sessions(self, sessions):
            pass

        def get_processors(self, session_ctx, response_formats):
            return {}

        async def accept_rejection_sampled_tokens(self, *args, **kwargs):
            pass

    monkeypatch.setattr('lmdeploy.pytorch.spec_decode.spec_agent.FusedLogitsProcessor', _FakeLogitsProcessor)
    agent = object.__new__(SpecModelAgent)
    agent.num_spec_tokens = num_spec_tokens
    agent.specdecode_config = SimpleNamespace(model_config=None)
    agent.misc_config = SimpleNamespace(logprobs_mode='raw_logprobs')
    agent.guided_helper = _GuidedHelper()
    agent.rejection_sampler = lambda logits, draft, si, **kw: (
        sampled_ids,
        torch.tensor([0, 1], dtype=torch.long),
        torch.tensor([3, 5], dtype=torch.long),
    )

    model_inputs = ModelInputs(
        input_ids=torch.zeros(1, batch_size * num_positions, dtype=torch.long),
        seq_length=torch.full((batch_size,), num_positions, dtype=torch.long),
        history_lengths=torch.zeros(batch_size, dtype=torch.long),
        block_offsets=torch.zeros(batch_size, 1, dtype=torch.long),
        num_ignored_history=torch.zeros(batch_size, dtype=torch.long),
        is_decoding=True,
        max_q_seqlen=num_positions,
        max_kv_seqlen=num_positions,
        sum_kv_seqlen=batch_size * num_positions,
    )
    extra_inputs = ARSpecExtraInputs(
        target_logits=torch.zeros(batch_size * num_positions, vocab_size),
        output_draft_token_ids=torch.zeros(batch_size, num_spec_tokens, dtype=torch.long),
    )

    out0 = asyncio.run(agent._rejection_sampling(
        model_inputs, extra_inputs, SamplingInputs(max_top_k=1, batch_size=batch_size, max_num_logprobs=0)
    ))
    assert out0.logprobs is not None
    assert out0.logprobs.vals.shape == (batch_size * num_positions, 1)
    assert out0.logprobs.indices.shape == (batch_size * num_positions, 1)
    assert out0.logprobs.indices.flatten().tolist() == [1, 2, 3, 4, 5, -1]
    assert out0.logprobs.vals[0, 0].item() == raw_lp[0, 1].item()
    assert out0.logprobs.vals[-1, 0].item() == -float('inf')

    out_neg = asyncio.run(agent._rejection_sampling(
        model_inputs, extra_inputs, SamplingInputs(max_top_k=1, batch_size=batch_size, max_num_logprobs=-1)
    ))
    assert out_neg.logprobs is None


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('filter_value', [-float('inf'), -1e4])
def test_process_bad_words_blocks_token_zero_alongside_padding(dtype, filter_value):
    """B-3b: -1 padding aliasing index 0 must never undo a real ban on token 0."""
    scores = torch.arange(24, dtype=dtype).view(4, 6)
    orig = scores.clone()
    bad_words = torch.tensor([
        [0, -1, -1],
        [-1, 0, 2],
        [-1, -1, -1],
        [3, 5, -1],
    ], dtype=torch.long)
    mask = bad_words >= 0
    _process_bad_words_(scores, bad_words, mask, filter_value=filter_value)

    expected_val = torch.tensor(filter_value, dtype=dtype).item()
    assert scores[0, 0].item() == expected_val
    torch.testing.assert_close(scores[0, 1:], orig[0, 1:])
    assert scores[1, 0].item() == expected_val and scores[1, 2].item() == expected_val
    torch.testing.assert_close(scores[2], orig[2])
    assert scores[3, 3].item() == expected_val and scores[3, 5].item() == expected_val
    assert scores[3, 0].item() == orig[3, 0].item()


def test_management_weights_update_group_endpoints_serialize_lifecycle():
    """B-3c: /init_weights_update_group and /destroy_weights_update_group hold
    the management lifecycle lock so they serialize with /sleep and updates."""
    import httpx
    from fastapi import APIRouter, FastAPI

    from lmdeploy.serve.openai.endpoints.management import register

    async def _run():
        entered = asyncio.Event()
        release = asyncio.Event()
        overlap = []

        async def slow_init(_req):
            entered.set()
            await release.wait()
            return True, 'ok'

        async def fast_destroy(_req):
            if not release.is_set():
                overlap.append('destroy_ran_during_init')
            return True, 'ok'

        backend = SimpleNamespace(
            init_weights_update_group=AsyncMock(side_effect=slow_init),
            destroy_weights_update_group=AsyncMock(side_effect=fast_destroy),
        )
        frontend = SimpleNamespace(backend='pytorch', engine=backend)
        app = FastAPI()
        router = APIRouter()
        register(router, SimpleNamespace(async_engine=frontend))
        app.include_router(router)

        init_req = InitWeightsUpdateGroupRequest(
            master_address='127.0.0.1',
            master_port=29500,
            rank_offset=1,
            world_size=2,
            group_name='g',
        )
        destroy_req = DestroyWeightsUpdateGroupRequest(group_name='g')
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            t1 = asyncio.create_task(client.post('/init_weights_update_group', json=init_req.model_dump()))
            await entered.wait()
            t2 = asyncio.create_task(client.post('/destroy_weights_update_group', json=destroy_req.model_dump()))
            await asyncio.sleep(0.02)
            assert not t2.done()
            release.set()
            r1, r2 = await asyncio.gather(t1, t2)
        assert r1.status_code == 200 and r2.status_code == 200
        assert overlap == []

    asyncio.run(_run())


def test_kv_lifecycle_can_evict_skips_hot_swa_pinned_leaves():
    """S-3: KVBlockLifecycle.can_evict() respects Hot-SWA pins on leaf nodes."""
    scheduler = _scheduler()
    _, leaf = _seed(scheduler, hot_step=256)
    lifecycle = scheduler.block_trie._kv_lifecycle
    assert leaf in lifecycle.leaves
    assert not scheduler.hot_swa.index.is_pinned(leaf)
    assert lifecycle.can_evict(1, {}) is True

    # Pin the hot-SWA leaf; can_evict() must report False until unpinned.
    slot = scheduler.hot_swa.index.lookup(leaf, pin=True)
    assert slot is not None
    assert scheduler.hot_swa.index.is_pinned(leaf)
    assert lifecycle.can_evict(1, {}) is False

    scheduler.hot_swa.index.unpin(slot)
    assert not scheduler.hot_swa.index.is_pinned(leaf)
    assert lifecycle.can_evict(1, {}) is True


def test_v41_mega_moe_multichunk_clamps_valid_count(monkeypatch):
    """S-4b: Sm90V41FP4MegaMoE multi-chunk fallback clamps valid_count per chunk
    and passes None on dummy chunks."""
    from lmdeploy.pytorch.backends.cuda.moe import v41_mega_moe_fp4 as mega_mod

    runner = Sm90V41FP4MegaMoE.__new__(Sm90V41FP4MegaMoE)
    runner.ep_size = 1
    runner.dp_size = 1
    runner.attn_tp = 1
    runner.capacity = 4
    runner.hidden_size = 4
    runner.prefill_runner = None
    runner.workspace = SimpleNamespace(num_max_tokens_per_rank=4)

    seen_valid_counts = []

    def fake_run_chunk(h, w, i, l1, l2, *, token_hint, valid_count, is_dummy):
        seen_valid_counts.append((h.size(0), None if valid_count is None else int(valid_count.item()), is_dummy))
        return torch.zeros((h.size(0), 4), dtype=h.dtype)

    runner._run_chunk = fake_run_chunk
    hidden = torch.zeros((10, 4), dtype=torch.bfloat16)
    topk_w = torch.zeros((10, 2), dtype=torch.float32)
    topk_i = torch.zeros((10, 2), dtype=torch.int32)
    valid_count = torch.tensor(6, dtype=torch.int32)

    ctx = SimpleNamespace(moe_valid_token_count=valid_count, is_dummy=False, dp_meta=None)
    monkeypatch.setattr(mega_mod, 'get_step_ctx_manager', lambda: SimpleNamespace(current_context=lambda: ctx))

    # 3 real chunks + 1 trailing EP-padding dummy chunk (max_rows_ep=16 > rows=10).
    out = runner.forward(hidden, topk_w, topk_i, None, None, max_rows_ep=16)
    assert out.shape == (10, 4)
    assert seen_valid_counts == [(4, 4, False), (4, 2, False), (2, 0, False), (0, None, True)]

    seen_valid_counts.clear()
    runner.forward(hidden, topk_w, topk_i, None, None, max_rows_ep=12, apply_valid_count=False)
    assert seen_valid_counts == [(4, None, False), (4, None, False), (2, None, False)]


def test_ray_executor_forward_async_skips_hot_swa_receipt_when_local_ipc_active(monkeypatch):
    """C-2: RayExecutor.forward_async guards Hot-SWA receipt when _local_ipc is
    active or _prev_out is None."""
    import ray

    ex = RayExecutor.__new__(RayExecutor)
    ex.dag = object()
    ex._prev_inputs = None
    ex._prev_out = None
    ex._output_steps = __import__('collections').deque()
    ex.workers = [SimpleNamespace(forward_async=SimpleNamespace(remote=lambda _x: asyncio.sleep(0)))]

    monkeypatch.setattr(ray, 'put', lambda x: x)
    cache_inputs = SimpleNamespace(
        ssm_state_access_id=None,
        pd_export=False,
        pd_forward_id=None,
        hot_swa_commit_plan=[('c',)],
        hot_swa_flush_plan=(),
        hot_swa_restore_plan=(),
    )
    inputs = {'cache_inputs': cache_inputs}

    async def _run():
        # When _local_ipc is set, forward_async must not wrap _prev_out into a Hot-SWA receipt.
        ex._local_ipc = SimpleNamespace(send_all=MagicMock())
        receipt = await ex.forward_async(inputs)
        assert receipt is None
        if ex._local_ipc.send_all.called:
            assert ex._prev_out is None
        elif ex._prev_out is not None:
            # Drain pending RPC coroutines when running without a _local_ipc fast path.
            await asyncio.gather(*ex._prev_out)
            ex._prev_out = None

        # When _local_ipc is None, forward_async returns the Hot-SWA receipt as expected.
        ex._local_ipc = None
        receipt2 = await ex.forward_async(inputs)
        assert receipt2 is not None
        await receipt2

    asyncio.run(_run())


def _dist_request(weights, *, group_name='trainer', finished=True, weight_version=None):
    """Build an UpdateWeightsFromDistributedRequest for named tensors."""
    return UpdateWeightsFromDistributedRequest(
        names=[name for name, _ in weights],
        dtypes=[str(tensor.dtype).removeprefix('torch.') for _, tensor in weights],
        shapes=[list(tensor.shape) for _, tensor in weights],
        group_name=group_name,
        finished=finished,
        weight_version=weight_version,
    )


def test_distributed_zero_write_failure_cleans_transaction_and_allows_retry(monkeypatch):
    """P1-1: distributed zero-write validation failure aborts cleanly, clears
    _pending_weight_group, preserves inference readiness, and allows retry."""
    model, tensors = _tiny_v41_model(quantized=True)
    agent = _agent()
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    agent._model_update_group = {'trainer': object()}
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 'cpu')
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(torch.cuda, 'empty_cache', Mock())

    def _run_dist(weights, *, finished=True, weight_version=None):
        monkeypatch.setattr(
            agent, '_receive_trainer_bucket', lambda _pg, _tensors, _bucket: list(weights)
        )
        return agent.update_weights_from_distributed(
            _dist_request(weights, finished=finished, weight_version=weight_version)
        )

    # 1. Single-bucket unpaired wo_a.weight (0 writes) with finished=True must reject cleanly.
    res = _run_dist([('layers.0.attn.wo_a.weight', tensors['layers.0.attn.wo_a.weight'])], finished=True)
    assert isinstance(res, WeightUpdateRejected) and res[0] is False
    assert model._in_online_weight_update is False
    assert model._load_buffers == {}
    assert model._online_projection_keys == set()
    assert agent._pending_weight_group is None
    assert model._has_completed_initial_load is True
    assert model._weights_materialized is True
    assert model._online_update_aborted is False
    model._assert_weights_ready_for_inference()

    # 2. Multi-bucket unpaired wo_a.weight (0 writes) followed by empty finished=True also cleans up.
    ok_mid, _ = _run_dist([('layers.0.attn.wo_a.weight', tensors['layers.0.attn.wo_a.weight'])], finished=False)
    assert ok_mid is True
    assert agent._pending_weight_group == 'trainer'
    res_end = _run_dist([], finished=True)
    assert isinstance(res_end, WeightUpdateRejected) and res_end[0] is False
    assert model._in_online_weight_update is False
    assert model._load_buffers == {}
    assert agent._pending_weight_group is None
    model._assert_weights_ready_for_inference()

    # 3. Retrying with full wo_a.weight + wo_a.scale succeeds cleanly without duplicate-key error.
    ok_retry, _ = _run_dist([
        ('layers.0.attn.wo_a.weight', tensors['layers.0.attn.wo_a.weight']),
        ('layers.0.attn.wo_a.scale', tensors['layers.0.attn.wo_a.scale']),
    ], finished=True)
    assert ok_retry is True
    assert model._in_online_weight_update is False
    assert model._load_buffers == {}
    assert agent._pending_weight_group is None
    model._assert_weights_ready_for_inference()


@pytest.mark.parametrize('versioned', [False, True])
@pytest.mark.parametrize('second_path', ['update_params', 'distributed'])
def test_second_rejected_zero_write_update_preserves_pending_offloaded_restore(
    monkeypatch, versioned, second_path
):
    """P1-2: a rejected zero-write update while offloaded must preserve
    _pending_offloaded_restore and _pending_weight_version from a prior
    successful offloaded update."""
    model, tensors = _tiny_v41_model(quantized=True)
    agent = _agent()
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    agent._model_update_group = {'trainer': object()}
    extra = {'rl_weight_versioning': True, 'weight_version': 'v1'}
    if versioned:
        agent.cache_config.kv_transfer_config = SimpleNamespace(
            kv_connector='MooncakeStoreConnector',
            kv_connector_extra_config=extra,
        )

    moves = []

    def _fake_to(device=None, **kwargs):
        moves.append('to_cpu' if device == 'cpu' else 'to_cuda')
        return model

    monkeypatch.setattr(model, 'to', _fake_to)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(torch.cuda, 'empty_cache', Mock())

    asyncio.run(agent.sleep(level=1))
    assert agent._weights_offloaded is True
    assert agent._pending_offloaded_restore is False

    # 1. First successful offloaded update sets _pending_offloaded_restore (and _pending_weight_version).
    new_head = torch.full_like(tensors['head.weight'], 1.5)
    target_ver = 'v2' if versioned else None
    agent.update_params(_params(agent, [('head.weight', new_head)], True, weight_version=target_ver))
    assert agent._pending_offloaded_restore is True
    assert agent._pending_weight_version == target_ver
    assert model._uncommitted_online_update is True
    assert torch.equal(model.head.weight, new_head)

    # 2. Second rejected zero-write updates (unknown key & unpaired wo_a.weight) must preserve both flags.
    bad_cases = [
        ([('bad.weight', torch.ones(2, 2, dtype=torch.bfloat16))], ValueError, 'Unexpected DeepSeek-V4.1'),
        ([('layers.0.attn.wo_a.weight', tensors['layers.0.attn.wo_a.weight'])], RuntimeError, 'Unpaired wo_a'),
    ]
    for bad_weights, exc_cls, match in bad_cases:
        if second_path == 'update_params':
            with pytest.raises(exc_cls, match=match):
                agent.update_params(_params(agent, bad_weights, True, weight_version='v3' if versioned else None))
        else:
            monkeypatch.setattr(agent, '_prepare_weight_receive', lambda _req: (object(), [], None))
            monkeypatch.setattr(agent, '_receive_trainer_bucket', lambda _pg, _tensors, _bucket, w=bad_weights: list(w))
            res = agent.update_weights_from_distributed(
                _dist_request(bad_weights, finished=True, weight_version='v3' if versioned else None)
            )
            assert isinstance(res, WeightUpdateRejected) and res[0] is False

        assert agent._pending_offloaded_restore is True
        assert agent._pending_weight_version == target_ver
        assert model._in_online_weight_update is False
        assert model._load_buffers == {}
        assert model._uncommitted_online_update is True
        assert model._weights_materialized is True

    # 3. wakeup(['kv_cache']) still restores GPU weights and commits the first update.
    agent.wakeup(['kv_cache'])
    assert moves == ['to_cpu', 'to_cuda']
    assert agent._weights_offloaded is False
    assert agent._pending_offloaded_restore is False
    assert agent._pending_weight_version is None
    assert model._uncommitted_online_update is False
    if versioned:
        assert extra['weight_version'] == 'v2'
        assert not agent._rl_store_needs_commit
    agent.build_cache_engine.assert_called_once()
    agent.warmup.assert_called_once()


def _engine_with_agent(agent):
    """Build a minimal Engine wired to a local BaseModelAgent for state-machine
    tests."""
    scheduler = _scheduler()
    engine = Engine.__new__(Engine)
    engine.scheduler = scheduler
    engine.cache_config = scheduler.cache_config
    engine._sleeping_tags = set()
    engine.req_manager = RequestManager()
    engine._engine_loop = None
    engine.engine_conn = Mock()
    engine.dist_config = SimpleNamespace(dp=1)
    engine.executor = SimpleNamespace(
        model_agent=agent,
        update_params=agent.update_params,
        update_weights_from_distributed=agent.update_weights_from_distributed,
        update_weights_from_ipc=agent.update_weights_from_ipc,
        destroy_weights_update_group=agent.destroy_weights_update_group,
        get_weight_update_state=agent.get_weight_update_state,
        wakeup=agent.wakeup,
        cache_config=scheduler.cache_config,
    )
    return engine


def test_plain_model_dirty_weight_state_rejects_empty_final_markers(monkeypatch):
    """Gap 1: plain models without begin_weight_update or _weights_materialized
    must stay dirty after a failed partial update and reject empty final
    markers until a non-empty reload commits cleanly."""

    class _PlainModel(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2))
            self.fail_load = False

        def load_weights(self, weights):
            for _name, tensor in weights:
                self.weight.data.copy_(tensor)
                if self.fail_load:
                    raise RuntimeError('partial plain-model write failed')

    model = _PlainModel()
    assert not hasattr(model, 'begin_weight_update')
    assert not hasattr(model, '_weights_materialized')

    agent = _agent()
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    agent._model_update_group = {'g1': object()}
    agent._checkpoint_engine_zmq_ctx = object()
    engine = _engine_with_agent(agent)

    monkeypatch.setattr(agent_module, 'process_weights_after_loading', Mock())
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 'cpu')
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(uuid='0'))
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(torch.cuda, 'empty_cache', Mock())

    # 1. Partial mutated update fails -> both agent and engine become dirty and inference stays blocked.
    model.fail_load = True
    with pytest.raises(RuntimeError, match='partial plain-model write failed'):
        engine.update_params(_params(agent, [('weight', torch.ones(2))], True))
    model.fail_load = False
    assert agent.has_dirty_weight_update() is True
    assert agent.get_weight_update_state()[0] is True
    assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)

    # 2. Single-step empty encoded update_params(finished=True) is rejected and keeps engine dirty.
    with pytest.raises(RuntimeError, match='Missing target reload after a failed in-place update'):
        engine.update_params(_params(agent, [], True))
    assert agent.has_dirty_weight_update() is True
    assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)

    # 3. Two-step empty finished=False followed by empty finished=True is also rejected and stays dirty.
    engine.update_params(_params(agent, [], False))
    with pytest.raises(RuntimeError, match='Missing target reload after a failed in-place update'):
        engine.update_params(_params(agent, [], True))
    assert agent.has_dirty_weight_update() is True
    assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)

    # 4. Direct empty distributed finished=True and empty IPC transfer are also rejected while dirty.
    monkeypatch.setattr(agent, '_receive_trainer_bucket', lambda _pg, _tensors, _bucket: [])
    res_dist = agent.update_weights_from_distributed(_dist_request([], group_name='g1', finished=True))
    assert res_dist[0] is False
    assert 'Missing target reload after a failed in-place update' in res_dist[1]
    assert agent.has_dirty_weight_update() is True

    empty_ipc_worker = SimpleNamespace(
        update_weights_from_ipc=lambda _ctx, _h, *, device_id, run, post_hook: post_hook() if post_hook else None
    )
    with patch.object(agent_module.importlib, 'import_module', return_value=empty_ipc_worker):
        res_ipc = agent.update_weights_from_ipc(UpdateWeightsFromIPCRequest(zmq_handles={'GPU-0': 'ipc://x'}))
    assert res_ipc[0] is False
    assert 'Missing target reload after a failed in-place update' in res_ipc[1]
    assert agent.has_dirty_weight_update() is True

    # 5. A real non-empty reload (including multi-bucket finished=False -> empty finished=True) commits cleanly.
    engine.update_params(_params(agent, [('weight', torch.full((2,), 3.0))], False))
    assert agent.has_dirty_weight_update() is True
    engine.update_params(_params(agent, [], True))
    assert not agent.has_dirty_weight_update()
    assert agent.get_weight_update_state() == (False, 1, None)
    assert not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
    assert torch.equal(model.weight, torch.full((2,), 3.0))

    # 6. Offloaded restore failure in wakeup marks plain model dirty again and blocks empty recovery.
    agent._weights_offloaded = True
    engine.update_params(_params(agent, [('weight', torch.full((2,), 5.0))], True))
    assert agent._pending_offloaded_restore is True
    assert not agent.has_dirty_weight_update()
    monkeypatch.setattr(model, 'to', Mock(side_effect=RuntimeError('restore boom')))
    with pytest.raises(RuntimeError, match='restore boom'):
        agent.wakeup(['weights'])
    assert agent.has_dirty_weight_update() is True
    with pytest.raises(RuntimeError, match='Missing target reload after a failed in-place update'):
        agent.update_params(_params(agent, [], True))


def test_destroy_weights_update_group_releases_interrupted_ownership(monkeypatch):
    """Gap 2: destroying a group after finished=False must abort mutated weights,
    release Engine's distributed ownership into dirty (or restore clean admission
    on zero-write), and allow clean recovery via another source."""
    model, tensors = _tiny_v41_model(quantized=True)
    agent = _agent()
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    agent._model_update_group = {'g1': object(), 'g_other': object(), 'g2': object()}
    engine = _engine_with_agent(agent)

    destroyed_pgs = []
    monkeypatch.setattr(dist, 'destroy_process_group', lambda pg: destroyed_pgs.append(pg))
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 'cpu')
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(torch.cuda, 'empty_cache', Mock())

    def _run_dist(group_name, weights, *, finished):
        monkeypatch.setattr(
            agent, '_receive_trainer_bucket', lambda _pg, _tensors, _bucket, w=weights: list(w)
        )
        return asyncio.run(
            engine.update_weights_from_distributed(
                _dist_request(weights, group_name=group_name, finished=finished)
            )
        )

    # 1. Mutated finished=False on g1 establishes distributed ownership on g1 and pauses admission.
    ok, _ = _run_dist('g1', [('norm.weight', tensors['norm.weight'])], finished=False)
    assert ok is True
    assert engine._live_update_group == 'g1'
    assert agent._pending_weight_group == 'g1'
    assert agent.get_weight_update_state() == (True, 0, ('distributed', 'g1'))
    assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)

    # Destroying an unrelated group leaves g1 ownership intact.
    ok_unrelated, _ = asyncio.run(
        engine.destroy_weights_update_group(DestroyWeightsUpdateGroupRequest(group_name='g_other'))
    )
    assert ok_unrelated is True
    assert engine._live_update_group == 'g1'
    assert agent.get_weight_update_state() == (True, 0, ('distributed', 'g1'))

    # 2. Destroying g1 aborts model, marks dirty, and releases active ownership while keeping admission paused.
    ok_destroy, _ = asyncio.run(
        engine.destroy_weights_update_group(DestroyWeightsUpdateGroupRequest(group_name='g1'))
    )
    assert ok_destroy is True
    assert agent._pending_weight_group is None
    assert agent.has_dirty_weight_update() is True
    assert model._in_online_weight_update is False
    assert model._online_update_aborted is True
    assert engine._live_update_group is None
    assert agent.get_weight_update_state() == (True, 0, None)
    assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)

    # Empty final marker on g2 is still blocked while dirty.
    ok_empty, msg_empty = _run_dist('g2', [], finished=True)
    assert ok_empty is False and 'Missing target reload' in msg_empty
    assert agent.has_dirty_weight_update() is True

    # 3. Full reload via new group g2 is no longer stranded and recovers cleanly.
    ok_recover, msg_recover = _run_dist('g2', list(tensors.items()), finished=True)
    assert ok_recover is True, msg_recover
    assert not agent.has_dirty_weight_update()
    assert engine._live_update_group is None
    assert agent.get_weight_update_state() == (False, 1, None)
    assert not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)

    # 4. Zero-write finished=False (unpaired wo_a.weight buffered without mutating parameters)
    # destroyed on g3 closes model tx cleanly and resumes Engine admission without poisoning.
    agent._model_update_group['g3'] = object()
    ok_zw, _ = _run_dist('g3', [('layers.0.attn.wo_a.weight', tensors['layers.0.attn.wo_a.weight'])], finished=False)
    assert ok_zw is True
    assert engine._live_update_group == 'g3'
    assert agent._pending_weight_group == 'g3'
    assert agent.get_weight_update_state() == (False, 1, ('distributed', 'g3'))

    ok_zw_destroy, _ = asyncio.run(
        engine.destroy_weights_update_group(DestroyWeightsUpdateGroupRequest(group_name='g3'))
    )
    assert ok_zw_destroy is True
    assert agent._pending_weight_group is None
    assert not agent.has_dirty_weight_update()
    assert model._in_online_weight_update is False
    assert model._load_buffers == {}
    assert model._online_update_aborted is False
    assert agent.get_weight_update_state() == (False, 1, None)
    assert not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)

    # 5. Another source attempting to switch mid-transaction is rejected.
    agent._model_update_group['g4'] = object()
    ok_g4, _ = _run_dist('g4', [('norm.weight', tensors['norm.weight'])], finished=False)
    assert ok_g4 is True
    ok_other, msg_other = _run_dist('g2', [('norm.weight', tensors['norm.weight'])], finished=True)
    assert ok_other is False and 'Unfinished weight transaction' in msg_other
    assert agent.has_dirty_weight_update() is True
    assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)


def test_forbid_cuda_sync_standalone_cpu_guard():
    """Verify forbid_cuda_sync ported to PR #5532 guards simulated D2H and
    scalar conversions on CPU."""
    src = torch.ones(2, dtype=torch.float32)
    dst = torch.empty(2, dtype=torch.float32)
    scratch = torch.zeros(2, dtype=torch.float32)
    with forbid_cuda_sync(guard_all_tensors=True, guarded_cpu_sources=(src,)):
        # Ordinary CPU scratch copy is allowed.
        dst.copy_(scratch)
        # Simulated D2H copy from guarded_cpu_sources is forbidden.
        with pytest.raises(RuntimeError, match='Forbidden CUDA host synchronization'):
            dst.copy_(src)
        # Implicit scalar sync is forbidden.
        with pytest.raises(RuntimeError, match='Forbidden CUDA host synchronization'):
            src[0].item()
    # Guard cleanly restores after exit.
    assert src[0].item() == 1.0
