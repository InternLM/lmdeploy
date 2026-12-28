# Copyright (c) OpenMMLab. All rights reserved.
"""Reproductions for the Stack 2 Gate-2 review."""
import asyncio
import os
import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.backends.default.multinomial_sampling import DefaultMultinomialSamplingImpl
from lmdeploy.pytorch.backends.default.rejection_sampling import DefaultRejectionSamplingImpl
from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs, _process_bad_words_
from lmdeploy.pytorch.engine.model_agent import agent as agent_module
from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
from lmdeploy.pytorch.models.deepseek_v41.dspark_av import (
    DSparkAdaptiveVerification,
    expand_sampling_inputs_packed,
    packed_rejection_sample,
)
from lmdeploy.pytorch.strategies.ar_spec.model_agent import (
    ARSpecExtraInputs,
    ARSpecModelAgentStrategy,
    ARSpecStoppingCriteria,
)
from lmdeploy.pytorch.utils import forbid_cuda_sync
from tests.pytorch.spec_decode.test_v41_dspark_rl_exactness_and_update import (
    _ipc,
    _model_inputs,
    _params,
)
from tests.pytorch.spec_decode.test_v41_dspark_rl_exactness_and_update import worker as gate2_worker

worker = gate2_worker


def _markov_confidence(first):
    return torch.tensor([[.10, .99 if first else .01, .01, .01, .01], [.01] * 5])


def _verify(av, first, forced=None):
    inputs = _model_inputs([6, 6])
    inputs.state_offsets = torch.arange(2)
    drafts = torch.zeros((2, 5), dtype=torch.long)
    drafts[0, 0] = first
    extra = ARSpecExtraInputs(output_draft_token_ids=drafts, draft_confidences=_markov_confidence(first))
    _, packed = av.pack_verify_inputs(inputs, extra, slots_cpu=np.arange(2), forced_draft_budget=forced)
    return drafts, packed.verification_layout


@pytest.mark.parametrize('ready', [False, True])
def test_markov_no_selection_bias(monkeypatch, ready):
    """P0-1.

    B=2, K=5, P=Q=(.5,.5), 4096 trials conditioned on each first proposal.
    """
    monkeypatch.setattr('lmdeploy.pytorch.engine.logits_process._multinomial_sampling',
                        DefaultMultinomialSamplingImpl().forward)
    n = 4096
    slots = torch.arange(2)
    policy = SamplingInputs(batch_size=2, max_top_k=0, random_offsets=torch.arange(2), random_seeds=torch.arange(2))
    impl = DefaultRejectionSamplingImpl()
    torch.manual_seed(123)
    counts = []
    for first in (0, 1):
        av = DSparkAdaptiveVerification(5, max_slots=2, device='cpu', attn_tp=8)
        # Warm with two low-confidence, independent proposals.
        for _ in range(2):
            av.record_confidences(_markov_confidence(0), slots)
        av._ring._events = [Mock(), Mock()]
        # Allow generation 2 to retire. Generation 3 has its own D2H
        # event and must stay unreadable even when that event is ready.
        av._ring._events[av._ring._pending[0]].query.return_value = True
        with forbid_cuda_sync(guard_all_tensors=True):
            av.record_confidences(_markov_confidence(first), slots)
            pending = av._ring._pending[0]
            assert av._ring._snapshot_gen[pending] == 3
            av._ring._events[pending].query.return_value = ready
            budget, _ = av.select_budget(np.array([5, 5]), np.arange(2), budget_step=2)
            drafts, layout = _verify(av, first)
            assert layout.draft_budget == budget == 0
            assert torch.equal(layout.verified, torch.zeros_like(slots))
            # Explicit caller-provided rows still select the original layout.
            probe = av.build_layout(slots, torch.full((2,), 5), 2,
                                    confidence_probs=_markov_confidence(first), exact_total_tokens=4)
            _, forced = _verify(av, first, forced=2)
            assert torch.equal(forced.verified, torch.tensor([1, 1]))
            if first:
                assert torch.equal(probe.verified, torch.tensor([2, 0]))
            expanded = expand_sampling_inputs_packed(policy, layout)
            logits = torch.zeros((2, 2))
            probs = torch.full((2, 5, 2), .5)
            values = [packed_rejection_sample(impl, logits, drafts, expanded, probs, layout, policy)[0][0, 0]
                      for _ in range(n)]
        counts.append(int(torch.stack(values).sum()))
        assert abs(counts[-1] / n - .5) < .025
        assert av._ring.proposal_gen == 3
        av._ring._events[pending].query.assert_not_called()
        assert all(not ev.synchronize.called for ev in av._ring._events)
    print(f'P0-1 ready={ready} counts={counts}, P(1)={sum(counts) / (2*n):.6f}')
    assert abs(sum(counts) / (2 * n) - .5) < .025


@pytest.mark.parametrize('first', [0, 1])
def test_high_lagged_budget_is_used_even_when_current_confidence_is_low(first):
    av = DSparkAdaptiveVerification(5, max_slots=2, device='cpu', attn_tp=8)
    with forbid_cuda_sync(guard_all_tensors=True):
        av.record_confidences(_markov_confidence(1), torch.arange(2))
        av.record_confidences(_markov_confidence(first), torch.arange(2))
        _, layout = _verify(av, first)
        assert layout.draft_budget == 2
        assert torch.equal(layout.verified, torch.tensor([2, 0]))


def test_generation_is_local_to_superseded_slots():
    av = DSparkAdaptiveVerification(5, max_slots=4, device='cpu')
    ring = av._ring

    def publish(slot, value):
        av.record_confidences(torch.full((1, 5), value), torch.tensor([slot]), slots_cpu=np.array([slot]))

    def check(a, b):
        assert np.allclose(ring.read_stale_np(np.array([0, 1])), [[a] * 5, [b] * 5])
        assert torch.equal(ring.lagged_gpu[:2], torch.tensor([[a] * 5, [b] * 5]))

    with forbid_cuda_sync(guard_all_tensors=True):
        publish(0, .2)
        check(1., 1.)
        publish(1, .6)  # A new prefill must not promote slot zero.
        check(1., 1.)
        publish(0, .3)
        check(.2, 1.)
        publish(1, .7)
        check(.2, .6)
        av.reset_slots([1])
        check(.2, 1.)
        assert torch.equal(ring.live_gpu[1], torch.ones(5))
        publish(1, .1)
        check(.2, 1.)
        publish(0, .8)
        check(.3, 1.)
        publish(1, .9)
        check(.3, .1)
        av.reset_runtime_state()
        check(1., 1.)


def test_stop_position_shares_one_tp_packet(monkeypatch):
    calls = []
    rank = 0

    def broadcast(t, **kw):
        if rank == 0:
            calls.append(t.clone())
        else:
            t.copy_(calls[0])
        return Mock()

    monkeypatch.setattr(torch.distributed, 'broadcast', broadcast)
    monkeypatch.setattr(torch.distributed, 'get_global_rank', lambda *a: 0)
    monkeypatch.setattr(torch.distributed, 'get_rank', lambda *a: rank)
    ctx = SimpleNamespace(attn_tp_group=SimpleNamespace(gpu_group=object()))
    strategy = ARSpecModelAgentStrategy(5)
    inputs = _model_inputs([6])
    extra = ARSpecExtraInputs(next_token_ids=torch.tensor([130]), last_token_indices=torch.tensor([3]),
                              output_token_ids=torch.tensor([[127, 128, 129, 130, -1, -1]]),
                              num_rejected_tokens=torch.tensor([2]), stop_pos=torch.tensor([1]))
    with torch.inference_mode(), forbid_cuda_sync(guard_all_tensors=True):
        with strategy.broadcast_next_token(extra.next_token_ids, extra, ctx):
            pass
        rank = 1
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.rank, agent.dist_ctx, agent.agent_strategy = rank, ctx, strategy
        agent.state_cache_engine = SimpleNamespace(named_state_caches={})
        agent.model_config = SimpleNamespace(enable_replayssm=False)
        commit = Mock(return_value=True)
        agent.patched_model = SimpleNamespace(get_model=lambda: SimpleNamespace(commit_spec_state=commit))

        async def propose(mi, ex, _):
            commit.assert_called_once()
            assert torch.equal(commit.call_args.args[-1], torch.tensor([2]))
            assert torch.equal(ex.stop_pos, extra.stop_pos)
            return ex

        agent.spec_agent = SimpleNamespace(num_spec_tokens=5, is_enabled=lambda: True,
                                           async_model_forward=propose, post_broadcast=lambda *_: nullcontext())
        _, _, follower, _ = asyncio.run(agent._step_postprocess_without_output(
            inputs, None, ARSpecExtraInputs(), None, True))
    assert len(calls) == 1 and calls[0].numel() == 10
    assert torch.equal(follower.stop_pos, extra.stop_pos)
    assert torch.equal(follower.num_rejected_tokens, extra.num_rejected_tokens)
    assert torch.equal(follower.output_token_ids, extra.output_token_ids)
    commit.return_value = None
    assert not agent._commit_model_spec_state(inputs, follower)


def test_stop_truncated_checkpoint_126_to_128():
    # Triton must install the interpreter before importing its language ops.
    code = """
from pytest import MonkeyPatch
from tests.pytorch.spec_decode.test_v41_dspark_gate2 import _check_stop_checkpoint
for rollback in (True, False, None):
    with MonkeyPatch.context() as patch:
        _check_stop_checkpoint(patch, rollback)
"""
    subprocess.run([sys.executable, '-c', code], env=dict(os.environ, TRITON_INTERPRET='1'), check=True)


def _check_stop_checkpoint(monkeypatch, rollback):

    from lmdeploy.pytorch.backends import get_backend
    from lmdeploy.pytorch.backends.attention import V41AttentionBuildSpec
    from lmdeploy.pytorch.consts import (
        V41_COMPRESS_STATE_R2_CACHE_NAME,
        V41_ENGRAM_HISTORY_CACHE_NAME,
        V41_WINDOW_KV_CACHE_NAME,
    )
    from lmdeploy.pytorch.kernels.cuda import copy_cache
    from lmdeploy.pytorch.kernels.cuda.v41_spec_rollback import begin_v41_spec_transaction
    from lmdeploy.pytorch.models.deepseek_v41.dspark import DeepseekV41DSparkModel
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM
    from lmdeploy.pytorch.paging.decode_checkpoint import _is_accepted
    from lmdeploy.pytorch.spec_decode.proposers.dspark import DSpark

    inputs = _model_inputs([6])
    inputs.state_offsets = torch.tensor([0])
    inputs.history_lengths = torch.tensor([126])
    inputs.input_ids = torch.arange(126, 132)[None]
    win = torch.zeros((1, 2, 144, 584), dtype=torch.uint8)
    eng = torch.tensor([[123, 124, 125], [-1, -1, -1]], dtype=torch.int32)
    r2 = torch.zeros(1, 2, 2, 2, 8)
    state = {V41_WINDOW_KV_CACHE_NAME: win, V41_COMPRESS_STATE_R2_CACHE_NAME: r2, V41_ENGRAM_HISTORY_CACHE_NAME: eng}
    target = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    torch.nn.Module.__init__(target)
    target._attn_impl = get_backend().build_op(V41AttentionBuildSpec(512, 512**-0.5, 128, 0))
    tx = begin_v41_spec_transaction(inputs.state_offsets, inputs.history_lengths, 6, window_state_fp8=win,
                                    r2_state=r2, engram_history=eng, total_tokens=6)
    target._pending_spec_tx = tx if rollback else None
    target._pending_spec_verify_input_ids = inputs.input_ids
    target.engram_hasher = SimpleNamespace(token_map=torch.arange(256))
    payload = win.view(2, -1)[:, :144 * 576].view(2, 144, 576)
    scales = win.view(2, -1)[:, 144 * 576:].view(2, 144, 8)
    for j in range(6):
        payload[0, 126 + j].fill_(126 + j)
        scales[0, 126 + j].fill_(126 + j)
        tx.r2_verify_kv[0, j].fill_(126 + j)
        tx.r2_verify_score[0, j].fill_(226 + j)
    eng[0].fill_(131)
    r2[0, 0].fill_(131)

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank, agent.need_output = 0, True
    agent.dist_ctx = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=1))
    agent.model_config = SimpleNamespace(enable_replayssm=False)
    agent.cache_config = SimpleNamespace(prefix_cache_token_lookahead=1)
    agent.agent_strategy = ARSpecModelAgentStrategy(5)
    agent.patched_model = SimpleNamespace(get_model=lambda: target if rollback is not False else object())
    draft_ring = torch.full((2, 144), -1)
    saved = []

    def copy_target(plan, mask):
        if mask[0]:
            for buf in (win[0], eng, r2[0]):
                buf[1].copy_(buf[0])
            saved.append('target')

    def copy_draft(plan, mask):
        if mask[0]:
            draft_ring[1].copy_(draft_ring[0])
            saved.append('draft')

    agent.state_cache_engine = SimpleNamespace(named_state_caches=state, copy_decode_slots=copy_target)
    agent.spec_agent = SimpleNamespace(num_spec_tokens=5, is_enabled=lambda: True,
                                       state_cache_engine=SimpleNamespace(copy_decode_slots=copy_draft),
                                       post_broadcast=lambda *_: nullcontext())
    extra = ARSpecExtraInputs(num_rejected_tokens=torch.tensor([2]), next_token_ids=torch.tensor([130]),
                              output_token_ids=torch.tensor([[127, 128, 129, 130, -1, -1]]),
                              target_hidden_states=torch.zeros(6, 8),
                              output_draft_token_ids=torch.zeros(1, 5, dtype=torch.long))
    proposer = DSpark(SimpleNamespace(dspark=SimpleNamespace(bundled_draft=True), num_speculative_tokens=5))
    draft = DeepseekV41DSparkModel.__new__(DeepseekV41DSparkModel)
    torch.nn.Module.__init__(draft)
    draft.args, draft.num_stages = SimpleNamespace(window_size=128), 0

    def write(hidden, pos, slots, ring, states):
        valid = slots >= 0
        draft_ring[0, ring[valid]] = pos[valid]

    draft._run_context_kv_proj_and_pack = write

    async def sample(*_):
        return extra.next_token_ids, None, extra.output_token_ids, extra

    async def propose(mi, ex, _):
        context, hidden, lengths, _ = proposer._prepare_context_materialization(mi, ex)
        draft.materialize_context_direct(context, hidden, SimpleNamespace(), accepted_lengths=lengths, eager_mode=True)
        return ex

    agent.async_sampling_logits = sample
    agent.spec_agent.async_model_forward = propose
    *_, output = asyncio.run(agent._step_postprocess_with_output(
        None, None, inputs, SamplingInputs(stop_words=torch.tensor([[128]])),
        ARSpecStoppingCriteria(torch.tensor([20])), None, False, extra_inputs=extra))
    assert output.stop_pos.tolist() == [1] and extra.num_rejected_tokens.tolist() == [2]
    assert draft_ring[0, 126:128].tolist() == [126, 127] and (draft_ring[0, :4] == -1).all()
    backend = SimpleNamespace(get_decode_save_mask=copy_cache.decode_save_mask)
    monkeypatch.setattr(agent_module, 'get_backend', lambda: SimpleNamespace(get_cache_backend=lambda: backend))
    dist = SimpleNamespace(current_context=lambda: agent.dist_ctx)
    monkeypatch.setattr(agent_module, 'get_dist_manager', lambda: dist)
    plan = torch.tensor([[0, 0, 0], [127, 128, 130], [0, 0, 0], [1, 1, 1]])
    # Copy callback uses the mask for the exact boundary.
    agent.state_cache_engine.copy_decode_slots = lambda p, m: copy_target(p, m[1:])
    agent.spec_agent.state_cache_engine.copy_decode_slots = lambda p, m: copy_draft(p, m[1:])
    agent._save_decode_checkpoints(SimpleNamespace(decode_save_plan=plan), inputs, output)
    assert output.decode_checkpoint_mask.tolist() == [False, bool(rollback), False]
    seq = SimpleNamespace(input_end_pos=126, logical_state=0, num_history_ids=128, num_valid_ids=129,
                          _seq_meta=SimpleNamespace(prefix_cache_token_lookahead=1))
    assert _is_accepted(SimpleNamespace(seq=seq, input_end_pos=126, source=0, step=128))
    if not rollback:
        assert not saved
        return
    assert saved == ['target', 'draft']
    for view in (payload, scales):
        assert view[1, 126:132, 0].tolist() == [126, 127, 0, 0, 0, 0]
    assert r2[0, 1, :, :, 0].tolist() == [[126, 127], [226, 227]]
    assert eng[1].tolist() == [125, 126, 127]
    assert torch.equal(draft_ring[1], draft_ring[0])


@pytest.mark.parametrize('failure', ['empty', 'handshake'])
def test_failed_ipc_before_write_preserves_frozen_draft(worker, monkeypatch, failure):
    worker._bundled_update_pending = False
    draft = worker.spec_agent.get_model()
    target = worker.patched_model.get_model()
    if failure == 'empty':
        success, msg = _ipc(worker, [], monkeypatch)
    else:
        from lmdeploy.serve.openai.protocol import UpdateWeightsFromIPCRequest

        monkeypatch.setattr(worker, '_receive_checkpoint_weights', Mock(side_effect=ValueError('handshake failed')))
        success, msg = worker.update_weights_from_ipc(UpdateWeightsFromIPCRequest(zmq_handles={}))
    assert not success and ('received no tensors' if failure == 'empty' else 'handshake failed') in msg
    assert not target.aborted and not worker._bundled_update_pending
    assert worker._touched_models() == (False, False)
    assert draft._weights_materialized and draft._has_completed_initial_load
    _params(worker, [('actor.weight', torch.tensor([8.]))])
    assert draft.get_output_head().cached == 8 and not worker._bundled_update_pending


def test_in_place_target_abort_rejects_empty_finalize(worker):
    from lmdeploy.pytorch.models.patch import build_model_context

    from lmdeploy.pytorch.model_inputs import StepContextManager
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM
    from tests.pytorch.models.test_deepseek_v41_model import _build_ctx_for_config, _make_tiny_v41_config

    cfg = _make_tiny_v41_config()
    ctx = _build_ctx_for_config(cfg, enable_deterministic=True)
    with build_model_context(ctx):
        target = DeepseekV41ForCausalLM(cfg, StepContextManager(ctx), dtype=torch.bfloat16, device='cpu')
    target._has_completed_initial_load = target._weights_materialized = True
    worker.patched_model.model = target
    draft = worker.spec_agent.get_model()
    try:
        before = torch.full_like(target.embed.weight, 2)
        worker._load_updated_weight_bucket([('embed.weight', before)], 'test')
        assert target._wrote_weights_in_update and torch.equal(target.embed.weight, before)
        assert worker._touched_models() == (True, False)
        worker._abort_updated_models()
        assert not target._weights_materialized and not target._has_completed_initial_load
        assert not target._loaded_checkpoint_keys and not target._auto_quantized_scale_keys
        assert draft._weights_materialized
        with pytest.raises(RuntimeError, match='Missing'):
            target.process_weights_after_loading()
        with pytest.raises(RuntimeError, match='Missing'):
            _params(worker, [])
        assert not target._weights_materialized and draft._weights_materialized
    finally:
        target.on_release()


@pytest.mark.parametrize('role', ['target', 'draft'])
def test_touched_vote_limits_abort_to_affected_role(worker, monkeypatch, role):
    monkeypatch.setattr(worker, '_has_distributed_error_vote', lambda: True)
    worker.dist_config.world_size = 2
    worker.dist_ctx.cpu_group = object()
    peer_flags = (role == 'target', role == 'draft')

    def vote(votes, local, group):
        assert local == ((False, False, None, None), None)
        votes[1] = ((*peer_flags, None, None), 'injected rank failure')

    monkeypatch.setattr(torch.distributed, 'all_gather_object', vote)
    with pytest.raises(RuntimeError, match='rank 1: injected'):
        worker._finalize_updated_weights()
    assert worker.patched_model.model.aborted == peer_flags[0]
    assert worker.spec_agent.get_model()._weights_materialized != peer_flags[1]
    assert worker._bundled_update_pending


def test_draft_vote_excludes_proposerless_followers(worker, monkeypatch):
    monkeypatch.setattr(worker, '_has_distributed_error_vote', lambda: True)
    worker.dist_config.world_size = 2
    worker.dist_ctx.cpu_group = object()
    worker.spec_agent.get_model = lambda: None

    def vote(votes, local, group):
        assert local == ((False, None, None, None), None)
        votes[1] = ((False, True, None, None), None)

    monkeypatch.setattr(torch.distributed, 'all_gather_object', vote)
    assert worker._gather_first_rank_error(None) is None
    assert worker._voted_touched == (False, True)
    worker._abort_updated_models()
    assert not worker.patched_model.model.aborted and worker._bundled_update_pending


def test_live_actor_drain_then_invalidate_worker_state(worker):
    events = []
    worker.stream = SimpleNamespace(synchronize=lambda: events.append('compute'))
    worker._d2h_stream = SimpleNamespace(synchronize=lambda: events.append('d2h'))
    target = worker.patched_model.get_model()
    original = target.load_weights

    def load(weights):
        events.append('load')
        original(weights)

    target.load_weights = load
    old = worker.step_inputs = SimpleNamespace(_cached_sampling_inputs=object(), model_inputs=object())
    worker._decode_block_buffer = torch.ones(3, 4)
    worker._av_decode_slots_cpu = np.arange(4)
    worker._prev_chunk_output = object()
    _params(worker, [('actor.weight', torch.tensor([2.]))], finished=False)
    assert old is worker.step_inputs and events == ['compute', 'd2h', 'load']
    _params(worker, [('actor.weight', torch.tensor([3.]))])
    assert events == ['compute', 'd2h', 'load', 'load']
    assert old is not worker.step_inputs
    assert worker._av_decode_slots_cpu is worker._decode_block_buffer is worker._prev_chunk_output is None
    assert torch.all(worker.spec_agent.adaptive_verification._ring.lagged_gpu == 1)


@pytest.mark.parametrize('entry', ['params', 'distributed', 'ipc'])
def test_live_engine_drain_invalidates_real_prefix_and_state(entry):
    from lmdeploy.pytorch.engine.request import RequestType
    from tests.pytorch.engine.test_engine_sleep import _build_sleeping_test_engine

    from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
    from lmdeploy.pytorch.messages import SequenceMeta
    from lmdeploy.pytorch.paging.scheduler import Scheduler
    from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy

    async def check():
        engine, _ = _build_sleeping_test_engine(asyncio.get_running_loop())
        cache = CacheConfig(max_batches=4, block_size=16, num_cpu_blocks=0, num_gpu_blocks=16,
                            enable_prefix_caching=True, num_state_caches=13, prefix_cache_state_budget=8,
                            states_shapes=[((1,), torch.float32)])
        scheduler = engine.scheduler = Scheduler(SchedulerConfig(max_batches=4, max_session_len=128),
                                                 cache, seq_meta=SequenceMeta(16, strategy=ARSequenceStrategy()))
        scheduler.seq_meta.prefill_save_alignment = 16
        tokens = [1] * 32
        seq = scheduler.add_session(0).add_sequence(tokens)
        scheduler.block_manager.allocate(seq)
        scheduler.block_trie.allocate(seq)
        assert scheduler.state_checkpoints.reserve_save(seq) >= 0
        assert scheduler.state_checkpoints.publish_save(seq)
        scheduler.end_session(0)
        hit = scheduler.add_session(1).add_sequence(tokens + [2])
        scheduler.block_trie.match(hit)
        assert hit.num_history_ids == 32
        scheduler.end_session(1)
        clear = scheduler.decode_checkpoints.clear
        scheduler.decode_checkpoints.clear = Mock(wraps=clear)
        engine._loop_main = asyncio.current_task()
        engine.executor.get_weight_update_state = Mock(return_value=(False, 0, None))

        def write(request, *args):
            assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
            engine.events.append('commit' if request.finished else 'bucket')
            return True, 'ok'

        setattr(engine.executor, 'update_' + ('params' if entry == 'params' else 'weights_from_' + entry), write)
        for finished in ([True] if entry == 'ipc' else [False, True]):
            req = SimpleNamespace(finished=finished)
            if entry == 'params':
                await asyncio.to_thread(engine.update_params, req)
            elif entry == 'distributed':
                await engine.update_weights_from_distributed(req)
            else:
                await engine.update_weights_from_ipc(req)
            if not finished:
                scheduler.decode_checkpoints.clear.assert_not_called()
                assert engine.req_manager.is_request_blocked(RequestType.ADD_SESSION)
        assert engine.events == ['drain'] + ([] if entry == 'ipc' else ['bucket']) + [
            'commit', 'reset_engine_loop', 'resume']
        scheduler.decode_checkpoints.clear.assert_called_once()
        assert not engine.req_manager.is_request_blocked(RequestType.ADD_SESSION)
        cold = scheduler.add_session(2).add_sequence(tokens + [2])
        scheduler.block_trie.match(cold)
        assert cold.num_history_ids == 0 and not cold.prefix_cache.restore.is_selected
        scheduler.end_session(2)
        scheduler.shutdown()

    asyncio.run(check())


def test_cancelled_actor_waits_for_live_commit_and_invalidates_old_cache():
    import threading

    from lmdeploy.pytorch.engine.request import RequestType
    from tests.pytorch.engine.test_engine_sleep import _build_sleeping_test_engine

    async def check():
        engine, _ = _build_sleeping_test_engine(asyncio.get_running_loop())
        engine.scheduler.has_unfinished = Mock(side_effect=[True, False])
        engine.scheduler.num_running = lambda: 0
        engine.scheduler.reset_cache_after_worker_drain = Mock()
        entered, finished = threading.Event(), threading.Event()

        def commit(*args):
            entered.set()
            assert finished.wait(10)
            return True, 'ok'

        engine.executor.update_weights_from_ipc = Mock(return_value=(False, 'failed'))
        engine.executor.get_weight_update_state = Mock(return_value=(True, 0, None))
        assert not (await engine.update_weights_from_ipc(object()))[0]
        assert engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        engine.scheduler.reset_cache_after_worker_drain.assert_not_called()
        engine.executor.update_params = commit
        task = asyncio.create_task(engine.async_update_params(SimpleNamespace(finished=True)))
        assert await asyncio.to_thread(entered.wait, 10)
        task.cancel()
        await asyncio.sleep(0)
        assert engine._get_weights_update_lock().locked()
        finished.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert engine.events.count('drain') == engine.events.count('resume') == 1
        engine.scheduler.reset_cache_after_worker_drain.assert_called_once()
        assert not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)

    asyncio.run(check())


def test_shared_weight_policy_delegates_to_spec_agent(worker, monkeypatch):
    import inspect

    source = inspect.getsource(agent_module).lower()
    assert all(tag not in source for tag in ('dspark', 'deepseek_v41', 'is_v41_mtp_frozen'))
    spec = worker.spec_agent
    assert spec.shares_target_weights
    for value in ('0', '1'):
        monkeypatch.setenv('LMDEPLOY_V41_MTP_FROZEN', value)
        assert spec.allows_frozen_weight_skip() == (value == '1')
    spec.specdecode_config = None
    assert not spec.shares_target_weights and not spec.allows_frozen_weight_skip()
    assert not spec.on_level2_sleep_prepare()


@pytest.fixture
def fp8_draft():
    from lmdeploy.pytorch.models.patch import BuildModelContext, build_model_context

    from lmdeploy.pytorch.config import QuantizationConfig
    from lmdeploy.pytorch.model_inputs import SpecModelBuildContext, StepContextManager
    from lmdeploy.pytorch.models.deepseek_v41.dspark import DeepseekV41DSparkModel, prepare_v41_dspark_hf_config
    from tests.pytorch.model.test_deepseek_v41_dspark import _make_tiny_v41_bundled_hf_config

    cfg = prepare_v41_dspark_hf_config(_make_tiny_v41_bundled_hf_config(dspark_n_routed_experts=4, quantized=True))
    ctx = BuildModelContext(enable_deterministic=True, quant_config=QuantizationConfig.from_config(cfg),
                            spec_model_ctx=SpecModelBuildContext(target_aux_hidden_state_layers=(5, 6, 7),
                                                                  speculative_mask_token_id=254))
    with build_model_context(ctx):
        draft = DeepseekV41DSparkModel(cfg, StepContextManager(ctx), dtype=torch.bfloat16, device='cpu')
    draft._weights_materialized = draft._has_completed_initial_load = True
    draft.main_proj.weight_scale_inv.data.fill_(12.)
    draft.begin_weight_update()
    return draft


@pytest.mark.parametrize('projection,shape', [
    ('mtp.0.main_proj', (256, 768)), ('mtp.0.attn.wq_a', (64, 256)),
    ('mtp.1.attn.wkv', (512, 256)), ('mtp.2.attn.wq_b', (4096, 64)),
    ('mtp.1.attn.wo_b', (256, 256)), ('mtp.0.ffn.shared_experts.w1', (128, 256)),
    ('mtp.1.ffn.shared_experts.w2', (256, 128)), ('mtp.2.ffn.shared_experts.w3', (128, 256)),
])
@pytest.mark.parametrize('missing', ['weight', 'scale'])
def test_fp8_rejects_half_pairs(fp8_draft, projection, shape, missing):
    draft = fp8_draft
    if missing == 'scale':
        draft.load_weights([(projection + '.weight', torch.ones(shape, dtype=torch.float8_e4m3fn))])
        assert torch.all(draft.main_proj.weight_scale_inv == 12.)
    else:
        scale = torch.ones(shape[0] // 32, shape[1] // 32)
        draft.load_weights([(projection + '.scale', scale)])
    with pytest.raises(RuntimeError, match='Unpaired DSpark FP8') as exc:
        draft.process_weights_after_loading()
    assert projection in str(exc.value)
    assert not draft._online_fp8_weight_keys and not draft._online_fp8_scale_keys
    assert not draft._weights_materialized and not draft._has_completed_initial_load


def test_fp8_pairs_across_buckets_and_dual_wkv(fp8_draft):
    draft = fp8_draft
    draft.load_weights([('mtp.0.main_proj.weight', torch.ones_like(draft.main_proj.weight)),
                        ('mtp.1.attn.wkv.scale', torch.full((16, 8), 2.))])
    draft.begin_weight_update()
    draft.load_weights([('mtp.0.main_proj.scale', torch.full((8, 24), 3.)),
                        ('mtp.1.attn.wkv.weight', torch.full((512, 256), 4., dtype=torch.float8_e4m3fn))])
    draft.process_weights_after_loading()
    assert draft._weights_materialized and not draft._online_fp8_weight_keys and not draft._online_fp8_scale_keys
    assert torch.all(draft.main_proj.weight_scale_inv == 3.)
    for proj, start in [(draft.context_wkv_proj, 512), (draft.layers[1].attn.wq_a_wkv, 64)]:
        assert torch.all(proj.weight[start:start + 512].float() == 4.)
        assert torch.all(proj.weight_scale_inv[start // 32:start // 32 + 16] == 2.)


def test_bf16_projection_generates_own_scale(fp8_draft):
    draft = fp8_draft
    draft.load_weights([('mtp.0.main_proj.weight', torch.ones(256, 768, dtype=torch.bfloat16))])
    draft.process_weights_after_loading()
    assert draft._weights_materialized and torch.all(draft.main_proj.weight_scale_inv != 12.)


@pytest.mark.parametrize('name,enabled', [('mtp.2.confidence_head.typo', True),
                                          ('mtp.2.confidence_head.proj.weight', False),
                                          ('mtp.0.confidence_head.proj.weight', True)])
def test_unknown_confidence_keys_abort(fp8_draft, name, enabled):
    if not enabled:
        fp8_draft.confidence_head = None
    with pytest.raises(ValueError, match='confidence head'):
        fp8_draft.load_weights([(name, torch.ones(1))])
    assert fp8_draft._weights_materialized and fp8_draft._has_completed_initial_load
    assert not fp8_draft._in_online_weight_update and not fp8_draft._loaded_checkpoint_keys


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA required'))])
def test_token_zero_survives_padding_collision(device):
    from lmdeploy.pytorch.messages import SamplingParam
    from lmdeploy.pytorch.strategies.ar.sampling import ARSamplingStrategy

    ids = torch.tensor([[0, -1]], device=device)
    logits = torch.tensor([[10., 1., 2.]], device=device)
    assert _process_bad_words_(logits.clone(), ids, ids >= 0)[0, 0].isneginf()
    for use_stop in (False, True):
        rows = []
        for i, words in enumerate(([0], [1, 2])):
            param = SamplingParam(stop_words=words if use_stop else [], bad_words=[] if use_stop else words,
                                  min_new_tokens=2 if use_stop else 0)
            rows.append(SimpleNamespace(seq_id=i, session=SimpleNamespace(session_id=i), sampling_param=param,
                                        num_valid_ids=5, num_new_tokens=0))
        policy = ARSamplingStrategy(0).make_sampling_inputs(rows).to_device(device)
        processor = FusedLogitsProcessor(policy)
        with forbid_cuda_sync():
            scores, _ = asyncio.run(processor(logits.repeat(2, 1)))
        assert scores[0, 0].isneginf() and scores[1, 0] == 10
        if use_stop:
            policy.num_ignore_eos.zero_()
            scores, _ = asyncio.run(processor(logits.repeat(2, 1)))
            assert scores[0, 0] == 10


@pytest.mark.parametrize('op', ['scalar', 'copy'])
def test_direct_aten_disallowed(op):
    t = torch.tensor([7])
    fn = (torch.ops.aten._local_scalar_dense.default if op == 'scalar'
          else lambda x: torch.ops.aten._to_copy.default(x, device=torch.device('cpu')))
    with forbid_cuda_sync(guard_all_tensors=True):
        with pytest.raises(RuntimeError, match='Forbidden CUDA host synchronization'):
            fn(t)
    assert int(fn(t)) == 7

# Gate-2 v2. Preserve the producer's exact history across stale scheduler snapshots.
def _policy_row(seq_id, generated=(), penalty=2., n=0):
    from lmdeploy.pytorch.messages import SamplingParam
    param = SamplingParam(repetition_penalty=penalty, repetition_ngram_size=n,
                          repetition_ngram_threshold=2 if n else 0, top_k=0)
    return SimpleNamespace(seq_id=seq_id, session=SimpleNamespace(session_id=seq_id), sampling_param=param,
                           num_valid_ids=4 + len(generated), num_new_tokens=len(generated),
                           generated_ids=np.asarray(generated, dtype=np.int64))


@pytest.mark.parametrize('spec', [False, True])
def test_worker_prefetch_repetition_probability(spec):
    from lmdeploy.pytorch.strategies.ar_spec.sampling import ARSpecSamplingStrategy

    from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
    from lmdeploy.pytorch.model_inputs import ModelInputsDelta
    from lmdeploy.pytorch.strategies.ar.sampling import ARSamplingStrategy
    from lmdeploy.pytorch.strategies.ar.step_inputs import ARStepInputs
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraOutputs
    from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs

    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    strategy = maker.sampling_strategy = ARSpecSamplingStrategy(0, 2) if spec else ARSamplingStrategy(0)
    agent = BaseModelAgent.__new__(BaseModelAgent)
    step = agent.step_inputs = ARSpecStepInputs(_num_spec_tokens=2) if spec else ARStepInputs()
    seq = _policy_row(0)
    prefill = strategy.make_sampling_inputs([seq]).to_device('cpu')
    # Prefetched before consuming the prefill response on the host.
    prefetched = maker._make_decode_sampling_inputs([seq]).to_device('cpu')
    assert not prefetched.reuse_static and prefetched.generated_ids_cpu.shape == (1, 0)
    assert not maker._make_decode_sampling_inputs([seq]).reuse_static
    before, _ = asyncio.run(FusedLogitsProcessor(prefetched)(torch.tensor([[2., 1.]])))
    assert before.softmax(-1)[0, 0].item() == pytest.approx(.7310586)
    drafts = torch.tensor([[1, 1]])
    extra = ARSpecExtraInputs(output_draft_token_ids=drafts) if spec else None
    out = ARSpecExtraOutputs(draft_token_ids=drafts) if spec else None
    delta = ModelInputsDelta(None, None, None, 3 if spec else 1, 7, 7, is_identity=True, batch_size=1)
    with forbid_cuda_sync(guard_all_tensors=True):
        step.merge_prefill(_model_inputs([4], False), extra, None, prefill.get_delta(), torch.tensor([0]), None, out)
        *_, current = agent._get_inputs_from_delta(delta, prefetched)
        scores, _ = asyncio.run(FusedLogitsProcessor(current)(torch.tensor([[2., 1.]])))
    assert current.generated_ids.tolist() == [[0]] and current.generated_ids_cpu is None
    assert scores.softmax(-1)[0, 0].item() == .5
    plain = strategy.make_sampling_inputs([_policy_row(1, penalty=1.)]).to_device('cpu')
    assert plain.get_delta().generated_ids is None
    plain.update_delta(step.sampling_delta)
    assert plain.get_delta().generated_ids is None


def test_committed_history_merge_import_stop_reindex_and_ngram():
    from lmdeploy.pytorch.strategies.ar_spec.sampling import ARSpecSamplingStrategy

    from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta, _process_repetition_penalty_, ngram
    from lmdeploy.pytorch.model_inputs import ModelInputsDelta
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraOutputs
    from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs
    strategy = ARSpecSamplingStrategy(99, 2)
    step = ARSpecStepInputs(_num_spec_tokens=2)

    def add(seq, imported):
        ids = torch.tensor([[4, 5]])
        batch = strategy.make_sampling_inputs([seq]).to_device('cpu')
        extra = ARSpecExtraInputs(output_draft_token_ids=ids, num_rejected_tokens=torch.tensor([0]),
                                  output_token_ids=torch.tensor([[2, 3, 6]]), stop_pos=torch.tensor([1]))
        step.merge_prefill(_model_inputs([3], imported), extra, ARSpecStoppingCriteria(torch.tensor([15])),
                           batch.get_delta(), torch.tensor([1]), None, ARSpecExtraOutputs(ids))

    add(_policy_row(0, penalty=1., n=2), False)
    add(_policy_row(1, (0, 1)), True)
    assert step.sampling_delta.generated_ids.tolist() == [[1, -1, -1, -1, -1], [0, 1, 2, 3, -1]]
    with forbid_cuda_sync(guard_all_tensors=True):
        step.reindex(ModelInputsDelta(torch.tensor([1, 0]), None, None, 3, 10, 20))
        extra = step.extra_inputs
        extra.output_token_ids = torch.tensor([[4, 9, 8], [2, 1, 2]])
        extra.num_rejected_tokens = torch.tensor([2, 0])
        extra.stop_pos = torch.tensor([-1, -1])
        step.step_decode(step.model_inputs, extra, step.stopping_criteria, step.sampling_delta,
                         torch.tensor([4, 2]), None, None)
        ids = step.sampling_delta.generated_ids
        _, hit = ngram(ids, None, torch.tensor([2, 2]), 2, 4)
        extra.stop_pos = torch.tensor([0, 1])
        step.step_decode(step.model_inputs, extra, step.stopping_criteria, step.sampling_delta,
                         torch.tensor([4, 2]), None, None)
        last = step.sampling_delta.generated_ids
    assert ids.tolist() == [[0, 1, 2, 3, -1, 4, -1, -1], [1, -1, -1, -1, -1, 2, 1, 2]]
    assert last[:, -3:].tolist() == [[4, -1, -1], [2, 1, -1]]
    assert hit.tolist() == [False, True]
    padded = torch.tensor([[-1, -1, -1], [0, -1, 0], [1, 1, -1]])
    scores = _process_repetition_penalty_(torch.tensor([[2., -2.]] * 3), padded, torch.tensor([2.] * 3))
    assert scores.tolist() == [[2., -2.], [1., -2.], [2., -4.]]
    assert ngram(padded, torch.tensor([1, 1, 3]), torch.tensor([1, 2, 1]), 3, 10)[1].tolist() == [False, True, False]
    assert not ngram(padded[:, :0], None, torch.ones(3), 1, 4)[1].any()
    policy = SamplingInputs(generated_ids=padded)
    policy.update_delta(SamplingInputsDelta())
    assert policy.generated_ids is padded


def test_packed_empty_generated_history_includes_draft_prefix():
    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import expand_spec_sampling_inputs
    from lmdeploy.pytorch.spec_decode.spec_agent import _expand_sampling_inputs
    av = DSparkAdaptiveVerification(2, max_slots=2, device='cpu')
    policy = SamplingInputs(batch_size=2, max_num_logprobs=-1, generated_ids=torch.empty(2, 0, dtype=torch.long),
                            repetition_penalty=torch.full((2,), 2.))
    drafts = torch.tensor([[0, 1], [1, 0]])
    with forbid_cuda_sync(guard_all_tensors=True):
        layout = av.build_layout(torch.arange(2), torch.tensor([2, 2]), 2, exact_total_tokens=4,
                                 confidence_probs=torch.tensor([[.99, .99], [.01, .01]]))
        packed = expand_sampling_inputs_packed(policy, layout, draft_token_ids=drafts)
        rect = expand_spec_sampling_inputs(policy, 3, None, drafts, _expand_sampling_inputs)
        scores, _ = asyncio.run(FusedLogitsProcessor(packed)(torch.tensor([[2., 1.]] * 4)))
    assert packed.generated_ids.tolist() == [[-1, -1], [-1, 0], [0, 1], [-1, -1]]
    assert torch.equal(rect.generated_ids[:4], packed.generated_ids)
    assert scores.tolist() == [[2., 1.], [1., 1.], [1., .5], [2., 1.]]


def test_blocking_aten_copy_guard_preserves_async_and_local_copies():
    src = torch.tensor([42])
    dst = torch.empty_like(src)
    with forbid_cuda_sync(guard_all_tensors=True, guarded_cpu_sources=(src,)):
        with pytest.raises(RuntimeError, match='Forbidden CUDA host synchronization'):
            torch.ops.aten.copy_.default(dst, src, False)
        with pytest.raises(RuntimeError, match='Forbidden CUDA host synchronization'):
            dst.copy_(src.view(-1))
        torch.ops.aten.copy_.default(dst, src, True)
        torch.ops.aten.copy_.default(dst, dst.clone(), False)
    assert dst.tolist() == [42]


@pytest.mark.parametrize('entry', ['update_params', 'update_weights_from_distributed', 'update_weights_from_ipc'])
@pytest.mark.parametrize('guard', ['store', 'dp'])
def test_reject_unsafe_live_update_before_admission_or_vote(worker, monkeypatch, entry, guard):
    from lmdeploy.pytorch.engine.request import RequestType
    from tests.pytorch.engine.test_engine_sleep import _build_sleeping_test_engine

    async def check():
        engine, _ = _build_sleeping_test_engine(asyncio.get_running_loop())
        engine.cache_config, engine.dist_config = worker.cache_config, worker.dist_config
        if guard == 'store':
            worker.cache_config.kv_transfer_config = SimpleNamespace(
                kv_connector='MooncakeStoreConnector', kv_connector_extra_config={'rl_weight_versioning': False})
            engine.scheduler.has_kv_connector = lambda: True
            message = 'require rl_weight_versioning=True'
        else:
            worker.dist_config.dp = 8
            message = 'dp > 1 require sleep'
        rpc = Mock()
        setattr(engine.executor, entry, rpc)
        vote = Mock(side_effect=AssertionError('must not enter cpu_group'))
        monkeypatch.setattr(torch.distributed, 'all_gather_object', vote)
        request = SimpleNamespace(finished=True)
        with pytest.raises(RuntimeError, match=message):
            if entry == 'update_params':
                await engine.async_update_params(request)
            else:
                await getattr(engine, entry)(request)
        if entry == 'update_weights_from_distributed' and guard == 'store':
            receive = Mock()
            monkeypatch.setattr(torch.distributed, 'broadcast', receive)
            ok, reason = worker.update_weights_from_distributed(_wire_request(['actor.weight']))
            assert not ok and message in reason
            receive.return_value.wait.assert_called_once()
        else:
            with pytest.raises(RuntimeError, match=message):
                getattr(worker, entry)(request)
        assert not worker.has_dirty_weight_update()
        assert not engine.events and not engine.req_manager.is_request_blocked(RequestType.ADD_MESSAGE)
        rpc.assert_not_called()
        vote.assert_not_called()

    asyncio.run(check())


def test_sleep_allows_dp_with_versioned_store(worker):
    worker.dist_config.dp = 8
    worker.cache_config.kv_transfer_config = SimpleNamespace(
        kv_connector='MooncakeStoreConnector',
        kv_connector_extra_config={'rl_weight_versioning': True, 'weight_version': 'old'})
    worker.state.is_sleeping = True
    _params(worker, [('actor.weight', torch.tensor([6.]))])
    assert worker.spec_agent.get_model().get_output_head().cached == 6
    assert worker.cache_config.kv_transfer_config.kv_connector_extra_config['weight_version'] != 'old'
    assert not worker.has_dirty_weight_update()


@pytest.mark.parametrize('entry', ['actor', 'distributed', 'ipc', 'explicit_reject'])
def test_zero_write_failure_keeps_admission_and_cache(worker, monkeypatch, entry):
    from lmdeploy.pytorch.engine.request import RequestType
    from tests.pytorch.engine.test_engine_sleep import _build_sleeping_test_engine

    async def check():
        engine, _ = _build_sleeping_test_engine(asyncio.get_running_loop())
        engine.scheduler.has_unfinished = lambda: False
        engine.scheduler.num_running = lambda: 0
        engine.scheduler.reset_cache_after_worker_drain = Mock()
        engine.executor.get_weight_update_state = worker.get_weight_update_state
        request = SimpleNamespace(finished=True, serialized_named_tensors='invalid', load_format=None,
                                  group_name='missing', weight_version=None)
        if entry == 'actor':
            engine.executor.update_params = worker.update_params
            with pytest.raises(Exception, match='[Pp]adding|[Pp]ickle|[Ii]nvalid|truncated'):
                await engine.async_update_params(request)
        elif entry == 'distributed':
            engine.executor.update_weights_from_distributed = worker.update_weights_from_distributed
            assert not (await engine.update_weights_from_distributed(request))[0]
        else:
            handshake = Mock(side_effect=RuntimeError('pre-write handshake'))
            monkeypatch.setattr(worker, '_receive_checkpoint_weights', handshake)
            engine.executor.update_weights_from_ipc = worker.update_weights_from_ipc
            reason = 'rejected by frontend' if entry == 'explicit_reject' else None
            assert not (await engine.update_weights_from_ipc(request, reason))[0]
            handshake.assert_called_once()
            assert handshake.call_args.args[1] == reason
        assert not worker.has_dirty_weight_update()
        assert not engine.req_manager.is_request_blocked(RequestType.ADD_SESSION)
        assert engine.events == ([] if entry == 'explicit_reject' else ['drain', 'resume'])
        engine.scheduler.reset_cache_after_worker_drain.assert_not_called()

    asyncio.run(check())


def _wire_request(names, *, group='test', finished=True, dtypes=None, shapes=None):
    return SimpleNamespace(group_name=group, names=names, finished=finished, weight_version=None,
                           load_format=None, dtypes=['float32'] * len(names) if dtypes is None else dtypes,
                           shapes=[[1]] * len(names) if shapes is None else shapes)


@pytest.mark.parametrize('invalid', ['dtypes', 'shapes', 'group', 'dtype', 'oom', 'broadcast'])
def test_distributed_failure_votes_before_writes(worker, monkeypatch, invalid):
    request = _wire_request(['actor.weight'])
    if invalid in ('dtypes', 'shapes'):
        setattr(request, invalid, [])
    if invalid == 'group':
        request.group_name = 'missing'
    if invalid == 'dtype':
        request.dtypes = ['unknown_dtype']
    if invalid == 'oom':
        monkeypatch.setattr(torch, 'empty', Mock(side_effect=MemoryError('receive OOM')))
    broadcast = Mock(side_effect=RuntimeError('transfer failed'))
    monkeypatch.setattr(torch.distributed, 'broadcast', broadcast)
    worker.dist_config.world_size = 2
    worker.dist_ctx.cpu_group = object()
    monkeypatch.setattr(worker, '_has_distributed_error_vote', lambda: True)
    vote = Mock()
    monkeypatch.setattr(torch.distributed, 'all_gather_object', vote)
    ok, message = worker.update_weights_from_distributed(request)
    assert not ok and not worker.has_dirty_weight_update()
    assert worker._active_weight_tx_source is None and not worker.patched_model.model.aborted
    assert vote.call_count == (2 if invalid == 'broadcast' else 1)
    assert broadcast.call_count == int(invalid == 'broadcast')
    if invalid in ('dtypes', 'shapes'):
        assert 'equal lengths' in message


@pytest.mark.parametrize('other', ['other_group', 'actor', 'ipc'])
def test_unfinished_weight_source_cannot_switch(worker, monkeypatch, other):
    from tests.pytorch.spec_decode.test_v41_dspark_rl_exactness_and_update import _distributed

    worker._model_update_group['B'] = object()
    assert _distributed(worker, [('actor.weight', torch.tensor([3.]))], monkeypatch, finished=False)[0]
    assert worker._active_weight_tx_source == ('distributed', 'test', (0, id(worker._model_update_group['test'])))
    if other == 'actor':
        with pytest.raises(RuntimeError, match='Unfinished weight transaction'):
            _params(worker, [('actor.weight', torch.tensor([7.]))])
    else:
        if other == 'ipc':
            ok, message = _ipc(worker, [[('actor.weight', torch.tensor([7.]))]], monkeypatch)
        else:
            receive = Mock()
            monkeypatch.setattr(torch.distributed, 'broadcast', receive)
            ok, message = worker.update_weights_from_distributed(_wire_request(['actor.weight'], group='B'))
            receive.return_value.wait.assert_called_once()
        assert not ok and 'Unfinished weight transaction' in message
    assert worker.has_dirty_weight_update() and worker.patched_model.model.aborted
    assert worker._active_weight_tx_source is None
    # Another empty handshake cannot erase a previous dirty abort.
    assert not _ipc(worker, [], monkeypatch)[0] and worker.has_dirty_weight_update()
    with pytest.raises(RuntimeError, match='Missing target reload'):
        _params(worker, [])
    assert worker.has_dirty_weight_update()
    _params(worker, [('actor.weight', torch.tensor([8.]))])
    assert not worker.has_dirty_weight_update() and worker._active_weight_tx_source is None


def _two_rank_manifest_and_setup_failure(rank, rendezvous):
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist

    dist.init_process_group('gloo', init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=25))
    try:
        assert not _checkpoint_without_rollback(rank, 2, True, False, 6)
        assert _checkpoint_without_rollback(rank, 2, True, True, 6)
        assert _checkpoint_without_rollback(rank, 2, False, False, 2)
        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.all_context = nullcontext
        agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        agent.dist_config = SimpleNamespace(world_size=2, dp=1)
        agent.dist_ctx = SimpleNamespace(rank=rank, cpu_group=dist.group.WORLD, tp_group=SimpleNamespace(rank=rank))
        agent._model_update_group = {'test': object()}
        agent._update_params_ipc_event = None
        agent.state = SimpleNamespace(is_sleeping=False)
        draft = SimpleNamespace(load_weights=Mock(), abort_weight_update=Mock())
        target = SimpleNamespace(abort_weight_update=Mock())
        agent.patched_model = SimpleNamespace(get_model=lambda: target)
        agent.spec_agent = SimpleNamespace(shares_target_weights=True, get_model=lambda: draft,
                                           split_updated_weights=lambda weights: ([], weights))
        agent._finalize_updated_modules = Mock()
        agent._refresh_updated_graphs = Mock()
        with patch.object(torch.cuda, 'current_device', return_value='cpu'), patch.object(dist, 'broadcast') as send:
            for failure in ('missing', 'mismatch'):
                request = _wire_request(['actor.weight'])
                if rank == 1:
                    if failure == 'missing':
                        request.shapes = []
                    else:
                        request.shapes = [[2]]
                ok, message = agent.update_weights_from_distributed(request)
                assert not ok and ('rank 1' if failure == 'missing' else 'disagree') in message
                assert not agent.has_dirty_weight_update()
            send.assert_not_called()
        with patch.object(torch.cuda, 'empty_cache'):
            with pytest.raises(RuntimeError, match='draft weight manifest'):
                _params(agent, [(f'mtp.{rank}.main_norm.weight', torch.ones(1))])
            assert agent.has_dirty_weight_update() and agent._active_weight_tx_source is None
            draft.abort_weight_update.assert_called_once()
            target.abort_weight_update.assert_not_called()
            agent._refresh_updated_graphs.assert_not_called()
            _params(agent, [('mtp.0.main_norm.weight', torch.ones(1))])
            assert not agent.has_dirty_weight_update()
            agent._refresh_updated_graphs.assert_called_once()

            # Distinct EP keys are valid only for corresponding local shards.
            from lmdeploy.pytorch.models.deepseek_v41.dspark import DeepseekV41DSparkModel
            experts = SimpleNamespace(ep_size=2, expert_offset=rank * 2, gate_up=SimpleNamespace(num_local_experts=2))
            draft.layers = [SimpleNamespace(ffn=SimpleNamespace(experts=experts))]
            draft.local_weight_update_key = lambda key: DeepseekV41DSparkModel.local_weight_update_key(draft, key)
            local_key = f'mtp.0.ffn.experts.{2 * rank}.w1.weight'
            _params(agent, [(local_key, torch.ones(1))])
            assert agent._refresh_updated_graphs.call_count == 2
            foreign = f'mtp.0.ffn.experts.{2 * (1 - rank)}.w1.weight'
            with pytest.raises(RuntimeError, match='draft weight manifest'):
                _params(agent, [(foreign, torch.ones(1))])
            assert agent._refresh_updated_graphs.call_count == 2
    finally:
        dist.destroy_process_group()


def test_two_rank_manifest_and_setup_failure(tmp_path):
    if not torch.distributed.is_gloo_available():
        pytest.skip('requires Gloo')
    torch.multiprocessing.spawn(_two_rank_manifest_and_setup_failure,
                                args=((tmp_path / 'manifest').as_uri(),), nprocs=2)


@pytest.mark.parametrize('projection', ['main_proj', 'attn.wq_a', 'attn.wq_b', 'attn.wkv', 'attn.wo_a', 'attn.wo_b',
                                        'ffn.shared_experts.w1', 'ffn.shared_experts.w2', 'ffn.shared_experts.w3'])
def test_internal_fp8_alias_rejected_before_any_scale_write(fp8_draft, projection):
    name = f'mtp.0.{projection}.weight_scale_inv'
    scale = fp8_draft.main_proj.weight_scale_inv
    with pytest.raises(ValueError, match=r'use \.scale, not \.weight_scale_inv'):
        fp8_draft.load_weights([(name, torch.ones_like(scale))])
    assert torch.all(scale == 12) and fp8_draft._weights_materialized and fp8_draft._has_completed_initial_load
    assert not fp8_draft._in_online_weight_update and not fp8_draft._loaded_checkpoint_keys


@pytest.mark.parametrize('first', [torch.bfloat16, torch.float8_e4m3fn])
def test_projection_duplicate_native_dense_mix_aborts(fp8_draft, first):
    second = torch.bfloat16 if first == torch.float8_e4m3fn else torch.float8_e4m3fn
    name = 'mtp.0.main_proj.weight'
    fp8_draft.load_weights([(name, torch.ones(256, 768, dtype=first))])
    with pytest.raises(ValueError, match='Duplicate DSpark projection'):
        fp8_draft.load_weights([(name, torch.ones(256, 768, dtype=second))])
    assert not fp8_draft._weights_materialized


def test_weight_and_scale_cannot_cross_group(worker, monkeypatch, fp8_draft):
    from tests.pytorch.spec_decode.test_v41_dspark_rl_exactness_and_update import _distributed
    worker.spec_agent.proposer.model.model = fp8_draft
    worker._model_update_group['B'] = object()
    w = ('mtp.0.main_proj.weight', torch.ones_like(fp8_draft.main_proj.weight))
    assert _distributed(worker, [w], monkeypatch, finished=False)[0]
    assert fp8_draft._online_fp8_weight_keys == {'mtp.0.main_proj'}
    req = _wire_request(['mtp.0.main_proj.scale'], group='B', shapes=[[8, 24]])
    receive = Mock()
    monkeypatch.setattr(torch.distributed, 'broadcast', receive)
    ok, reason = worker.update_weights_from_distributed(req)
    receive.return_value.wait.assert_called_once()
    assert not ok and 'Unfinished weight transaction' in reason
    assert not fp8_draft._weights_materialized and not fp8_draft._online_fp8_weight_keys
    assert torch.all(fp8_draft.main_proj.weight_scale_inv == 12)


@pytest.mark.parametrize('failure', ['weight_only', 'scale_only', 'post_finalize', 'mid_stream', 'frozen'])
def test_engram_abort_requires_complete_external_reload(monkeypatch, failure):
    from lmdeploy.pytorch.models.patch import build_model_context

    from lmdeploy.pytorch.model_inputs import StepContextManager
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM
    from tests.pytorch.models.test_deepseek_v41_model import _build_ctx_for_config, _make_engram_v41_config

    monkeypatch.setenv('LMDEPLOY_ENGRAM_PLACEMENT', 'cpu')
    monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '0')
    cfg = _make_engram_v41_config(engram_layer_ids=[1])
    ctx = _build_ctx_for_config(cfg, enable_deterministic=True)
    with build_model_context(ctx):
        model = DeepseekV41ForCausalLM(cfg, StepContextManager(ctx), dtype=torch.bfloat16, device='cpu')
    model.engram_hasher = SimpleNamespace()
    model._has_completed_initial_load = model._weights_materialized = True
    table = model.layers[1].engram
    store = table.store
    weight, scale = table.embed_tensor_names(1)
    w = torch.full((store.num_embeddings, store.head_dim), 7, dtype=torch.uint8)
    s = torch.full((store.num_embeddings, store.head_dim // store.block_size), 11, dtype=torch.uint8)
    try:
        table.load_online_embed_tensor(weight, w)
        table.load_online_embed_tensor(scale, s)
        model.validate_external_weights_ready()
        model.begin_weight_update()
        if failure == 'frozen':
            monkeypatch.setenv('LMDEPLOY_V41_ENGRAM_FROZEN', '1')
            with pytest.raises(RuntimeError, match='frozen'):
                model.load_weights([(weight, w + 1)])
            model.abort_weight_update()
            model.validate_external_weights_ready()
            assert store.is_loaded and torch.equal(store.weight, w)
            return
        model.load_weights([(scale, s + 1)] if failure == 'scale_only' else [(weight, w + 1)])
        assert model._online_engram_touched_layers == {1}
        if failure == 'post_finalize':
            model.load_weights([(scale, s + 1)])
            model.process_weights_after_loading()
            assert store.is_loaded
            model.abort_weight_update()  # A peer rejected after local finalize.
        elif failure == 'mid_stream':
            model.abort_weight_update()
        else:
            with pytest.raises(RuntimeError, match='Unpaired online Engram'):
                model.process_weights_after_loading()
        assert not model._weights_materialized and not model._has_completed_initial_load
        assert not store.is_loaded and not model._online_engram_touched_layers
        assert not {weight, scale}.intersection(model._loaded_external_keys)
        with pytest.raises(RuntimeError, match='not loaded'):
            model.validate_external_weights_ready()
        model.begin_weight_update()
        model.load_weights([(weight, w + 2)])
        with pytest.raises(RuntimeError, match='not loaded'):
            model.validate_external_weights_ready()
        model.load_weights([(scale, s + 2)])
        model.validate_external_weights_ready()
        assert torch.equal(store.weight, w + 2) and torch.equal(store.scale, s + 2)
        # Restoring external tables does not waive the independent Pass-1 manifest.
        with pytest.raises(RuntimeError, match='Missing'):
            model.process_weights_after_loading()
    finally:
        model.on_release()


def _checkpoint_without_rollback(rank, tp, leader_commit, follower_commit, q):
    from unittest.mock import patch

    from lmdeploy.pytorch.engine.model_agent.agent import BatchedOutputs
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.need_output = rank == 0
    agent.cache_config = SimpleNamespace(prefix_cache_token_lookahead=1)
    masks = []
    agent.state_cache_engine = SimpleNamespace(copy_decode_slots=lambda plan, mask: masks.append(mask))
    dist_ctx = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=tp),
                               attn_tp_group=SimpleNamespace(gpu_group=torch.distributed.group.WORLD))
    backend = SimpleNamespace(get_decode_save_mask=lambda *a, **kw: torch.ones(1, dtype=torch.bool))
    inputs = _model_inputs([q])
    inputs.history_lengths.fill_(126)
    cache = SimpleNamespace(decode_save_plan=torch.tensor([[0], [128], [0], [1]]))
    output = BatchedOutputs(torch.tensor([[127, 128, -1, -1, -1, -1]]), torch.tensor([True]),
                            stop_pos=torch.tensor([1]), target_state_committed=leader_commit)
    with (patch.object(agent_module, 'get_backend', lambda: SimpleNamespace(get_cache_backend=lambda: backend)),
          patch.object(agent_module, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: dist_ctx))):
        agent._save_decode_checkpoints(cache, inputs, output if agent.need_output else None,
                                       ARSpecExtraInputs(target_state_committed=follower_commit))
    return masks[0].item()


def test_checkpoint_rejected_suffix_without_rollback():
    assert not _checkpoint_without_rollback(0, 1, False, False, 6)
    assert _checkpoint_without_rollback(0, 1, False, False, 2)
    assert _checkpoint_without_rollback(0, 1, True, False, 6)

def test_ngram_matches_compacted_integer_reference():
    from lmdeploy.pytorch.engine.logits_process import ngram
    rng = np.random.default_rng(81)
    for width in (1, 3, 16, 64):
        ids = rng.integers(-2, 4, size=(256, 64))
        sizes = rng.integers(0, 7, size=256)
        thresholds = rng.integers(0, 5, size=256)
        expected = []
        for row, size, minimum in zip(ids, sizes, thresholds, strict=True):
            compact = row[row >= 0][-width:].tolist()
            count = sum(compact[j:j + size] == compact[-size:] for j in range(len(compact) - size + 1))
            expected.append(size > 0 and minimum > 0 and count >= minimum)
        with forbid_cuda_sync(guard_all_tensors=True):
            _, actual = ngram(torch.from_numpy(ids), torch.from_numpy(sizes), torch.from_numpy(thresholds), 6, width)
        assert actual.tolist() == expected


def test_swa_commit_survives_packed_block_proposal_and_step():
    """Rollback, draft materialization and the next verify share one stop
    decision."""
    from lmdeploy.pytorch.consts import V41_WINDOW_KV_CACHE_NAME
    from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
    from lmdeploy.pytorch.spec_decode.proposers.base import ProposalContext
    from lmdeploy.pytorch.spec_decode.proposers.dspark import DSpark
    from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs

    inputs = _model_inputs([4, 1, 2])
    inputs.history_lengths.fill_(127)
    inputs.state_offsets = torch.tensor([1, 2, -1])
    extra = ARSpecExtraInputs(
        next_token_ids=torch.tensor([12, 20, 31]),
        output_token_ids=torch.tensor([[10, 11, 12, -1, -1, -1], [20, -1, -1, -1, -1, -1],
                                       [30, 31, -1, -1, -1, -1]]),
        num_rejected_tokens=torch.tensor([3, 5, 4]), stop_pos=torch.tensor([1, -1, -1]))
    commit, hot = Mock(return_value=True), Mock()
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.spec_agent = SimpleNamespace(num_spec_tokens=5, is_enabled=lambda: True)
    agent.cache_config = SimpleNamespace(swa_alignment=128)
    agent.dist_config = SimpleNamespace(attn_tp=2)
    agent.patched_model = SimpleNamespace(commit_spec_state=commit)
    agent.state_cache_engine = SimpleNamespace(hot_swa=hot, named_state_caches={V41_WINDOW_KV_CACHE_NAME: object()})
    agent.stream = None
    proposer = DSpark(SimpleNamespace(num_speculative_tokens=5, dspark=SimpleNamespace(bundled_draft=True)))

    async def propose_block(inputs, extra, cache_engine):
        commit.assert_called_once()
        assert proposer._context_lengths(inputs, extra) is commit.call_args.args[-1]
        return torch.zeros((3, 5), dtype=torch.long)

    proposer.propose_block = propose_block
    sampling = SamplingInputsDelta(random_offsets=torch.zeros(3, dtype=torch.long),
                                   generated_ids=torch.empty(3, 0, dtype=torch.long), max_ignore_eos=0)
    step = ARSpecStepInputs(_num_spec_tokens=5)
    with forbid_cuda_sync(guard_all_tensors=True):
        assert agent._commit_model_spec_state(inputs, extra)
        out = asyncio.run(proposer.propose(inputs, extra, None, proposal_ctx=ProposalContext(cache_engine=None)))
        step.step_decode(inputs, out, None, sampling, out.next_token_ids, None, None)
    assert hot.capture_decode.call_args.args[3].tolist() == [2, 1, 0]
    assert step.model_inputs.seq_length.tolist() == [6, 6, 6]
    assert step.model_inputs.history_lengths.tolist() == [129, 128, 127]
    assert step.model_inputs.state_offsets.tolist() == [-1, 2, -1]
    assert sampling.random_offsets.tolist() == [2, 1, 0]
    assert sampling.generated_ids.tolist() == [[10, 11, -1, -1, -1, -1], [20, -1, -1, -1, -1, -1], [-1] * 6]
