# Copyright (c) OpenMMLab. All rights reserved.
"""CPU contracts for target-only rollout data and bundled draft weight
transactions."""
import asyncio
import base64
import os
import pickle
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
from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
from lmdeploy.pytorch.engine.engine_loop import EngineLoop
from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
from lmdeploy.pytorch.messages import SamplingParam, SequenceMeta, UpdateTokenMode
from lmdeploy.pytorch.model_inputs import ModelInputs
from lmdeploy.pytorch.models.deepseek_v41.dspark_av import DSparkAdaptiveVerification
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler
from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy
from lmdeploy.pytorch.strategies.ar_spec.model_agent import (
    ARSpecExtraInputs,
    ARSpecModelAgentStrategy,
    ARSpecStoppingCriteria,
)
from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy
from lmdeploy.pytorch.utils import forbid_cuda_sync


def test_triton_recovery_across_vocab_blocks():
    # The interpreter has no libdevice implementation. Supply only log1p,
    # leaving the Philox draws and both Triton reductions under test.
    code = """
import numpy as np
import torch
from triton.language.extra import libdevice
from lmdeploy.pytorch.kernels.cuda.rejection_sampling import sample_recovered_tokens
from lmdeploy.pytorch.kernels.default.random import rejection_uniform

def log1p(value):
    value.handle.data = np.log1p(value.handle.data)
    return value

libdevice.log1p = log1p
n, v = 32, 2051
p = torch.zeros(n, 1, v)
p[:, 0, 4] = .25
p[:, 0, 2049] = .75
q = p.clone()
# For these rows the residual winner is always 4, even when the p winner
# is in the final, partially filled block.
q[::2, 0, 4] = 0
q[::2, 0, 2049] = 1
seeds, offsets = torch.arange(n) + 32, torch.arange(n) + 1234
uniform = rejection_uniform(seeds[:, None], offsets[:, None], torch.arange(v), 2, dtype=torch.float32)
expected = (p[:, 0] / -torch.log1p(-uniform)).argmax(1)
expected[::2] = 4
assert 2049 in expected
out, last = torch.full((n, 2), -1), torch.full((n,), -1)
sample_recovered_tokens(out, torch.ones(n, dtype=torch.long), last, torch.zeros(n, 1, dtype=torch.long),
                        q, p, seeds, offsets, None)
assert torch.equal(out[:, 0], expected) and torch.equal(last, expected), (last, expected)
assert (out[:, 1] == -1).all()
# Degenerate deterministic proposal with no alternative mass.
p.zero_()
p[:, 0, 1025] = 1
sample_recovered_tokens(out, torch.ones(n, dtype=torch.long), last, torch.full((n,1), 1025),
                        None, p, seeds, offsets, None)
assert (last == 1025).all()
"""
    subprocess.run([sys.executable, '-c', code], env=dict(os.environ, TRITON_INTERPRET='1'), check=True)


def test_zero_residual_uses_target_and_never_zero():
    n = 8000
    p = torch.tensor([0., .25, .75])
    # Inconsistent zero-probability proposal forces recovery when q == p.
    with forbid_cuda_sync(guard_all_tensors=True):
        out, rejected, last = DefaultRejectionSamplingImpl().forward(
            p.log().expand(n, 1, -1), torch.zeros(n, 1, dtype=torch.long), torch.ones(n, dtype=torch.long),
            is_greedy=None, random_seeds=torch.arange(n), random_offsets=torch.arange(n) + 10,
            draft_probs=p.log().softmax(0).expand(n, 1, -1))
    assert (rejected == 1).all() and (last != 0).all() and torch.equal(out[:, 0], last)
    torch.testing.assert_close(last.bincount(minlength=3) / n, p, atol=0.02, rtol=0)


@pytest.mark.parametrize('packed', [False, True])
def test_acceptance_and_residual_preserve_target_distribution(packed):
    from lmdeploy.pytorch.models.deepseek_v41.dspark_av import expand_sampling_inputs_packed, packed_rejection_sample

    n = 12000
    p = torch.tensor([.05, .15, .3, .5])
    q = torch.tensor([.6, .1, .2, .1])
    draws = torch.multinomial(q, n, replacement=True, generator=torch.Generator().manual_seed(27)).view(n, 1)
    policy = SamplingInputs(batch_size=n, max_top_k=0, random_seeds=torch.arange(n) + 65,
                            random_offsets=torch.full((n,), 521))
    impl = DefaultRejectionSamplingImpl()
    if packed:
        av = DSparkAdaptiveVerification(1, max_slots=n, device='cpu')
        layout = av.build_layout(torch.arange(n), torch.ones(n), n, exact_total_tokens=2 * n)
        expanded = expand_sampling_inputs_packed(policy, layout)
        ids, rejected, _ = packed_rejection_sample(impl, p.log().expand(2 * n, -1), draws, expanded,
                                                   q.expand(n, 1, -1), layout, policy)
    else:
        ids, rejected, _ = impl.forward(p.log().expand(n, 1, -1), draws, torch.ones(n, dtype=torch.long),
                                       is_greedy=None, random_seeds=policy.random_seeds,
                                       random_offsets=policy.random_offsets, draft_probs=q.expand(n, 1, -1))
    torch.testing.assert_close(ids[:, 0].bincount(minlength=4) / n, p, atol=.015, rtol=0)
    assert (rejected == 0).float().mean() == pytest.approx(float(torch.minimum(p, q).sum()), abs=.015)


@pytest.fixture(autouse=True)
def cpu_sampling(monkeypatch):
    monkeypatch.setattr('lmdeploy.pytorch.engine.logits_process._multinomial_sampling',
                        DefaultMultinomialSamplingImpl().forward)


def _spec_agent(mode):
    sampler = RejectionSampler.__new__(RejectionSampler)
    torch.nn.Module.__init__(sampler)
    sampler._impl = DefaultRejectionSamplingImpl()
    spec = SpecModelAgent.__new__(SpecModelAgent)
    spec._enabled, spec.num_spec_tokens = True, 5
    spec.specdecode_config = SimpleNamespace(model_config=None)
    spec.guided_helper = GuidedSpecHelper(None)
    spec.rejection_sampler = sampler
    spec.misc_config = SimpleNamespace(logprobs_mode=mode)
    spec.adaptive_verification = None
    spec.state_cache_engine = None
    return spec


def _model_inputs(lengths, decoding=True):
    batch = len(lengths)
    return ModelInputs(input_ids=torch.zeros((1, sum(lengths)), dtype=torch.long),
                       seq_length=torch.tensor(lengths), history_lengths=torch.zeros(batch, dtype=torch.long),
                       block_offsets=torch.zeros(batch, 2, dtype=torch.int32), is_decoding=decoding,
                       num_ignored_history=torch.zeros(batch, dtype=torch.long), max_q_seqlen=max(lengths),
                       sum_kv_seqlen=sum(lengths), max_kv_seqlen=max(lengths))


def _layout(kind):
    if kind == 'rect':
        return None
    av = DSparkAdaptiveVerification(5, max_slots=6, device='cpu')
    budget = 0 if kind == 'anchors' else 15
    confs = (torch.arange(5)[None] < torch.arange(6)[:, None]).float()
    return av.build_layout(torch.arange(6), torch.full((6,), 5), budget,
                           exact_total_tokens=6 + budget, confidence_probs=confs)


@pytest.mark.parametrize('mode', ['raw_logprobs', 'processed_logprobs'])
@pytest.mark.parametrize('kind', ['rect', 'ragged', 'anchors'])
@pytest.mark.parametrize('mixed', [False, True])
def test_target_logprobs_match_ar_and_bonus_offsets(monkeypatch, mode, kind, mixed):
    from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor

    spec = _spec_agent(mode)
    layout = _layout(kind)
    lengths = [6] * 6 if layout is None else layout.q_seqlens.tolist()
    inputs = _model_inputs(lengths)
    top_k = torch.tensor([4, 1, 4, 1, 4, 4]) if mixed else None
    offsets = torch.arange(6) * 10 + 50
    policy = SamplingInputs(max_top_k=4 if mixed else 1, top_k=top_k, has_greedy=True, batch_size=6,
                            logits_processors=[None] * 6, max_num_logprobs=2, temperature=torch.full((6,), .65),
                            random_seeds=torch.arange(6), random_offsets=offsets, num_ignore_eos=torch.zeros(6),
                            bad_words=torch.tensor([[0]] * 6), bad_mask=torch.ones(6, 1, dtype=torch.bool))
    logits = torch.randn(sum(lengths), 19, generator=torch.Generator().manual_seed(30))
    logits[:, 0] = 7.  # Visible in raw logprobs, suppressed in processed scores.
    drafts = torch.arange(30).reshape(6, 5) % 18 + 1
    extra = ARSpecExtraInputs(output_draft_token_ids=drafts, target_logits=logits.clone(),
                              draft_probs=torch.full((6, 5, 19), 1 / 19) if mixed else None,
                              verification_layout=layout)
    calls = []
    original_sorted = FusedLogitsProcessor._sample_sorted

    def capture_sorted(proc, scores, sorted_scores, indices):
        calls.append((proc.sampling_inputs.random_offsets.clone(), scores.clone()))
        return original_sorted(proc, scores, sorted_scores, indices)

    original_packed = FusedLogitsProcessor.sample_bonus_and_probs

    def capture_packed(proc, scores, rows, **kwargs):
        calls.append((proc.sampling_inputs.random_offsets[rows], scores[rows]))
        return original_packed(proc, scores, rows, **kwargs)

    monkeypatch.setattr(FusedLogitsProcessor, '_sample_sorted', capture_sorted)
    monkeypatch.setattr(FusedLogitsProcessor, 'sample_bonus_and_probs', capture_packed)
    torch.manual_seed(0)
    with forbid_cuda_sync(guard_all_tensors=True):
        result = asyncio.run(spec._rejection_sampling(inputs, extra, policy))
    logprobs = result.logprobs
    assert logprobs.indices.shape == (36, 3)
    if mixed:
        assert len(calls) == 1
        assert torch.equal(calls[0][0], offsets + torch.tensor(lengths) - 1)
        expected_bonus = logits[torch.tensor(lengths).cumsum(0) - 1].clone()
        if mode == 'processed_logprobs':
            expected_bonus = expected_bonus / .65
        else:
            scale = torch.where(top_k == 1, torch.ones_like(policy.temperature), policy.temperature)
            expected_bonus = expected_bonus / scale[:, None]
        expected_bonus[:, 0] = -float('inf')
        if mode == 'processed_logprobs':
            for b in range(len(lengths)):
                if top_k[b] > 1:
                    row_scores = expected_bonus[b]
                    row_scores[row_scores < row_scores.topk(4).values[-1]] = -float('inf')
        torch.testing.assert_close(calls[0][1], expected_bonus)
    row = 0
    for b, length in enumerate(lengths):
        accepted = int(6 - result.num_rejected_tokens[b])
        assert 1 <= accepted <= length
        for j in range(6):
            idx = b * 6 + j
            if j >= accepted:
                assert (logprobs.indices[idx] == -1).all() and logprobs.vals[idx].isneginf().all()
                continue
            scores = logits[row + j].clone()
            if mode == 'processed_logprobs':
                scores /= .65
                scores[0] = -float('inf')
                if mixed and top_k[b] > 1:
                    scores[scores < scores.topk(4).values[-1]] = -float('inf')
            expected = scores.log_softmax(0)
            tok = int(result.output_token_ids[b, j])
            assert logprobs.indices[idx, 0] == tok and tok != 0
            torch.testing.assert_close(logprobs.vals[idx], expected[logprobs.indices[idx].long()])
            assert torch.equal(logprobs.indices[idx, 1:].long(), expected.topk(2).indices)
        row += length


def _routes(tokens):
    # A unique synthetic target routing row per input ID, layer and expert choice.
    ids = torch.as_tensor(tokens).long().reshape(-1, 1, 1)
    return ((ids * 241 + torch.arange(240).view(1, 40, 6)) % 384).to(torch.uint16)


def _running(strategy):
    cache = CacheConfig(max_batches=1, block_size=4, num_gpu_blocks=64, num_cpu_blocks=0,
                        enable_prefix_caching=True)
    scheduler = Scheduler(SchedulerConfig(max_batches=1, max_session_len=128), cache,
                          SequenceMeta(4, strategy=strategy, enable_prefix_caching=True))
    seq = scheduler.add_session(1).add_sequence([1, 2, 3, 4, 5],
                                                SamplingParam(return_routed_experts=True, num_logprobs=2))
    seq.resp = SimpleNamespace(_input_logprobs=None, data=None, first_token_timestamp=0)
    assert scheduler.schedule(is_prefill=True).running == [seq]
    seq.state.activate()
    return scheduler, seq


@pytest.mark.parametrize('mode', ['raw_logprobs', 'processed_logprobs'])
@pytest.mark.parametrize('stop_kind', ['length', 'word'])
def test_rollout_r3_and_logprobs_vs_ar(mode, stop_kind):
    spec = _spec_agent(mode)
    worker = BaseModelAgent.__new__(BaseModelAgent)
    worker.spec_agent = spec
    worker.rank, worker.dist_ctx, worker.state_cache_engine = 0, None, None
    worker.model_config = SimpleNamespace(enable_replayssm=False)
    worker.agent_strategy = ARSpecModelAgentStrategy(5)
    loop = EngineLoop.__new__(EngineLoop)
    loop.config = SimpleNamespace(num_speculative_tokens=5, enable_metrics=True)
    loop.seq_strategy = ARSpecSequenceStrategy()
    loop.scheduler, seq = _running(loop.seq_strategy)
    ar_scheduler, ar = _running(ARSequenceStrategy())

    async def propose(inputs, extra, sampling):
        extra.output_draft_token_ids = extra.next_token_ids[:, None] + torch.arange(1, 6)
        return extra

    spec.async_model_forward = propose
    av = DSparkAdaptiveVerification(5, max_slots=2, device='cpu')
    try:
        # Prefill, rectangular rejection, anchors-only, then truncated AV verification.
        for turn, width in enumerate([5, 6, 1, 4]):
            anchor = int(seq.valid_ids[-1])
            live = list(range(1, 6)) if not turn else list(range(anchor, anchor + width))
            inputs = _model_inputs([width], decoding=turn > 0)
            inputs.input_ids = torch.tensor([live])
            layout = None
            if width < 5:
                layout = av.build_layout(torch.tensor([0]), torch.tensor([5]), width - 1, exact_total_tokens=width)
            drafts = anchor + torch.arange(1, 6)[None]
            if turn == 1:
                drafts[0, 2] = 29
                live[3] = 29
            logits = -torch.arange(32, dtype=torch.float32)[None].expand(width if turn else 1, -1).clone()
            logits[torch.arange(len(logits)), anchor + 1 + torch.arange(len(logits))] = 5
            policy = SamplingInputs(batch_size=1, max_top_k=1, max_num_logprobs=2, logits_processors=[None],
                                    temperature=torch.tensor([.5]), random_offsets=torch.zeros(1, dtype=torch.long))
            if turn == 3 and stop_kind == 'word':
                policy.stop_words = torch.tensor([[anchor + 2]])
                policy.stop_mask = torch.tensor([[True]])
                policy.num_ignore_eos = torch.tensor([0])
            extra = ARSpecExtraInputs(output_draft_token_ids=drafts, target_logits=logits.clone(),
                                      verification_layout=layout)
            stopping = ARSpecStoppingCriteria(torch.tensor([2 if turn == 3 and stop_kind == 'length' else 100]))
            with torch.inference_mode(), forbid_cuda_sync(guard_all_tensors=True):
                *_, output = asyncio.run(worker._step_postprocess_with_output(
                    None, None, inputs, policy, stopping, None, False, all_routed_experts=_routes(live),
                    extra_inputs=extra))
            valid = [1, 3, 1, 2][turn]
            routes = output.all_routed_experts
            if turn:
                assert routes.shape == (6, 40, 6) and routes.dtype == torch.uint16
                assert torch.equal(routes[:valid], _routes(live[:valid]))
                assert (routes[valid:].int() == 65535).all()
                assert (output.logprobs.indices[valid:] == -1).all() and output.logprobs.vals[valid:].isneginf().all()
            answer = loop._make_infer_outputs(output, [seq], inputs, None)[1]
            assert len(answer.logprobs) == valid
            for j, (values, indices) in enumerate(answer.logprobs):
                expected = (logits[j] / (.5 if mode == 'processed_logprobs' else 1.)).log_softmax(0)
                assert indices[0] == anchor + j + 1
                torch.testing.assert_close(torch.tensor(values), expected[indices])
                ar.update_token_ids([anchor + j + 1], mode=UpdateTokenMode.DECODE if turn else UpdateTokenMode.PREFILL,
                                    routed_experts=_routes([anchor + j] if turn else live).numpy())
            np.testing.assert_array_equal(answer.routed_experts, ar.routed_experts)
            assert answer.routed_experts.dtype == np.uint16
            assert answer.routed_experts.shape == (len(seq.valid_ids) - 1, 40, 6)
            assert answer.finish == (turn == 3)
    finally:
        loop.scheduler.shutdown()
        ar_scheduler.shutdown()


class _Head(torch.nn.Module):
    """A packed output head that rejects activation casts and caches a derived
    scale."""

    def __init__(self, scale, dtype=torch.float8_e4m3fn):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4, 8).to(dtype), requires_grad=False)
        self.register_buffer('weight_scale_inv', torch.tensor(float(scale)))
        self.register_buffer('cached', self.weight_scale_inv.clone())

    def update_weights(self):
        self.cached.copy_(self.weight_scale_inv)

    def forward(self, x):
        assert x.dtype == torch.bfloat16
        return torch.nn.functional.linear(x.float(), self.weight.float()) * self.cached


class _Target(torch.nn.Module):
    def _assert_weights_ready_for_inference(self):
        assert not self.aborted

    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(4, 8)
        self.embed.weight.data.fill_(1)
        self.head = _Head(1)
        self.norm = torch.nn.Identity()
        self.aborted = False

    def get_input_embeddings(self):
        return self.embed

    def load_weights(self, weights):
        for name, tensor in weights:
            assert name == 'actor.weight'
            # Simulate an actor replacing both modules during finalization.
            self.embed = torch.nn.Embedding(4, 8)
            self.embed.weight.data.fill_(tensor[0])
            self.head = _Head(1)
            self.head.weight_scale_inv.copy_(tensor[0])

    def abort_weight_update(self):
        self.aborted = True


def _draft():
    from lmdeploy.pytorch.model_inputs import SpecModelBuildContext, StepContextManager
    from lmdeploy.pytorch.models.deepseek_v41.dspark import DeepseekV41DSparkModel, prepare_v41_dspark_hf_config
    from lmdeploy.pytorch.models.patch import BuildModelContext, build_model_context
    from tests.pytorch.model.test_deepseek_v41_dspark import _make_tiny_v41_bundled_hf_config

    cfg = prepare_v41_dspark_hf_config(_make_tiny_v41_bundled_hf_config(dspark_n_routed_experts=4))
    ctx = BuildModelContext(enable_deterministic=True, spec_model_ctx=SpecModelBuildContext(
        target_aux_hidden_state_layers=(5, 6, 7), speculative_mask_token_id=254))
    with build_model_context(ctx):
        draft = DeepseekV41DSparkModel(cfg, StepContextManager(ctx), dtype=torch.bfloat16, device='cpu')
    draft._weights_materialized = draft._has_completed_initial_load = True
    draft.norm = torch.nn.Identity()
    return draft


class _Runner:
    def __init__(self, model):
        self.model = model
        self._full_graph_runners = {(2,): object()}
        self.resets = 0

    def get_model(self):
        return self.model

    def reset(self):
        self.resets += 1
        self._full_graph_runners.clear()


@pytest.fixture
def worker(monkeypatch):
    from lmdeploy.pytorch.engine.model_agent.agent import SleepWakeupState

    monkeypatch.delenv('LMDEPLOY_V41_MTP_FROZEN', raising=False)
    monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
    monkeypatch.setattr(torch.cuda, 'empty_cache', Mock())
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 'cpu')
    monkeypatch.setattr(
        torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(uuid='local', major=9, minor=0))
    draft, main = _draft(), _Target()
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.all_context = nullcontext
    agent.state = SleepWakeupState()
    agent.device = 'cpu'
    agent.patched_model = _Runner(main)
    agent.cache_config = SimpleNamespace(kv_transfer_config=None, max_batches=4)
    agent.misc_config = SimpleNamespace(empty_init=False)
    agent.backend_config = SimpleNamespace(eager_mode=False)
    agent.dist_ctx = SimpleNamespace(rank=0, tp_group=SimpleNamespace(rank=0))
    agent.dist_config = SimpleNamespace(dp=1, world_size=1)
    agent._model_update_group = {'test': object()}
    agent._pending_weight_group = None
    agent._checkpoint_engine_zmq_ctx = Mock()
    agent._update_params_ipc_event = agent._update_params_ipc_tensor = None
    agent._pre_in_que = agent._in_que = agent._out_que = None
    agent.kv_connector = agent.memdecode_agent = agent.pd_runtime = None
    agent._release_completed_h2d_transfers = Mock()
    agent.strategy_factory = SimpleNamespace(build_step_inputs=Mock())
    agent.warmup = Mock()
    agent.spec_agent = spec = _spec_agent(None)
    spec.specdecode_config = SimpleNamespace(method='dspark',
                                            dspark=SimpleNamespace(bundled_draft=True, draft_sample_method='greedy'))
    spec.device = 'cpu'
    spec.method = 'dspark'
    spec.cache_config = SimpleNamespace(max_batches=4)
    spec.draft_context = nullcontext
    spec.proposer = SimpleNamespace(model=_Runner(draft), target_model=main)
    spec.adaptive_verification = DSparkAdaptiveVerification(5, max_slots=4, device='cpu')
    spec.sync_shared_target_weights(main)
    draft._ctx_mat_graphs['old'] = object()
    spec.adaptive_verification.record_confidences(torch.zeros(1, 5), torch.tensor([1]))
    return agent


def _params(agent, weights, finished=True):
    from lmdeploy.serve.openai.protocol import UpdateParamsRequest
    from lmdeploy.utils import FlattenedTensorBucket

    # Actor transport sends separate homogeneous weight and scale buckets.
    groups = {}
    for name, value in weights:
        groups.setdefault(value.dtype, []).append((name, value))
    if len(groups) > 1:
        for idx, group in enumerate(groups.values()):
            _params(agent, group, finished=finished and idx == len(groups) - 1)
        return
    bucket = FlattenedTensorBucket(named_tensors=weights)
    agent._update_params_ipc_tensor = bucket.get_flattened_tensor() if weights else None
    payload = base64.b64encode(pickle.dumps({'metadata': bucket.metadata})).decode()
    agent.update_params(UpdateParamsRequest(serialized_named_tensors=payload,
                                             load_format='flattened_bucket', finished=finished))


def _distributed(agent, weights, monkeypatch, finished=True):
    from lmdeploy.serve.openai.protocol import UpdateWeightsFromDistributedRequest

    queue = iter(weights)

    def receive(tensor, **kwargs):
        tensor.copy_(next(queue)[1])
        return Mock()

    monkeypatch.setattr(torch.distributed, 'broadcast', receive)
    request = UpdateWeightsFromDistributedRequest(names=[n for n, _ in weights], dtypes=[
        str(t.dtype).split('.')[-1] for _, t in weights], shapes=[list(t.shape) for _, t in weights],
        group_name='test', finished=finished)
    return agent.update_weights_from_distributed(request)


def _ipc(agent, buckets, monkeypatch):
    from lmdeploy.pytorch.engine.model_agent import agent as mod
    from lmdeploy.serve.openai.protocol import UpdateWeightsFromIPCRequest

    def transfer(ctx, handle, *, device_id, run, post_hook):
        assert post_hook is None
        for bucket in buckets:
            run(bucket)

    original = mod.importlib.import_module
    backend = SimpleNamespace(update_weights_from_ipc=transfer)
    monkeypatch.setattr(mod.importlib, 'import_module',
                        lambda name, *a: backend if name == 'checkpoint_engine.worker' else original(name, *a))
    return agent.update_weights_from_ipc(UpdateWeightsFromIPCRequest(zmq_handles={'GPU-local': 'test'}))


@pytest.mark.parametrize('entry', ['params', 'distributed', 'ipc'])
def test_frozen_actor_only_refresh(worker, monkeypatch, entry):
    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM

    assert envs.is_v41_mtp_frozen()
    spec = worker.spec_agent
    draft = spec.get_model()
    main = worker.patched_model.get_model()
    ids = torch.tensor([1, 2])
    x = torch.ones(2, 8, dtype=torch.bfloat16)
    # The final request-state reset must not invalidate warmed resources.
    av = spec.adaptive_verification
    warm_channel = Mock()
    worker.warmup.side_effect = lambda: setattr(av, '_budget_channel', warm_channel)
    old_logits = draft.compute_base_logits(x)
    old_embed = draft.embed_input_ids(ids)
    monkeypatch.setattr(draft, '_refresh_derived_weights', Mock(side_effect=AssertionError('frozen draft repacked')))
    weights = [('actor.weight', torch.tensor([3.]))]
    if entry == 'params':
        _params(worker, weights)
    elif entry == 'distributed':
        ok, msg = _distributed(worker, weights, monkeypatch)
        assert ok, msg
    else:
        ok, msg = _ipc(worker, [weights], monkeypatch)
        assert ok, msg
    assert draft.get_input_embeddings() is main.embed and draft.get_output_head() is main.head
    assert torch.equal(draft.embed_input_ids(ids), old_embed * 3)
    torch.testing.assert_close(draft.compute_base_logits(x), old_logits * 3)
    torch.testing.assert_close(DeepseekV41ForCausalLM.get_logits(main, x), old_logits * 3)
    assert draft._compute_sharded_local_base_logits(x) is None
    assert not draft._ctx_mat_graphs and draft._weights_materialized
    assert torch.all(spec.adaptive_verification._ring.live_gpu == 1)
    assert spec.proposer.model.resets == worker.patched_model.resets == 1
    assert not worker._draft_weights_updated_in_round and not worker._bundled_update_pending
    worker.warmup.assert_called_once_with()
    assert av._budget_channel is warm_channel
    warm_channel.close.assert_not_called()
    # Rebind a tied replacement via the alternate HF head name.
    shared = torch.nn.Embedding(4, 8)
    head = torch.nn.Linear(8, 4, bias=False)
    head.weight = shared.weight
    spec.sync_shared_target_weights(SimpleNamespace(lm_head=head, get_input_embeddings=lambda: shared))
    warm_channel.close.assert_called_once_with(notify_peers=False)
    assert draft.get_output_head().weight is draft.get_input_embeddings().weight
    assert torch.equal(draft.compute_base_logits(x), head(x.float()))


@pytest.mark.parametrize('frozen', [True, False])
@pytest.mark.parametrize('entry', ['params', 'distributed', 'ipc'])
def test_explicit_distillation_survives_empty_final_marker(worker, monkeypatch, frozen, entry):
    monkeypatch.setenv('LMDEPLOY_V41_MTP_FROZEN', str(int(frozen)))
    spec = worker.spec_agent
    draft = spec.get_model()
    conf = torch.full_like(draft.confidence_head.proj.weight, 0.25)
    buckets = [[('mtp.2.confidence_head.proj.weight', conf)], [('actor.weight', torch.tensor([2.]))]]
    update = Mock(wraps=draft._refresh_derived_weights)
    monkeypatch.setattr(draft, '_refresh_derived_weights', update)
    if entry == 'ipc':
        ok, msg = _ipc(worker, buckets, monkeypatch)
        assert ok, msg
    else:
        for bucket in buckets:
            if entry == 'distributed':
                ok, msg = _distributed(worker, bucket, monkeypatch, finished=False)
                assert ok, msg
            else:
                _params(worker, bucket, finished=False)
            assert worker._draft_weights_updated_in_round and worker._bundled_update_pending
            assert not draft._weights_materialized
        if entry == 'distributed':
            ok, msg = _distributed(worker, [], monkeypatch)
            assert ok, msg
        else:
            _params(worker, [])
    update.assert_called_once()
    assert torch.equal(draft.confidence_head.proj.weight, conf)
    assert not worker._draft_weights_updated_in_round and not worker._bundled_update_pending
    assert draft._weights_materialized and draft.get_output_head() is worker.patched_model.get_model().head
    assert not draft._ctx_mat_graphs
    worker.warmup.assert_called_once_with()


def _expert_bucket():
    return [(f'mtp.1.ffn.experts.2.{proj}.{kind}', torch.full((128, 256 // div), 1, dtype=dtype))
            for proj in ('w1', 'w3') for kind, div, dtype in (('weight', 2, torch.int8), ('scale', 32, torch.uint8))]


def test_dirty_experts_repacked_once(worker, monkeypatch):
    draft = worker.spec_agent.get_model()
    calls = []

    def repack(*weights, **dirty):
        calls.append(dirty)
        return weights

    for layer in draft.layers:
        experts = layer.ffn.experts
        experts.impl = SimpleNamespace(supports_partial_expert_repack=True, _repacked=True, update_weights=repack)
        for module in (experts.gate_up, experts.down):
            module._scale_repacked = module._weight_repacked = True
    _params(worker, _expert_bucket(), finished=False)
    assert draft.layers[1].ffn.experts.gate_up.get_dirty_experts() == [2]
    _params(worker, [])
    assert calls == [dict(gate_up_dirty_experts=[2], down_dirty_experts=[])]
    assert not draft.layers[1].ffn.experts.gate_up._has_dirty
    _params(worker, [('actor.weight', torch.tensor([4.]))])
    assert len(calls) == 1


@pytest.mark.parametrize('failure', ['load', 'wo_pair', 'expert_pair', 'finalize', 'vote', 'graph'])
def test_failed_refresh_cannot_serve_partial_model(worker, monkeypatch, failure):
    draft = worker.spec_agent.get_model()
    expert = draft.layers[1].ffn.experts
    bucket = _expert_bucket()
    if failure == 'load':
        bucket.append(('mtp.0.not_a_param', torch.zeros(1)))
    elif failure == 'wo_pair':
        draft.quantization_config = {'quant_method': 'fp8'}
        # A real write precedes the incomplete pair. A lone buffered half
        # without a parameter write is separately tested as a clean rejection.
        bucket = [('mtp.0.main_norm.weight', torch.ones_like(draft.main_norm.weight)),
                  ('mtp.0.attn.wo_a.weight', torch.ones(256, 1024, dtype=torch.float8_e4m3fn))]
    elif failure == 'expert_pair':
        expert.gate_up._scale_repacked = expert.gate_up._weight_repacked = True
        bucket = bucket[:1]
    elif failure == 'finalize':
        monkeypatch.setattr(draft, '_refresh_derived_weights', Mock(side_effect=ValueError('bad refresh')))
    elif failure == 'vote':
        monkeypatch.setattr(worker, '_gather_first_rank_error', Mock(return_value='rank 1: failed'))
    else:
        monkeypatch.setattr(worker, 'warmup', Mock(side_effect=RuntimeError('bad graph')))
    with pytest.raises((RuntimeError, ValueError)) as exc:
        _params(worker, bucket, finished=failure != 'load')
    assert {'load': 'not_a_param', 'wo_pair': 'Unpaired', 'expert_pair': 'Incomplete',
            'finalize': 'bad refresh', 'vote': 'rank 1', 'graph': 'bad graph'}[failure] in str(exc.value)
    assert not draft._weights_materialized and not draft._in_online_weight_update
    assert not draft._load_buffers and not draft._ctx_mat_graphs and not draft._loaded_checkpoint_keys
    assert not expert.gate_up._has_dirty and not expert.down._has_dirty
    assert worker._bundled_update_pending and not worker.patched_model.get_model().aborted
    with pytest.raises(RuntimeError, match='committed'):
        worker.wakeup(['kv_cache'])
    with pytest.raises(RuntimeError, match='partially updated'):
        asyncio.run(worker._async_step(_model_inputs([6])))


def test_full_manifest_after_empty_init(worker, monkeypatch):
    monkeypatch.setenv('LMDEPLOY_V41_MTP_FROZEN', '0')
    draft = worker.spec_agent.get_model()
    draft.on_sleep(2)
    draft.quantization_config = {'quant_method': 'fp8'}
    draft.args.n_routed_experts = 128
    for layer in draft.layers:
        layer.ffn.experts.num_experts = 128
    manifest = draft.expected_checkpoint_weight_names()
    assert len(manifest) == 2401
    draft.begin_weight_update()
    draft._loaded_checkpoint_keys.update(manifest - {'mtp.2.confidence_head.proj.weight'})
    with pytest.raises(RuntimeError, match='Missing 1 .*confidence_head'):
        draft.process_weights_after_loading()
    assert draft.confidence_head is not None and not draft._weights_materialized
    assert not draft._has_completed_initial_load


def test_frozen_level2_sleep_reuses_loaded_draft(worker, monkeypatch):
    spec = worker.spec_agent
    draft = spec.get_model()
    old = worker.patched_model.get_model()
    snapshot = draft.markov_head.markov_w1.weight.detach().clone()
    worker._cache_plan_block_nbytes = (123, 0)
    worker.build_cache_plans = Mock(return_value=(123, 0, 0, 0))
    worker.build_cache_engine = Mock()
    spec.build_model = Mock(side_effect=AssertionError('must retain frozen draft'))
    worker._build_model = lambda: setattr(worker, 'patched_model', _Target())

    def build_graph():
        assert spec.proposer.model is draft
        worker.patched_model = _Runner(worker.patched_model)
        spec.proposer.model = _Runner(draft)

    worker.build_graph_runner = build_graph
    asyncio.run(worker.sleep(2))
    assert next(old.parameters()).is_meta
    assert all(p.device.type == 'cpu' and not p.is_pinned() for p in draft.parameters())
    assert draft._has_completed_initial_load and draft._weights_materialized
    assert draft.get_input_embeddings() is draft.get_output_head() is spec.proposer.target_model is None
    assert not draft._ctx_mat_graphs
    worker.wakeup(['weights'])
    worker.build_cache_plans.assert_called_once()
    assert spec.get_model() is draft and draft.get_output_head() is worker.patched_model.get_model().head
    with pytest.raises(RuntimeError, match='committed'):
        worker.wakeup(['kv_cache'])
    _params(worker, [('actor.weight', torch.tensor([7.]))])
    assert torch.equal(draft.markov_head.markov_w1.weight, snapshot)
    assert draft.get_input_embeddings() is worker.patched_model.get_model().embed
    assert draft.get_output_head().cached == 7
    worker.warmup.assert_not_called()
    worker.wakeup(['kv_cache'])
    worker.warmup.assert_called_once()
    worker.build_cache_engine.assert_called_once()
    assert not worker.state.is_sleeping
    worker.release()
    assert draft.get_output_head() is draft.get_input_embeddings() is None
    assert spec.proposer.model is spec.proposer.target_model is None


def test_mixed_ragged_exports_match_accepted_target_rows():
    """All six AV prefix lengths share one pack, including a random zero-draft
    row."""
    spec = _spec_agent('processed_logprobs')
    worker = BaseModelAgent.__new__(BaseModelAgent)
    worker.spec_agent = spec
    worker.rank, worker.dist_ctx, worker.state_cache_engine = 0, None, None
    worker.model_config = SimpleNamespace(enable_replayssm=False)
    worker.agent_strategy = ARSpecModelAgentStrategy(5)
    layout = _layout('ragged')
    inputs = _model_inputs([1, 2, 3, 4, 5, 6])
    assert layout.q_seqlens.tolist() == [1, 2, 3, 4, 5, 6]
    anchors = torch.arange(6) * 8 + 6
    dense = anchors[:, None] + torch.arange(6)
    live = dense[layout.rows, layout.columns]
    inputs.input_ids = live[None]
    logits = torch.full((len(live), 64), -float('inf'))
    logits[torch.arange(len(live)), live + 1] = 0
    drafts = dense[:, 1:].clone()
    drafts[4, 1] = 58  # forced rejection at the second draft
    draft_probs = torch.nn.functional.one_hot(drafts, 64).float()
    extra = ARSpecExtraInputs(output_draft_token_ids=drafts, target_logits=logits, draft_probs=draft_probs,
                              verification_layout=layout)
    policy = SamplingInputs(batch_size=6, max_top_k=4, top_k=torch.tensor([4, 1, 4, 1, 4, 1]), has_greedy=True,
                            random_seeds=torch.arange(6), random_offsets=torch.arange(6) + 70,
                            stop_words=torch.tensor([[-1], [-1], [-1], [32], [-1], [-1]]),
                            stop_mask=torch.zeros(6, 1, dtype=torch.bool), max_ignore_eos=0, has_ignore_eos=False,
                            logits_processors=[None] * 6, max_num_logprobs=2)
    stopping = ARSpecStoppingCriteria(torch.tensor([100, 100, 100, 100, 100, 3]))

    async def propose(inputs, extra, sampling):
        extra.output_draft_token_ids = torch.full_like(drafts, 63)
        return extra

    spec.async_model_forward = propose
    with torch.inference_mode(), forbid_cuda_sync(guard_all_tensors=True):
        *_, output = asyncio.run(worker._step_postprocess_with_output(
            None, None, inputs, policy, stopping, None, False, all_routed_experts=_routes(live),
            extra_inputs=extra))
    counts = [1, 2, 3, 2, 2, 3]
    strategy = ARSpecSequenceStrategy()
    scheduler = Scheduler(SchedulerConfig(max_batches=6, max_session_len=128),
                          CacheConfig(max_batches=6, block_size=4, num_gpu_blocks=128, num_cpu_blocks=0),
                          SequenceMeta(4, strategy=strategy))
    try:
        seqs = [scheduler.add_session(i).add_sequence([1, 2], SamplingParam(return_routed_experts=True))
                for i in range(6)]
        scheduler.schedule(is_prefill=True)
        for b, seq in enumerate(seqs):
            seq.state.activate()
            seq.update_token_ids([int(anchors[b])], mode=UpdateTokenMode.PREFILL,
                                 draft_token_ids=drafts[b], routed_experts=_routes([1, 2]).numpy())
        strategy.update_running(seqs, output, inputs, None)
        scheduler.cache_routed_experts(seqs)
        for b, (seq, count) in enumerate(zip(seqs, counts)):
            rows = output.all_routed_experts[b * 6:(b + 1) * 6]
            assert torch.equal(rows[:count], _routes(dense[b, :count]))
            assert (rows[count:].int() == 65535).all()
            np.testing.assert_array_equal(seq.routed_experts, _routes([1, 2, *dense[b, :count].tolist()]).numpy())
            assert torch.equal(output.logprobs.indices[b * 6:b * 6 + count, 0], dense[b, :count] + 1)
            assert (output.logprobs.indices[b * 6 + count:(b + 1) * 6] == -1).all()
            assert output.logprobs.vals[b * 6 + count:(b + 1) * 6].isneginf().all()
    finally:
        scheduler.shutdown()


def test_humming_full_pair_updated_once_and_other_stages_clean(worker):
    draft = worker.spec_agent.get_model()
    calls = []

    def repack(*weights):
        calls.append('repack')
        return weights

    for layer in draft.layers:
        experts = layer.ffn.experts
        experts.impl = SimpleNamespace(supports_partial_expert_repack=False, _repacked=True,
                                       mark_unrepacked=Mock(), update_weights=repack)
        for module in (experts.gate_up, experts.down):
            module._scale_repacked = module._weight_repacked = True
    weights = [(name.replace('experts.2.', f'experts.{eid}.'), tensor)
               for eid in range(4) for name, tensor in _expert_bucket()]
    _params(worker, weights)
    assert calls == ['repack']
    draft.layers[1].ffn.experts.impl.mark_unrepacked.assert_called_once_with(gate_up=True, down=False)
    for i in (0, 2):
        draft.layers[i].ffn.experts.impl.mark_unrepacked.assert_not_called()


@pytest.mark.parametrize('frozen', [True, False])
def test_bundled_empty_init_loads_only_frozen_draft(frozen, monkeypatch):
    from lmdeploy.pytorch.models.patch import BuildModelContext
    from lmdeploy.pytorch.spec_decode.proposers.base import BaseSpecProposer
    from lmdeploy.pytorch.spec_decode.proposers.dspark import DSpark

    monkeypatch.setenv('LMDEPLOY_V41_MTP_FROZEN', str(int(frozen)))
    cfg = SimpleNamespace(dspark=SimpleNamespace(bundled_draft=True), num_speculative_tokens=5,
                          model_config=SimpleNamespace(quant_config=None))
    proposer = DSpark(cfg, device='cpu')
    draft = _draft()

    def build(self, empty_init, target_model, build_model_ctx):
        assert empty_init is not frozen
        assert not build_model_ctx.enable_return_routed_experts
        self.model = draft

    monkeypatch.setattr(BaseSpecProposer, 'build_model', build)
    ctx = BuildModelContext(enable_return_routed_experts=True)
    proposer.build_model(True, _Target(), ctx)
    assert ctx.enable_return_routed_experts
    result = draft.get_outputs_cudagraph(dict(hidden_states=torch.ones(1, 5, 8), all_routed_experts=_routes([6] * 5)),
                                         torch.ones(1, 5, dtype=torch.long))
    assert 'all_routed_experts' not in result


def test_online_sleep_two_rebuild_requires_full_draft(worker, monkeypatch):
    monkeypatch.setenv('LMDEPLOY_V41_MTP_FROZEN', '0')
    spec = worker.spec_agent
    old = spec.get_model()
    worker._cache_plan_block_nbytes = (123, 0)
    worker.build_cache_plans = Mock(return_value=(123, 0, 0, 0))

    def rebuild_empty(empty_init, target_model, build_model_ctx):
        assert empty_init
        draft = _draft()
        draft.on_sleep(2)
        draft.sync_shared_target_weights(target_model)
        spec.proposer.model = draft

    worker._build_model = lambda: setattr(worker, 'patched_model', _Target())
    worker.build_model_ctx = None
    spec.build_model = rebuild_empty

    def build_graph():
        worker.patched_model = _Runner(worker.patched_model)
        spec.proposer.model = _Runner(spec.proposer.model)

    worker.build_graph_runner = build_graph
    asyncio.run(worker.sleep(2))
    assert next(old.parameters()).is_meta and not old._weights_materialized
    worker.wakeup(['weights'])
    assert spec.get_model() is not old
    with pytest.raises(RuntimeError, match='Missing .* DSpark weights'):
        _params(worker, [('actor.weight', torch.tensor([4.]))])
    assert not spec.get_model()._weights_materialized and worker._bundled_update_pending


@pytest.mark.parametrize('eager,active', [(True, True), (False, False)])
def test_graph_refresh_respects_inactive_decode(worker, eager, active):
    worker.backend_config.eager_mode = eager
    if not active:
        worker.patched_model._full_graph_runners.clear()
        worker.spec_agent.proposer.model._full_graph_runners.clear()
    _params(worker, [('actor.weight', torch.tensor([2.]))])
    worker.warmup.assert_not_called()
    assert worker.patched_model.resets == worker.spec_agent.proposer.model.resets == 1


def test_scaled_head_never_uses_dense_shortcut(worker):
    from lmdeploy.pytorch.models.deepseek_v41.model import DeepseekV41ForCausalLM

    draft = worker.spec_agent.get_model()
    target = worker.patched_model.get_model()
    target.head = _Head(3., dtype=torch.float32)
    worker.spec_agent.sync_shared_target_weights(target)
    x = torch.ones(2, 8, dtype=torch.bfloat16)
    assert draft._compute_sharded_local_base_logits(x) is None
    assert torch.equal(DeepseekV41ForCausalLM.get_logits(target, x), draft.compute_base_logits(x))
    assert (draft.compute_base_logits(x) == 24).all()


def test_empty_init_config_admits_local_bundle_only(tmp_path, monkeypatch):
    import json

    from lmdeploy.messages import PytorchEngineConfig, SpeculativeConfig
    from lmdeploy.pytorch.config import DistConfig, SpecDecodeConfig
    from lmdeploy.pytorch.spec_decode.config import build_specdecode_config

    (tmp_path / 'config.json').write_text(json.dumps({
        'model_type': 'deepseek_v41',
        'text_config': {'num_nextn_predict_layers': 3, 'dspark_block_size': 5},
    }))
    marker = object()
    monkeypatch.setattr(SpecDecodeConfig, 'from_config', lambda **kw: marker)
    result = build_specdecode_config(str(tmp_path), SpeculativeConfig(method='dspark'),
                                     PytorchEngineConfig(empty_init=True), CacheConfig(1, 64, 0, 2), DistConfig())
    assert result is marker
