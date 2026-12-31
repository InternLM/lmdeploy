# Copyright (c) OpenMMLab. All rights reserved.
"""Shared draft_sample_method tests across MTP, Qwen DSpark, DFlash, and
DFlash2."""

from __future__ import annotations

import asyncio
import gc
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lmdeploy.messages import SpeculativeConfig
from lmdeploy.pytorch.config import CacheConfig, ModelConfig, SpecDecodeConfig
from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.model_inputs import BuildModelContext, ModelInputs, SpecModelBuildContext
from lmdeploy.pytorch.models.patch import build_model_context
from lmdeploy.pytorch.models.qwen3_dflash2 import CandidateSelector
from lmdeploy.pytorch.models.qwen3_dspark import Qwen3DSparkModel
from lmdeploy.pytorch.spec_decode.dspark_utils import parse_dspark_config
from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
from lmdeploy.pytorch.spec_decode.proposers.base import ProposalContext
from lmdeploy.pytorch.spec_decode.proposers.deepseek_mtp import DeepseekMTP
from lmdeploy.pytorch.spec_decode.proposers.dflash import DFlash
from lmdeploy.pytorch.spec_decode.proposers.dspark import DSpark
from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler
from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs


@pytest.fixture(params=['cpu', 'cuda'])
def sampler_backend(request, monkeypatch):
    device = request.param
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    if device == 'cpu':
        from lmdeploy.pytorch.backends.default.multinomial_sampling import DefaultMultinomialSamplingImpl
        from lmdeploy.pytorch.backends.default.rejection_sampling import DefaultRejectionSamplingImpl

        monkeypatch.setattr(
            'lmdeploy.pytorch.nn.multinomial_sampling.multinomial_sampling',
            DefaultMultinomialSamplingImpl().forward,
        )
        sampler = RejectionSampler.__new__(RejectionSampler)
        nn.Module.__init__(sampler)
        sampler._impl = DefaultRejectionSamplingImpl()
    else:
        sampler = RejectionSampler('cuda')
    return device, sampler


def _make_sampling_inputs(batch: int, device: str, *, temperature: float = 1.0) -> SamplingInputs:
    seeds = torch.arange(batch, device=device, dtype=torch.long) + 100
    offsets = torch.full((batch,), 7, device=device, dtype=torch.long)
    seq_ids = torch.arange(batch, device=device, dtype=torch.long)
    return SamplingInputs(
        batch_size=batch,
        max_top_k=0,
        top_k=torch.zeros((batch,), device=device, dtype=torch.long),
        top_p=torch.ones((batch,), device=device, dtype=torch.float32),
        min_p=torch.zeros((batch,), device=device, dtype=torch.float32),
        temperature=torch.full((batch,), temperature, device=device, dtype=torch.float32),
        has_greedy=False,
        random_seeds=seeds,
        random_offsets=offsets,
        sequence_ids=seq_ids,
        logits_processors=[None] * batch,
        max_num_logprobs=-1,
    )


def _make_tied_logits(batch: int, steps: int, vocab: int, t0: int, t1: int, device: str) -> torch.Tensor:
    logits = torch.full((batch, steps, vocab), -1e9, device=device, dtype=torch.float32)
    logits[..., t0] = 10.0
    logits[..., t1] = 10.0
    return logits


def _make_spec_agent(num_spec: int, sampler: RejectionSampler, spec_cfg=None) -> SpecModelAgent:
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.num_spec_tokens = num_spec
    agent.specdecode_config = spec_cfg
    agent.misc_config = SimpleNamespace(logprobs_mode=None)
    agent.guided_helper = GuidedSpecHelper()
    agent.rejection_sampler = sampler
    agent.cache_engine = None
    agent.draft_context = nullcontext
    return agent


def _run_verify_and_capture_draft_probs(
    agent: SpecModelAgent,
    draft_extra: ARSpecExtraInputs,
    anchors: torch.Tensor,
    sampling_inputs: SamplingInputs,
    target_probs_3d: torch.Tensor,
    device: str,
):
    batch, num_spec = draft_extra.output_draft_token_ids.shape
    vocab = target_probs_3d.size(-1)
    captured: dict[str, torch.Tensor | None] = {}
    orig_sampler = agent.rejection_sampler

    def _recording_sampler(logits, draft_ids, expanded_si, **kwargs):
        dp = kwargs.get('draft_probs')
        captured['draft_probs'] = None if dp is None else dp.clone()
        return orig_sampler(logits, draft_ids, expanded_si, **kwargs)

    agent.rejection_sampler = _recording_sampler
    try:
        input_ids = torch.cat([anchors[:, None], draft_extra.output_draft_token_ids], dim=-1).reshape(1, -1)
        verify_inputs = ModelInputs(
            input_ids=input_ids,
            seq_length=torch.full((batch,), num_spec + 1, device=device, dtype=torch.long),
            history_lengths=torch.full((batch,), 4, device=device, dtype=torch.long),
            block_offsets=torch.zeros((batch, 1), device=device, dtype=torch.long),
            num_ignored_history=torch.zeros((batch,), device=device, dtype=torch.long),
            is_decoding=True,
            max_q_seqlen=num_spec + 1,
            max_kv_seqlen=4 + num_spec + 1,
            sum_kv_seqlen=(4 + num_spec + 1) * batch,
        )
        verify_extra = draft_extra.clone(
            target_logits=target_probs_3d.clamp_min(1e-30).log().reshape(batch * (num_spec + 1), vocab),
        )
        result = asyncio.run(agent._rejection_sampling(verify_inputs, verify_extra, sampling_inputs))
        return result, captured['draft_probs']
    finally:
        agent.rejection_sampler = orig_sampler


# ---------------------------------------------------------------------------
# 1. Config admission & preserved omitted defaults
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('method', ['deepseek_mtp', 'qwen3_5_mtp', 'hy3_mtp', 'dspark', 'dflash'])
@pytest.mark.parametrize('sample_method', [None, 'greedy', 'probabilistic'])
def test_speculative_config_accepts_shared_draft_sample_method(method, sample_method):
    cfg = SpeculativeConfig(method=method, draft_sample_method=sample_method)
    assert cfg.draft_sample_method == sample_method


def test_speculative_config_rejects_unsupported_method_and_invalid_sample_method():
    with pytest.raises(ValueError, match='draft_sample_method'):
        SpeculativeConfig(method='eagle3', draft_sample_method='probabilistic')
    with pytest.raises(ValueError, match='Unsupported draft_sample_method'):
        SpeculativeConfig(method='deepseek_mtp', draft_sample_method='nucleus')


@pytest.mark.parametrize(
    ('method', 'arch', 'expected_default'),
    [
        ('deepseek_mtp', ['DeepseekV3ForCausalLM'], 'greedy'),
        ('qwen3_5_mtp', ['Qwen3_5ForCausalLM'], 'greedy'),
        ('hy3_mtp', ['HunYuanDenseV1ForCausalLM'], 'greedy'),
        ('dflash', ['DFlashDraftModel'], 'greedy'),
        ('dflash', ['DFlash2DraftModel'], 'probabilistic'),
        ('dspark', ['Qwen3DSparkModel'], 'greedy'),
        ('dspark', ['DeepseekV41DSparkModel'], 'probabilistic'),
    ],
)
def test_specdecode_config_preserves_defaults_and_honors_overrides(monkeypatch, method, arch, expected_default):
    cache_cfg = CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=0, num_gpu_blocks=8, device_type='cuda')

    def _fake_from_pretrained(model_path, *, is_draft_model=False, **kwargs):
        del model_path, kwargs
        if is_draft_model:
            if arch == ['DFlashDraftModel']:
                hf = SimpleNamespace(
                    architectures=arch,
                    dflash_config={'target_layer_ids': [0, 1], 'mask_token_id': 15},
                    block_size=4,
                    num_hidden_layers=1,
                    num_target_layers=4,
                    layer_types=['full_attention'],
                    hidden_size=16,
                    vocab_size=32,
                )
            elif arch == ['DFlash2DraftModel']:
                hf = SimpleNamespace(
                    architectures=arch,
                    dflash_config={
                        'target_layer_ids': [0, 1],
                        'mask_token_id': 15,
                        'block_size': 4,
                        'conv_kernel_size': 2,
                        'conv_group_size': 4,
                        'selector_rank': 4,
                        'selector_top_k': 4,
                    },
                    block_size=4,
                    num_hidden_layers=1,
                    num_target_layers=4,
                    layer_types=['full_attention'],
                    hidden_size=16,
                    vocab_size=32,
                    quantization_config=None,
                )
            elif arch == ['Qwen3DSparkModel']:
                hf = SimpleNamespace(
                    architectures=arch,
                    target_layer_ids=[0, 1],
                    mask_token_id=15,
                    block_size=4,
                    draft_vocab_size=32,
                    vocab_size=32,
                    hidden_size=16,
                    markov_rank=4,
                    markov_head_type='vanilla',
                    sample_from_anchor=True,
                )
            elif arch == ['DeepseekV41DSparkModel']:
                hf = SimpleNamespace(
                    architectures=arch,
                    model_type='deepseek_v41_dspark',
                    num_nextn_predict_layers=1,
                    target_layer_ids=[0, 1],
                    mask_token_id=15,
                    block_size=4,
                    markov_rank=4,
                    markov_head_type='vanilla',
                    sample_from_anchor=True,
                    dspark_config={
                        'target_layer_ids': [0, 1],
                        'mask_token_id': 15,
                        'block_size': 4,
                        'markov_rank': 4,
                        'markov_head_type': 'vanilla',
                        'sample_from_anchor': True,
                    },
                    vocab_size=32,
                    hidden_size=16,
                )
            else:
                hf = SimpleNamespace(architectures=arch, hidden_size=16, vocab_size=32)
            return SimpleNamespace(hf_config=hf, llm_config=hf, num_layers=4)
        target_hf = SimpleNamespace(architectures=['TargetModel'], num_hidden_layers=4, hidden_size=16, vocab_size=32)
        return SimpleNamespace(hf_config=target_hf, llm_config=target_hf, num_layers=4)

    monkeypatch.setattr(ModelConfig, 'from_pretrained', _fake_from_pretrained)
    monkeypatch.setattr(
        'lmdeploy.pytorch.spec_decode.dflash_utils.validate_dflash2_dist_config',
        lambda *a, **kw: None,
    )
    monkeypatch.setattr(
        'lmdeploy.pytorch.spec_decode.dspark_utils.validate_dspark_target_config',
        lambda *a, **kw: None,
    )

    default_cfg = SpecDecodeConfig.from_config(
        method=method,
        num_speculative_tokens=2,
        model='draft',
        target_model='target',
        target_cache_cfg=cache_cfg,
        draft_sample_method=None,
    )
    assert default_cfg.draft_sample_method == expected_default
    if method == 'dspark':
        assert default_cfg.dspark.draft_sample_method == expected_default

    for explicit in ('greedy', 'probabilistic'):
        cfg = SpecDecodeConfig.from_config(
            method=method,
            num_speculative_tokens=2,
            model='draft',
            target_model='target',
            target_cache_cfg=cache_cfg,
            draft_sample_method=explicit,
        )
        assert cfg.draft_sample_method == explicit
        if method == 'dspark':
            assert cfg.dspark.draft_sample_method == explicit
            assert cfg.model_config.hf_config.dspark_draft_sample_method == explicit


# ---------------------------------------------------------------------------
# 2. Per-proposer tests: two equally likely tokens (greedy vs probabilistic)
# ---------------------------------------------------------------------------


def _assert_two_token_behavior(
    sample_method: str,
    draft_ids: torch.Tensor,
    captured_draft_probs: torch.Tensor | None,
    *,
    t0: int,
    t1: int,
    greedy_token: int | None = None,
    expect_dense_q_on_greedy: bool = False,
):
    batch, num_spec = draft_ids.shape
    expected_greedy = t0 if greedy_token is None else greedy_token
    if sample_method == 'greedy':
        assert torch.all(draft_ids == expected_greedy), (
            f'expected argmax {expected_greedy}, got {draft_ids.unique().tolist()}'
        )
        if expect_dense_q_on_greedy:
            assert captured_draft_probs is not None
            expected = torch.zeros_like(captured_draft_probs)
            expected[..., expected_greedy] = 1.0
            torch.testing.assert_close(captured_draft_probs, expected, rtol=0.0, atol=1e-6)
        else:
            assert captured_draft_probs is None
        return

    for step in range(num_spec):
        col = draft_ids[:, step]
        c0 = int((col == t0).sum().item())
        c1 = int((col == t1).sum().item())
        assert c0 + c1 == batch, f'unexpected tokens outside {{{t0}, {t1}}}: {col.unique().tolist()}'
        assert c0 > 0 and c1 > 0, f'probabilistic sampling must draw both tied tokens (step={step}: {c0}, {c1})'
        assert c0 >= batch // 4 and c1 >= batch // 4, f'unexpectedly skewed 50/50 draw (step={step}: {c0}, {c1})'

    assert captured_draft_probs is not None
    expected = torch.zeros_like(captured_draft_probs)
    expected[..., t0] = 0.5
    expected[..., t1] = 0.5
    torch.testing.assert_close(captured_draft_probs, expected, rtol=0.0, atol=1e-5)


@pytest.mark.parametrize('sample_method', ['greedy', 'probabilistic'])
def test_mtp_proposer_draft_sample_method(sampler_backend, sample_method):
    device, sampler = sampler_backend
    batch, num_spec, vocab = 64, 2, 12
    t0, t1 = 2, 7
    tied_logits = _make_tied_logits(batch, 1, vocab, t0, t1, device).squeeze(1)

    spec_cfg = SimpleNamespace(
        method='deepseek_mtp', num_speculative_tokens=num_spec, draft_sample_method=sample_method
    )
    proposer = DeepseekMTP(spec_cfg, device=device)
    proposer.model = SimpleNamespace()
    proposer.get_logits = lambda hs: tied_logits.unsqueeze(0)
    proposer._forward = lambda inputs, cache_engine=None: {
        'hidden_states': torch.zeros((1, inputs.input_ids.numel(), 4), device=device, dtype=torch.float32),
        'model_metas': None,
    }
    proposer.update_inputs_decoding = lambda inputs, extra, draft_ids, hs, metas: inputs.clone(
        input_ids=draft_ids,
        seq_length=torch.ones((batch,), device=device, dtype=torch.long),
        is_decoding=True,
    )

    agent = _make_spec_agent(num_spec, sampler, spec_cfg=spec_cfg)
    agent.proposer = proposer

    anchors = torch.zeros((batch,), device=device, dtype=torch.long)
    sampling_inputs = _make_sampling_inputs(batch, device)
    draft_inputs = ModelInputs(
        input_ids=anchors.unsqueeze(0),
        seq_length=torch.ones((batch,), device=device, dtype=torch.long),
        history_lengths=torch.full((batch,), 4, device=device, dtype=torch.long),
        block_offsets=torch.zeros((batch, 1), device=device, dtype=torch.long),
        num_ignored_history=torch.zeros((batch,), device=device, dtype=torch.long),
        is_decoding=True,
        max_q_seqlen=1,
        max_kv_seqlen=5,
        sum_kv_seqlen=5 * batch,
    )
    in_extra = ARSpecExtraInputs(
        next_token_ids=anchors,
        last_token_indices=torch.arange(batch, device=device, dtype=torch.long),
    )

    step_prob_refs: list[weakref.ref] = []
    orig_get_outputs = proposer.get_outputs

    async def _recording_get_outputs(*args, **kwargs):
        out = await orig_get_outputs(*args, **kwargs)
        step_q = getattr(proposer, '_last_step_draft_probs', None)
        if step_q is not None:
            step_prob_refs.append(weakref.ref(step_q))
        return out

    proposer.get_outputs = _recording_get_outputs

    draft_extra = asyncio.run(agent._async_autoregressive_model_forward(draft_inputs, in_extra, sampling_inputs))
    assert getattr(proposer, '_last_step_draft_probs', None) is None
    target_probs = torch.full((batch, num_spec + 1, vocab), 1e-6, device=device, dtype=torch.float32)
    target_probs[..., t0] = 0.2
    target_probs[..., t1] = 0.8
    target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True)
    _, captured_q = _run_verify_and_capture_draft_probs(
        agent, draft_extra, anchors, sampling_inputs, target_probs, device
    )
    _assert_two_token_behavior(sample_method, draft_extra.output_draft_token_ids, captured_q, t0=t0, t1=t1)
    if sample_method == 'probabilistic':
        assert len(step_prob_refs) == num_spec
        del draft_extra, captured_q
        gc.collect()
        assert all(ref() is None for ref in step_prob_refs)
        proposer._last_step_draft_probs = torch.zeros((1, vocab), device=device)
        agent.reset_runtime_state()
        assert proposer._last_step_draft_probs is None


@pytest.mark.parametrize('reduced_vocab', [False, True])
@pytest.mark.parametrize('sample_method', ['greedy', 'probabilistic'])
def test_qwen_dspark_proposer_draft_sample_method(sampler_backend, sample_method, reduced_vocab):
    from transformers import Qwen3Config

    device, sampler = sampler_backend
    batch, num_spec, target_vocab = 64, 2, 16
    draft_vocab = 8 if reduced_vocab else target_vocab
    draft_t0, draft_t1 = 1, 5
    d2t_offset = 4 if reduced_vocab else 0
    t0, t1 = draft_t0 + d2t_offset, draft_t1 + d2t_offset

    hf_cfg = Qwen3Config(
        vocab_size=target_vocab,
        hidden_size=8,
        num_hidden_layers=0,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        draft_vocab_size=draft_vocab,
        markov_rank=4,
        markov_head_type='vanilla',
        dspark_sample_from_anchor=True,
        dspark_draft_query_len=num_spec,
        dspark_num_speculative_tokens=num_spec,
        dspark_draft_sample_method=sample_method,
    )
    build_ctx = BuildModelContext(
        spec_model_ctx=SpecModelBuildContext(target_aux_hidden_state_layers=(0,), speculative_mask_token_id=15)
    )
    with build_model_context(build_ctx):
        draft_model = Qwen3DSparkModel(hf_cfg, ctx_mgr=None, dtype=torch.float32, device=device)

    # Zero Markov bias so base_logits define an exact 50/50 tie between draft_t0 and draft_t1.
    with torch.no_grad():
        draft_model.markov_head.markov_w1.weight.zero_()
        draft_model.markov_head.markov_w2.weight.zero_()
        if reduced_vocab:
            draft_model.draft_id_to_target_id.fill_(d2t_offset)
        draft_model.output_head.weight.fill_(-1e9)
        draft_model.output_head.weight[draft_t0, 0] = 10.0
        draft_model.output_head.weight[draft_t0, 1:] = 0.0
        draft_model.output_head.weight[draft_t1, 0] = 10.0
        draft_model.output_head.weight[draft_t1, 1:] = 0.0

    dspark_cfg = parse_dspark_config(
        SimpleNamespace(
            architectures=['Qwen3DSparkModel'],
            target_layer_ids=[0],
            mask_token_id=15,
            block_size=num_spec,
            draft_vocab_size=draft_vocab,
            vocab_size=target_vocab,
            hidden_size=8,
            markov_rank=4,
            markov_head_type='vanilla',
            sample_from_anchor=True,
        ),
        num_spec,
        target_num_layers=4,
        draft_sample_method=sample_method,
    )
    spec_cfg = SimpleNamespace(
        method='dspark',
        num_speculative_tokens=num_spec,
        mask_token_id=15,
        dspark=dspark_cfg,
        enable_adaptive_verification=False,
        draft_sample_method=sample_method,
    )
    proposer = DSpark(spec_cfg, device=device)
    proposer.model = draft_model
    proposer._materialize_context = lambda *args, **kwargs: None

    def _fake_forward(query_inputs, cache_engine=None):
        del cache_engine
        q_tokens = query_inputs.input_ids.numel()
        hs = torch.zeros((1, q_tokens, 8), device=device, dtype=torch.float32)
        hs[..., 0] = 1.0
        if draft_model.draft_sample_method == 'probabilistic':
            return dict(hidden_states=hs)
        from lmdeploy.pytorch.models.dspark_heads import compute_dspark_proposal_ids

        return dict(
            hidden_states=hs,
            draft_token_ids=compute_dspark_proposal_ids(draft_model, hs, query_inputs.input_ids),
        )

    proposer._forward = _fake_forward

    anchors = torch.zeros((batch,), device=device, dtype=torch.long)
    sampling_inputs = _make_sampling_inputs(batch, device)
    model_inputs = ModelInputs(
        input_ids=anchors.unsqueeze(0),
        seq_length=torch.ones((batch,), device=device, dtype=torch.long),
        history_lengths=torch.full((batch,), 4, device=device, dtype=torch.long),
        block_offsets=torch.zeros((batch, 1), device=device, dtype=torch.long),
        num_ignored_history=torch.zeros((batch,), device=device, dtype=torch.long),
        is_decoding=True,
        max_q_seqlen=1,
        max_kv_seqlen=5,
        sum_kv_seqlen=5 * batch,
    )
    in_extra = ARSpecExtraInputs(
        next_token_ids=anchors,
        target_hidden_states=torch.zeros((batch, 8), device=device, dtype=torch.float32),
    )

    draft_extra = asyncio.run(
        proposer.propose(model_inputs, in_extra, sampling_inputs, proposal_ctx=ProposalContext(cache_engine=object()))
    )
    agent = _make_spec_agent(num_spec, sampler, spec_cfg=spec_cfg)
    target_probs = torch.full((batch, num_spec + 1, target_vocab), 1e-6, device=device, dtype=torch.float32)
    target_probs[..., t0] = 0.2
    target_probs[..., t1] = 0.8
    target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True)
    _, captured_q = _run_verify_and_capture_draft_probs(
        agent, draft_extra, anchors, sampling_inputs, target_probs, device
    )
    _assert_two_token_behavior(sample_method, draft_extra.output_draft_token_ids, captured_q, t0=t0, t1=t1)


@pytest.mark.parametrize('sample_method', ['greedy', 'probabilistic'])
def test_dflash_v1_proposer_draft_sample_method(sampler_backend, sample_method):
    device, sampler = sampler_backend
    batch, num_spec, vocab = 64, 2, 12
    t0, t1 = 1, 9
    tied_logits = _make_tied_logits(batch, num_spec, vocab, t0, t1, device)

    spec_cfg = SimpleNamespace(
        method='dflash',
        num_speculative_tokens=num_spec,
        mask_token_id=11,
        enable_adaptive_verification=False,
        draft_sample_method=sample_method,
    )
    proposer = DFlash(spec_cfg, device=device)
    proposer.model = SimpleNamespace()
    proposer._materialize_context = lambda *args, **kwargs: None
    proposer._forward = lambda query_inputs, cache_engine=None: {
        'hidden_states': torch.zeros((1, query_inputs.input_ids.numel(), 8), device=device, dtype=torch.float32),
    }
    proposer.get_logits = lambda masks: tied_logits.reshape(1, batch * num_spec, vocab)

    anchors = torch.zeros((batch,), device=device, dtype=torch.long)
    sampling_inputs = _make_sampling_inputs(batch, device)
    model_inputs = ModelInputs(
        input_ids=anchors.unsqueeze(0),
        seq_length=torch.ones((batch,), device=device, dtype=torch.long),
        history_lengths=torch.full((batch,), 4, device=device, dtype=torch.long),
        block_offsets=torch.zeros((batch, 1), device=device, dtype=torch.long),
        num_ignored_history=torch.zeros((batch,), device=device, dtype=torch.long),
        is_decoding=True,
        max_q_seqlen=1,
        max_kv_seqlen=5,
        sum_kv_seqlen=5 * batch,
    )
    in_extra = ARSpecExtraInputs(
        next_token_ids=anchors,
        target_hidden_states=torch.zeros((batch, 8), device=device, dtype=torch.float32),
    )

    draft_extra = asyncio.run(
        proposer.propose(model_inputs, in_extra, sampling_inputs, proposal_ctx=ProposalContext(cache_engine=object()))
    )
    agent = _make_spec_agent(num_spec, sampler, spec_cfg=spec_cfg)
    target_probs = torch.full((batch, num_spec + 1, vocab), 1e-6, device=device, dtype=torch.float32)
    target_probs[..., t0] = 0.2
    target_probs[..., t1] = 0.8
    target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True)
    _, captured_q = _run_verify_and_capture_draft_probs(
        agent, draft_extra, anchors, sampling_inputs, target_probs, device
    )
    _assert_two_token_behavior(sample_method, draft_extra.output_draft_token_ids, captured_q, t0=t0, t1=t1)


@pytest.mark.parametrize('sample_method', ['greedy', 'probabilistic'])
def test_dflash2_proposer_draft_sample_method(sampler_backend, sample_method):
    device, sampler = sampler_backend
    batch, num_spec, vocab = 64, 2, 12
    t0, t1 = 3, 8
    tied_logits = _make_tied_logits(batch, num_spec, vocab, t0, t1, device)

    sel_cfg = SimpleNamespace(hidden_size=8, vocab_size=vocab, dflash_config={'selector_rank': 4, 'selector_top_k': 4})
    selector = CandidateSelector(sel_cfg, dtype=torch.float32, device=device)
    with torch.no_grad():
        for p in selector.parameters():
            p.zero_()

    draft_model = SimpleNamespace(select_proposal=selector.select)
    spec_cfg = SimpleNamespace(
        method='dflash',
        num_speculative_tokens=num_spec,
        mask_token_id=11,
        enable_adaptive_verification=False,
        draft_sample_method=sample_method,
    )
    proposer = DFlash(spec_cfg, device=device)
    proposer.model = draft_model
    proposer._materialize_context = lambda *args, **kwargs: None
    proposer._forward = lambda query_inputs, cache_engine=None: {
        'hidden_states': torch.zeros((1, query_inputs.input_ids.numel(), 8), device=device, dtype=torch.float32),
    }
    proposer.get_logits = lambda masks: tied_logits.reshape(1, batch * num_spec, vocab)

    anchors = torch.zeros((batch,), device=device, dtype=torch.long)
    sampling_inputs = _make_sampling_inputs(batch, device)
    model_inputs = ModelInputs(
        input_ids=anchors.unsqueeze(0),
        seq_length=torch.ones((batch,), device=device, dtype=torch.long),
        history_lengths=torch.full((batch,), 3, device=device, dtype=torch.long),
        block_offsets=torch.zeros((batch, 1), device=device, dtype=torch.long),
        num_ignored_history=torch.zeros((batch,), device=device, dtype=torch.long),
        is_decoding=True,
        max_q_seqlen=1,
        max_kv_seqlen=4,
        sum_kv_seqlen=4 * batch,
    )
    in_extra = ARSpecExtraInputs(
        next_token_ids=anchors,
        target_hidden_states=torch.zeros((batch, 8), device=device, dtype=torch.float32),
    )

    draft_extra = asyncio.run(
        proposer.propose(model_inputs, in_extra, sampling_inputs, proposal_ctx=ProposalContext(cache_engine=object()))
    )
    # CandidateProposal validates query_history == history_lengths + context_lengths (3 + 1 == 4).
    agent = _make_spec_agent(num_spec, sampler, spec_cfg=spec_cfg)
    target_probs = torch.full((batch, num_spec + 1, vocab), 1e-6, device=device, dtype=torch.float32)
    target_probs[..., t0] = 0.2
    target_probs[..., t1] = 0.8
    target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True)
    _, captured_q = _run_verify_and_capture_draft_probs(
        agent, draft_extra, anchors, sampling_inputs, target_probs, device
    )
    # CandidateSelector orders tied candidates by torch.topk(sorted=True).
    expected_greedy = int(tied_logits[0, 0].topk(4, sorted=True).indices[0].item())
    assert expected_greedy in (t0, t1)
    _assert_two_token_behavior(
        sample_method,
        draft_extra.output_draft_token_ids,
        captured_q,
        t0=t0,
        t1=t1,
        greedy_token=expected_greedy,
        expect_dense_q_on_greedy=True,
    )


def test_probabilistic_draft_probs_preserve_target_marginal_in_rejection_sampling(sampler_backend):
    """Verify actual draft_probs [0.5, 0.5] yield target marginal [0.2, 0.8]
    and 0.4 acceptance rate on t0 (not greedy 0.2)."""
    device, sampler = sampler_backend
    batch, num_spec, vocab = 4096, 1, 8
    t0, t1 = 1, 5
    tied_logits = _make_tied_logits(batch, num_spec, vocab, t0, t1, device)

    spec_cfg = SimpleNamespace(
        method='dflash',
        num_speculative_tokens=num_spec,
        mask_token_id=7,
        enable_adaptive_verification=False,
        draft_sample_method='probabilistic',
    )
    proposer = DFlash(spec_cfg, device=device)
    proposer.model = SimpleNamespace()
    proposer._materialize_context = lambda *args, **kwargs: None
    proposer._forward = lambda query_inputs, cache_engine=None: {
        'hidden_states': torch.zeros((1, query_inputs.input_ids.numel(), 4), device=device, dtype=torch.float32),
    }
    proposer.get_logits = lambda masks: tied_logits.reshape(1, batch * num_spec, vocab)

    anchors = torch.zeros((batch,), device=device, dtype=torch.long)
    sampling_inputs = _make_sampling_inputs(batch, device)
    model_inputs = ModelInputs(
        input_ids=anchors.unsqueeze(0),
        seq_length=torch.ones((batch,), device=device, dtype=torch.long),
        history_lengths=torch.full((batch,), 4, device=device, dtype=torch.long),
        block_offsets=torch.zeros((batch, 1), device=device, dtype=torch.long),
        num_ignored_history=torch.zeros((batch,), device=device, dtype=torch.long),
        is_decoding=True,
        max_q_seqlen=1,
        max_kv_seqlen=5,
        sum_kv_seqlen=5 * batch,
    )
    in_extra = ARSpecExtraInputs(
        next_token_ids=anchors,
        target_hidden_states=torch.zeros((batch, 4), device=device, dtype=torch.float32),
    )
    draft_extra = asyncio.run(
        proposer.propose(model_inputs, in_extra, sampling_inputs, proposal_ctx=ProposalContext(cache_engine=object()))
    )

    agent = _make_spec_agent(num_spec, sampler, spec_cfg=spec_cfg)
    target_probs = torch.full((batch, num_spec + 1, vocab), 1e-9, device=device, dtype=torch.float32)
    target_probs[..., t0] = 0.2
    target_probs[..., t1] = 0.8
    target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True)
    result, _ = _run_verify_and_capture_draft_probs(
        agent, draft_extra, anchors, sampling_inputs, target_probs, device
    )

    # First-token marginal must match target [0.2, 0.8], and t0 draft acceptance rate must match 0.2 / 0.5 = 0.4.
    first_tok = result.output_token_ids[:, 0]
    p_t0 = float((first_tok == t0).float().mean().item())
    p_t1 = float((first_tok == t1).float().mean().item())
    assert abs(p_t0 - 0.2) < 0.03, f'expected target marginal P(t0)=0.2, got {p_t0:.4f}'
    assert abs(p_t1 - 0.8) < 0.03, f'expected target marginal P(t1)=0.8, got {p_t1:.4f}'

    t0_draft_mask = draft_extra.output_draft_token_ids[:, 0] == t0
    t0_accept_rate = float((result.num_rejected_tokens[t0_draft_mask] == 0).float().mean().item())
    assert abs(t0_accept_rate - 0.4) < 0.04, f'expected acceptance 0.2/0.5=0.4 on t0 drafts, got {t0_accept_rate:.4f}'
