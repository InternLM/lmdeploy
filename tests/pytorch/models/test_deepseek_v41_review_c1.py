# Copyright (c) OpenMMLab. All rights reserved.
"""Unit and CUDA regression tests for Phase C (PR #5533) Worker C1 fixes.

Covers:
- P0-2: ``logprobs=0`` returns ``(N, 1)`` sampled-token ``BatchedLogProbs``
  across non-packed, DFlash2 ``PackedVerificationLayout``, and DSpark AV
  ``VerificationLayout`` (greedy and random, decode and prefill).
- P1-3: AV RNG stream isolation for all AV methods (including DSpark AV)
  and prefill ``0x505246`` seed domain separation.
- P1-4: Single shared FP32-filtered speculative distribution for
  ``processed_logprobs`` and rejection/bonus sampling without duplicate
  full-vocab sorts or boundary-tie ``-inf`` mismatches.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from lmdeploy.pytorch.backends.default.multinomial_sampling import DefaultMultinomialSamplingImpl
from lmdeploy.pytorch.backends.default.rejection_sampling import DefaultRejectionSamplingImpl
from lmdeploy.pytorch.config import SpecDecodeConfig
from lmdeploy.pytorch.engine import logits_process as lp
from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs
from lmdeploy.pytorch.engine.model_agent.agent import BatchedLogProbs
from lmdeploy.pytorch.messages import SamplingParam
from lmdeploy.pytorch.model_inputs import ModelInputs
from lmdeploy.pytorch.models.deepseek_v41.dspark_av import (
    DSparkAdaptiveVerification,
    expand_sampling_inputs_packed,
    packed_rejection_sample,
    try_pure_greedy_rejection_sample,
)
from lmdeploy.pytorch.spec_decode.guided_spec_helper import GuidedSpecHelper
from lmdeploy.pytorch.spec_decode.packed_verification import VerificationLayout as PackedVerificationLayout
from lmdeploy.pytorch.spec_decode.reject_sampler import RejectionSampler
from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
from lmdeploy.pytorch.strategies.ar_spec import ARSpecStrategyFactory
from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


def _make_sampler(device: str) -> RejectionSampler:
    """Create a RejectionSampler backed by CUDA or portable torch ops."""
    if device == 'cuda':
        return RejectionSampler('cuda')
    sampler = RejectionSampler.__new__(RejectionSampler)
    torch.nn.Module.__init__(sampler)
    sampler._impl = DefaultRejectionSamplingImpl()
    return sampler


def _make_spec_agent(
    num_spec_tokens: int,
    *,
    logprobs_mode: str | None = 'processed_logprobs',
    device: str = 'cpu',
    adaptive_verification=None,
    packed_verification=None,
    enable_av_flag: bool = False,
) -> SpecModelAgent:
    """Construct a lightweight SpecModelAgent for unit testing."""
    agent = SpecModelAgent.__new__(SpecModelAgent)
    agent.num_spec_tokens = num_spec_tokens
    agent.specdecode_config = SpecDecodeConfig(
        model='',
        method='dspark',
        num_speculative_tokens=num_spec_tokens,
        enable_adaptive_verification=enable_av_flag,
    )
    agent.misc_config = SimpleNamespace(logprobs_mode=logprobs_mode)
    agent.guided_helper = GuidedSpecHelper(None)
    agent.rejection_sampler = _make_sampler(device)
    if adaptive_verification is not None:
        agent.adaptive_verification = adaptive_verification
    if packed_verification is not None:
        agent.packed_verification = packed_verification
    return agent


def _make_layout(layout_kind: str, verified_counts: list[int], num_spec: int, device: str):
    """Build None, PackedVerificationLayout, or DSpark AV
    VerificationLayout."""
    if layout_kind == 'none':
        return None
    verified = torch.tensor(verified_counts, dtype=torch.long, device=device)
    total = int(verified.sum().item()) + len(verified_counts)
    if layout_kind in ('packed_dflash', 'packed_dflash_anchors'):
        if layout_kind == 'packed_dflash_anchors':
            verified = torch.zeros(len(verified_counts), dtype=torch.long, device=device)
            total = len(verified_counts)
        return PackedVerificationLayout.build(verified, num_spec + 1, total)
    if layout_kind in ('dspark_av', 'dspark_av_anchors'):
        av = DSparkAdaptiveVerification(num_spec_tokens=num_spec, max_slots=max(8, len(verified_counts)), device=device)
        batch = len(verified_counts)
        slots = torch.arange(batch, dtype=torch.long, device=device)
        sched = torch.tensor(verified_counts, dtype=torch.int32, device=device)
        budget = 0 if layout_kind == 'dspark_av_anchors' else int(verified.sum().item())
        return av.build_layout(
            slots,
            sched,
            budget,
            exact_total_tokens=batch + budget,
            confidence_probs=torch.ones((batch, num_spec), dtype=torch.float32, device=device),
        )
    raise ValueError(f'Unknown layout_kind={layout_kind!r}')


def _make_decode_model_inputs(
    batch_size: int,
    num_spec: int,
    layout,
    device: str,
) -> ModelInputs:
    """Create decode ModelInputs matching rectangular or packed AV layout."""
    if layout is None:
        seq_lengths = torch.full((batch_size,), num_spec + 1, dtype=torch.long, device=device)
        total = batch_size * (num_spec + 1)
    else:
        q_seqlens = getattr(layout, 'q_seqlens', layout.verified + 1)
        seq_lengths = q_seqlens.to(dtype=torch.long, device=device)
        total = int(layout.rows.numel())
    return ModelInputs(
        input_ids=torch.zeros((1, total), dtype=torch.long, device=device),
        seq_length=seq_lengths,
        history_lengths=torch.full((batch_size,), 8, dtype=torch.long, device=device),
        block_offsets=torch.zeros((batch_size, 2), dtype=torch.int32, device=device),
        is_decoding=True,
        num_ignored_history=torch.zeros(batch_size, dtype=torch.long, device=device),
        max_q_seqlen=1 if (layout is not None and layout.anchors_only) else num_spec + 1,
        max_kv_seqlen=8 + num_spec + 1,
        sum_kv_seqlen=batch_size * (8 + num_spec + 1),
    )


def _patch_cpu_multinomial(monkeypatch, device: str) -> None:
    """Install portable multinomial sampling when running on CPU."""
    if device == 'cpu':
        monkeypatch.setattr(lp, '_multinomial_sampling', DefaultMultinomialSamplingImpl().forward)


# ---------------------------------------------------------------------------
# P0-2: logprobs=0 returns (N, 1) sampled-token logprob instead of None
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('layout_kind', ['none', 'packed_dflash', 'dspark_av'])
def test_p0_2_try_pure_greedy_skips_when_max_num_logprobs_zero(layout_kind):
    """Pure greedy fast path must bail out for max_num_logprobs >= 0."""
    batch_size, num_spec, vocab = 2, 3, 16
    verified = [2, 1]
    layout = _make_layout(layout_kind, verified, num_spec, 'cpu')
    agent = _make_spec_agent(num_spec, logprobs_mode='raw_logprobs', device='cpu')
    mi = _make_decode_model_inputs(batch_size, num_spec, layout, 'cpu')
    total_rows = batch_size * (num_spec + 1) if layout is None else int(layout.rows.numel())
    logits = torch.randn((total_rows, vocab), dtype=torch.float32)
    drafts = torch.randint(0, vocab, (batch_size, num_spec), dtype=torch.long)

    for num_lp in (0, 2):
        si = SamplingInputs(
            max_top_k=1,
            has_greedy=True,
            batch_size=batch_size,
            max_num_logprobs=num_lp,
            logits_processors=[None] * batch_size,
        )
        extra = ARSpecExtraInputs(
            target_logits=logits.clone(),
            output_draft_token_ids=drafts,
            verification_layout=layout,
        )
        assert try_pure_greedy_rejection_sample(agent, mi, extra, si, layout, {}) is None

    for num_lp in (-1, None):
        si = SamplingInputs(
            max_top_k=1,
            has_greedy=True,
            batch_size=batch_size,
            max_num_logprobs=num_lp,
            logits_processors=[None] * batch_size,
        )
        extra = ARSpecExtraInputs(
            target_logits=logits.clone(),
            output_draft_token_ids=drafts,
            verification_layout=layout,
        )
        fast = try_pure_greedy_rejection_sample(agent, mi, extra, si, layout, {})
        assert fast is not None
        assert fast.logprobs is None


@pytest.mark.parametrize(
    'layout_kind',
    ['none', 'packed_dflash', 'packed_dflash_anchors', 'dspark_av', 'dspark_av_anchors'],
)
@pytest.mark.parametrize('policy_kind', ['greedy', 'random'])
@pytest.mark.parametrize('logprobs_mode', ['raw_logprobs', 'processed_logprobs'])
def test_p0_2_spec_decode_logprobs_zero_shapes_and_values(monkeypatch, layout_kind, policy_kind, logprobs_mode):
    """Spec decode with max_num_logprobs == 0 returns (B*(K+1), 1)
    BatchedLogProbs."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _patch_cpu_multinomial(monkeypatch, device)

    batch_size, num_spec, vocab = 2, 3, 24
    verified = [0, 0] if layout_kind.endswith('_anchors') else [2, 1]
    layout = _make_layout(layout_kind, verified, num_spec, device)
    agent = _make_spec_agent(num_spec, logprobs_mode=logprobs_mode, device=device)
    mi = _make_decode_model_inputs(batch_size, num_spec, layout, device)
    total_rows = batch_size * (num_spec + 1) if layout is None else int(layout.rows.numel())

    gen = torch.Generator(device=device).manual_seed(1234)
    base_logits = torch.randn((total_rows, vocab), generator=gen, device=device, dtype=torch.float32)
    # Set draft token 0 on row 0 to match target argmax so we exercise both accepted and rejected positions.
    drafts = torch.randint(0, vocab, (batch_size, num_spec), generator=gen, device=device, dtype=torch.long)
    drafts[0, 0] = base_logits[0].argmax()
    drafts[0, 1] = (base_logits[1].argmax() + 1) % vocab if total_rows > 1 else 0

    is_greedy = policy_kind == 'greedy'
    common_kwargs = dict(
        max_top_k=1 if is_greedy else 0,
        has_greedy=is_greedy,
        batch_size=batch_size,
        logits_processors=[None] * batch_size,
        temperature=None if is_greedy else torch.full((batch_size,), 0.75, device=device),
        top_p=None if is_greedy else torch.full((batch_size,), 0.85, device=device),
        min_top_p=None if is_greedy else 0.85,
        random_seeds=None if is_greedy else torch.tensor([11, 29], dtype=torch.long, device=device),
        random_offsets=torch.tensor([3, 7], dtype=torch.long, device=device),
    )

    # 1) max_num_logprobs == 0 must skip _torch_topk in spec_agent and return (B*(K+1), 1).
    topk_calls = []
    orig_topk = lp._torch_topk

    def _spy_topk(*args, **kwargs):
        """Record top-k calls."""
        topk_calls.append(args[1])
        return orig_topk(*args, **kwargs)

    monkeypatch.setattr('lmdeploy.pytorch.spec_decode.spec_agent._torch_topk', _spy_topk)

    si_zero = SamplingInputs(max_num_logprobs=0, **common_kwargs)
    extra_zero = ARSpecExtraInputs(
        target_logits=base_logits.clone(),
        output_draft_token_ids=drafts,
        verification_layout=layout,
    )
    res_zero = asyncio.run(agent._rejection_sampling(mi, extra_zero, si_zero))
    assert topk_calls == [], f'_torch_topk should be skipped when max_num_logprobs == 0, got {topk_calls}'
    assert isinstance(res_zero.logprobs, BatchedLogProbs)
    expected_rows = batch_size * (num_spec + 1)
    assert res_zero.logprobs.vals.shape == (expected_rows, 1)
    assert res_zero.logprobs.indices.shape == (expected_rows, 1)
    assert res_zero.logprobs.indices.dtype == torch.int32

    # Compute exact reference per-live-row logprobs.
    if logprobs_mode == 'raw_logprobs':
        ref_row_lp = base_logits.log_softmax(dim=-1)
    else:
        if is_greedy:
            ref_row_lp = base_logits.log_softmax(dim=-1, dtype=torch.float32)
        else:
            ref_scores = base_logits / 0.75
            ref_policy = SamplingInputs(
                batch_size=total_rows,
                max_top_k=0,
                top_p=torch.full((total_rows,), 0.85, device=device),
                min_top_p=0.85,
            )
            ref_row_lp = FusedLogitsProcessor(ref_policy).processed_logprobs(ref_scores)

    restore = (
        torch.arange(expected_rows, device=device).view(batch_size, num_spec + 1)
        if layout is None
        else layout.restore
    )
    for b in range(batch_size):
        accepted = int((num_spec + 1) - res_zero.num_rejected_tokens[b].item())
        assert 1 <= accepted <= (num_spec + 1 if layout is None else verified[b] + 1)
        for j in range(num_spec + 1):
            flat_idx = b * (num_spec + 1) + j
            tok = int(res_zero.output_token_ids[b, j].item())
            if j < accepted:
                assert tok >= 0
                assert int(res_zero.logprobs.indices[flat_idx, 0].item()) == tok
                live_row = int(restore[b, j].item())
                expected_val = ref_row_lp[live_row, tok]
                torch.testing.assert_close(res_zero.logprobs.vals[flat_idx, 0], expected_val, rtol=1e-5, atol=1e-5)
                if logprobs_mode == 'processed_logprobs':
                    assert torch.isfinite(res_zero.logprobs.vals[flat_idx, 0])
            else:
                assert tok == -1
                assert int(res_zero.logprobs.indices[flat_idx, 0].item()) == -1
                assert res_zero.logprobs.vals[flat_idx, 0].isneginf()

    # 2) max_num_logprobs == -1 still returns None.
    si_neg = SamplingInputs(max_num_logprobs=-1, **common_kwargs)
    extra_neg = ARSpecExtraInputs(
        target_logits=base_logits.clone(),
        output_draft_token_ids=drafts,
        verification_layout=layout,
    )
    res_neg = asyncio.run(agent._rejection_sampling(mi, extra_neg, si_neg))
    assert res_neg.logprobs is None

    # 3) max_num_logprobs == 2 returns (B*(K+1), 3).
    si_two = SamplingInputs(max_num_logprobs=2, **common_kwargs)
    extra_two = ARSpecExtraInputs(
        target_logits=base_logits.clone(),
        output_draft_token_ids=drafts,
        verification_layout=layout,
    )
    res_two = asyncio.run(agent._rejection_sampling(mi, extra_two, si_two))
    assert isinstance(res_two.logprobs, BatchedLogProbs)
    assert res_two.logprobs.vals.shape == (expected_rows, 3)
    assert res_two.logprobs.indices.shape == (expected_rows, 3)
    assert topk_calls == [2]


@pytest.mark.parametrize('policy_kind', ['greedy', 'random'])
def test_p0_2_prefill_logprobs_zero_returns_n_by_1(monkeypatch, policy_kind):
    """Prefill with max_num_logprobs == 0 returns (B, 1) BatchedLogProbs."""
    _patch_cpu_multinomial(monkeypatch, 'cpu')
    batch_size, vocab = 2, 16
    agent = _make_spec_agent(num_spec_tokens=3, logprobs_mode='processed_logprobs', device='cpu')
    mi = ModelInputs(
        input_ids=torch.zeros((1, 6), dtype=torch.long),
        seq_length=torch.tensor([3, 3], dtype=torch.long),
        history_lengths=torch.zeros(batch_size, dtype=torch.long),
        block_offsets=torch.zeros((batch_size, 1), dtype=torch.int32),
        is_decoding=False,
        num_ignored_history=torch.zeros(batch_size, dtype=torch.long),
        max_q_seqlen=3,
        max_kv_seqlen=3,
        sum_kv_seqlen=6,
    )
    logits = torch.randn((batch_size, vocab), generator=torch.Generator().manual_seed(77))
    is_greedy = policy_kind == 'greedy'
    si = SamplingInputs(
        max_top_k=1 if is_greedy else 0,
        has_greedy=is_greedy,
        batch_size=batch_size,
        max_num_logprobs=0,
        logits_processors=[None] * batch_size,
        top_p=None if is_greedy else torch.full((batch_size,), 0.8),
        min_top_p=None if is_greedy else 0.8,
        random_seeds=None if is_greedy else torch.tensor([5, 9], dtype=torch.long),
        random_offsets=torch.zeros(batch_size, dtype=torch.long),
    )
    res = asyncio.run(agent._rejection_sampling(mi, ARSpecExtraInputs(target_logits=logits.clone()), si))
    assert isinstance(res.logprobs, BatchedLogProbs)
    assert res.logprobs.vals.shape == (batch_size, 1)
    assert res.logprobs.indices.shape == (batch_size, 1)
    assert torch.equal(res.logprobs.indices[:, 0].long(), res.next_token_ids)
    assert torch.isfinite(res.logprobs.vals).all()


# ---------------------------------------------------------------------------
# P1-3: AV RNG stream isolation for all AV methods (including DSpark AV)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('method', ['dspark', 'dflash'])
@pytest.mark.parametrize('enable_av', [False, True])
def test_p1_3_strategy_factory_sets_av_dist_config_for_all_av_methods(method, enable_av):
    """ARSpecStrategyFactory enables AV RNG stream isolation for DSpark AV and
    DFlash AV."""
    model_cfg = SimpleNamespace(bos_token_id=0)
    dist_cfg = SimpleNamespace(dp=2, dp_rank=1)
    spec_cfg = SimpleNamespace(
        method=method,
        num_speculative_tokens=5,
        enable_adaptive_verification=enable_av,
        dist_config=dist_cfg,
    )
    strategy = ARSpecStrategyFactory(model_cfg, spec_cfg).build_sampling_strategy()
    if enable_av:
        assert strategy.av_dist_config is dist_cfg
    else:
        assert strategy.av_dist_config is None


@pytest.mark.parametrize('av_attr', ['adaptive_verification', 'packed_verification', None])
def test_p1_3_prefill_xors_random_seeds_for_dspark_and_dflash_av(monkeypatch, av_attr):
    """Prefill applies random_seeds ^ 0x505246 when adaptive_verification is
    set."""
    av_obj = DSparkAdaptiveVerification(num_spec_tokens=3, max_slots=8, device='cpu') if av_attr else None
    agent = _make_spec_agent(
        num_spec_tokens=3,
        logprobs_mode=None,
        device='cpu',
        adaptive_verification=av_obj if av_attr == 'adaptive_verification' else None,
        packed_verification=object() if av_attr == 'packed_verification' else None,
        enable_av_flag=False,
    )
    captured_seeds = []

    def _capture_sampling(proc, scores):
        """Capture effective prefill random_seeds passed into sampling."""
        captured_seeds.append(proc.sampling_inputs.random_seeds.clone())
        return scores.argmax(dim=-1)

    monkeypatch.setattr(FusedLogitsProcessor, 'sampling', _capture_sampling)
    base_seeds = torch.tensor([42 | (1 << 32), 42 | (2 << 32)], dtype=torch.long)
    sampling = SamplingInputs(
        max_top_k=0,
        batch_size=2,
        max_num_logprobs=-1,
        random_seeds=base_seeds.clone(),
        random_offsets=torch.tensor([10, 12], dtype=torch.long),
        logits_processors=[None, None],
    )
    inputs = SimpleNamespace(
        is_dummy=False,
        is_decoding=False,
        is_chunk=False,
        seq_length=torch.tensor([10, 12], dtype=torch.long),
    )
    extra = ARSpecExtraInputs(target_logits=torch.randn((2, 8)))
    asyncio.run(agent._rejection_sampling(inputs, extra, sampling))

    assert len(captured_seeds) == 1
    # Caller's sampling_inputs must remain unmutated so proposer retains the base key.
    assert torch.equal(sampling.random_seeds, base_seeds)
    if av_attr is not None:
        assert torch.equal(captured_seeds[0], base_seeds ^ 0x505246)
    else:
        assert torch.equal(captured_seeds[0], base_seeds)


def test_p1_3_dspark_av_stream_isolation_prevents_cross_request_shift():
    """Sharing base random_seed under DSpark AV isolates per-request RNG
    streams across dynamic AV budgets."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_cfg = SimpleNamespace(bos_token_id=0)
    dist_cfg = SimpleNamespace(dp=1, dp_rank=0)
    spec_cfg = SimpleNamespace(
        method='dspark',
        num_speculative_tokens=4,
        enable_adaptive_verification=True,
        dist_config=dist_cfg,
    )
    strategy = ARSpecStrategyFactory(model_cfg, spec_cfg).build_sampling_strategy()
    seq_a = SimpleNamespace(
        seq_id=101,
        num_valid_ids=16,
        num_new_tokens=0,
        session=SimpleNamespace(session_id=1),
        sampling_param=SamplingParam(top_k=0, top_p=1.0, temperature=1.0, random_seed=42),
    )
    seq_b = SimpleNamespace(
        seq_id=202,
        num_valid_ids=16,
        num_new_tokens=0,
        session=SimpleNamespace(session_id=2),
        sampling_param=SamplingParam(top_k=0, top_p=1.0, temperature=1.0, random_seed=42),
    )

    si_ab = strategy.make_sampling_inputs([seq_a, seq_b]).to_device(device)
    si_b_only = strategy.make_sampling_inputs([seq_b]).to_device(device)

    # Distinct per-request upper-32-bit streams even with identical base random_seed=42.
    assert (si_ab.random_seeds & 0xffffffff).tolist() == [42, 42]
    assert int(si_ab.random_seeds[0].item()) != int(si_ab.random_seeds[1].item())
    assert int(si_b_only.random_seeds[0].item()) == int(si_ab.random_seeds[1].item())

    # Run DSpark AV packed_rejection_sample with different dynamic AV budgets for Request A (0 vs 4)
    # while Request B keeps verified=2. Request B's sampled draw must be identical in all cases.
    num_spec, vocab = 4, 32
    gen = torch.Generator(device=device).manual_seed(9001)
    dense_logits = torch.randn((2, num_spec + 1, vocab), generator=gen, device=device, dtype=torch.float32)
    drafts = torch.randint(0, vocab, (2, num_spec), generator=gen, device=device, dtype=torch.long)
    impl = _make_sampler(device)._impl

    b_results = []
    for verified_a in (0, 2, 4):
        layout = _make_layout('dspark_av', [verified_a, 2], num_spec, device)
        packed_logits = dense_logits[layout.rows, layout.columns]
        expanded = expand_sampling_inputs_packed(si_ab, layout, draft_token_ids=drafts)
        if device == 'cpu':
            torch.manual_seed(777)
        out, rej, nxt = packed_rejection_sample(impl, packed_logits, drafts, expanded, None, layout, si_ab)
        b_results.append((out[1].clone(), rej[1].clone(), nxt[1].clone()))

    # Compare against running Request B solo (same seed stream, verified=2).
    if device == 'cuda':
        # On CUDA, Philox is stateless per-(seed, offset) so solo B matches batched B identically.
        layout_b = _make_layout('dspark_av', [2], num_spec, device)
        packed_b = dense_logits[1:2][layout_b.rows, layout_b.columns]
        expanded_b = expand_sampling_inputs_packed(si_b_only, layout_b, draft_token_ids=drafts[1:2])
        out_b, rej_b, nxt_b = packed_rejection_sample(
            impl, packed_b, drafts[1:2], expanded_b, None, layout_b, si_b_only
        )
        for out_row, rej_row, nxt_row in b_results:
            assert torch.equal(out_row, out_b[0])
            assert torch.equal(rej_row, rej_b[0])
            assert torch.equal(nxt_row, nxt_b[0])
    else:
        for out_row, rej_row, nxt_row in b_results[1:]:
            assert torch.equal(out_row, b_results[0][0])
            assert torch.equal(rej_row, b_results[0][1])
            assert torch.equal(nxt_row, b_results[0][2])


# ---------------------------------------------------------------------------
# P1-4: Shared FP32-filtered speculative distribution for processed_logprobs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'layout_kind',
    ['none', 'packed_dflash', 'packed_dflash_anchors', 'dspark_av', 'dspark_av_anchors'],
)
@pytest.mark.parametrize('max_num_logprobs', [0, 2])
@pytest.mark.parametrize('filter_mode', ['top_p', 'min_p', 'mixed_greedy_random'])
def test_p1_4_single_sort_shared_distribution_bf16_boundary_ties(
    monkeypatch,
    layout_kind,
    max_num_logprobs,
    filter_mode,
):
    """BF16 tight top_p/min_p boundary ties sort once and never emit -inf
    processed_logprobs."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _patch_cpu_multinomial(monkeypatch, device)

    batch_size, num_spec, vocab = 2, 3, 256
    verified = [0, 0] if layout_kind.endswith('_anchors') else [3, 1]
    layout = _make_layout(layout_kind, verified, num_spec, device)
    agent = _make_spec_agent(num_spec, logprobs_mode='processed_logprobs', device=device)
    mi = _make_decode_model_inputs(batch_size, num_spec, layout, device)
    total_rows = batch_size * (num_spec + 1) if layout is None else int(layout.rows.numel())

    # Craft BF16 logits with tight probability ties right at the top_p / min_p boundary.
    logits = torch.full((total_rows, vocab), -12.0, dtype=torch.bfloat16, device=device)
    # 16 tied tokens near top so top_p=0.5 / min_p=0.95 sits squarely on an exact tie boundary.
    logits[:, :16] = 2.0
    logits[:, 16:32] = 1.984375  # 1 BF16 ULP below 2.0
    if filter_mode == 'mixed_greedy_random':
        # Row 0 is greedy with exact tied maxima at indices 0 and 1 -> argmax must pick 0.
        row0_mask = (
            torch.arange(total_rows, device=device) < (num_spec + 1)
            if layout is None
            else (layout.rows == 0)
        )
        logits[row0_mask, :2] = 6.0

    # Include draft tokens both inside and outside the tight nucleus to test acceptance + recovery + bonus.
    drafts = torch.tensor([[0, 0, 5], [20, 4, 25]], dtype=torch.long, device=device)

    if filter_mode == 'top_p':
        si = SamplingInputs(
            batch_size=batch_size,
            max_top_k=0,
            has_greedy=False,
            top_p=torch.full((batch_size,), 0.5, dtype=torch.float32, device=device),
            min_top_p=0.5,
            max_num_logprobs=max_num_logprobs,
            random_seeds=torch.tensor([101, 202], dtype=torch.long, device=device),
            random_offsets=torch.tensor([5, 13], dtype=torch.long, device=device),
            logits_processors=[None, None],
        )
    elif filter_mode == 'min_p':
        si = SamplingInputs(
            batch_size=batch_size,
            max_top_k=0,
            has_greedy=False,
            min_p=torch.full((batch_size,), 0.99, dtype=torch.float32, device=device),
            max_num_logprobs=max_num_logprobs,
            random_seeds=torch.tensor([303, 404], dtype=torch.long, device=device),
            random_offsets=torch.tensor([7, 19], dtype=torch.long, device=device),
            logits_processors=[None, None],
        )
    else:
        si = SamplingInputs(
            batch_size=batch_size,
            max_top_k=0,
            has_greedy=True,
            top_k=torch.tensor([1, 0], dtype=torch.long, device=device),
            top_p=torch.tensor([1.0, 0.5], dtype=torch.float32, device=device),
            min_top_p=0.5,
            min_p=torch.tensor([0.0, 0.99], dtype=torch.float32, device=device),
            max_num_logprobs=max_num_logprobs,
            random_seeds=torch.tensor([505, 606], dtype=torch.long, device=device),
            random_offsets=torch.tensor([11, 23], dtype=torch.long, device=device),
            logits_processors=[None, None],
        )

    # Spy on sorting and filtering methods to verify single-pass filtering (no second sort).
    sort_calls = []
    filter_logits_calls = []
    filter_spec_calls = []

    orig_sort = FusedLogitsProcessor._sort_logits
    orig_filter_logits = FusedLogitsProcessor.filter_logits
    orig_filter_spec = FusedLogitsProcessor.filter_spec_logits

    def _spy_sort(self, x):
        """Record sort invocations."""
        sort_calls.append(tuple(x.shape))
        return orig_sort(self, x)

    def _spy_filter_logits(self, x):
        """Record filter_logits invocations."""
        filter_logits_calls.append(tuple(x.shape))
        return orig_filter_logits(self, x)

    def _spy_filter_spec(self, x, bonus_inputs):
        """Record filter_spec_logits invocations."""
        filter_spec_calls.append(tuple(x.shape))
        return orig_filter_spec(self, x, bonus_inputs)

    monkeypatch.setattr(FusedLogitsProcessor, '_sort_logits', _spy_sort)
    monkeypatch.setattr(FusedLogitsProcessor, 'filter_logits', _spy_filter_logits)
    monkeypatch.setattr(FusedLogitsProcessor, 'filter_spec_logits', _spy_filter_spec)

    extra = ARSpecExtraInputs(
        target_logits=logits.clone(),
        output_draft_token_ids=drafts,
        verification_layout=layout,
    )
    res = asyncio.run(agent._rejection_sampling(mi, extra, si))

    assert len(sort_calls) == 1, f'Expected exactly 1 full-vocab sort, got {sort_calls}'
    assert filter_logits_calls == [], f'filter_logits must not run again on prefiltered path, got {filter_logits_calls}'
    assert filter_spec_calls == [], f'filter_spec_logits must not run on prefiltered logits, got {filter_spec_calls}'

    # Verify reported logprobs shape, finiteness, and exact match with single-pass filtered distribution.
    assert isinstance(res.logprobs, BatchedLogProbs)
    assert res.logprobs.vals.shape == (batch_size * (num_spec + 1), 1 + max_num_logprobs)
    assert res.logprobs.indices.shape == (batch_size * (num_spec + 1), 1 + max_num_logprobs)

    # Compute exact reference filtered distribution without spies interfering.
    monkeypatch.setattr(FusedLogitsProcessor, '_sort_logits', orig_sort)
    monkeypatch.setattr(FusedLogitsProcessor, 'filter_logits', orig_filter_logits)
    if layout is None:
        from lmdeploy.pytorch.spec_decode.spec_agent import _expand_sampling_inputs
        expanded_ref = _expand_sampling_inputs(si, num_spec + 1)
    elif isinstance(layout, PackedVerificationLayout):
        from lmdeploy.pytorch.spec_decode.spec_agent import _expand_sampling_inputs
        expanded_ref = _expand_sampling_inputs(si, num_spec + 1, layout)
    else:
        expanded_ref = expand_sampling_inputs_packed(si, layout, draft_token_ids=drafts)
    ref_filtered, ref_logprobs = FusedLogitsProcessor(expanded_ref).filter_and_processed_logprobs(logits.clone())

    restore = (
        torch.arange(batch_size * (num_spec + 1), device=device).view(batch_size, num_spec + 1)
        if layout is None
        else layout.restore
    )
    for b in range(batch_size):
        accepted = int((num_spec + 1) - res.num_rejected_tokens[b].item())
        assert accepted >= 1
        for j in range(num_spec + 1):
            flat_idx = b * (num_spec + 1) + j
            tok = int(res.output_token_ids[b, j].item())
            if j < accepted:
                live_row = int(restore[b, j].item())
                lp_val = res.logprobs.vals[flat_idx, 0]
                assert torch.isfinite(lp_val), f'Emitted token {tok} at ({b},{j}) got non-finite logprob {lp_val}'
                assert ref_filtered[live_row, tok] > -float('inf')
                torch.testing.assert_close(lp_val, ref_logprobs[live_row, tok], rtol=1e-5, atol=1e-5)
                assert int(res.logprobs.indices[flat_idx, 0].item()) == tok
                if filter_mode == 'mixed_greedy_random' and b == 0:
                    # Greedy row tied at indices 0 and 1 must always choose lowest index 0.
                    assert tok == 0
                    expected_greedy_lp = logits[live_row].log_softmax(dim=-1, dtype=torch.float32)[0]
                    torch.testing.assert_close(lp_val, expected_greedy_lp, rtol=1e-5, atol=1e-5)
            else:
                assert tok == -1
                assert (res.logprobs.indices[flat_idx] == -1).all()
                assert res.logprobs.vals[flat_idx].isneginf().all()


@cuda
def test_p1_4_bf16_large_vocab_bypasses_duplicate_try_spec_topp_and_keeps_fast_path(monkeypatch):
    """Large-vocab BF16 processed_logprobs sorts once and skips try_spec_topp;
    non-logprobs keeps fast path."""
    batch_size, num_spec, vocab = 2, 3, 65536
    mi = _make_decode_model_inputs(batch_size, num_spec, None, 'cuda')
    logits = torch.full((batch_size * (num_spec + 1), vocab), -float('inf'), dtype=torch.bfloat16, device='cuda')
    # Exact tie across 2048 tokens with top_p=0.5 sits right on the boundary.
    logits[:, :2048] = 0.0
    drafts = torch.full((batch_size, num_spec), 1024, dtype=torch.long, device='cuda')

    sort_calls = []
    spec_filter_calls = []
    orig_sort = FusedLogitsProcessor._sort_logits
    orig_spec = FusedLogitsProcessor.filter_spec_logits

    def _spy_sort(self, x):
        """Record sort invocations."""
        sort_calls.append(tuple(x.shape))
        return orig_sort(self, x)

    def _spy_spec(self, x, bonus_inputs):
        """Record filter_spec_logits invocations."""
        spec_filter_calls.append(tuple(x.shape))
        return orig_spec(self, x, bonus_inputs)

    monkeypatch.setattr(FusedLogitsProcessor, '_sort_logits', _spy_sort)
    monkeypatch.setattr(FusedLogitsProcessor, 'filter_spec_logits', _spy_spec)

    # 1) processed_logprobs + max_num_logprobs=0 -> single sort, no filter_spec_logits, finite logprobs.
    agent_lp = _make_spec_agent(num_spec, logprobs_mode='processed_logprobs', device='cuda')
    si_lp = SamplingInputs(
        batch_size=batch_size,
        max_top_k=0,
        top_p=torch.full((batch_size,), 0.5, dtype=torch.float32, device='cuda'),
        min_top_p=0.5,
        max_num_logprobs=0,
        random_seeds=torch.tensor([17, 23], dtype=torch.long, device='cuda'),
        random_offsets=torch.tensor([0, 4], dtype=torch.long, device='cuda'),
        logits_processors=[None, None],
    )
    res_lp = asyncio.run(
        agent_lp._rejection_sampling(
            mi,
            ARSpecExtraInputs(target_logits=logits.clone(), output_draft_token_ids=drafts),
            si_lp,
        )
    )
    assert len(sort_calls) == 1
    assert spec_filter_calls == []
    assert res_lp.logprobs is not None
    assert res_lp.logprobs.vals.shape == (batch_size * (num_spec + 1), 1)
    valid_mask = res_lp.output_token_ids.flatten() >= 0
    assert torch.isfinite(res_lp.logprobs.vals[valid_mask, 0]).all()

    # 2) max_num_logprobs=-1 (no logprobs) -> preserves existing filter_spec_logits fast path.
    sort_calls.clear()
    spec_filter_calls.clear()
    agent_fast = _make_spec_agent(num_spec, logprobs_mode=None, device='cuda')
    si_fast = SamplingInputs(
        batch_size=batch_size,
        max_top_k=0,
        top_p=torch.full((batch_size,), 0.5, dtype=torch.float32, device='cuda'),
        min_top_p=0.5,
        max_num_logprobs=-1,
        random_seeds=torch.tensor([17, 23], dtype=torch.long, device='cuda'),
        random_offsets=torch.tensor([0, 4], dtype=torch.long, device='cuda'),
        logits_processors=[None, None],
    )
    res_fast = asyncio.run(
        agent_fast._rejection_sampling(
            mi,
            ARSpecExtraInputs(target_logits=logits.clone(), output_draft_token_ids=drafts),
            si_fast,
        )
    )
    assert res_fast.logprobs is None
    assert len(spec_filter_calls) == 1


@pytest.mark.parametrize('is_decoding', [True, False])
def test_p1_4_guided_processed_logprobs_sorts_once_after_mask(monkeypatch, is_decoding):
    """Guided decode and prefill defer filtering until after bitmask and sort
    once."""
    _patch_cpu_multinomial(monkeypatch, 'cpu')
    batch_size, num_spec, vocab = 2, 2, 32
    agent = _make_spec_agent(num_spec, logprobs_mode='processed_logprobs', device='cpu')

    async def _apply_serial(scores_3d, processors, drafts, k):
        """Apply synthetic serial bitmask restricting row 0 to tokens 4..7."""
        mask = torch.ones(vocab, dtype=torch.bool)
        mask[4:8] = False
        scores_3d[0, :, mask] = -float('inf')

    async def _prepare_bitmask(logits, processors):
        """Return synthetic guided bitmask handle."""
        return processors

    def _apply_bitmask(logits, bitmask):
        """Apply synthetic prefill bitmask restricting row 0 to tokens 4..7."""
        mask = torch.ones(vocab, dtype=torch.bool)
        mask[4:8] = False
        logits[0, mask] = -float('inf')

    agent.guided_helper = SimpleNamespace(
        cleanup_sessions=lambda _: None,
        get_processors=lambda ctx, rf: {0: object()},
        apply_serial_bitmask=_apply_serial,
        prepare_bitmask=_prepare_bitmask,
        apply_bitmask=_apply_bitmask,
        accept_rejection_sampled_tokens=AsyncMock(),
    )

    sort_calls = []
    orig_sort = FusedLogitsProcessor._sort_logits

    def _spy_sort(self, x):
        """Record sort invocations."""
        sort_calls.append(tuple(x.shape))
        return orig_sort(self, x)

    monkeypatch.setattr(FusedLogitsProcessor, '_sort_logits', _spy_sort)

    total_rows = batch_size * (num_spec + 1) if is_decoding else batch_size
    logits = torch.full((total_rows, vocab), -4.0, dtype=torch.float32)
    # Give high logit to token 0 (disallowed by grammar on row 0) and tight ties on 4..7.
    logits[:, 0] = 10.0
    logits[:, 4:8] = 2.0
    drafts = torch.tensor([[4, 5], [0, 0]], dtype=torch.long)

    mi = ModelInputs(
        input_ids=torch.zeros((1, total_rows), dtype=torch.long),
        seq_length=torch.full((batch_size,), num_spec + 1 if is_decoding else 1, dtype=torch.long),
        history_lengths=torch.full((batch_size,), 4, dtype=torch.long),
        block_offsets=torch.zeros((batch_size, 1), dtype=torch.int32),
        is_decoding=is_decoding,
        num_ignored_history=torch.zeros(batch_size, dtype=torch.long),
        max_q_seqlen=num_spec + 1 if is_decoding else 1,
        max_kv_seqlen=4 + (num_spec + 1 if is_decoding else 1),
        sum_kv_seqlen=batch_size * 5,
    )
    si = SamplingInputs(
        batch_size=batch_size,
        max_top_k=0,
        top_p=torch.full((batch_size,), 0.6),
        min_top_p=0.6,
        max_num_logprobs=0,
        random_seeds=torch.tensor([7, 13], dtype=torch.long),
        random_offsets=torch.tensor([1, 2], dtype=torch.long),
        logits_processors=[None, None],
        response_formats=({'type': 'json_schema'}, None),
    )
    extra = ARSpecExtraInputs(
        target_logits=logits.clone(),
        output_draft_token_ids=drafts if is_decoding else None,
    )
    res = asyncio.run(agent._rejection_sampling(mi, extra, si))

    assert len(sort_calls) == 1, f'Expected single post-grammar sort, got {sort_calls}'
    assert isinstance(res.logprobs, BatchedLogProbs)
    assert res.logprobs.vals.shape == (total_rows, 1)
    # Row 0's emitted tokens must all respect the grammar mask (in 4..7) and have finite logprobs.
    row0_tokens = res.output_token_ids[0]
    valid_row0 = row0_tokens[row0_tokens >= 0]
    assert valid_row0.numel() >= 1
    assert ((valid_row0 >= 4) & (valid_row0 < 8)).all()
    valid_flat = res.output_token_ids.flatten() >= 0
    assert torch.isfinite(res.logprobs.vals[valid_flat, 0]).all()


def test_p1_4_dspark_av_legacy_backend_prefiltered_skips_refilter(monkeypatch):
    """Legacy backends (supports_target_row_map=False) also skip re-filtering
    when prefiltered=True."""
    _patch_cpu_multinomial(monkeypatch, 'cpu')
    batch_size, num_spec, vocab = 2, 3, 24
    layout = _make_layout('dspark_av', [2, 1], num_spec, 'cpu')
    logits = torch.full((int(layout.rows.numel()), vocab), -8.0, dtype=torch.float32)
    logits[:, :8] = 2.0
    drafts = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long)

    si = SamplingInputs(
        batch_size=batch_size,
        max_top_k=0,
        has_greedy=True,
        top_k=torch.tensor([1, 0], dtype=torch.long),
        top_p=torch.tensor([1.0, 0.5], dtype=torch.float32),
        min_top_p=0.5,
        random_seeds=torch.tensor([31, 37], dtype=torch.long),
        random_offsets=torch.tensor([2, 6], dtype=torch.long),
    )
    expanded = expand_sampling_inputs_packed(si, layout, draft_token_ids=drafts)
    filtered, raw_lp = FusedLogitsProcessor(expanded).filter_and_processed_logprobs(logits.clone())

    def _forbid_filter(*args, **kwargs):
        """Fail if re-sorting or re-filtering is attempted."""
        raise AssertionError('prefiltered=True must not re-filter or re-sort')

    monkeypatch.setattr(FusedLogitsProcessor, '_sort_logits', _forbid_filter)
    monkeypatch.setattr(FusedLogitsProcessor, 'filter_logits', _forbid_filter)

    impl = DefaultRejectionSamplingImpl()
    impl.supports_target_row_map = False
    out, rej, nxt = packed_rejection_sample(
        impl, filtered, drafts, expanded, None, layout, si, prefiltered=True, prefiltered_sorted=None
    )
    assert out.shape == (batch_size, num_spec + 1)
    assert (nxt >= 0).all()
    for b in range(batch_size):
        accepted = int((num_spec + 1) - rej[b].item())
        for j in range(accepted):
            tok = int(out[b, j].item())
            live_row = int(layout.restore[b, j].item())
            assert torch.isfinite(raw_lp[live_row, tok])


# ---------------------------------------------------------------------------
# Audit #2: EngineLoop emits logprobs for num_logprobs == 0
# ---------------------------------------------------------------------------


def test_audit_2_engine_loop_emits_logprobs_for_zero_and_skips_negative():
    """EngineLoop._make_infer_outputs forwards sampled-token logprobs for
    num_logprobs == 0 while keeping num_logprobs == -1 disabled."""
    from lmdeploy.pytorch.engine.engine_loop import EngineLoop
    from lmdeploy.pytorch.engine.model_agent.agent import BatchedOutputs
    from lmdeploy.pytorch.messages import MessageStatus

    def _make_msg(session_id: int, num_logprobs: int, generated: list[int]):
        """Construct a minimal running sequence stub for EngineLoop."""
        resp = SimpleNamespace(_input_logprobs=None, data=None, first_token_timestamp=None)
        return SimpleNamespace(
            session_id=session_id,
            status=MessageStatus.RUNNING,
            num_token_ids=len(generated),
            generated_ids=generated,
            resp=resp,
            resp_cache=False,
            sampling_param=SimpleNamespace(num_logprobs=num_logprobs),
            cached_tokens=0,
            remote_prefill_cached_tokens=None,
            prefill_trace=None,
            engine_events=[],
            routed_experts=None,
            return_ce_loss=False,
            return_logits=False,
        )

    loop = EngineLoop.__new__(EngineLoop)
    loop.seq_strategy = SimpleNamespace(update_running=lambda **kwargs: None)
    loop.scheduler = SimpleNamespace(cache_routed_experts=lambda running: None)
    loop.config = SimpleNamespace(num_speculative_tokens=2, enable_metrics=False)

    # Mixed batch: num_logprobs in [-1, 0, 2] with width=3 tokens per seq and 1+2=3 logprob columns.
    msgs = [
        _make_msg(1, -1, [10, 11]),
        _make_msg(2, 0, [20, 21]),
        _make_msg(3, 2, [30, 31]),
    ]
    vals = torch.tensor(
        [
            [-0.1, -0.2, -0.3],
            [-0.4, -0.5, -0.6],
            [-float('inf'), -float('inf'), -float('inf')],
            [-1.1, -1.2, -1.3],
            [-1.4, -1.5, -1.6],
            [-float('inf'), -float('inf'), -float('inf')],
            [-2.1, -2.2, -2.3],
            [-2.4, -2.5, -2.6],
            [-float('inf'), -float('inf'), -float('inf')],
        ],
        dtype=torch.float32,
    )
    indices = torch.tensor(
        [
            [10, 1, 2],
            [11, 3, 4],
            [-1, -1, -1],
            [20, 5, 6],
            [21, 7, 8],
            [-1, -1, -1],
            [30, 9, 10],
            [31, 11, 12],
            [-1, -1, -1],
        ],
        dtype=torch.int32,
    )
    batched = BatchedOutputs(
        next_token_ids=torch.tensor([[10, 11, -1], [20, 21, -1], [30, 31, -1]]),
        stopped=torch.tensor([False, False, False]),
        stop_pos=torch.tensor([-1, -1, -1]),
        logprobs=BatchedLogProbs(vals=vals, indices=indices),
    )
    outputs = loop._make_infer_outputs(batched, msgs, None, None)

    assert outputs[1].logprobs is None
    assert len(outputs[2].logprobs) == 2
    assert [len(v) for v, _ in outputs[2].logprobs] == [1, 1]
    assert [idx for _, idx in outputs[2].logprobs] == [[20], [21]]
    assert outputs[2].logprobs[0][0][0] == pytest.approx(-1.1)
    assert outputs[2].logprobs[1][0][0] == pytest.approx(-1.4)

    assert len(outputs[3].logprobs) == 2
    assert [len(v) for v, _ in outputs[3].logprobs] == [3, 3]
    assert [idx for _, idx in outputs[3].logprobs] == [[30, 9, 10], [31, 11, 12]]

    # Solo num_logprobs == 0 batch with (N, 1) BatchedLogProbs also works end-to-end.
    solo_msg = _make_msg(9, 0, [42])
    solo_out = loop._make_infer_outputs(
        BatchedOutputs(
            next_token_ids=torch.tensor([[42, -1, -1]]),
            stopped=torch.tensor([False]),
            stop_pos=torch.tensor([-1]),
            logprobs=BatchedLogProbs(
                vals=torch.tensor([[-0.25], [-float('inf')], [-float('inf')]]),
                indices=torch.tensor([[42], [-1], [-1]], dtype=torch.int32),
            ),
        ),
        [solo_msg],
        None,
        None,
    )
    assert solo_out[9].logprobs == [[[-0.25], [42]]]


# ---------------------------------------------------------------------------
# Audit #4: Batch-independent FP32 temperature precision under processed_logprobs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
def test_audit_4_processed_logprobs_fp32_temperature_batch_invariance(dtype):
    """Pure-random and mixed-greedy batches both promote to FP32 before
    temperature scaling under processed_logprobs, preventing drift/FP16 NaN."""
    vocab = 64
    gen = torch.Generator().manual_seed(4040)
    rand_row = (torch.randn((1, vocab), generator=gen) * 1500.0).to(dtype)
    greedy_row = (torch.randn((1, vocab), generator=gen) * 1500.0).to(dtype)
    temp = 0.05  # In FP16, 1500 / 0.05 = 30000..70000 overflows without FP32 promotion.

    si_pure = SamplingInputs(
        batch_size=1,
        max_top_k=0,
        has_greedy=False,
        temperature=torch.tensor([temp], dtype=torch.float32),
        top_p=torch.tensor([0.8], dtype=torch.float32),
        min_top_p=0.8,
        max_num_logprobs=0,
        logits_processors=[None],
    )
    si_mixed = SamplingInputs(
        batch_size=2,
        max_top_k=0,
        has_greedy=True,
        top_k=torch.tensor([1, 0], dtype=torch.long),
        temperature=torch.tensor([temp, temp], dtype=torch.float32),
        top_p=torch.tensor([1.0, 0.8], dtype=torch.float32),
        min_top_p=0.8,
        max_num_logprobs=0,
        logits_processors=[None, None],
    )

    proc_pure = FusedLogitsProcessor(si_pure, logprobs_mode='processed_logprobs')
    proc_mixed = FusedLogitsProcessor(si_mixed, logprobs_mode='processed_logprobs')

    scores_pure, lp_pure = asyncio.run(proc_pure(rand_row.clone(), return_filtered=True))
    scores_mixed, lp_mixed = asyncio.run(
        proc_mixed(torch.cat([greedy_row, rand_row], dim=0).clone(), return_filtered=True)
    )

    assert scores_pure.dtype == torch.float32
    assert scores_mixed.dtype == torch.float32
    assert not torch.isnan(lp_pure).any()
    assert not torch.isnan(lp_mixed).any()
    assert torch.equal(scores_pure[0], scores_mixed[1])
    assert torch.equal(lp_pure[0], lp_mixed[1])

    # Verify exact match with FP32 reference.
    ref_scores = rand_row.float() / temp
    ref_proc = FusedLogitsProcessor(
        SamplingInputs(
            batch_size=1,
            max_top_k=0,
            top_p=torch.tensor([0.8], dtype=torch.float32),
            min_top_p=0.8,
            max_num_logprobs=0,
        ),
        logprobs_mode='processed_logprobs',
    )
    ref_filtered, ref_lp = ref_proc.filter_and_processed_logprobs(ref_scores)
    torch.testing.assert_close(scores_pure, ref_filtered, rtol=0, atol=0)
    torch.testing.assert_close(lp_pure, ref_lp, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Audit #5: Guided deferred processed_logprobs preserves greedy temperature
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('is_decoding', [True, False])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
@pytest.mark.parametrize('mixed', [False, True])
def test_audit_5_guided_deferred_processed_logprobs_preserves_greedy_temperature(
    monkeypatch,
    is_decoding,
    dtype,
    mixed,
):
    """Guided prefill/decode with deferred processed_logprobs still scales
    greedy rows in FP32 by temperature before grammar masking."""
    _patch_cpu_multinomial(monkeypatch, 'cpu')
    batch_size, num_spec, vocab = 2, 2, 16
    agent = _make_spec_agent(num_spec, logprobs_mode='processed_logprobs', device='cpu')

    async def _apply_serial(scores_3d, processors, drafts, k):
        """Restrict row 0 to tokens 2..5 across all speculative positions."""
        mask = torch.ones(vocab, dtype=torch.bool)
        mask[2:6] = False
        scores_3d[0, :, mask] = -float('inf')

    async def _prepare_bitmask(logits, processors):
        """Return synthetic guided bitmask handle."""
        return processors

    def _apply_bitmask(logits, bitmask):
        """Restrict row 0 to tokens 2..5 for prefill."""
        mask = torch.ones(vocab, dtype=torch.bool)
        mask[2:6] = False
        logits[0, mask] = -float('inf')

    agent.guided_helper = SimpleNamespace(
        cleanup_sessions=lambda _: None,
        get_processors=lambda ctx, rf: {0: object()},
        apply_serial_bitmask=_apply_serial,
        prepare_bitmask=_prepare_bitmask,
        apply_bitmask=_apply_bitmask,
        accept_rejection_sampled_tokens=AsyncMock(),
    )

    total_rows = batch_size * (num_spec + 1) if is_decoding else batch_size
    gen = torch.Generator().manual_seed(5150)
    raw_logits = torch.randn((total_rows, vocab), generator=gen).to(dtype)
    # Put clear winner at token 3 inside the allowed grammar span [2..5].
    raw_logits[:, 2:6] = torch.tensor([0.5, 2.0, 1.0, 0.0], dtype=dtype)
    drafts = torch.full((batch_size, num_spec), 3, dtype=torch.long)

    mi = ModelInputs(
        input_ids=torch.zeros((1, total_rows), dtype=torch.long),
        seq_length=torch.full((batch_size,), num_spec + 1 if is_decoding else 1, dtype=torch.long),
        history_lengths=torch.full((batch_size,), 4, dtype=torch.long),
        block_offsets=torch.zeros((batch_size, 1), dtype=torch.int32),
        is_decoding=is_decoding,
        num_ignored_history=torch.zeros(batch_size, dtype=torch.long),
        max_q_seqlen=num_spec + 1 if is_decoding else 1,
        max_kv_seqlen=4 + (num_spec + 1 if is_decoding else 1),
        sum_kv_seqlen=batch_size * 5,
    )
    temp = 0.5
    si = SamplingInputs(
        batch_size=batch_size,
        max_top_k=0 if mixed else 1,
        has_greedy=True,
        top_k=torch.tensor([1, 0], dtype=torch.long) if mixed else None,
        temperature=torch.full((batch_size,), temp, dtype=torch.float32),
        top_p=torch.tensor([1.0, 0.8], dtype=torch.float32) if mixed else None,
        min_top_p=0.8 if mixed else None,
        max_num_logprobs=0,
        random_seeds=torch.tensor([11, 22], dtype=torch.long) if mixed else None,
        random_offsets=torch.zeros(batch_size, dtype=torch.long),
        logits_processors=[None, None],
        response_formats=({'type': 'json_schema'}, None),
    )

    sort_calls = []
    orig_sort = FusedLogitsProcessor._sort_logits

    def _spy_sort(self, x):
        """Record sort invocations."""
        sort_calls.append(tuple(x.shape))
        return orig_sort(self, x)

    monkeypatch.setattr(FusedLogitsProcessor, '_sort_logits', _spy_sort)

    extra = ARSpecExtraInputs(
        target_logits=raw_logits.clone(),
        output_draft_token_ids=drafts if is_decoding else None,
    )
    res = asyncio.run(agent._rejection_sampling(mi, extra, si))
    assert len(sort_calls) == (1 if mixed else 0)

    # Row 0 is greedy + guided with temperature=0.5: its processed_logprobs MUST reflect / 0.5!
    expected_row0_scores = raw_logits[0].float() / temp
    mask = torch.ones(vocab, dtype=torch.bool)
    mask[2:6] = False
    expected_row0_scores[mask] = -float('inf')
    expected_scaled_lp = expected_row0_scores.log_softmax(dim=-1)[3]
    unscaled_scores = raw_logits[0].float().clone()
    unscaled_scores[mask] = -float('inf')
    unscaled_lp = unscaled_scores.log_softmax(dim=-1)[3]
    assert abs(float(expected_scaled_lp) - float(unscaled_lp)) > 0.05

    assert int(res.output_token_ids[0, 0].item()) == 3
    torch.testing.assert_close(res.logprobs.vals[0, 0], expected_scaled_lp, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Audit #6: Fixed-seed sampling invariance (max_num_logprobs=-1 vs 0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'mode',
    ['prefill', 'rect', 'dspark_av', 'dspark_av_anchors', 'packed_dflash', 'packed_dflash_anchors'],
)
@pytest.mark.parametrize('policy_kind', ['top_p', 'top_k', 'mixed_greedy_random'])
def test_audit_6_fixed_seed_invariance_between_no_logprobs_and_processed_logprobs(
    monkeypatch,
    mode,
    policy_kind,
):
    """Enabling processed_logprobs (max_num_logprobs=0 vs -1) preserves bit-
    identical fixed-seed draws by reusing descending sorted CDF order."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _patch_cpu_multinomial(monkeypatch, device)

    batch_size, num_spec, vocab = 3, 3, 64
    is_decoding = mode != 'prefill'
    if not is_decoding:
        layout = None
        total_rows = batch_size
        mi = ModelInputs(
            input_ids=torch.zeros((1, batch_size), dtype=torch.long, device=device),
            seq_length=torch.ones(batch_size, dtype=torch.long, device=device),
            history_lengths=torch.full((batch_size,), 5, dtype=torch.long, device=device),
            block_offsets=torch.zeros((batch_size, 1), dtype=torch.int32, device=device),
            is_decoding=False,
            num_ignored_history=torch.zeros(batch_size, dtype=torch.long, device=device),
            max_q_seqlen=1,
            max_kv_seqlen=6,
            sum_kv_seqlen=batch_size * 6,
        )
    else:
        layout_kind = 'none' if mode == 'rect' else mode
        verified = [0, 0, 0] if mode.endswith('_anchors') else [3, 1, 2]
        layout = _make_layout(layout_kind, verified, num_spec, device)
        mi = _make_decode_model_inputs(batch_size, num_spec, layout, device)
        total_rows = batch_size * (num_spec + 1) if layout is None else int(layout.rows.numel())

    # Diverse FP32 logits so descending order differs strongly from vocab order.
    gen = torch.Generator(device=device).manual_seed(6060)
    base_logits = torch.randn((total_rows, vocab), generator=gen, device=device, dtype=torch.float32) * 1.5
    if policy_kind == 'mixed_greedy_random':
        # Tie maxima at indices 0 and 5 on greedy row 0 to verify argmax tie preservation too.
        row0 = (
            torch.arange(total_rows, device=device) < (num_spec + 1)
            if (is_decoding and layout is None)
            else (torch.arange(total_rows, device=device) == 0 if not is_decoding else (layout.rows == 0))
        )
        base_logits[row0, 0] = 8.0
        base_logits[row0, 5] = 8.0

    # Pick high-prob drafts so many positions reach bonus sampling too!
    if is_decoding:
        if layout is None:
            drafts = base_logits.view(batch_size, num_spec + 1, vocab)[:, :-1].argmax(dim=-1)
        else:
            drafts = base_logits[layout.restore[:, :-1]].argmax(dim=-1)
    else:
        drafts = None

    seeds = torch.tensor([1001, 2002, 3003], dtype=torch.long, device=device)
    offsets = torch.tensor([17, 41, 73], dtype=torch.long, device=device)

    def _make_si(max_num_logprobs: int) -> SamplingInputs:
        """Build identical sampling policy differing only in
        max_num_logprobs."""
        if policy_kind == 'top_p':
            return SamplingInputs(
                batch_size=batch_size,
                max_top_k=0,
                has_greedy=False,
                top_p=torch.tensor([0.75, 0.85, 0.65], dtype=torch.float32, device=device),
                min_top_p=0.65,
                temperature=torch.tensor([0.8, 0.9, 0.7], dtype=torch.float32, device=device),
                max_num_logprobs=max_num_logprobs,
                random_seeds=seeds.clone(),
                random_offsets=offsets.clone(),
                logits_processors=[None] * batch_size,
            )
        if policy_kind == 'top_k':
            return SamplingInputs(
                batch_size=batch_size,
                max_top_k=12,
                has_greedy=False,
                top_k=torch.tensor([8, 12, 6], dtype=torch.long, device=device),
                min_p=torch.tensor([0.05, 0.02, 0.08], dtype=torch.float32, device=device),
                temperature=torch.tensor([0.8, 0.9, 0.7], dtype=torch.float32, device=device),
                max_num_logprobs=max_num_logprobs,
                random_seeds=seeds.clone(),
                random_offsets=offsets.clone(),
                logits_processors=[None] * batch_size,
            )
        return SamplingInputs(
            batch_size=batch_size,
            max_top_k=10,
            has_greedy=True,
            top_k=torch.tensor([1, 10, 6], dtype=torch.long, device=device),
            top_p=torch.tensor([1.0, 0.8, 0.7], dtype=torch.float32, device=device),
            min_top_p=0.7,
            temperature=torch.tensor([0.8, 0.9, 0.7], dtype=torch.float32, device=device),
            max_num_logprobs=max_num_logprobs,
            random_seeds=seeds.clone(),
            random_offsets=offsets.clone(),
            logits_processors=[None] * batch_size,
        )

    agent = _make_spec_agent(num_spec, logprobs_mode='processed_logprobs', device=device)

    # 1) Baseline: max_num_logprobs == -1 (prefiltered=False).
    if device == 'cpu':
        torch.manual_seed(8888)
    res_off = asyncio.run(
        agent._rejection_sampling(
            mi,
            ARSpecExtraInputs(
                target_logits=base_logits.clone(),
                output_draft_token_ids=drafts,
                verification_layout=layout,
            ),
            _make_si(-1),
        )
    )
    assert res_off.logprobs is None

    # 2) Processed logprobs enabled: max_num_logprobs == 0 (prefiltered=True with sorted order).
    sort_calls = []
    orig_sort = FusedLogitsProcessor._sort_logits

    def _spy_sort(self, x):
        """Record sort invocations."""
        sort_calls.append(tuple(x.shape))
        return orig_sort(self, x)

    monkeypatch.setattr(FusedLogitsProcessor, '_sort_logits', _spy_sort)
    if device == 'cpu':
        torch.manual_seed(8888)
    res_on = asyncio.run(
        agent._rejection_sampling(
            mi,
            ARSpecExtraInputs(
                target_logits=base_logits.clone(),
                output_draft_token_ids=drafts,
                verification_layout=layout,
            ),
            _make_si(0),
        )
    )

    assert len(sort_calls) == 1, f'Expected single sort under processed_logprobs, got {sort_calls}'
    assert res_on.logprobs is not None
    assert torch.equal(res_on.output_token_ids, res_off.output_token_ids)
    assert torch.equal(res_on.num_rejected_tokens, res_off.num_rejected_tokens)
    assert torch.equal(res_on.next_token_ids, res_off.next_token_ids)
    valid = res_on.output_token_ids.flatten() >= 0
    assert torch.isfinite(res_on.logprobs.vals[valid, 0]).all()


# ---------------------------------------------------------------------------
# S-1(A): BF16 temperature precision decoupled from processed_logprobs
# ---------------------------------------------------------------------------


def test_s1a_bf16_temperature_processed_logprobs_fixed_seed_determinism(monkeypatch):
    """BF16 temperature scaling uses FP32 consistently across logprobs_mode and
    max_num_logprobs so fixed-seed draws stay bit-identical."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _patch_cpu_multinomial(monkeypatch, device)

    vocab = 64
    base_logits = torch.full((1, vocab), -80.0, dtype=torch.bfloat16, device=device)
    base_logits[0, 0] = 8.0625
    base_logits[0, 1] = 6.5

    ar_tokens = []
    ar_scores = []
    for mode in (None, 'raw_logprobs', 'processed_logprobs'):
        for max_num_lp in (-1, 0, 2):
            si = SamplingInputs(
                batch_size=1,
                max_top_k=0,
                has_greedy=False,
                temperature=torch.tensor([0.7], dtype=torch.float32, device=device),
                top_p=torch.tensor([0.9], dtype=torch.float32, device=device),
                min_top_p=0.9,
                max_num_logprobs=max_num_lp,
                random_seeds=torch.tensor([1], dtype=torch.long, device=device),
                random_offsets=torch.tensor([10], dtype=torch.long, device=device),
                logits_processors=[None],
            )
            proc = FusedLogitsProcessor(si, logprobs_mode=mode)
            want_processed = mode == 'processed_logprobs' and max_num_lp >= 0
            if device == 'cpu':
                torch.manual_seed(1010)
            scores, logprobs = asyncio.run(proc(base_logits.clone(), return_filtered=want_processed))
            assert scores.dtype == torch.float32
            if want_processed:
                assert logprobs is not None
                token = proc.sampling(
                    scores,
                    prefiltered=True,
                    prefiltered_sorted=getattr(proc, '_prefiltered_sorted', None),
                )
            else:
                token = proc.sampling(scores)
            ar_tokens.append(int(token.item()))
            if not want_processed:
                ar_scores.append(scores.clone())

    assert len(set(ar_tokens)) == 1, f'BF16 temperature drift across logprobs configs: {ar_tokens}'
    for sc in ar_scores[1:]:
        assert torch.equal(sc, ar_scores[0])

    # Also verify speculative decode path across all (logprobs_mode, max_num_logprobs).
    num_spec = 3
    mi = _make_decode_model_inputs(1, num_spec, None, device)
    spec_logits = base_logits.expand(num_spec + 1, vocab).contiguous()
    drafts = torch.zeros((1, num_spec), dtype=torch.long, device=device)
    spec_results = []
    for mode in (None, 'raw_logprobs', 'processed_logprobs'):
        for max_num_lp in (-1, 0, 2):
            agent = _make_spec_agent(num_spec, logprobs_mode=mode, device=device)
            si = SamplingInputs(
                batch_size=1,
                max_top_k=0,
                has_greedy=False,
                temperature=torch.tensor([0.7], dtype=torch.float32, device=device),
                top_p=torch.tensor([0.9], dtype=torch.float32, device=device),
                min_top_p=0.9,
                max_num_logprobs=max_num_lp,
                random_seeds=torch.tensor([1], dtype=torch.long, device=device),
                random_offsets=torch.tensor([10], dtype=torch.long, device=device),
                logits_processors=[None],
            )
            if device == 'cpu':
                torch.manual_seed(2020)
            res = asyncio.run(
                agent._rejection_sampling(
                    mi,
                    ARSpecExtraInputs(target_logits=spec_logits.clone(), output_draft_token_ids=drafts),
                    si,
                )
            )
            spec_results.append((
                res.output_token_ids.tolist(),
                res.num_rejected_tokens.tolist(),
                res.next_token_ids.tolist(),
            ))

    assert len({str(r) for r in spec_results}) == 1, f'Spec decode drift: {spec_results}'


# ---------------------------------------------------------------------------
# S-1(B): Mixed [top_k=1, top_k=0] unrestricted random bonus CDF invariance
# ---------------------------------------------------------------------------


def test_s1b_mixed_topk1_topk0_unrestricted_random_bonus_determinism(monkeypatch):
    """Mixed [top_k=1, top_k=0] with top_p=None, min_p=None uses unfiltered
    vocabulary CDF with zero sorts across max_num_logprobs in (-1, 0, 2)."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _patch_cpu_multinomial(monkeypatch, device)

    batch_size, num_spec, vocab = 2, 3, 64
    width = num_spec + 1
    mi = _make_decode_model_inputs(batch_size, num_spec, None, device)
    logits = torch.full((batch_size, width, vocab), -80.0, dtype=torch.float32, device=device)
    # Row 0: greedy winner at token 5.
    logits[0, :, 5] = 4.0
    # Row 1: unrestricted random [0.0, 1.0, -80.0, ...] where vocab order != descending order.
    logits[1, :, 0] = 0.0
    logits[1, :, 1] = 1.0
    flat_logits = logits.view(batch_size * width, vocab)
    # High-probability drafts so both rows reach bonus sampling at position 3 (bonus offset = 7 + 3 = 10).
    drafts = torch.tensor([[5, 5, 5], [1, 1, 1]], dtype=torch.long, device=device)

    sort_calls = []
    orig_sort = FusedLogitsProcessor._sort_logits

    def _spy_sort(self, x):
        """Record sort invocations."""
        sort_calls.append(tuple(x.shape))
        return orig_sort(self, x)

    monkeypatch.setattr(FusedLogitsProcessor, '_sort_logits', _spy_sort)

    agent = _make_spec_agent(num_spec, logprobs_mode='processed_logprobs', device=device)
    outputs = []
    for max_num_lp in (-1, 0, 2):
        si = SamplingInputs(
            batch_size=batch_size,
            max_top_k=0,
            has_greedy=True,
            has_random_top_k=False,
            top_k=torch.tensor([1, 0], dtype=torch.long, device=device),
            top_p=None,
            min_p=None,
            max_num_logprobs=max_num_lp,
            random_seeds=torch.tensor([1, 1], dtype=torch.long, device=device),
            random_offsets=torch.tensor([7, 7], dtype=torch.long, device=device),
            logits_processors=[None, None],
        )
        assert si.is_unfiltered() is True
        if device == 'cpu':
            torch.manual_seed(3030)
        res = asyncio.run(
            agent._rejection_sampling(
                mi,
                ARSpecExtraInputs(target_logits=flat_logits.clone(), output_draft_token_ids=drafts),
                si,
            )
        )
        outputs.append((
            res.output_token_ids.tolist(),
            res.num_rejected_tokens.tolist(),
            res.next_token_ids.tolist(),
        ))

    assert sort_calls == [], f'Expected zero sorts for unfiltered [top_k=1, top_k=0], got {sort_calls}'
    assert outputs[0] == outputs[1] == outputs[2], f'Bonus/output mismatch across logprobs: {outputs}'


# ---------------------------------------------------------------------------
# S-4a: Non-speculative prompt scoring under processed_logprobs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_s4a_non_spec_prompt_scoring_processed_logprobs(dtype):
    """_get_outputs_with_logprobs returns FP32 log_softmax under
    processed_logprobs instead of unnormalized positive logits."""
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.misc_config = SimpleNamespace(logprobs_mode='processed_logprobs')

    logits = torch.tensor([[1.0, 3.0]], dtype=dtype)
    inputs = ModelInputs(
        input_ids=torch.tensor([[0, 1]], dtype=torch.long),
        seq_length=torch.tensor([2], dtype=torch.long),
        history_lengths=torch.tensor([0], dtype=torch.long),
        block_offsets=torch.zeros((1, 1), dtype=torch.int32),
        is_decoding=False,
        num_ignored_history=torch.tensor([0], dtype=torch.long),
        max_q_seqlen=2,
        max_kv_seqlen=2,
        sum_kv_seqlen=2,
        logits_indices=torch.tensor([0], dtype=torch.long),
    )

    out = agent._get_outputs_with_logprobs(logits.clone(), inputs, num_logprobs=0, model_metas=None)
    expected = torch.tensor([1.0, 3.0], dtype=torch.float32).log_softmax(dim=-1)[1]
    assert out.logprobs is not None
    assert out.logprobs.vals.dtype == torch.float32
    assert out.logprobs.indices.tolist() == [[1]]
    assert out.logprobs.vals[0, 0].item() < 0.0
    torch.testing.assert_close(out.logprobs.vals[0, 0], expected, rtol=1e-5, atol=1e-5)

    # raw_logprobs also normalizes; raw_logits retains raw logit 3.0.
    agent.misc_config = SimpleNamespace(logprobs_mode='raw_logprobs')
    out_raw_lp = agent._get_outputs_with_logprobs(logits.clone(), inputs, num_logprobs=0, model_metas=None)
    torch.testing.assert_close(out_raw_lp.logprobs.vals[0, 0].float(), expected, rtol=1e-2, atol=1e-2)

    agent.misc_config = SimpleNamespace(logprobs_mode='raw_logits')
    out_raw = agent._get_outputs_with_logprobs(logits.clone(), inputs, num_logprobs=0, model_metas=None)
    assert out_raw.logprobs.vals[0, 0].item() == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# P2-1: FP32 greedy argmax parity across logprobs=(-1, 0, 2) under processed_logprobs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('mixed', [False, True])
def test_p2_1_fp32_greedy_argmax_parity_ar_and_spec(monkeypatch, mixed):
    """FP32 adjacent floats that tie after / 0.7 must still pick token 1 across
    logprobs in (-1, 0, 2) on AR, spec prefill, rect spec, and packed AV, while
    processed_logprobs reflects / 0.7 and bad_words/guided -inf masks select
    0."""
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    _patch_cpu_multinomial(monkeypatch, 'cpu')
    pair = torch.tensor([1.4019999504089355, 1.402000069618225], dtype=torch.float32)
    # Confirm the exact FP32 tie-collapse trigger under / 0.7.
    assert int(pair.argmax()) == 1
    assert float((pair / 0.7)[0]) == float((pair / 0.7)[1])
    assert int((pair / 0.7).argmax()) == 0

    vocab = 8
    base_row = torch.full((vocab,), -10.0, dtype=torch.float32)
    base_row[0] = pair[0]
    base_row[1] = pair[1]
    expected_lp = (base_row / 0.7).log_softmax(dim=-1)

    # 1. BaseModelAgent.async_sampling_logits (AR)
    ar_agent = BaseModelAgent.__new__(BaseModelAgent)
    ar_agent.spec_agent = SimpleNamespace(is_enabled=lambda: False)
    ar_agent.misc_config = SimpleNamespace(logprobs_mode='processed_logprobs')
    ar_agent.guided_decoding_manager = None
    ar_agent.agent_strategy = SimpleNamespace(post_sampling=lambda _i, _l, nxt, ext: (nxt, ext))

    bsz = 2 if mixed else 1
    ar_logits = base_row.unsqueeze(0).repeat(bsz, 1)
    ar_mi = ModelInputs(
        input_ids=torch.zeros((1, bsz), dtype=torch.long),
        seq_length=torch.ones((bsz,), dtype=torch.long),
        history_lengths=torch.zeros((bsz,), dtype=torch.long),
        block_offsets=torch.zeros((bsz, 1), dtype=torch.int32),
        is_decoding=True,
        num_ignored_history=torch.zeros((bsz,), dtype=torch.long),
        max_q_seqlen=1,
        max_kv_seqlen=1,
        sum_kv_seqlen=bsz,
    )
    for max_lp in (-1, 0, 2):
        si = SamplingInputs(
            batch_size=bsz,
            max_top_k=4 if mixed else 1,
            has_greedy=True,
            top_k=torch.tensor([1, 4], dtype=torch.long) if mixed else None,
            temperature=torch.full((bsz,), 0.7, dtype=torch.float32),
            max_num_logprobs=max_lp,
            random_seeds=torch.tensor([7, 11], dtype=torch.long) if mixed else None,
            random_offsets=torch.zeros((bsz,), dtype=torch.long),
            logits_processors=[None] * bsz,
        )
        nxt, lp, _, _ = asyncio.run(ar_agent.async_sampling_logits(ar_logits.clone(), ar_mi, None, si))
        assert int(nxt[0]) == 1, f'AR mismatch for mixed={mixed}, max_lp={max_lp}: got {nxt.tolist()}'
        if max_lp >= 0:
            assert lp is not None
            assert int(lp.indices[0, 0]) == 1
            torch.testing.assert_close(lp.vals[0, 0], expected_lp[1], rtol=1e-6, atol=1e-6)

    # Bad-words -inf mask on token 1 must select token 0 on AR.
    si_bad = SamplingInputs(
        batch_size=bsz,
        max_top_k=4 if mixed else 1,
        has_greedy=True,
        top_k=torch.tensor([1, 4], dtype=torch.long) if mixed else None,
        temperature=torch.full((bsz,), 0.7, dtype=torch.float32),
        max_num_logprobs=2,
        bad_words=torch.full((bsz, 1), 1, dtype=torch.long),
        bad_mask=torch.ones((bsz, 1), dtype=torch.bool),
        random_seeds=torch.tensor([7, 11], dtype=torch.long) if mixed else None,
        random_offsets=torch.zeros((bsz,), dtype=torch.long),
        logits_processors=[None] * bsz,
    )
    nxt_bad, _, _, _ = asyncio.run(ar_agent.async_sampling_logits(ar_logits.clone(), ar_mi, None, si_bad))
    assert int(nxt_bad[0]) == 0

    # 2. SpecModelAgent._rejection_sampling (prefill, rect decode, packed AV, packed verification)
    num_spec = 2
    spec_agent = _make_spec_agent(num_spec, logprobs_mode='processed_logprobs', device='cpu')
    spec_drafts = torch.ones((bsz, num_spec), dtype=torch.long)
    draft_probs = torch.full((bsz, num_spec, vocab), 1.0 / vocab, dtype=torch.float32) if mixed else None
    verified_counts = [2, 1] if mixed else [2]

    av_layout = _make_layout('dspark_av', verified_counts, num_spec, 'cpu')
    av_anchors_layout = _make_layout('dspark_av_anchors', verified_counts, num_spec, 'cpu')
    packed_layout = _make_layout('packed_dflash', verified_counts, num_spec, 'cpu')
    packed_anchors_layout = _make_layout('packed_dflash_anchors', verified_counts, num_spec, 'cpu')
    cases = [
        ('prefill', False, None, False),
        ('rect', True, None, False),
        ('packed_av', True, av_layout, False),
        ('packed_av_anchors', True, av_anchors_layout, True),
        ('packed', True, packed_layout, False),
        ('packed_anchors', True, packed_anchors_layout, True),
    ]
    for kind, is_decoding, layout, is_anchors in cases:
        if not is_decoding:
            mi = ModelInputs(
                input_ids=torch.zeros((1, bsz), dtype=torch.long),
                seq_length=torch.ones((bsz,), dtype=torch.long),
                history_lengths=torch.zeros((bsz,), dtype=torch.long),
                block_offsets=torch.zeros((bsz, 1), dtype=torch.int32),
                is_decoding=False,
                num_ignored_history=torch.zeros((bsz,), dtype=torch.long),
                max_q_seqlen=1,
                max_kv_seqlen=1,
                sum_kv_seqlen=bsz,
            )
            num_rows = bsz
        else:
            mi = _make_decode_model_inputs(bsz, num_spec, layout, 'cpu')
            num_rows = int(mi.seq_length.sum().item())
        flat_logits = base_row.unsqueeze(0).repeat(num_rows, 1)
        for max_lp in (-1, 0, 2):
            si = SamplingInputs(
                batch_size=bsz,
                max_top_k=4 if mixed else 1,
                has_greedy=True,
                top_k=torch.tensor([1, 4], dtype=torch.long) if mixed else None,
                temperature=torch.full((bsz,), 0.7, dtype=torch.float32),
                max_num_logprobs=max_lp,
                random_seeds=torch.tensor([7, 11], dtype=torch.long) if mixed else None,
                random_offsets=torch.zeros((bsz,), dtype=torch.long),
                logits_processors=[None] * bsz,
            )
            extra = ARSpecExtraInputs(
                target_logits=flat_logits.clone(),
                output_draft_token_ids=spec_drafts.clone(),
                draft_probs=draft_probs.clone() if draft_probs is not None else None,
                verification_layout=layout,
            )
            out = asyncio.run(spec_agent._rejection_sampling(mi, extra, si))
            assert int(out.next_token_ids[0]) == 1, f'{kind} mixed={mixed} max_lp={max_lp}: {out.output_token_ids}'
            if is_decoding and not is_anchors:
                assert out.output_token_ids[0].tolist() == [1, 1, 1]
                assert int(out.num_rejected_tokens[0]) == 0
            elif is_decoding and is_anchors:
                assert out.output_token_ids[0].tolist() == [1, -1, -1]
                assert int(out.num_rejected_tokens[0]) == num_spec
            if max_lp >= 0:
                assert out.logprobs is not None
                assert int(out.logprobs.indices[0, 0]) == 1
                torch.testing.assert_close(out.logprobs.vals[0, 0], expected_lp[1], rtol=1e-6, atol=1e-6)

    # Guided -inf mask on token 1 must select token 0 on rect spec decode + prefill.
    async def _mask_token1_serial(scores_3d, processors, drafts, k):
        scores_3d[0, :, 1] = -float('inf')

    async def _prepare_bm(logits, processors):
        return processors

    def _apply_bm(logits, bitmask):
        logits[0, 1] = -float('inf')

    spec_agent.guided_helper = SimpleNamespace(
        cleanup_sessions=lambda _: None,
        get_processors=lambda ctx, rf: {0: object()},
        apply_serial_bitmask=_mask_token1_serial,
        prepare_bitmask=_prepare_bm,
        apply_bitmask=_apply_bm,
        accept_rejection_sampled_tokens=AsyncMock(),
    )
    for is_decoding in (False, True):
        mi = (
            _make_decode_model_inputs(bsz, num_spec, None, 'cpu')
            if is_decoding
            else ModelInputs(
                input_ids=torch.zeros((1, bsz), dtype=torch.long),
                seq_length=torch.ones((bsz,), dtype=torch.long),
                history_lengths=torch.zeros((bsz,), dtype=torch.long),
                block_offsets=torch.zeros((bsz, 1), dtype=torch.int32),
                is_decoding=False,
                num_ignored_history=torch.zeros((bsz,), dtype=torch.long),
                max_q_seqlen=1,
                max_kv_seqlen=1,
                sum_kv_seqlen=bsz,
            )
        )
        num_rows = int(mi.seq_length.sum().item())
        si_guided = SamplingInputs(
            batch_size=bsz,
            max_top_k=4 if mixed else 1,
            has_greedy=True,
            top_k=torch.tensor([1, 4], dtype=torch.long) if mixed else None,
            temperature=torch.full((bsz,), 0.7, dtype=torch.float32),
            max_num_logprobs=2,
            random_seeds=torch.tensor([7, 11], dtype=torch.long) if mixed else None,
            random_offsets=torch.zeros((bsz,), dtype=torch.long),
            logits_processors=[None] * bsz,
            response_formats=({'type': 'json_schema'}, None) if mixed else ({'type': 'json_schema'},),
        )
        extra_g = ARSpecExtraInputs(
            target_logits=base_row.unsqueeze(0).repeat(num_rows, 1),
            output_draft_token_ids=torch.zeros((bsz, num_spec), dtype=torch.long),
            draft_probs=draft_probs.clone() if draft_probs is not None else None,
        )
        out_g = asyncio.run(spec_agent._rejection_sampling(mi, extra_g, si_guided))
        assert int(out_g.next_token_ids[0]) == 0
        if is_decoding:
            assert out_g.output_token_ids[0].tolist() == [0, 0, 0]
