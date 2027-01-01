# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.models.qwen3_dflash2 import CandidateSelector, DFlash2SelectorGraph


def test_adaptive_verification_is_opt_in():
    from lmdeploy.cli.utils import ArgumentHelper, get_speculative_config
    from lmdeploy.messages import SpeculativeConfig

    parser = ArgumentParser()
    ArgumentHelper.add_spec_group(parser)
    args = ['--speculative-algorithm', 'dflash', '--speculative-dflash-block-size', '8']
    flag = '--enable-adaptive-verification'
    assert not get_speculative_config(parser.parse_args(args)).enable_adaptive_verification
    enabled = get_speculative_config(parser.parse_args([*args, flag]))
    assert enabled.enable_adaptive_verification and enabled.num_speculative_tokens == 7
    with pytest.raises(ValueError, match='requires --speculative-algorithm'):
        get_speculative_config(parser.parse_args([flag]))
    for method in ('eagle3', 'mtp'):
        with pytest.raises(ValueError, match='requires the dflash or dspark method'):
            SpeculativeConfig(method=method, enable_adaptive_verification=True)
    with pytest.raises(ValueError, match='positive integer'):
        SpeculativeConfig(method='dflash', num_speculative_tokens=0, enable_adaptive_verification=True)


def _selector(device='cpu'):
    cfg = SimpleNamespace(hidden_size=8, vocab_size=16,
                          dflash_config={'selector_rank': 4, 'selector_top_k': 4})
    selector = CandidateSelector(cfg, dtype=torch.float32, device=device)
    for parameter in selector.parameters():
        parameter.data.normal_(std=.1)
    return selector


@pytest.mark.parametrize('adaptive', [False, True])
@torch.inference_mode()
def test_sampling_proposer_isolates_av_streams_and_retains_features(monkeypatch, adaptive):
    import asyncio

    from lmdeploy.pytorch.messages import SamplingParam
    from lmdeploy.pytorch.spec_decode.proposers import dflash
    from lmdeploy.pytorch.strategies.ar_spec import ARSpecStrategyFactory
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs

    monkeypatch.setattr(dflash, 'get_tp_world_rank', lambda _: (1, 0))
    config = SimpleNamespace(num_speculative_tokens=3, mask_token_id=10,
                             target_layer_ids=(0,), model_config=None)
    proposer = dflash.DFlash(config, device='cpu')
    features = torch.tensor([[2., -4., 1.], [2., 5., -9.]])
    tokens = torch.zeros(2, 3, dtype=torch.long)
    candidates = torch.zeros(2, 3, 2, dtype=torch.long)
    probs = torch.full((2, 3, 2), .5)

    def select(*args, **kwargs):
        assert kwargs == dict(adaptive=adaptive)
        seeds, offsets = args[-2:]
        assert (seeds[0] != seeds[1]).item() == adaptive
        assert offsets.tolist() == [7, 7]
        return (tokens, candidates, probs, features) if adaptive else (tokens, candidates, probs)

    proposer.model = SimpleNamespace(select_proposal=select)
    query = SimpleNamespace(seq_length=torch.full((2,), 4), history_lengths=torch.full((2,), 7),
                            dp_meta=None, ssm_state_meta=None)
    proposer._prepare_context_materialization = lambda *args: (None, None, None, None)
    proposer._build_query_inputs = lambda *args, **kwargs: query
    proposer._materialize_context = lambda *args: None
    proposer._forward = lambda *args, **kwargs: {'hidden_states': torch.zeros(1, 8, 8)}
    proposer._project_masks = lambda *args: (torch.zeros(2, 3, 8), torch.zeros(2, 3, 16))
    inputs = SimpleNamespace(is_dummy=False, is_chunk=False, seq_length=query.seq_length)
    extra = ARSpecExtraInputs(next_token_ids=torch.zeros(2, dtype=torch.long))
    config.enable_adaptive_verification = adaptive
    config.dist_config = SimpleNamespace(dp=1, dp_rank=0)
    strategy = ARSpecStrategyFactory(SimpleNamespace(bos_token_id=0), config).build_sampling_strategy()
    seqs = [SimpleNamespace(seq_id=i, num_valid_ids=7, num_new_tokens=0, session=SimpleNamespace(session_id=i),
                            sampling_param=SamplingParam(top_k=0, random_seed=42)) for i in range(2)]
    sampling = strategy.make_sampling_inputs(seqs)
    before = sampling.random_seeds.clone()
    asyncio.run(proposer.propose_block(inputs, extra, object(), sampling_inputs=sampling))
    assert extra.draft_features is (features if adaptive else None)
    torch.testing.assert_close(sampling.random_seeds, before)
    if not adaptive:
        assert before.tolist() == [42, 42]


def test_conditional_confidence_temperature_ties_and_invalid():
    scores = torch.tensor([[[1., 1., 1.], [100., 40., 0.], [7., -torch.inf, -torch.inf],
                            [0., 0., 2.], [4., torch.nan, 0.], [4., torch.inf, 0.], [-torch.inf] * 3]])
    temperature = torch.tensor([.5, 0., 2.])
    feature = _selector()._confidence_feature(scores.expand(3, -1, -1), temperature)
    expected = torch.tensor([[0., 40., 40., v] for v in [4., 2., 1.]])
    expected[2, 1] = 30.
    expected[:, [0, 3]] -= torch.tensor(2.).log()
    torch.testing.assert_close(feature[:, :4], expected)
    assert feature[:, 4:].isnan().all()


@pytest.mark.parametrize('adaptive,top_k', [(True, 4), (True, 1), (False, 4)])
@pytest.mark.parametrize('steps', [5, 7])
@torch.inference_mode()
def test_selector_replay_matches_padded_selection_on_cpu(monkeypatch, adaptive, top_k, steps):
    import lmdeploy.pytorch.nn.multinomial_sampling as sampling

    # Exercise the same mixed-policy inputs without a device-specific sampler.
    def sample(scores, seeds, offsets, order):
        idx = (seeds + offsets) % scores.size(-1)
        return order.gather(-1, idx[:, None]).squeeze(-1)

    monkeypatch.setattr(sampling, 'multinomial_sampling', sample)
    torch.manual_seed(91)
    selector = _selector()
    selector.top_k = top_k
    graph = DFlash2SelectorGraph(selector, 4, steps, 8, 16, torch.float32, torch.bfloat16, 'cpu',
                                  adaptive=adaptive)

    def replay():
        graph.outputs = graph._run()

    graph.graph = SimpleNamespace(replay=replay)
    assert graph.logits.shape == (4, steps, 16)
    address = graph.logits.data_ptr()
    previous = None
    for n in (4, 1, 3, 2):
        rows = torch.arange(n)
        logits = torch.randn(n, steps, 16)
        logits[:, :, :2] = 3.  # Also cover ties after FP32 to BF16 conversion.
        args = (torch.randn(n, steps, 8), logits, rows, torch.ones(n), rows % 2 == 0, rows + 13, rows + 9)
        actual = graph.replay(*args)
        expected = selector.select(args[0], logits.bfloat16(), *args[2:], adaptive=adaptive)
        assert len(actual) == (4 if adaptive else 3)
        torch.testing.assert_close(actual[:3], expected[:3], rtol=0, atol=0)
        if adaptive:
            torch.testing.assert_close(actual[3], expected[3], rtol=1e-5, atol=1e-6)
        assert address == graph.logits.data_ptr()
        if previous is not None:
            torch.testing.assert_close(*previous, atol=0, rtol=0)
        previous = actual, tuple(value.clone() for value in actual)


@pytest.mark.parametrize('policy', ['greedy', 'sampled', 'mixed'])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA graph replay requires CUDA'))])
@torch.inference_mode()
def test_av_only_adds_confidence_to_fixed_selector(monkeypatch, policy, device):
    import lmdeploy.pytorch.nn.multinomial_sampling as sampling

    if device == 'cpu':
        def sample(scores, seeds, offsets, order):
            index = (seeds + offsets) % scores.size(-1)
            return order.gather(-1, index[:, None]).squeeze(-1)
        monkeypatch.setattr(sampling, 'multinomial_sampling', sample)

    torch.manual_seed(51)
    fixed, adaptive = _selector(device), _selector(device)
    adaptive.load_state_dict(fixed.state_dict())
    graphs = [DFlash2SelectorGraph(sel, 4, 7, 8, 16, torch.float32, torch.float32, device, adaptive=sel is adaptive)
              for sel in (fixed, adaptive)]
    for graph in graphs:
        if device == 'cuda':
            graph.capture()
        else:
            graph.graph = SimpleNamespace(replay=lambda g=graph: setattr(g, 'outputs', g._run()))
    for n in (4, 1, 3, 2):
        rows = torch.arange(n, device=device)
        mask = rows % 2 == 0 if policy == 'mixed' else torch.full_like(rows, policy == 'greedy', dtype=torch.bool)
        logits = torch.randn(n, 7, 16, device=device)
        logits[:, :, :2] = 4.
        args = (torch.randn(n, 7, 8, device=device), logits, rows, rows.float() * .25 + .5,
                mask, rows + 9, rows + 17)
        reference, actual = (graph.replay(*args) for graph in graphs)
        assert len(reference) == 3 and len(actual) == 4
        torch.testing.assert_close(actual[:3], reference, rtol=0, atol=0)
        expected_features = adaptive.select(*args, adaptive=True)[3]
        torch.testing.assert_close(actual[3], expected_features, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('decode,chunk,last', [(True, False, False), (False, False, False),
                                              (False, True, True), (False, True, False)])
def test_output_owner_checks_stopping_after_drafting(decode, chunk, last):
    import asyncio
    from contextlib import nullcontext
    from unittest.mock import AsyncMock

    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.strategies.ar_spec.model_agent import ARSpecExtraInputs, ARSpecStoppingCriteria

    # An anchor-only row and a row stopped by EOS in an accepted prefix.
    ids = torch.tensor([[3, -1, -1], [4, 5, 6]])
    if not decode:
        ids = torch.tensor([[3], [5]])
    rejected = torch.tensor([2, 0]) if decode else torch.zeros(2, dtype=torch.long)
    extra = ARSpecExtraInputs(output_token_ids=ids, num_rejected_tokens=rejected)
    stopping = ARSpecStoppingCriteria(num_appendable_ids=torch.tensor([5, 5]))

    async def draft(*args):
        assert stopping.num_appendable_ids.tolist() == [5, 5]
        return extra

    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank, agent.dist_ctx = 0, None
    agent.async_sampling_logits = AsyncMock(return_value=(torch.tensor([3, 6 if decode else 5]), None, ids, extra))
    agent._broadcast_next_token = lambda *args, **kwargs: nullcontext()
    agent._commit_mtp_replayssm = lambda *args: None
    agent.agent_strategy = SimpleNamespace(make_extra_outputs=lambda _: None)
    agent.spec_agent = SimpleNamespace(async_model_forward=draft, post_broadcast=lambda *args: nullcontext(),
                                       is_enabled=lambda: True)
    result = asyncio.run(agent._step_postprocess_with_output(
        last_logits=None, logits=None,
        inputs=SimpleNamespace(is_decoding=decode, is_dummy=False, is_chunk=chunk, is_last_chunk=last),
        sampling_inputs=SimpleNamespace(stop_words=torch.tensor([[5], [5]])),
        stopping_criteria=stopping, model_metas=None, need_broadcast_next=False, extra_inputs=extra))
    assert result[2].num_appendable_ids.tolist() == [4, 0]
    assert result[-1].stop_pos.tolist() == [-1, 1 if decode else 0]
