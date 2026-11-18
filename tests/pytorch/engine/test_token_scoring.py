# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.messages import GenerationConfig
from lmdeploy.pytorch.engine.model_agent.agent import BatchedLogProbs
from lmdeploy.pytorch.engine.model_agent.scoring import compact_token_scores, project_token_scores


@pytest.mark.parametrize('rows', [0, 1, 127, 128, 129, 257])
@pytest.mark.parametrize('normalize', [False, True])
def test_projection_bounds_and_duplicate_targets(rows, normalize):
    torch.manual_seed(12)
    hidden = torch.randn(rows, 8)
    weight = torch.randn(31, 8)
    targets = torch.arange(rows) % 5
    calls = []

    def project(values):
        calls.append(values.shape[-2])
        return values @ weight.T

    vals, ids, ranks, carry = project_token_scores(hidden, targets, project, 3,
                                                   torch.tensor([2, 2, 7]), normalize, True)
    logits = hidden @ weight.T
    ref = logits.log_softmax(-1) if normalize else logits
    if rows:
        torch.testing.assert_close(vals, ref.gather(-1, ids.long()))
        expected = torch.stack([(logits > logits.gather(-1, ids[:, i:i + 1].long())).sum(-1) + 1
                                for i in range(ids.shape[1])], -1)
        torch.testing.assert_close(ranks, expected)
    assert ids.shape == vals.shape == ranks.shape == (rows, 7)
    assert not calls or max(calls) <= 128
    assert sum(calls) == rows
    assert carry is None


def test_bf16_scores_use_fp32_normalization_and_strict_ties():
    logits = torch.tensor([[4., 4., 3., -2.], [1., -1., 1., 0.]], dtype=torch.bfloat16)
    vals, ids, ranks = compact_token_scores(logits, torch.tensor([1, 3]), 0, torch.tensor([0, 1]), True, True)
    assert vals.dtype == torch.float32
    torch.testing.assert_close(vals, logits.float().log_softmax(-1).gather(-1, ids.long()))
    assert ranks.tolist() == [[1, 1, 1], [3, 1, 4]]


def test_cross_chunk_boundary_projected_once():
    torch.manual_seed(3)
    hidden = torch.randn(260, 4)
    weight = torch.randn(19, 4)
    ids = torch.arange(261) % 19
    calls = []

    def project(values):
        calls.append(values.shape[1])
        return values @ weight.T

    first = project_token_scores(hidden[:129], ids[1:129], project, return_ranks=True, save_last=True)
    second = project_token_scores(hidden[129:], ids[130:], project, return_ranks=True,
                                   prev_logits=first[3], boundary_target=ids[129:130])
    vals = torch.cat([first[0], second[0]])
    ref = (hidden @ weight.T).log_softmax(-1).gather(-1, ids[1:, None])
    torch.testing.assert_close(vals, ref)
    assert first[3].shape == (1, 19) and first[3]._base is None
    assert second[3] is None
    assert calls == [128, 1, 128, 3]


def test_compact_rank_transport():
    x = BatchedLogProbs(torch.randn(2, 3), torch.arange(6).reshape(2, 3).int(), torch.ones(2, 3).long())
    y = x.to_cpu().to_numpy().to_tensor()
    torch.testing.assert_close(y.ranks, x.ranks)
    torch.testing.assert_close(y.vals, x.vals)


def test_rank_option_requires_scoring_request():
    with pytest.raises(ValueError, match='scoring-only'):
        GenerationConfig(return_token_ranks=True)
    cfg = GenerationConfig(max_new_tokens=0, logprob_start_len=0, logprobs=0, return_token_ranks=True)
    assert cfg.return_token_ranks


def test_rank_columns_follow_per_request_topk_and_candidates():
    from types import SimpleNamespace

    from lmdeploy.pytorch.engine.engine_loop import EngineLoop
    from lmdeploy.pytorch.messages import SamplingParam

    def message(k, extra, ranks):
        return SimpleNamespace(sampling_param=SamplingParam(num_logprobs=k, logprob_extra_token_ids=extra,
                                                            return_token_ranks=ranks),
                               resp=SimpleNamespace(_input_logprobs=None, _input_token_ranks=None))

    messages = [message(0, (7,), True), message(2, (8,), False)]
    ids = torch.tensor([[2, 3, 4, 7, 8], [5, 6, 9, 7, 8]], dtype=torch.int32)
    compact = BatchedLogProbs(-ids.float(), ids, torch.arange(1, 11).reshape(2, 5))
    inputs = SimpleNamespace(is_decoding=False, logits_indices=torch.tensor([0, 1]),
                             seq_logit_length=torch.tensor([1, 1]))
    EngineLoop._append_input_logprobs(SimpleNamespace(logprobs=compact), messages, inputs)
    assert messages[0].resp._input_logprobs == [([-2., -7.], [2, 7])]
    assert messages[0].resp._input_token_ranks == [{2: 1, 7: 4}]
    assert messages[1].resp._input_logprobs == [([-5., -6., -9., -8.], [5, 6, 9, 8])]
    assert messages[1].resp._input_token_ranks is None
