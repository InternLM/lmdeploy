# yapf: disable
import torch
from transformers.generation.logits_process import (
    MinPLogitsWarper,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

# yapf: enable


def test_sampling_inputs_select_sampling_rows():
    from lmdeploy.pytorch.engine.logits_process import SamplingInputs

    inputs = SamplingInputs(
        temperature=torch.arange(6),
        top_k=torch.arange(6),
        top_p=torch.arange(6) / 10,
        min_p=torch.arange(6) / 20,
        random_seeds=torch.arange(10, 16),
        random_offsets=torch.arange(20, 26),
        max_top_k=5,
        has_greedy=True,
        batch_size=6,
    )

    selected = inputs.select_sampling_rows(slice(2, None, 3))

    assert selected.batch_size == 2
    torch.testing.assert_close(selected.top_k, torch.tensor([2, 5]))
    torch.testing.assert_close(selected.top_p, torch.tensor([0.2, 0.5]))
    torch.testing.assert_close(selected.min_p, torch.tensor([0.1, 0.25]))
    torch.testing.assert_close(selected.random_seeds, torch.tensor([12, 15]))
    torch.testing.assert_close(selected.random_offsets, torch.tensor([22, 25]))
    assert selected.max_top_k == 5
    assert selected.has_greedy
    assert selected.temperature is None
    assert inputs.select_sampling_rows(slice(None)) is inputs


def test_sampling_inputs_record_stream_records_only_tensor_fields():
    from lmdeploy.pytorch.engine.logits_process import SamplingInputs

    recorded = []

    class _CudaTensor(torch.Tensor):

        @staticmethod
        def __new__(cls):
            return torch.Tensor._make_subclass(cls, torch.empty(1), False)

        @property
        def is_cuda(self):
            return True

        def record_stream(self, stream):
            recorded.append((id(self), stream))

    stream = object()
    temperature = _CudaTensor()
    nested_session_tensor = _CudaTensor()
    inputs = SamplingInputs(temperature=temperature,
                            session_ctx=[{'persistent': nested_session_tensor}])

    inputs.record_stream(stream)

    assert recorded == [(id(temperature), stream)]


def test_process_temperature():
    from lmdeploy.pytorch.engine.logits_process import _process_temperature_

    batch_size = 4
    num_tokens = 16
    scores = torch.rand(batch_size, num_tokens)
    temperatures = torch.rand(batch_size)

    gt = []
    for score, temperature in zip(scores, temperatures):
        warper = TemperatureLogitsWarper(temperature.item())
        gt.append(warper(None, score[None]))
    gt = torch.cat(gt)

    out = _process_temperature_(scores, temperatures)
    torch.testing.assert_close(out, gt)


def test_process_bad_words():
    from lmdeploy.pytorch.engine.logits_process import _process_bad_words_

    filter_value: float = -float('inf')
    batch_size = 4
    num_tokens = 16
    scores = torch.rand(batch_size, num_tokens)
    bad_words = torch.tensor([
        [0, 1],
        [3, -1],
        [4, 4],
        [-1, -1],
    ])
    mask = bad_words >= 0

    out_scores = _process_bad_words_(scores, bad_words, mask)

    for score, bw in zip(out_scores, bad_words):
        bw = bw.tolist()

        for w in bw:
            if w >= 0:
                assert score[w] == filter_value


def test_processrepetition_penalty():
    from lmdeploy.pytorch.engine.logits_process import _process_repetition_penalty_
    batch_size = 4
    num_tokens = 16
    scores = torch.rand(batch_size, num_tokens)
    input_ids = torch.tensor([
        [0, 1],
        [3, 6],
        [4, 4],
        [0, 0],
    ])
    penalties = 1 + torch.rand(batch_size)

    gt = []
    for score, ids, penalty in zip(scores, input_ids, penalties):
        warper = RepetitionPenaltyLogitsProcessor(penalty.item())
        gt.append(warper(ids[None], score[None].clone()))
    gt = torch.cat(gt)

    out = _process_repetition_penalty_(scores, input_ids, penalties)
    torch.testing.assert_close(out, gt)


def test_filter_topk_sorted():
    from lmdeploy.pytorch.engine.logits_process import _filter_topk_sorted_

    batch_size = 4
    num_tokens = 16
    scores = torch.rand(batch_size, num_tokens).sort(1, descending=True)[0]
    top_k = torch.randint(4, num_tokens - 4, (batch_size, ))

    gt = []
    for score, k in zip(scores, top_k):
        warper = TopKLogitsWarper(k.item())
        gt.append(warper(None, score[None].clone()))
    gt = torch.cat(gt)

    out = _filter_topk_sorted_(scores, top_k)
    torch.testing.assert_close(out, gt)


def test_filter_topp_sorted():
    from lmdeploy.pytorch.engine.logits_process import _filter_topp_sorted_

    batch_size = 4
    num_tokens = 16
    scores = torch.rand(batch_size, num_tokens).sort(1, descending=True)[0]
    top_p = torch.rand(batch_size)

    gt = []
    for score, p in zip(scores, top_p):
        warper = TopPLogitsWarper(p.item())
        gt.append(warper(None, score[None].clone()))
    gt = torch.cat(gt)

    out = _filter_topp_sorted_(scores, top_p)
    torch.testing.assert_close(out, gt)


def test_filter_minp_sorted():
    from lmdeploy.pytorch.engine.logits_process import _filter_minp_sorted_

    batch_size = 4
    num_tokens = 16
    scores = torch.rand(batch_size, num_tokens).sort(1, descending=True)[0]
    min_p = torch.rand(batch_size)

    gt = []
    for score, p in zip(scores, min_p):
        warper = MinPLogitsWarper(p.item())
        gt.append(warper(None, score[None].clone()))
    gt = torch.cat(gt)

    out = _filter_minp_sorted_(scores, min_p)
    torch.testing.assert_close(out, gt)


def test_filter_ngram():
    from lmdeploy.pytorch.engine.logits_process import _filter_repetition_ngram_
    vocab_size = 100

    def _get_emtas(n, window_size):
        batch_size = generated_ids.size(0)
        max_n = int(n.max().item())
        same_n = n.eq(max_n).all().item()
        max_window_size = window_size
        if same_n:
            n = None
        return batch_size, max_n, max_window_size, n

    # base test
    generated_ids = torch.tensor([
        [2, 3, 4, 1, 2, 3, 4, 2, 3, 4],
        [9, 8, 7, 3, 8, 7, 5, 9, 8, 7],
        [9, 8, 7, 3, 8, 7, 5, 9, 8, 7],
    ],
                                 dtype=torch.int64)
    n = torch.tensor([3, 3, 2], dtype=torch.int64)
    threshold = torch.tensor([3, 3, 3], dtype=torch.int64)

    batch_size, max_n, max_window_size, n = _get_emtas(n, 10)
    scores = torch.rand(batch_size, vocab_size)
    stop_words = torch.randint(0, vocab_size, (batch_size, 3), dtype=torch.int64)
    _filter_repetition_ngram_(scores, stop_words, generated_ids, n, threshold, max_n, max_window_size)

    assert not scores[1].isinf().any().item()
    assert scores[0].isinf().sum().item() == vocab_size - 1
    assert scores[2].isinf().sum().item() == vocab_size - 1
    assert scores[0, stop_words[0, 0]] == 0
    assert scores[2, stop_words[2, 0]] == 0

    # test no ngram
    generated_ids = torch.tensor([
        [2, 3, 4, 1, 2, 3, 4, 2, 3, 4],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ])
    n = torch.tensor([3, 0], dtype=torch.int64)
    threshold = torch.tensor([3, 0], dtype=torch.int64)
    batch_size, max_n, max_window_size, n = _get_emtas(n, 10)

    scores = torch.rand(batch_size, vocab_size)
    stop_words = torch.randint(0, vocab_size, (batch_size, 3), dtype=torch.int64)
    _filter_repetition_ngram_(scores, stop_words, generated_ids, n, threshold, max_n, max_window_size)
    assert not scores[1].isinf().any().item()
    assert scores[0].isinf().sum().item() == vocab_size - 1

    # test ids all 0
    generated_ids = torch.tensor([
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ])
    n = torch.tensor([3], dtype=torch.int64)
    threshold = torch.tensor([3], dtype=torch.int64)
    batch_size, max_n, max_window_size, n = _get_emtas(n, 10)

    scores = torch.rand(batch_size, vocab_size)
    stop_words = torch.randint(0, vocab_size, (batch_size, 3), dtype=torch.int64)
    _filter_repetition_ngram_(scores, stop_words, generated_ids, n, threshold, max_n, max_window_size)
    assert scores[0].isinf().sum().item() == vocab_size - 1


def test_repetition_penalty_uses_only_generated_ids():
    from types import SimpleNamespace

    import numpy as np

    from lmdeploy.pytorch.engine.logits_process import SamplingInputs, _process_repetition_penalty_
    from lmdeploy.pytorch.strategies.ar.sampling import _gather_generated_ids

    rows = [[17], [0, 17], [0, 0, 17], [], [17]]
    seqs = [SimpleNamespace(num_new_tokens=len(r), generated_ids=np.array(r, dtype=np.int64)) for r in rows]
    penalties = torch.tensor([2., 2., 2., 2., 1.])
    inputs = SamplingInputs(repetition_penalty=penalties)
    packed = torch.from_numpy(_gather_generated_ids(seqs, inputs))
    scores = torch.full((len(rows), 32), -20.)
    scores[:, 0], scores[:, 17], scores[:, 31] = 10., -2., 9.
    expected = scores.clone()
    expected[1:3, 0] = 5.
    expected[:3, 17] = -4.
    result = _process_repetition_penalty_(scores, packed, penalties)
    assert torch.equal(result, expected)
    assert result.argmax(1).tolist() == [0, 31, 31, 0, 0]
    assert torch.equal(_process_repetition_penalty_(scores.clone(), packed[:, :0], penalties), expected)


def test_ngram_mixed_sizes_preserve_off_mode(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.engine.logits_process import ngram

    ids = torch.tensor([[5, 6, 7, 8, 9, 5, 6], [2, 3, 4, 1, 2, 3, 4]])
    for enabled, expected in ((False, [1, 2]), (True, [2, 2])):
        monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', enabled)
        matches, found = ngram(ids, torch.tensor([2, 3]), torch.tensor([2, 2]), 3, 7)
        assert matches.sum(-1).tolist() == expected
        assert found.tolist() == [count >= 2 for count in expected]


def test_repetition_ngram_ignores_padding_not_real_token_zero(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    from lmdeploy.pytorch.engine.logits_process import ngram

    # Row 0 cannot match padding; row 1 has two real zeroes. Row 2's n
    # exceeds its valid history; row 3's large n must not suppress row 1.
    ids = torch.tensor([[-1, -1, -1, 0], [-1, -1, 0, 0], [-1, -1, -1, 0], [3, 4, 3, 4]])
    sizes = torch.tensor([1, 1, 2, 4])
    threshold = torch.tensor([2, 2, 1, 1])
    for window, expected in [(4, [False, True, False, True]), (2, [False, True, False, False])]:
        _, found = ngram(ids, sizes, threshold, 4, window)
        assert found.tolist() == expected


def test_bi_top_logprobs_ties_are_prefix_stable(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.engine.logits_process import FusedLogitsProcessor, SamplingInputs

    monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    row = torch.tensor([[7., 8., 9., 8., 9., -1.]])
    order = [2, 4, 1, 3, 0, 5]
    for k in [1, 2, 4, 6]:
        scores = row if k == 1 else row.repeat(2, 1)
        proc = FusedLogitsProcessor(SamplingInputs(max_num_logprobs=k))
        vals, ids = proc.compute_logprobs(scores, torch.zeros(len(scores), dtype=torch.long))
        assert ids[0].tolist() == [0] + order[:k]
        assert torch.equal(vals, scores.gather(-1, ids.long()))
    monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', False)
    vals, ids = proc.compute_logprobs(scores, torch.zeros(len(scores), dtype=torch.long))
    native = torch.topk(scores, k)
    assert torch.equal(vals[:, 1:], native.values) and torch.equal(ids[:, 1:], native.indices)


def test_bi_top_logprobs_large_input_scores(monkeypatch):
    from lmdeploy.pytorch.backends.cuda import batch_invariant as policy
    from lmdeploy.pytorch.engine.logits_process import _top_logprobs

    monkeypatch.setattr(policy, '_BATCH_INVARIANT_POLICY_ENABLED', True)
    scores = torch.zeros(17, 65536)
    scores[::2, -1] = 1.
    vals, ids = _top_logprobs(scores, 3)
    assert ids[::2].tolist() == [[65535, 0, 1]] * 9
    assert ids[1::2].tolist() == [[0, 1, 2]] * 8
    assert torch.equal(vals, scores.gather(-1, ids))
