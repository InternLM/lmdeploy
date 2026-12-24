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


def _make_dllm_seqs(block_length: int, specs):
    """Build real DLLM scheduler sequences for sampling strategy tests."""
    from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
    from lmdeploy.pytorch.messages import SequenceMeta
    from lmdeploy.pytorch.paging.scheduler import Scheduler
    from lmdeploy.pytorch.strategies.dllm.sequence import DLLMSequenceStrategy

    cache_config = CacheConfig(
        max_batches=max(4, len(specs)),
        block_size=16,
        num_cpu_blocks=4,
        num_gpu_blocks=16,
    )
    scheduler_config = SchedulerConfig(
        max_batches=max(4, len(specs)),
        max_session_len=128,
        max_request_output_len=64,
        eviction_type='recompute',
    )
    seq_meta = SequenceMeta(
        block_size=16,
        strategy=DLLMSequenceStrategy(block_size=block_length, dllm_mask_token=99),
    )
    scheduler = Scheduler(
        scheduler_config=scheduler_config,
        cache_config=cache_config,
        seq_meta=seq_meta,
    )
    seqs = []
    for idx, (tokens, param) in enumerate(specs):
        sess = scheduler.add_session(idx)
        seqs.append(sess.add_sequence(torch.tensor(tokens, dtype=torch.int64), sampling_param=param))
    return seqs


def test_dllm_make_sampling_inputs_repeats_per_sequence_contiguously():
    """DLLMSamplingStrategy repeats all per-sequence tensors contiguously."""
    from lmdeploy.pytorch import consts
    from lmdeploy.pytorch.messages import SamplingParam
    from lmdeploy.pytorch.model_inputs import ModelInputsDelta
    from lmdeploy.pytorch.strategies.dllm.model_agent import DLLMExtraInputs
    from lmdeploy.pytorch.strategies.dllm.sampling import DLLMSamplingStrategy
    from lmdeploy.pytorch.strategies.dllm.step_inputs import (
        _reindex_sampling_delta_dllm,
        _step_sampling_delta_dllm,
    )

    block_length = 4
    param0 = SamplingParam(
        temperature=0.2,
        repetition_penalty=1.2,
        top_k=10,
        top_p=0.5,
        min_p=0.1,
        random_seed=111,
        min_new_tokens=8,
        bad_words=[2],
        stop_words=[50],
        repetition_ngram_size=3,
        repetition_ngram_threshold=2,
        response_format={'type': 'text'},
    )
    param1 = SamplingParam(
        temperature=0.9,
        repetition_penalty=1.8,
        top_k=50,
        top_p=0.9,
        min_p=0.3,
        random_seed=222,
        min_new_tokens=0,
        bad_words=[7, 8],
        stop_words=[60, 61],
        repetition_ngram_size=5,
        repetition_ngram_threshold=4,
        response_format=None,
    )
    seqs = _make_dllm_seqs(
        block_length,
        [
            ([10, 11, 12, 13, 14, 15], param0),
            ([20, 21], param1),
        ],
    )

    strategy = DLLMSamplingStrategy(pad_token_id=0, dllm_block_length=block_length)
    out = strategy.make_sampling_inputs(seqs)

    assert out.batch_size == 2 * block_length
    torch.testing.assert_close(out.temperature, torch.tensor([0.2] * 4 + [0.9] * 4))
    torch.testing.assert_close(out.repetition_penalty, torch.tensor([1.2] * 4 + [1.8] * 4))
    torch.testing.assert_close(out.top_k, torch.tensor([10] * 4 + [50] * 4))
    torch.testing.assert_close(out.top_p, torch.tensor([0.5] * 4 + [0.9] * 4))
    torch.testing.assert_close(out.min_p, torch.tensor([0.1] * 4 + [0.3] * 4))
    torch.testing.assert_close(out.random_seeds, torch.tensor([111] * 4 + [222] * 4))
    torch.testing.assert_close(out.random_offsets, torch.tensor([6] * 4 + [2] * 4))
    torch.testing.assert_close(out.num_ignore_eos, torch.tensor([8] * 4 + [0] * 4))
    torch.testing.assert_close(out.repetition_ngram_size, torch.tensor([3] * 4 + [5] * 4))
    torch.testing.assert_close(out.repetition_ngram_threshold, torch.tensor([2] * 4 + [4] * 4))
    torch.testing.assert_close(
        out.bad_words,
        torch.tensor([[2, -1]] * 4 + [[7, 8]] * 4, dtype=torch.int64),
    )
    torch.testing.assert_close(
        out.bad_mask,
        torch.tensor([[True, False]] * 4 + [[True, True]] * 4),
    )
    torch.testing.assert_close(
        out.stop_words,
        torch.tensor([[50, -1]] * 4 + [[60, 61]] * 4, dtype=torch.int64),
    )
    torch.testing.assert_close(
        out.stop_mask,
        torch.tensor([[True, False]] * 4 + [[True, True]] * 4),
    )
    assert out.generated_ids_cpu is not None
    assert out.generated_ids_cpu.shape == (2 * block_length, 0)
    assert out.response_formats == ({'type': 'text'}, ) * 4 + (None, ) * 4

    # Downstream DLLM step & reindex reshape 1D deltas as (-1, dllm_block_length).
    delta = out.get_delta()
    extra_inputs = DLLMExtraInputs(
        dllm_mask=torch.tensor(
            [consts.DLLM_UNMASKED] * block_length + [consts.DLLM_MASKED] * block_length,
            dtype=torch.uint8,
        ),
    )
    stepped = _step_sampling_delta_dllm(delta, extra_inputs, block_length)
    torch.testing.assert_close(stepped.num_ignore_eos, torch.tensor([4] * 4 + [0] * 4))
    torch.testing.assert_close(stepped.random_offsets, torch.tensor([7] * 4 + [3] * 4))

    reindexed = _reindex_sampling_delta_dllm(
        stepped,
        ModelInputsDelta(
            indices=torch.tensor([1], dtype=torch.int64),
            block_offsets=None,
            indice_cpu=None,
            max_q_seqlen=block_length,
            max_kv_seqlen=block_length,
            sum_kv_seqlen=block_length,
        ),
        block_length,
    )
    torch.testing.assert_close(reindexed.num_ignore_eos, torch.tensor([0] * 4))
    torch.testing.assert_close(reindexed.random_offsets, torch.tensor([3] * 4))


def test_dllm_make_sampling_inputs_expands_logits_processors_per_sequence():
    """Custom logits processors align with each sequence's DLLM block."""
    from lmdeploy.pytorch.engine.logits_process import _apply_custom_logits_processors
    from lmdeploy.pytorch.messages import SamplingParam
    from lmdeploy.pytorch.strategies.dllm.sampling import DLLMSamplingStrategy

    block_length = 4
    seen_histories: list[tuple[str, list[int]]] = []

    def _make_proc(tag: str, bias: float):
        def _proc(token_ids: torch.Tensor, logits: torch.Tensor):
            seen_histories.append((tag, token_ids.tolist()))
            return logits + bias
        return _proc

    proc0 = _make_proc('seq0', 10.0)
    proc1 = _make_proc('seq1', -10.0)
    seqs = _make_dllm_seqs(
        block_length,
        [
            ([10, 11, 12], SamplingParam(logits_processors=[proc0])),
            ([20, 21, 22, 23, 24], SamplingParam(logits_processors=[proc1])),
        ],
    )

    strategy = DLLMSamplingStrategy(pad_token_id=0, dllm_block_length=block_length)
    out = strategy.make_sampling_inputs(seqs)

    assert len(out.logits_processors) == 2 * block_length
    assert out.logits_processors[:block_length] == [[proc0]] * block_length
    assert out.logits_processors[block_length:] == [[proc1]] * block_length

    scores = torch.zeros((out.batch_size, 16), dtype=torch.float32)
    out_scores = _apply_custom_logits_processors(out.logits_processors, out.all_ids, scores)
    torch.testing.assert_close(out_scores[:block_length], torch.full((block_length, 16), 10.0))
    torch.testing.assert_close(out_scores[block_length:], torch.full((block_length, 16), -10.0))
    assert seen_histories == (
        [('seq0', [10, 11, 12])] * block_length
        + [('seq1', [20, 21, 22, 23, 24])] * block_length
    )

    # Mixed [None, [proc1]] leaves seq0 untouched and processes only seq1 slots.
    seen_histories.clear()
    mixed_seqs = _make_dllm_seqs(
        block_length,
        [
            ([10, 11], SamplingParam(logits_processors=None)),
            ([20, 21, 22], SamplingParam(logits_processors=[proc1])),
        ],
    )
    mixed_out = strategy.make_sampling_inputs(mixed_seqs)
    assert mixed_out.logits_processors == [None] * block_length + [[proc1]] * block_length
    mixed_scores = _apply_custom_logits_processors(
        mixed_out.logits_processors,
        mixed_out.all_ids,
        torch.zeros((mixed_out.batch_size, 16), dtype=torch.float32),
    )
    torch.testing.assert_close(mixed_scores[:block_length], torch.zeros((block_length, 16)))
    torch.testing.assert_close(mixed_scores[block_length:], torch.full((block_length, 16), -10.0))
    assert seen_histories == [('seq1', [20, 21, 22])] * block_length

    # No custom processors preserves fast path (all_ids is None, any(...) is False).
    empty_seqs = _make_dllm_seqs(
        block_length,
        [
            ([10], SamplingParam(logits_processors=None)),
            ([20], SamplingParam(logits_processors=None)),
        ],
    )
    empty_out = strategy.make_sampling_inputs(empty_seqs)
    assert empty_out.logits_processors == [None] * (2 * block_length)
    assert not any(empty_out.logits_processors)
    assert empty_out.all_ids is None


def test_dllm_make_sampling_inputs_non_square_batch_and_block():
    """Verify contiguous repetition when batch_size != dllm_block_length."""
    from lmdeploy.pytorch.messages import SamplingParam
    from lmdeploy.pytorch.strategies.dllm.sampling import DLLMSamplingStrategy

    block_length = 2
    seqs = _make_dllm_seqs(
        block_length,
        [
            ([1], SamplingParam(temperature=0.3, top_k=5, min_new_tokens=2)),
            ([2, 3], SamplingParam(temperature=0.6, top_k=15, min_new_tokens=4)),
            ([4, 5, 6], SamplingParam(temperature=0.9, top_k=25, min_new_tokens=6)),
        ],
    )

    strategy = DLLMSamplingStrategy(pad_token_id=0, dllm_block_length=block_length)
    out = strategy.make_sampling_inputs(seqs)

    assert out.batch_size == 6
    torch.testing.assert_close(out.temperature, torch.tensor([0.3, 0.3, 0.6, 0.6, 0.9, 0.9]))
    torch.testing.assert_close(out.top_k, torch.tensor([5, 5, 15, 15, 25, 25]))
    torch.testing.assert_close(out.num_ignore_eos, torch.tensor([2, 2, 4, 4, 6, 6]))
    torch.testing.assert_close(out.random_offsets, torch.tensor([1, 1, 2, 2, 3, 3]))
