# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend categorical_sample edge tests (1-ULP tail OOB / vocab clamp)."""
import pytest
import torch

torch_npu = pytest.importorskip('torch_npu')
if not torch.npu.is_available():
    pytest.skip('Ascend NPU is required', allow_module_level=True)

from lmdeploy.pytorch.kernels.ascend.triton_ops.categorical_sample import (  # noqa: E402
    categorical_sample,
)

VOCAB = 248320


def test_categorical_sample_tail_block_oob_and_vocab_clamp():
    rows, vocab = 32, VOCAB
    logits = torch.full((rows, vocab), -1e9, dtype=torch.float32, device='npu')
    # Put all mass on the last valid token (padded tail block must never win).
    logits[:, vocab - 1] = 0.0
    temp = torch.ones(rows, dtype=torch.float32, device='npu')
    mapping = torch.arange(rows, dtype=torch.int64, device='npu')
    seeds = (1000 + torch.arange(rows, device='npu', dtype=torch.int64))
    pos = torch.full((rows, ), 7, dtype=torch.int64, device='npu')
    out = categorical_sample(logits, mapping, temp, seeds, pos, False, False)
    assert out.shape == (rows, )
    assert torch.equal(out, torch.full((rows, ), vocab - 1, dtype=torch.int64, device='npu'))
    assert int(out.max().item()) < vocab


def test_categorical_sample_uniform_tokens_stay_in_vocab():
    rows, vocab = 16, VOCAB
    torch.manual_seed(0)
    logits = torch.randn((rows, vocab), dtype=torch.float32, device='npu')
    temp = torch.ones(rows, dtype=torch.float32, device='npu')
    mapping = torch.arange(rows, dtype=torch.int64, device='npu')
    seeds = torch.arange(rows, device='npu', dtype=torch.int64)
    pos = torch.full((rows, ), 3, dtype=torch.int64, device='npu')
    out = categorical_sample(logits, mapping, temp, seeds, pos, False, False)
    assert int(out.min().item()) >= 0 and int(out.max().item()) < vocab


@pytest.mark.parametrize('vocab', [31, 1023, 1024, 1025, 8191, 8192, 8193, VOCAB - 1, VOCAB])
def test_categorical_sample_vocab_around_block_boundaries(vocab):
    rows = 8
    logits = torch.full((rows, vocab), -1e9, dtype=torch.float32, device='npu')
    logits[:, vocab - 1] = 0.0
    temp = torch.ones(rows, dtype=torch.float32, device='npu')
    mapping = torch.arange(rows, dtype=torch.int64, device='npu')
    seeds = 1000 + torch.arange(rows, dtype=torch.int64, device='npu')
    pos = torch.full((rows, ), 5, dtype=torch.int64, device='npu')
    out = categorical_sample(logits, mapping, temp, seeds, pos, False, False)
    assert torch.equal(out, torch.full((rows, ), vocab - 1, dtype=torch.int64, device='npu'))
    assert int(out.min().item()) >= 0 and int(out.max().item()) < vocab


def test_categorical_sample_determinism_greedy_extreme_and_mapping():
    rows, vocab = 6, 64
    gen = torch.Generator().manual_seed(11)
    logits = torch.randn((rows, vocab), generator=gen).to('npu')
    mapping = torch.tensor([-1, 2, 0, 1, -1, 3], dtype=torch.int64, device='npu')
    temp = torch.ones(rows, dtype=torch.float32, device='npu')
    seeds = 2000 + torch.arange(rows, dtype=torch.int64, device='npu')
    pos = torch.arange(rows, dtype=torch.int64, device='npu') + 3
    first = categorical_sample(logits, mapping, temp, seeds, pos, False, False)
    second = categorical_sample(logits, mapping, temp, seeds, pos, False, False)
    assert torch.equal(first, second), 'same seed/position must be repeatable'
    assert int(first.min()) >= 0 and int(first.max()) < vocab

    # Mapping -1 means greedy for that row even with an active temperature.
    greedy = logits.argmax(-1)
    assert int(first[0].item()) == int(greedy[0].item())
    assert int(first[4].item()) == int(greedy[4].item())

    # Temperature zero selects greedy for every row, including extreme logits.
    zero_temp = torch.zeros(rows, dtype=torch.float32, device='npu')
    extreme = torch.full((rows, vocab), -1e9, dtype=torch.float32, device='npu')
    expected = torch.tensor([0, 17, 33, 63, 5, 42], dtype=torch.int64, device='npu')
    extreme[torch.arange(rows, device='npu'), expected] = 1e9
    out_greedy = categorical_sample(extreme, mapping, zero_temp, seeds, pos, False, False)
    assert torch.equal(out_greedy, expected)


def test_categorical_sample_probs_match_uniform_and_biased_distributions():
    # Uniform over 64 tokens: deterministic seeds give a stable chi-square.
    rows, vocab = 2048, 64
    logits = torch.zeros((rows, vocab), dtype=torch.float32, device='npu')
    mapping = torch.arange(rows, dtype=torch.int64, device='npu')
    temp = torch.ones(rows, dtype=torch.float32, device='npu')
    seeds = 5000 + torch.arange(rows, dtype=torch.int64, device='npu')
    pos = torch.full((rows, ), 9, dtype=torch.int64, device='npu')
    out = categorical_sample(logits, mapping, temp, seeds, pos, False, False)
    counts = torch.bincount(out, minlength=vocab).float().cpu()
    expected = rows / vocab
    chi2 = float(((counts - expected) ** 2 / expected).sum().item())
    assert chi2 < 160.0, f'uniform sampler chi-square too large: {chi2}'

    # Known 0.8 / 0.2 distribution over two tokens.
    rows, vocab = 4096, 32
    logits = torch.full((rows, vocab), -100.0, dtype=torch.float32, device='npu')
    logits[:, 0] = 0.0
    logits[:, 1] = float(torch.log(torch.tensor(0.25)))
    mapping = torch.arange(rows, dtype=torch.int64, device='npu')
    temp = torch.ones(rows, dtype=torch.float32, device='npu')
    seeds = 9000 + torch.arange(rows, dtype=torch.int64, device='npu')
    pos = torch.full((rows, ), 4, dtype=torch.int64, device='npu')
    out = categorical_sample(logits, mapping, temp, seeds, pos, False, False)
    counts = torch.bincount(out, minlength=vocab).float().cpu()
    assert counts[2:].sum().item() == 0.0
    frac = float((counts[0] / rows).item())
    assert 0.77 < frac < 0.83, f'biased sampler fraction out of tolerance: {frac}'
