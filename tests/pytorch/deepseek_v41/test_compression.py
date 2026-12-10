# Copyright (c) OpenMMLab. All rights reserved.
"""V4.1 compressor pooling and partial-group retention."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.models.deepseek_v41.compression import CompressedGroupState, V41Compressor


@torch.no_grad()
def test_dummy_slots_do_not_touch_live_state():
    compressor = V41Compressor(6, 4, ratio=2, eps=1e-6, dtype=torch.float32)
    cache = torch.randn(2, 4, 4)
    before = cache.clone()
    state = CompressedGroupState.from_cache_tensor(cache, 2)
    output, emitted = compressor(torch.randn(4, 6), torch.tensor([0, 1, 0, 1]),
                                 torch.tensor([-1, -1, -1, -1]), state)
    assert emitted.tolist() == [1, 3]
    assert torch.isfinite(output).all()
    torch.testing.assert_close(cache, before)


@torch.no_grad()
def test_dummy_and_live_rows_preserve_emission_alignment():
    torch.manual_seed(1)
    compressor = V41Compressor(6, 4, ratio=2, eps=1e-6, dtype=torch.float32)
    values = torch.randn(4, 6)
    state = CompressedGroupState(1, 2, 4)
    actual, emitted = compressor(values, torch.tensor([0, 1, 0, 1]),
                                 torch.tensor([-1, -1, 0, 0]), state)
    expected, _ = compressor(values[2:], torch.tensor([0, 1]), torch.tensor([0, 0]),
                             CompressedGroupState(1, 2, 4))
    assert emitted.tolist() == [1, 3]
    torch.testing.assert_close(actual[1:], expected)
    assert not actual[0].any()


@pytest.mark.parametrize('slot', [-2, 1])
def test_invalid_slots_still_fail(slot):
    compressor = V41Compressor(6, 4, ratio=2, eps=1e-6, dtype=torch.float32)
    with pytest.raises(ValueError, match='Invalid compressor slot'):
        compressor(torch.randn(1, 6), torch.tensor([0]), torch.tensor([slot]), CompressedGroupState(1, 2, 4))


@pytest.mark.parametrize('start', [2, 3, 14, 15])
@pytest.mark.parametrize('accepted', [1, 2, 3, 4, 5, 6])
@torch.no_grad()
def test_speculative_rejection_matches_ar_with_persistent_cache(start, accepted):
    from lmdeploy.pytorch.configurations.deepseek_v41 import DeepseekV41ModelConfigBuilder

    torch.manual_seed(12)
    compressor = V41Compressor(6, 4, ratio=2, eps=1e-6, dtype=torch.float32)
    hf = json.loads((Path(__file__).parent / 'fixtures/config_1017.json').read_text())
    config = DeepseekV41ModelConfigBuilder.build(SimpleNamespace(**hf), num_spec_tokens=5)
    shape = config.state_cache_specs[0].shape
    cache = torch.zeros(2, shape[0], 4)
    x = torch.randn(start + 6, 6)
    positions = torch.arange(x.size(0))
    slots = torch.ones(x.size(0), dtype=torch.long)
    # Re-wrap the tensor for every forward, as the target model does.
    compressor(x[:start], positions[:start], slots[:start], CompressedGroupState.from_cache_tensor(cache, 2))
    compressor(x[start:], positions[start:], slots[start:], CompressedGroupState.from_cache_tensor(cache, 2))
    replacement = torch.randn(4, 6)
    boundary = start + accepted
    actual, emitted = compressor(replacement, torch.arange(boundary, boundary + 4),
                                 torch.ones(4, dtype=torch.long),
                                 CompressedGroupState.from_cache_tensor(cache, 2))
    reference = CompressedGroupState(2, 2, 4)
    compressor(x[:boundary], positions[:boundary], slots[:boundary], reference)
    expected, expected_emitted = compressor(replacement, torch.arange(boundary, boundary + 4),
                                           torch.ones(4, dtype=torch.long), reference)
    torch.testing.assert_close(emitted, expected_emitted)
    torch.testing.assert_close(actual, expected)
    assert not cache[0].any()


@torch.no_grad()
def test_multiple_rejections_and_slot_reuse_match_ar():
    torch.manual_seed(8)
    compressor = V41Compressor(6, 4, ratio=2, eps=1e-6, dtype=torch.float32)
    cache = torch.zeros(1, 16, 4)
    for _ in range(2):
        # Reuse the same slot for a new request, without clearing its old ring.
        reference = CompressedGroupState(1, 2, 4)
        position = 0
        for accepted in [1, 2, 1, 4, 3, 6, 1, 5]:
            proposed = torch.randn(6, 6)
            positions = torch.arange(position, position + 6)
            actual, emitted = compressor(proposed, positions, torch.zeros(6, dtype=torch.long),
                                         CompressedGroupState.from_cache_tensor(cache, 2))
            expected, _ = compressor(proposed[:accepted], positions[:accepted],
                                      torch.zeros(accepted, dtype=torch.long), reference)
            torch.testing.assert_close(actual[emitted < accepted], expected)
            position += accepted


def test_ratio_two_matches_grouped_softmax_across_chunks():
    torch.manual_seed(3)
    compressor = V41Compressor(6, 4, ratio=2, eps=1e-6, dtype=torch.float32)
    x = torch.randn(5, 6)
    positions = torch.arange(5)
    slots = torch.zeros(5, dtype=torch.long)
    state = CompressedGroupState(1, 2, 4)
    first, first_indices = compressor(x[:3], positions[:3], slots[:3], state)
    second, second_indices = compressor(x[3:], positions[3:], slots[3:], state)
    assert first_indices.tolist() == [1]
    assert second_indices.tolist() == [0]
    kv = compressor.wkv(x.float()).reshape(5, 4)
    score = compressor.wgate(x.float()).reshape(5, 4)
    expected = torch.stack([(kv[i:i + 2] * score[i:i + 2].softmax(dim=0)).sum(dim=0)
                            for i in (0, 2)])
    expected = compressor.norm(expected)
    torch.testing.assert_close(torch.cat((first, second)), expected)


def test_partial_group_requires_prior_state():
    compressor = V41Compressor(6, 4, ratio=2, eps=1e-6, dtype=torch.float32)
    with pytest.raises(ValueError, match='Missing earlier token'):
        compressor(torch.randn(1, 6), torch.tensor([1]), torch.tensor([0]),
                   CompressedGroupState(1, 2, 4))


def test_ratio_one_emits_every_token_without_state():
    compressor = V41Compressor(6, 4, ratio=1, eps=1e-6, dtype=torch.float32)
    output, indices = compressor(torch.randn(3, 6), torch.arange(3), torch.zeros(3, dtype=torch.long))
    assert output.shape == (3, 4)
    assert indices.tolist() == [0, 1, 2]
