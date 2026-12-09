# Copyright (c) OpenMMLab. All rights reserved.
"""V4.1 compressor pooling and partial-group retention."""

import pytest
import torch

from lmdeploy.pytorch.models.deepseek_v41.compression import CompressedGroupState, V41Compressor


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
