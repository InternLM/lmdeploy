# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.engine.logits_process import SamplingInputsDelta
from lmdeploy.pytorch.strategies.ar.step_inputs import merge_sampling_delta, step_sampling_delta


def delta(ids):
    count = ids.size(0)
    return SamplingInputsDelta(torch.zeros(count, dtype=torch.long), torch.ones(count, dtype=torch.long), ids)


@pytest.mark.parametrize('empty_first', [True, False])
def test_finished_long_requests_do_not_pad_new_request_history(empty_first):
    # Reindex removes every old request but retains the tensor's history width.
    finished = delta(torch.zeros((0, 5120), dtype=torch.long))
    fresh = delta(torch.arange(4097)[None])
    left, right = (finished, fresh) if empty_first else (fresh, finished)
    merged = merge_sampling_delta(left, right, 0)
    assert torch.equal(merged.all_ids, fresh.all_ids)
    advanced = step_sampling_delta(merged, torch.tensor([220]))
    assert advanced.all_ids.tolist() == [list(range(4097)) + [220]]


def test_merged_histories_use_same_left_padding_as_scheduler():
    old = delta(torch.tensor([[11, 12, 13]]))
    fresh = delta(torch.tensor([[21, 22]]))
    merged = merge_sampling_delta(old, fresh, -1)
    assert merged.all_ids.tolist() == [[11, 12, 13], [-1, 21, 22]]
    advanced = step_sampling_delta(merged, torch.tensor([14, 23]))
    assert advanced.all_ids.tolist() == [[11, 12, 13, 14], [-1, 21, 22, 23]]
