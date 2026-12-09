# Copyright (c) OpenMMLab. All rights reserved.
"""Rejected speculative tokens must never enter Engram n-gram history."""

import torch

from lmdeploy.pytorch.model_inputs import ModelInputs


def test_step_uses_only_accepted_tokens_for_request_local_history():
    inputs = ModelInputs(input_ids=torch.tensor([[10, 11, 99, 20, 98, 97]]),
                         seq_length=torch.tensor([3, 3]),
                         history_lengths=torch.tensor([4, 7]),
                         block_offsets=torch.zeros(2, 1, dtype=torch.int32),
                         is_decoding=True, num_ignored_history=torch.zeros(2),
                         max_q_seqlen=3, max_kv_seqlen=10, sum_kv_seqlen=17,
                         engram_history_ids=torch.tensor([[1, 2, 3], [4, 5, 6]]))
    stepped = inputs.step(torch.tensor([[30, 40]]), torch.tensor([2, 1]))
    assert stepped.engram_history_ids.tolist() == [[3, 10, 11], [5, 6, 20]]
