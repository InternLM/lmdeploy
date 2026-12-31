# Copyright (c) OpenMMLab. All rights reserved.
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.models.deepseek_v41 import dspark_av as av


def test_interpreted_pack_matches_reference():
    pytest.importorskip('triton.runtime.interpreter')
    # The interpreter must be enabled before importing triton.language.
    subprocess.run([sys.executable, __file__], check=True,
                   env=dict(os.environ, TRITON_INTERPRET='1', CUDA_VISIBLE_DEVICES=''))


def _check_pack(batch, budget):
    policy = av.DSparkAdaptiveVerification(5, max_slots=batch, device='cpu')
    reference = policy.build_layout(torch.arange(batch), None, batch * budget, confidence_probs=torch.rand(batch, 5))
    dense = torch.arange(batch * 6).view(batch, 6)
    packed = torch.empty_like(reference.rows)
    actual = av._pack_layout(reference.verified.int(), 6, packed.numel(), dense, packed)
    for got, name in zip(actual, ('verified', 'q_seqlens', 'offsets', 'rows', 'columns', 'restore')):
        torch.testing.assert_close(got, getattr(reference, name), rtol=0, atol=0)
    torch.testing.assert_close(packed, dense[reference.rows, reference.columns])


@pytest.mark.parametrize('budget', range(5))
def test_singleton_verify_is_a_prefix_view(monkeypatch, budget):
    policy = av.DSparkAdaptiveVerification(5, device='cpu')
    monkeypatch.setattr(av, 'assign_draft_token_budget', None)
    monkeypatch.setattr(av.dist, 'broadcast', None)
    ids = torch.arange(6)[None]
    inputs = SimpleNamespace(input_ids=ids, seq_length=torch.tensor([6]), state_offsets=None, is_decoding=True,
                             is_dummy=False, clone=SimpleNamespace)
    result, extra = policy.pack_verify_inputs(inputs, inputs, forced_draft_budget=budget)
    layout = extra.verification_layout
    assert layout.verified.tolist() == [budget]
    assert layout.offsets.tolist() == [0, budget + 1]
    assert layout.restore.tolist() == [[min(i, budget) for i in range(6)]]
    assert result.input_ids.data_ptr() == ids.data_ptr()
    assert result.input_ids.tolist() == [list(range(budget + 1))]
    assert result.max_q_seqlen == (1 if budget == 0 else 6)


if __name__ == '__main__':
    for batch in (2, 3, 32, 129, 257):
        for budget in (0, 2, 5):
            _check_pack(batch, budget)
