# Copyright (c) OpenMMLab. All rights reserved.
import os
import subprocess
import sys

import pytest
import torch

from lmdeploy.pytorch.backends.default.multinomial_sampling import DefaultMultinomialSamplingImpl
from lmdeploy.pytorch.backends.default.rejection_sampling import DefaultRejectionSamplingImpl
from lmdeploy.pytorch.engine import logits_process as lp
from lmdeploy.pytorch.models.deepseek_v41.dspark_av import (
    DSparkAdaptiveVerification,
    expand_sampling_inputs_packed,
    packed_rejection_sample,
)
from lmdeploy.pytorch.utils import forbid_cuda_sync


@pytest.mark.parametrize('mode', ['random', 'greedy', 'mixed', 'truncated'])
@pytest.mark.parametrize('counts', [[0, 0, 0], [0, 2, 4], [5, 5, 5]])
@pytest.mark.parametrize('proposal', ['delta', 'probabilistic', 'matching'])
def test_packed_vs_dense(mode, counts, proposal, monkeypatch):
    torch.manual_seed(387)
    av = DSparkAdaptiveVerification(5, device='cpu')
    layout = av.build_layout(torch.arange(3), torch.tensor(counts), sum(counts), exact_total_tokens=3 + sum(counts))
    assert layout.verified.tolist() == counts
    logits = torch.randn(layout.rows.numel(), 19)
    logits[layout.rows == 0, 2:4] = 100  # tied maxima for greedy requests
    drafts = torch.randint(0, 19, (3, 5))
    drafts[0] = 2
    policy = lp.SamplingInputs(batch_size=3, max_top_k=int(mode == 'greedy'),
                               has_greedy=mode in ('greedy', 'mixed', 'truncated'),
                               top_k=torch.tensor([1, 0, 3 if mode == 'truncated' else 0])
                               if mode in ('mixed', 'truncated') else None,
                               random_offsets=torch.arange(3) * 11, random_seeds=torch.arange(3) + 17,
                               num_ignore_eos=torch.tensor([3, 4, 0]), generated_ids=drafts, all_ids=drafts)
    expanded = expand_sampling_inputs_packed(policy, layout, draft_token_ids=drafts)
    end = layout.offsets[1:] - 1
    assert torch.equal(expanded.random_offsets[end], policy.random_offsets + layout.verified)
    assert torch.equal(expanded.num_ignore_eos[end], policy.num_ignore_eos - layout.verified)
    q = None
    if proposal == 'probabilistic':
        q = torch.randn(3, 5, 19).softmax(-1)
    elif proposal == 'matching':
        q = logits.softmax(-1)[layout.restore[:, :-1]]
    monkeypatch.setattr(lp, '_multinomial_sampling', DefaultMultinomialSamplingImpl().forward)
    impl = DefaultRejectionSamplingImpl()
    impl.supports_target_row_map = False
    state = torch.random.get_rng_state()
    expected = packed_rejection_sample(impl, logits, drafts, expanded, q, layout, policy)
    impl.supports_target_row_map = True
    torch.random.set_rng_state(state)
    original = impl.forward
    calls = []

    def check(target, *args, **kwargs):
        assert target is logits
        assert kwargs['target_probs_precomputed'].shape == logits.shape
        assert kwargs['target_row_map'].data_ptr() == layout.restore.data_ptr()
        calls.append(1)
        return original(target, *args, **kwargs)

    monkeypatch.setattr(impl, 'forward', check)
    with forbid_cuda_sync(guard_all_tensors=True):
        actual = packed_rejection_sample(impl, logits, drafts, expanded, q, layout, policy)
    assert bool(calls) == (mode != 'greedy' and sum(counts) != 0)
    for got, ref in zip(actual, expected):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


def test_interpreted_target_row_map():
    pytest.importorskip('triton.runtime.interpreter')
    subprocess.run([sys.executable, __file__], check=True,
                   env=dict(os.environ, TRITON_INTERPRET='1', CUDA_VISIBLE_DEVICES=''))


def _check_interpreted_rejection():
    import numpy as np

    from lmdeploy.pytorch.backends.cuda.rejection_sampling import CudaRejectionSamplingImpl
    from lmdeploy.pytorch.kernels.cuda import rejection_sampling
    from lmdeploy.pytorch.kernels.cuda.multinomial_sampling import multinomial_sampling

    # libdevice externs have no interpreter implementation. Supply only that
    # scalar operation, leaving Philox, offsets and row addressing unchanged.
    def log1p(x):
        x.handle.data = np.log1p(x.handle.data)
        return x

    rejection_sampling.libdevice.log1p = log1p
    torch.manual_seed(2)
    n, k, v = 4, 5, 1050
    impl = CudaRejectionSamplingImpl()
    logits = torch.randn(14, v)
    p = logits.softmax(-1)
    seeds = torch.arange(n) + 30
    offsets = 3 * torch.arange(n) + 100
    drafts = torch.randint(v, (n, k))
    restore = torch.tensor([[0] * 6, [1, 2, 3, 3, 3, 3], [4, 5, 6, 7, 7, 7], list(range(8, 14))])
    bonus = multinomial_sampling(p[restore[:, -1]], seeds, offsets)
    one_hot = torch.zeros(n, v)
    one_hot[:, -1] = 1.
    assert multinomial_sampling(one_hot, seeds, offsets).tolist() == [v - 1] * n
    for dtype in (torch.int32, torch.int64):
        rows = restore.to(dtype)[:, :-1]
        for q in (None, torch.randn(n, k, v).softmax(-1)):
            for mask in (None, torch.tensor([True, False, False, True])):
                kwargs = dict(is_greedy=mask, random_seeds=seeds, random_offsets=offsets, draft_probs=q)
                got = impl.forward(logits, drafts, bonus, target_row_map=rows, target_probs_precomputed=p, **kwargs)
                ref = impl.forward(logits[rows], drafts, bonus, **kwargs)
                for actual, expected in zip(got, ref):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == '__main__':
    _check_interpreted_rejection()
