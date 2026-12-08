# Copyright (c) OpenMMLab. All rights reserved.
"""Generic FP32 projections must not bypass the CUDA BI reduction policy."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.pytorch.backends.default.linear import DefaultLinearImpl


@pytest.mark.parametrize('scatter', [False, True])
def test_fp32_bi_dispatch_preserves_bias_and_collective(monkeypatch, scatter):
    import lmdeploy.pytorch.backends.cuda.batch_invariant as policy
    import lmdeploy.pytorch.backends.default.linear as module
    monkeypatch.setattr(policy, 'is_batch_invariant_policy_enabled', lambda: True)
    x = SimpleNamespace(is_cuda=True, dtype=torch.float32)
    weight = SimpleNamespace(dtype=torch.float32)
    bias, output, gathered = object(), object(), object()
    fixed = Mock(return_value=output)
    monkeypatch.setitem(sys.modules, 'lmdeploy.pytorch.kernels.cuda.fixed_fp32_linear',
                        SimpleNamespace(fixed_fp32_linear=fixed))
    fallback = Mock(side_effect=AssertionError('BI FP32 must not use the batch-dependent library projection'))
    monkeypatch.setattr(module.F, 'linear', fallback)
    reduce = Mock()
    monkeypatch.setattr(module.dist, 'all_reduce', reduce)
    group = object()
    if scatter:
        import lmdeploy.pytorch.distributed as dist
        reduce_scatter = Mock(return_value=gathered)
        monkeypatch.setattr(dist, 'reduce_scatter_by_tp_sizes', reduce_scatter)
        result = DefaultLinearImpl().forward(x, weight, bias, True, group=group,
                                             rank=1, scatter_size=[2, 3])
        reduce_scatter.assert_called_once_with(output, 1, [2, 3], group=group)
        assert result is gathered
        reduce.assert_not_called()
    else:
        result = DefaultLinearImpl().forward(x, weight, bias, True, group=group)
        assert result is output
        reduce.assert_called_once_with(output, group=group)
    fixed.assert_called_once_with(x, weight, bias)
    fallback.assert_not_called()


@pytest.mark.parametrize('cuda,enabled,dtype', [
    (False, True, torch.float32), (True, False, torch.float32),
    (True, True, torch.bfloat16),
])
def test_other_paths_keep_existing_projection(monkeypatch, cuda, enabled, dtype):
    import lmdeploy.pytorch.backends.cuda.batch_invariant as policy
    import lmdeploy.pytorch.backends.default.linear as module
    monkeypatch.setattr(policy, 'is_batch_invariant_policy_enabled', lambda: enabled)
    x = SimpleNamespace(is_cuda=cuda, dtype=dtype)
    weight = SimpleNamespace(dtype=dtype)
    bias, output = object(), object()
    fallback = Mock(return_value=output)
    monkeypatch.setattr(module.F, 'linear', fallback)
    assert DefaultLinearImpl().forward(x, weight, bias) is output
    fallback.assert_called_once_with(x, weight, bias)


def test_cpu_projection_numerics_unchanged():
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    weight = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    bias = torch.arange(4, dtype=torch.float32)
    assert torch.equal(DefaultLinearImpl().forward(x, weight, bias), torch.nn.functional.linear(x, weight, bias))
