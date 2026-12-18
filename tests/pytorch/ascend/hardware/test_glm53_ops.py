# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend GLM-5.3 inference kernels against the unfused reference paths."""

import pytest
import torch

from lmdeploy.pytorch import envs

torch_npu = pytest.importorskip('torch_npu')


@pytest.mark.parametrize('n', [1, 4, 33])
def test_glm_mhc(n, monkeypatch):
    from lmdeploy.pytorch.backends.ascend.hc_prepost import AscendHCPrePostImpl

    torch.manual_seed(42)
    op = AscendHCPrePostImpl(4, 20, 1e-6)
    x = torch.randn(1, n, 4, 4096, device='npu', dtype=torch.bfloat16)
    mixes = torch.randn(1, n, 24, device='npu')
    scale = torch.tensor([0.7, 0.3, 0.13], device='npu')
    base = torch.randn(24, device='npu')
    monkeypatch.setattr(envs, 'ascend_fused_mhc', False)
    expected = op.pre(x, mixes, scale, base, x.dtype)
    monkeypatch.setattr(envs, 'ascend_fused_mhc', True)
    actual = op.pre(x, mixes, scale, base, x.dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
