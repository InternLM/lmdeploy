# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend GLM-5.3 inference kernels against the unfused reference paths."""
from types import SimpleNamespace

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


@pytest.mark.parametrize('width', [2, 4])
def test_glm_kda_window(width, monkeypatch):
    pytest.importorskip('fla_npu.ops.ascendc')
    from lmdeploy.pytorch.backends.ascend.kda import AscendKdaImpl, _flat_state
    from lmdeploy.pytorch.kernels.ascend.triton_ops.kda_state import copy_state_rows

    torch.manual_seed(43)
    impl = AscendKdaImpl()
    # Compare the recurrent paths on identical inputs after convolution.
    impl.conv = SimpleNamespace(forward=lambda x, *args, **kwargs: x)
    ids = torch.tensor([2, 1], device='npu')
    history = torch.tensor([3, 6], device='npu', dtype=torch.int32)
    meta = SimpleNamespace(is_decoding=False, is_multi_token_decoding=True, cache_seqlens=history,
                           state_ids=ids, cu_seqlens=torch.arange(3, device='npu', dtype=torch.int32) * width)
    initial = torch.randn(3, 2, width, 8, 128, 128, device='npu')
    flat, stride = _flat_state(initial[:, 1])
    rows = ids * stride + history.remainder(width)
    dense = initial.new_empty((2, 8, 128, 128))
    copy_state_rows(flat, dense, src_ids=rows)
    torch.testing.assert_close(dense, flat[rows], atol=0, rtol=0)
    scratch = torch.zeros_like(flat)
    copy_state_rows(dense, scratch, dst_ids=rows)
    torch.testing.assert_close(scratch[rows], dense, atol=0, rtol=0)

    def inputs(channels):
        return torch.randn(1, 2 * width, channels, device='npu', dtype=torch.bfloat16)

    args = (inputs(3 * 1024), inputs(1024), inputs(8), None, None, torch.zeros(8, device='npu'),
            torch.zeros(1024, device='npu'), None)

    def run(enabled):
        monkeypatch.setattr(envs, 'ascend_kda_window', enabled)
        pool = initial.clone()
        out = impl.forward(*args, pool[:, 1], meta, 8, 128, -5.0)
        return out, pool

    expected = run(False)
    actual = run(True)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
