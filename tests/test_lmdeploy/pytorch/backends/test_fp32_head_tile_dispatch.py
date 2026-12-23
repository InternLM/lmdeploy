# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

import lmdeploy.pytorch.kernels.cuda.fixed_fp32_linear as module


@pytest.mark.parametrize('m', [1, 4, 8, 9, 32, 63, 64, 129])
@pytest.mark.parametrize('n,k,contiguous', [
    (1025, 2048, True), (16384, 2048, True), (24575, 2048, True),
    (24576, 2048, True), (62080, 2048, True),
    (62080, 2048, False), (38720, 4096, True), (8191, 4096, True), (8192, 4096, True),
    (524288, 4096, True), (524289, 4096, True), (62080, 2051, True),
])
def test_wide_dispatch_keeps_fallbacks(monkeypatch, m, n, k, contiguous):
    cuda_initialized = torch.cuda.is_initialized()
    calls = []
    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append((grid, args[-2:], kwargs))
            return launch
    class Input:
        ndim = 2
        is_cuda = True
        dtype = torch.float32
        device = torch.device('cuda:0')
        shape = (m, k)
        def reshape(self, *args):
            return self
        def contiguous(self):
            return self
        def new_empty(self, *args):
            return output
    output = SimpleNamespace(reshape=lambda *args: output)
    split_calls = []
    monkeypatch.setattr(module, '_fixed_splitk4_projection', lambda x, w: split_calls.append((x, w)) or output)
    weight = SimpleNamespace(ndim=2, shape=(n, k), dtype=torch.float32,
                             device=torch.device('cuda:0'), is_contiguous=lambda: contiguous,
                             stride=lambda dim: k if dim == 0 else 1)
    monkeypatch.setattr(module, '_fixed_fp32_linear', Kernel())
    assert module.fixed_fp32_linear(Input(), weight) is output
    if contiguous and k == 4096 and 8192 <= n <= 524288:
        assert len(split_calls) == 1 and not calls
        assert torch.cuda.is_initialized() == cuda_initialized
        return
    assert not split_calls
    wide = contiguous and ((k == 4096 and n >= 1024) or (k == 2048 and n >= 24576))
    large = wide and m >= 64
    single = wide and k == 4096 and m == 1
    bm = 1 if single else (64 if large else 8 if wide and m <= 8 else 16)
    bn = 128 if large or single else 256 if wide else 64
    assert calls == [((module.triton.cdiv(m, bm), module.triton.cdiv(n, bn)), (bn, bm),
                      dict(num_warps=4 if large or not wide else 2, num_stages=4 if large else 2))]
    assert torch.cuda.is_initialized() == cuda_initialized
