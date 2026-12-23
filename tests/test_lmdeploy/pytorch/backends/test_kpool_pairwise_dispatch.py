from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.kernels.cuda import kpool as module


@pytest.mark.parametrize('rows', [0, 1, 6, 64, 384, 2048])
@pytest.mark.parametrize('width,heads', [(4096, 32), (4096, 16), (2048, 32)])
def test_pairwise_policy_does_not_change_with_batch(monkeypatch, rows, width, heads):
    cuda_initialized = torch.cuda.is_initialized()
    calls = []
    class Kernel:
        def __init__(self, name): self.name = name
        def __getitem__(self, grid):
            def call(*args, **kwargs): calls.append((self.name, grid, kwargs))
            return call
    x = SimpleNamespace(shape=(1, rows, width), device=torch.device('cuda:0'))
    x.contiguous = lambda: x
    x.numel = lambda: rows * width
    w = SimpleNamespace(shape=(heads, width))
    w.contiguous = lambda: w
    output = object()
    monkeypatch.setattr(module.torch, 'empty', lambda *args, **kwargs: output)
    monkeypatch.setattr(module, '_project_kpool_head_gate_pairwise_kernel', Kernel('pairwise'))
    monkeypatch.setattr(module, '_project_kpool_head_gate_kernel', Kernel('legacy'))
    assert module.project_kpool_head_gate(x, w) is output
    if not rows:
        assert calls == []
    elif (width, heads) == (4096, 32):
        assert calls == [('pairwise', (rows, heads), dict(num_warps=4, enable_fp_fusion=False))]
    else:
        assert calls == [('legacy', (module.triton.cdiv(rows, 16), module.triton.cdiv(heads, 32)),
                          dict(num_warps=4, num_stages=1))]
    assert torch.cuda.is_initialized() == cuda_initialized
