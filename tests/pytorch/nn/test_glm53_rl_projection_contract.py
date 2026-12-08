# Copyright (c) OpenMMLab. All rights reserved.
"""Exercise opt-in RL call routing on CPU, without initializing CUDA."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def method(relative, classname, name, base=object):
    import lmdeploy
    path = Path(lmdeploy.__file__).parent / 'pytorch' / relative
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == classname)
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    # Preserve super() semantics while avoiding an unrelated model allocation.
    shell = ast.ClassDef(name='Subject', bases=[ast.Name(id='Base', ctx=ast.Load())],
                         keywords=[], body=[fn], decorator_list=[])
    scope = {'Base': base, 'torch': torch, 'Tensor': torch.Tensor,
             '__name__': 'lmdeploy.pytorch.' + relative[:-3].replace('/', '.')}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[shell], type_ignores=[])), str(path), 'exec'), scope)
    return scope['Subject']


@pytest.mark.parametrize('enabled', [False, True])
def test_kpool_head_gate_honors_alignment_flag(monkeypatch, enabled):
    from lmdeploy.pytorch.nn import glm53_alignment as alignment
    monkeypatch.setattr(alignment, 'ALIGN_FORWARD', enabled)
    x = torch.ones(1, 3, 4)
    weight = torch.ones(2, 4)
    calls = []

    class Projection:
        def __init__(self):
            self.weight = weight

        def __call__(self, value):
            calls.append('native')
            return value @ weight.T

    def aligned(value, w):
        calls.append('aligned')
        assert w is weight and value.dtype == torch.float32
        return value @ w.T

    monkeypatch.setattr(alignment, 'aligned_linear', aligned)
    subject = method('nn/kpool.py', 'KPoolIndexer', 'project_head_gate')()
    subject.weights_proj, subject.n_heads = Projection(), 4
    result = subject.project_head_gate(x)
    assert calls == ['aligned' if enabled else 'native']
    assert torch.equal(result, (x @ weight.T) * .5)
    assert result.shape == (1, 3, 2)


@pytest.mark.parametrize('enabled,tp', [(False, 1), (True, 1), (True, 2), (True, 3)])
def test_lm_head_alignment_preserves_tp_gather(monkeypatch, enabled, tp):
    from lmdeploy.pytorch.nn import glm53_alignment as alignment
    monkeypatch.setattr(alignment, 'ALIGN_FORWARD', enabled)
    calls = []

    class Base:
        def get_logits(self, x):
            calls.append('gather')
            return x + 1

    def aligned(x, weight, bias):
        calls.append('aligned')
        assert weight == 'weight' and bias is None
        return x + 2

    monkeypatch.setattr(alignment, 'aligned_linear', aligned)
    subject = method('models/glm5_next.py', 'Glm5NextForConditionalGeneration', 'get_logits', Base)()
    subject.lm_head = SimpleNamespace(tp=tp, weight='weight', bias=None)
    x = torch.ones(2, 4)
    actual = subject.get_logits(x)
    selected = enabled and tp == 1
    assert calls == ['aligned' if selected else 'gather']
    assert torch.equal(actual, x + (2 if selected else 1))


@pytest.mark.parametrize('enabled,n,k,xdtype,wdtype,outdtype', [
    (True, 288, 4096, torch.bfloat16, torch.float32, torch.float32),
    (True, 288, 4096, torch.bfloat16, torch.bfloat16, torch.float32),
    (False, 288, 4096, torch.bfloat16, torch.float32, torch.float32),
    (True, 192, 4096, torch.bfloat16, torch.float32, torch.float32),
    (True, 288, 128, torch.bfloat16, torch.float32, torch.float32),
    (True, 288, 4096, torch.float32, torch.float32, torch.float32),
    (True, 288, 4096, torch.bfloat16, torch.float32, torch.bfloat16),
])
def test_router_alignment_geometry_and_dtype(monkeypatch, enabled, n, k, xdtype, wdtype, outdtype):
    from lmdeploy.pytorch.nn import glm53_alignment as alignment
    monkeypatch.setattr(alignment, 'ALIGN_ROUTER_PROJECTION', enabled)
    calls = []

    def aligned(x, weight):
        calls.append('aligned')
        return torch.empty(x.shape[0], weight.shape[0], dtype=torch.float32)

    def native(x, weight):
        calls.append('native')
        return torch.empty(x.shape[0], weight.shape[0], dtype=weight.dtype)

    monkeypatch.setattr(alignment, 'aligned_router_linear', aligned)
    # The function imports F through its original module-level namespace.
    cls = method('backends/cuda/moe_router.py', 'CudaRouterGemmImpl', 'forward')
    cls.forward.__globals__['F'] = SimpleNamespace(linear=native)
    subject = cls()
    subject.out_dtype, subject.allow_cublas_router_gemm = outdtype, False
    x = torch.empty(2, k, dtype=xdtype)
    weight = torch.empty(n, k, dtype=wdtype)
    result = subject.forward(x, weight)
    selected = enabled and (n, k) == (288, 4096) and xdtype == torch.bfloat16 and outdtype == torch.float32
    assert calls == ['aligned' if selected else 'native']
    assert result.shape == (2, n) and result.dtype == outdtype
    assert not torch.cuda.is_initialized()
