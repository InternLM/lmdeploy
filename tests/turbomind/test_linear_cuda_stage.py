# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for CUDA-staged normalization and streaming grouped preparation in Linear."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from lmdeploy import turbomind

pytestmark = pytest.mark.skipif(not turbomind.is_available(), reason='turbomind native extension unavailable')


def _make_stub_linear(device: torch.device):
    from lmdeploy.turbomind.linear import Linear

    class _StubLinear(Linear):
        pass

    lin = object.__new__(_StubLinear)
    lin.device = device
    lin._impl = None
    lin._workspaces = {}
    lin._context = None
    return lin


def _make_fake_format(seen_devices: list, *, is_uint4: bool = True):
    from lmdeploy.turbomind import _tm

    class _Fmt:
        weight_dtype = _tm.DataType.TYPE_UINT4 if is_uint4 else _tm.DataType.TYPE_FP16
        zeros_dtype = _tm.DataType.TYPE_INVALID

        def normalize(self, tensor, kind):
            seen_devices.append((kind, tensor.device))
            return tensor

        def finalize(self, tensors):
            return tensors

    return _Fmt()


def _make_fake_plan(fmt, grouped: bool, gate_up_block: int = 2):
    from lmdeploy.turbomind.linear import WeightPlan

    plan = WeightPlan()
    plan._weight_format = fmt
    plan._dtype = torch.float16
    plan._grouped = grouped
    plan._shape_constraints = ((1, 1), (1, 1))
    plan._impl = SimpleNamespace(
        bridge=(1, 1, fmt.zeros_dtype, fmt.zeros_dtype),
        gate_up=lambda _act, _n: gate_up_block,
    )
    return plan


def test_normalize_params_stages_cpu_to_cuda_and_keeps_cpu_on_cpu():
    seen_cpu = []
    lin_cpu = _make_stub_linear(torch.device('cpu'))
    fmt_cpu = _make_fake_format(seen_cpu)
    w = torch.zeros(4, 4, dtype=torch.float16)
    lin_cpu._normalize_params(fmt_cpu, w, None, None, (1, 1, fmt_cpu.zeros_dtype, fmt_cpu.zeros_dtype))
    assert seen_cpu == [('weight', torch.device('cpu'))]

    if not torch.cuda.is_available():
        return
    dev = torch.device('cuda', torch.cuda.current_device())
    seen_cuda = []
    lin_cuda = _make_stub_linear(dev)
    fmt_cuda = _make_fake_format(seen_cuda, is_uint4=True)
    out = lin_cuda._normalize_params(fmt_cuda, w, None, None, (1, 1, fmt_cuda.zeros_dtype, fmt_cuda.zeros_dtype))
    assert seen_cuda == [('weight', dev)]
    assert out['weight'].device == dev

    # Non-UINT4 formats (e.g. FP16/BF16/FP8) remain on CPU (zero extra VRAM on tight-fit hosts).
    seen_fp = []
    fmt_fp = _make_fake_format(seen_fp, is_uint4=False)
    out_fp = lin_cuda._normalize_params(fmt_fp, w, None, None, (1, 1, fmt_fp.zeros_dtype, fmt_fp.zeros_dtype))
    assert seen_fp == [('weight', torch.device('cpu'))]
    assert out_fp['weight'].device.type == 'cpu'


def test_grouped_prepare_and_fuse_streaming_and_validation(monkeypatch):
    from lmdeploy.turbomind import linear as tml

    lin = _make_stub_linear(torch.device('cpu'))

    @contextmanager
    def _noop_activate():
        yield None

    monkeypatch.setattr(lin, '_activate', _noop_activate)
    monkeypatch.setattr(tml._tm, 'LinkLinearExperts', lambda xs: ('linked', len(xs)))

    seen = []
    fmt = _make_fake_format(seen)
    plan_g = _make_fake_plan(fmt, grouped=True)

    # Empty and mismatched lengths raise before any _prepare_one call.
    prepared = []

    class _Handle:
        def __init__(self, idx):
            self._impl = idx
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(lin, '_prepare_one', lambda *a, **kw: prepared.append(_Handle(len(prepared))) or prepared[-1])

    with pytest.raises(IndexError):
        lin.prepare_weight([], plan=plan_g)
    with pytest.raises(ValueError, match='matching lengths'):
        lin.prepare_weight([torch.zeros(2, 4)], plan=plan_g, scales=[torch.zeros(1, 4), torch.zeros(1, 4)])
    with pytest.raises(IndexError):
        lin.fuse_weight(([], []), plan=plan_g)
    with pytest.raises(ValueError, match='matching lengths'):
        lin.fuse_weight(([torch.zeros(2, 4)], [torch.zeros(2, 4), torch.zeros(2, 4)]), plan=plan_g)
    assert prepared == []

    # Unsupported gate_up_block raises before allocating any handle.
    bad_plan = _make_fake_plan(fmt, grouped=True, gate_up_block=0)
    with pytest.raises(NotImplementedError):
        lin.fuse_weight(
            ([torch.zeros(2, 4), torch.zeros(2, 4)], [torch.zeros(2, 4), torch.zeros(2, 4)]),
            plan=bad_plan,
        )
    assert prepared == []

    # Streaming: prepare_weight yields expert 0, prepares it, then normalizes expert 1.
    events = []
    orig_norm = lin._normalize_params

    def spy_norm(*a, **kw):
        events.append('norm')
        return orig_norm(*a, **kw)

    def spy_prep(*a, **kw):
        events.append('prep')
        h = _Handle(len(prepared))
        prepared.append(h)
        return h

    monkeypatch.setattr(lin, '_normalize_params', spy_norm)
    monkeypatch.setattr(lin, '_prepare_one', spy_prep)
    ws = [torch.zeros(2, 4) for _ in range(3)]
    lin.prepare_weight(ws, plan=plan_g)
    assert events == ['norm', 'prep', 'norm', 'prep', 'norm', 'prep']

    # Mid-stream failure closes all previously allocated handles.
    created = []

    def fail_on_second(*a, **kw):
        if len(created) == 1:
            raise RuntimeError('boom')
        h = _Handle(0)
        created.append(h)
        return h

    monkeypatch.setattr(lin, '_prepare_one', fail_on_second)
    with pytest.raises(RuntimeError, match='boom'):
        lin.fuse_weight((ws, ws), plan=plan_g)
    assert len(created) == 1 and created[0].closed


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('g', [32, 128])
def test_prepare_and_fuse_awq_cpu_vs_cuda_bit_exact(g):
    from lmdeploy.turbomind.linear import get_linear
    from lmdeploy.turbomind.weight_format import AWQFormat

    torch.manual_seed(7)
    lin = get_linear()
    k, n = 512, 512
    qw1 = torch.randint(-2**31, 2**31 - 1, (k, n // 8), dtype=torch.int32)
    sc1 = torch.randn(k // g, n, dtype=torch.float16) * 0.05
    qz1 = torch.randint(-2**31, 2**31 - 1, (k // g, n // 8), dtype=torch.int32)
    qw2 = torch.randint(-2**31, 2**31 - 1, (k, n // 8), dtype=torch.int32)
    sc2 = torch.randn(k // g, n, dtype=torch.float16) * 0.05
    qz2 = torch.randint(-2**31, 2**31 - 1, (k // g, n // 8), dtype=torch.int32)

    plan = lin.get_weight_plan(weight_format=AWQFormat(block_in=g), dtype=torch.float16)
    wc = lin.prepare_weight(qw1, plan=plan, scales=sc1, zeros=qz1)
    wg = lin.prepare_weight(qw1.cuda(), plan=plan, scales=sc1.cuda(), zeros=qz1.cuda())
    x = torch.randn(4, k, dtype=torch.float16, device='cuda')
    ep = lin.get_exec_plan(x, wc)
    assert (lin(x, wc, exec_plan=ep)[0] - lin(x, wg, exec_plan=ep)[0]).abs().max().item() == 0.0
    wc.close()
    wg.close()

    plan_f = lin.get_weight_plan(weight_format=AWQFormat(block_in=g), dtype=torch.float16, fusion_type='silu')
    if plan_f._impl.gate_up(turbomind._tm.ActivationType.kSilu, n):
        wfc = lin.fuse_weight((qw1, qw2), plan=plan_f, scales=(sc1, sc2), zeros=(qz1, qz2))
        wfg = lin.fuse_weight(
            (qw1.cuda(), qw2.cuda()),
            plan=plan_f,
            scales=(sc1.cuda(), sc2.cuda()),
            zeros=(qz1.cuda(), qz2.cuda()),
        )
        ep_f = lin.get_exec_plan(x, wfc)
        assert (lin(x, wfc, exec_plan=ep_f)[0] - lin(x, wfg, exec_plan=ep_f)[0]).abs().max().item() == 0.0
        wfc.close()
        wfg.close()
