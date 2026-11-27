# Copyright (c) OpenMMLab. All rights reserved.
"""Cross-MUDD routing across CUDA Graph replay and weight reload."""
from dataclasses import replace

import pytest
import torch
from test_ncp import make_config
from torch.nn import functional as F

from lmdeploy.pytorch.models.ncp.routing import NCPCrossRoute

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                                reason='Hopper BF16 routing')


def _rows(n, generator):
    return torch.randn(n, 8192, device='cuda', dtype=torch.bfloat16, generator=generator)[:, ::2]


def _inverse(x):
    return (x.float().square().mean(-1, keepdim=True) + 1.e-6).rsqrt()


def _reference(current, sources, residuals, reciprocal, w):
    x = (current.float() * reciprocal.float() * (w.router_norm + 1).float()).bfloat16()
    hidden = F.linear(x.float(), w.router_w1.float()).bfloat16()
    hidden = F.gelu(hidden.float()).bfloat16()
    score = F.linear(hidden.float(), w.router_w2.float()).bfloat16()
    bias = w.static_logits
    prob = (score.reshape(len(current), *bias.shape).float() + bias.float()).softmax(-1)
    normed = [s.float() * _inverse(s) * (w.source_norm + 1).float() for s in sources]
    outputs = []
    for role, base in enumerate(residuals):
        mix = sum(prob[:, role, i:i + 1] * x for i, x in enumerate(normed))
        inv = _inverse(mix)
        update = mix * inv * (w.post_norm[role] + 1).float()
        update = w.gate[role].float().tanh() * update
        outputs.append((base.float() + update).bfloat16())
    return outputs


def _check(outputs, reference, atol, rtol, rel_l2):
    for actual, expected in zip(outputs, reference, strict=True):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        d = (actual.float() - expected.float()).abs()
        assert (d <= atol + rtol * expected.float().abs()).all()
        assert d.norm() <= rel_l2 * expected.float().norm().clamp_min(1.e-12)


@pytest.mark.parametrize('family,layout', [(0, 'independent'), (1, 'feature-strided'), (2, 'feature-strided'),
                                          (2, 'shared'), (2, 'independent'), (3, 'feature-strided')])
@pytest.mark.parametrize('n,s', [(17, 3), (23, 5)])
@torch.inference_mode()
def test_cross_route_replays_reloaded_weights(family, layout, n, s):
    from lmdeploy.pytorch.kernels.cuda.mudd.cross_route.fused import create_cross_gelu_table, cross_route_full
    from lmdeploy.pytorch.kernels.cuda.mudd.cross_route.split import cross_route_split

    config = make_config(hidden_size=4096, numerical_reference='xtuner')
    route = NCPCrossRoute(config, s, torch.bfloat16, 'cuda', 'predictor' if s == 3 else 'decoder')
    g = torch.Generator(device='cuda').manual_seed(273)
    for p in route.parameters():
        p.uniform_(-.2, .2, generator=g)
    route.gate_param.zero_()
    route.prepare_router_weights()
    if layout == 'feature-strided':
        x = _rows(n, g)
        sources = tuple(_rows(n, g) for _ in range(s))
        streams = (x, x, _rows(n, g), _rows(n, g))
    else:
        def row_slice(stride):
            return torch.randn(n * stride, 4096, device='cuda', dtype=torch.bfloat16, generator=g)[::stride]

        x = row_slice(2)
        sources = tuple(row_slice(i + 2) for i in range(s))
        streams = (x,) * 4 if layout == 'shared' else tuple(row_slice(i + 2) for i in range(4))
    # Supply a strided caller-owned inverse different from inverse_rms(x).
    inv = torch.empty(n, 2, device='cuda')[:, :1].copy_(_inverse(x) * .6)
    captures = (x, *sources, *streams, inv)
    copies = [t.clone() for t in captures]
    weights = route._weights()
    table = create_cross_gelu_table(x.device)

    def run(w):
        if family == 0:
            return route.operator(x, sources, streams, inv, w, decoding=True)
        if family == 1:
            return cross_route_full(x, sources, streams, inv, w, table)
        return cross_route_split(x, sources, streams, inv, w, separate_coefficients=family == 3)

    before = run(weights)
    assert all(torch.equal(v, b) for v, b in zip(before, streams))
    assert len({v.data_ptr() for v in before}) == 4
    assert all(v.data_ptr() not in {i.data_ptr() for i in captures} for v in before)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        observed = run(weights)
    route.router_w1.weight.neg_()
    route.source_norm_weight.add_(.125)
    route.gate_param.fill_(.4)
    route.prepare_router_weights()
    reloaded = route._weights()
    for field in ('router_w1', 'router_w2', 'router_gain', 'source_gain', 'post_gain', 'gate'):
        assert getattr(reloaded, field).data_ptr() == getattr(weights, field).data_ptr()
    graph.replay()
    expected = _reference(x, sources, streams, inv, weights)
    _check(observed, expected, .025, .015, .008)
    raw = replace(weights, router_gain=None, source_gain=None, post_gain=None)
    _check(run(raw), expected, .025, .015, .008)
    assert all(torch.equal(v, saved) for v, saved in zip(captures, copies))
    assert any(not torch.equal(a, b) for a, b in zip(before, observed))
