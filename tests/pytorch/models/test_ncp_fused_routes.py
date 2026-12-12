# Copyright (c) OpenMMLab. All rights reserved.
"""NCP routing across CUDA Graph replay and weight reload."""
from dataclasses import replace

import pytest
import torch
from test_ncp import make_config
from torch.nn import functional as F

from lmdeploy.pytorch.backends.mudd import CrossMuddBuildSpec, SelfMuddBuildSpec, SelfMuddWeights
from lmdeploy.pytorch.models.ncp.routing import NCPCrossRoute

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA MUDD routing')
requires_hopper = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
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
    is_self = isinstance(w, SelfMuddWeights)
    bias = w.static_weight if is_self else w.static_logits
    prob = (score.reshape(len(current), *bias.shape).float() + bias.float()).softmax(-1)
    normed = [s.float() * _inverse(s) * (w.source_norm + 1).float() for s in sources]
    outputs = []
    for role, base in enumerate(residuals):
        mix = sum(prob[:, role, i:i + 1] * x for i, x in enumerate(normed))
        inv = _inverse(mix)
        if is_self and len(sources) == 4:
            mix = mix.bfloat16().float()
        update = mix * inv * (w.post_norm[role] + 1).float()
        if not is_self:
            update = w.gate[role].float().tanh() * update
        outputs.append((base.float() + update).bfloat16())
    return outputs


def _check(outputs, reference, atol, rtol, rel_l2):
    for actual, expected in zip(outputs, reference, strict=True):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        d = (actual.float() - expected.float()).abs()
        assert (d <= atol + rtol * expected.float().abs()).all()
        assert d.norm() <= rel_l2 * expected.float().norm().clamp_min(1.e-12)


def _eager_and_replay(run, refresh):
    yield run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    refresh()
    graph.replay()
    yield captured


@pytest.mark.parametrize('stage,sources,shared', [
    ('predictor', 3, True), ('predictor', 3, False),
    ('decoder', 3, True), ('decoder', 3, False), ('decoder', 5, False),
])
@torch.inference_mode()
def test_ordered_cross_mix(stage, sources, shared):
    from lmdeploy.pytorch.kernels.cuda.mudd.cross_route.ordered import cross_route

    g = torch.Generator(device='cuda').manual_seed(89)
    route = NCPCrossRoute(make_config(hidden_size=4096), sources, torch.bfloat16, 'cuda', stage)
    for p in route.parameters():
        p.uniform_(-.1, .1, generator=g)
    route.gate_param.copy_(route.gate_param.new_tensor([.25, -.5, .75, -1.]))
    spec = CrossMuddBuildSpec(route.eps, route.materialize_projection)
    weights = route._weights()
    n = 17
    x = _rows(n, g)
    inv = _inverse(x)
    inputs = tuple(_rows(n, g) for _ in range(1 if shared else 4))
    streams = inputs * 4 if shared else inputs
    # Text rows can revisit the same concept, including across request boundaries.
    indices = (torch.arange(n, device='cuda') * 3 % 5) if sources == 5 else None
    bank = tuple(_rows(5 if indices is not None else n, g) for _ in range(sources))

    def run():
        return cross_route(spec, weights, x, bank, streams, inv, source_rows=indices)

    def refresh():
        if indices is not None:
            indices.add_(1).remainder_(len(bank[0]))
        else:
            for t in (x, *bank, *inputs):
                t.copy_(_rows(n, g))
            inv.copy_(_inverse(x))

    for output in _eager_and_replay(run, refresh):
        selected = bank if indices is None else tuple(b.index_select(0, indices) for b in bank)
        expected = _reference(x, selected, streams, inv, weights)
        _check(output, expected, .025, .015, .008)


@pytest.mark.parametrize('sources', [3, 4])
@torch.inference_mode()
def test_ordered_self_mix(sources):
    from lmdeploy.pytorch.kernels.cuda.mudd.self_route.ordered import self_mudd_route

    g = torch.Generator(device='cuda').manual_seed(734 + sources)

    def rand(*shape):
        return torch.randn(shape, generator=g, device='cuda', dtype=torch.bfloat16)

    width = 4 * sources
    spec = SelfMuddBuildSpec(sources, 4, 1.e-6, 'concept')
    weights = SelfMuddWeights(router_norm=rand(4096) / 8, source_norm=rand(4096) / 8,
                              router_w1=rand(width, 4096) / 64, router_w2=rand(width, width) / 8,
                              static_weight=rand(4, sources) / 4, post_norm=rand(4, 4096) / 8)
    x = _rows(17, g)
    history = tuple(_rows(len(x), g) for _ in range(sources - 1))

    def run():
        return self_mudd_route(x, history, weights, spec)

    def refresh():
        for t in (x, *history):
            t.copy_(_rows(len(x), g))

    for output in _eager_and_replay(run, refresh):
        expected = _reference(x, (*history, x), (x,) * 4, _inverse(x), weights)
        _check(output, expected, .035, .02, .012)


@torch.inference_mode()
def test_ordered_self_four_sources_round_mix_after_rms_stats():
    from lmdeploy.pytorch.kernels.cuda.mudd.self_route.ordered import self_mudd_route

    spec = SelfMuddBuildSpec(4, 4, 1.e-6, 'concept')
    x = torch.full((2, 4096), -.9375, device='cuda', dtype=torch.bfloat16)
    pattern = x.new_tensor([1., 2.]).repeat(len(x), 2048)
    history = (pattern, pattern.flip(-1), torch.ones_like(x))
    # Uniform scores give a mix near 0.47434, which rounds up to 0.474609375.
    # The negative residual makes that change visible even in the final BF16 output.
    weights = SelfMuddWeights(router_norm=x.new_zeros(4096), source_norm=x.new_zeros(4096),
                              router_w1=x.new_zeros(16, 4096), router_w2=x.new_zeros(16, 16),
                              static_weight=x.new_zeros(4, 4), post_norm=x.new_zeros(4, 4096))

    def run():
        return self_mudd_route(x, history, weights, spec)

    def refresh():
        for t in (x, *history):
            t.neg_()

    for output in _eager_and_replay(run, refresh):
        expected = _reference(x, (*history, x), (x,) * 4, _inverse(x), weights)
        for actual, ref in zip(output, expected, strict=True):
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)


@requires_hopper
@pytest.mark.parametrize('family', ['full', 'two', 'three', 'tiled'])
@torch.inference_mode()
def test_cross_route_reuses_program_for_sliced_indices(family):
    """Moving an index slice by one int64 keeps the same scalar loads."""
    from lmdeploy.pytorch.kernels.cuda.mudd.cross_route import fused, split

    g = torch.Generator(device='cuda').manual_seed(271)
    route = NCPCrossRoute(make_config(hidden_size=4096), 5, torch.bfloat16, 'cuda', 'decoder')
    for param in route.parameters():
        param.uniform_(-.1, .1, generator=g)
    route.prepare_router_weights()
    weights = route._weights()
    n = 29
    x = _rows(n, g).contiguous()
    sources = tuple(_rows(8, g).contiguous() for _ in range(5))
    inv = _inverse(x)
    table = fused.create_cross_gelu_table(x.device)
    indices = torch.arange(n, device='cuda') // 4
    shifted = indices.new_empty(n + 1)[1:].copy_(indices)

    def run(ids):
        if family == 'full':
            return fused.cross_route_full(x, sources, (x,) * 4, inv, weights, table, source_rows=ids)
        return split.cross_route_split(x, sources, (x,) * 4, inv, weights, source_rows=ids,
                                       separate_coefficients=family == 'three', tiled_projection=family == 'tiled')

    def variants():
        kernels = ((fused._cross_route_full,) if family == 'full' else
                   (split._project_and_norm, split._mix_streams if family == 'three' else split._score_and_mix))
        return [len(kernel.device_caches[x.device.index][0]) for kernel in kernels]

    reference = run(indices)
    counts = variants()
    torch.testing.assert_close(run(shifted), reference, rtol=0, atol=0)
    assert variants() == counts


@requires_hopper
@pytest.mark.parametrize('family,layout', [(0, 'independent'), (1, 'feature-strided'), (2, 'feature-strided'),
                                          (2, 'shared'), (2, 'independent'), (3, 'feature-strided')])
@pytest.mark.parametrize('n,s', [(17, 3), (23, 5)])
@torch.inference_mode()
def test_cross_route_replays_reloaded_weights(family, layout, n, s):
    from lmdeploy.pytorch.kernels.cuda.mudd.cross_route.fused import create_cross_gelu_table, cross_route_full
    from lmdeploy.pytorch.kernels.cuda.mudd.cross_route.split import cross_route_split

    config = make_config(hidden_size=4096)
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


@requires_hopper
@pytest.mark.parametrize('sources,inputs', [(2, 2), (2, 3), (3, 2), (3, 3)])
@torch.inference_mode()
def test_self_attention_input_norm_replays_reloaded_weights(sources, inputs, monkeypatch):
    from lmdeploy.pytorch.backends.mudd import SelfMuddInputNorm
    from lmdeploy.pytorch.kernels.cuda.residual_rms_norm import normalize_streams
    from lmdeploy.pytorch.models.ncp.routing import NCPSelfRoute

    config = make_config(hidden_size=4096)
    route = NCPSelfRoute(config, (sources - 2) * config.self_mudd_block_size, 8, torch.bfloat16, 'cuda')
    g = torch.Generator(device='cuda').manual_seed(129)
    current = _rows(32, g)
    if not route.operator.supports_input_norm(current):
        pytest.skip('Fused Hopper input normalization is unavailable')
    history = tuple(_rows(32, g) for _ in range(sources - 1))
    for p in route.parameters():
        p.uniform_(-.15, .15, generator=g)
    route.prepare_router_weights()
    # The fused input norm consumes ordered Self outputs. Use that same mix as the separate-norm oracle.
    monkeypatch.setattr('lmdeploy.pytorch.backends.cuda.mudd._hopper_self', lambda: None)
    norm = SelfMuddInputNorm(_rows(1, g).flatten().contiguous(), inputs)

    def check(actual):
        raw = route(current, history, decoding=True)
        normalized = normalize_streams(raw[:inputs], norm.gain, 4096 if inputs == 3 else 2048)
        for observed, expected in zip(actual[:inputs], normalized, strict=True):
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual[3], raw[3], rtol=0, atol=0)
        if inputs == 2:
            assert actual[2].data_ptr() == actual[1].data_ptr()

    check(route(current, history, decoding=True, input_norm=norm))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = route(current, history, decoding=True, input_norm=norm)
    route.source_norm.weight.add_(.25)
    route.prepare_router_weights()
    norm.gain.neg_()
    current.copy_(_rows(32, g))
    graph.replay()
    check(result)


@requires_hopper
def test_cross_gelu_table_capture_guard(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda.mudd.cross_route import fused

    monkeypatch.setattr(fused, '_GELU_TABLE_CACHE', {})
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    with pytest.raises(RuntimeError, match='before CUDA graph capture'):
        fused.create_cross_gelu_table('cuda:0')

    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    table = fused.create_cross_gelu_table('cuda:0')
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    assert fused.create_cross_gelu_table('cuda:0') is table
