# Copyright (c) OpenMMLab. All rights reserved.

import pytest
import torch
from test_ncp import make_config
from test_ncp_cache import make_inputs
from torch import nn

from lmdeploy.pytorch.models.ncp.layers import NCPNorm
from lmdeploy.pytorch.models.ncp.metadata import NCPMetadata, NCPRowLayout
from lmdeploy.pytorch.models.ncp.model import NCPStack
from lmdeploy.pytorch.models.ncp.routing import NCPCrossRoute, NCPSelfRoute


def layout(histories, counts, stage, prompts=None):
    metadata = NCPMetadata.build(make_inputs(histories, counts, list(range(1, len(counts) + 1)), prompts).sequence_info)
    return NCPRowLayout.build(metadata, stage)


@pytest.mark.parametrize('stage', ['encoder', 'predictor', 'decoder'])
def test_stage_rows_follow_selected_clock(stage):
    concept = stage == 'predictor'
    assert layout([0], [64], stage).num_rows == (16 if concept else 64)
    assert layout([259, 0], [1, 4], stage, [256, 64]).num_rows == (2 if concept else 5)
    assert layout([259, 0], [1, 1], stage, [256, 64]).num_rows == (1 if concept else 2)
    assert layout([260], [1], stage, [256]).num_rows == (0 if concept else 1)
    assert layout([0], [0], stage).num_rows == 0


@pytest.mark.parametrize('history,count,prompt', [(255, 2, 256), (256, 2, 256), (4095, 4, 4098)])
def test_phase_crossing_is_rejected_before_layers(history, count, prompt):
    with pytest.raises(ValueError, match='Split NCP rows'):
        layout([history], [count], 'encoder', [prompt])


def test_long_prompt_cutoff_and_reorder():
    assert layout([4095], [1], 'predictor', [4098]).num_rows == 1
    assert layout([4096], [1], 'predictor', [4098]).num_rows == 0
    before = layout([259, 0], [1, 4], 'predictor', [256, 64])
    after = layout([0, 259], [4, 1], 'predictor', [64, 256])
    assert before == after


class LayerStub(nn.Module):
    def __init__(self, number):
        super().__init__()
        self.number = number

    def forward(self, streams, *args):
        return torch.full_like(streams[0], self.number)


class RouteStub(nn.Module):
    def __init__(self, number, block_size, seen):
        super().__init__()
        self.number, self.block_size, self.seen = number, block_size, seen

    def forward(self, current, history, decoding=False):
        expected = [0] + list(range(self.block_size, self.number, self.block_size))
        assert [int(x[0, 0]) for x in history] == expected
        assert int(current[0, 0]) == self.number
        self.seen.append(tuple(x.data_ptr() for x in history))
        return (current,) * 4


class CrossStub(nn.Module):
    def __init__(self, sources, calls):
        super().__init__()
        self.num_sources, self.calls = sources, calls

    def forward(self, current, bank, streams, reciprocal, decoding=False):
        self.calls.append((tuple(x.data_ptr() for x in bank), reciprocal.data_ptr()))
        return streams


@pytest.mark.parametrize('stage,depth,counts', [('encoder', 8, ()), ('predictor', 16, (3,)), ('decoder', 8, (3, 5))])
def test_depth_sources_bank_normalization_and_shared_reciprocal(stage, depth, counts, monkeypatch):
    from lmdeploy.pytorch.kernels.cuda.mudd import router
    c = make_config(encoder_layers=8, predictor_layers=16, decoder_layers=8)
    stack = NCPStack(c, stage, counts, torch.bfloat16, 'meta')
    stack.layers = nn.ModuleList(LayerStub(i + 1) for i in range(depth))
    seen, calls, reductions = [], [[] for _ in counts], []
    routes = nn.ModuleList(RouteStub(i + 1, 4, seen) for i in range(depth))
    stack.cross_route_groups = nn.ModuleList(nn.ModuleList(CrossStub(n, group) for _ in range(depth))
                                           for n, group in zip(counts, calls))
    if stack.concept_routes is not None:
        stack.concept_routes = nn.ModuleList(nn.Identity() for _ in range(depth))
    monkeypatch.setattr(NCPNorm, 'forward', lambda self, value: value)

    def reciprocal(x, eps):
        reductions.append(x.data_ptr())
        return x.new_ones((*x.shape[:-1], 1))

    monkeypatch.setattr(router, 'shared_inverse_rms', reciprocal)
    rows = torch.zeros(3, 16)
    banks = tuple(tuple(torch.full_like(rows, j + 1) for j in range(n)) for n in counts)
    row_layout = NCPRowLayout(stage, 3)
    output, sources = stack(rows, routes, row_layout, None, None, None, None, None,
                             banks, torch.zeros_like(rows) if stage == 'decoder' else None)
    assert len(seen) == depth and torch.equal(output, torch.full_like(rows, depth))
    assert [int(x[0, 0]) for x in sources] == ([] if stage == 'decoder' else [0] + list(range(4, depth + 1, 4)))
    assert len(reductions) == (depth if counts else 0)
    for bank, group in zip(banks, calls):
        assert all(call[0] == tuple(x.data_ptr() for x in bank) for call in group)
    if stage == 'decoder':
        assert all(a[1] == b[1] for a, b in zip(*calls))
    # Dummy work has no router, attention, normalization or state mutation.
    previous = len(reductions)
    result, _ = stack(rows[:0], routes, NCPRowLayout(stage, 0), None, None, None, None, None,
                       tuple(tuple(x[:0] for x in bank) for bank in banks), rows[:0] if stage == 'decoder' else None)
    assert result.shape == (0, 16) and len(reductions) == previous


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA MUDD')
@pytest.mark.parametrize('stage,index,depth',
                         [('encoder', 0, 8), ('encoder', 7, 8), ('predictor', 12, 16), ('predictor', 15, 16)])
@torch.inference_mode()
def test_self_route_only_r_and_zero_update(stage, index, depth):
    route = NCPSelfRoute(make_config(hidden_size=4096), index, depth, torch.bfloat16, 'cuda', stage)
    for param in route.parameters():
        param.zero_()
    route.post_norm.fill_(-1)
    x = torch.randn(3, 4096, device='cuda', dtype=torch.bfloat16)
    history = tuple(torch.randn_like(x) for _ in range(route.num_sources - 1))
    output = route(x, history)
    assert all(torch.equal(stream, x) for stream in output)
    if route.compute_streams == 1:
        assert all(stream.data_ptr() == output[0].data_ptr() for stream in output)
    with pytest.raises(ValueError, match='history'):
        route(x, history[:-1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA MUDD')
@pytest.mark.parametrize('stage,sources', [('predictor', 3), ('decoder', 3), ('decoder', 5)])
@torch.inference_mode()
def test_cross_router_zero_gate_and_normalized_weights(stage, sources):
    from lmdeploy.pytorch.kernels.cuda.mudd.router import shared_inverse_rms
    route = NCPCrossRoute(make_config(hidden_size=4096), sources, torch.bfloat16, 'cuda', stage)
    for param in route.parameters():
        param.uniform_(-0.1, 0.1)
    route.gate_param.zero_()
    x = torch.randn(3, 4096, device='cuda', dtype=torch.bfloat16)
    streams = tuple(torch.randn_like(x) for _ in range(4))
    inv = shared_inverse_rms(x, route.eps)
    from lmdeploy.pytorch.kernels.cuda.mudd.cross_route.ordered import cross_scores
    scores = cross_scores(x, inv, route._weights(), route.materialize_projection)
    weights = torch.softmax(scores.float() + route.static_logits.float(), dim=-1).to(x.dtype)
    torch.testing.assert_close(weights.float().sum(-1), torch.ones(3, 4, device='cuda'), atol=0.005, rtol=0)
    output = route(x, tuple(x for _ in range(sources)), streams, inv)
    assert all(torch.equal(a, b) for a, b in zip(output, streams))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA MUDD')
@pytest.mark.parametrize('stage,sources', [('predictor', 3), ('decoder', 3), ('decoder', 5)])
def test_single_row_cross_scores_round_after_accumulation(stage, sources):
    from lmdeploy.pytorch.kernels.cuda.mudd.cross_route.ordered import cross_scores

    config = make_config(hidden_size=4096)
    route = NCPCrossRoute(config, sources, torch.bfloat16, 'cuda', stage)
    route.router_norm_weight.zero_()
    route.router_w1.weight.zero_()
    route.router_w1.weight[:, 0] = 1
    route.router_w2.weight.zero_()
    hidden = route.router_w2.weight.new_full((1, 4096), 8)
    # GELU(8) rounds to 8 in BF16. After cancellation the W2 dot product
    # lies just above the midpoint between 1 and the next BF16 value.
    terms = hidden.new_tensor([1, 2**-8, 1, 2**-23, -1])
    route.router_w2.weight[:, :5] = terms / 8
    scores = cross_scores(hidden, hidden.new_ones((1, 1)), route._weights(), route.materialize_projection)
    torch.testing.assert_close(scores, hidden.new_full((1, 4, sources), 1 + 2**-7), rtol=0, atol=0)

    if stage == 'decoder' and torch.cuda.get_device_capability() == (9, 0):
        from lmdeploy.pytorch.kernels.cuda.mudd.cross_route.decode_scores import decode_scores

        route.static_logits.zero_()
        route.source_norm_weight.zero_()
        route.post_norm_weight.zero_()
        route.gate_param.zero_()
        route.prepare_router_weights()
        weights = route._weights()
        inverse = hidden.new_ones((1, 1))
        decoded = decode_scores(hidden, inverse, weights.router_gain, weights.router_w1,
                                weights.router_w2, route.materialize_projection)
        torch.testing.assert_close(decoded, scores, rtol=0, atol=0)
        for decoding in (False, True):
            streams = (hidden,) * 4
            result = route(hidden, (hidden,) * sources, streams, inverse, decoding=decoding)
            assert all(torch.equal(a, b) for a, b in zip(result, streams))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA TE MLP')
@pytest.mark.parametrize('stage,rows',
                         [('encoder', 513), ('predictor', 2049), ('decoder', 1)])
@torch.inference_mode()
def test_mlp_projects_packed_rows(stage, rows):
    from torch.nn import functional as F

    from lmdeploy.pytorch.nn.residual_mlp import ResidualMLP
    clock = 'concept' if stage == 'predictor' else 'text'
    op = ResidualMLP()
    torch.manual_seed(42)
    def tensor(*shape):
        return torch.randn(*shape, device='cuda', dtype=torch.bfloat16) * 0.02
    attention, residual = tensor(rows, 4096), tensor(rows, 4096)
    scales = tuple(tensor(4096) for _ in range(3))
    fc1, fc2 = tensor(512, 4096), tensor(4096, 256)
    block = 2048 if clock == 'concept' else 4096
    actual = op(attention, residual, *scales, fc1, fc2, block)
    def rms(x, scale):
        return F.rms_norm(x.float(), (4096,), (scale + 1.0).float(), 1e-6).bfloat16()
    hidden = residual + rms(attention, scales[0])
    gate, up = F.linear(rms(hidden, scales[1]), fc1).chunk(2, dim=-1)
    activated = (F.silu(gate.float()) * up.float()).bfloat16()
    expected = hidden + rms(F.linear(activated, fc2), scales[2])
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.055)
    assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA route normalization')
@pytest.mark.parametrize('count,block', [(2, 2048), (3, 4096)])
@torch.inference_mode()
def test_grouped_input_norm_replays_reloaded_gain(count, block):
    from lmdeploy.pytorch.kernels.cuda.residual_rms_norm import input_rms, normalize_streams
    from lmdeploy.pytorch.models.ncp.layers import refresh_buffer

    norm = NCPNorm(4096, 1.e-6, 'zero_centered', torch.bfloat16, 'cuda')
    norm.weight.uniform_(-.2, .2)
    streams = tuple(torch.randn(3, 8192, device='cuda', dtype=torch.bfloat16)[:, ::2] for _ in range(count))
    refresh_buffer(norm, 'gain', norm.weight + 1.)
    normalize_streams(streams, norm.gain, block)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = normalize_streams(streams, norm.gain, block)
    norm.weight.add_(.5)
    refresh_buffer(norm, 'gain', norm.weight + 1.)
    graph.replay()
    for x, actual in zip(streams, outputs):
        assert torch.equal(actual, input_rms(x, norm.weight, block))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA MUDD')
@pytest.mark.parametrize('stage,sources,rows,shared', [
    ('predictor', 3, 8, True), ('decoder', 3, 32, False), ('decoder', 5, 1, True),
])
@torch.inference_mode()
def test_decode_cross_route_matches_reference(stage, sources, rows, shared):
    config = make_config(hidden_size=4096)
    route = NCPCrossRoute(config, sources, torch.bfloat16, 'cuda', stage)
    generator = torch.Generator(device='cuda').manual_seed(89)
    for weight in route.parameters():
        weight.uniform_(-.1, .1, generator=generator)
    route.prepare_router_weights()
    current = torch.randn(rows, 8192, dtype=torch.bfloat16, device='cuda', generator=generator)[:, ::2]
    inputs = tuple(
        torch.randn(current.shape, device='cuda', dtype=current.dtype, generator=generator)
        for _ in range(4))
    streams = (inputs[0],) * 4 if shared else inputs
    bank = tuple(
        torch.randn(current.shape, device='cuda', dtype=current.dtype, generator=generator)
        for _ in range(sources))
    inverse = route.operator.inverse_rms(current)
    expected = route(current, bank, streams, inverse)
    result = route(current, bank, streams, inverse, decoding=True)
    for actual, ref in zip(result, expected):
        assert torch.equal(actual, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA MUDD')
@pytest.mark.parametrize('stage,index,depth,count', [
    ('predictor', 4, 16, 8), ('predictor', 8, 16, 8), ('predictor', 12, 16, 8),
    ('predictor', 15, 16, 8), ('encoder', 1, 8, 1), ('decoder', 6, 8, 32), ('decoder', 7, 8, 32),
])
@torch.inference_mode()
def test_decode_self_route_matches_reference(stage, index, depth, count):
    config = make_config(hidden_size=4096)
    route = NCPSelfRoute(config, index, depth, torch.bfloat16, 'cuda', stage)
    generator = torch.Generator(device='cuda').manual_seed(832 + index)
    for weight in route.parameters():
        weight.uniform_(-.1, .1, generator=generator)
    route.prepare_router_weights()
    rows = torch.randn(count, 8192, dtype=torch.bfloat16, device='cuda', generator=generator)[:, ::2]
    history = tuple(
        torch.randn(rows.shape, device='cuda', dtype=rows.dtype, generator=generator)
        for _ in range(route.num_sources - 1))
    expected = route(rows, history)
    actual = route(rows, history, decoding=True)
    assert all(torch.equal(x, y) for x, y in zip(actual, expected))


def _self_mudd_reference(current, history, router_norm, source_norm, post_norm, w1, w2, bias):
    """PyTorch reference for the three- and five-source four-output routes."""
    from torch.nn import functional as F

    def normalize(x, weight):
        xf = x.float()
        inv = (xf.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        return xf * inv * (weight + 1).float()

    dtype = current.dtype
    norm = normalize(current, router_norm).to(dtype)
    hidden = F.linear(norm.float(), w1.float()).to(dtype)
    hidden = F.gelu(hidden.float()).to(dtype)
    scores = F.linear(hidden.float(), w2.float()).to(dtype).view(len(current), *bias.shape)
    probs = (scores.float() + bias.float()).softmax(-1)
    sources = [normalize(x, source_norm) for x in (*history, current)]
    outputs = []
    for role in range(4):
        mixed = sum(probs[:, role, i:i + 1] * x for i, x in enumerate(sources))
        outputs.append((current.float() + normalize(mixed, post_norm[role])).to(dtype))
    return tuple(outputs)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason='Hopper Self-MUDD routing')
@pytest.mark.parametrize('sources,rows', [
    (3, 33), (3, 34),  # Four outputs cross the small-row threshold at 34 rows.
    (5, 511), (5, 512), (5, 513), (5, 528),  # Fused, dedicated, partial tile, full tile.
])
@torch.inference_mode()
def test_hopper_self_mudd_prefill_boundaries(sources, rows):
    pytest.importorskip('cutlass.cute')
    pytest.importorskip('cuda.bindings.driver')
    from lmdeploy.pytorch.kernels.cuda.mudd.self_route.hopper import prepare_prefill_layout, self_mudd

    generator = torch.Generator(device='cuda').manual_seed(734 + sources)

    def rand(*shape):
        return torch.randn(shape, generator=generator, device='cuda', dtype=torch.bfloat16)

    width = 4096
    w1, w2 = rand(4 * sources, width) / 64, rand(4 * sources, 4 * sources) / 8
    bias = rand(4, sources) / 4
    router_norm, source_norm, post_norm = rand(width) / 8, rand(width) / 8, rand(4, width) / 8
    weights = dict(router_norm=router_norm, router_gain=router_norm + 1, source_gain=source_norm + 1,
                   post_gain=post_norm + 1, router_w1=w1, router_w2=w2, static_weight=bias,
                   prefill_layout=prepare_prefill_layout(w1, w2, sources, 4))
    current = rand(rows, width)
    history = tuple(rand(rows, width) for _ in range(sources - 1))

    def run():
        clock = 'text' if sources == 3 else 'concept'
        return self_mudd(current, history, weights, clock, phase='prefill')

    def check(outputs):
        expected = _self_mudd_reference(current, history, router_norm, source_norm, post_norm, w1, w2, bias)
        assert len(outputs) == 4
        for actual, ref in zip(outputs, expected):
            torch.testing.assert_close(actual, ref, atol=0.035, rtol=0.02)
            delta = actual.float() - ref.float()
            assert delta.norm() <= 0.012 * ref.float().norm()

    check(run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for x in (current, *history):
        x.copy_(rand(rows, width))
    graph.replay()
    check(captured)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
                    reason='Hopper two-source Self routing')
@torch.inference_mode()
@pytest.mark.parametrize('packed_layout', [False, True])
def test_text_self_route_graph_uses_reloaded_projection(packed_layout, monkeypatch):
    if not packed_layout:
        monkeypatch.setattr('lmdeploy.pytorch.backends.cuda.mudd._hopper_self', lambda: None)
    pytest.importorskip('cuda.bindings.driver')
    pytest.importorskip('cuda.bindings.nvrtc')
    config = make_config(hidden_size=4096)
    route = NCPSelfRoute(config, 0, 8, torch.bfloat16, 'cuda', 'decoder')
    reference = NCPSelfRoute(config, 0, 8, torch.bfloat16, 'cuda', 'decoder')
    generator = torch.Generator(device='cuda').manual_seed(1052)
    for parameter in route.parameters():
        parameter.uniform_(-.2, .2, generator=generator)
    reference.load_state_dict(route.state_dict())
    reference.prepare_router_weights()
    route.prepare_router_weights()
    assert route.operator.impl.self_scores_runtime is not None
    assert 'packed_decode_w1' not in route.state_dict()
    assert not hasattr(route, 'packed_decode_w1')
    assert not hasattr(route, 'padded_router_w1')
    keys = set(reference.state_dict())
    for device in ('cpu', 'cuda'):
        route.to(device)
        impl = route.operator.impl
        assert impl.packed_decode_w1.device.type == device
        for tensor in impl.prefill_layout or ():
            assert tensor.device.type == device
        assert set(route.state_dict()) == keys
    address = route.operator.impl.packed_decode_w1.data_ptr()
    x = torch.randn(7, 4096, device='cuda', dtype=torch.bfloat16, generator=generator)
    history = (torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator),)
    before = route(x, history, decoding=True)
    assert all(torch.equal(a, b) for a, b in zip(before, reference(x, history, decoding=True)))

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = route(x, history, decoding=True)
    route.router_w1.weight.neg_()
    route.prepare_router_weights()
    reference.load_state_dict(route.state_dict())
    reference.prepare_router_weights()
    assert route.operator.impl.packed_decode_w1.data_ptr() == address
    graph.replay()
    expected = reference(x, history, decoding=True)
    assert any(not torch.equal(a, b) for a, b in zip(before, expected))
    for actual, ref in zip(captured, expected):
        torch.testing.assert_close(actual, ref, atol=0, rtol=0)


@pytest.mark.parametrize('kind', ['self', 'cross'])
def test_padded_router_projection_moves_to_meta(kind):
    config = make_config()
    if kind == 'self':
        route = NCPSelfRoute(config, 7, 8, torch.bfloat16, 'cpu')
    else:
        route = NCPCrossRoute(config, 3, torch.bfloat16, 'cpu', 'decoder')
    keys = set(route.state_dict())
    route.prepare_router_weights()
    assert route.operator.impl.padded_router_w1.device.type == 'cpu'
    route.to('meta')
    assert route.operator.impl.padded_router_w1.device.type == 'meta'
    assert set(route.state_dict()) == keys
