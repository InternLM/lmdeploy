# Copyright (c) OpenMMLab. All rights reserved.

import pytest
import torch
from test_ncp import make_config
from test_ncp_cache import make_inputs
from torch import nn

from lmdeploy.pytorch.models.ncp.layers import NCPLayer, NCPNorm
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

    def forward(self, current, history):
        expected = [0] + list(range(self.block_size, self.number, self.block_size))
        assert [int(x[0, 0]) for x in history] == expected
        assert int(current[0, 0]) == self.number
        self.seen.append(tuple(x.data_ptr() for x in history))
        return (current,) * 4


class CrossStub(nn.Module):
    def __init__(self, sources, calls):
        super().__init__()
        self.num_sources, self.calls = sources, calls

    def forward(self, current, bank, streams, reciprocal):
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
    assert len(reductions) == (sum(counts) + depth if counts else 0)
    for group in calls:
        assert all(call[0] == group[0][0] for call in group)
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
    weights = route.route_weights(x, inv)
    torch.testing.assert_close(weights.float().sum(-1), torch.ones(3, 4, device='cuda'), atol=0.005, rtol=0)
    output = route(x, tuple(x for _ in range(sources)), streams, inv)
    assert all(torch.equal(a, b) for a, b in zip(output, streams))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA MUDD')
@pytest.mark.parametrize('stage,sources', [('predictor', 3), ('decoder', 3), ('decoder', 5)])
def test_single_row_cross_scores_round_after_accumulation(stage, sources):
    from lmdeploy.pytorch.kernels.cuda.mudd.xtuner.cross_route import cross_scores

    route = NCPCrossRoute(make_config(hidden_size=4096), sources, torch.bfloat16, 'cuda', stage)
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA TE MLP')
@pytest.mark.parametrize('stage,rows',
                         [('encoder', 513), ('predictor', 2049), ('decoder', 1)])
@torch.inference_mode()
def test_mlp_projects_packed_rows(stage, rows):
    from torch.nn import functional as F
    from transformer_engine.pytorch import LayerNormLinear
    layer = NCPLayer(make_config(hidden_size=128, intermediate_size=256), 0, torch.bfloat16, 'cuda',
                     layer_id=0, clock='text')
    for param in layer.parameters():
        param.uniform_(-0.1, 0.1)
    row_layout = NCPRowLayout(stage, rows)
    reference = LayerNormLinear(128, 512, eps=1e-6, bias=False, normalization='RMSNorm',
                                params_dtype=torch.bfloat16, zero_centered_gamma=True, device='cuda').eval()
    reference.weight = layer.fc1.weight
    reference.layer_norm_weight = layer.post_norm.weight
    x = torch.randn(rows, 128, device='cuda', dtype=torch.bfloat16)
    projected = reference(x)
    gate, up = projected.chunk(2, -1)
    activated = (F.silu(gate.float()) * up.float()).to(x.dtype)
    fc2 = F.linear(activated, layer.fc2.weight)
    expected = x + F.rms_norm(fc2, (128,), layer.mlp_output_norm.weight + 1.0, 1e-6)
    actual = layer.forward_mlp(x, row_layout)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()
