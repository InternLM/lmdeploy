# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.model_inputs import BuildModelContext
from lmdeploy.pytorch.models.glm5_next import Glm5NextLinearAttention
from lmdeploy.pytorch.models.patch import build_model_context


@torch.inference_mode()
def test_packed_kda_decode_and_weight_reload():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip('SM90 BF16 decode')
    config = SimpleNamespace(hidden_size=4096, rms_norm_eps=1e-6,
                             linear_attn_config=dict(num_heads=64, head_dim=128, short_conv_kernel_size=4))
    with build_model_context(BuildModelContext()):
        layer = Glm5NextLinearAttention(config, 0, dtype=torch.bfloat16, device='cuda')
    for proj in (layer.b_proj, layer.fg_a_proj):
        proj.weight.normal_(std=0.02)
    layer.process_weights_after_loading()
    assert layer._beta_fg_weight.shape == (320, 4096)
    assert '_beta_fg_weight' not in layer.state_dict()
    address = layer._beta_fg_weight.data_ptr()
    graphs = []
    for rows in (1, 16, 32, 33, 36, 48, 60, 72, 84, 96, 97):
        x = torch.randn(1, rows, 4096, device='cuda', dtype=torch.bfloat16)
        actual = layer._project_beta_gates(x, True)
        reference = layer._project_beta_gates(x, False)
        # The packed projection returns two views of a single GEMM result.
        shared = actual[0].untyped_storage().data_ptr() == actual[1].untyped_storage().data_ptr()
        assert shared == (rows <= 96)
        for result, expected in zip(actual, reference):
            torch.testing.assert_close(result, expected, rtol=0.016, atol=0.016)
        if rows in (1, 60):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                beta, gates = layer._project_beta_gates(x, True)
            graphs.append((graph, x, beta, gates))
    for proj in (layer.b_proj, layer.fg_a_proj):
        proj.weight.zero_()
    layer.process_weights_after_loading()
    assert address == layer._beta_fg_weight.data_ptr()
    for graph, _, beta, gates in graphs:
        graph.replay()
        assert not torch.count_nonzero(beta)
        assert not torch.count_nonzero(gates)


@torch.inference_mode()
def test_glm_gate_graph_fork_and_join(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip('SM90 BF16 decode')
    from lmdeploy.pytorch.models import glm5_next

    config = SimpleNamespace(hidden_size=4096, rms_norm_eps=1e-6,
                             linear_attn_config=dict(num_heads=64, head_dim=128, short_conv_kernel_size=4))
    with build_model_context(BuildModelContext()):
        layer = Glm5NextLinearAttention(config, 0, dtype=torch.bfloat16, device='cuda')
    for p in layer.parameters():
        p.normal_(std=.02)
    layer.fg_b_proj.process_weights_after_loading()
    layer.process_weights_after_loading()
    stream = glm5_next._gate_projection_stream
    calls = []

    def record(device):
        side = stream(device)
        assert side != torch.cuda.current_stream(device)
        calls.append(side)
        return side

    monkeypatch.setattr(glm5_next, '_gate_projection_stream', record)
    for rows, decode, expected_calls in [(6, False, 0), (97, True, 0), (6, True, 1),
                                         (60, True, 1), (96, True, 1)]:
        x = torch.randn(1, rows, 4096, device='cuda', dtype=torch.bfloat16)
        calls.clear()

        def project():
            # A producer before the fork and consumers after the join.
            return [y.clone() for y in layer._project_inputs(x * 2, decode)]

        project()
        assert not calls
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = project()
        assert len(calls) == expected_calls
        for _ in range(3):
            x.normal_()
            graph.replay()
            for a, b in zip(actual, project()):
                assert torch.equal(a, b)
        assert len(calls) == expected_calls
