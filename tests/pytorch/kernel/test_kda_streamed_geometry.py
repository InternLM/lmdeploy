# Copyright (c) OpenMMLab. All rights reserved.
from unittest.mock import patch

import pytest
import torch


@pytest.mark.parametrize('heads,key_dim,value_dim,dtype,stage,expected', [
    (16, 128, 128, torch.bfloat16, 64, 4),
    (16, 128, 128, torch.bfloat16, 16, 8),
    (16, 128, 128, torch.float32, 64, 8),
    (16, 64, 128, torch.bfloat16, 64, 8),
    (16, 128, 64, torch.bfloat16, 64, 8),
    (8, 128, 128, torch.bfloat16, 64, 8),
    (32, 128, 128, torch.bfloat16, 64, 8),
    (64, 128, 128, torch.bfloat16, 64, 16),
    (128, 128, 128, torch.bfloat16, 16, 16),
])
def test_geometry_policy(heads, key_dim, value_dim, dtype, stage, expected):
    from lmdeploy.pytorch.kernels.cuda.gated_delta_rule import _streamed_kda_num_warps
    assert _streamed_kda_num_warps(heads, key_dim, value_dim, dtype, stage) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('gate_dtype', [torch.bfloat16, torch.float32])
def test_w4_graph_dynamic_ids_private_alias_and_full_state(gate_dtype):
    from lmdeploy.pytorch.kernels.cuda import gated_delta_rule as mod
    torch.manual_seed(713)
    heads, length, dim = 16, 129, 128
    shape = (1, length, heads, dim)
    q, k, v = [torch.randn(shape, device='cuda', dtype=torch.bfloat16) * .2 for _ in range(3)]
    gate = torch.randn(shape, device='cuda', dtype=gate_dtype)
    beta = torch.randn((1, length, heads), device='cuda', dtype=gate_dtype)
    a_log = torch.randn(heads, device='cuda') * .1 - 2
    dt_bias = torch.randn((heads, dim), device='cuda') * .1
    initial = torch.randn((9, heads, dim, dim), device='cuda') * .03
    old, new = initial.clone(), initial.clone()
    source = torch.tensor([1], device='cuda', dtype=torch.int64)
    outputs = torch.full((1, length), -1, device='cuda', dtype=torch.int64)
    outputs[0, 63], outputs[0, 127], outputs[0, -1] = 3, 4, 1

    def run(pool):
        return mod.fused_recurrent_gated_delta_rule(
            q, k, v, gate, beta, initial_state=pool, output_final_state=True,
            state_indices=source, output_state_indices=outputs, a_log=a_log,
            dt_bias=dt_bias, lower_bound=-5., use_qk_l2norm_in_kernel=True,
            transpose_state_layout=True, stream_kda_replay=True)[0]

    # Warm both compiled variants before capture. An output may reuse only its
    # own private input row; checkpoint writes remain disjoint V slices.
    with patch.object(mod, '_streamed_kda_num_warps', return_value=8):
        run(old)
    run(new)
    torch.cuda.synchronize()
    ga, gb = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with patch.object(mod, '_streamed_kda_num_warps', return_value=8), torch.cuda.graph(ga):
        old_out = run(old)
    with torch.cuda.graph(gb):
        new_out = run(new)
    for iteration in range(2):
        if iteration:
            q.zero_()
            k.zero_()
            gate.add_(1)
            source.fill_(2)
            outputs[0, 63], outputs[0, 127], outputs[0, -1] = 4, 6, 2
        old.copy_(initial)
        new.copy_(initial)
        ga.replay()
        gb.replay()
        torch.cuda.synchronize()
        assert torch.equal(old_out.view(torch.int16), new_out.view(torch.int16))
        assert torch.equal(old.view(torch.int32), new.view(torch.int32))
        untouched = [0, 2, 5, 6, 7, 8] if not iteration else [0, 1, 3, 5, 7, 8]
        for row in untouched:
            assert torch.equal(new[row].view(torch.int32), initial[row].view(torch.int32))
