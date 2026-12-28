# Copyright (c) OpenMMLab. All rights reserved.
"""Real-NPU GDN decode frontend pairwise conv accumulation test."""
import pytest
import torch

torch_npu = pytest.importorskip('torch_npu')
if not torch.npu.is_available():
    pytest.skip('Ascend NPU is required', allow_module_level=True)

from lmdeploy.pytorch.kernels.ascend.triton_ops.gdn_decode_frontend import (  # noqa: E402
    gdn_conv_silu_norm,
)


def test_gdn_conv_silu_norm_pairwise_tap_order():
    nk, kd, nv, vd = 1, 4, 2, 4
    channels = 2 * nk * kd + nv * vd
    history = torch.ones((1, channels, 3), dtype=torch.bfloat16, device='npu')
    raw = torch.ones((1, channels), dtype=torch.bfloat16, device='npu')
    # Terms: 2**30, 0, -2**30, 32. Below 2**30 the fp32 spacing is 64, so
    # (-2**30 + 32) is the midpoint and rounds back to -2**30 (ties-to-even):
    # pairwise ((a+b)+(c+d)) cancels to 0, while sequential (((a+b)+c)+d)
    # cancels first and yields 32.
    weight_t = torch.empty((4, channels), dtype=torch.float32, device='npu')
    weight_t[0].fill_(float(2**30))
    weight_t[1].fill_(0.0)
    weight_t[2].fill_(float(-(2**30)))
    weight_t[3].fill_(32.0)
    q_e, k_e, v, new_history = gdn_conv_silu_norm(history, raw, weight_t, nk, kd, nv, vd, 1e-6)
    zeros_q = torch.zeros_like(q_e)
    zeros_k = torch.zeros_like(k_e)
    zeros_v = torch.zeros_like(v)
    assert torch.equal(q_e, zeros_q)
    assert torch.equal(k_e, zeros_k)
    assert torch.equal(v, zeros_v), 'sequential conv accumulation would yield silu(32) ~= 32'
    assert torch.equal(new_history, torch.ones_like(new_history))
