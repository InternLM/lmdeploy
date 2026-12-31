# Copyright (c) OpenMMLab. All rights reserved.
"""The fused DSA indexer weight under checkpoint-engine IPC buckets."""
import pytest
import torch
from torch import nn

from lmdeploy.pytorch.models.deepseek_v32 import _dequantize_blocked_fp8, _load_fused_indexer_weight

HEAD_DIM, N_HEADS, DIM = 128, 32, 256
PREFIX = 'model.layers.0.self_attn.indexer'
HALF = 64 * 1024


def _views(buffer, tensors, base):
    """Lay tensors into the bucket buffer as checkpoint-engine lends them."""
    views, offset = [], base
    for tensor in tensors:
        raw = tensor.reshape(-1).view(torch.uint8)
        buffer[offset:offset + raw.numel()].copy_(raw)
        size = tensor.dtype.itemsize * tensor.numel()
        views.append(buffer[offset:offset + size].view(tensor.dtype).view(tensor.shape))
        offset += raw.numel()
    return views


@pytest.mark.parametrize('scale_first', [False, True])
def test_pair_split_across_buckets_survives_overwrite(scale_first):
    torch.manual_seed(0)
    weight = torch.randn(HEAD_DIM, DIM).to(torch.float8_e4m3fn)
    scale = torch.rand(1, DIM // 128) * 0.01
    fused = nn.Parameter(torch.zeros(HEAD_DIM + N_HEADS, DIM, dtype=torch.bfloat16))
    params_dict = {f'{PREFIX}.wk_weights_proj.weight': fused}
    load_buffers = {}
    buffer = torch.empty(2 * HALF, dtype=torch.uint8)

    pair = [(weight, f'{PREFIX}.wk.weight'), (scale, f'{PREFIX}.wk.weight_scale_inv')]
    (first, first_name), (later, later_name) = pair[::-1] if scale_first else pair
    assert _load_fused_indexer_weight(first_name, _views(buffer, [first], 0)[0], params_dict, load_buffers)
    assert torch.equal(fused.data, torch.zeros_like(fused.data))
    # Two buckets later the sink reads into the half the first tensor still sits in.
    _views(buffer, [torch.randint(0, 256, (HALF, ), dtype=torch.uint8)], HALF)
    _views(buffer, [torch.randint(0, 256, (HALF, ), dtype=torch.uint8)], 0)
    assert _load_fused_indexer_weight(later_name, _views(buffer, [later], HALF)[0], params_dict, load_buffers)

    expected = _dequantize_blocked_fp8(weight, scale, torch.bfloat16)
    assert torch.equal(fused.data[:HEAD_DIM], expected)
    assert load_buffers == {}
