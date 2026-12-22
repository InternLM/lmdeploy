# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.kernels.ascend.fused_moe import pack_w8a8_scales
from lmdeploy.pytorch.kernels.ascend.moe import _pack_quantized_rows, _unpack_quantized_rows, moe_prepare
from lmdeploy.pytorch.kernels.ascend.types import MoECommType


@pytest.mark.parametrize('rows', [0, 1, 7])
def test_prequant_scales_follow_permuted_tokens(rows):
    tokens = torch.arange(rows * 16, dtype=torch.int8).view(rows, 16)
    scales = torch.arange(rows, dtype=torch.float32) + 0.125
    order = torch.randperm(rows)
    payload = _pack_quantized_rows(tokens, scales)
    assert payload.shape == (rows, 20)
    actual, actual_scale = _unpack_quantized_rows(payload[order])
    assert torch.equal(actual, tokens[order])
    assert torch.equal(actual_scale, scales[order])


def test_packed_scales_keep_fp32_bits():
    x = torch.tensor([[0.1, 0.01], [0.25, 0.75]])
    for packed in pack_w8a8_scales(x, x):
        assert packed.dtype == torch.int64
        assert torch.equal(packed.int().view(torch.float32), x)


def test_singleton_padding_is_local_to_fused_dispatch():
    x = torch.arange(8).view(4, 2)
    mask = torch.tensor([True, True, True, False])
    for fused in (False, True):
        local, _, _, active, ids, _ = moe_prepare(x, mask, 0, 2, 2, 1, MoECommType.MC2, x, x, fused=fused)
        assert active.tolist() == [True, fused]
        assert torch.equal(local, x[[2, 2 if fused else 3]])
        assert torch.equal(ids, local)
    assert not mask[-1]


def test_shared_expert_falls_back_without_custom_op(monkeypatch):
    from lmdeploy.pytorch.kernels.ascend.prefill_shared_expert import shared_expert_w8a8

    monkeypatch.setattr(torch.ops, '_C_ascend', SimpleNamespace())
    assert shared_expert_w8a8(None, None, None, None, None, 0.0) is None
