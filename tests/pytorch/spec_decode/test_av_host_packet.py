# Copyright (c) OpenMMLab. All rights reserved.
"""Check AV votes round-trip through the regular DP collective."""
import asyncio
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.engine.model_agent.dp_utils import DistGatherScalar
from lmdeploy.pytorch.spec_decode.packed_verification import PackedBatch


@pytest.mark.parametrize('ambient_device', ['cpu', 'meta'])
def test_av_metadata_uses_regular_dp_collective(monkeypatch, ambient_device):
    plan = PackedBatch(None, None, None, rank=2, leader=2, group=None, limit=112, budget=40,
                       native_budget=36, fit_budgets=(32, 38), faster_native=(True, False), mixed_budget=27)
    base = [1, 128, 0, 16, 131072]
    values = base + plan.values()

    def gather(output, value, **kwargs):
        assert value.dtype == torch.long and value.device.type == 'cpu'
        return SimpleNamespace(is_completed=lambda: True, wait=lambda: output.copy_(value.expand_as(output)))

    monkeypatch.setattr('torch.distributed.all_gather_into_tensor', gather)
    with torch.device(ambient_device):
        operation = DistGatherScalar(values, 8, device='cpu')
    result = asyncio.run(operation.async_wait())
    assert result[:, :len(base)].tolist() == [base] * 8
    assert result[:, len(base):].tolist() == [[2, 112, 40, 36, 32, 38, 1, 0, 27]] * 8
