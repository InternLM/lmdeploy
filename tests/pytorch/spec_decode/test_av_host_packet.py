# Copyright (c) OpenMMLab. All rights reserved.
"""Check AV votes round-trip through the regular DP collective."""
import asyncio
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.engine.model_agent.dp_utils import DistGatherScalar
from lmdeploy.pytorch.spec_decode.packed_verification import DraftConfidence, PackedBatch


def test_av_prefill_skips_delta_without_decode_state():
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    from lmdeploy.pytorch.spec_decode.packed_verification import PackedVerification
    from lmdeploy.pytorch.spec_decode.spec_agent import SpecModelAgent
    from lmdeploy.pytorch.strategies.ar_spec.step_inputs import ARSpecStepInputs
    from lmdeploy.pytorch.strategies.base.model_inputs import make_dummy_inputs

    target = BaseModelAgent.__new__(BaseModelAgent)
    target.rank = 0
    target.need_output = True
    target.dist_config = SimpleNamespace(dp=1, attn_tp=1)
    target.ssm_state_cursor = None
    target.step_inputs = ARSpecStepInputs()
    spec = SpecModelAgent.__new__(SpecModelAgent)
    spec.packed_verification = PackedVerification(8)

    # The previous chunked prefill was aborted before its first merge.
    delta = object()
    inputs = make_dummy_inputs(1, 4, False)
    inputs.is_dummy = False
    inputs = target._prepare_inputs_prefill(inputs, delta)
    plan, prepared = asyncio.run(spec.prepare_verification(target, inputs, None, None, delta, None))
    assert prepared is inputs and plan.layout is None


def test_budget_wait_after_merge_and_reindex():
    owner = threading.get_ident()
    waits = []

    class Fence:
        def __init__(self, tensor, value):
            self.tensor = tensor
            self.value = value

        def query(self):
            return False

        def synchronize(self):
            assert threading.get_ident() != owner
            self.tensor.fill_(self.value)
            waits.append(self.value)

    def packet(value):
        host = torch.zeros(1, 9)
        return DraftConfidence(torch.full((1, 7), value), host, Fence(host, value))

    joined = packet(1).merge(packet(2).merge(packet(3)))
    rows = np.array([2, 0, 1])
    selected = joined.select(torch.tensor(rows), rows).select(torch.tensor([2, 0]), [2, 0])
    rows.fill(0)
    assert not waits
    assert selected.current[:, 0].tolist() == [2, 3]
    asyncio.run(selected.wait_ready())
    stale, caps = selected.budget_inputs(3)
    assert stale[:, 0].tolist() == caps.tolist() == [2, 3]
    asyncio.run(selected.wait_ready())
    assert waits == [1, 2, 3]


def test_merged_budget_synchronous_reader_and_ready_event():
    host = torch.zeros(2, 9)
    event = SimpleNamespace(query=lambda: False, synchronize=lambda: host.fill_(2))
    delayed = DraftConfidence(torch.ones(2, 7), host, event)
    ready = DraftConfidence(torch.ones(1, 7), torch.ones(1, 9), SimpleNamespace(query=lambda: True))
    asyncio.run(ready.wait_ready())
    subset = delayed.select(torch.tensor([1]), [1])
    merged = ready.merge(subset).merge(delayed)
    assert merged.read()[:, 0].tolist() == [1, 2, 2, 2]
    assert ready.read().shape == (1, 9)
    assert delayed.read().shape == (2, 9)


@pytest.mark.parametrize('ambient_device', ['cpu', 'meta'])
def test_av_metadata_uses_regular_dp_collective(monkeypatch, ambient_device):
    plan = PackedBatch(None, None, None, rank=2, leader=2, group=None, limit=112, budget=40,
                       fit_budget=32, native_mask=1, mixed_budgets=[21, 27])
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
    assert result[:, len(base):].tolist() == [[2, 112, 40, 32, 1, 21, 27]] * 8
