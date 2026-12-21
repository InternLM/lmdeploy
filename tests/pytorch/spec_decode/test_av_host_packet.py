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


def test_stage_prefixes_before_budget_keeps_votes_and_respects_caps(monkeypatch):
    from lmdeploy.pytorch.spec_decode.packed_verification import PackedVerification
    from lmdeploy.pytorch.strategies.base.model_inputs import make_dummy_inputs

    messages = []

    def broadcast(value, src, group):
        assert src == 2 and group == 'tp'
        if not messages:
            messages.append(value.clone())
        else:
            value.copy_(messages[0])
            messages.append(None)

    monkeypatch.setattr('torch.distributed.broadcast', broadcast)
    inputs = make_dummy_inputs(4, 8, True)
    inputs.is_dummy = False
    caps = torch.tensor([0, 3, 7, 2])
    probs = torch.tensor([[1.] * 7, [.5] * 7, [.5] * 7, [.25] * 7])
    confidence = SimpleNamespace(current=probs)
    policy = PackedVerification(8)
    group = SimpleNamespace(gpu_group='tp')
    owner = PackedBatch(policy, inputs, SimpleNamespace(draft_confidence=confidence), 2, 2, group, available=caps)
    peer = PackedBatch(policy, inputs, None, 3, 2, group)
    for plan in (owner, peer):
        votes = plan.values()
        plan.stage_prefixes()
        assert plan.values() == votes
    assert len(messages) == 2
    queue = sorted((-(float(probs[i, 0])**(j+1)), i, j) for i, cap in enumerate(caps) for j in range(cap))
    for budget in range(len(queue) + 1):
        expected = [sum(i == row for _, i, _ in queue[:budget]) for row in range(len(caps))]
        for plan in (owner, peer):
            plan.budget = budget
            packed = plan.pack(inputs)
            assert plan.layout.verified.tolist() == expected
            assert packed.input_ids.numel() == len(caps) + budget
    # No second broadcast when applying a different EP-agreed budget.
    assert len(messages) == 2


@pytest.mark.parametrize('batch,decode,idle', [(1, True, False), (3, False, False), (3, True, True)])
def test_staging_skips_static_or_non_decode_rows(batch, decode, idle):
    inputs = SimpleNamespace(seq_length=torch.ones(batch), is_decoding=decode, is_dummy=idle)
    plan = PackedBatch(None, inputs, None, 0, 0, None)
    plan.stage_prefixes()
    assert plan.prefix_ranks is None


@pytest.mark.parametrize('ready', [True, False])
def test_av_join_keeps_ranking_on_model_thread(monkeypatch, ready):
    original = SimpleNamespace(is_decoding=True, is_dummy=False, seq_length=torch.ones(4))
    plan = PackedBatch(None, original, None, 0, 0, None)
    owner = threading.get_ident()
    waiting, staged = threading.Event(), threading.Event()
    result = torch.zeros(4, 9, dtype=torch.long)

    def stage():
        assert threading.get_ident() == owner
        assert ready or waiting.wait(10)
        staged.set()

    def wait():
        assert threading.get_ident() != owner
        waiting.set()
        assert staged.wait(10)
        result.fill_(7)

    async def completed():
        assert ready and staged.is_set()
        return result.fill_(7)

    monkeypatch.setattr(plan, 'stage_prefixes', stage)
    worker = SimpleNamespace(is_completed=lambda: ready, wait=wait)
    votes = SimpleNamespace(worker=worker, all_vals=result, async_wait=completed)
    gathered = asyncio.run(plan.stage_and_collect(votes))
    assert gathered is result and gathered.eq(7).all()
    assert waiting.is_set() != ready


@pytest.mark.parametrize('idle', [True, False])
def test_av_tail_joins_pending_votes_without_polling_or_ranking(idle):
    inputs = SimpleNamespace(is_decoding=True, is_dummy=idle, seq_length=torch.ones(1))
    plan = PackedBatch(None, inputs, None, 0, 0, None)
    owner = threading.get_ident()
    result = torch.zeros(8, 9, dtype=torch.long)

    def complete():
        assert threading.get_ident() != owner
        result.fill_(1)

    votes = SimpleNamespace(worker=SimpleNamespace(is_completed=lambda: False, wait=complete), all_vals=result)
    assert asyncio.run(plan.stage_and_collect(votes)) is result
    assert plan.prefix_ranks is None and result.eq(1).all()


def test_av_join_drains_vote_on_ranking_failure(monkeypatch):
    original = SimpleNamespace(is_decoding=True, is_dummy=False, seq_length=torch.ones(2))
    plan = PackedBatch(None, original, None, 0, 0, None)
    done = threading.Event()

    def fail():
        raise ValueError('invalid AV input')

    monkeypatch.setattr(plan, 'stage_prefixes', fail)
    votes = SimpleNamespace(worker=SimpleNamespace(is_completed=lambda: False, wait=done.set))
    with pytest.raises(ValueError, match='invalid AV input'):
        asyncio.run(plan.stage_and_collect(votes))
    assert done.is_set()
