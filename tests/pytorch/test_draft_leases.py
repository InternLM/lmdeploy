# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest

from lmdeploy.pytorch.config import SSMStateCapacity
from lmdeploy.pytorch.paging.compact_state import SSMStateManager
from lmdeploy.pytorch.paging.state_manager import build_state_manager
from lmdeploy.pytorch.spec_decode.swa import PAGE, PAGES, WINDOW, Pool
from tests.pytorch import test_draft_swa as suite


def test_private_slot_reuse_waits_for_all_holds():
    cap = SSMStateCapacity(5, 8, 1)
    owner = build_state_manager(SimpleNamespace(compact_state_capacity=cap,
                                                draft_swa=Pool(1, PAGE, WINDOW, PAGES)))
    bank = owner.allocate_bank(prefill=True)
    ref = owner.reserve_checkpoint(bank, 2048)
    assert owner.draft_window_id(ref) == 0
    owner.cancel_checkpoint(ref)
    assert owner.checkpoint_credits() == 1
    ref = owner.reserve_checkpoint(bank, 2048)
    produced = owner.submit_prefill((bank,), checkpoints=(ref,))
    holder = owner.retain(ref, 'trie')
    owner.release_reference(ref)
    # No snapshot leases, but decode admission is independent.
    x, y = owner.allocate_bank(prefill=True), owner.allocate_bank(prefill=True)
    for b in (x, y):
        owner.bind_input(b, holder)
    readers = [owner.submit_prefill((b,)) for b in (x, y)]
    owner.release_reference(holder)
    for b in (x, y):
        owner.clear_input(b)
    owner.complete(produced)
    owner.complete(readers[0])
    assert owner.get_num_free_optional() > 0 and owner.checkpoint_credits() == 0
    with pytest.raises(RuntimeError):
        owner.reserve_checkpoint(bank, 3072)
    owner.complete(readers[1])
    assert owner.checkpoint_credits() == 1
    new = owner.reserve_checkpoint(bank, 3072)
    assert owner.draft_window_id(new) == 0
    with pytest.raises(ValueError):
        owner.draft_window_id(ref)
    owner.cancel_checkpoint(new)
    for b in (x, y, bank):
        owner.release_bank(b)
    assert not owner._units and owner.checkpoint_credits() == 1


@pytest.mark.parametrize(
    'scenario',
    [suite.test_real_planner_chunks, suite.test_real_prefix_fork_and_eviction, suite.test_failed_producer_not_reused],
)
def test_lease_lifecycle(monkeypatch, scenario):
    init = SSMStateManager.__init__

    def setup(self, capacity, **kwargs):
        init(self, capacity, draft_leases=True)

    monkeypatch.setattr(SSMStateManager, '__init__', setup)

    def small_pool(maker):
        import torch

        cap = maker.compact_state_manager.capacity
        count = cap.request_slots + cap.checkpoint_budget
        maker.scheduler.cache_config.draft_swa = Pool(count, suite.PAGE, suite.WINDOW, suite.PAGES)
        return [tuple(torch.full((count * suite.PAGES, suite.PAGE, 1, 128), -1.0) for _ in range(2))]

    monkeypatch.setattr(suite, 'pool', small_pool)
    scenario()


@pytest.mark.parametrize('kind', ['prefill', 'decode'])
def test_reserve_failure_rolls_back_owner_resources(kind, monkeypatch):
    """A late page failure must return the unit and its window slot."""
    owner = SSMStateManager(SSMStateCapacity(4, 8, 4), draft_leases=True, draft_cow=True)
    if kind == 'prefill':
        bank = owner.allocate_bank(prefill=True)
        access = None
    else:
        bank = owner.allocate_bank()
        access = owner.submit_decode((bank, ))
    units = set(owner._units)
    windows = list(owner._free_draft_windows)
    credits = owner.checkpoint_credits()
    assert credits > 0

    def boom(*args, **kwargs):
        raise RuntimeError('page pool rejected the request')

    monkeypatch.setattr(owner.draft_pages, 'reserve', boom)
    if kind == 'prefill':
        with pytest.raises(RuntimeError):
            owner.reserve_checkpoint(bank, 2048)
        assert bank.pending_checkpoint is None
    else:
        with pytest.raises(RuntimeError):
            owner.reserve_decode_snapshot(access.access_id, bank, 2048)
    assert set(owner._units) == units
    assert owner._free_draft_windows == windows
    assert owner.checkpoint_credits() == credits
