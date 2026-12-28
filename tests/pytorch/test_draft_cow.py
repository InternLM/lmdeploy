# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.long_context import plan_long_context_chunk
from lmdeploy.pytorch.paging.draft_pages import DraftPages
from lmdeploy.pytorch.spec_decode.swa import PAGE, PAGES, WINDOW, decode_plan, install_aliases, remap
from tests.pytorch.engine.test_compact_inputs_maker import _maker, _prefix_fixture, _prefix_packet
from tests.pytorch.test_draft_swa import finish, pool, write


def enable(maker):
    owner = maker.compact_state_manager
    cap = owner.capacity
    owner._free_draft_windows = list(range(cap.checkpoint_budget))
    owner.draft_pages = DraftPages(cap.request_slots * PAGES, cap.checkpoint_budget * PAGES)
    return owner, pool(maker)


def read(cache, row, snapshot=False):
    end = row.boundary if snapshot else row.end
    pages = dict(row.snapshot if snapshot else row.aliases)
    pos = torch.arange(max(0, end - WINDOW), end)
    ids = torch.tensor([pages.get(i, row.runtime * PAGES + i % PAGES) for i in (pos // PAGE).tolist()])
    k, v = (t[ids, pos % PAGE, 0, 0] for t in cache[0])
    assert torch.equal(k, v + pos)
    return v


@pytest.mark.parametrize('boundary', [3072, 3073, 3080, 3135])
def test_fork(boundary):
    maker, trie, add = _prefix_fixture(8)
    owner, cache = enable(maker)
    prefix = list(range(boundary))

    def submit(seqs, steps, tags):
        packet = _prefix_packet(maker, seqs, steps)
        maker._bind_compact_state(packet)
        x = packet['inputs'].to_device('cpu')
        write(cache, x, tags)
        tid = packet['cache_inputs'].ssm_state_access_id
        maker.state_checkpoints.publish_forward(tid)
        return x, tid

    prod = add(prefix if boundary % PAGE else prefix + [7] * 129)
    x, tid = submit([prod], (boundary,), [1])
    saved, = x.draft_windows
    assert (read(cache, saved, True) == 1).all()
    assert (read(cache, saved) == 1).all()
    finish(maker, tid)
    readers = [add(prefix + [t] * n, match=True) for t, n in [(2, 1), (3, 129)]]
    assert all(seq.num_history_ids == boundary for seq in readers)
    x, tid = submit(readers, (0, 0 if boundary % PAGE else boundary + 64), [2, 3])
    assert maker.state_checkpoints.evict(2) == 0
    first, second = x.draft_windows
    assert sum(hi - lo for _, _, lo, hi in first.copies) == boundary % PAGE
    assert dict(first.aliases).items() <= dict(saved.snapshot).items()
    assert len(first.aliases) >= 31
    for row, tag, n in [(first, 2, 1), (second, 3, 129)]:
        out = read(cache, row)
        assert (out[:-n] == 1).all() and (out[-n:] == tag).all()
    assert (read(cache, saved, True) == 1).all()
    if boundary % PAGE:
        assert not second.snapshot
        assert sum(hi - lo for _, _, lo, hi in second.copies) == boundary % PAGE
    else:
        out = read(cache, second, True)
        assert (out[:-64] == 1).all() and (out[-64:] == 3).all()
    table = torch.full((5, PAGES, 2), -1, dtype=torch.long)
    install_aliases(table, x.draft_windows)
    x.history_lengths = torch.tensor([r.end for r in x.draft_windows])
    mapped = remap(x, x.state_offsets, table)
    for row, codes in zip(x.draft_windows, mapped.block_offsets):
        assert set(dict(row.aliases).values()) <= set(codes.tolist())
    x.history_lengths += PAGE * PAGES
    assert torch.equal(remap(x, x.state_offsets, table).block_offsets, remap(x, x.state_offsets).block_offsets)
    finish(maker, tid)
    assert maker.state_checkpoints.evict(2) == (1 if boundary % PAGE else 2)
    assert owner.draft_pages.refs
    miss = maker.scheduler.add_session(99).add_sequence(prefix + [88])
    trie.match(miss)
    assert not miss.num_history_ids
    for seq in [prod, *readers]:
        owner.free(seq)
    assert not owner.draft_pages.refs and len(set(owner.draft_pages.free)) == 8 * PAGES


def test_chunk_plan():
    maker = _maker(8, budget=3072, requests=1, prefix=True, block_size=64, checkpoint_budget=4, save_alignment=1024)
    owner, cache = enable(maker)
    seq = maker.scheduler.add_session(0).add_sequence(list(range(3900)))
    for tag in [1, 2]:
        plan = plan_long_context_chunk(seq, 3072)
        packet = maker._make_forward_inputs(True)
        x = packet['inputs']
        row, = x.draft_windows
        assert (row.end, row.boundary) == (plan.chunk_end, plan.checkpoint_step)
        write(cache, x, [tag])
        if tag == 1:
            assert len(row.aliases) == 32 and len(row.writes) == 32 and not row.copies
        else:
            assert (read(cache, row)[:-828] == 1).all()
        maker.scheduler.activate_seqs([seq])
        maker.update_running_seqs([seq], x)
        tid = packet['cache_inputs'].ssm_state_access_id
        maker.state_checkpoints.publish_forward(tid)
        finish(maker, tid)


@pytest.mark.parametrize('accept', [False, True])
def test_decode_snapshot(accept):
    from lmdeploy.pytorch.config import SSMStateCapacity
    from lmdeploy.pytorch.paging.compact_state import SSMStateManager
    m = SSMStateManager(SSMStateCapacity(4, 8, 4), draft_leases=True, draft_cow=True)
    bank = m.allocate_bank()
    access = m.submit_decode((bank,))
    ref = m.reserve_decode_snapshot(access.access_id, bank, 3072)
    plan = decode_plan(m.draft_pages, ref._unit, bank)
    assert list(plan[:32]) == [bank.auxiliary_id * PAGES + i % PAGES for i in range(16, 48)]
    assert list(plan[32:]) == list(ref._unit.pages.values())
    if not accept:
        m.release_reference(ref)
        assert m.draft_pages.refs
    m.complete(access)
    if accept:
        m.bind_input(bank, ref)
        m.release_reference(ref)
        assert m.draft_pages.refs
    m.release_bank(bank)
    assert not m.draft_pages.refs


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_masked_freeze():
    from lmdeploy.pytorch.spec_decode.swa import freeze_decode
    pool = torch.randn(132, 2, 64, 4, 128, device='cuda', dtype=torch.bfloat16)
    data = pool[:, 0]
    neighbor = pool[:, 1].clone()
    src = torch.arange(64, device='cuda').view(32, 2)
    plan = torch.cat((src[:4], src, src + 64))
    plan[-1] = -1
    ref = data.clone()
    ref[64:126:2] = data[:62:2]
    freeze_decode([(data,)], plan, torch.tensor([True, False], device='cuda'))
    assert torch.equal(data, ref)
    assert torch.equal(pool[:, 1], neighbor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_decode_cow_mixed_pages():
    """Restore an accepted window spanning old immutable pages and fresh decode
    pages."""
    from lmdeploy.pytorch.config import SSMStateCapacity
    from lmdeploy.pytorch.paging.compact_state import SSMStateManager
    from lmdeploy.pytorch.spec_decode.swa import freeze_decode

    owner = SSMStateManager(SSMStateCapacity(4, 8, 4), draft_leases=True, draft_cow=True)
    bank = owner.allocate_bank()
    pages = owner.draft_pages
    bank.aliases = {i: pages.free.pop() for i in range(16, 48)}
    pages.retain(bank.aliases.values())
    ticket = owner.submit_decode((bank,))
    ref = owner.reserve_decode_snapshot(ticket.access_id, bank, 4096)
    copies = decode_plan(pages, ref._unit, bank)
    assert copies[16:32] == (-1,) * 16 and len(pages.free) == 136 - 32 - 16
    buf = torch.full((8 * PAGES, 2, PAGE), -1, device='cuda', dtype=torch.int32)
    for i in range(32, 64):
        buf[bank.aliases.get(i, bank.auxiliary_id * PAGES + i % PAGES), 0].fill_(i)
    plan = torch.tensor((0, 4096, -1, ref.unit_id, *copies), device='cuda').view(-1, 1)
    freeze_decode([(buf[:, 0],)], plan, torch.tensor([True], device='cuda'))
    owner.complete(ticket)
    owner.release_bank(bank)
    buf[:4 * PAGES].fill_(-2)
    ids = list(ref._unit.pages.values())
    assert torch.equal(buf[ids, 0], torch.arange(32, 64, device='cuda')[:, None].expand(-1, PAGE))
    owner.release_reference(ref)
    assert len(set(pages.free)) == 136 and not pages.refs


def test_decode_snapshot_admits_reusable_pages_and_expires_old_aliases():
    """Checkpoint admission counts shared aliases, and decode expires stale
    ones safely."""
    from lmdeploy.pytorch.config import SSMStateCapacity
    from lmdeploy.pytorch.paging.compact_state import SSMStateManager

    # 1 checkpoint slot -> 34 pages total. Simulate 32 aliased pages + 2 free pages.
    owner = SSMStateManager(SSMStateCapacity(2, 8, 1), draft_leases=True, draft_cow=True)
    bank = owner.allocate_bank()
    pages = owner.draft_pages
    bank.aliases = {i: pages.free.pop() for i in range(32)}
    pages.retain(bank.aliases.values())
    assert len(pages.free) == 2
    assert owner.checkpoint_credits() == 0
    assert owner.checkpoint_credits(bank, 2112) == 1

    # Next checkpoint at 2112 needs only 1 new page (logical 32) and shares 1..31.
    a1 = owner.submit_decode((bank,))
    ref = owner.reserve_decode_snapshot(a1.access_id, bank, 2112)
    plan = decode_plan(pages, ref._unit, bank)
    assert len(pages.free) == 1
    assert sum(dst >= 0 for dst in plan[32:]) == 1

    # Pipelined decode a2 while a1 is still in flight: page 0 is expired,
    # but stays pinned on a2 until a2 completes.
    a2 = owner.submit_decode((bank,))
    pages.expire(a2, (bank,), (2112,))
    assert 0 not in bank.aliases
    assert len(pages.free) == 1
    owner.complete(a1)
    assert len(pages.free) == 1
    owner.complete(a2)
    assert len(pages.free) == 2

    # When no earlier access is in flight, expired aliases drop immediately.
    owner.release_reference(ref)
    a3 = owner.submit_decode((bank,))
    pages.expire(a3, (bank,), (2176,))
    assert 1 not in bank.aliases
    assert len(pages.free) == 4
    owner.complete(a3)
    owner.release_bank(bank)
    assert not pages.refs and len(set(pages.free)) == PAGES
