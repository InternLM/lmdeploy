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


def test_prefill_restore_reuses_source_pages_under_page_pressure():
    """Prefill cache hit accounts for reusable full pages from bound
    input_ref."""
    maker, trie, add = _prefix_fixture(8)
    owner, cache = enable(maker)

    def run_prefill(seqs, steps, tags):
        packet = _prefix_packet(maker, seqs, steps)
        maker._bind_compact_state(packet)
        x = packet['inputs'].to_device('cpu')
        write(cache, x, tags)
        tid = packet['cache_inputs'].ssm_state_access_id
        maker.state_checkpoints.publish_forward(tid)
        finish(maker, tid)
        return x

    # Fill 7 of 8 checkpoint slots with disjoint 2048-token prefixes (each consumes 32 pages,
    # leaving 8*34 - 7*32 = 48 pages free). Pin 32 more pages on an active bank so only
    # 16 free pages remain while 1 checkpoint slot is still available.
    prefixes = [[k * 10000 + i for i in range(2048)] for k in range(7)]
    for idx, p in enumerate(prefixes):
        seq = add(p)
        run_prefill([seq], (2048,), [idx + 1])
        owner.free(seq)
        maker.scheduler.block_manager.free(seq)
    pin_bank = owner.allocate_bank(prefill=True)
    pin_bank.aliases = {i: owner.draft_pages.free.pop() for i in range(32)}
    owner.draft_pages.retain(pin_bank.aliases.values())
    assert len(owner.draft_pages.free) == 16
    assert owner.checkpoint_credits() == 0

    # Extending prefix 0 from 2048 -> 3072 reuses 16 full pages from source.pages and
    # needs only 16 fresh pages: must succeed with zero evictions of the 7 existing slots.
    ext = add(prefixes[0] + [99] * 1024, match=True)
    assert ext.num_history_ids == 2048
    x = run_prefill([ext], (3072,), [9])
    row, = x.draft_windows
    assert len(owner.draft_pages.free) == 0
    assert (read(cache, row, True)[:1024] == 1).all()
    assert (read(cache, row, True)[1024:] == 9).all()
    # All 7 original checkpoints plus the new 3072 checkpoint are intact (no evictions).
    assert len(list(maker.state_checkpoints._index.unique_nodes())) == 8

    # Unaligned restore source (e.g. 2049) must NOT share its partial last page (page 32).
    owner.release_bank(pin_bank)
    owner.free(ext)
    maker.scheduler.block_manager.free(ext)
    maker.state_checkpoints.evict(8)
    assert not owner.draft_pages.refs and len(set(owner.draft_pages.free)) == 8 * PAGES

    unaligned = add(list(range(2049)))
    run_prefill([unaligned], (2049,), [5])
    child = add(list(range(2049)) + [7] * 1023, match=True)
    assert child.num_history_ids == 2049
    child_bank = owner.bank_for(child)
    maker.state_checkpoints.bind_restore(child)
    # Source has pages 0..32, but page 32 is partial (2049 % 64 == 1), so only pages
    # 16..31 (16 pages) are reusable for boundary 3072 -> 16 fresh pages needed.
    reusable = owner._reusable_draft_aliases(child_bank)
    assert 31 in reusable and 32 not in reusable
    assert owner.draft_pages.pages_needed(3072, reusable) == 16
    child.prefix_cache.restore.node.state_checkpoint.pin_count -= 1
    owner.free(child)
    owner.free(unaligned)
    maker.state_checkpoints.evict(8)
    assert not owner.draft_pages.refs and len(set(owner.draft_pages.free)) == 8 * PAGES


def test_decode_snapshot_uses_bank_aliases_even_with_stale_input_ref():
    """Decode snapshot reservation must use bank.aliases, matching
    admission."""
    from lmdeploy.pytorch.config import SSMStateCapacity
    from lmdeploy.pytorch.paging.compact_state import SSMStateManager

    owner = SSMStateManager(SSMStateCapacity(4, 8, 4), draft_leases=True, draft_cow=True)
    pages = owner.draft_pages
    # Seed an older 2048-token checkpoint bound via bank.input_ref.
    prod = owner.allocate_bank(prefill=True)
    old_ref = owner.reserve_checkpoint(prod, 2048)
    a0 = owner.submit_prefill((prod,), checkpoints=(old_ref,))
    owner.complete(a0)
    bank = owner.allocate_bank()
    owner.bind_input(bank, old_ref)
    owner.release_reference(old_ref)
    owner.release_bank(prod)

    # Bank has advanced to 3072 in bank.aliases (pages 16..47), and only 18 free pages remain.
    bank.aliases = {i: pages.free.pop() for i in range(16, 48)}
    pages.retain(bank.aliases.values())
    extra_pin = [pages.free.pop() for _ in range(len(pages.free) - 18)]
    pages.retain(extra_pin)
    assert len(pages.free) == 18
    assert owner.checkpoint_credits(bank, 4096, decode=True) == 1

    access = owner.submit_decode((bank,))
    ref = owner.reserve_decode_snapshot(access.access_id, bank, 4096)
    assert len(pages.free) == 2  # 16 fresh pages (48..63) + 16 reused from bank.aliases (32..47)
    owner.complete(access)
    owner.release_reference(ref)
    pages.drop(extra_pin)
    owner.release_bank(bank)
    assert not pages.refs


def test_unrecoverable_save_does_not_evict_existing_checkpoints():
    """An optional save that cannot reclaim enough pages must evict zero
    entries."""
    maker, trie, add = _prefix_fixture(8)
    owner, cache = enable(maker)

    def run_prefill(seqs, steps, tags):
        packet = _prefix_packet(maker, seqs, steps)
        maker._bind_compact_state(packet)
        x = packet['inputs'].to_device('cpu')
        write(cache, x, tags)
        tid = packet['cache_inputs'].ssm_state_access_id
        maker.state_checkpoints.publish_forward(tid)
        finish(maker, tid)

    # 8 checkpoints occupy 8*32 = 256 pages (16 free). Pin 31 pages per checkpoint on active
    # banks so evicting all 8 could recover at most 8 pages (16 + 8 = 24 < 32).
    active_banks = []
    for k in range(8):
        seq = add([k * 10000 + i for i in range(2048)])
        run_prefill([seq], (2048,), [k + 1])
        owner.free(seq)
        maker.scheduler.block_manager.free(seq)
    nodes = list(maker.state_checkpoints._index.unique_nodes())
    assert len(nodes) == 8 and len(owner.draft_pages.free) == 16
    for node in nodes:
        u = node.state_checkpoint.state_reference._unit
        pinned = {p: phys for p, phys in list(u.pages.items())[1:]}  # 31 of 32 pages pinned
        owner.draft_pages.retain(pinned.values())
        active_banks.append(pinned)

    # A 9th independent prefill checkpoint needs 32 fresh pages -> must skip with 0 evictions.
    ninth = add([999999 + i for i in range(2048)])
    assert maker.state_checkpoints.reserve_save(ninth, step=2048) == -1
    assert len(list(maker.state_checkpoints._index.unique_nodes())) == 8
    assert len(owner.draft_pages.free) == 16

    # Equivalent decode snapshot loop must also evict 0 entries when pages cannot be recovered.
    bank = owner.bank_for(ninth)
    owner.promote_to_decode(bank)
    access = owner.submit_decode((bank,))
    assert maker.state_checkpoints.reserve_decode_snapshot(ninth, 2048, access_id=access.access_id) is None
    assert len(list(maker.state_checkpoints._index.unique_nodes())) == 8
    owner.complete(access)

    for pinned in active_banks:
        owner.draft_pages.drop(pinned.values())
    owner.free(ninth)
    maker.scheduler.block_manager.free(ninth)
    maker.state_checkpoints.evict(8)
    assert not owner.draft_pages.refs and len(set(owner.draft_pages.free)) == 8 * PAGES


def test_dflash_swa_repeated_prompt_hits_64_token_checkpoint_local_and_store(monkeypatch):
    """Real DFlash strategy sets recompute_blocks=0 under draft_swa for both
    local and Store lookup."""
    from types import SimpleNamespace as NS

    import lmdeploy.pytorch.kv_connector.mooncake.store.worker as store_worker
    from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig, SSMStateCapacity
    from lmdeploy.pytorch.kv_connector.mooncake.store.worker import MooncakeStoreWorker
    from lmdeploy.pytorch.messages import SequenceMeta
    from lmdeploy.pytorch.paging.scheduler import Scheduler
    from lmdeploy.pytorch.spec_decode.swa import Pool
    from lmdeploy.pytorch.strategies.ar_spec.sequence import ARSpecSequenceStrategy

    dflash_strategy = ARSpecSequenceStrategy(prefill_input_shift=0, recompute_blocks=1)
    # Without draft_swa, DFlash retains recompute_blocks=1.
    plain_sched = Scheduler(
        SchedulerConfig(max_batches=4, max_session_len=4096),
        CacheConfig(max_batches=4, block_size=64, num_cpu_blocks=0, num_gpu_blocks=256, enable_prefix_caching=True),
        seq_meta=SequenceMeta(64, strategy=dflash_strategy),
    )
    plain_seq = plain_sched.add_session(0).add_sequence(list(range(2113)))
    assert plain_seq.prefix_cache.recompute_overlap.recompute_blocks == 1

    # With draft_swa, recompute_blocks=0 so an identical 2113-token prompt hits 2112 locally.
    swa_cache = CacheConfig(
        max_batches=4, block_size=64, num_cpu_blocks=0, num_gpu_blocks=256, enable_prefix_caching=True,
        states_shapes=((1, 1, 1),), prefill_save_alignment=64, prefill_save_last_only=True,
        prefix_cache_state_budget=4, draft_swa=Pool(8, PAGE, WINDOW, PAGES),
    )
    swa_cache.compact_state_capacity = SSMStateCapacity.from_cache_config(swa_cache, 8)
    sched = Scheduler(SchedulerConfig(max_batches=4, max_session_len=4096), swa_cache,
                      seq_meta=SequenceMeta(64, strategy=dflash_strategy))
    trie = sched.block_trie
    owner = sched.state_manager
    prompt = list(range(2113))
    s1 = sched.add_session(0).add_sequence(prompt)
    assert s1.prefix_cache.recompute_overlap.recompute_blocks == 0
    owner.allocate(s1)
    sched.block_manager.allocate(s1)
    trie.allocate(s1)
    assert trie.state_checkpoints.reserve_save(s1, step=2112) >= 0
    ref = s1.prefix_cache.pending_save.node.state_checkpoint.state_reference
    a1 = owner.submit_prefill((owner.bank_for(s1),), checkpoints=(ref,))
    trie.state_checkpoints.attach_forward(a1, [s1], final_checkpoints=(None,))
    trie.state_checkpoints.publish_forward(a1.access_id)
    owner.complete(a1)
    trie.state_checkpoints.collect_completed()

    s2 = sched.add_session(1).add_sequence(prompt)
    trie.match(s2)
    assert s2.num_history_ids == 2112

    # Store lookup with recompute_blocks=0 also hits 2112 for the same 2113-token prompt
    # (only the final 2112 checkpoint state key is present, matching prefill_save_last_only=True).
    hashes = [i.to_bytes(8, 'big') for i in range(33)]
    monkeypatch.setattr(store_worker, 'build_store_key',
                        lambda meta, rank, h, group_id=0: f'{group_id}:{rank}:{h.hex()}')
    present = {f'0:0:{h.hex()}' for h in hashes} | {f'1:0:{hashes[32].hex()}'}
    w = MooncakeStoreWorker.__new__(MooncakeStoreWorker)
    w.store = NS(batch_is_exist=lambda keys: [int(k in present) for k in keys])
    w.key_metadata = NS(block_size=64, num_kv_head_shards=1, state_schema='s')
    w._cache_config = swa_cache
    w._probe_incompatible = True
    w._store_routes = False
    w.tp_size = 1
    w._rank_fields = lambda: (0, 0, 1)
    hit = w.lookup(2113, hashes, recompute_blocks=s2.prefix_cache.recompute_overlap.recompute_blocks)
    assert hit == 2112
    assert w.lookup(2113, hashes, recompute_blocks=1) == 0


def test_eviction_skips_store_retained_checkpoint_in_prefill_and_decode():
    """F27: Eviction skips oldest Store-held checkpoint instead of evicting
    it."""
    from dataclasses import replace

    maker, trie, add = _prefix_fixture(8)
    owner, cache = enable(maker)
    owner.capacity = replace(owner.capacity, store_budget=2)

    def run_prefill(seqs, steps, tags):
        packet = _prefix_packet(maker, seqs, steps)
        maker._bind_compact_state(packet)
        x = packet['inputs'].to_device('cpu')
        write(cache, x, tags)
        tid = packet['cache_inputs'].ssm_state_access_id
        maker.state_checkpoints.publish_forward(tid)
        finish(maker, tid)

    # Publish 8 disjoint 2048-token checkpoints (0 free window slots, 16 free pages).
    for k in range(8):
        seq = add([k * 10000 + i for i in range(2048)])
        run_prefill([seq], (2048,), [k + 1])
        owner.free(seq)
        maker.scheduler.block_manager.free(seq)
    nodes = sorted(maker.state_checkpoints._index.unique_nodes(), key=lambda n: n.state_checkpoint.last_access_time)
    assert len(nodes) == 8 and len(owner.draft_pages.free) == 16
    oldest = nodes[0]
    # Hold the oldest checkpoint via an independent Store save ticket (no trie pin).
    store_ref = owner.retain(oldest.state_checkpoint.state_reference, 'store')
    store_access = owner.submit_save(store_ref, 1)

    # Prefill save needs 32 pages + 1 window slot: must skip oldest and evict only 1 entry.
    ninth = add([999999 + i for i in range(2048)])
    assert maker.state_checkpoints.reserve_save(ninth, step=2048) >= 0
    assert oldest.state_checkpoint is not None
    assert len(list(maker.state_checkpoints._index.unique_nodes())) == 7
    maker.state_checkpoints.discard_save(ninth)

    # Equivalent decode snapshot loop must also skip oldest and evict only 1 entry.
    # Re-fill the 8th slot so all 8 slots are occupied again.
    run_prefill([ninth], (2048,), [9])
    owner.free(ninth)
    maker.scheduler.block_manager.free(ninth)
    assert len(list(maker.state_checkpoints._index.unique_nodes())) == 8

    tenth = add([888888 + i for i in range(2048)])
    bank = owner.bank_for(tenth)
    owner.promote_to_decode(bank)
    access = owner.submit_decode((bank,))
    ref = maker.state_checkpoints.reserve_decode_snapshot(tenth, 2048, access_id=access.access_id)
    assert ref is not None
    assert oldest.state_checkpoint is not None
    assert len(list(maker.state_checkpoints._index.unique_nodes())) == 7
    owner.release_reference(ref)
    owner.complete(access)
    owner.free(tenth)
    maker.scheduler.block_manager.free(tenth)
    owner.complete(store_access)
    owner.release_reference(store_ref)
    maker.state_checkpoints.evict(8)
    assert not owner.draft_pages.refs and len(set(owner.draft_pages.free)) == 8 * PAGES
