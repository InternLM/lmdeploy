# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace as NS

import pytest
import torch

from lmdeploy.pytorch.long_context import plan_long_context_chunk
from lmdeploy.pytorch.spec_decode.swa import PAGE, PAGES, WINDOW, Pool, WindowRow, materialize, remap
from tests.pytorch.engine.test_compact_inputs_maker import _maker, _prefix_fixture, _prefix_packet


def pool(maker):
    cap = maker.compact_state_manager.capacity
    slots = cap.request_slots + cap.num_units
    maker.scheduler.cache_config.draft_swa = Pool(slots, PAGE, WINDOW, PAGES)
    return [tuple(torch.full((slots * PAGES, PAGE, 1, 128), -1.0) for _ in range(2))]


def write(cache, inputs, tags=None):
    attn = NS(apply_k_norm=lambda x: x, apply_k_rope=lambda x, pos: x + pos[:, None, None])
    model = NS(layers=[NS(self_attn=attn)],
               context_kv_project=lambda hidden, pos: (hidden @ torch.ones(hidden.size(1), 256, device=hidden.device),
                                                       pos))
    rows = inputs.draft_windows
    pos = torch.cat([torch.arange(r.start, r.end) for r in rows])
    h = torch.cat([torch.full((r.end - r.start, 1), float(t)) for r, t in zip(rows, tags or [1] * len(rows))])
    return materialize(model, cache, h, pos, rows)


def read(cache, slot, end):
    pos = torch.arange(max(0, end - WINDOW), end)
    p = slot * PAGES + (pos // PAGE) % PAGES
    k, v = cache[0]
    out = v[p, pos % PAGE, 0, 0]
    assert torch.equal(k[p, pos % PAGE, 0, 0], out + pos)
    return out


def finish(maker, ticket):
    maker.compact_state_manager.acknowledge(ticket)
    maker.state_checkpoints.complete_forward(ticket)


def test_real_planner_chunks():
    maker = _maker(8, budget=3072, requests=1, prefix=True, block_size=64, checkpoint_budget=4, save_alignment=1024)
    cache = pool(maker)
    seq = maker.scheduler.add_session(0).add_sequence(list(range(3900)))
    for i in range(2):
        plan = plan_long_context_chunk(seq, 3072)
        packet = maker._make_forward_inputs(True)
        inputs = packet['inputs']
        (row,) = inputs.draft_windows
        assert row.end == plan.chunk_end
        assert row.boundary == plan.checkpoint_step
        assert write(cache, inputs, [i + 1]) == (2048 if not i else 828)
        assert read(cache, row.runtime, row.end)[-1] == i + 1
        if not i:
            assert torch.all(read(cache, row.destination, row.boundary) == 1)
        else:
            assert torch.all(read(cache, row.runtime, row.end)[:-828] == 1)
        maker.scheduler.activate_seqs([seq])
        maker.update_running_seqs([seq], inputs)
        ticket = packet['cache_inputs'].ssm_state_access_id
        maker.state_checkpoints.publish_forward(ticket)
        finish(maker, ticket)


def test_real_prefix_fork_and_eviction():
    maker, trie, add = _prefix_fixture(8)
    cache = pool(maker)
    prefix = list(range(3072))

    def dispatch(seqs, steps, tags):
        packet = _prefix_packet(maker, seqs, steps)
        maker._bind_compact_state(packet)
        inputs = packet['inputs'].to_device('cpu')
        write(cache, inputs, tags)
        ticket = packet['cache_inputs'].ssm_state_access_id
        maker.state_checkpoints.publish_forward(ticket)
        return inputs.draft_windows, ticket

    prod = add(prefix + [7] * 65)
    (saved,), tid = dispatch([prod], (3072,), [1])
    assert maker.state_checkpoints.evict(1) == 0
    finish(maker, tid)
    readers = [add(prefix + [t] * n, match=True) for t, n in [(2, 1), (3, 65)]]
    assert all(x.num_history_ids == 3072 for x in readers)
    rows, tid = dispatch(readers, (0, 3136), [2, 3])
    x, y = rows
    assert x.source == y.source == saved.destination
    assert x.runtime != y.runtime
    assert maker.state_checkpoints.evict(2) == 0
    assert torch.all(read(cache, x.source, 3072) == 1)
    for row, t, n in [(x, 2, 1), (y, 3, 65)]:
        out = read(cache, row.runtime, row.end)
        assert torch.all(out[:-n] == 1) and torch.all(out[-n:] == t)
    out = read(cache, y.destination, 3136)
    assert torch.all(out[:-64] == 1) and torch.all(out[-64:] == 3)
    finish(maker, tid)
    assert maker.state_checkpoints.evict(2) == 2
    miss = maker.scheduler.add_session(99).add_sequence(prefix + [88])
    trie.match(miss)
    assert miss.num_history_ids == 0
    for seq in [prod, *readers]:
        maker.compact_state_manager.free(seq)
    assert not maker.compact_state_manager._units


@pytest.mark.parametrize('boundary', [9216, 12288, 15360, 16384])
def test_interior_before_wrap(boundary):
    cache = [tuple(torch.full((3 * PAGES, PAGE, 1, 128), -1.0) for _ in range(2))]
    write(cache, NS(draft_windows=[WindowRow(1, 0, 8192)]))
    write(cache, NS(draft_windows=[WindowRow(1, 8192, 16384, -1, 2, boundary)]), [2])
    out = read(cache, 2, boundary)
    assert torch.equal(out, 1 + (torch.arange(boundary - WINDOW, boundary) >= 8192).float())
    assert torch.all(read(cache, 1, 16384) == 2)


def test_positions_and_ring():
    h = torch.arange(1048400, 1048464)
    slots = torch.arange(1, 65)
    inp = NS(history_lengths=h, target_position_ids=None, clone=lambda **kw: NS(**kw))
    out = remap(inp, slots)
    assert torch.equal(out.target_position_ids.view(-1, 8)[:, 0], h)
    for i, history in enumerate(h.tolist()):
        p = torch.arange(history - WINDOW, history + 8)
        local = p - history + out.history_lengths[i]
        assert torch.equal(out.block_offsets[i, local // PAGE], slots[i] * PAGES + (p // PAGE) % PAGES)
        assert torch.equal(local % PAGE, p % PAGE)


def test_failed_producer_not_reused():
    maker, trie, add = _prefix_fixture(8)
    cache = pool(maker)
    prefix = list(range(3072))
    producer = add(prefix + [1])
    packet = _prefix_packet(maker, [producer], (3072,))
    maker._bind_compact_state(packet)
    ticket = packet['cache_inputs'].ssm_state_access_id
    write(cache, packet['inputs'])
    maker.state_checkpoints.publish_forward(ticket)
    owner = maker.compact_state_manager
    maker.state_checkpoints.fail_forward(ticket)
    owner.complete(owner._accesses[ticket], success=False)
    maker.state_checkpoints.complete_forward(ticket)
    seq = maker.scheduler.add_session(98).add_sequence(prefix + [2])
    trie.match(seq)
    assert seq.num_history_ids == 0


def test_check_disjoint_ranges():
    assert WindowRow(1, 8192, 16384, -1, 2, 12288).intervals() == [(10240, 12288), (14336, 16384)]
    assert WindowRow(1, 8192, 16384, -1, 2, 15360).intervals() == [(13312, 16384)]
    with pytest.raises(ValueError):
        WindowRow(1, 8192, 16384, 2, 2, 12288)


def test_local_only_contract(monkeypatch):
    from lmdeploy.pytorch.disagg.config import EngineRole
    from lmdeploy.pytorch.spec_decode.swa import validate

    maker = _maker(8, budget=8192, prefix=True, block_size=64, checkpoint_budget=3, save_alignment=1024)
    cache = maker.scheduler.cache_config
    cfg = NS(
        architectures=['DFlash2DraftModel'],
        layer_types=['sliding_attention'] * 5,
        sliding_window=2048,
        hidden_size=4096,
        head_dim=128,
    )
    target = NS(hf_config=NS(model_type='glm5_next'))
    spec = NS(
        method='dflash',
        model_config=NS(hf_config=cfg, dtype=torch.bfloat16),
        num_speculative_tokens=7,
        enable_adaptive_verification=False,
    )
    cap = cache.compact_state_capacity
    pool = validate(cache, target, spec)
    assert (pool.slots, pool.page, pool.window, pool.pages) == (
        cap.request_slots + cap.checkpoint_budget, 64, 2048, 2048 // 64 + 2)
    with monkeypatch.context() as m:
        m.setattr(spec, 'enable_adaptive_verification', True)
        assert validate(cache, target, spec) == pool
    for obj, key, value in [
        (cache, 'role', EngineRole.Decode),
        (cache, 'kv_transfer_config', object()),
        (cache, 'enable_prefix_caching', False),
        (cfg, 'layer_types', ['full_attention'] * 5),
    ]:
        with monkeypatch.context() as m:
            m.setattr(obj, key, value)
            with pytest.raises(ValueError):
                validate(cache, target, spec)


def test_remap_packed_variable_seq_length():
    """AV packed decode with ragged seq_length=[5, 2, 8] builds exact 1D
    positions."""
    from types import SimpleNamespace as NS

    from lmdeploy.pytorch.spec_decode.swa import Ring, remap

    class _Inputs(NS):

        def clone(self, **kwargs):
            data = dict(self.__dict__)
            data.update(kwargs)
            return _Inputs(**data)

    ring = Ring(page=64, window=1024, pages=18)
    seq_length = torch.tensor([5, 2, 8], dtype=torch.long)
    history = torch.tensor([100, 1200, 64], dtype=torch.long)
    inputs = _Inputs(
        input_ids=torch.zeros(1, int(seq_length.sum()), dtype=torch.long),
        seq_length=seq_length,
        history_lengths=history,
        max_q_seqlen=8,
        target_position_ids=None,
    )
    out = remap(inputs, torch.tensor([0, 1, 2]), ring=ring)
    expected_pos = torch.cat([
        torch.arange(5) + 100,
        torch.arange(2) + 1200,
        torch.arange(8) + 64,
    ]).unsqueeze(0)
    assert torch.equal(out.target_position_ids, expected_pos)
    assert out.block_offsets.shape == (3, ring.pages)
    assert out.history_lengths.tolist() == [100, 1200 - ((1200 - 1024) // 64) * 64, 64]


def test_any_all_sliding_geometry():
    """Only the layer pattern is a model gate; geometry comes from the
    config."""
    import lmdeploy.pytorch.spec_decode.swa as swa

    maker = _maker(8, budget=8192, requests=1, prefix=True, block_size=64, checkpoint_budget=3, save_alignment=1024)
    cache = maker.scheduler.cache_config
    cfg = NS(
        architectures=['DFlash2DraftModel'],
        layer_types=['sliding_attention'] * 3,
        sliding_window=1024,
        hidden_size=2048,
        head_dim=64,
    )
    target = NS(hf_config=NS(model_type='custom'))
    spec = NS(
        method='dflash',
        model_config=NS(hf_config=cfg, dtype=torch.bfloat16),
        num_speculative_tokens=5,
        enable_adaptive_verification=False,
    )
    saved = (swa.PAGE, swa.WINDOW, swa.PAGES)
    try:
        pool = swa.validate(cache, target, spec)
        assert pool.slots > 0
        assert (pool.page, pool.window, pool.pages) == (64, 1024, 1024 // 64 + 2)
        # Admission publishes geometry through the returned pool only; it must
        # not rewrite the process-wide default.
        assert (swa.PAGE, swa.WINDOW, swa.PAGES) == saved

        cfg.layer_types = ['sliding_attention', 'full_attention', 'sliding_attention']
        with pytest.raises(ValueError):
            swa.validate(cache, target, spec)

        cfg.layer_types = ['sliding_attention'] * 3
        cfg.sliding_window = 1000
        with pytest.raises(ValueError):
            swa.validate(cache, target, spec)

        cfg.sliding_window = 1024
        spec.num_speculative_tokens = 64
        with pytest.raises(ValueError):
            swa.validate(cache, target, spec)
    finally:
        swa.PAGE, swa.WINDOW, swa.PAGES = saved


def test_ring_from_cache_config():
    """The admitted pool travels through the cache config, not module
    globals."""
    from lmdeploy.pytorch.spec_decode.swa import Ring, pool_from, ring_from

    assert ring_from(NS(draft_swa=None)) == Ring(PAGE, WINDOW, PAGES)
    assert pool_from(NS(draft_swa=None)) is None
    pool = Pool(7, 32, 256, 10)
    assert pool_from(NS(draft_swa=pool)) is pool
    ring = ring_from(NS(draft_swa=pool))
    assert (ring.page, ring.window, ring.pages) == (32, 256, 10)
    inputs = NS(
        max_q_seqlen=4,
        history_lengths=torch.tensor([300, 4096]),
        target_position_ids=None,
        clone=lambda **kw: NS(**kw),
    )
    out = remap(inputs, torch.tensor([0, 1]), ring=ring)
    assert out.block_offsets.shape == (2, 10)
    assert out.max_kv_seqlen == 10 * 32 and out.sum_kv_seqlen == 2 * 10 * 32
    assert remap(inputs, torch.tensor([0, 1])).block_offsets.shape == (2, PAGES)


def test_ring_draft_page_geometry():
    """Leases and decode plans use the published page/window."""
    from lmdeploy.pytorch.paging.draft_pages import DraftPages
    from lmdeploy.pytorch.spec_decode.swa import Ring

    ring = Ring(32, 256, 10)
    pages = DraftPages(0, 4 * ring.pages, ring)
    unit = NS(pages=None, boundary=96)
    pages.reserve(unit, 96)
    assert set(unit.pages) == {0, 1, 2}
    from lmdeploy.pytorch.spec_decode.swa import decode_plan
    plan = decode_plan(pages, unit, NS(auxiliary_id=1, aliases={}))
    assert len(plan) == 2 * (ring.window // ring.page)
    assert plan[:3] == tuple(ring.pages + i % ring.pages for i in range(3))
    assert plan[3:8] == (-1, ) * 5


def test_context_kv_model_capability():
    """The model owns the packing decision; plans only consume it."""
    from lmdeploy.pytorch.spec_decode.proposers.context_kv import ContextKV

    assert ContextKV.model_supported(NS(context_kv_packable=lambda: True))
    assert not ContextKV.model_supported(NS(context_kv_packable=lambda: False))
    assert not ContextKV.model_supported(NS())


def test_freeze_decode_launches_one_copy_per_layer_pair(monkeypatch):
    """A decode checkpoint submits exactly one copy kernel per K/V row."""
    import lmdeploy.pytorch.kernels.cuda.copy_cache as copy_cache
    from lmdeploy.pytorch.spec_decode.swa import Ring, freeze_decode

    launches = []

    class _Kernel:

        def __getitem__(self, grid):

            def run(*args, **kwargs):
                launches.append(grid)

            return run

    monkeypatch.setattr(copy_cache, '_copy_cache_blocks_kernel', _Kernel())
    ring = Ring(64, 2048, 34)
    width = 4 + 2 * (ring.window // ring.page)
    plan = torch.zeros(width, 2, dtype=torch.long)
    cache = [(torch.zeros(4, 64, 2, 128), torch.zeros(4, 64, 2, 128)) for _ in range(5)]
    freeze_decode(cache, plan, torch.tensor([True, False]), ring)
    assert len(launches) == 2 * len(cache)


def test_materialize_context_swa_decode_remaps_or_skips_when_profiling():
    """SWA decode materialize_context remaps real slots and skips remap for AV
    profiling."""
    from lmdeploy.pytorch.spec_decode.proposers.dflash import DFlash
    from lmdeploy.pytorch.spec_decode.swa import Pool

    pool = Pool(4, 64, 2048, 34)
    cache_engine = NS(cache_config=NS(draft_swa=pool))
    context_inputs = NS(
        max_q_seqlen=4,
        history_lengths=torch.tensor([128]),
        input_ids=torch.zeros(1, 4, dtype=torch.long),
        target_position_ids=None,
        clone=lambda **kw: NS(**kw),
    )
    target_hidden = torch.zeros(1, 4, 8)
    context_lengths = torch.tensor([4])

    calls = []
    proposer = DFlash.__new__(DFlash)
    proposer._draft_aliases = None
    proposer._prepare_context_materialization = lambda m, e: (context_inputs, target_hidden, context_lengths, None)
    proposer._prefill_windows = lambda *a, **kw: calls.append(('prefill', a))
    proposer._materialize_context = lambda *a, **kw: calls.append(('materialize', a))

    # Real decode skip-query / guided-decoding: has state_offsets -> must remap + pass context_lengths
    proposer.materialize_context(NS(is_dummy=False, is_decoding=True, state_offsets=torch.tensor([2])), NS(),
                                 cache_engine)
    assert len(calls) == 1 and calls[0][0] == 'materialize'
    remapped, hidden, ce, ctx_lens = calls[0][1]
    assert remapped is not context_inputs
    assert remapped.block_offsets.shape == (1, 34)
    assert remapped.block_offsets[0, 0].item() == 2 * 34
    assert ctx_lens is context_lengths

    # AV startup profiling: is_decoding=True, state_offsets=None -> direct materialize, no prefill/remap
    calls.clear()
    proposer.materialize_context(NS(is_dummy=False, is_decoding=True, state_offsets=None), NS(), cache_engine)
    assert len(calls) == 1 and calls[0][0] == 'materialize'
    assert calls[0][1] == (context_inputs, target_hidden, cache_engine)
