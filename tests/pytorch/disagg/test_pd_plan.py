# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from lmdeploy.pytorch.disagg.conn.protocol import DistServeCachePoolInfo, MigrationProtocol, PDHandoff
from lmdeploy.pytorch.disagg.messages import MigrationExecutionBatch, PDReceiveRequest, PDTransferResult
from lmdeploy.pytorch.disagg.runtime import PDWorkerRuntime
from lmdeploy.pytorch.disagg.schema import describe_pd_pools
from lmdeploy.pytorch.engine.cache_engine.layout import CachePool
from lmdeploy.pytorch.engine.cache_engine.migration import build_cache_pool_assignments


@pytest.mark.parametrize('pairs, runs', [([(0, 1), (1, 2), (2, 3)], 1), ([(0, 1), (1, 3), (3, 4)], 3)])
def test_plan_copies_paired_runs_and_keeps_other_entries(pairs, runs):
    source = torch.arange(2 * 6 * 8, dtype=torch.uint8).view(2, 6, 8)
    destination = torch.full((2, 5, 8), 255, dtype=torch.uint8)
    remote = describe_pd_pools(dict(target=[CachePool(source, 1, transfer_ranges=())]))
    local = describe_pd_pools(dict(target=[CachePool(destination, 1)]))
    plan = build_cache_pool_assignments(local, remote, pairs)
    assert len(plan) == 2 * runs
    for task in plan:
        destination.view(-1)[task.source_offset:task.source_offset + task.length].copy_(
            source.view(-1)[task.target_offset:task.target_offset + task.length])
    for src, dst in pairs:
        assert torch.equal(destination[:, dst], source[:, src])
    assert (destination[:, 0] == 255).all()
    with pytest.raises(RuntimeError, match='outside'):
        build_cache_pool_assignments(local, remote, [(6, 1)])


@pytest.mark.parametrize('group', ['draft', 'state', 'auxiliary', 'legacy_state'])
@pytest.mark.parametrize('endpoint', ['local', 'remote', 'both'])
@pytest.mark.parametrize('pairs', [[], [(0, 1)]])
def test_non_target_pools_require_explicit_group_pairs(group, endpoint, pairs):
    target = DistServeCachePoolInfo(shape=(4, 8), dtype='torch.uint8', element_size=1, entry_axis=0)
    other = target.model_copy(update=dict(group=group))
    local = [target, other if endpoint in ('local', 'both') else target]
    remote = [target, other if endpoint in ('remote', 'both') else target]
    with pytest.raises(RuntimeError, match='non-target cache pools require explicit group_pairs'):
        build_cache_pool_assignments(local, remote, pairs)


@pytest.mark.parametrize('kv_cached', [False, True])
def test_explicit_group_pairs_copy_independent_entries(kv_cached):
    groups = ['target', 'draft', 'state', 'auxiliary']
    sources = [(torch.arange(6 * 8, dtype=torch.uint8) + index * 48).view(6, 8)
               for index in range(len(groups))]
    destinations = [torch.full((5, 8), 255, dtype=torch.uint8) for _ in groups]
    remote = describe_pd_pools({group: [CachePool(tensor, 0)] for group, tensor in zip(groups, sources)})
    local = describe_pd_pools({group: [CachePool(tensor, 0)] for group, tensor in zip(groups, destinations)})
    kv_pairs = [] if kv_cached else [(0, 1), (1, 2)]
    group_pairs = dict(target=kv_pairs, draft=kv_pairs, state=[(2, 0)], auxiliary=[(4, 3)])
    plan = build_cache_pool_assignments(local, remote, (), group_pairs=group_pairs)
    assert {groups[task.mr_key] for task in plan} == {group for group, pairs in group_pairs.items() if pairs}
    for task in plan:
        source = sources[task.mr_key].view(-1)
        destination = destinations[task.mr_key].view(-1)
        destination[task.source_offset:task.source_offset + task.length].copy_(
            source[task.target_offset:task.target_offset + task.length])
    for group, source, destination in zip(groups, sources, destinations):
        expected = torch.full_like(destination, 255)
        for src, dst in group_pairs[group]:
            expected[dst].copy_(source[src])
        assert torch.equal(destination, expected), group


@pytest.mark.parametrize('group', ['target', 'draft'])
def test_packed_plan_retains_run_order_and_layer_strides(group):
    from lmdeploy.pytorch.disagg.backend.mooncake import _expand_runs
    from lmdeploy.pytorch.disagg.messages import PoolRunAssignment

    def pool(entries):
        return DistServeCachePoolInfo(shape=(2, 4, entries, 7), dtype='torch.float16',
                                      element_size=2, entry_axis=2, group=group)

    local, remote = [pool(15), pool(15)], [pool(13), pool(13)]
    pairs = [(3, 4), (4, 5), (10, 14), (1, 12), (6, 0), (7, 1), (8, 2)]
    groups = {group: pairs}
    plain = build_cache_pool_assignments(local, remote, (), group_pairs=groups)
    packed = build_cache_pool_assignments(local, remote, (), group_pairs=groups, pack_runs=True)
    assert len(packed) == 2
    assert all(isinstance(task, PoolRunAssignment) for task in packed)
    assert packed[0].runs is packed[1].runs
    assert sum(task.num_segments for task in packed) == len(plain) == 64
    assert sum(task.length for task in packed) == sum(task.length for task in plain)
    for item in packed:
        actual = _expand_runs(item, 8 * 15 * 14, 8 * 13 * 14)
        expected = [(t.source_offset, t.target_offset, t.length) for t in plain if t.mr_key == item.mr_key]
        assert list(zip(*actual)) == expected

    assert not build_cache_pool_assignments(local, remote, (), group_pairs={group: []}, pack_runs=True)
    for pair in [(-1, 8), (2, -1), (13, 8), (2, 15)]:
        with pytest.raises(RuntimeError, match='outside'):
            build_cache_pool_assignments(local, remote, (), group_pairs={group: pairs + [pair]}, pack_runs=True)


def test_packed_plan_leaves_different_entry_axes_on_segment_path():
    local = DistServeCachePoolInfo(shape=(8, 32, 2), dtype='torch.uint8', element_size=1, entry_axis=1)
    remote = local.model_copy(update=dict(shape=(32, 8, 2), entry_axis=0))
    pairs = [(i, 31 - i) for i in range(32)]
    assert build_cache_pool_assignments([local], [remote], pairs, pack_runs=True) == (
        build_cache_pool_assignments([local], [remote], pairs))


def test_packed_plan_shares_target_and_draft_only_when_identical():
    target = DistServeCachePoolInfo(shape=(2, 18, 7), dtype='torch.uint8', element_size=1, entry_axis=1)
    draft = target.model_copy(update=dict(group='draft'))
    pools = [target, draft]
    pairs = [(i, 17-i) for i in range(16)]
    groups = dict(target=pairs, draft=pairs)
    plan = build_cache_pool_assignments(pools, pools, (), group_pairs=groups, pack_runs=True)
    assert plan[0].runs is plan[1].runs

    # Sharing the run list must not bypass validation for the second pool.
    smaller = draft.model_copy(update=dict(shape=(2, 17, 7)))
    with pytest.raises(RuntimeError, match='outside cache pool 1'):
        build_cache_pool_assignments([target, smaller], pools, (), group_pairs=groups, pack_runs=True)

    groups['draft'] = [(i, i) for i in range(16)]
    plan = build_cache_pool_assignments(pools, pools, (), group_pairs=groups, pack_runs=True)
    assert [task.num_segments for task in plan] == [32, 1, 1]


def test_split_pages_preserve_independent_draft_mapping_and_check_limits():
    pools = [DistServeCachePoolInfo(shape=(8, 4), dtype='torch.uint8', element_size=1, entry_axis=0, group=group)
             for group in ('target', 'draft')]
    pairs = dict(draft=[(0, 3)], target=[(2, 1)])
    plan = build_cache_pool_assignments(pools, pools, (), group_pairs=pairs, kv_pages_per_block=2)
    assert [(t.target_offset, t.source_offset, t.length) for t in plan] == [(16, 8, 8), (0, 24, 8)]
    with pytest.raises(ValueError, match='page'):
        build_cache_pool_assignments(pools, pools, (), group_pairs=pairs, kv_pages_per_block=0)
    with pytest.raises(RuntimeError, match='outside'):
        build_cache_pool_assignments(pools, pools, (), group_pairs=pairs, kv_pages_per_block=3)


@pytest.mark.parametrize('tp', [2, 1], ids=['dp4', 'dp8'])
@pytest.mark.parametrize('pages', [1, 4])
@pytest.mark.parametrize('cached', [False, True])
def test_dflash2_worker_plan_copies_rank_local_kv_and_state(tp, pages, cached):
    # Run the plan against real CPU storage, including the bytes that must stay untouched.
    pairs = [] if cached else [(3, 0), (4, 1), (1, 3)]
    handoff = PDHandoff(transfer_id='x', engine_epoch='p', cache_schema='schema', prompt_digest='x',
                        prompt_token_count=12, valid_token_count=12, first_token_id=8, random_seed=42,
                        random_offset=13, block_size=4, block_ids=[3, 4, 1], state_ids=[2, 4][:tp], auxiliary_id=3)
    receive = PDReceiveRequest(remote_engine_id='p', handoff=handoff, block_pairs=pairs, state_id=1, auxiliary_id=2)
    batch = MigrationExecutionBatch(protocol=MigrationProtocol.RDMA, receives=[receive])
    widths = dict(target=pages, draft=pages, state=1, auxiliary=1)

    def endpoint(rank, tensors):
        pools = describe_pd_pools({name: [CachePool(t.flatten(1, 2), 1)] for name, t in zip(widths, tensors)})
        return SimpleNamespace(version=2, cache_schema='schema', cache_pools=pools, tp_rank=rank)

    for rank in range(8):
        local = rank % tp
        src = [(torch.arange(36 * w, dtype=torch.int32) + 1000 * (rank * 4 + i)).view(2, 6, w, 3)
               for i, w in enumerate(widths.values())]
        dst = [torch.full_like(t[:, :5], -1).contiguous() for t in src]
        runtime = PDWorkerRuntime.__new__(PDWorkerRuntime)
        runtime.rank, runtime.attn_tp, runtime.tp_rank = rank, tp, local
        runtime.schema, runtime.pages_per_block = 'schema', pages
        runtime.cache_config = SimpleNamespace(block_size=4)
        runtime.local_endpoint = endpoint(local, dst)
        runtime.pool_infos = runtime.local_endpoint.cache_pools
        runtime.remote_endpoints = {}
        completed = PDTransferResult(transfer_id='x', status='completed')
        runtime.backend = Mock(p2p_migrate=AsyncMock(return_value=completed))
        # No transfer can start before registration, even on a full prefix hit.
        result, = asyncio.run(runtime.migrate(batch))
        assert result.status == 'failed_drained' and 'not connected' in result.error
        runtime.backend.p2p_migrate.assert_not_called()
        endpoints = [endpoint(i, src) for i in range(tp)]
        if tp > 1:
            with pytest.raises(ValueError, match='rank mismatch'):
                runtime.p2p_connect('p', endpoints[::-1])
            runtime.backend.p2p_connect.assert_not_called()
        runtime.p2p_connect('p', endpoints)
        assert runtime.remote_endpoints['p'] is endpoints[local]
        result, = asyncio.run(runtime.migrate(batch))
        assert result is completed
        plan = runtime.backend.p2p_migrate.call_args.args[0]
        assert plan.remote_engine_epoch == handoff.engine_epoch
        assert len(plan.batch) == (4 if cached else 12)
        for task in plan.batch:
            remote = src[task.mr_key].view(torch.uint8).flatten()
            target = dst[task.mr_key].view(torch.uint8).flatten()
            target.narrow(0, task.source_offset, task.length).copy_(remote.narrow(0, task.target_offset, task.length))
        for source, actual, entries in zip(src, dst, (pairs, pairs, [(handoff.state_ids[local], 1)], [(3, 2)])):
            expected = torch.full_like(actual, -1)
            for old, new in entries:
                expected[:, new] = source[:, old]
            assert torch.equal(actual, expected), (rank, entries)


def test_pd_rejects_different_draft_page_geometry():
    target = SimpleNamespace(rank=0, tp_rank=0, cache_config=None, gpu_allocation=SimpleNamespace(pools=()),
                             block_cache_plan=SimpleNamespace(kernel_blocks_per_logical_block=2))
    draft = SimpleNamespace(block_cache_plan=SimpleNamespace(kernel_blocks_per_logical_block=1))
    with pytest.raises(ValueError, match='pages per logical block'):
        PDWorkerRuntime(target, draft, None, None, SimpleNamespace(attn_tp=1), None)
