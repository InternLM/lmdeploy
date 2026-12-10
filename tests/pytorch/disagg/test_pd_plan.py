# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.disagg.conn.protocol import DistServeCachePoolInfo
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
