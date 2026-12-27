# Copyright (c) OpenMMLab. All rights reserved.
"""PD cache-pool description and byte-transfer planning."""

from collections.abc import Iterator, Mapping, Sequence
from math import prod

from lmdeploy.pytorch.disagg.conn.protocol import DistServeCachePoolInfo
from lmdeploy.pytorch.disagg.messages import AssignmentInstruct, EntryRuns, PoolRunAssignment

from .layout import CachePool

# Below this size, expanding NumPy arrays costs more than small scalar plans.
_MIN_PACKED_SEGMENTS = 32


def describe_cache_pools(pools: Sequence[CachePool], num_blocks: int) -> tuple[DistServeCachePoolInfo, ...]:
    """Validate owning pools and describe their transferable entry layout."""
    descriptions = []
    for pool_id, pool in enumerate(pools):
        tensor = pool.tensor
        if not tensor.is_contiguous():
            raise RuntimeError(f'PD migration requires contiguous cache pool {pool_id}.')
        if tensor.shape[pool.entry_axis] != num_blocks:
            raise RuntimeError(
                f'PD migration requires cache pool {pool_id} entry count {num_blocks}, '
                f'but got {tensor.shape[pool.entry_axis]}.')
        descriptions.append(
            DistServeCachePoolInfo(shape=tuple(tensor.shape),
                                   dtype=str(tensor.dtype),
                                   element_size=tensor.element_size(),
                                   entry_axis=pool.entry_axis))
    return tuple(descriptions)


def infer_remote_pool_without_metadata(local_pools: Sequence[DistServeCachePoolInfo],
                                       remote_num_blocks: int) -> tuple[DistServeCachePoolInfo, ...]:
    """Infer a single-pool endpoint shape for a peer without metadata."""
    if len(local_pools) != 1 or local_pools[0].entry_axis != 1:
        raise RuntimeError('The remote PD endpoint must provide cache-pool metadata for this layout.')

    local_pool = local_pools[0]
    remote_shape = list(local_pool.shape)
    remote_shape[local_pool.entry_axis] = remote_num_blocks
    return (DistServeCachePoolInfo(shape=tuple(remote_shape),
                                   dtype=local_pool.dtype,
                                   element_size=local_pool.element_size,
                                   entry_axis=local_pool.entry_axis), )


def validate_cache_pool_layouts(local_pools: Sequence[DistServeCachePoolInfo],
                                remote_pools: Sequence[DistServeCachePoolInfo], local_num_blocks: int,
                                remote_num_blocks: int) -> None:
    """Validate one-to-one logical payload compatibility across endpoints."""
    if len(local_pools) != len(remote_pools):
        raise RuntimeError('PD endpoints must expose the same number of cache pools, '
                           f'but got {len(local_pools)} local and {len(remote_pools)} remote pools.')

    for pool_id, (local, remote) in enumerate(zip(local_pools, remote_pools)):
        _validate_cache_pool(local, local_num_blocks, pool_id, 'local')
        _validate_cache_pool(remote, remote_num_blocks, pool_id, 'remote')
        if _payload_shape(local) != _payload_shape(remote):
            raise RuntimeError(f'PD cache pool {pool_id} payload shapes differ: '
                               f'{_payload_shape(local)} local and {_payload_shape(remote)} remote.')
        if local.dtype != remote.dtype or local.element_size != remote.element_size:
            raise RuntimeError(f'PD cache pool {pool_id} dtypes differ: '
                               f'{local.dtype} local and {remote.dtype} remote.')


def build_cache_pool_assignments(
        local_pools: Sequence[DistServeCachePoolInfo], remote_pools: Sequence[DistServeCachePoolInfo],
        block_pairs: Sequence[tuple[int, int]], *,
        group_pairs: Mapping[str, Sequence[tuple[int, int]]] | None = None,
        kv_pages_per_block: int = 1, pack_runs: bool = False) -> list[AssignmentInstruct | PoolRunAssignment]:
    """Map source and target block entries into contiguous byte assignments.

    Only target and draft runs are scaled by kv_pages_per_block.
    Without explicit group_pairs, both endpoints must contain only target cache pools. With pack_runs, fragmented pools
    are expanded in the transfer worker.
    """
    if len(local_pools) != len(remote_pools):
        raise RuntimeError('PD endpoints must expose the same number of cache pools.')
    if group_pairs is None and any(
            pool.group != 'target' for pools in (local_pools, remote_pools) for pool in pools):
        raise RuntimeError('PD non-target cache pools require explicit group_pairs.')

    pairs_by_group = group_pairs if group_pairs is not None else dict(target=block_pairs)
    if kv_pages_per_block < 1:
        raise ValueError('PD needs at least one page per KV block.')
    # A full handoff maps target and draft pools with the very same
    # sequence of admitted blocks. Share runs but check each distinct shape.
    shared_kv = pairs_by_group.get('draft') is pairs_by_group.get('target')
    runs_by_group = {}
    checked = set()
    packed = {}
    assignments = []
    for pool_id, (local, remote) in enumerate(zip(local_pools, remote_pools)):
        group = 'target' if shared_kv and local.group == 'draft' else local.group
        if group not in runs_by_group:
            scale = kv_pages_per_block if group in ('target', 'draft') else 1
            runs_by_group[group] = _paired_runs(pairs_by_group.get(group, ()), scale)
        runs = runs_by_group[group]
        if not runs:
            continue
        if local.entry_axis != remote.entry_axis:
            # Legacy layouts may split one entry differently on each side.
            for remote_start, local_start, count in runs:
                for offset in range(count):
                    assignments.extend(_pair_segments(
                        pool_id, _entry_segments(local, local_start + offset, pool_id, 'source'),
                        _entry_segments(remote, remote_start + offset, pool_id, 'target')))
            continue
        local_count = local.shape[local.entry_axis]
        remote_count = remote.shape[remote.entry_axis]
        bounds = (group, remote_count, local_count)
        if bounds not in checked:
            if any(src < 0 or src + n > remote_count or dst < 0 or dst + n > local_count for src, dst, n in runs):
                raise RuntimeError(f'PD entry run is outside cache pool {pool_id}.')
            checked.add(bounds)
        if _payload_shape(local) != _payload_shape(remote) or local.element_size != remote.element_size:
            raise RuntimeError(f'PD cache pool {pool_id} payload sizes differ.')
        entry_bytes = prod(local.shape[local.entry_axis + 1:]) * local.element_size
        rows = prod(local.shape[:local.entry_axis])
        if not entry_bytes or not rows:
            continue
        if pack_runs and len(runs) > 1 and len(runs) * rows >= _MIN_PACKED_SEGMENTS:
            if group not in packed:
                packed[group] = EntryRuns(ranges=runs)
            assignments.append(PoolRunAssignment(
                mr_key=pool_id, rows=rows, local_entries=local_count, remote_entries=remote_count,
                entry_bytes=entry_bytes, runs=packed[group]))
            continue
        for remote_start, local_start, count in runs:
            for row in range(rows):
                assignments.append(AssignmentInstruct(
                    mr_key=pool_id, source_offset=(row * local_count + local_start) * entry_bytes,
                    target_offset=(row * remote_count + remote_start) * entry_bytes, length=count * entry_bytes))
    return assignments


def _paired_runs(pairs: Sequence[tuple[int, int]], scale: int) -> list[tuple[int, int, int]]:
    """Coalesce runs contiguous at both ends, then convert their units."""
    runs = []
    start_remote = start_local = count = 0
    for remote, local in pairs:
        if count and remote == start_remote + count and local == start_local + count:
            count += 1
            continue
        if count:
            runs.append((start_remote * scale, start_local * scale, count * scale))
        start_remote, start_local, count = int(remote), int(local), 1
    if count:
        runs.append((start_remote * scale, start_local * scale, count * scale))
    return runs


def _validate_cache_pool(pool: DistServeCachePoolInfo, num_blocks: int, pool_id: int, endpoint: str) -> None:
    if pool.entry_axis < 0 or pool.entry_axis >= len(pool.shape):
        raise RuntimeError(f'PD {endpoint} cache pool {pool_id} has invalid entry_axis={pool.entry_axis}.')
    if pool.element_size <= 0:
        raise RuntimeError(f'PD {endpoint} cache pool {pool_id} has invalid element_size={pool.element_size}.')
    if any(dim < 0 for dim in pool.shape):
        raise RuntimeError(f'PD {endpoint} cache pool {pool_id} has invalid shape {pool.shape}.')
    if pool.shape[pool.entry_axis] != num_blocks:
        raise RuntimeError(f'PD {endpoint} cache pool {pool_id} must contain {num_blocks} block entries, '
                           f'but got {pool.shape[pool.entry_axis]}.')


def _payload_shape(pool: DistServeCachePoolInfo) -> tuple[int, ...]:
    return pool.shape[:pool.entry_axis] + pool.shape[pool.entry_axis + 1:]


def _entry_segments(pool: DistServeCachePoolInfo, entry: int, pool_id: int,
                    endpoint: str) -> tuple[tuple[int, int], ...]:
    num_entries = pool.shape[pool.entry_axis]
    if entry < 0 or entry >= num_entries:
        raise RuntimeError(
            f'PD {endpoint} block {entry} is outside cache pool {pool_id} with {num_entries} entries.')

    prefix_count = prod(pool.shape[:pool.entry_axis])
    suffix_nbytes = prod(pool.shape[pool.entry_axis + 1:]) * pool.element_size
    prefix_stride = num_entries * suffix_nbytes
    if suffix_nbytes == 0:
        return ()
    return tuple((prefix * prefix_stride + entry * suffix_nbytes, suffix_nbytes)
                 for prefix in range(prefix_count))


def _pair_segments(pool_id: int, source_segments: Sequence[tuple[int, int]],
                   target_segments: Sequence[tuple[int, int]]) -> Iterator[AssignmentInstruct]:
    source_id = target_id = 0
    source_used = target_used = 0
    while source_id < len(source_segments) and target_id < len(target_segments):
        source_offset, source_length = source_segments[source_id]
        target_offset, target_length = target_segments[target_id]
        length = min(source_length - source_used, target_length - target_used)
        yield AssignmentInstruct(mr_key=pool_id,
                                 target_offset=target_offset + target_used,
                                 source_offset=source_offset + source_used,
                                 length=length)

        source_used += length
        target_used += length
        if source_used == source_length:
            source_id += 1
            source_used = 0
        if target_used == target_length:
            target_id += 1
            target_used = 0

    if source_id != len(source_segments) or target_id != len(target_segments):
        raise RuntimeError(f'PD cache pool {pool_id} source and target payload sizes differ.')
