# Copyright (c) OpenMMLab. All rights reserved.
from dataclasses import replace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from lmdeploy.pytorch.config import DistConfig
from lmdeploy.pytorch.distributed import get_dist_manager, reduce_scatter_by_tp_sizes
from tests.pytorch.distributed_test_utils import spawn_with_timeout


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('attn_tp,sizes', [
    (2, [32, 1]),
    (2, [1, 32]),
    (2, [3, 3]),
    (1, [3, 1]),
    (2, [0, 1]),
])
def test_reduce_scatter_preserves_partials(monkeypatch, dtype, attn_tp, sizes):
    def receive(output, chunks, *, group):
        assert group is process_group
        assert len(chunks) == config.world_size
        output.fill_(10)

    monkeypatch.setattr(dist, 'reduce_scatter', receive)
    process_group = object()
    config = DistConfig(tp=attn_tp * len(sizes), dp=len(sizes), dcp=1)
    manager = get_dist_manager()
    with manager.context(replace(manager.current_context(), dist_config=config)):
        for rank in range(config.world_size):
            partials = torch.full((sum(sizes), 8), rank + 1, dtype=dtype)
            before = partials.clone()
            output = reduce_scatter_by_tp_sizes(partials, rank, sizes, group=process_group)
            assert output.shape == (sizes[rank // attn_tp], 8)
            assert output.dtype == dtype and output.device == partials.device
            torch.testing.assert_close(output, torch.full_like(output, 10), rtol=0, atol=0)
            torch.testing.assert_close(partials, before, rtol=0, atol=0)


def _check_result(output, expected, partials, original, cpu_group):
    error = None
    try:
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(partials, original, rtol=0, atol=0)
    except AssertionError as exc:
        error = f'rank {dist.get_rank()}: {exc}'
    # Propagate failures before any rank enters the next collective or cleanup.
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error, group=cpu_group)
    assert not any(errors), '\n'.join(filter(None, errors))


def _reduce_scatter_worker(rank, rendezvous, dtype):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    dist.init_process_group('nccl', init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=60))
    cpu_group = dist.new_group(backend='gloo', timeout=timedelta(seconds=60))
    manager = get_dist_manager()
    try:
        for sizes in ([32, 1], [1, 32], [3, 3], [1, 3, 2, 4]):
            config = DistConfig(tp=4, dp=len(sizes), dcp=1)
            replica = rank // config.attn_tp
            start = sum(sizes[:replica])
            pattern = (torch.arange(sum(sizes), device=device)[:, None] % 4
                       + torch.arange(128, device=device)[None, :] % 3).to(dtype)
            partials = torch.empty_like(pattern)
            with manager.context(replace(manager.current_context(), dist_config=config)):
                for step in range(3):
                    original = pattern + rank + 1 + step
                    partials.copy_(original)
                    expected = (pattern * 4 + 10 + 4 * step)[start:start + sizes[replica]]
                    output = reduce_scatter_by_tp_sizes(partials, rank, sizes, group=dist.group.WORLD)
                    _check_result(output, expected, partials, original, cpu_group)

                if sizes == [32, 1]:
                    warmup_stream = torch.cuda.Stream()
                    warmup_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(warmup_stream):
                        for _ in range(3):
                            output = reduce_scatter_by_tp_sizes(partials, rank, sizes, group=dist.group.WORLD)
                    torch.cuda.current_stream().wait_stream(warmup_stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = reduce_scatter_by_tp_sizes(partials, rank, sizes, group=dist.group.WORLD)
                    for step in range(3):
                        original = pattern + rank + 1 + step
                        partials.copy_(original)
                        expected = (pattern * 4 + 10 + 4 * step)[start:start + sizes[replica]]
                        graph.replay()
                        _check_result(output, expected, partials, original, cpu_group)
                    graph.reset()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason='requires four idle CUDA GPUs')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16], ids=['fp32', 'bf16'])
def test_reduce_scatter_matches_reference_on_cuda(tmp_path, dtype):
    spawn_with_timeout(_reduce_scatter_worker, args=(f'file://{tmp_path}/reduce-scatter', dtype),
                       nprocs=4, timeout=180)
