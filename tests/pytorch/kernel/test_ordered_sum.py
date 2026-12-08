# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('ranks', [1, 2, 4, 8])
@pytest.mark.parametrize('size', [0, 1, 31, 1023, 1024, 1025, 65537])
def test_rank_ordered_sum(dtype, ranks, size):
    from lmdeploy.pytorch.kernels.cuda.ordered_sum import rank_ordered_sum
    torch.manual_seed(19)
    gathered = torch.randn(ranks, size, device='cuda', dtype=dtype)
    if ranks >= 4 and size:
        # Cancellation distinguishes per-add rounding from a final-only cast.
        gathered[:, 0] = 0
        base = {torch.bfloat16: 256, torch.float16: 2048, torch.float32: 2**24}[dtype]
        gathered[:4, 0] = torch.tensor([base, 1, -base, 1], dtype=dtype, device='cuda')
    expected = gathered[0].clone()
    for rank in range(1, ranks):
        expected.add_(gathered[rank])
    out = torch.empty_like(expected)
    rank_ordered_sum(gathered, out)
    assert torch.equal(out, expected)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
def test_rank_ordered_sum_graph_mutable_inputs(dtype):
    from lmdeploy.pytorch.kernels.cuda.ordered_sum import rank_ordered_sum
    gathered = torch.randn(4, 1025, device='cuda', dtype=dtype)
    out = torch.empty_like(gathered[0])
    rank_ordered_sum(gathered, out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rank_ordered_sum(gathered, out)
    for _ in range(4):
        gathered.normal_()
        expected = gathered[0].clone()
        for rank in range(1, 4):
            expected.add_(gathered[rank])
        graph.replay()
        assert torch.equal(out, expected)
    graph.reset()


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
def test_rank_ordered_sum_rounding_negative_control(dtype):
    from lmdeploy.pytorch.kernels.cuda.ordered_sum import rank_ordered_sum
    base = {torch.bfloat16: 256, torch.float16: 2048, torch.float32: 2**24}[dtype]
    gathered = torch.tensor([base, 1, -base, 1], device='cuda', dtype=dtype).reshape(4, 1)
    expected = gathered[0].clone()
    for rank in range(1, 4):
        expected.add_(gathered[rank])
    assert expected.item() == 1
    # A final-only cast is not our contract, even if all operands are finite.
    assert gathered.double().sum().to(dtype).item() == 2
    out = torch.empty_like(expected)
    rank_ordered_sum(gathered, out)
    assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('ranks', [4, 8])
@pytest.mark.parametrize('size', [0, 1, 33, 1025, 4096])
def test_peer_sum_exact(dtype, ranks, size):
    from lmdeploy.pytorch.kernels.cuda.ordered_sum import rank_ordered_peer_sum
    values = torch.randn(ranks, size, device='cuda', dtype=dtype)
    if size:
        base = {torch.bfloat16: 256, torch.float16: 2048, torch.float32: 2**24}[dtype]
        values[:, 0] = torch.tensor(([base, 1, -base, 1] * 2)[:ranks], device='cuda', dtype=dtype)
    out = torch.empty_like(values[0])
    rank_ordered_peer_sum(tuple(values.unbind()), out)
    expected = values[0].clone()
    for rank in range(1, ranks):
        expected.add_(values[rank])
    assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('size', [0, 1, 33, 262143, 262144, 1572864])
def test_sharded_peer_sum_exact(dtype, size):
    from lmdeploy.pytorch.kernels.cuda.ordered_sum import copy_peer_shards, rank_ordered_peer_shard
    torch.manual_seed(817)
    values = torch.randn(8, size, device='cuda', dtype=dtype)
    if size:
        base = {torch.bfloat16: 256, torch.float16: 2048, torch.float32: 2**24}[dtype]
        values[:, 0] = torch.tensor([base, 1, -base, 1] * 2, device='cuda', dtype=dtype)
    shard_size = ((size + 1023) // 1024) * 128
    shards = [torch.empty(shard_size, device='cuda', dtype=dtype) for _ in range(8)]
    peers = tuple(values.unbind())
    for rank in range(8):
        assert rank_ordered_peer_shard(peers, shards[rank], rank, size) == shard_size
    out = torch.empty(size, device='cuda', dtype=dtype)
    copy_peer_shards(shards, out, shard_size)
    expected = values[0].clone()
    for rank in range(1, 8):
        expected.add_(values[rank])
    assert torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
