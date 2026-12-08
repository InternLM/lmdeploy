from types import SimpleNamespace

import pytest
import torch


class Buffer:
    def __init__(self, rank, size, start=0):
        self.rank, self.size, self.start = rank, size, start

    def __getitem__(self, index):
        start, stop, step = index.indices(self.size)
        assert step == 1
        return Buffer(self.rank, stop - start, self.start + start)

    def copy_(self, other):
        return self


@pytest.mark.parametrize('world', [4, 8])
def test_input_and_output_regions_are_disjoint(monkeypatch, world):
    import torch.distributed._symmetric_memory as symm

    from lmdeploy.pytorch.backends.cuda.comm import communicator as mod
    cap = 32 * 1024 * 1024
    size = cap + (cap + cap // 8 if world == 8 else cap // 4)
    handle = SimpleNamespace(get_buffer=lambda rank, shape, dtype: Buffer(rank, shape[0]))
    monkeypatch.setattr(symm, 'rendezvous', lambda raw, group: handle)
    monkeypatch.setattr(mod.dist, 'get_rank', lambda group: 0)
    monkeypatch.setattr(mod.dist, 'get_world_size', lambda group: world)
    ws = mod._RankOrderedPeerWorkspace(None, SimpleNamespace(numel=lambda: size))
    assert ws.input_capacity_bytes == cap
    if world == 8:
        assert ws.multicast_output_offset_bytes == cap + cap // 8
        assert ws.multicast_output.start == (cap + cap // 8) // 4
        assert ws.multicast_output.size == cap // 4
    else:
        assert ws.multicast_output is None
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        for p, s in zip(ws.peers[dtype], ws.shards[dtype]):
            assert p.start == 0 and p.size == cap // dtype.itemsize
            assert s.start == p.size and s.size == cap // world // dtype.itemsize


def test_mc_uses_output_offset_and_fenced_consumer(monkeypatch):
    import torch.distributed._symmetric_memory as symm

    from lmdeploy.pytorch.backends.cuda.comm import communicator as mod
    from lmdeploy.pytorch.kernels.cuda import ordered_sum
    cap = 32 * 1024 * 1024
    calls = []
    handle = SimpleNamespace(
        multicast_ptr=4096,
        get_buffer=lambda rank, shape, dtype: Buffer(rank, shape[0]),
        barrier=lambda **kwargs: calls.append('barrier'),
    )
    monkeypatch.setattr(symm, 'rendezvous', lambda raw, group: handle)
    monkeypatch.setattr(mod.dist, 'get_rank', lambda group: 0)
    monkeypatch.setattr(mod.dist, 'get_world_size', lambda group: 8)
    ws = mod._RankOrderedPeerWorkspace(None, SimpleNamespace(numel=lambda: cap * 17 // 8))
    def multicast(peers, pointer, rank, size):
        assert pointer == handle.multicast_ptr + cap + cap // 8
        assert rank == 0 and size == cap // 4
        assert all(p.start == 0 for p in peers)
        calls.append('MC')
    def consume(source, out):
        assert source.start == (cap + cap // 8) // 4 and source.size == cap // 4
        calls.append('fenced_copy')
    monkeypatch.setattr(ordered_sum, 'rank_ordered_peer_multicast', multicast)
    monkeypatch.setattr(ordered_sum, 'copy_multicast_output', consume)
    x = SimpleNamespace(is_cuda=True, is_contiguous=lambda: True,
                        dtype=torch.float32, nbytes=cap, numel=lambda: cap // 4)
    x.view = lambda *args: x
    assert ws.all_reduce_(x)
    assert calls == ['barrier', 'MC', 'barrier', 'fenced_copy']


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('boundary', ['below', 'at', 'above', 'capacity', 'oversize'])
@pytest.mark.parametrize('rank', [0, 3])
def test_tp4_large_shard_dispatch_capacity_and_barriers(monkeypatch, dtype, boundary, rank):
    import torch.distributed._symmetric_memory as symm

    from lmdeploy.pytorch.backends.cuda.comm import communicator as mod
    from lmdeploy.pytorch.kernels.cuda import ordered_sum
    cap = 32 * 1024 * 1024
    calls = []
    handle = SimpleNamespace(
        get_buffer=lambda r, shape, dt: Buffer(r, shape[0]),
        barrier=lambda **kwargs: calls.append('barrier'))
    monkeypatch.setattr(symm, 'rendezvous', lambda raw, group: handle)
    monkeypatch.setattr(mod.dist, 'get_rank', lambda group: rank)
    monkeypatch.setattr(mod.dist, 'get_world_size', lambda group: 4)
    ws = mod._RankOrderedPeerWorkspace(None, SimpleNamespace(numel=lambda: cap * 5 // 4))
    nbytes = {'below': 1024*1024-dtype.itemsize, 'at': 1024*1024,
              'above': 1024*1024+dtype.itemsize, 'capacity': cap,
              'oversize': cap+dtype.itemsize}[boundary]
    n = nbytes // dtype.itemsize
    x = SimpleNamespace(is_cuda=True, is_contiguous=lambda: True, dtype=dtype,
                        nbytes=nbytes, numel=lambda: n)
    x.view = lambda *args: x

    def full(peers, out):
        assert out is x and len(peers) == 4
        calls.append('full')

    def shard(peers, out, owner, size):
        assert owner == rank and size == n and len(peers) == 4
        assert out.start == cap // dtype.itemsize
        assert out.size == cap // 4 // dtype.itemsize
        shard_size = ((n + 511) // 512) * 128
        assert shard_size * dtype.itemsize <= cap // 4
        calls.append('shard')
        return shard_size

    def copy(shards, out, size):
        assert out is x and len(shards) == 4
        assert all(s.start == cap // dtype.itemsize for s in shards)
        calls.append('copy')

    monkeypatch.setattr(ordered_sum, 'rank_ordered_peer_sum', full)
    monkeypatch.setattr(ordered_sum, 'rank_ordered_peer_shard', shard)
    monkeypatch.setattr(ordered_sum, 'copy_peer_shards', copy)
    if boundary == 'oversize':
        assert not ws.all_reduce_(x) and not calls
    else:
        assert ws.all_reduce_(x)
        assert calls == (['barrier', 'full', 'barrier'] if boundary == 'below'
                         else ['barrier', 'shard', 'barrier', 'copy'])
