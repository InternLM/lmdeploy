# Copyright (c) OpenMMLab. All rights reserved.
from contextlib import contextmanager
from unittest.mock import patch

import pytest
import torch


@pytest.mark.parametrize('length', [1, 65, 2048])
def test_ids_launcher_extents(monkeypatch, length):
    from lmdeploy.pytorch.kernels.cuda import replay_checkpoint as mod
    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append((grid, args))
            return launch

    monkeypatch.setattr(mod, '_replay_ids', Kernel())
    cp, offset, dest = [torch.tensor([x], dtype=torch.int64) for x in [3, length, 1]]
    out = mod.replay_output_ids(cp, offset, dest, 13, length)
    assert out.shape == (1, length) and out.dtype == torch.int64 and out.is_contiguous()
    assert calls[0][0] == ((length + 255) // 256,)
    assert calls[0][1][:3] == (cp, offset, dest)
    assert calls[0][1][4:6] == (length, 13)


@pytest.mark.parametrize('transpose', [False, True])
def test_copy_launcher_preserves_physical_strides(monkeypatch, transpose):
    from lmdeploy.pytorch.kernels.cuda import replay_checkpoint as mod
    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append(args)
            return launch

    monkeypatch.setattr(mod, '_copy_final_checkpoint', Kernel())
    pool = torch.empty((7, 2, 2, 8, 8))[:, 1]
    if transpose:
        pool = pool.transpose(-1, -2)
    ids = torch.tensor([1], dtype=torch.int64)
    mod.copy_final_checkpoint(pool, ids, ids, ids, 65)
    assert calls[0][4] == 2 * 8 * 8 and calls[0][5] == 65
    assert calls[0][8:12] == pool.stride()


def test_runtime_query_extents_not_specialized():
    from lmdeploy.pytorch.kernels.cuda.replay_checkpoint import _copy_final_checkpoint, _replay_ids
    assert set(_replay_ids.do_not_specialize) == {'length', 'replay_start'}
    assert set(_copy_final_checkpoint.do_not_specialize) == {'size', 'tile_end'}


def bits(a, b):
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@contextmanager
def old_metadata_and_copy(mod):
    def ids(cp, offset, destination, start, length):
        out = torch.full((1, length), -1, dtype=torch.int64, device=destination.device)
        positions = torch.arange(start + 1, start + length + 1, device=destination.device)
        out = torch.where(positions[None] == offset[:, None], cp[:, None], out)
        out[:, -1] = destination
        return out

    def copy(pool, checkpoint, offset, destination, end):
        from lmdeploy.pytorch.backends.cuda.gated_delta_rule import _state_scatter
        indices = torch.where((offset == end) & (checkpoint != destination), checkpoint, -1)
        values = pool.index_select(0, destination.clamp_min(0))
        _state_scatter(pool.unsqueeze(1), indices, torch.zeros_like(indices), values)

    with patch.object(mod, 'replay_output_ids', ids), patch.object(mod, 'copy_final_checkpoint', copy):
        yield


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('length,prefix', [(1, 0), (32, 0), (63, 0), (64, 0), (65, 0), (128, 0),
                                          (129, 0), (257, 0), (512, 0), (2048, 0), (65, 32), (129, 64)])
def test_full_caller_old_metadata_and_complete_backing(length, prefix):
    from lmdeploy.pytorch.kernels.cuda import indexed_chunk_gated_delta as mod
    torch.manual_seed(619)
    q, k, v, g = [torch.randn((1, length, 16, 128), device='cuda', dtype=torch.bfloat16) * .1 for _ in range(4)]
    beta = torch.randn((1, length, 16), device='cuda', dtype=torch.bfloat16)
    initial = torch.randn((7, 2, 16, 128, 128), device='cuda') * .02
    a, b = initial.clone(), initial.clone()
    source = torch.tensor([1], device='cuda', dtype=torch.int64)
    cp = torch.tensor([3], device='cuda', dtype=torch.int64)
    offset = torch.tensor([length], device='cuda', dtype=torch.int64)
    a_log = torch.zeros(16, device='cuda')
    dt_bias = torch.zeros((16, 128), device='cuda')

    def call(pool, has_cp=True):
        return mod.indexed_kda_recompute(q, k, v, g, beta, pool, source, source,
            query_lengths=(length,), prefix_lengths=(prefix,), A_log=a_log, dt_bias=dt_bias,
            lower_bound=-5., checkpoint_ids=cp if has_cp else None, checkpoint_offsets=offset if has_cp else None)

    for checkpoint, position in [(-1, length), (3, max(1, length // 2)), (3, length), (1, length), (3, length + 1)]:
        cp.fill_(checkpoint)
        offset.fill_(position)
        a.copy_(initial)
        b.copy_(initial)
        with old_metadata_and_copy(mod):
            expected = call(a[:, 1])
        actual = call(b[:, 1])
        bits(expected, actual)
        bits(a, b)
    a.copy_(initial)
    b.copy_(initial)
    with old_metadata_and_copy(mod):
        expected = call(a[:, 1], False)
    bits(expected, call(b[:, 1], False))
    bits(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_checkpoint_graph_live_ids_offsets_values_and_aliases():
    from lmdeploy.pytorch.kernels.cuda import indexed_chunk_gated_delta as mod
    torch.manual_seed(620)
    q, k, v, g = [torch.randn((1, 129, 16, 128), device='cuda', dtype=torch.bfloat16) * .1 for _ in range(4)]
    beta = torch.randn((1, 129, 16), device='cuda', dtype=torch.bfloat16)
    initial = torch.randn((7, 2, 16, 128, 128), device='cuda') * .02
    a, b = initial.clone(), initial.clone()
    source, dest, cp, offset = [torch.tensor([x], device='cuda', dtype=torch.int64) for x in [1, 1, 3, 129]]
    a_log = torch.zeros(16, device='cuda')
    dt_bias = torch.zeros((16, 128), device='cuda')

    def call(pool):
        return mod.indexed_kda_recompute(
            q,
            k,
            v,
            g,
            beta,
            pool,
            source,
            dest,
            query_lengths=(129,),
            prefix_lengths=(0,),
            A_log=a_log,
            dt_bias=dt_bias,
            lower_bound=-5.0,
            checkpoint_ids=cp,
            checkpoint_offsets=offset,
        )

    graphs, outputs = [], []
    for backing, reference in [(a, True), (b, False)]:
        context = (
            old_metadata_and_copy(mod) if reference else patch.object(mod, 'replay_output_ids', mod.replay_output_ids)
        )
        with context:
            call(backing[:, 1])
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                backing.copy_(initial)
                out = call(backing[:, 1])
        graphs.append(graph)
        outputs.append(out)
    for s, d, c, o in [(1, 1, 3, 129), (2, 2, 4, 64), (1, 2, 1, 129), (2, 1, -1, 129), (2, 2, 2, 129)]:
        source.fill_(s)
        dest.fill_(d)
        cp.fill_(c)
        offset.fill_(o)
        for x in [q, k, v, g, beta]:
            x.normal_().mul_(.1)
        initial.normal_().mul_(.02)
        for graph in graphs:
            graph.replay()
        bits(outputs[0], outputs[1])
        bits(a, b)
    for graph in graphs:
        graph.reset()
