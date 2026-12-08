# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch
import triton


def test_old_dispatch_abi_keeps_fallback():
    from lmdeploy.pytorch.kernels.cuda.moe.ep_invariant import _expert_return_config

    class OldBuffer:
        def dispatch(self, x):
            pass

    assert _expert_return_config(OldBuffer) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('n', [0, 1, 17])
@pytest.mark.parametrize('strided', [False, True])
def test_return_metadata(n, strided):
    from lmdeploy.pytorch.kernels.cuda.moe.ep_invariant import _expert_return_metadata_kernel
    k, world, rank = 8, 4, 2
    width = k * (2 if strided else 1)
    storage = torch.full((n, width), -1, dtype=torch.int64, device='cuda')
    ids = storage[:, ::2] if strided else storage
    ids[:] = 1
    ids[:, 3] = -1
    indices_storage = storage.clone()
    indices = indices_storage[:, ::2] if strided else indices_storage
    indices[:] = torch.arange(n * k, device='cuda').view(n, k) * 2 + 5
    src = torch.arange(n, dtype=torch.int32, device='cuda') * 2 + 1
    prefix = torch.tensor([[0] * world, [n // 2] * world, [n] * world, [n] * world],
                          device='cuda', dtype=torch.int32)
    dest = torch.full((2 * n * k + 16,), -1, dtype=torch.int64, device='cuda')
    keys = torch.full(dest.shape, float('nan'), device='cuda')
    if n:
        _expert_return_metadata_kernel[(triton.cdiv(n * k, 256),)](
            indices, ids, src, prefix, dest, keys, n, k, world, rank,
            *indices.stride(), *ids.stride(), 256)
    expected = torch.full_like(dest, -1)
    key_ref = torch.full_like(keys, float('nan'))
    for row in range(n):
        for slot in range(k):
            if slot == 3:
                continue
            index = (row * k + slot) * 2 + 5
            expected[index] = 1 if row < n // 2 else 2
            key_ref[index] = (row * 2 + 1) * k + slot
    assert torch.equal(dest, expected)
    mask = expected >= 0
    assert torch.equal(keys[mask], key_ref[mask])
    assert torch.isnan(keys[~mask]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('n', [0, 1, 17])
def test_return_scatter_padding_and_graph(n):
    from lmdeploy.pytorch.kernels.cuda.moe.ep_invariant import _scatter_expert_returns_kernel
    k, h = 8, 257
    count = n * k
    order = torch.randperm(count, device='cuda')
    keys = torch.cat([order.float(), torch.full((5,), float('nan'), device='cuda')])
    valid = torch.cat([torch.zeros(count, dtype=torch.int64, device='cuda'),
                       torch.full((5,), -1, dtype=torch.int64, device='cuda')])
    values = torch.randn((count + 5, h), dtype=torch.bfloat16, device='cuda')
    values[count:] = float('nan')
    out = torch.zeros((count, h), dtype=torch.bfloat16, device='cuda')

    def run():
        _scatter_expert_returns_kernel[(triton.cdiv(values.numel(), 512),)](
            values, keys, valid, out, values.size(0), h, count, 512)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(3):
        values[:count].normal_()
        graph.replay()
        ref = torch.empty_like(out)
        ref[order] = values[:count]
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('values,weights', [
    ([-0.] * 8, [.125] * 8),
    ([-2.**-133] + [-0.] * 7, [1e-8] + [.125] * 7),
    ([2.**-126] * 8, [.125] * 8),
    ([1e20, -1e20, 1e-5, -1e-5, 3., -3., .125, -.25], [.125] * 8),
    ([torch.finfo(torch.bfloat16).max, -torch.finfo(torch.bfloat16).max] * 4, [.125] * 8),
])
def test_return_fma_finite_corners(values, weights):
    from lmdeploy.pytorch.kernels.cuda.moe.ep_invariant import reduce_expert_slots
    terms = torch.tensor(values, dtype=torch.bfloat16)
    routing = torch.tensor(weights, dtype=torch.float32)
    scaled = routing * 2.5
    expected = torch.tensor(0., dtype=torch.float32)
    for slot in range(8):
        # BF16 x FP32 fits FP64, then one FP32 rounding models the slot FMA.
        expected = (terms[slot].double() * scaled[slot].double() + expected.double()).float()
    actual = reduce_expert_slots(terms.cuda().view(1, 8),
                                 torch.arange(8, device='cuda').view(1, 8),
                                 routing.cuda().view(1, 8), 2.5, torch.bfloat16)
    assert torch.equal(actual.cpu().view(torch.int16).flatten(), expected.bfloat16().view(torch.int16).view(1))


@pytest.mark.parametrize('world,abi,capacity,arity,reverse', [
    (4, True, True, 6, True), (8, True, True, 6, True),
    (2, True, True, 6, False), (16, True, True, 6, False),
    (8, False, True, 6, False), (8, True, False, 6, False),
    (8, True, True, 5, False),
])
@pytest.mark.parametrize('return_owner', ['missing', 'alias', 'dedicated'])
def test_public_return_transport_selection(monkeypatch, world, abi, capacity, arity, reverse, return_owner):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from lmdeploy.pytorch.kernels.cuda.moe import ep_invariant as mod

    states = torch.zeros((2, 8), dtype=torch.bfloat16)
    ids = torch.zeros((2, 8), dtype=torch.int64)
    output = torch.ones_like(states)
    config = SimpleNamespace(get_nvl_buffer_size_hint=lambda hidden, ranks: 1024)
    buffer = SimpleNamespace(group_size=world, num_nvl_bytes=1024 if capacity else 0)
    normal = SimpleNamespace(group_size=world, num_nvl_bytes=4096)
    return_buffer = {'missing': None, 'alias': normal, 'dedicated': buffer}[return_owner]
    dispatcher = SimpleNamespace(buffer_normal=normal, buffer_expert_return=return_buffer, handle=(None,) * arity,
                                 normal_combine_capacity=64, release=Mock(),
                                 combine_normal=Mock(return_value=(states, None)))
    chosen = Mock(return_value=output)
    monkeypatch.setattr(mod, '_expert_return_config', lambda cls: config if abi else None)
    monkeypatch.setattr(mod, '_reverse_expert_terms', chosen)
    monkeypatch.setattr(mod, 'pack_expert_slots', lambda *args: states)
    monkeypatch.setattr(mod, 'reduce_expert_slots', lambda *args: output)
    actual = mod.combine_expert_terms(dispatcher, states, ids, ids, states, ids,
                                      torch.ones((2, 8)), 2.5, torch.bfloat16)
    assert actual is output
    selected = reverse and return_owner == 'dedicated'
    assert chosen.call_count == int(selected)
    if selected:
        assert chosen.call_args.args[0] is buffer and buffer is not normal
    assert dispatcher.combine_normal.call_count == int(not selected)
    dispatcher.release.assert_called_once_with()
