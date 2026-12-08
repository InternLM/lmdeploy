# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize('counts,local,expected', [([0, 17, 2048, 3], 3, 2048), ([2049, 1], 1, 2049)])
def test_dp_global_bound(monkeypatch, counts, local, expected):
    from lmdeploy.pytorch import model_inputs as m
    config = SimpleNamespace(mlp_tp=1, moe_tp=1, attn_tp=1)
    monkeypatch.setattr(m.dist, 'get_dist_manager', lambda: SimpleNamespace(
        current_context=lambda: SimpleNamespace(dist_config=config)))
    meta = m.DPMeta.build(local, counts)
    assert meta.max_num_tokens == expected
    meta.sync_tp_size(4096)
    assert meta.max_num_tokens == 4096
    meta.sync_tp_size(8)
    assert meta.max_num_tokens == 4096
    meta = m.DPMeta(tp_sizes=[1], moe_tp_sizes=[1])
    meta.sync_tp_size(8)
    assert meta.max_num_tokens is None


@pytest.mark.parametrize('maximum,local,want_peer', [(2048, 1, True), (2048, 64, True),
    (2048, 2048, True), (2049, 1, False), (None, 1, False), ('no-manager', 1, False)])
def test_global_not_local_capacity_selects_transport(monkeypatch, maximum, local, want_peer):
    from lmdeploy.pytorch import model_inputs
    from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPBuffer
    from lmdeploy.pytorch.kernels.cuda.moe import ep_invariant as m
    ctx = SimpleNamespace(dp_meta=SimpleNamespace(max_num_tokens=maximum))
    monkeypatch.setattr(
        model_inputs,
        'get_step_ctx_manager',
        lambda: None if maximum == 'no-manager' else SimpleNamespace(current_context=lambda: ctx),
    )
    peer = SimpleNamespace(combine=Mock(return_value='peer'))
    get = Mock(return_value=peer)
    monkeypatch.setattr(DeepEPBuffer, 'get_peer_return', get)
    monkeypatch.setattr(m, '_expert_return_config', lambda _: SimpleNamespace(get_nvl_buffer_size_hint=lambda *a: 1))
    reverse = Mock(return_value='reverse')
    monkeypatch.setattr(m, '_reverse_expert_terms', reverse)
    dispatcher = SimpleNamespace(group=object(), handle=tuple(range(6)), buffer_normal=object(),
        buffer_expert_return=SimpleNamespace(group_size=8, num_nvl_bytes=100), release=Mock())
    states = torch.empty(local, 8, dtype=torch.bfloat16)
    ids = torch.zeros(local, 8, dtype=torch.int64)
    out = m.combine_expert_terms(dispatcher, states, ids, ids, states, ids,
                                 torch.ones(local, 8), 2.5, torch.bfloat16)
    assert out == ('peer' if want_peer else 'reverse')
    assert get.call_count == int(want_peer)
    assert reverse.call_count == int(not want_peer)
    dispatcher.release.assert_called_once()


def test_shared_owner_and_capture_initialization_guard(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.token_dispatcher import DeepEPBuffer as b
    from lmdeploy.pytorch.kernels.cuda.moe.ep_peer_return import PeerExpertReturn
    monkeypatch.setattr(b, '_peer_returns', {})
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    create = Mock(return_value=object())
    monkeypatch.setattr(PeerExpertReturn, 'create', create)
    group = Mock()
    group.size.return_value = 8
    owner = b.get_peer_return(group, 4096, 8)
    assert b.get_peer_return(group, 4096, 8) is owner
    create.assert_called_once()
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    assert b.get_peer_return(group, 2048, 8) is None
    assert b.get_peer_return(group, 4096, 8) is owner
    assert b.get_peer_return(group, 8192, 8) is None
    assert create.call_count == 1


@pytest.mark.parametrize('remote_status', [('other-node', 'other-gpu'), ('same-node', 'local-gpu')])
def test_capability_requires_unanimous_same_node(monkeypatch, remote_status):
    from lmdeploy.pytorch.kernels.cuda.moe import ep_peer_return as m
    monkeypatch.setattr(m.socket, 'gethostname', lambda: 'same-node')
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(uuid='local-gpu'))
    monkeypatch.setattr(m.dist, 'get_rank', lambda _: 0)
    def gather(out, local, group):
        out[:] = [local, remote_status]
    monkeypatch.setattr(m.dist, 'all_gather_object', gather)
    allocate = Mock()
    monkeypatch.setattr(torch, 'empty', allocate)
    assert m.PeerExpertReturn.create(SimpleNamespace(size=lambda: 2), 4096, 8) is None
    allocate.assert_not_called()


def test_any_rank_oom_selects_fallback_before_rendezvous(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda.moe import ep_peer_return as m
    monkeypatch.setattr(m.socket, 'gethostname', lambda: 'node')
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(uuid='local-gpu'))
    monkeypatch.setattr(m.dist, 'get_rank', lambda _: 0)
    monkeypatch.setattr(torch, 'empty', Mock(return_value=object()))
    def gather(out, local, group):
        out[:] = [local, False] if isinstance(local, bool) else [local, ('node', 'other-gpu')]
    monkeypatch.setattr(m.dist, 'all_gather_object', gather)
    rendezvous = Mock()
    monkeypatch.setattr(m, 'reduce_tensor', rendezvous)
    assert m.PeerExpertReturn.create(SimpleNamespace(size=lambda: 2), 4096, 8) is None
    rendezvous.assert_not_called()


def test_export_failure_is_collective_fallback(monkeypatch):
    from unittest.mock import MagicMock

    from lmdeploy.pytorch.kernels.cuda.moe import ep_peer_return as m
    monkeypatch.setattr(m.socket, 'gethostname', lambda: 'node')
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(uuid='local'))
    monkeypatch.setattr(m.dist, 'get_rank', lambda _: 0)
    def gather(out, local, group):
        out[:] = [local, True] if isinstance(local, bool) else [local, ('node', 'remote')]
    monkeypatch.setattr(m.dist, 'all_gather_object', gather)
    monkeypatch.setattr(torch, 'empty', Mock(return_value=MagicMock()))
    monkeypatch.setattr(m, 'reduce_tensor', Mock(side_effect=RuntimeError('allocator has no IPC export')))
    assert m.PeerExpertReturn.create(SimpleNamespace(size=lambda: 2), 4096, 8) is None


def test_close_releases_imports_before_exporter(monkeypatch):
    from lmdeploy.pytorch.kernels.cuda.moe import ep_peer_return as m
    owner = m.PeerExpertReturn()
    owner.arena = SimpleNamespace(device='cuda:0')
    owner.group = object()
    owner.peers = owner.signals = object()
    owner.mapped = [object()]
    owner.storage = object()
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda _: None)
    snapshots = []
    monkeypatch.setattr(m.dist, 'barrier', lambda **_: snapshots.append((owner.mapped, owner.arena)))
    collect = Mock()
    monkeypatch.setattr(torch.cuda, 'ipc_collect', collect)
    owner.close()
    assert snapshots[0][0] is not None and snapshots[1][0] is None
    assert all(arena is not None for _, arena in snapshots)
    assert owner.storage is owner.arena is None
    collect.assert_called_once()



def test_peer_barrier_has_bounded_system_scope_epochs():
    from lmdeploy.pytorch.kernels.cuda.moe.ep_peer_return import _peer_barrier
    source = _peer_barrier.src
    assert '30_000_000_000' in source
    assert 'atom.global.release.sys.cas.b32' in source
    assert 'atom.global.sys.acquire.cas.b32' in source
    assert source.count('@expired trap;') == 2
    assert source.count('setp.ge.u64 expired, elapsed, $3;') == 2
