# Copyright (c) OpenMMLab. All rights reserved.
"""Transport lifecycle checks for full weight coverage on the first update."""
import pickle
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pybase64
import pytest
import torch

from lmdeploy.messages import KVTransferConfig
from lmdeploy.pytorch.engine.model_agent import agent as agent_module
from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
from lmdeploy.pytorch.weight_loader import model_weight_loader
from lmdeploy.serve.openai.protocol import (
    UpdateParamsRequest,
    UpdateWeightsFromDistributedRequest,
    UpdateWeightsFromIPCRequest,
)
from lmdeploy.utils import FlattenedTensorBucket


class _CoverageModel(torch.nn.Module):
    """Opts in with two ordinary parameters loaded through the standard
    loader."""

    def __init__(self):
        super().__init__()
        self.first = torch.nn.Parameter(torch.zeros(2))
        self.second = torch.nn.Parameter(torch.zeros(2))

    def weight_coverage_exclusions(self):
        return ()

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        for name, loaded_weight in weights:
            model_weight_loader.load_weight(params[name], loaded_weight)


def _tensor(value):
    return torch.full((2,), float(value))


def _make_agent(monkeypatch, *, need_full_load=True, store=False, world_size=1):
    model = _CoverageModel()
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank = 0
    transfer = None
    if store:
        transfer = KVTransferConfig(
            kv_connector='MooncakeStoreConnector',
            kv_role='kv_both',
            kv_connector_extra_config={'rl_weight_versioning': True, 'weight_version': 'old'},
        )
    agent.cache_config = SimpleNamespace(kv_transfer_config=transfer)
    agent.kv_connector = None
    agent.patched_model = SimpleNamespace(get_model=lambda: model)
    agent.spec_agent = SimpleNamespace(get_model=lambda: None,
                                       split_updated_weights=lambda weights: (weights, []))
    agent.dist_config = SimpleNamespace(world_size=world_size)
    agent.dist_ctx = SimpleNamespace(rank=0, tp_group=SimpleNamespace(rank=0), cpu_group=object())
    agent.state = SimpleNamespace(is_sleeping=True)
    agent.memdecode_agent = None
    agent.all_context = nullcontext
    agent.reset_graph_runner = Mock()
    agent._model_update_group = {'group': object(), 'other': object()}
    agent._pending_weight_group = None
    agent._rl_store_needs_commit = False
    agent._update_params_ipc_event = None
    agent._update_params_ipc_tensor = None
    agent._checkpoint_engine_zmq_ctx = object()
    agent._weights_need_full_load = need_full_load
    monkeypatch.setattr(agent_module.torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(agent_module.torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(agent_module.torch.cuda, 'current_device', lambda: 'cpu')
    monkeypatch.setattr(agent_module, 'process_weights_after_loading', Mock())
    return agent, model


def _send_params(agent, weights, finished, version=None):
    named = list(weights.items())
    bucket = FlattenedTensorBucket(named_tensors=named) if named else None
    agent._update_params_ipc_tensor = bucket.get_flattened_tensor() if bucket else None
    payload = {'metadata': bucket.metadata if bucket else []}
    request = UpdateParamsRequest(
        serialized_named_tensors=pybase64.b64encode(pickle.dumps(payload)).decode(),
        load_format='flattened_bucket',
        finished=finished,
        weight_version=version,
    )
    agent.update_params(request)


def _send_distributed(agent, monkeypatch, group_name, weights, finished, version=None):
    named = list(weights.items())
    payload = torch.cat([tensor.flatten() for _, tensor in named]) if named else None

    def broadcast(tensor, src, group):
        assert src == 0
        if payload is not None:
            tensor.copy_(payload)

    monkeypatch.setattr(agent_module.dist, 'broadcast', broadcast)
    request = UpdateWeightsFromDistributedRequest(
        names=[name for name, _ in named],
        dtypes=['float32'] * len(named),
        shapes=[list(tensor.shape) for _, tensor in named],
        group_name=group_name,
        load_format='flattened_bucket',
        finished=finished,
        weight_version=version,
    )
    return agent.update_weights_from_distributed(request)


class _Transport:

    def __init__(self, agent, monkeypatch, kind, group_name='group'):
        self.agent = agent
        self.monkeypatch = monkeypatch
        self.kind = kind
        self.group_name = group_name

    def send(self, weights, *, finished=False, version=None):
        try:
            if self.kind == 'update_params':
                _send_params(self.agent, weights, finished, version)
                return True, ''
            return _send_distributed(self.agent, self.monkeypatch, self.group_name, weights, finished, version)
        except Exception as exc:  # update_params raises instead of returning a status
            return False, str(exc)


def _send_ipc(agent, monkeypatch, weights, version=None, uuid='device', transfers=None):
    named = list(weights.items())

    def update_weights_from_ipc(_ctx, _handle, device_id, *, run, post_hook):
        if transfers is not None:
            transfers.append(device_id)
        run(named)
        if post_hook is not None:
            post_hook()

    monkeypatch.setattr(agent_module.importlib, 'import_module',
                        lambda name: SimpleNamespace(update_weights_from_ipc=update_weights_from_ipc))
    monkeypatch.setattr(agent_module.torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(agent_module.torch.cuda, 'get_device_properties',
                        lambda _device: SimpleNamespace(uuid=uuid))
    request = UpdateWeightsFromIPCRequest(zmq_handles={'GPU-device': 'ipc://weights'}, weight_version=version)
    return agent.update_weights_from_ipc(request)


class _Peer:
    """Fill the other rank's share of the collectives of a two-rank refresh.

    The error agreements (before the IPC transfer and before finalization)
    take the next of `errors`; the version vote gets `vote_error` or the last
    error.
    """

    def __init__(self, errors=(None, ), vote_error=None, index=0):
        self.errors = list(errors)
        self.vote_error = self.errors[-1] if vote_error is None else vote_error
        self.index = index
        self.calls = []

    def all_gather_object(self, out, local, group):
        self.calls.append(local)
        shares = [None, None]
        shares[self.index] = local
        if isinstance(local, tuple):
            shares[1 - self.index] = (local[0], self.vote_error)
        else:
            shares[1 - self.index] = self.errors.pop(0) if self.errors else None
        out[:] = shares


def test_level2_rebuild_requires_new_full_load(monkeypatch):
    agent, _ = _make_agent(monkeypatch, need_full_load=False)
    agent.misc_config = SimpleNamespace(empty_init=False)
    agent.adapters = None
    agent.spec_agent.cache_config = None
    agent.spec_agent.build_model = Mock()
    agent.build_model_ctx = None
    agent._cache_plan_block_nbytes = (1, 0)
    agent.build_cache_plans = lambda *_: (1, 0)
    agent.build_graph_runner = Mock()
    model = _CoverageModel()

    def build():
        agent.patched_model = SimpleNamespace(get_model=lambda: model)

    agent._build_model = build
    transport = _Transport(agent, monkeypatch, 'update_params')
    assert transport.send({'first': _tensor(1)}, finished=True)[0]
    agent._rebuild_models_after_level2_sleep()
    assert not agent.misc_config.empty_init
    ok, message = transport.send({'second': _tensor(2)}, finished=True)
    assert not ok and 'main.first' in message
    assert transport.send({'first': _tensor(1), 'second': _tensor(2)}, finished=True)[0]


@pytest.mark.parametrize('kind', ['update_params', 'distributed'])
def test_unfinished_loader_error_discards_all_previous_buckets(monkeypatch, kind):
    agent, _ = _make_agent(monkeypatch)
    transport = _Transport(agent, monkeypatch, kind)
    assert transport.send({'first': _tensor(1)})[0]
    ok, message = transport.send({'invalid': _tensor(2)})
    assert not ok and 'invalid' in message
    ok, message = transport.send({'second': _tensor(3)}, finished=True)
    assert not ok and 'main.first' in message


def test_destroyed_group_cannot_contribute_to_recreated_group(monkeypatch):
    agent, _ = _make_agent(monkeypatch)
    transport = _Transport(agent, monkeypatch, 'distributed')
    assert transport.send({'first': _tensor(1)})[0]
    monkeypatch.setattr(agent_module.dist, 'destroy_process_group', Mock())
    assert agent.destroy_weights_update_group(SimpleNamespace(group_name='group'))[0]
    agent._model_update_group['group'] = object()
    ok, message = transport.send({'second': _tensor(2)}, finished=True)
    assert not ok and 'main.first' in message


@pytest.mark.parametrize('kind', ['update_params', 'distributed'])
def test_first_update_requires_complete_coverage_then_allows_partial(monkeypatch, kind):
    agent, model = _make_agent(monkeypatch)
    transport = _Transport(agent, monkeypatch, kind)
    ok, message = transport.send({'first': _tensor(1)}, finished=False)
    assert ok, message
    assert agent._weights_need_full_load
    ok, message = transport.send({'second': _tensor(2)}, finished=True)
    assert ok, message
    assert not agent._weights_need_full_load
    agent.reset_graph_runner.assert_called_once()
    torch.testing.assert_close(model.first, _tensor(1))
    torch.testing.assert_close(model.second, _tensor(2))
    ok, message = transport.send({'first': _tensor(3)}, finished=True)
    assert ok, message
    assert not agent._weights_need_full_load
    torch.testing.assert_close(model.first, _tensor(3))
    torch.testing.assert_close(model.second, _tensor(2))


@pytest.mark.parametrize('kind', ['update_params', 'distributed'])
def test_failed_attempt_does_not_credit_next_attempt(monkeypatch, kind):
    agent, _ = _make_agent(monkeypatch)
    transport = _Transport(agent, monkeypatch, kind)
    ok, message = transport.send({'first': _tensor(1)}, finished=False)
    assert ok, message
    ok, message = transport.send({}, finished=True)
    assert not ok and 'unwritten' in message
    ok, message = transport.send({'second': _tensor(2)}, finished=False)
    assert ok, message
    ok, message = transport.send({}, finished=True)
    assert not ok and 'unwritten' in message
    assert agent._weights_need_full_load
    assert transport.send({'first': _tensor(1)})[0]
    assert transport.send({'second': _tensor(2)})[0]
    ok, message = transport.send({}, finished=True)
    assert ok, message
    assert not agent._weights_need_full_load


def test_distributed_coverage_is_not_shared_across_groups(monkeypatch):
    agent, _ = _make_agent(monkeypatch)
    first = _Transport(agent, monkeypatch, 'distributed', 'group')
    other = _Transport(agent, monkeypatch, 'distributed', 'other')
    ok, message = first.send({'first': _tensor(1)}, finished=False)
    assert ok, message
    ok, message = other.send({'second': _tensor(2)}, finished=True)
    assert not ok and 'unwritten' in message
    assert agent._weights_need_full_load


@pytest.mark.parametrize('first_kind,finish_kind', [
    ('update_params', 'distributed'),
    ('distributed', 'update_params'),
])
def test_coverage_is_not_shared_across_transports(monkeypatch, first_kind, finish_kind):
    agent, _ = _make_agent(monkeypatch)
    first = _Transport(agent, monkeypatch, first_kind)
    finish = _Transport(agent, monkeypatch, finish_kind)
    ok, message = first.send({'first': _tensor(1)}, finished=False)
    assert ok, message
    ok, message = finish.send({'second': _tensor(2)}, finished=True)
    assert not ok and 'unwritten' in message
    assert agent._weights_need_full_load


@pytest.mark.parametrize('kind', ['update_params', 'distributed'])
def test_version_vote_failure_keeps_full_load_mode(monkeypatch, kind):
    agent, _ = _make_agent(monkeypatch, store=True, world_size=2)
    transport = _Transport(agent, monkeypatch, kind)

    def replace_parameter(target):
        target.first = torch.nn.Parameter(target.first.clone())

    monkeypatch.setattr(agent_module, 'process_weights_after_loading', replace_parameter)
    peer = _Peer(vote_error='RuntimeError: injected vote failure')
    monkeypatch.setattr(agent_module.dist, 'all_gather_object', peer.all_gather_object)
    weights = {'first': _tensor(1), 'second': _tensor(2)}
    ok, message = transport.send(weights, finished=True, version='new')
    assert not ok and 'injected vote failure' in message
    assert peer.calls == [None, ('new', None)]
    assert agent._weights_need_full_load
    assert not agent.can_reuse_weight_version('new')
    monkeypatch.setattr(agent_module.dist, 'all_gather_object', lambda votes, vote, group: None)
    ok, message = transport.send({'first': _tensor(1)}, finished=True, version='new')
    assert not ok and 'main.second' in message
    ok, message = transport.send(weights, finished=True, version='new')
    assert ok, message
    assert not agent._weights_need_full_load
    assert agent.can_reuse_weight_version('new')


def test_update_weights_from_ipc_requires_full_first_update(monkeypatch):
    agent, _ = _make_agent(monkeypatch)
    _send_params(agent, {'second': _tensor(2)}, finished=False)
    ok, message = _send_ipc(agent, monkeypatch, {'first': _tensor(1)})
    assert not ok and 'main.second' in message
    assert agent._weights_need_full_load
    ok, message = _send_ipc(agent, monkeypatch, {'first': _tensor(1), 'second': _tensor(2)})
    assert ok, message
    assert not agent._weights_need_full_load
    ok, message = _send_ipc(agent, monkeypatch, {'second': _tensor(3)})
    assert ok, message


def test_ipc_version_vote_failure_keeps_full_load_mode(monkeypatch):
    agent, _ = _make_agent(monkeypatch, store=True, world_size=2)
    peer = _Peer(vote_error='RuntimeError: injected vote failure')
    monkeypatch.setattr(agent_module.dist, 'all_gather_object', peer.all_gather_object)
    ok, message = _send_ipc(agent, monkeypatch, {'first': _tensor(1), 'second': _tensor(2)}, version='new')
    assert not ok and 'injected vote failure' in message
    assert peer.calls == [None, None, ('new', None)]
    assert agent._weights_need_full_load


def _send_versioned(kind, agent, monkeypatch, weights):
    if kind == 'ipc':
        return _send_ipc(agent, monkeypatch, weights, version='new')
    return _Transport(agent, monkeypatch, kind).send(weights, finished=True, version='new')


@pytest.mark.parametrize('kind', ['update_params', 'distributed', 'ipc'])
@pytest.mark.parametrize('peer_error', [
    "update left 1 parameters unwritten: ['main.second']",
    'ValueError: malformed per-rank IPC',
])
def test_peer_failure_stops_this_rank_before_finalization(monkeypatch, kind, peer_error):
    agent, _ = _make_agent(monkeypatch, store=True, world_size=2)
    peer = _Peer(errors=[None, peer_error] if kind == 'ipc' else [peer_error])
    monkeypatch.setattr(agent_module.dist, 'all_gather_object', peer.all_gather_object)
    ok, message = _send_versioned(kind, agent, monkeypatch, {'first': _tensor(1), 'second': _tensor(2)})
    assert not ok and 'rank 1' in message and peer_error in message
    start = [None] if kind == 'ipc' else []
    assert peer.calls == start + [None, ('new', 'RuntimeError: Weight update failed on rank 1: ' + peer_error)]
    agent_module.process_weights_after_loading.assert_not_called()
    agent.reset_graph_runner.assert_not_called()
    assert agent._weights_need_full_load


@pytest.mark.parametrize('kind', ['update_params', 'distributed', 'ipc'])
def test_own_coverage_failure_is_agreed_before_the_vote(monkeypatch, kind):
    agent, _ = _make_agent(monkeypatch, store=True, world_size=2)
    agent.rank = agent.dist_ctx.rank = 1
    peer = _Peer(index=1)
    monkeypatch.setattr(agent_module.dist, 'all_gather_object', peer.all_gather_object)
    ok, message = _send_versioned(kind, agent, monkeypatch, {'first': _tensor(1)})
    assert not ok and 'rank 1' in message and 'unwritten' in message
    own = "update left 1 parameters unwritten: ['main.second']"
    start = [None] if kind == 'ipc' else []
    assert peer.calls == start + [own, ('new', 'RuntimeError: ' + own)]
    agent_module.process_weights_after_loading.assert_not_called()
    agent.reset_graph_runner.assert_not_called()
    assert agent._weights_need_full_load


def test_peer_failure_stops_this_rank_without_store_versioning(monkeypatch):
    agent, _ = _make_agent(monkeypatch, world_size=2)
    peer = _Peer(errors=[None, "update left 1 parameters unwritten: ['main.second']"])
    monkeypatch.setattr(agent_module.dist, 'all_gather_object', peer.all_gather_object)
    ok, message = _send_ipc(agent, monkeypatch, {'first': _tensor(1), 'second': _tensor(2)})
    assert not ok and 'rank 1' in message and 'unwritten' in message
    assert peer.calls == [None, None]
    agent_module.process_weights_after_loading.assert_not_called()
    assert agent._weights_need_full_load


def test_two_rank_ipc_refresh_with_one_incomplete_rank_fails_together(tmp_path):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_gloo_available():
        pytest.skip('requires Gloo')
    mp.spawn(_exercise_ipc_peer_coverage_failure, args=((tmp_path / 'gloo').as_uri(), ), nprocs=2)


def _exercise_ipc_peer_coverage_failure(rank, rendezvous):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group('gloo',
                            init_method=rendezvous,
                            world_size=2,
                            rank=rank,
                            timeout=timedelta(seconds=30))
    try:
        with pytest.MonkeyPatch.context() as patch:
            agent, _ = _make_agent(patch, store=True, world_size=2)
            agent.rank = rank
            agent.dist_ctx.rank = rank
            agent.dist_ctx.cpu_group = dist.group.WORLD
            weights = {'first': _tensor(1)} if rank == 1 else {'first': _tensor(1), 'second': _tensor(2)}
            ok, message = _send_ipc(agent, patch, weights, version='new')
            assert not ok and 'rank 1' in message and 'unwritten' in message
            agent_module.process_weights_after_loading.assert_not_called()
            agent.reset_graph_runner.assert_not_called()
            assert agent._weights_need_full_load
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('store', [False, True])
def test_two_rank_ipc_refresh_with_one_unmatched_device_never_starts(tmp_path, store):
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_gloo_available():
        pytest.skip('requires Gloo')
    mp.spawn(_exercise_ipc_unmatched_device, args=((tmp_path / 'gloo').as_uri(), store), nprocs=2)


def _exercise_ipc_unmatched_device(rank, rendezvous, store):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group('gloo',
                            init_method=rendezvous,
                            world_size=2,
                            rank=rank,
                            timeout=timedelta(seconds=30))
    try:
        with pytest.MonkeyPatch.context() as patch:
            agent, _ = _make_agent(patch, store=store, world_size=2)
            agent.rank = rank
            agent.dist_ctx.rank = rank
            agent.dist_ctx.cpu_group = dist.group.WORLD
            transfers = []
            ok, message = _send_ipc(agent,
                                    patch, {'first': _tensor(1), 'second': _tensor(2)},
                                    version='new' if store else None,
                                    uuid='device' if rank == 0 else 'unmatched',
                                    transfers=transfers)
            assert not ok and 'GPU-unmatched' in message
            if rank == 0:
                assert 'rank 1' in message
            assert transfers == []
            agent_module.process_weights_after_loading.assert_not_called()
            agent.reset_graph_runner.assert_not_called()
            assert agent._weights_need_full_load
    finally:
        dist.destroy_process_group()


def test_incomplete_ipc_acknowledges_release_before_failing(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import zmq

    worker = pytest.importorskip('checkpoint_engine.worker')
    agent, _ = _make_agent(monkeypatch)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _: SimpleNamespace(uuid='test'))
    monkeypatch.setattr(worker, '_rebuild_ipc', lambda *_: torch.zeros(8, dtype=torch.uint8))
    monkeypatch.setattr(worker, 'DeviceManager', lambda: SimpleNamespace(device_module=Mock()))
    endpoint = 'inproc://ce-incomplete-weight-coverage'
    with zmq.Context() as ctx, ctx.socket(zmq.REQ) as ps, ThreadPoolExecutor(max_workers=1) as pool:
        ctx.setsockopt(zmq.RCVTIMEO, 5000)
        ps.setsockopt(zmq.RCVTIMEO, 5000)
        ps.bind(endpoint)
        agent._checkpoint_engine_zmq_ctx = ctx
        request = UpdateWeightsFromIPCRequest(zmq_handles={'GPU-test': endpoint})
        result = pool.submit(agent.update_weights_from_ipc, request)
        first = dict(name='first', dtype=torch.float32, offset=0, shape=[2])
        for payload in ((), [first], None, None):
            ps.send_pyobj(payload)
            assert ps.recv() == b''
        ok, message = result.result(timeout=5)
    assert not ok and 'main.second' in message
    assert agent._weights_need_full_load
    agent_module.process_weights_after_loading.assert_not_called()
