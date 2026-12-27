# Copyright (c) OpenMMLab. All rights reserved.
import importlib
import signal
import socket
from unittest.mock import Mock, call, patch

import pytest

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.serve.openai.launch_server import is_port_available, terminate_processes


def test_group_signal_waits_for_frontend_shutdown(monkeypatch):
    killpg = Mock()
    monkeypatch.setattr('os.killpg', killpg)
    process = Mock(pid=123)
    process.is_alive.side_effect = [True, False]
    process.join.side_effect = lambda **kwargs: killpg.assert_not_called()
    terminate_processes([process])
    process.terminate.assert_called_once_with()
    process.join.assert_called_once_with(timeout=15)
    killpg.assert_called_once_with(123, signal.SIGTERM)


def test_stalled_frontend_still_kills_process_group(monkeypatch):
    killpg = Mock()
    monkeypatch.setattr('os.killpg', killpg)
    process = Mock(pid=123)
    process.is_alive.return_value = True
    terminate_processes([process])
    killpg.assert_called_once_with(123, signal.SIGKILL)


def test_dead_frontend_still_terminates_orphaned_group(monkeypatch):
    killpg = Mock()
    monkeypatch.setattr('os.killpg', killpg)
    process = Mock(pid=123)
    process.is_alive.return_value = False
    terminate_processes([process])
    process.terminate.assert_not_called()
    killpg.assert_called_once_with(123, signal.SIGTERM)


def test_dp_launch_respects_visible_gpu_subset(monkeypatch):
    import importlib
    module = importlib.import_module('lmdeploy.serve.openai.launch_server')
    process = Mock(return_value=Mock(exitcode=0))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '4,5,6,7')
    monkeypatch.setattr(module.mp, 'Process', process)
    monkeypatch.setattr(module.mp, 'set_start_method', Mock())
    monkeypatch.setattr(module.signal, 'signal', Mock())
    monkeypatch.setattr(module, 'get_host_ip', lambda: '127.0.0.1')
    monkeypatch.setattr(module, 'is_port_available', lambda *_: True)
    module.launch_server(1, 0, 'model', PytorchEngineConfig(dp=4, tp=1, ep=4), server_port=19500)
    assert [call.kwargs['args'][0] for call in process.call_args_list] == [['4'], ['5'], ['6'], ['7']]


@pytest.fixture
def launcher(monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    module = importlib.import_module('lmdeploy.serve.openai.launch_server')
    # Port planning uses mocked workers, independent of the runner's GPU allocation.
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.setattr(module.mp, 'set_start_method', Mock())
    monkeypatch.setattr(module.signal, 'signal', Mock())
    monkeypatch.setattr(module, 'get_host_ip', lambda: '127.0.0.2')
    monkeypatch.setattr(module, 'is_port_available', Mock(return_value=True))
    process = Mock(return_value=Mock(exitcode=0))
    monkeypatch.setattr(module.mp, 'Process', process)
    return module


@pytest.mark.parametrize('devices', ['5,2,7,3', 'GPU-a,GPU-b,GPU-c,GPU-d'])
def test_dp_children_keep_parent_device_order(launcher, monkeypatch, devices):
    import os

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', devices)
    launcher.launch_server(1, 0, '/unused', PytorchEngineConfig(tp=4, dp=2))
    calls = launcher.mp.Process.call_args_list
    assert len(calls) == 2
    monkeypatch.setattr(launcher.os, 'setpgrp', Mock())
    observed = []
    monkeypatch.setattr(launcher, 'serve', lambda *args, **kwargs: observed.append(os.environ['CUDA_VISIBLE_DEVICES']))
    for child in calls:
        with patch.dict(os.environ):
            child.kwargs['target'](*child.kwargs['args'], **child.kwargs['kwargs'])
    ids = devices.split(',')
    assert observed == [','.join(ids[:2]), ','.join(ids[2:])]


@pytest.mark.parametrize('size', [4, 8])
def test_megamoe_rejects_multiple_nodes_before_spawn(launcher, size):
    config = PytorchEngineConfig(dp=size, ep=size, tp=1, moe_backend='deepgemm_mega_moe')
    with pytest.raises(ValueError, match='single node'):
        launcher.launch_server(2, 0, '/unused', config)
    launcher.mp.Process.assert_not_called()


@pytest.mark.parametrize('devices', [None, '6,5,4,3,2,1,0,7,9', ','.join(f'GPU-{i}' for i in reversed(range(8)))])
@pytest.mark.parametrize('backend', ['default', 'deepgemm_mega_moe'])
@pytest.mark.parametrize('size', [4, 8])
def test_dp_frontends_get_final_ids_and_requested_cuda_peers(launcher, monkeypatch, devices, backend, size):
    import os

    from lmdeploy.pytorch.envs import CUDA_PEER_DEVICES_ENV

    monkeypatch.delenv(CUDA_PEER_DEVICES_ENV, raising=False)
    if devices is not None:
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', devices)
    config = PytorchEngineConfig(dp=size, tp=1, ep=size, moe_backend=backend)
    launcher.launch_server(1, 0, '/unused', config, server_port=9200)
    ids = devices.split(',')[:size] if devices is not None else list(map(str, range(size)))
    expected_peers = ','.join(ids) if backend == 'deepgemm_mega_moe' else None
    observed = []

    def serve(*args, **kwargs):
        assert 'peer_devices' not in kwargs
        observed.append((os.environ['CUDA_VISIBLE_DEVICES'], os.getenv(CUDA_PEER_DEVICES_ENV)))

    monkeypatch.setattr(launcher.os, 'setpgrp', Mock())
    monkeypatch.setattr(launcher, 'serve', serve)
    for child in launcher.mp.Process.call_args_list:
        # A real child has its own environment. Keep its GPU masks out of the parent and sibling ranks.
        with patch.dict(os.environ):
            child.kwargs['target'](*child.kwargs['args'], **child.kwargs['kwargs'])
    assert observed == [(device, expected_peers) for device in ids]


@pytest.mark.parametrize('devices', ['', '-1', '5,2', '5,2,-1,7,3'])
def test_dp_rejects_insufficient_visible_gpus_before_spawn(launcher, monkeypatch, devices):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', devices)
    with pytest.raises(ValueError, match='require 4 local GPUs'):
        launcher.launch_server(1, 0, '/unused', PytorchEngineConfig(tp=4, dp=2))
    launcher.mp.Process.assert_not_called()


@pytest.mark.parametrize('cuda_devices', ['', '-1'])
def test_ascend_dp_children_preserve_device_visibility(launcher, monkeypatch, cuda_devices):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', cuda_devices)
    monkeypatch.setenv('ASCEND_RT_VISIBLE_DEVICES', '3,1,2,0')
    monkeypatch.setattr(launcher.os, 'setpgrp', Mock())
    monkeypatch.setattr(launcher, 'serve', Mock())
    launcher.launch_server(1, 0, '/unused', PytorchEngineConfig(device_type='ascend', tp=4, dp=2))
    children = launcher.mp.Process.call_args_list
    assert len(children) == 2
    for child in children:
        child.kwargs['target'](*child.kwargs['args'], **child.kwargs['kwargs'])
        assert launcher.os.environ['CUDA_VISIBLE_DEVICES'] == cuda_devices
        assert launcher.os.environ['ASCEND_RT_VISIBLE_DEVICES'] == '3,1,2,0'


@pytest.mark.parametrize('monitoring_port', [None, 9300])
def test_monitoring_ports_follow_local_dp_ranks(launcher, monitoring_port):
    launcher.launch_server(2, 1, '/unused', PytorchEngineConfig(dp=8, ep=8), server_port=9200,
                           monitoring_port=monitoring_port)
    calls = launcher.mp.Process.call_args_list
    assert len(calls) == 4
    for rank, process_call in enumerate(calls):
        kwargs = process_call.kwargs['kwargs']
        assert kwargs['server_port'] == 9200 + rank
        assert kwargs['backend_config'].dp_rank == 4 + rank
        if monitoring_port is None:
            assert 'monitoring_port' not in kwargs
        else:
            assert kwargs['monitoring_port'] == 9300 + rank


@pytest.mark.parametrize('settings,workers_per_replica', [
    (dict(tp=8, mlp_tp_size=4), 2),
    (dict(tp=8, moe_tp_size=4), 4),
    (dict(tp=4, ep=8, mlp_tp_size=1), 4),
    (dict(tp=4), 2),
])
def test_pytorch_dp_launch_uses_attention_group_width(launcher, settings, workers_per_replica):
    config = PytorchEngineConfig(dp=2, **settings)
    launcher.launch_server(1, 0, '/unused', config, server_port=9200)
    calls = launcher.mp.Process.call_args_list
    assert len(calls) == 2
    for rank, process_call in enumerate(calls):
        assert process_call.kwargs['kwargs']['backend_config'].dp_rank == rank
        first = rank * workers_per_replica
        assert process_call.kwargs['args'][0] == list(range(first, first + workers_per_replica))


def test_pytorch_dp_launch_rejects_inconsistent_topology_before_spawn(launcher):
    config = PytorchEngineConfig(tp=8, dp=2, ep=8, attn_tp_size=2)
    with pytest.raises(ValueError, match='attn_tp_size'):
        launcher.launch_server(1, 0, '/unused', config)
    launcher.mp.Process.assert_not_called()


@pytest.mark.parametrize('nodes,rank', [(3, 0), (2, 2), (0, 0)])
def test_pytorch_dp_launch_rejects_incomplete_node_layout(launcher, nodes, rank):
    with pytest.raises(ValueError, match='nodes|node_rank'):
        launcher.launch_server(nodes, rank, '/unused', PytorchEngineConfig(dp=2, tp=8))
    launcher.mp.Process.assert_not_called()


@pytest.mark.parametrize('port', [0, -1, 65535, 9200, 9207, 9193])
def test_invalid_monitoring_port_range_fails_before_spawning(launcher, port):
    with pytest.raises(ValueError, match='[Mm]onitoring'):
        launcher.launch_server(1, 0, '/unused', PytorchEngineConfig(dp=8, ep=8),
                               server_port=9200, monitoring_port=port)
    launcher.mp.Process.assert_not_called()


def test_occupied_monitoring_port_fails_before_spawning(launcher):
    launcher.is_port_available.side_effect = lambda port, host: port != 9303
    with pytest.raises(ValueError, match='Monitoring port 9303 is not available'):
        launcher.launch_server(1, 0, '/unused', PytorchEngineConfig(dp=8, ep=8),
                               server_port=9200, monitoring_port=9300)
    launcher.mp.Process.assert_not_called()
    launcher.is_port_available.assert_any_call(9303, '127.0.0.2')


def test_port_availability_uses_the_child_bind_address():
    for host in ('127.0.0.1', '127.0.0.2'):
        with socket.create_server((host, 0)) as occupied:
            port = occupied.getsockname()[1]
            assert not is_port_available(port, host)
            other_host = '127.0.0.2' if host == '127.0.0.1' else '127.0.0.1'
            assert is_port_available(port, other_host)


def test_automatic_api_ports_skip_monitoring_ports(launcher, monkeypatch):
    monkeypatch.setattr(launcher.random, 'randint', lambda *_: 100)
    launcher.launch_server(1, 0, '/unused', PytorchEngineConfig(dp=2, ep=2),
                           proxy_url='http://router', monitoring_port=3100)
    calls = launcher.mp.Process.call_args_list
    assert [call.kwargs['kwargs']['server_port'] for call in calls] == [3200, 3300]
    assert [call.kwargs['kwargs']['monitoring_port'] for call in calls] == [3100, 3101]
    launcher.is_port_available.assert_has_calls([call(3200, '127.0.0.2'), call(3300, '127.0.0.2')])
