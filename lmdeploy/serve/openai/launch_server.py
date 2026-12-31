# Copyright (c) OpenMMLab. All rights reserved.
import copy
import multiprocessing as mp
import os
import random
import signal
import socket
import sys

from lmdeploy.messages import PytorchEngineConfig, TurbomindEngineConfig
from lmdeploy.utils import get_logger

from .api_server import serve

logger = get_logger('lmdeploy')


def is_port_available(port: int, host: str) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, port))
            return True
        except OSError:
            return False


def find_available_ports(num: int, host: str, excluded_ports: set[int] | None = None) -> list[int]:
    """Find available port."""

    ports = []
    test_port = 3000
    while len(ports) < num:
        test_port += random.randint(10, 500)
        if test_port not in (excluded_ports or ()) and is_port_available(test_port, host):
            ports.append(test_port)

    return ports


def _validate_server_port_range(base_port: int, dp_per_node: int) -> None:
    """Validate base port and the contiguous DP port range."""
    if not 1 <= base_port <= 65535:
        raise ValueError(f'server_port must be between 1 and 65535, got {base_port}')
    end_port = base_port + dp_per_node - 1
    if end_port > 65535:
        raise ValueError(f'server_port {base_port} cannot accommodate dp_per_node={dp_per_node}: '
                         f'ports {base_port}-{end_port} exceed the maximum port 65535')


def get_host_ip():
    """Get host ip."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(('8.8.8.8', 0))
        ip = s.getsockname()[0]
        return ip


def _run_server(gpu_ids: list[int | str], model_path: str, *, peer_devices: list[int | str] | None = None, **kwargs):
    """Launch a server with its assigned devices and optional CUDA peer
    mask."""
    os.setpgrp()
    if gpu_ids:
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, gpu_ids))
    if peer_devices is not None:
        from lmdeploy.pytorch.envs import CUDA_PEER_DEVICES_ENV
        os.environ[CUDA_PEER_DEVICES_ENV] = ','.join(map(str, peer_devices))
    try:
        serve(model_path, **kwargs)
    except Exception:
        logger.exception('Server process failed during startup or serving.')
        # Avoid Python multiprocessing atexit cleanup blocking forever while
        # non-daemon engine/Ray children are still alive. The launcher will
        # observe the non-zero exit code and terminate this process group.
        os._exit(1)


def terminate_processes(processes: list[mp.Process]):
    """Let frontends close their engines before terminating leftover groups."""
    for process in processes:
        logger.info(f'Terminating server process {process.pid}')
        try:
            if process.is_alive():
                # Group SIGTERM also kills Ray before engine drain can finish.
                process.terminate()
        except ProcessLookupError:
            # Process group may already be terminated
            pass

    # Reap leftover helpers only after the frontend has closed its engine.
    for process in processes:
        process.join(timeout=15)
        signum = signal.SIGTERM
        if process.is_alive():
            logger.warning(f'Process {process.pid} did not terminate gracefully, forcing kill')
            signum = signal.SIGKILL
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass

    logger.info('All processes terminated')


def cleanup_processes(processes: list[mp.Process]):
    """Clean up server process."""
    terminate_processes(processes)
    sys.exit(0)


def launch_server(num_nodes: int,
                  node_rank: int,
                  model_path: str,
                  backend_config: PytorchEngineConfig | TurbomindEngineConfig,
                  proxy_url: str = None,
                  server_port: int | None = None,
                  monitoring_port: int | None = None,
                  management_api_port: int | None = None,
                  **kwargs):
    """Run multiple server processes in dp mode."""
    log_level = kwargs.get('log_level', 'ERROR')
    logger.setLevel(log_level)

    if kwargs.get('task') == 'intern-decision':
        from lmdeploy.serve.parsers.decision_parser import validate_decision_config
        validate_decision_config(backend_config, kwargs.get('speculative_config'))
        if kwargs.get('decision_temperature') is not None:
            from lmdeploy.intern_decision_encoding import resolve_temperature
            resolve_temperature(model_path, temperature=kwargs['decision_temperature'])

    mp.set_start_method('spawn', force=True)
    dp = backend_config.dp
    assert dp > 1, f'only support dp > 1, but give dp={dp}'
    tp, ep = backend_config.tp, backend_config.ep
    assert tp > 1 or ep > 1, f'only support tp > 1 or ep > 1, but given tp={tp} ep={ep}'
    needs_cuda_peers = False
    if isinstance(backend_config, PytorchEngineConfig):
        if backend_config.moe_backend == 'deepgemm_mega_moe' and num_nodes != 1:
            raise ValueError('SM90 MegaMoE requires all EP ranks on a single node.')

        from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
        dist_config = ConfigBuilder.build_dist_config(backend_config)
        tp_per_dp = dist_config.attn_tp
        if backend_config.device_type == 'cuda':
            from lmdeploy.pytorch.backends.cuda.comm.policy import requires_cuda_peer_visibility
            needs_cuda_peers = requires_cuda_peer_visibility(dist_config, backend_config.moe_backend)
        if num_nodes < 1 or dp % num_nodes:
            raise ValueError(f'dp ({dp}) must be divisible by the positive number of nodes ({num_nodes})')
        if not 0 <= node_rank < num_nodes:
            raise ValueError(f'node_rank ({node_rank}) must be in [0, {num_nodes})')
    else:
        tp_per_dp = max(dp, tp, ep) // dp
    dp_per_node = dp // num_nodes
    local_worker_count = dp_per_node * tp_per_dp
    visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES')
    gpu_ids = list(range(local_worker_count))
    if isinstance(backend_config, PytorchEngineConfig) and backend_config.device_type != 'cuda':
        # These workers inherit device visibility from their accelerator runtime.
        gpu_ids = []
    elif isinstance(backend_config, PytorchEngineConfig) and visible_devices is not None:
        gpu_ids = [device.strip() for device in visible_devices.split(',') if device.strip()]
        if '-1' in gpu_ids:
            gpu_ids = gpu_ids[:gpu_ids.index('-1')]
        if len(gpu_ids) < local_worker_count:
            raise ValueError(f'DP servers require {local_worker_count} local GPUs, '
                             f'but CUDA_VISIBLE_DEVICES={visible_devices!r} provides {len(gpu_ids)}')
    peer_devices = gpu_ids[:local_worker_count] if needs_cuda_peers else None
    http_or_https = 'https' if kwargs.get('ssl', False) else 'http'
    model_name = kwargs.get('model_name', None)
    if model_name is None:
        model_name = model_path
    server_name = get_host_ip()
    server_urls = []
    processes = []

    monitoring_ports = set()
    if monitoring_port is not None:
        if not 1 <= monitoring_port <= 65535 or monitoring_port + dp_per_node - 1 > 65535:
            raise ValueError('monitoring_port range must be within 1-65535')
        monitoring_ports = set(range(monitoring_port, monitoring_port + dp_per_node))

    # separate-port management plane: one listener per DP replica, like monitoring ports.
    management_ports = set()
    if management_api_port is not None:
        if kwargs.get('management_api_mode', 'auto') == 'separate-port':
            if not 1 <= management_api_port <= 65535 or management_api_port + dp_per_node - 1 > 65535:
                raise ValueError('management_api_port range must be within 1-65535')
            management_ports = set(range(management_api_port, management_api_port + dp_per_node))
        else:
            logger.warning('--management-api-port is ignored unless --management-api-mode=separate-port')
        if management_ports & monitoring_ports:
            raise ValueError('Management port overlaps a monitoring port')

    if proxy_url is not None and server_port is None:
        server_port_li = find_available_ports(dp_per_node, server_name,
                                              excluded_ports=monitoring_ports | management_ports)
    else:
        base_port = server_port if server_port is not None else 23333
        _validate_server_port_range(base_port, dp_per_node)
        server_port_li = [base_port + i for i in range(dp_per_node)]
        for port in server_port_li:
            if not is_port_available(port, server_name):
                raise ValueError(f'Port {port} is not available')

    for port in sorted(monitoring_ports):
        if port in server_port_li:
            raise ValueError(f'Monitoring port {port} overlaps an API server port')
        if not is_port_available(port, server_name):
            raise ValueError(f'Monitoring port {port} is not available')

    for port in sorted(management_ports):
        if port in server_port_li:
            raise ValueError(f'Management port {port} overlaps an API server port')
        if not is_port_available(port, server_name):
            raise ValueError(f'Management port {port} is not available')

    for idx in range(dp_per_node):
        backend_config_dp = copy.deepcopy(backend_config)
        dp_rank = node_rank * dp_per_node + idx
        gpu_ids_per_dp = gpu_ids[idx * tp_per_dp:(idx + 1) * tp_per_dp]
        backend_config_dp.dp_rank = dp_rank
        server_port = server_port_li[idx]

        cur_server_kwargs = dict()
        cur_server_kwargs.update(kwargs)
        if peer_devices is not None:
            cur_server_kwargs['peer_devices'] = peer_devices
        cur_server_kwargs['server_name'] = server_name
        cur_server_kwargs['server_port'] = server_port
        if monitoring_port is not None:
            cur_server_kwargs['monitoring_port'] = monitoring_port + idx
        if management_ports:
            cur_server_kwargs['management_api_port'] = sorted(management_ports)[idx]
        cur_server_kwargs['backend_config'] = backend_config_dp
        cur_server_kwargs['proxy_url'] = proxy_url
        url = f'{http_or_https}://{server_name}:{server_port}'
        server_urls.append(url)
        logger.info(f'create server with url={url}')
        logger.info(f'backend_config_dp={backend_config_dp} gpus={gpu_ids_per_dp}')
        proc = mp.Process(target=_run_server, args=(gpu_ids_per_dp, model_path), kwargs=cur_server_kwargs)
        proc.start()
        processes.append(proc)

    # bind signal
    signal.signal(signal.SIGINT, lambda sig, frame: cleanup_processes(processes))
    signal.signal(signal.SIGTERM, lambda sig, frame: cleanup_processes(processes))
    signal.signal(signal.SIGQUIT, lambda sig, frame: cleanup_processes(processes))

    # Poll all DP server processes so one failed child cannot be hidden behind
    # another healthy long-running server blocked in join().
    alive_processes = list(processes)
    while alive_processes:
        for process in list(alive_processes):
            process.join(timeout=1)
            if process.exitcode is None:
                continue

            alive_processes.remove(process)
            if process.exitcode != 0:
                logger.error(f'Server process {process.pid} exited with code {process.exitcode}')
                terminate_processes([process, *alive_processes])
                raise RuntimeError(f'Server process {process.pid} exited with code {process.exitcode}')
