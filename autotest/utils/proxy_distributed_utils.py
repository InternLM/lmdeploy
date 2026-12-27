import os
import random
import socket
import subprocess
import time
from typing import Any

import requests
from utils.ascend_multinode_utils import build_ascend_multinode_env, ensure_ascend_multinode_env
from utils.config_utils import (
    get_case_str_by_config,
    get_cli_common_param,
    get_model_path_from_config,
    resolve_extra_params,
)
from utils.ray_distributed_utils import (
    RAY_PORT,
    RayLMDeployManager,
    ascend_multinode_enabled,
    verify_service_functionality,
)

time_time = time.time

DEFAULT_PROXY_PORT = 8000
WORKER_WAIT_INTERVAL = 15  # seconds


def is_port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    """Check if a port is open."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        try:
            s.connect((host, port))
            return True
        except (TimeoutError, ConnectionRefusedError, OSError):
            return False


def check_router_status(host: str, proxy_port: int, model_name: str, expected_instances: int, check_count: int,
                        current_time: float, last_progress_print: float, progress_print_interval: int) -> bool:
    should_print = current_time - last_progress_print >= progress_print_interval
    router_url = f'http://{host}:{proxy_port}'
    query_url = f'{router_url}/list_workers'
    try:
        response = requests.get(query_url, timeout=10)
        response.raise_for_status()
        worker_urls = response.json()['urls']
        worker_count = len(worker_urls)
        if worker_count != expected_instances:
            if should_print:
                print(f'⏳ Check {check_count}: Waiting for {expected_instances} workers; '
                      f'router currently lists {worker_count}')
            return False

        for worker_url in worker_urls:
            query_url = f'{worker_url.rstrip("/")}/v1/models'
            response = requests.get(query_url, timeout=10)
            response.raise_for_status()
            model_names = [model['id'] for model in response.json()['data']]
            if model_name not in model_names:
                if should_print:
                    print(f'⏳ Check {check_count}: Waiting for model {model_name}; '
                          f'worker {worker_url} currently advertises {model_names}')
                return False

        if should_print:
            print(f'🎯 All {worker_count} registered workers respond and advertise model {model_name}')
        return True
    except Exception as exc:
        if should_print:
            print(f'🔧 Check {check_count}: Failed to query {query_url} - {exc}')
        return False


def wait_for_model_service_ready(host: str,
                                 proxy_port: int,
                                 model_name: str,
                                 timeout_seconds: int = 2000,
                                 expected_instances: int = None) -> bool:
    if expected_instances:
        print(f'⏳ Waiting for model service to be fully ready (Model: {model_name}), '
              f'expected instances: {expected_instances}, timeout: {timeout_seconds}s')
    else:
        print(f'⏳ Waiting for model service to be fully ready (Model: {model_name}), '
              f'timeout: {timeout_seconds}s')

    start_time = time_time()
    check_count = 0
    last_progress_print = 0
    progress_print_interval = 30

    initial_delay = random.uniform(1, 5)
    time.sleep(initial_delay)

    while time_time() - start_time < timeout_seconds:
        check_count += 1
        current_time = time_time()

        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(5)
                if sock.connect_ex((host, proxy_port)) != 0:
                    if current_time - last_progress_print >= progress_print_interval:
                        print(f'🔌 Check {check_count}: proxy port not ready')
                        last_progress_print = current_time
                    time.sleep(10)
                    continue

            if expected_instances:
                if not check_router_status(host, proxy_port, model_name, expected_instances,
                                           check_count, current_time, last_progress_print, progress_print_interval):
                    if current_time - last_progress_print >= progress_print_interval:
                        last_progress_print = current_time
                    time.sleep(10)
                    continue

            service_ready = verify_service_functionality(host, proxy_port, model_name, check_count)
            if service_ready:
                if expected_instances:
                    print(f'✅ Router lists {expected_instances} API server instances and model service is functional!')
                else:
                    print('✅ Model service is fully ready!')
                return True

        except requests.exceptions.RequestException as e:
            if current_time - last_progress_print >= progress_print_interval:
                print(f'🔧 Check {check_count}: Request exception - {e}')
                last_progress_print = current_time
        except Exception as e:
            if current_time - last_progress_print >= progress_print_interval:
                print(f'🔧 Check {check_count}: Unknown exception - {e}')
                last_progress_print = current_time

        sleep_time = 10 + random.uniform(-2, 2)
        time.sleep(sleep_time)

    print(f'❌ Model service startup timed out ({timeout_seconds} seconds)')
    return False


def proxy_worker_node_wait(manager, timeout_minutes: int = 120):
    """Worker node waits by periodically checking if the master's proxy service
    is still alive. If the proxy becomes unreachable for several consecutive
    checks, assume master has finished.

    Args:
        manager: ProxyDistributedManager instance
        timeout_minutes: Maximum time to wait before giving up (default: 120 minutes)
    """
    print(f'⏸️ Worker node {manager.node_rank} entering monitoring mode...')

    max_checks = (timeout_minutes * 60) // WORKER_WAIT_INTERVAL
    consecutive_failures = 0
    max_consecutive_failures = 3

    for i in range(max_checks):
        if not is_port_open(manager.master_addr, manager.proxy_port, timeout=2.0):
            consecutive_failures += 1
            print(f'⚠️ Proxy connection to master failed ({consecutive_failures}/{max_consecutive_failures})')
            if consecutive_failures >= max_consecutive_failures:
                print('📡 Master proxy service stopped, worker node exiting')
                break
        else:
            consecutive_failures = 0

        if i % 4 == 0:
            elapsed = (i * WORKER_WAIT_INTERVAL) // 60
            print(f'⏳ Worker node {manager.node_rank} monitoring... Running for {elapsed} minutes')

        time.sleep(WORKER_WAIT_INTERVAL)
    else:
        print(f'⏰ Worker node {manager.node_rank} monitoring timed out ({timeout_minutes} minutes)')

    print(f'✅ Worker node {manager.node_rank} completed waiting')


class ProxyDistributedManager:

    def __init__(self):
        self.master_addr = os.getenv('MASTER_ADDR', '127.0.0.1')
        self.node_rank = int(os.getenv('NODE_RANK', '0'))
        self.node_count = int(os.getenv('NODE_COUNT', '1'))
        self.proxy_port = int(os.getenv('PROXY_PORT', str(DEFAULT_PROXY_PORT)))
        self.ray_port = int(os.getenv('RAY_PORT', str(RAY_PORT)))

        self.is_master = (self.node_rank == 0)
        self.proxy_process = None
        self._ray_manager = None
        if ascend_multinode_enabled():
            self._ray_manager = RayLMDeployManager(
                master_addr=self.master_addr,
                ray_port=self.ray_port,
                api_port=self.proxy_port,
                health_check=False,
            )

    def start(self):
        if self._ray_manager is not None:
            self._ray_manager.start_ray_cluster()

        if not self.is_master:
            return

        cmd = [
            'lmdeploy-router', '--host', self.master_addr, '--port',
            str(self.proxy_port), '--policy', 'round_robin'
        ]
        print(f"[Proxy] Starting: {' '.join(cmd)}")
        self.proxy_process = subprocess.Popen(cmd)

        time.sleep(5)

    def cleanup(self):
        if self.proxy_process and self.proxy_process.poll() is None:
            print('[Proxy] Terminating proxy process...')
            self.proxy_process.terminate()
            try:
                self.proxy_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proxy_process.kill()

        if self._ray_manager is not None:
            self._ray_manager.cleanup(force=True)


class ApiServerPerTest:

    def __init__(self, proxy_manager: ProxyDistributedManager, config: dict[str, Any], run_config: dict[str, Any]):
        self.proxy_manager = proxy_manager
        self.config = config
        self.run_config = run_config

        model_name = run_config['model']
        self.model_path = get_model_path_from_config(config, model_name)

        self.master_addr = proxy_manager.master_addr
        self.proxy_port = proxy_manager.proxy_port
        self.node_rank = int(os.getenv('NODE_RANK', '0'))
        self.node_count = int(os.getenv('NODE_COUNT', '1'))
        self.proc_per_node = int(os.getenv('PROC_PER_NODE', '1'))

        _pc = run_config.get('parallel_config') or {}
        _dp = int(_pc.get('dp', 0) or 0)
        # turbomind's dp is handled inside a single api_server process, which registers
        # with the proxy once regardless of dp; only ray/pytorch spawn dp separate
        # processes that each register independently.
        _backend = run_config.get('backend')
        self.expected_instances = _dp if (_dp > 1 and _backend != 'turbomind') else 1
        self.is_master = (self.node_rank == 0)
        self.api_process = None

    def start(self):
        proxy_url = f'http://{self.master_addr}:{self.proxy_port}'

        extra_params = self.run_config.get('extra_params', {})
        resolve_extra_params(extra_params, self.config)
        ensure_ascend_multinode_env(self.config, self.run_config)

        # Get model-name: use extra_params['model-name'] if specified, otherwise use case_name
        case_name = get_case_str_by_config(self.run_config)
        self.model_name = case_name if extra_params.get('model-name', None) is None else extra_params.get('model-name')

        cmd = [
            'lmdeploy',
            'serve',
            'api_server',
            self.model_path,
            '--model-name',
            self.model_name,
        ] + get_cli_common_param(self.run_config).split() + [
            '--proxy-url',
            proxy_url,
        ]
        if self.node_count > 1:
            cmd += ['--nnodes', str(self.node_count), '--node-rank', str(self.node_rank)]

        print(f"[API Server] Starting: {' '.join(cmd)}")
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        log_dir = self.config.get('server_log_path', '/tmp/lmdeploy_test')
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, f'log_{case_name}_{timestamp}.log')
        self._log_file = open(log_path, 'w')
        env = build_ascend_multinode_env(self.config, self.run_config)
        env['MASTER_PORT'] = os.getenv('MASTER_PORT', '29500')
        self.api_process = subprocess.Popen(cmd,
                                            stdout=self._log_file,
                                            stderr=self._log_file,
                                            env=env)
        print(f'📝 API Server log: {log_path}')

    def wait_until_ready(self):
        if not self.is_master:
            return
        success = wait_for_model_service_ready(host=self.master_addr,
                                               proxy_port=self.proxy_port,
                                               model_name=self.model_name,
                                               timeout_seconds=2000,
                                               expected_instances=self.expected_instances)
        if not success:
            raise RuntimeError(f'API Server failed to register model: {self.model_name}')

    def cleanup(self):
        if self.api_process and self.api_process.poll() is None:
            print(f'[API Server] Terminating for model: {self.model_path}')
            self.api_process.terminate()
            try:
                self.api_process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.api_process.kill()
        if hasattr(self, '_log_file') and self._log_file and not self._log_file.closed:
            self._log_file.close()
        if self.is_master and hasattr(self, 'model_name'):
            # The test session owns this router; remove its workers before the next test.
            router_url = f'http://{self.master_addr}:{self.proxy_port}'
            try:
                response = requests.get(f'{router_url}/list_workers', timeout=10)
                response.raise_for_status()
                for node_url in response.json()['urls']:
                    response = requests.post(f'{router_url}/nodes/remove', json={'url': node_url}, timeout=10)
                    response.raise_for_status()
            except requests.RequestException as exc:
                print(f'[API Server] Failed to remove router registrations: {exc}')
