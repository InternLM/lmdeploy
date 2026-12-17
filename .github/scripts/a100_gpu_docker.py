#!/usr/bin/python3
"""Assign GPUs to Actions job containers and coordinate their startup."""

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

DOCKER = '/usr/bin/docker'
ROOT = Path(__file__).resolve().parent
SCOPE_LABEL = 'io.lmdeploy.ci.gpu-scope'
POOL_LABEL = 'io.lmdeploy.ci.gpu-pool'
ACTIVE_STATES = {'running', 'restarting', 'paused'}
PR_GPU_WAIT_SECONDS = 120 * 60
CREATE_SWITCHES = {
    '--disable-content-trust', '--help', '--init', '--interactive', '--no-healthcheck',
    '--oom-kill-disable', '--privileged', '--publish-all', '--quiet', '--read-only',
    '--rm', '--tty', '--use-api-socket',
}
SHORT_VALUE_OPTIONS = {
    'a': '--attach', 'c': '--cpu-shares', 'e': '--env', 'h': '--hostname',
    'l': '--label', 'm': '--memory', 'p': '--publish', 'u': '--user',
    'v': '--volume', 'w': '--workdir',
}


def create_options(args):
    """Read option values before Docker's image name or option terminator."""
    options = []
    index = 1
    while index < len(args):
        token = args[index]
        if token in ('-', '--') or not token.startswith('-'):
            break
        if token.startswith('--'):
            name, inline, value = token.partition('=')
            if name in CREATE_SWITCHES:
                index += 1
                continue
        else:
            short = token[1:].lstrip('iPtq')
            if not short or short.startswith('='):
                index += 1
                continue
            name = SHORT_VALUE_OPTIONS.get(short[0])
            if name is None:
                raise ValueError(f'Unsupported Docker create option -{short[0]}')
            inline = bool(short[1:])
            value = short[1:].removeprefix('=')

        if not inline:
            index += 1
            if index == len(args) or args[index].startswith('--'):
                raise ValueError(f'Missing value for Docker create option {name}')
            value = args[index]
        options.append((name, value, index))
        index += 1
    return options, index


def limit_devices(args, index, devices):
    if len(devices) != 4 or len(set(devices)) != 4:
        raise ValueError('The runner GPU pool must have four distinct GPU UUIDs.')
    request = '"device=' + ','.join(devices) + '"'
    args[index] = f'--gpus={request}' if args[index].startswith('--gpus=') else request


def configure_create(args, config):
    if not any(arg == '--gpus' or arg.startswith('--gpus=') or SCOPE_LABEL in arg or POOL_LABEL in arg for arg in args):
        return
    options, image_index = create_options(args)
    labels = [value.partition('=') for flag, value, _ in options if flag == '--label']
    if any(key == POOL_LABEL for key, _, _ in labels):
        raise ValueError(f'The {POOL_LABEL} label is reserved by the runner.')
    scopes = [value for key, _, value in labels if key == SCOPE_LABEL]
    gpu_requests = [(value, index) for flag, value, index in options if flag == '--gpus']
    if not gpu_requests and not scopes:
        return
    if len(gpu_requests) != 1 or gpu_requests[0][0] != 'all':
        raise ValueError('GPU job containers must request exactly one --gpus all.')
    if scopes not in ([], ['pr-e2e']):
        raise ValueError(f'Expected one {SCOPE_LABEL}=pr-e2e label.')
    if any(flag == '--label-file' for flag, _, _ in options):
        raise ValueError('GPU job containers must set labels with --label.')
    if scopes or config['role'] == 'unit':
        limit_devices(args, gpu_requests[0][1], config.get('devices', []))
    elif not config.get('allow_legacy_pr_all', False):
        raise ValueError(f'PR GPU job containers require the {SCOPE_LABEL}=pr-e2e label.')
    args[image_index:image_index] = ['--label', f"{POOL_LABEL}={config['pool']}"]


def docker_snapshot(args):
    try:
        result = subprocess.run([DOCKER, *args], text=True, capture_output=True, timeout=20)
    except subprocess.TimeoutExpired:
        return None
    return result.stdout if result.returncode == 0 else None


def legacy_job_running(workdirs, container_id):
    if not workdirs:
        return False
    running = docker_snapshot(['ps', '-q', '--no-trunc'])
    if running is None:
        return True
    other_containers = [item for item in running.split() if item != container_id]
    if not other_containers:
        return False
    mounts = docker_snapshot(['inspect', '--format', '{{range .Mounts}}{{println .Source}}{{end}}', *other_containers])
    # A container may have exited between listing and inspection.
    if mounts is None:
        return True
    sources = {os.path.normpath(source) for source in mounts.splitlines() if source}
    return any(os.path.normpath(workdir) in sources for workdir in workdirs)


def pool_is_busy(container_id, pool):
    states = docker_snapshot(
        ['ps', '-a', '--no-trunc', '--filter', f'label={POOL_LABEL}={pool}', '--format', '{{.ID}} {{.State}}'])
    if states is None:
        return True
    containers = (line.split() for line in states.splitlines())
    return any(item != container_id and state in ACTIVE_STATES for item, state in containers)


def docker_start(args, lock):
    with subprocess.Popen([DOCKER, *args], pass_fds=(lock.fileno(),)) as child:
        previous = signal.signal(signal.SIGTERM, lambda signum, _: child.send_signal(signum))
        try:
            return child.wait()
        finally:
            signal.signal(signal.SIGTERM, previous)


def start_with_pool(args, container_id, pool, legacy_workdirs, wait_seconds=float('inf')):
    deadline = time.monotonic() + wait_seconds
    warned = False
    with (ROOT / 'locks' / pool).open('r+') as lock:
        while time.monotonic() < deadline:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                try:
                    busy = pool_is_busy(container_id, pool) or legacy_job_running(legacy_workdirs, container_id)
                    if not busy and time.monotonic() < deadline:
                        return docker_start(args, lock)
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
            if not warned:
                print(f'Waiting for the {pool} GPU pool', file=sys.stderr, flush=True)
                warned = True
            time.sleep(max(0, min(3, deadline - time.monotonic())))
    print(f'Timed out waiting for the {pool} GPU pool after {wait_seconds:g} seconds.', file=sys.stderr)
    return 1


def main():
    args = sys.argv[1:]
    # Actions starts each job container with a single ID.
    starting_job = len(args) == 2 and args[0] == 'start' and not args[1].startswith('-')
    if args[:1] != ['create'] and not starting_job:
        os.execv(DOCKER, [DOCKER, *args])

    runner = Path(sys.argv[0]).parent.name
    config = json.loads((ROOT / 'runners.json').read_text())[runner]
    if starting_job:
        container = subprocess.run(
            [DOCKER, 'container', 'inspect', '--format', '{{.Id}} {{json .Config.Labels}}', args[1]],
            stdout=subprocess.PIPE, text=True)
        if container.returncode:
            return container.returncode
        container_id, _, raw_labels = container.stdout.strip().partition(' ')
        labels = json.loads(raw_labels) or {}
        pool = labels.get(POOL_LABEL)
        if pool:
            if pool != config['pool']:
                print('The container GPU pool does not match this runner.', file=sys.stderr)
                return 1
            is_pr = labels.get(SCOPE_LABEL) == 'pr-e2e' or config['role'] == 'pr'
            wait_seconds = PR_GPU_WAIT_SECONDS if is_pr else float('inf')
            return start_with_pool(args, container_id, pool, config.get('legacy_workdirs', []), wait_seconds)
    else:
        try:
            configure_create(args, config)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1

    os.execv(DOCKER, [DOCKER, *args])


if __name__ == '__main__':
    sys.exit(main())
