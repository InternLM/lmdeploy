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
POOL_GPU_COUNT = 2
PR_GPU_WAIT_SECONDS = 60 * 60
QUEUE_STALE_SECONDS = 120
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
    if len(devices) != POOL_GPU_COUNT or len(set(devices)) != POOL_GPU_COUNT:
        raise ValueError(f'The runner GPU pool must have {POOL_GPU_COUNT} distinct GPU UUIDs.')
    request = '"device=' + ','.join(devices) + '"'
    args[index] = f'--gpus={request}' if args[index].startswith('--gpus=') else request


def validate_pool(config):
    pool = config.get('pool')
    if not isinstance(pool, str) or not pool or '/' in pool or pool in ('.', '..'):
        raise ValueError('The runner GPU pool name must be a non-empty filename.')
    return pool


def remap_visible_devices(args, options, image_index, count):
    target = 'CUDA_VISIBLE_DEVICES=' + ','.join(str(index) for index in range(count))
    replaced = False
    for flag, value, index in options:
        if flag == '--env' and value.partition('=')[0] == 'CUDA_VISIBLE_DEVICES':
            args[index] = args[index][:-len(value)] + target
            replaced = True
    if not replaced:
        args[image_index:image_index] = ['-e', target]
        return image_index + 2
    return image_index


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
    pool = validate_pool(config)
    if scopes:
        limit_devices(args, gpu_requests[0][1], config.get('devices', []))
    elif config['role'] == 'unit':
        limit_devices(args, gpu_requests[0][1], config.get('devices', []))
        image_index = remap_visible_devices(args, options, image_index, POOL_GPU_COUNT)
    elif not config.get('allow_legacy_pr_all', False):
        raise ValueError(f'PR GPU job containers require the {SCOPE_LABEL}=pr-e2e label.')
    args[image_index:image_index] = ['--label', f'{POOL_LABEL}={pool}']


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


def read_queue(lock, now):
    lock.seek(0)
    queue = []
    for line in lock.read().splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        cid, raw_ts = parts
        try:
            timestamp = float(raw_ts)
        except ValueError:
            continue
        # Drop expired heartbeats and timestamps from an earlier host boot.
        if -1.0 <= now - timestamp <= QUEUE_STALE_SECONDS:
            queue.append((cid, timestamp))
    return queue


def write_queue(lock, queue):
    lock.seek(0)
    lock.write(''.join(f'{cid} {timestamp:.3f}\n' for cid, timestamp in queue))
    lock.truncate()
    lock.flush()


def touch_queue(lock, container_id, now):
    queue = read_queue(lock, now)
    for index, (cid, _) in enumerate(queue):
        if cid == container_id:
            queue[index] = (cid, now)
            break
    else:
        queue.append((container_id, now))
    write_queue(lock, queue)
    return queue


def leave_queue(lock, container_id, now):
    queue = [(cid, timestamp) for cid, timestamp in read_queue(lock, now) if cid != container_id]
    write_queue(lock, queue)


def try_leave_queue(lock, container_id):
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    try:
        leave_queue(lock, container_id, time.monotonic())
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)


def _raise_sigterm(signum, _):
    raise SystemExit(128 + signum)


def start_with_pool(args, container_id, pool, legacy_workdirs, wait_seconds=float('inf')):
    deadline = time.monotonic() + wait_seconds
    warned = False
    in_queue = False
    previous_term = signal.signal(signal.SIGTERM, _raise_sigterm)
    with (ROOT / 'locks' / pool).open('r+') as lock:
        try:
            while time.monotonic() < deadline:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    try:
                        queue = touch_queue(lock, container_id, time.monotonic())
                        in_queue = True
                        is_head = queue[0][0] == container_id
                        busy = (not is_head or pool_is_busy(container_id, pool)
                                or legacy_job_running(legacy_workdirs, container_id))
                        if not busy and time.monotonic() < deadline:
                            try:
                                return docker_start(args, lock)
                            finally:
                                leave_queue(lock, container_id, time.monotonic())
                                in_queue = False
                    finally:
                        fcntl.flock(lock, fcntl.LOCK_UN)
                if not warned:
                    print(f'Waiting for the {pool} GPU pool', file=sys.stderr, flush=True)
                    warned = True
                time.sleep(max(0, min(3, deadline - time.monotonic())))
        finally:
            if in_queue:
                try_leave_queue(lock, container_id)
            signal.signal(signal.SIGTERM, previous_term)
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
        if POOL_LABEL in labels:
            pool = labels[POOL_LABEL]
            if not isinstance(pool, str) or not pool or pool != config.get('pool'):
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
