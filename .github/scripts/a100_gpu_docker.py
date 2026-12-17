#!/usr/bin/python3
"""Assign GPUs to Actions job containers and coordinate their startup."""

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DOCKER = '/usr/bin/docker'
ROOT = Path(__file__).resolve().parent
SCOPE = 'io.lmdeploy.ci.gpu-scope=pr-e2e'
POOL_LABEL = 'io.lmdeploy.ci.gpu-pool'
ACTIVE_STATES = {'running', 'restarting', 'paused'}


def has_option(args, flag, value):
    return f"{flag}={value}" in args or any(
        item == flag and following == value for item, following in zip(args, args[1:]))


def limit_pr_devices(args, devices):
    if len(devices) != 4 or len(set(devices)) != 4:
        raise RuntimeError('The PR runner must have four distinct GPU UUIDs.')
    request = '"device=' + ','.join(devices) + '"'
    for i, arg in enumerate(args):
        if arg == '--gpus' and args[i + 1:i + 2] == ['all']:
            args[i + 1] = request
            return
        if arg == '--gpus=all':
            args[i] = f"--gpus={request}"
            return
    raise RuntimeError('The PR job container must request GPUs through the runner.')


def configure_create(args, config):
    if 'devices' in config and has_option(args, '--label', SCOPE):
        limit_pr_devices(args, config['devices'])
    elif config['role'] != 'unit' or not any(
            has_option(args, flag, 'CUDA_VISIBLE_DEVICES=2,3') for flag in ('-e', '--env')):
        return
    args[1:1] = ['--label', f"{POOL_LABEL}={config['pool']}"]


def legacy_job_running(workdirs, container_id):
    if not workdirs:
        return False
    running = subprocess.check_output([DOCKER, 'ps', '-q', '--no-trunc'], text=True).split()
    containers = [item for item in running if item != container_id]
    if not containers:
        return False
    mounts = subprocess.run(
        [DOCKER, 'inspect', '--format', '{{range .Mounts}}{{println .Source}}{{end}}', *containers],
        text=True, capture_output=True)
    # A container may have exited between listing and inspection.
    if mounts.returncode:
        return True
    return any(source == workdir for source in mounts.stdout.splitlines() for workdir in workdirs)


def start_with_pool(args, container_id, pool, legacy_workdirs):
    label = f"{POOL_LABEL}={pool}"
    waiting = False
    with (ROOT / 'locks' / pool).open('r+') as lock:
        while True:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                states = subprocess.check_output(
                    [DOCKER, 'ps', '-a', '--no-trunc', '--filter', f"label={label}",
                     '--format', '{{.ID}} {{.State}}'], text=True)
                containers = (line.split() for line in states.splitlines())
                pool_busy = any(item != container_id and state in ACTIVE_STATES for item, state in containers)
                if not pool_busy and not legacy_job_running(legacy_workdirs, container_id):
                    return subprocess.call([DOCKER, *args])
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
            if not waiting:
                print(f"Waiting for the {pool} GPU pool", file=sys.stderr, flush=True)
                waiting = True
            time.sleep(3)


def main():
    args = sys.argv[1:]
    # Actions starts each job container with a single ID.
    starting_job = len(args) == 2 and args[0] == 'start' and not args[1].startswith('-')
    if args[:1] != ['create'] and not starting_job:
        os.execv(DOCKER, [DOCKER, *args])

    runner = Path(sys.argv[0]).parent.name
    config = json.loads((ROOT / 'runners.json').read_text())[runner]
    if starting_job:
        inspect_format = '{{.Id}} {{with .Config.Labels}}{{index . "' + POOL_LABEL + '"}}{{end}}'
        container = subprocess.run(
            [DOCKER, 'container', 'inspect', '--format', inspect_format, args[1]], stdout=subprocess.PIPE, text=True)
        if container.returncode:
            return container.returncode
        container_id, _, pool = container.stdout.strip().partition(' ')
        if pool == config['pool']:
            return start_with_pool(args, container_id, pool, config.get('legacy_workdirs', []))
    else:
        configure_create(args, config)

    os.execv(DOCKER, [DOCKER, *args])


if __name__ == '__main__':
    sys.exit(main())
