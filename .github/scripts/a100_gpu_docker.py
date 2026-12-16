#!/usr/bin/python3
"""Allocate GPUs when the Actions runner creates its job container."""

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
ACTIVE_STATES = {'created', 'running', 'restarting', 'paused'}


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


def legacy_job_running(workdirs):
    if not workdirs:
        return False
    containers = subprocess.check_output([DOCKER, 'ps', '-q'], text=True).split()
    if not containers:
        return False
    mounts = subprocess.run(
        [DOCKER, 'inspect', '--format', '{{range .Mounts}}{{println .Source}}{{end}}', *containers],
        text=True, capture_output=True)
    # A container may have exited between listing and inspection.
    if mounts.returncode:
        return True
    return any(source == workdir for source in mounts.stdout.splitlines() for workdir in workdirs)


def create_with_pool(args, pool, legacy_workdirs):
    label = f"{POOL_LABEL}={pool}"
    args[1:1] = ['--label', label]
    waiting = False
    with (ROOT / 'locks' / pool).open('r+') as lock:
        while True:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                states = subprocess.check_output(
                    [DOCKER, 'ps', '-a', '--filter', f"label={label}", '--format', '{{.State}}'], text=True)
                if not (set(states.splitlines()) & ACTIVE_STATES) and not legacy_job_running(legacy_workdirs):
                    return subprocess.call([DOCKER, *args])
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
            if not waiting:
                print(f"Waiting for the {pool} GPU pool", file=sys.stderr, flush=True)
                waiting = True
            time.sleep(3)


def main():
    args = sys.argv[1:]
    if args[:1] != ['create']:
        os.execv(DOCKER, [DOCKER, *args])

    runner = Path(sys.argv[0]).parent.name
    config = json.loads((ROOT / 'runners.json').read_text())[runner]
    legacy_workdirs = config.get('legacy_workdirs', [])
    if 'devices' in config and has_option(args, '--label', SCOPE):
        limit_pr_devices(args, config['devices'])
        return create_with_pool(args, config['pool'], legacy_workdirs)
    if config['role'] == 'unit' and any(
            has_option(args, flag, 'CUDA_VISIBLE_DEVICES=2,3') for flag in ('-e', '--env')):
        return create_with_pool(args, config['pool'], legacy_workdirs)

    os.execv(DOCKER, [DOCKER, *args])


if __name__ == '__main__':
    sys.exit(main())
