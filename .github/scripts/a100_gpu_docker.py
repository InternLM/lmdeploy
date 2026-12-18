#!/usr/bin/python3
"""Assign dedicated GPU pairs to GitHub Actions job containers."""

import json
import os
import sys
from pathlib import Path

DOCKER = '/usr/bin/docker'
ROOT = Path(__file__).resolve().parent
SCOPE_LABEL = 'io.lmdeploy.ci.gpu-scope'
RUNNER_GPU_COUNT = 2
VALID_ROLES = {'pr', 'unit'}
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


def validate_devices(devices, runner=None):
    prefix = f'Runner {runner}' if runner else 'Each runner'
    if (not isinstance(devices, list) or len(devices) != RUNNER_GPU_COUNT
            or not all(isinstance(device, str) and device for device in devices)
            or len(set(devices)) != RUNNER_GPU_COUNT):
        raise ValueError(f'{prefix} must configure {RUNNER_GPU_COUNT} distinct GPU UUIDs.')


def validate_runners(runners):
    if not isinstance(runners, dict):
        raise ValueError('runners.json must map runner names to objects.')
    seen_devices = {}
    for name, config in runners.items():
        if not isinstance(config, dict):
            raise ValueError(f'Runner {name} configuration must be an object.')
        role = config.get('role')
        if role not in VALID_ROLES:
            raise ValueError(f'Runner {name} role must be one of {sorted(VALID_ROLES)}.')
        devices = config.get('devices')
        validate_devices(devices, runner=name)
        for device in devices:
            owner = seen_devices.get(device)
            if owner is not None:
                raise ValueError(f'GPU {device} is assigned to both {owner} and {name}.')
            seen_devices[device] = name


def limit_devices(args, index, devices):
    validate_devices(devices)
    request = '"device=' + ','.join(devices) + '"'
    args[index] = f'--gpus={request}' if args[index].startswith('--gpus=') else request


def remap_visible_devices(args, options, image_index, count):
    target = 'CUDA_VISIBLE_DEVICES=' + ','.join(str(index) for index in range(count))
    replaced = False
    for flag, value, index in options:
        if flag == '--env' and value.partition('=')[0] == 'CUDA_VISIBLE_DEVICES':
            args[index] = args[index][:-len(value)] + target
            replaced = True
    if not replaced:
        args[image_index:image_index] = ['-e', target]


def configure_create(args, config):
    if not any(arg == '--gpus' or arg.startswith('--gpus=') or SCOPE_LABEL in arg for arg in args):
        return
    options, image_index = create_options(args)
    labels = [value.partition('=') for flag, value, _ in options if flag == '--label']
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
    if scopes:
        limit_devices(args, gpu_requests[0][1], config.get('devices'))
    elif config.get('role') == 'unit':
        limit_devices(args, gpu_requests[0][1], config.get('devices'))
        remap_visible_devices(args, options, image_index, RUNNER_GPU_COUNT)
    elif not config.get('allow_legacy_pr_all', False):
        raise ValueError(f'PR GPU job containers require the {SCOPE_LABEL}=pr-e2e label.')


def main():
    args = sys.argv[1:]
    if args[:1] != ['create']:
        os.execv(DOCKER, [DOCKER, *args])

    runner = Path(sys.argv[0]).parent.name
    try:
        runners = json.loads((ROOT / 'runners.json').read_text())
        validate_runners(runners)
        if runner not in runners:
            raise ValueError(f'Runner {runner} is not configured in runners.json.')
        configure_create(args, runners[runner])
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1

    os.execv(DOCKER, [DOCKER, *args])


if __name__ == '__main__':
    sys.exit(main())
