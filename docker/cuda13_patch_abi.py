# Copyright (c) OpenMMLab. All rights reserved.

import argparse
import difflib
import json
import os
import platform
import sys
import sysconfig
from importlib.metadata import version
from pathlib import Path

NATIVE_ABI_KEYS = ('cuda', 'machine', 'nccl', 'python')


def collect_abi(include_torch: bool) -> dict:
    abi = dict(
        machine=platform.machine(),
        python=sysconfig.get_config_var('SOABI'),
        cuda=os.environ['CUDA_VERSION'],
        nccl=version('nvidia-nccl-cu13'),
    )
    if include_torch:
        abi['torch'] = version('torch')
    return abi


def load_native_abi(path: Path) -> dict:
    runtime = json.loads(path.read_text())
    return {key: runtime[key] for key in NATIVE_ABI_KEYS}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--extract-native', type=Path, help='Print the native fields from a runtime ABI JSON file')
    modes.add_argument('--check-native', type=Path, help='Check the builder against a native ABI JSON file')
    args = parser.parse_args()

    if args.extract_native is not None:
        print(json.dumps(load_native_abi(args.extract_native), sort_keys=True))
        return

    if args.check_native is None:
        print(json.dumps(collect_abi(include_torch=True), sort_keys=True))
        return

    expected = load_native_abi(args.check_native)
    actual = collect_abi(include_torch=False)
    if actual != expected:
        diff = difflib.unified_diff(
            json.dumps(expected, indent=2, sort_keys=True).splitlines(),
            json.dumps(actual, indent=2, sort_keys=True).splitlines(),
            fromfile=str(args.check_native),
            tofile='builder-native-abi',
            lineterm='',
        )
        sys.stderr.write('\n'.join(diff) + '\n')
        sys.exit(1)


if __name__ == '__main__':
    main()
