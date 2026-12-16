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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-native', type=Path, help='Check native builder ABI against a runtime ABI JSON file')
    args = parser.parse_args()

    if args.check_native is None:
        print(json.dumps(collect_abi(include_torch=True), sort_keys=True))
        return

    runtime = json.loads(args.check_native.read_text())
    expected = {key: runtime[key] for key in NATIVE_ABI_KEYS}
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
