# Copyright (c) OpenMMLab. All rights reserved.
"""Install missing FA3 and check the optional NCP Hopper dependencies."""

import argparse
import importlib.util
import subprocess
import sys


def pip_install(*args):
    subprocess.run([sys.executable, '-m', 'pip', 'install', *map(str, args)], check=True)


def verify_imports(code):
    subprocess.run([sys.executable, '-c', code], check=True)


def check_hopper_dependency(name, code, hint):
    # A package can be present but fail to load its CUDA extension or lack a required API.
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    if result.returncode == 0:
        print(f'{name} imports passed.', flush=True)
        return True

    error = result.stderr.strip() or f'process exited with code {result.returncode}'
    print(f'Warning: {name} unavailable ({error.splitlines()[-1]}). {hint}', file=sys.stderr)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--require-hopper-deps',
        action='store_true',
        help='Fail if CuTe DSL or NCP FlashMLA cannot be imported.',
    )
    args = parser.parse_args()

    import torch

    if importlib.util.find_spec('flash_attn_interface') is None:
        if torch.version.cuda != '12.8':
            sys.exit('Install a compatible FA3 for this PyTorch CUDA build, then rerun.')
        pip_install(
            '--no-deps',
            '--only-binary=:all:',
            '--index-url',
            'https://download.pytorch.org/whl/cu128',
            'flash-attn-3==3.0.0',
        )
    verify_imports(
        'import torch; from flash_attn_interface import '
        'flash_attn_varlen_func, flash_attn_with_kvcache, get_scheduler_metadata'
    )
    print('NCP FA3 imports passed.', flush=True)

    cute_ok = check_hopper_dependency(
        'CuTe DSL',
        'import cutlass.cute; from cuda.bindings.driver import CUstream; '
        'from lmdeploy.pytorch.kernels.cuda.mudd.self_route.hopper import self_mudd',
        'Install nvidia-cutlass-dsl and cuda-python for Hopper Self-MUDD.',
    )
    flash_mla_ok = check_hopper_dependency(
        'NCP FlashMLA',
        'import torch; from ncp_flash_mla import flash_mla_with_kvcache, get_mla_metadata, '
        'prepare_ncp_decode_metadata, decode_projection, prefill',
        'Install the ncp_flash_mla wheel from this checkout for compact KV caching.',
    )
    if not (cute_ok and flash_mla_ok):
        print('See the Sage-NCP installation steps in README.md.', file=sys.stderr)
        if args.require_hopper_deps:
            sys.exit(1)


if __name__ == '__main__':
    main()
