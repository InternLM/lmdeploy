# Copyright (c) OpenMMLab. All rights reserved.
"""Install missing FA3 dependency for the NCP CUDA backend."""

import importlib.util
import subprocess
import sys


def pip_install(*args):
    subprocess.run([sys.executable, '-m', 'pip', 'install', *map(str, args)], check=True)


def verify_imports(code):
    subprocess.run([sys.executable, '-c', code], check=True)


def main():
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
    print('NCP FA3 imports passed.')


if __name__ == '__main__':
    main()
