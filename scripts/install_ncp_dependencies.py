# Copyright (c) OpenMMLab. All rights reserved.
"""Install missing FA3 and Transformer Engine dependencies for the NCP CUDA
backend."""

import hashlib
import importlib.util
import platform
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TE_VERSION = '2.14.1'
TE_WHEEL = 'artifacts/wheels/transformer_engine_torch-2.14.1-cp312-cp312-linux_x86_64.whl'
TE_SHA256 = '2d7f818e71cc571970df079541ba8f9c1a0148abc4e9c906c6659368d3db42e7'


def pip_install(*args):
    subprocess.run([sys.executable, '-m', 'pip', 'install', *map(str, args)], check=True)


def installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def verify_imports(code):
    subprocess.run([sys.executable, '-c', code], check=True)


def main():
    import torch

    packages = ('transformer-engine', 'transformer-engine-cu12', 'transformer-engine-torch')
    te = {name: installed(name) for name in packages}
    missing = [name for name, value in te.items() if value is None]
    if missing and any(v != TE_VERSION for v in te.values() if v is not None):
        sys.exit('Complete the existing Transformer Engine installation with matching versions, then rerun.')
    if 'transformer-engine-torch' in missing:
        if (
            sys.version_info[:2] != (3, 12)
            or sys.platform != 'linux'
            or platform.machine() != 'x86_64'
            or torch.__version__.split('+')[0] != '2.10.0'
            or torch.version.cuda != '12.8'
        ):
            sys.exit(
                'Install a Transformer Engine Torch binding matching this environment, then rerun. '
                'The prebuilt NCP binding targets CPython 3.12, Linux x86-64 and torch 2.10.0+cu128.'
            )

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

    core = [f'{name}=={TE_VERSION}' for name in missing if name != 'transformer-engine-torch']
    if core:
        pip_install(*core)
    if 'transformer-engine-torch' in missing:
        wheel = ROOT / TE_WHEEL
        if not wheel.is_file() or wheel.stat().st_size < 256:
            subprocess.run(['git', '-C', str(ROOT), 'lfs', 'pull', f'--include={TE_WHEEL}', '--exclude='], check=True)
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != TE_SHA256:
            sys.exit(f'Unexpected SHA256 for {wheel}.')
        pip_install('--no-deps', wheel)

    if installed('transformer-engine') == TE_VERSION:
        # Fresh interpreter: FA3 may have been installed by pip in this invocation.
        probe = subprocess.run(
            [
                sys.executable,
                '-c',
                'from importlib.util import find_spec; '
                'raise SystemExit(3 if find_spec("flash_attn_3") is None or '
                'find_spec("flash_attn_3.flash_attn_interface") is None else 0)',
            ]
        )
        if probe.returncode == 3:
            # Build outside the checkout, which may be read-only.
            with tempfile.TemporaryDirectory() as tmp:
                source = shutil.copytree(ROOT / 'artifacts/te_fa3_compat', Path(tmp) / 'compat')
                pip_install('--no-deps', '--no-build-isolation', source)
        else:
            probe.check_returncode()
    verify_imports(
        'import torch; from transformer_engine.pytorch.cpp_extensions.gemm import general_gemm; '
        'from transformer_engine_torch import rmsnorm_fwd'
    )
    print('NCP FA3 and Transformer Engine imports passed.')


if __name__ == '__main__':
    main()
