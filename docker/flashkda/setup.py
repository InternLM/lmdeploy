# Copyright (c) OpenMMLab. All rights reserved.
"""Package vLLM's PyTorch stable-ABI FlashKDA ops for LMDeploy's SM90
backend."""
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

source = Path('FlashKDA').resolve()
extension = CUDAExtension(
    'lmdeploy_flashkda._flashkda_C',
    sources=['csrc/flashkda_registration.cpp', 'FlashKDA/csrc/flash_kda.cpp', 'FlashKDA/csrc/smxx/fwd_launch.cu'],
    include_dirs=[str(source / path) for path in
                  ('csrc', 'cutlass/include', 'cutlass/examples/common', 'cutlass/tools/util/include')],
    define_macros=[('TORCH_TARGET_VERSION', '0x020B000000000000ULL'), ('USE_CUDA', None)],
    py_limited_api=True,
    extra_compile_args={
        'cxx': ['-O3'],
        'nvcc': ['-O3', '--use_fast_math', '--expt-relaxed-constexpr', '--expt-extended-lambda',
                 '-gencode=arch=compute_90a,code=sm_90a'],
    },
)
setup(
    name='lmdeploy-flashkda',
    version='0.1+9d9e928e',
    packages=[],
    ext_modules=[extension],
    cmdclass={'build_ext': BuildExtension},
    options={'bdist_wheel': {'py_limited_api': 'cp310'}},
    license_files=['LICENSE', 'LICENSE-FlashKDA', 'LICENSE-CUTLASS'],
)
