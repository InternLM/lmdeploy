# Copyright (c) OpenMMLab. All rights reserved.
"""Check the installed native and SM90 providers, in the given import order."""
import sys
from importlib import import_module
from importlib.metadata import distribution

import torch


def main():
    native = 'deep_gemm'
    mega = 'deep_gemm_mega'
    apis = {
        native: ('fp8_mqa_logits', 'fp8_paged_mqa_logits'),
        mega: ('fp8_fp4_mega_moe', 'get_block_m_for_mega_moe', 'get_symm_buffer_for_mega_moe',
               'transform_fp8_block_sf_for_sm90_mega_moe', 'transform_weights_for_mega_moe',
               'sm90_fp8_grouped_gate_up'),
    }
    order = sys.argv[1:]
    if sorted(order) != [native, mega]:
        raise ValueError('Pass both provider names in the desired import order.')
    for name in order:
        module = import_module(name)
        for api in apis[name]:
            if not callable(getattr(module, api)):
                raise TypeError(f'{name}.{api} is not callable')

    # Check pip ownership as well as Python imports: uninstalling MegaMoE must
    # not remove files needed by the native KPool backend.
    files = distribution('deep-gemm-mega').files or ()
    required = ('_C_extension*.so', 'include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh',
                'include/cute/tensor.hpp', 'include/cutlass/cutlass.h')
    if any(path.parts[0] == native for path in files):
        raise RuntimeError('MegaMoE wheel owns files inside the native package.')
    for pattern in required:
        if not any(path.match(f'{mega}/{pattern}') and path.locate().is_file() for path in files):
            raise RuntimeError(f'Missing installed MegaMoE file: {pattern}')
    if not callable(torch.ops.deep_gemm_mega.sm90_fp8_grouped_gate_up):
        raise RuntimeError('Missing interleaved FC1 Torch operator.')


if __name__ == '__main__':
    main()
