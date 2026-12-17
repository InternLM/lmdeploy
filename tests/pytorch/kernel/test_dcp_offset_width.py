# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch


def _ttirs(kernel):
    ttirs = []
    for entry in getattr(kernel, 'device_caches', {}).values():
        cache = entry[0] if isinstance(entry, tuple) else entry
        if not isinstance(cache, dict):
            continue
        for compiled in cache.values():
            ttir = getattr(compiled, 'asm', {}).get('ttir')
            if ttir:
                ttirs.append(ttir)
    return ttirs


def _row_head_offset_muls(ttir):
    return [
        line for line in ttir.splitlines()
        if 'arith.muli' in line and ('%row' in line or '%head' in line)
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_dcp_attention_offset_products_are_int64():
    from lmdeploy.pytorch.kernels.cuda.dcp import (
        _correct_dcp_attention_output_kernel,
        _merge_attention_states_kernel,
        correct_dcp_attention_output,
        merge_attention_states,
    )

    output = torch.randn(2, 2, 8, dtype=torch.bfloat16, device='cuda')
    lse = torch.randn(2, 2, dtype=torch.float32, device='cuda')
    merged, merged_lse = merge_attention_states(output, lse, output, lse)
    assert merged.shape == output.shape
    assert merged_lse.shape == lse.shape

    local_output = torch.randn(2, 2, 8, dtype=torch.bfloat16, device='cuda')
    gathered_lse = torch.randn(2, 2, 2, dtype=torch.float32, device='cuda')
    corrected = correct_dcp_attention_output(local_output, gathered_lse, dcp_rank=0)
    assert corrected.shape == (2, 2, 8)

    for kernel in (_merge_attention_states_kernel, _correct_dcp_attention_output_kernel):
        ttirs = _ttirs(kernel)
        assert ttirs, f'no TTIR cached for {kernel.__name__}'
        muls = [line for ttir in ttirs for line in _row_head_offset_muls(ttir)]
        assert muls, f'no row/head offset products found in {kernel.__name__}'
        narrow = [line.strip() for line in muls if ': i64' not in line]
        assert not narrow, f'{kernel.__name__} keeps 32-bit row/head offset products: {narrow}'
