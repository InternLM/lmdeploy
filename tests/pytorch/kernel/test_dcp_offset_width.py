# Copyright (c) OpenMMLab. All rights reserved.
import re

import pytest
import torch

_SSA_VALUE = re.compile(r'%[A-Za-z0-9_$.]+')
_LOCATION = re.compile(r'\s+loc\(.*\)$')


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


def _pid_derived_offset_muls(ttir):
    derived = set()
    muls = []
    for raw in ttir.splitlines():
        line = raw.strip()
        if not line.startswith('%') or ' = ' not in line:
            continue
        result, rhs = line.split(' = ', 1)
        result = result.strip()
        rhs = _LOCATION.sub('', rhs).strip()
        op = rhs.split(' ', 1)[0]
        head, _, tail = rhs.partition(' : ')
        if op == 'tt.get_program_id':
            derived.add(result)
            continue
        operands = _SSA_VALUE.findall(head)
        if any(operand in derived for operand in operands):
            derived.add(result)
            if op == 'arith.muli':
                result_type = tail.split(' to ')[-1].split(',')[0].strip()
                muls.append((line, result_type))
    return muls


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
        muls = [mul for ttir in ttirs for mul in _pid_derived_offset_muls(ttir)]
        assert muls, f'no program-id offset products found in {kernel.__name__}'
        narrow = [line for line, result_type in muls if result_type != 'i64']
        assert not narrow, f'{kernel.__name__} keeps 32-bit program-id offset products: {narrow}'
