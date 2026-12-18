# Copyright (c) OpenMMLab. All rights reserved.
"""Check speculative ordering, including BF16 ties, against torch.sort."""
import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
                    reason='requires SM90')
@pytest.mark.parametrize('n', [65536, 65537, 154880, 163840])
def test_spec_sort_bf16_bits_and_tie_order(n):
    from lmdeploy.pytorch.kernels.cuda.spec_topp import _supports_sort

    if not _supports_sort():
        pytest.skip('requires the supported radix implementation')
    from lmdeploy.pytorch.kernels.cuda.spec_sort import sort_bf16_rows

    gen = torch.Generator(device='cuda').manual_seed(157)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        bits = torch.randint(-32768, 32768, (6, n), device='cuda', generator=gen, dtype=torch.int16)
        values = bits.view(torch.bfloat16)
        bits[0, :65536] = torch.arange(-32768, 32768, device='cuda', dtype=torch.int16)
        values[1].fill_(-torch.inf)
        values[2].zero_()
        values[2, ::2] = -0.
        values[3].normal_(generator=gen).round_()
        # In descending sort, negative NaNs and last-tile padding may
        # share a 0xff digit. A padding entry must never displace real data.
        bits[4].fill_(-1)
        bits[4, ::3] = -2
        sort_bf16_rows(values)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result, indices = sort_bf16_rows(values)
        for _ in range(3):
            bits[5].random_(-32768, 32768, generator=gen)
            original = bits.clone()
            expected, order = values.sort(dim=-1, descending=True)
            graph.replay()
            assert torch.equal(bits, original)
            assert torch.equal(result.view(torch.int16), expected.view(torch.int16))
            assert indices.dtype == torch.int32
            assert torch.equal(indices.long(), order)
