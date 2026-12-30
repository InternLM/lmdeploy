# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace as NS

import pytest
import torch

from lmdeploy.pytorch.spec_decode.swa import PAGE, PAGES, WINDOW, remap


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('heads', [4, 8])
@pytest.mark.parametrize('width', [6, 8])
def test_fa3_private_ring(heads, width):
    """Compare full logical page lookup and rebased ring using the production
    FA3 entry."""
    from lmdeploy.pytorch.third_party.flash_attn_interface import flash_attn_with_kvcache

    torch.manual_seed(5330)
    opts = dict(device='cuda', dtype=torch.bfloat16)
    for start in [1, 2047, 2048, 2175, 16383, 131071, 1048400]:
        b = 8
        h = start + torch.arange(b, device='cuda')
        slots = torch.arange(1, b + 1, device='cuda')
        local = remap(NS(max_q_seqlen=width, history_lengths=h, target_position_ids=None,
                         clone=lambda **kw: NS(**kw)), slots)
        # Aliasing only the invisible pages avoids allocating 1M payloads.
        full = torch.zeros((b, (start + b + 8 + PAGE - 1) // PAGE), device='cuda', dtype=torch.int32)
        # Translate only pages visible to the sliding query.
        for j in range(b):
            p = max(0, start + j - WINDOW) // PAGE
            n = full.size(1) - p
            full[j, p:] = local.block_offsets[j, :n]
        q = torch.randn((b, width, heads * 4, 128), **opts)
        k, v = (torch.randn(((b + 1) * PAGES, PAGE, heads, 128), **opts) for _ in range(2))

        def run(table, hist):
            return flash_attn_with_kvcache(
                q,
                k,
                v,
                cache_seqlens=(hist + width).int(),
                page_table=table,
                max_seqlen_q=width,
                causal=False,
                window_size=(2047, 2047),
            )

        ref = run(full, h)
        out = run(local.block_offsets, local.history_lengths)
        print(heads, start, (out - ref).abs().max().item(), (out.float() - ref).abs().mean().item())
        torch.testing.assert_close(ref, out, atol=0.004, rtol=0.01)
