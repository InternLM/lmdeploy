# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace as NS

import pytest
import torch

from lmdeploy.pytorch.spec_decode.swa import PAGE, PAGES, WINDOW, WindowRow, materialize, plan_cow


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('offset', [0, 1, 8, 63])
def test_cow_restore_private_wrap(offset):
    # End of the private physical ring; write 512 rows across the wrap.
    a = (2 * PAGES - 1) * PAGE + offset
    b = a + 512
    pages = {i: 2 * PAGES + i % PAGES for i in range((a-WINDOW)//PAGE, (a+PAGE-1)//PAGE)}
    row = plan_cow(WindowRow(1, a, b, source=2), None, NS(aliases={}), NS(pages=pages), None)
    buf = torch.full((3 * PAGES, 10, PAGE, 4, 128), -1., device='cuda', dtype=torch.bfloat16)
    buf[2 * PAGES:].normal_()
    old = buf[2 * PAGES:].clone()
    cache = [(buf[:, i], buf[:, i+1]) for i in range(0, 10, 2)]
    attn = NS(apply_k_norm=lambda x: x, apply_k_rope=lambda k, pos: k)
    model = NS(layers=[NS(self_attn=attn)] * 5,
               context_kv_project=lambda hidden, pos: (hidden @ buf.new_ones((hidden.size(1), 5120)), pos))
    h = buf.new_ones((512, 1))
    materialize(model, cache, h, torch.arange(a, b, device='cuda'), (row,))
    assert torch.equal(old, buf[2 * PAGES:])
    if offset:
        assert torch.equal(buf[2 * PAGES - 1, :, :offset], old[-1, :, :offset])
    pos = torch.arange(a, b, device='cuda')
    assert torch.all(buf[PAGES + (pos // PAGE) % PAGES, :, pos % PAGE] == 1)
    assert torch.all(buf[:PAGES] == -1)
