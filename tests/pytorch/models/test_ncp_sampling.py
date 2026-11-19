# Copyright (c) OpenMMLab. All rights reserved.
import asyncio

import pytest
import torch

from lmdeploy.pytorch.engine.logits_process import SamplingInputs
from lmdeploy.pytorch.models.ncp.sampling import NCPLogitsProcessor


@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason='NCP sampling requires CUDA')
@pytest.mark.parametrize(
    ('batch', 'kept', 'expected'),
    [(1, [17, 66], [66]), (8, [3, 17], [17, 3, 17, 3, 17, 3, 17, 17])],
)
def test_seeded_ncp_top_p_boundary(batch, kept, expected):
    """Pinned outputs from vLLM-NCP df58d359 on H200, including a tie at the
    cutoff."""
    from lmdeploy.pytorch.kernels.cuda.ncp.sampling import filter_top_k_top_p
    device = 'cuda'
    scores = torch.full((batch, 256), -20, dtype=torch.bfloat16, device=device)
    scores[:, [3, 17, 66, 110, 182]] = scores.new_tensor(
        [32., 32., 32., 30., 29.])
    rows = torch.arange(batch, device=device)
    inputs = SamplingInputs(temperature=torch.full((batch, ),
                                                   0.6,
                                                   device=device),
                            random_seeds=42 + rows + (rows % 2) * (1 << 32),
                            random_offsets=torch.full_like(rows, 513),
                            max_top_k=0,
                            top_p=torch.full((batch, ), 0.6, device=device),
                            logits_processors=[None] * batch,
                            max_num_logprobs=-1)
    proc = NCPLogitsProcessor(inputs)
    processed, _ = asyncio.run(proc(scores))
    assert processed.dtype == torch.float32
    assert processed[0, 3].item() == pytest.approx(53.33333206)
    mask = filter_top_k_top_p(processed.clone(), None, inputs.top_p).isfinite()
    assert mask[0].nonzero().flatten().tolist() == kept
    assert proc.sampling(processed).tolist() == expected
