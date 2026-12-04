# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.model_inputs import DPMeta, ModelInputs
from lmdeploy.pytorch.spec_decode.block_parallel import BlockDraftStepPlan, prepare_query


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('width', [3, 8])
@pytest.mark.parametrize('inactive', [False, True])
@pytest.mark.parametrize('graph', [False, True])
def test_dflash2_b3_b8_query_padding_write_isolation(monkeypatch, width, inactive, graph):
    """Exercise the actual pageable fill kernel, not just scratch table
    values."""
    from lmdeploy.pytorch.kernels.cuda.fill_kv_cache import fill_kv_cache

    monkeypatch.setattr(
        DPMeta, 'build',
        staticmethod(lambda n, counts: DPMeta(tp_sizes=list(counts), moe_tp_sizes=list(counts))))
    device = 'cuda'
    meta = DPMeta(tp_sizes=[width, width * 3], moe_tp_sizes=[width, width * 3],
                  dp_batches=[1, 3], dp_is_decoding=True,
                  block_plan=BlockDraftStepPlan((1, 3), (not inactive, True), True))
    inp = ModelInputs(
        input_ids=torch.zeros((1, width), dtype=torch.long, device=device),
        seq_length=torch.tensor([width], device=device),
        history_lengths=torch.full((1,), 63, dtype=torch.long, device=device),
        block_offsets=torch.tensor([[30, 31]], device=device),
        is_decoding=True, is_dummy=inactive,
        num_ignored_history=torch.zeros(1, dtype=torch.long, device=device),
        state_offsets=torch.tensor([8], device=device),
        max_q_seqlen=width, max_kv_seqlen=63 + width, sum_kv_seqlen=63 + width,
        target_position_ids=torch.arange(63, 63 + width, device=device)[None], dp_meta=meta)
    model = SimpleNamespace(backend_config=SimpleNamespace(eager_mode=False),
                            get_meta=lambda: SimpleNamespace(),
                            _get_capture_tokens=lambda n: 4, update_inputs=lambda x: x)
    proposer = SimpleNamespace(model=model, specdecode_config=SimpleNamespace(mask_token_id=99))
    cache = SimpleNamespace(cache_config=SimpleNamespace(
        block_size=64, kernel_block_size=64, num_reserved_gpu_blocks=0))
    query = prepare_query(proposer, inp, cache)
    # Dummy values deliberately differ; only real cache isolation is required.
    values = torch.arange(1, 5, device=device).repeat_interleave(width).to(torch.float16)
    keys = values[:, None, None].expand(-1, 1, 32).contiguous()
    key_cache = torch.full((40, 64, 1, 32), -123, dtype=torch.float16, device=device)
    starts = torch.arange(4, device=device) * width
    def fill():
        fill_kv_cache(keys, None, key_cache, None, starts, query.seq_length,
                      query.seq_length + query.history_lengths, width, query.block_offsets)

    if graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fill()
        torch.cuda.current_stream().wait_stream(stream)
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            fill()
        for _ in range(3):
            captured.replay()
    else:
        fill()
    expected = torch.full_like(key_cache, -123)
    if not inactive:
        expected[30, 63:] = 1
        expected[31, :width - 1] = 1
    # Block 0 is writable scratch, not a no-write sentinel. Dummy collisions
    # may change its contents, but cannot touch any other request's KV pages.
    torch.testing.assert_close(key_cache[1:], expected[1:], rtol=0, atol=0)
    assert query.block_offsets[0 if inactive else 1:].count_nonzero() == 0
    assert query.state_offsets.tolist() == ([-1] * 4 if inactive else [8, -1, -1, -1])
