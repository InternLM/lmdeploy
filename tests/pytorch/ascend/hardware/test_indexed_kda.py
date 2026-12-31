# Copyright (c) OpenMMLab. All rights reserved.
"""Exercise the shared GLM cursor with native AscendC state consumers."""
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.backends.ascend.kda import AscendKdaImpl
from lmdeploy.pytorch.compact_state import SSMPrefillMetadata, SSMStateCursor, SSMStateMetadata
from lmdeploy.pytorch.kernels.cuda.compact_state import stage_compact_state_ids


@pytest.mark.parametrize('width', [2, 3, 4, 8])
def test_indexed_kda_prefill_restore_and_verify(width):
    torch.manual_seed(31)
    impl = AscendKdaImpl()

    def ids(rows):
        return torch.tensor(rows, device='npu', dtype=torch.long)

    def rand(*shape):
        return torch.randn(*shape, device='npu', dtype=torch.bfloat16)

    # Two layers of a packed unit, including one row for convolution/padding.
    pool = torch.zeros(16, 3, 8, 128, 128, device='npu')
    conv = pool[:, 0].view(torch.bfloat16).flatten(1)[:, :3 * 3072].view(16, 3, 3072)
    rec = pool[:, 2]
    weight = torch.randn(3072, 1, 4, device='npu') / 4
    args = weight, None, torch.zeros(8, device='npu'), torch.zeros(1024, device='npu')
    length = 67 + width
    x, gate, beta = rand(1, length, 3072), rand(1, length, 1024), rand(1, length, 8)
    cursor = SSMStateCursor(4, 'npu')
    request = ids([1])

    def run(start, end, table, prefill=None):
        length = end - start
        meta = SimpleNamespace(state_ids=request, is_decoding=False, is_multi_token_decoding=prefill is None,
                               cu_seqlens=ids([0, length]).int(), kda_cu_seqlens=[0, length],
                               ssm_state_meta=table, ssm_prefill_meta=prefill)
        return impl.forward(x[:, start:end], gate[:, start:end], beta[:, start:end], *args, conv, rec, meta,
                            8, 128, -5.)

    def bind(length, unit, source=None, checkpoint=None):
        plan = SSMPrefillMetadata.from_lengths([length], [0 if source is None else 64],
                                              checkpoint_ids=[checkpoint] if checkpoint else None,
                                              checkpoint_offsets=[64] if checkpoint else None).to_device('npu')
        bank = SSMStateMetadata(ids([[unit] + [-1] * (width - 1)]), ids([-1]), ids([[-1]]), partial_bank=True)
        table = cursor.bind(bank, request, ids([0 if source is None else 64]),
                            ids([source]) if source else None, prefill=plan)
        return table, plan

    # AscendC produces FP32 checkpoints at forward boundaries. Compare
    # continuing from a private output with a hit on a frozen checkpoint.
    table, plan = bind(64, 2)
    prefix = run(0, 64, table, plan)
    table, plan = bind(3, 2, source=2)
    expected_suffix = run(64, 67, table, plan)

    table, plan = bind(64, 3, checkpoint=5)
    assert table.output_state_ids.item() == 5
    torch.testing.assert_close(run(0, 64, table, plan), prefix, rtol=0, atol=0)
    frozen = pool[5].clone()
    torch.testing.assert_close(conv[5], x[0, 61:64], rtol=0, atol=0)
    table, plan = bind(3, 4, source=5)
    torch.testing.assert_close(run(64, 67, table, plan), expected_suffix, rtol=0, atol=0)
    torch.testing.assert_close(pool[4], pool[2], rtol=0, atol=0)

    pending = cursor.advance(table, request, ids([1]), width=width)
    padding = [-1] * width
    assert pending.output_state_ids.tolist() == [padding]
    extra = list(range(7, 7 + width - 1))
    outputs = [*extra, 4]
    decode = cursor.rebind(pending, ids([[4, *extra]]))
    assert decode.output_state_ids.tolist() == [outputs]
    staged = SSMStateMetadata(ids([[0] * width] * 2), ids([0, 0]), ids([[0] * width] * 2))
    stage_compact_state_ids(decode, staged)
    assert staged.output_state_ids.tolist() == [outputs, padding]

    # Compare all speculative outputs with the original ring at history 67.
    ring = torch.zeros(2, width, 8, 128, 128, device='npu')
    ring[1, 67 % width].copy_(rec[4])
    history = ids([67]).int()
    old_conv = rand(2, width + 3, 3072)
    for t in range(63, 67):
        old_conv[1, t % (width + 3)].copy_(x[0, t])
    meta = SimpleNamespace(is_decoding=False, is_multi_token_decoding=True, cache_seqlens=history,
                           state_ids=request, conv_state_indices=request.int(), max_q_seq_len=width,
                           cu_seqlens=ids([0, width]).int())
    # The ring convolution updates its input in place.
    expected = impl.forward(x[:, 67:].clone(), gate[:, 67:], beta[:, 67:], *args, old_conv, ring, meta, 8, 128, -5.)
    actual = run(67, length, decode)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    for step, unit in enumerate(outputs):
        torch.testing.assert_close(rec[unit], ring[1, (68 + step) % width], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(conv[unit], x[0, 65 + step:68 + step], rtol=0, atol=0)
    assert cursor.advance(decode, request, ids([2])).input_state_ids.item() == outputs[1]
    torch.testing.assert_close(pool[5], frozen, rtol=0, atol=0)
    assert not pool[0].any()
