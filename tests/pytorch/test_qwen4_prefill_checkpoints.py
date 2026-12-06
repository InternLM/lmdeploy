# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest

from lmdeploy.pytorch import qwen4_prefill


@pytest.mark.parametrize('lengths,histories,steps,selected,interval,starts,rows', [
    ([4147], [0], (4096,), (4096,), 4096, [0, 1], [0]),
    ([650, 575, 65], [64, 0, 0], (576, 512, 64), (576, 512, 0), 512, [0, 1, 2, 2], [0, 1]),
    ([512, 547], [0, 0], (448, 512), (0, 512), 512, [0, 1, 2], [-1, 1]),
    ([64, 115, 601], [0, 64, 0], (64, 128, 0), (64, 0, 0), 0, None, None),
    ([128, 547], [0, 64], (128, 576), (128, 576), 512, [0, 0, 1], [1]),
])
def test_qwen4_periodic_checkpoint_plan(monkeypatch, lengths, histories, steps, selected, interval, starts, rows):
    monkeypatch.setattr(qwen4_prefill, '_supports_periodic_checkpoints', lambda: True)
    planned, periodic = qwen4_prefill.plan_qwen4_prefill_checkpoints(lengths, histories, steps, is_chunk=False)
    assert planned == selected
    if interval:
        assert periodic['checkpoint_interval'] == interval
        assert periodic['checkpoint_cu_starts'].tolist() == starts
        assert periodic['checkpoint_requests'].tolist() == rows
    else:
        assert not periodic


@pytest.mark.parametrize('length,is_chunk,expected', [(115, False, (64,)), (547, True, (64,)), (547, False, (0,))])
def test_qwen4_optional_export_does_not_request_a_different_prefill_backend(monkeypatch, length, is_chunk, expected):
    monkeypatch.setattr(qwen4_prefill, '_supports_periodic_checkpoints', lambda: False)
    assert qwen4_prefill.plan_qwen4_prefill_checkpoints([length], [0], (64,), is_chunk=is_chunk) == (expected, {})


@pytest.mark.parametrize('lengths,restores,use_indexed', [
    ([45], (True,), True),
    ([45], (False,), False),
    ([20, 25], (True, True), True),
    ([20, 25], (True, False), False),
    ([51], (True,), False),
])
def test_qwen4_short_indexed_restore_dispatch(monkeypatch, lengths, restores, use_indexed):
    monkeypatch.setattr(qwen4_prefill, 'hopper_chunk_gdn', lambda: object())
    _, options, _ = qwen4_prefill.plan_qwen4_prefill_dispatch(
        lengths, [64] * len(lengths), (0,) * len(lengths), is_chunk=False, indexed_restores=restores)
    assert options['use_indexed_gdn'] is use_indexed


@pytest.mark.parametrize('use_mrope,is_chunk,native', [(False, False, False), (True, True, False), (True, False, True)])
def test_qwen4_medium_prefill_checkpoint_matches_model_dispatch(monkeypatch, use_mrope, is_chunk, native):
    monkeypatch.setattr(qwen4_prefill, 'hopper_chunk_gdn', lambda: object())
    monkeypatch.setattr(qwen4_prefill, '_supports_periodic_checkpoints', lambda: True)
    context = SimpleNamespace(model_config=SimpleNamespace(use_mrope=use_mrope), is_chunk=is_chunk)
    tokens = qwen4_prefill.qwen4_prefill_tokens(context)
    prefill_tokens = (qwen4_prefill.MULTIMODAL_PREFILL_TOKENS if use_mrope else qwen4_prefill.LONG_PREFILL_TOKENS)
    planned, options, indexed = qwen4_prefill.plan_qwen4_prefill_dispatch(
        [115], [0], (64,), is_chunk=is_chunk, indexed_restores=(), prefill_tokens=prefill_tokens)
    assert (115 in tokens) == native
    assert planned == (64,) and indexed is not native
    assert options.get('checkpoint_interval') == (64 if native else None)
