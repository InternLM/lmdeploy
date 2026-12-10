# Copyright (c) OpenMMLab. All rights reserved.
"""Exercise Engram history through the engine's actual input transitions."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync
from lmdeploy.pytorch.model_inputs import ModelInputs, ModelInputsDelta
from lmdeploy.pytorch.strategies.ar.model_inputs import (
    ARModelInputsStrategy,
    get_model_inputs_next_decoding,
    index_select_model_inputs,
    merge_model_inputs,
)
from lmdeploy.pytorch.strategies.ar_spec.step_inputs import _reindex_model_inputs_arspec
from lmdeploy.pytorch.strategies.base.model_inputs import make_dummy_inputs


def _prefill():
    return ModelInputs(input_ids=torch.tensor([[10, 11, 12, 13, 20]]),
                       seq_length=torch.tensor([4, 1]), history_lengths=torch.tensor([3, 2]),
                       block_offsets=torch.zeros(2, 1, dtype=torch.long),
                       is_decoding=False, num_ignored_history=torch.zeros(2, dtype=torch.long),
                       max_q_seqlen=4, max_kv_seqlen=7, sum_kv_seqlen=10,
                       engram_history_ids=torch.tensor([[1, 2, 3], [-1, 4, 5]]))


@pytest.mark.parametrize('width', [1, 3])
def test_prefill_decode_merge_reindex_and_rejection(width):
    inputs = _prefill()
    decode = get_model_inputs_next_decoding(inputs, torch.arange(30, 30 + 2 * width)[None], width, None)
    assert decode.engram_history_ids is not None
    assert decode.engram_history_ids.tolist() == [[11, 12, 13], [4, 5, 20]]
    merged = merge_model_inputs(decode, decode)
    # Keep two nonadjacent requests, in their existing order.
    indices = torch.tensor([1, 2])
    if width == 1:
        selected = index_select_model_inputs(merged, indices)
    else:
        delta = ModelInputsDelta(block_offsets=None, indices=indices, indice_cpu=indices.numpy(),
                                 max_q_seqlen=None, max_kv_seqlen=None, sum_kv_seqlen=None)
        selected = _reindex_model_inputs_arspec(merged, delta, width - 1)
    assert selected.engram_history_ids.tolist() == [[4, 5, 20], [11, 12, 13]]
    stepped = selected.step(torch.tensor([[40, 41]]), torch.tensor([1, 1]))
    assert stepped.engram_history_ids.tolist() == [[5, 20, 30 + width], [12, 13, 30]]
    assert inputs.engram_history_ids.tolist() == [[1, 2, 3], [-1, 4, 5]]


def test_dummy_history_uses_dead_tokens_only_for_v41():
    strategy = ARModelInputsStrategy()
    for model_type in ('deepseek_v41', 'unrelated'):
        config = SimpleNamespace(states_shapes=[((4, 4), torch.float32)], use_mrope=False,
                                 hf_config=SimpleNamespace(model_type=model_type))
        meta = strategy.create_make_dummy_meta(config)
        dummy = make_dummy_inputs(2, 3, False, meta=meta)
        assert dummy.state_offsets.tolist() == [-1, -1]
        if model_type == 'deepseek_v41':
            assert dummy.engram_history_ids is not None
            assert dummy.engram_history_ids.tolist() == [[-1] * 3] * 2
        else:
            assert dummy.engram_history_ids is None


def test_long_context_builder_uses_preceding_prompt_tokens():
    maker = InputsMakerAsync.__new__(InputsMakerAsync)
    maker.config = SimpleNamespace(use_deepseek_v41=True, is_ssm=True, use_mrope=False,
                                   device_type='cuda')
    maker.executor = SimpleNamespace(device_type='cuda')
    maker.scheduler = SimpleNamespace(get_block_tables=lambda messages: [np.array([0])])
    maker._map_to_kernel_block_offsets = lambda offsets: offsets
    maker._set_adapter_ids = lambda *args: None
    seq = SimpleNamespace(token_ids=np.array([14, 15, 16]), history_ids=np.array([10, 11, 12, 13]),
                          num_history_ids=4, num_ignored_history=0, model_meta=None,
                          prefill_input_shift=0, logical_state=0, logprob_start_pos=-1)
    inputs = maker.create_model_inputs_long_context(seq, 2)
    assert inputs.engram_history_ids is not None
    assert inputs.engram_history_ids.tolist() == [[11, 12, 13]]
    decode = get_model_inputs_next_decoding(inputs, torch.tensor([17]), 1, None)
    assert decode.engram_history_ids.tolist() == [[13, 14, 15]]
