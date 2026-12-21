# Copyright (c) OpenMMLab. All rights reserved.
"""GLM target preparation must preserve the shared DP graph contract."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lmdeploy.pytorch.backends.cuda.graph_runner.standard import StandardDecoderPiecewiseGraphRuntime
from lmdeploy.pytorch.consts import (
    GLM5_KDA_CONV_STATE,
    GLM5_KDA_RECURRENT_STATE,
    GLM5_KPOOL_TAIL_K_STATE,
    GLM5_KPOOL_TAIL_SCORE_STATE,
)
from lmdeploy.pytorch.models.glm5_next import Glm5NextForConditionalGeneration


@pytest.mark.parametrize(('dcp', 'target'), [(1, 'kv_b_proj'), (2, 'q_b_proj'), (2, 'kv_b_proj')])
def test_glm5_dcp_lora_targets(monkeypatch, dcp, target):
    from lmdeploy.pytorch.adapter import adapter
    from lmdeploy.pytorch.models import glm5_next

    monkeypatch.setattr(glm5_next, 'get_dcp_world_rank', lambda: (dcp, 0))
    loaded = []
    monkeypatch.setattr(adapter, 'load_lora_weights', lambda model, weights, adapter_id: loaded.extend(weights))
    model = SimpleNamespace(mega_moe=None)
    weights = [(f'base_model.model.layers.3.self_attn.{name}.lora_A.weight', torch.empty(1))
               for name in ('o_proj', target)]
    if dcp > 1 and target == 'kv_b_proj':
        with pytest.raises(ValueError, match='DCP.*kv_b_proj'):
            Glm5NextForConditionalGeneration.load_lora_weights(model, iter(weights), 1)
        assert not loaded
    else:
        Glm5NextForConditionalGeneration.load_lora_weights(model, iter(weights), 1)
        assert loaded == weights


def test_mixed_decode_reuses_prefill_graph_key():
    model = Glm5NextForConditionalGeneration.__new__(Glm5NextForConditionalGeneration)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=0)
    model.ctx_mgr = SimpleNamespace(build_ctx=SimpleNamespace(num_spec_tokens=5))
    state_names = (GLM5_KDA_CONV_STATE, GLM5_KDA_RECURRENT_STATE,
                   GLM5_KPOOL_TAIL_K_STATE, GLM5_KPOOL_TAIL_SCORE_STATE)
    context = SimpleNamespace(
        named_state_caches={name: torch.empty(1, 0) for name in state_names},
        input_ids=torch.zeros(1, 6, dtype=torch.long), position_ids=torch.arange(6)[None],
        input_multimodals=None, input_embeddings=None, input_embedding_indexing=None,
        attn_metadata=None, state_offsets=None, is_decoding=False, global_is_decoding=lambda: False,
        enable_microbatch=False, local_adapter_ids=None, is_dummy=False)
    runtime = StandardDecoderPiecewiseGraphRuntime(model, max_capture_tokens=6)
    prefill = model.prepare_inputs_for_generation([], context=context)
    key = runtime.get_piecewise_graph_descriptor(context, prefill)
    assert key is not None
    context.is_decoding = True
    mixed = model.prepare_inputs_for_generation([], context=context)
    assert runtime.get_piecewise_graph_descriptor(context, mixed) == key
    context.global_is_decoding = lambda: True
    decode = model.prepare_inputs_for_generation([], context=context)
    assert not decode['return_input_embeds']
