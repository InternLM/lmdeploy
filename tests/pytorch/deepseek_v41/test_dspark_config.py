# Copyright (c) OpenMMLab. All rights reserved.
"""Bundled DeepSeek-V4.1 DSpark scheduler configuration."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from lmdeploy.pytorch.spec_decode.dspark_utils import (
    parse_dspark_config,
    prepare_dspark_hf_config,
    validate_dspark_target_config,
)


def _config():
    return SimpleNamespace(model_type='deepseek_v41',
                           architectures=['DeepseekV41ForCausalLM'],
                           bos_token_id=0,
                           eos_token_id=1,
                           quantization_config={'quant_method': 'fp8'},
                           text_config=dict(model_type='deepseek_v41_text',
                                            num_hidden_layers=4,
                                            hidden_size=16,
                                            vocab_size=100,
                                            num_attention_heads=4,
                                            num_key_value_heads=1,
                                            compress_ratios=[0, 2, 2, 1, 0, 0, 0],
                                            kv_source_layer_ids=[1, 3],
                                            index_source_layer_ids=[1, 3],
                                            candidate_source_layer_id=-1,
                                            engram_layer_ids=[],
                                            engram_num_embeddings=[],
                                            num_nextn_predict_layers=3,
                                            dspark_block_size=5,
                                            dspark_noise_token_id=99,
                                            dspark_target_layer_ids=[1, 2, 3],
                                            dspark_markov_rank=8))


def test_bundled_v41_config_reuses_existing_dspark_protocol():
    draft = prepare_dspark_hf_config(deepcopy(_config()))
    resolved = parse_dspark_config(draft, num_speculative_tokens=5, target_num_layers=4)
    assert draft.architectures == ['DeepseekV41DSparkModel']
    assert draft.num_hidden_layers == 3
    assert resolved.target_layer_ids == (1, 2, 3)
    assert resolved.mask_token_id == 99
    assert resolved.draft_query_len == 5
    assert resolved.verify_block_len == 6
    assert resolved.enable_confidence_head
    validate_dspark_target_config(draft, _config(), resolved)


def test_bundled_v41_rejects_longer_draft_request():
    draft = prepare_dspark_hf_config(_config())
    with pytest.raises(ValueError, match='capacity'):
        parse_dspark_config(draft, num_speculative_tokens=6, target_num_layers=4)
