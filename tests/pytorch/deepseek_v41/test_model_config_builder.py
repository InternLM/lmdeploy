# Copyright (c) OpenMMLab. All rights reserved.
"""V4.1 target and bundled draft cache schema."""

from types import SimpleNamespace

from lmdeploy.pytorch.configurations.deepseek_v41 import DeepseekV41ModelConfigBuilder


def _text():
    return dict(model_type='deepseek_v41_text',
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=1,
                hidden_size=16,
                head_dim=8,
                sliding_window=16,
                vocab_size=100,
                compress_ratios=[0, 2, 2, 1, 0, 0, 0],
                kv_source_layer_ids=[1, 3],
                index_source_layer_ids=[1, 3],
                candidate_source_layer_id=-1,
                engram_layer_ids=[],
                engram_num_embeddings=[],
                num_nextn_predict_layers=3,
                dspark_block_size=5,
                dspark_target_layer_ids=[1, 2, 3])


def test_target_config_reserves_only_ratio_two_partial_state():
    hf = SimpleNamespace(model_type='deepseek_v41', text_config=_text(), bos_token_id=0, eos_token_id=1)
    result = DeepseekV41ModelConfigBuilder.build(hf)
    assert result.num_layers == 4
    assert result.llm_config.hidden_size == 16
    assert result.state_cache_specs[0].layer_ids == [1]
    assert not result.use_standard_kv_cache


def test_draft_config_has_no_target_partial_state():
    hf = SimpleNamespace(**{**_text(), 'model_type': 'deepseek_v41_draft',
                            'num_hidden_layers': 3, 'bos_token_id': 0, 'eos_token_id': 1})
    result = DeepseekV41ModelConfigBuilder.build(hf)
    assert result.num_layers == 3
    assert len(result.state_cache_specs) == 0
