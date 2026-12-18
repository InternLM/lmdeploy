# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.config import ModelConfig, QuantizationConfig


def _make_qwen35_awq_hf_config(*, modules_to_not_convert=None, quant_method='awq', dtype='bfloat16'):
    text_config = SimpleNamespace(
        model_type='qwen3_5_text',
        hidden_size=2560,
        intermediate_size=6912,
        num_hidden_layers=4,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        vocab_size=248320,
        bos_token_id=248044,
        eos_token_id=248044,
        max_position_embeddings=262144,
        layer_types=['linear_attention', 'linear_attention', 'linear_attention', 'full_attention'],
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_value_heads=32,
        linear_num_key_heads=16,
        linear_conv_kernel_dim=4,
        attn_output_gate=True,
        dtype=dtype,
    )
    qcfg = None
    if quant_method is not None:
        qcfg = {
            'quant_method': quant_method,
            'bits': 4,
            'group_size': 128,
            'version': 'gemm',
            'zero_point': True,
            'modules_to_not_convert': list(modules_to_not_convert or []),
        }
    return SimpleNamespace(
        model_type='qwen3_5',
        architectures=['Qwen3_5ForConditionalGeneration'],
        text_config=text_config,
        quantization_config=qcfg,
    )


def test_awq_ignore_dot_boundary_matching():
    rules = ['visual', 'linear_attn', 'self_attn', 'model.language_model.layers.0.', 'model.layers.1', 'mtp']
    qcfg = QuantizationConfig.from_config(SimpleNamespace(quantization_config={
        'quant_method': 'awq',
        'bits': 4,
        'group_size': 128,
        'modules_to_not_convert': rules,
    }))
    # Ignored modules
    assert qcfg.get_quant_method('model.visual.blocks.0.mlp.linear_fc1') is None
    assert qcfg.get_quant_method('model.language_model.layers.1.linear_attn.in_proj_qkv') is None
    assert qcfg.get_quant_method('model.language_model.layers.3.self_attn.qkv_proj') is None
    assert qcfg.get_quant_method('model.language_model.layers.0.mlp.gate_up_proj') is None
    assert qcfg.get_quant_method('model.layers.1.mlp.down_proj') is None
    assert qcfg.get_quant_method('mtp.layers.0.mlp.gate_up_proj') is None
    assert qcfg.get_quant_method('model.language_model.layers.2.input_layernorm', module_kind='norm') is None

    # Quantized modules (no substring false positives on layer index or partial names)
    assert qcfg.get_quant_method('model.language_model.layers.1.mlp.gate_up_proj') == 'awq'
    assert qcfg.get_quant_method('model.language_model.layers.10.mlp.gate_up_proj') == 'awq'
    assert qcfg.get_quant_method('model.layers.10.mlp.down_proj') == 'awq'
    assert qcfg.get_quant_method('model.language_model.layers.2.mlp.down_proj') == 'awq'


def test_awq_ignore_reverse_fqn_rule():
    qcfg = QuantizationConfig.from_config(SimpleNamespace(quantization_config={
        'quant_method': 'awq',
        'bits': 4,
        'group_size': 128,
        'modules_to_not_convert': ['model.layers.10.mlp.gate_proj'],
    }))
    # Strict ancestor matches; bare leaf names and partial layer indices do not.
    assert qcfg.get_quant_method('model.layers.10.mlp') is None
    assert qcfg.get_quant_method('gate_proj') == 'awq'
    assert qcfg.get_quant_method('model.layers.1') == 'awq'
    assert qcfg.get_quant_method('down_proj') == 'awq'


@pytest.mark.parametrize('enable_replayssm', [False, True])
def test_qwen35_awq_config_syncs_fp16_states_and_aliases_layers(monkeypatch, enable_replayssm):
    from lmdeploy.pytorch import envs

    monkeypatch.setattr(envs, 'fp32_mamba_ssm_dtype', False)
    original_rules = ['visual', 'linear_attn', 'self_attn', 'model.layers.0.', 'mtp']
    hf_cfg = _make_qwen35_awq_hf_config(modules_to_not_convert=original_rules)
    original_qcfg_dict = hf_cfg.quantization_config
    model_cfg = ModelConfig.from_hf_config(hf_cfg, dtype='auto', device_type='cuda',
                                           enable_replayssm=enable_replayssm)

    assert model_cfg.dtype == torch.float16
    for _, state_dtype in model_cfg.states_shapes:
        assert state_dtype != torch.bfloat16
    for spec in model_cfg.state_cache_specs:
        assert spec.dtype != torch.bfloat16

    qcfg = QuantizationConfig.from_config(hf_cfg)
    assert 'model.language_model.layers.0.' in qcfg.ignored_layers
    assert qcfg.get_quant_method('model.language_model.layers.0.mlp.gate_up_proj') is None
    assert qcfg.get_quant_method('model.language_model.layers.1.mlp.gate_up_proj') == 'awq'
    # Neither the caller's original dict nor list is mutated in place.
    assert 'model.language_model.layers.0.' not in original_rules
    assert original_qcfg_dict['modules_to_not_convert'] == original_rules


def test_qwen35_awq_preserves_fp32_ssm_dtype(monkeypatch):
    from lmdeploy.pytorch import envs

    monkeypatch.setattr(envs, 'fp32_mamba_ssm_dtype', True)
    hf_cfg = _make_qwen35_awq_hf_config()
    model_cfg = ModelConfig.from_hf_config(hf_cfg, dtype='auto', device_type='cuda')

    assert model_cfg.dtype == torch.float16
    assert model_cfg.states_shapes[0][1] == torch.float16
    assert model_cfg.states_shapes[1][1] == torch.float32
    assert model_cfg.state_cache_specs[0].dtype == torch.float16
    assert model_cfg.state_cache_specs[1].dtype == torch.float32
