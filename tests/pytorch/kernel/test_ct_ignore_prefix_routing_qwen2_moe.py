# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Ignore-rule routing through the Qwen2-MoE block builders.

A 4-bit group-128 GPTQ checkpoint that carries ``modules_to_not_convert``
rules needs the canonical module prefix at construction time, both for the
fused routed experts and for the shared-expert projections. Without the
prefix ``get_quant_method`` raises before any expert is built — even when
the excluded module lies outside the block being built.

All cases run on tiny shapes; nothing downloads.
"""

import pytest
import torch
from transformers.models.qwen2_moe import Qwen2MoeConfig

from lmdeploy.pytorch.config import QuantizationConfig
from lmdeploy.pytorch.model_inputs import BuildModelContext
from lmdeploy.pytorch.models.patch import build_model_context
from lmdeploy.pytorch.models.qwen2_moe import Qwen2MoeDecoderLayer, Qwen2MoeMLP, Qwen2MoeSparseMoeBlock
from lmdeploy.pytorch.nn.linear import BaseLinear, MergedBaseLinear
from lmdeploy.pytorch.nn.moe.default import FusedMoE

cuda_required = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


def _gptq_quant_config(ignore: list[str]) -> QuantizationConfig:
    """4-bit group-128 GPTQ config with modules_to_not_convert rules."""
    hf_config = type('HF', (), {
        'quantization_config': {
            'quant_method': 'gptq',
            'bits': 4,
            'group_size': 128,
            'modules_to_not_convert': ignore,
        }
    })()
    return QuantizationConfig.from_config(hf_config)


def _tiny_qwen2_moe_config(ignore: list[str]) -> Qwen2MoeConfig:
    config = Qwen2MoeConfig(
        hidden_size=128,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        num_hidden_layers=1,
        vocab_size=96,
        decoder_sparse_step=1,
    )
    config.quantization_config = _gptq_quant_config(ignore).hf_quant_config
    return config


def _build_block(ignore: list[str]) -> Qwen2MoeSparseMoeBlock:
    config = _tiny_qwen2_moe_config(ignore)
    device = torch.device('cuda')
    with build_model_context(BuildModelContext(quant_config=_gptq_quant_config(ignore))):
        return Qwen2MoeSparseMoeBlock(config,
                                      layer_idx=0,
                                      dtype=torch.float16,
                                      device=device,
                                      prefix='model.layers.0.mlp')


def _build_layer(ignore: list[str]) -> Qwen2MoeDecoderLayer:
    config = _tiny_qwen2_moe_config(ignore)
    device = torch.device('cuda')
    with build_model_context(BuildModelContext(quant_config=_gptq_quant_config(ignore))):
        return Qwen2MoeDecoderLayer(config,
                                    layer_idx=0,
                                    dtype=torch.float16,
                                    device=device)


@cuda_required
def test_whole_layer_construction_with_ignore_rule():
    """Normal model entry point: whole decoder layer builds under ignore rules."""
    layer = _build_layer(ignore=['lm_head'])
    assert not isinstance(layer.self_attn.qkv_proj, BaseLinear)
    assert not isinstance(layer.self_attn.o_proj, BaseLinear)


@cuda_required
def test_attention_prefix_routes_quant_method():
    """The attention prefix is what ignore-rule dispatch matches against."""
    quant_config = _gptq_quant_config(['lm_head'])
    assert quant_config.get_quant_method('model.layers.0.self_attn.qkv_proj',
                                         module_kind='linear') == 'awq'
    assert quant_config.get_quant_method('model.layers.0.self_attn.qkv_proj'.replace(
        'qkv_proj', 'o_proj'), module_kind='linear') == 'awq'


@cuda_required
def test_gptq_ignore_outside_block_allows_construction():
    """ignore=['lm_head'] must not block MoE block construction."""
    block = _build_block(ignore=['lm_head'])
    assert not isinstance(block.experts, FusedMoE)
    assert not isinstance(block.shared_expert.gate_up_proj, BaseLinear)
    assert not isinstance(block.shared_expert.down_proj, BaseLinear)


@cuda_required
@pytest.mark.parametrize('rule', [
    'model.layers.0.mlp.experts.gate_up_proj',
    'model.layers.0.mlp.shared_expert.gate_up_proj',
])
def test_excluded_projection_rule_is_honored(rule):
    """An ignore rule matching one module excludes exactly that module."""
    block = _build_block(ignore=[rule])
    # Exact/ancestor matching: a rule naming one routed-expert projection no
    # longer densifies the whole grouped expert stack.
    assert not isinstance(block.experts, FusedMoE)
    shared_quantized = rule != 'model.layers.0.mlp.shared_expert.gate_up_proj'
    assert isinstance(block.shared_expert.gate_up_proj, BaseLinear) is not shared_quantized
    assert not isinstance(block.shared_expert.down_proj, BaseLinear)


def test_gptq_expert_projection_rule_matches_exactly():
    """A routed-expert projection rule excludes only that projection."""
    quant_config = _gptq_quant_config(['model.layers.0.mlp.experts.gate_up_proj'])
    assert quant_config.get_quant_method('model.layers.0.mlp.experts.gate_up_proj') is None
    assert quant_config.get_quant_method('model.layers.0.mlp.experts.down_proj') == 'awq'
    assert quant_config.get_quant_method('model.layers.0.mlp.experts', module_kind='moe') == 'awq'


def test_gptq_expert_group_rule_densifies_all_experts():
    """A rule naming the routed-expert group still densifies every expert."""
    quant_config = _gptq_quant_config(['model.layers.0.mlp.experts'])
    assert quant_config.get_quant_method('model.layers.0.mlp.experts', module_kind='moe') is None
    assert quant_config.get_quant_method('model.layers.0.mlp.experts.0.gate_up_proj') is None
    assert quant_config.get_quant_method('model.layers.0.mlp.shared_expert.gate_up_proj') == 'awq'


@cuda_required
def test_shared_expert_all_sources_excluded_builds_dense():
    """Excluding every source of the shared-expert fused gate/up builds
    dense."""
    rule_stem = 'model.layers.0.mlp.shared_expert'
    ignore = [f'{rule_stem}.gate_proj', f'{rule_stem}.up_proj']
    config = _tiny_qwen2_moe_config(ignore)
    with build_model_context(BuildModelContext(quant_config=_gptq_quant_config(ignore))):
        mlp = Qwen2MoeMLP(config, dtype=torch.float16, device=torch.device('cuda'), prefix=rule_stem)
    assert isinstance(mlp.gate_up_proj, MergedBaseLinear), 'all-sources-excluded fused projection must be dense'


@cuda_required
def test_shared_expert_mixed_sources_raise():
    """A mixed rule set over the shared-expert gate/up fusion is rejected."""
    rule = 'model.layers.0.mlp.shared_expert.gate_proj'
    ignore = [rule]
    config = _tiny_qwen2_moe_config(ignore)
    with build_model_context(BuildModelContext(quant_config=_gptq_quant_config(ignore))):
        with pytest.raises(ValueError, match='mixes excluded and quantized'):
            Qwen2MoeMLP(config, dtype=torch.float16, device=torch.device('cuda'),
                        prefix='model.layers.0.mlp.shared_expert')
