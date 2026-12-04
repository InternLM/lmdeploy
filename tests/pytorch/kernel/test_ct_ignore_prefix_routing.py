# Copyright (c) Shanghai AI Laboratory. All rights reserved.
"""Ignore-rule routing through the Llama dense builders.

A compressed-tensors group-128 ``pack-quantized`` checkpoint that carries
``ignore`` rules needs the canonical module prefix at construction time:
``get_quant_method`` evaluates the rules per real projection. Without the
prefix the builders raise before any weight is loaded — even when the
excluded module lies outside the module being built.

All cases run on tiny shapes; nothing downloads.
"""

import pytest
import torch
from transformers.models.llama import LlamaConfig

from lmdeploy.pytorch.config import QuantizationConfig
from lmdeploy.pytorch.model_inputs import BuildModelContext
from lmdeploy.pytorch.models.llama import LlamaAttention, LlamaMLP
from lmdeploy.pytorch.models.patch import build_model_context
from lmdeploy.pytorch.nn.linear import BaseLinear

cuda_required = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')


def _ct_quant_config(ignore: list[str]) -> QuantizationConfig:
    """Group-128 pack-quantized compressed-tensors config with ignore rules."""
    hf_config = type('HF', (), {
        'quantization_config': {
            'quant_method': 'compressed-tensors',
            'format': 'pack-quantized',
            'quantization_status': 'compressed',
            'config_groups': {
                'group_0': {
                    'targets': ['Linear'],
                    'input_activations': None,
                    'output_activations': None,
                    'weights': {
                        'num_bits': 4,
                        'group_size': 128,
                        'strategy': 'group',
                        'symmetric': True,
                        'dynamic': False,
                        'type': 'int',
                    },
                },
            },
            'ignore': ignore,
        }
    })()
    return QuantizationConfig.from_config(hf_config)


def _tiny_llama_config(ignore: list[str]) -> LlamaConfig:
    config = LlamaConfig(
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=1,
        vocab_size=96,
        attention_bias=False,
    )
    config.quantization_config = _ct_quant_config(ignore).hf_quant_config
    return config


def _is_quantized(module: torch.nn.Module) -> bool:
    return not isinstance(module, BaseLinear)


@cuda_required
def test_ignore_outside_attention_allows_attention_and_mlp_construction():
    """ignore=['lm_head'] must not block attention/MLP construction."""
    config = _tiny_llama_config(ignore=['lm_head'])
    device = torch.device('cuda')
    with build_model_context(BuildModelContext(quant_config=_ct_quant_config(['lm_head']))):
        attn = LlamaAttention(config, device=device, is_tp=False, prefix='model.layers.0.self_attn')
        mlp = LlamaMLP(config, device=device, is_tp=False, prefix='model.layers.0.mlp')
    assert _is_quantized(attn.qkv_proj)
    assert _is_quantized(attn.o_proj)
    assert _is_quantized(mlp.gate_up_proj)
    assert _is_quantized(mlp.down_proj)


@cuda_required
def test_full_llama_model_with_ignore_list_constructs():
    """The whole Llama stack builds with a nonempty ignore list."""
    from lmdeploy.pytorch.model_inputs import StepContextManager
    from lmdeploy.pytorch.models.llama import LlamaForCausalLM

    ignore = ['lm_head']
    quant_config = _ct_quant_config(ignore)
    config = _tiny_llama_config(ignore=ignore)
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        model = LlamaForCausalLM(config, StepContextManager(), dtype=torch.float16, device=torch.device('cuda'))
    assert _is_quantized(model.model.layers[0].self_attn.qkv_proj)
    assert isinstance(model.lm_head, BaseLinear)
    # Ignore rules match the canonical checkpoint key by exact equality.
    assert quant_config.get_quant_method('lm_head') is None
    assert quant_config.get_quant_method('model.lm_head') is not None


@cuda_required
@pytest.mark.parametrize('rule,prefix,excluded', [
    ('model.layers.0.self_attn.o_proj', 'model.layers.0.self_attn', 'o_proj'),
    ('model.layers.0.mlp.down_proj', 'model.layers.0.mlp', 'down_proj'),
])
def test_excluded_projection_builds_unquantized(rule, prefix, excluded):
    """An ignore rule matching one projection excludes exactly that module."""
    config = _tiny_llama_config(ignore=[rule])
    device = torch.device('cuda')
    quant_config = _ct_quant_config([rule])
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        attn = LlamaAttention(config, device=device, is_tp=False, prefix='model.layers.0.self_attn')
        mlp = LlamaMLP(config, device=device, is_tp=False, prefix='model.layers.0.mlp')
    assert isinstance(getattr(attn if excluded.startswith('o') else mlp, excluded), BaseLinear)
    siblings = {
        'qkv_proj': attn.qkv_proj,
        'o_proj': attn.o_proj,
        'gate_up_proj': mlp.gate_up_proj,
        'down_proj': mlp.down_proj,
    }
    for name, module in siblings.items():
        if name == excluded:
            continue
        assert _is_quantized(module), f'{name} must stay quantized'


@cuda_required
def test_excluded_qkv_sources_build_dense_and_load():
    """Reviewer repro: all three qkv source names ignored -> dense qkv.

    The builder must match the ignore rules against the checkpoint source
    projections (q_proj/k_proj/v_proj), not the fused qkv_proj prefix, and
    dense qkv weights must load through load_weights.
    """
    from lmdeploy.pytorch.model_inputs import StepContextManager
    from lmdeploy.pytorch.models.llama import LlamaForCausalLM
    from lmdeploy.pytorch.nn.linear.awq import QKVAwqLinear
    from lmdeploy.pytorch.nn.linear.tm_gemm import QKVTmGemmLinear

    ignore = [
        'model.layers.0.self_attn.q_proj',
        'model.layers.0.self_attn.k_proj',
        'model.layers.0.self_attn.v_proj',
    ]
    quant_config = _ct_quant_config(ignore)
    config = _tiny_llama_config(ignore=ignore)
    device = torch.device('cuda')
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        model = LlamaForCausalLM(config, StepContextManager(), dtype=torch.float16, device=device)
    qkv = model.model.layers[0].self_attn.qkv_proj
    assert isinstance(qkv, BaseLinear)
    assert not isinstance(qkv, (QKVTmGemmLinear, QKVAwqLinear))
    hidden = config.hidden_size
    q_out = config.num_attention_heads * (hidden // config.num_attention_heads)
    kv_out = config.num_key_value_heads * (hidden // config.num_attention_heads)
    weights = [
        (f'model.layers.0.self_attn.{name}_proj.weight',
         torch.randn(out, hidden, dtype=torch.float16, device=device))
        for name, out in [('q', q_out), ('k', kv_out), ('v', kv_out)]
    ]
    model.load_weights(weights)


@cuda_required
def test_excluded_gateup_sources_build_dense_and_load():
    """Both gate/up source names ignored -> dense gate_up that loads."""
    from lmdeploy.pytorch.model_inputs import StepContextManager
    from lmdeploy.pytorch.models.llama import LlamaForCausalLM

    ignore = ['model.layers.0.mlp.gate_proj', 'model.layers.0.mlp.up_proj']
    quant_config = _ct_quant_config(ignore)
    config = _tiny_llama_config(ignore=ignore)
    device = torch.device('cuda')
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        model = LlamaForCausalLM(config, StepContextManager(), dtype=torch.float16, device=device)
    gate_up = model.model.layers[0].mlp.gate_up_proj
    assert isinstance(gate_up, BaseLinear)
    hidden = config.hidden_size
    intermediate = config.intermediate_size
    model.load_weights([
        ('model.layers.0.mlp.gate_proj.weight',
         torch.randn(intermediate, hidden, dtype=torch.float16, device=device)),
        ('model.layers.0.mlp.up_proj.weight',
         torch.randn(intermediate, hidden, dtype=torch.float16, device=device)),
    ])


@cuda_required
@pytest.mark.parametrize('ignore', [
    ['model.layers.0.self_attn.q_proj'],
    ['model.layers.0.mlp.gate_proj'],
])
def test_mixed_fused_source_decisions_raise(ignore):
    """Excluding only one source of a fused projection raises loudly."""
    from lmdeploy.pytorch.model_inputs import StepContextManager
    from lmdeploy.pytorch.models.llama import LlamaForCausalLM

    quant_config = _ct_quant_config(ignore)
    config = _tiny_llama_config(ignore=ignore)
    with build_model_context(BuildModelContext(quant_config=quant_config)), \
         pytest.raises(ValueError, match='self_attn.qkv_proj|mlp.gate_up_proj'):
        LlamaForCausalLM(config, StepContextManager(), dtype=torch.float16, device=torch.device('cuda'))


@cuda_required
def test_custom_gateup_sources_follow_checkpoint_names():
    from lmdeploy.pytorch.nn.linear import build_gateup_linear

    prefix = 'model.layers.0.mlp.gate_up_proj'
    ignored = ['model.layers.0.mlp.w1', 'model.layers.0.mlp.w3']
    quant_config = _ct_quant_config(ignored)
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        gate_up = build_gateup_linear(128, [256, 256], bias=False,
                                      device=torch.device('cuda'), quant_config=quant_config.hf_quant_config,
                                      prefix=prefix, source_suffixes=['w1', 'w3'])
    assert isinstance(gate_up, BaseLinear)


@cuda_required
def test_custom_gateup_sources_match_non_default_fused_module_names():
    """DeepSeek-V4 fuses ``w1``/``w3`` into ``w13``; source rules must still
    apply."""
    from lmdeploy.pytorch.nn.linear import build_gateup_linear

    prefix = 'layers.0.ffn.shared_experts.w13'
    ignored = ['layers.0.ffn.shared_experts.w1', 'layers.0.ffn.shared_experts.w3']
    quant_config = _ct_quant_config(ignored)
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        gate_up = build_gateup_linear(128, [256, 256], bias=False,
                                      device=torch.device('cuda'), quant_config=quant_config.hf_quant_config,
                                      prefix=prefix, source_suffixes=['w1', 'w3'])
    assert isinstance(gate_up, BaseLinear)


@cuda_required
def test_physical_gateup_ignores_synthetic_source_rules():
    from lmdeploy.pytorch.nn.linear import build_gateup_linear

    ignored = ['model.layers.0.mlp.gate_proj']
    quant_config = _ct_quant_config(ignored)
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        gate_up = build_gateup_linear(128, [256, 256], bias=False,
                                      device=torch.device('cuda'), quant_config=quant_config.hf_quant_config,
                                      prefix='model.layers.0.mlp.gate_up_proj', fused_source=True)
    assert _is_quantized(gate_up)


def test_fused_moe_resolves_every_physical_expert_source():
    from lmdeploy.pytorch.nn.moe import build_fused_moe
    from lmdeploy.pytorch.nn.moe.default import FusedMoE

    prefix = 'model.layers.0.mlp.experts'
    sources = [f'{prefix}.{expert}.{projection}' for expert in range(2)
               for projection in ('gate_proj', 'up_proj', 'down_proj')]
    quant_config = _ct_quant_config(sources)
    with build_model_context(BuildModelContext(quant_config=quant_config)):
        experts = build_fused_moe(128, 128, 2, 2, quant_config=quant_config.hf_quant_config,
                                  prefix=prefix, source_prefixes=sources)
    assert isinstance(experts, FusedMoE)

    mixed = _ct_quant_config(sources[:1])
    with build_model_context(BuildModelContext(quant_config=mixed)), \
         pytest.raises(ValueError, match='mixes excluded and quantized expert sources'):
        build_fused_moe(128, 128, 2, 2, quant_config=mixed.hf_quant_config,
                        prefix=prefix, source_prefixes=sources)


def test_awq_rules_keep_checkpoint_and_module_namespaces():
    """rename_weight must not drop the checkpoint spelling builders now
    receive."""
    from types import SimpleNamespace

    from lmdeploy.pytorch.models.utils.model import DeployModelMixin

    class _Renamed(DeployModelMixin):

        @classmethod
        def rename_weight(cls, name: str) -> str:
            return name.replace('model.visual.', 'visual.')

    quant_config = SimpleNamespace(
        quant_method='awq',
        ignored_layers=['model.visual.blocks.0.attn.q_proj'],
    )

    updated = _Renamed.update_quant_config(quant_config)

    assert 'model.visual.blocks.0.attn.q_proj' in updated.ignored_layers
    assert 'visual.blocks.0.attn.qkv_proj' in updated.ignored_layers
