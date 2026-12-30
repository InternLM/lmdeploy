# Copyright (c) OpenMMLab. All rights reserved.
import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from lmdeploy.hf_configs import config_from_pretrained
from lmdeploy.hf_configs.configuration_ncp import NCPQwen35Config, NCPQwen35V4Config
from lmdeploy.hf_configs.configuration_sage_ncp import SageNCPConfig
from lmdeploy.pytorch.configurations import AutoModelConfigBuilder
from lmdeploy.pytorch.model_inputs import BuildModelContext
from lmdeploy.pytorch.models.ncp import NCPForCausalLM
from lmdeploy.pytorch.models.ncp.layers import NCPGatedDeltaNet, NCPMLAttention
from lmdeploy.pytorch.models.patch import build_model_from_hf_config
from lmdeploy.pytorch.weight_loader.model_weight_loader import load_model_weights, process_weights_after_loading


def make_config(**updates):
    values = dict(
        model_type='ncp_qwen35_v3', architectures=['NCPQwen35V3ForCausalLM'],
        auto_map={'AutoModelForCausalLM': 'modeling_ncp_qwen35_v3.NCPQwen35V3ForCausalLM'},
        concept_merge_mode='raw_logits', chunk_size=4, shift_tokens=3, tie_word_embeddings=False,
        branch_output_rmsnorm=True, attention_output_gate=False, hidden_size=16, intermediate_size=24,
        vocab_size=32, encoder_layers=4, predictor_layers=4, decoder_layers=4, num_hidden_layers=12,
        self_mudd_block_size=4, cross_mudd_block_size=4, num_codebooks=2, codebook_size=3,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=4, linear_value_head_dim=4,
        linear_conv_kernel_dim=4, q_lora_rank=8, kv_lora_rank=8, num_attention_heads=2, num_key_value_heads=2,
        qk_head_dim=4, v_head_dim=8, encoder_cross_num_sources=2,
        predictor_cross_num_sources=2, layernorm_epsilon=1e-6, mudd_epsilon=1e-6, cross_mudd_epsilon=1e-6,
        concept_route_epsilon=1e-5, bos_token_id=None, eos_token_id=31, pad_token_id=31,
    )
    params = dict(rope_type='yarn', factor=32.0, beta_fast=32.0, beta_slow=1.0, truncate=True,
                  mscale=1.0, mscale_all_dim=0.0, rope_theta=10000000., partial_rotary_factor=0.25,
                  original_max_position_embeddings=8192, attention_factor=1.3465735902799727)
    values.update(head_dim=256, qk_pos_emb_head_dim=64, mla_rotary_percent=1.0, max_position_embeddings=262144,
                  rope_parameters=params, rotary_base=10000000.)
    values.update(updates)
    return NCPQwen35Config.from_dict(values)


def make_model(config=None, device='cpu', **kwargs):
    return build_model_from_hf_config(config or make_config(), dtype=torch.bfloat16, device=device, **kwargs)


def checkpoint_weights(model, seed=42):
    """Expand packed storage into the original checkpoint's individual
    tensors."""
    generator = torch.Generator().manual_seed(seed)
    weights = {}
    for name, param in model.named_parameters():
        data = torch.randn(param.shape, generator=generator).to(torch.bfloat16)
        if name.startswith('model.prediction_heads.'):
            suffix = name.rsplit('.', 1)[-1]
            for index, part in enumerate(data.split(model.config.codebook_size)):
                weights[f'model.prediction_heads.{index}.{suffix}'] = part.clone()
        elif name == 'model.codebooks':
            for index, part in enumerate(data):
                weights[f'model.codebooks.{index}'] = part.clone()
        else:
            weights[name] = data
    return weights


def assert_packed(model, weights):
    for suffix in ('weight', 'bias'):
        expected = torch.cat([weights[f'model.prediction_heads.{i}.{suffix}']
                              for i in range(model.config.num_codebooks)])
        assert torch.equal(getattr(model.model.prediction_heads, suffix), expected)
    expected = torch.stack([weights[f'model.codebooks.{i}'] for i in range(model.config.num_codebooks)])
    assert torch.equal(model.model.codebooks, expected)


def test_config_and_meta_model_defer_cuda_initialization():
    # Run in a clean interpreter before any test has loaded CUDA operators.
    script = """
import sys

for pkg in ('triton', 'fla', 'tilelang', 'transformer_engine', 'flash_attn_interface'):
    sys.modules[pkg] = None

import torch

sys.path.insert(0, 'tests/pytorch/models')
from test_ncp import make_config, make_model
from lmdeploy.pytorch.configurations import AutoModelConfigBuilder

config = make_config()
AutoModelConfigBuilder.build(config)
assert 'lmdeploy.pytorch.kernels.cuda' not in sys.modules
assert 'lmdeploy.pytorch.backends.cuda.graph_runner' not in sys.modules
assert not torch.cuda.is_initialized()

model = make_model(config, device='meta')
assert all(p.is_meta for p in model.parameters())
assert 'lmdeploy.pytorch.kernels.cuda' not in sys.modules
assert 'lmdeploy.pytorch.backends.cuda.graph_runner' not in sys.modules
assert not torch.cuda.is_initialized()
"""
    subprocess.run([sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[3], check=True)


def test_registry_structure_and_config():
    config = make_config()
    cfg = AutoModelConfigBuilder.build(config)
    assert cfg.num_layers == 3
    assert (cfg.head_dim, cfg.k_head_dim, cfg.v_head_dim) == (68, 68, 8)
    assert cfg.prefix_caching_unsupported_reason is None
    with pytest.raises(ValueError, match='CUDA'):
        cfg.check_env_func('cpu')
    with pytest.raises(ValueError, match='npu'):
        cfg.check_env_func('npu:0')
    model = make_model(config, device='meta')
    assert isinstance(model, NCPForCausalLM)
    assert all(not p.requires_grad for p in model.parameters())
    names = [name for name, _ in model.named_parameters(remove_duplicate=False)]
    assert len(names) == len(list(model.parameters()))
    for stage in ('encoder', 'predictor', 'decoder'):
        stack = getattr(model.model, stage)
        assert isinstance(stack.layers[0].attention, NCPGatedDeltaNet)
        assert isinstance(stack.layers[3].attention, NCPMLAttention)
        assert model.model.mudd.routes[stage][-1].post_norm.shape == (1, 16)
        assert model.model.mudd.routes[stage][0].post_norm.shape == (4, 16)
    assert model.model.decoder.concept_routes[0].norm.eps == 1e-5
    assert model.model.encoder.layers[0].input_norm.kind == 'zero_centered'
    # Architecture-only resolution must work as well as remote-code auto_map.
    config.auto_map = {}
    assert isinstance(make_model(config, device='meta'), NCPForCausalLM)


@pytest.mark.parametrize(('config_cls', 'architecture', 'window'), [
    (SageNCPConfig, 'SageNCPForCausalLM', 8192),
    (SageNCPConfig, 'SageNCPForCausalLM', 262144),
    (NCPQwen35Config, 'NCPQwen35V3ForCausalLM', 8192),
    (NCPQwen35Config, 'SageNCPForCausalLM', 8192),
    (NCPQwen35V4Config, 'NCPQwen35V4ForCausalLM', 262144),
    (NCPQwen35V4Config, 'SageNCPForCausalLM', 262144),
])
@pytest.mark.parametrize('with_auto_map', [True, False])
def test_ncp_checkpoint_registration(tmp_path, config_cls, architecture, window, with_auto_map):
    values = make_config().to_dict()
    values.update(model_type=config_cls.model_type, architectures=[architecture], max_position_embeddings=window)
    if window == 8192:
        values.pop('rope_parameters')
    if with_auto_map:
        module = 'sage_ncp' if architecture == 'SageNCPForCausalLM' else config_cls.model_type
        values['auto_map'] = dict(AutoConfig=f'configuration_{module}.{architecture.removesuffix("ForCausalLM")}Config',
                                  AutoModelForCausalLM=f'modeling_{module}.{architecture}')
    else:
        values.pop('auto_map')
    (tmp_path / 'config.json').write_text(json.dumps(values))
    config = config_from_pretrained(str(tmp_path), trust_remote_code=False)
    assert type(config) is config_cls
    assert config.model_type == values['model_type']
    assert config.to_dict()['model_type'] == values['model_type']
    cfg = AutoModelConfigBuilder.build(config)
    assert cfg.max_supported_session_len == window
    assert cfg.decode_phase_period == 4
    assert isinstance(make_model(config, device='meta'), NCPForCausalLM)


def test_sage_ncp_rotary_parameters():
    config = SageNCPConfig(rotary_base=500000.)
    assert config.model_type == 'sage_ncp'
    assert config.rope_parameters['rope_theta'] == config.rotary_base
    with pytest.raises(ValueError, match='disagree'):
        SageNCPConfig(rope_parameters={'rope_type': 'default'}, rope_scaling={'rope_type': 'yarn'})


def test_v4_requires_explicit_yarn():
    config = make_config(max_position_embeddings=8192, rope_parameters=None)
    config.model_type = NCPQwen35V4Config.model_type
    with pytest.raises(ValueError, match='YaRN'):
        AutoModelConfigBuilder.build(config)


def test_framework_sharded_load_and_reload(tmp_path):
    model = make_model()
    weights = checkpoint_weights(model)
    names = list(reversed(weights))
    index = {}
    for shard, subset in enumerate((names[::2], names[1::2])):
        filename = f'model-{shard}.safetensors'
        save_file({name: weights[name] for name in subset}, tmp_path / filename)
        index.update(dict.fromkeys(subset, filename))
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': index}))
    model.load_weights([(names[0], weights[names[0]])])
    with pytest.raises(ValueError, match='Incomplete NCP checkpoint'):
        model.update_weights()
    load_model_weights(model, str(tmp_path))
    assert_packed(model, weights)
    assert torch.equal(model.get_input_embeddings().weight, weights['model.embed_tokens.weight'])
    assert torch.count_nonzero(model.get_input_embeddings().weight[31]) > 0
    assert torch.equal(model.model.encoder.layers[0].input_norm.weight,
                       weights['model.encoder.layers.0.input_norm.weight'])
    storage = (model.model.codebooks.data_ptr(), model.model.prediction_heads.weight.data_ptr())
    replacement = checkpoint_weights(model, seed=17)
    first = next(iter(replacement))
    model.load_weights([(first, replacement[first])])
    with pytest.raises(RuntimeError, match='complete weight load'):
        model.get_logits(torch.empty(1, 16, dtype=torch.bfloat16))
    model.load_weights((name, weight) for name, weight in replacement.items() if name != first)
    process_weights_after_loading(model)
    assert_packed(model, replacement)
    assert storage == (model.model.codebooks.data_ptr(), model.model.prediction_heads.weight.data_ptr())
    with pytest.raises(ValueError, match='host sequence metadata'):
        model(input_ids=torch.tensor([[1]]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='FP32 output from BF16 matmul requires CUDA')
def test_cuda_lm_head_preserves_close_logits():
    from lmdeploy.pytorch.engine.model_agent.scoring import project_token_scores

    model = make_model()
    weights = checkpoint_weights(model)
    # The two scores differ by 1/512, but both round to 1 in BF16.
    weight = weights['lm_head.weight'].zero_()
    weight[:2, 0] = 1
    weight[1, 1] = 1 / 512
    model.load_weights(weights.items())
    process_weights_after_loading(model)
    model.lm_head.cuda()
    hidden = torch.ones(3, model.config.hidden_size, dtype=torch.bfloat16, device='cuda')
    logits = model.get_logits(hidden)
    assert model.lm_head.weight.dtype == torch.bfloat16
    assert logits.dtype == torch.float32
    assert logits.shape == (3, model.config.vocab_size)
    assert logits[0, 0] == 1 and logits[0, 1] == 1 + 1 / 512
    assert logits.argmax(-1).tolist() == [1, 1, 1]

    targets = torch.tensor([0, 1, 1], device='cuda')
    scores, _, ranks, _ = project_token_scores(hidden, targets, model.get_logits, return_ranks=True, chunk_size=2)
    torch.testing.assert_close(scores[:, 0], logits.log_softmax(-1).gather(1, targets[:, None]).flatten())
    assert ranks[:, 0].tolist() == [2, 1, 1]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        model.get_logits(hidden[None])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = model.get_logits(hidden[None])
        hidden[0, 1] = -1
        graph.replay()
        assert captured.shape == (1, 3, model.config.vocab_size)
        assert captured[0, 0, 1] == 1 - 1 / 512
        assert captured.argmax(-1).tolist() == [[0, 1, 1]]


def test_missing_and_duplicate_weights_across_shards():
    model = make_model()
    weights = checkpoint_weights(model)
    name = 'model.prediction_heads.1.bias'
    model.load_weights((key, value) for key, value in weights.items() if key != name)
    with pytest.raises(ValueError, match='Incomplete NCP checkpoint: 1 parameters missing'):
        process_weights_after_loading(model)
    with pytest.raises(ValueError, match='Duplicate'):
        model.load_weights([('model.codebooks.0', weights['model.codebooks.0'])])
    model.load_weights([(name, weights[name])])
    process_weights_after_loading(model)
    assert model._weights_ready


@pytest.mark.parametrize('case', ['unknown', 'shape', 'dtype', 'meta'])
def test_invalid_weights(case):
    model = make_model()
    name = 'model.codebooks.0'
    data = torch.zeros(3, 8, dtype=torch.bfloat16)
    if case == 'unknown':
        name = 'model.codebooks.99'
    elif case == 'shape':
        data = data[:2]
    elif case == 'dtype':
        data = data.long()
    else:
        data = data.to('meta')
    with pytest.raises(ValueError):
        model.load_weights([(name, data)])


def test_gate_dtype_and_conv_dtype_are_distinct():
    model = make_model()
    weights = checkpoint_weights(model)
    prefix = 'model.encoder.layers.0.attention.'
    for suffix in ('A_log', 'dt_bias', 'conv1d.weight'):
        weights[prefix + suffix] = weights[prefix + suffix].float() + 0.0001
    model.load_weights(weights.items())
    process_weights_after_loading(model)
    attention = model.model.encoder.layers[0].attention
    assert attention.A_log.dtype == attention.dt_bias.dtype == torch.float32
    assert torch.equal(attention.A_log, weights[prefix + 'A_log'])
    assert torch.equal(attention.dt_bias, weights[prefix + 'dt_bias'])
    assert attention.conv1d.weight.dtype == torch.float32
    assert torch.equal(attention.conv1d.weight, weights[prefix + 'conv1d.weight'])
    assert torch.equal(attention.convolution_weight, attention.conv1d.weight.bfloat16())


@pytest.mark.parametrize('updates', [
    {'concept_merge_mode': 'softmax'}, {'tie_word_embeddings': True}, {'hidden_size': 15},
    {'encoder_cross_num_sources': 3}, {'shift_tokens': 0}, {'num_hidden_layers': 13},
    {'quantization_config': {'quant_method': 'awq'}}, {'linear_num_value_heads': 3},
])
def test_unsupported_checkpoint(updates):
    with pytest.raises(ValueError):
        AutoModelConfigBuilder.build(make_config(**updates))


def test_unsupported_build_options(monkeypatch):
    monkeypatch.setattr('lmdeploy.pytorch.models.patch.BUILD_MODEL_CTX', BuildModelContext())
    with pytest.raises(ValueError, match='TP=EP=1'):
        AutoModelConfigBuilder.build(make_config(), tp=2)
    with pytest.raises(ValueError, match='BF16 LM head'):
        make_model(build_model_ctx=BuildModelContext(fp32_lm_head=True))
    with pytest.raises(ValueError, match='BF16 model'):
        build_model_from_hf_config(make_config(), dtype=torch.float16, device='meta')


@pytest.mark.parametrize('update', [dict(rope_scaling=dict(rope_type='yarn', factor=32,
                                                        original_max_position_embeddings=8192)),
                                    dict(rope_parameters=dict(rope_type='yarn', factor=32,
                                                             original_max_position_embeddings=8192)),
                                    dict(cross_mudd_block_size=8), dict(self_mudd_block_size=8),
                                    dict(encoder_layers=5), dict(predictor_layers=20)])
def test_reject_unsupported_semantics_before_model_build(update):
    from lmdeploy.pytorch.configurations.ncp import validate_ncp_config
    with pytest.raises(ValueError):
        validate_ncp_config(make_config(max_position_embeddings=8192, **update))


def test_reject_lora_before_reading_adapter_files():
    from lmdeploy.pytorch.models.patch import add_adapters
    model = make_model(device='meta')
    with pytest.raises(ValueError, match='does not support LoRA'):
        add_adapters(model, {'test': '/nonexistent/adapter'})
    model.validate_adapters({})


@pytest.mark.parametrize(('prefill_budget', 'expected_rows'), [(4096, 4096), (8192, 8192), (32768, 16384)])
def test_workspace_capacity_matches_execution_phase_limit(prefill_budget, expected_rows):
    from lmdeploy.pytorch.models.patch import BuildModelContext
    context = BuildModelContext(max_batch_size=64, max_prefill_token_num=prefill_budget)
    model = make_model(device='meta', build_model_ctx=context)
    assert model.model.gdn_workspace.max_rows == expected_rows
    assert model.model.gdn_workspace.max_requests == 64
    plans = model.get_stateful_warmup_plans(64, prefill_budget)
    assert [(p.batch_size, p.prefill_tokens, p.decode_steps) for p in plans] == [(1, expected_rows, 4), (64, 64, 4)]


def test_cuda_geometry_rejected_before_parameter_allocation():
    from lmdeploy.pytorch.configurations.ncp import validate_ncp_geometry
    with pytest.raises(ValueError, match='hidden_size'):
        validate_ncp_geometry(make_config())
    with pytest.raises(ValueError, match='hidden_size'):
        make_model(device='cuda')


def test_rotary_uses_effective_framework_config():
    from lmdeploy.pytorch.configurations.ncp import validate_ncp_config
    cfg = make_config()
    cfg.partial_rotary_factor = 0.125
    with pytest.raises(ValueError, match='rotary width'):
        validate_ncp_config(cfg)
    cfg = make_config()
    del cfg.rope_parameters['rope_theta']
    with pytest.raises(ValueError, match='frequency scale'):
        validate_ncp_config(cfg)


@pytest.mark.parametrize(('field', 'value'), [('predictor_layers', 12), ('concept_route_epsilon', 0.01)])
def test_cuda_route_geometry(field, value):
    from lmdeploy.pytorch.configurations.ncp import validate_ncp_geometry
    cfg = make_config()
    cfg.update(dict(hidden_size=4096, linear_num_key_heads=16, linear_num_value_heads=32,
                    linear_key_head_dim=128, linear_value_head_dim=128, num_attention_heads=24,
                    qk_head_dim=192, v_head_dim=256, q_lora_rank=1536, kv_lora_rank=512,
                    encoder_layers=8, predictor_layers=16, decoder_layers=8))
    validate_ncp_geometry(cfg)
    setattr(cfg, field, value)
    with pytest.raises(ValueError, match=field):
        validate_ncp_geometry(cfg)


@pytest.mark.parametrize('aux_dtype', [torch.bfloat16, torch.float32])
def test_model_selection_and_reloading(aux_dtype):
    cfg = make_config()
    model = make_model(cfg)
    assert model.rotary.inv_freq.shape == (32,)
    assert model.rotary.mscale == cfg.rope_parameters['attention_factor']
    assert model.model.encoder.layers[0].residual_mlp is not None
    weights = checkpoint_weights(model)
    aux = 'model.concept_vq_pred_norm.weight'
    weights[aux] = torch.zeros(cfg.hidden_size, dtype=aux_dtype)
    for name, value in tuple(weights.items()):
        if name.endswith(('.attention.A_log', '.attention.dt_bias', '.attention.conv1d.weight')):
            weights[name] = value.float() + 0.000017
    conv_key = 'model.encoder.layers.0.attention.conv1d.weight'
    conv = model.model.encoder.layers[0].attention
    for step in (0., 1.):
        weights[conv_key] = weights[conv_key] + step
        model.load_weights(weights.items())
        model.update_weights()
        assert conv.conv1d.weight.dtype == torch.float32
        assert torch.equal(conv.conv1d.weight, weights[conv_key])
        assert torch.equal(conv.convolution_weight, weights[conv_key].bfloat16())
        assert conv.convolution_weight.dtype == torch.bfloat16
    generation = {name: weight for name, weight in weights.items() if name != aux}
    router = model.model.decoder.cross_route_groups[0][0]
    name = 'model.decoder.cross_route_groups.0.0.router_w1.weight'
    generation[name] = generation[name] + 1
    model.begin_weight_load()
    model.load_weights(generation.items())
    model.update_weights()
    rows = generation[name].size(0)
    packed = router.operator.impl.padded_router_w1
    assert torch.equal(packed[:rows], generation[name])
    assert not packed[rows:].count_nonzero()
    model.load_weights([(aux, weights[aux])])
    with pytest.raises(ValueError, match='Invalid auxiliary'):
        model.load_weights([(aux, weights[aux])])


def test_invalid_auxiliary_loss_weight():
    model = make_model()
    hidden = model.config.hidden_size
    for weight in (torch.empty(hidden, dtype=torch.float16), torch.empty(hidden, 1),
                   torch.empty(hidden, device='meta')):
        with pytest.raises(ValueError, match='Invalid auxiliary'):
            model.load_weights([('model.concept_vq_pred_norm.weight', weight)])


@pytest.mark.parametrize('base', [0.0, 0.5, 1.0, float('inf'), float('nan')])
def test_yarn_rejects_invalid_rotary_base(base):
    from lmdeploy.pytorch.configurations.ncp import validate_ncp_config

    config = make_config()
    config.rope_parameters['rope_theta'] = config.rotary_base = base
    with pytest.raises(ValueError, match='rope_theta'):
        validate_ncp_config(config)


def test_reloads_routing_buffers_in_place():
    model = make_model(make_config())
    layer = model.model.encoder.layers[0]
    route = model.model.decoder.cross_route_groups[0][0]
    self_route = model.model.mudd.routes['predictor'][0]
    pointers = None
    for seed in (42, 17):
        model.load_weights(checkpoint_weights(model, seed=seed).items())
        model.update_weights()
        scales = [(layer.input_norm.gain, layer.input_norm.weight),
                  (layer.self_attn_output_norm.gain, layer.self_attn_output_norm.weight),
                  (layer.post_norm.gain, layer.post_norm.weight),
                  (layer.mlp_output_norm.gain, layer.mlp_output_norm.weight),
                  (self_route.router_gain, self_route.router_norm.weight),
                  (self_route.post_gain, self_route.post_norm),
                  (route.source_gain, route.source_norm_weight)]
        for gain, master in scales:
            assert torch.equal(gain, master + 1)
        packed = route.operator.impl.padded_router_w1
        assert torch.equal(packed[:route.router_w1.weight.size(0)], route.router_w1.weight)
        current = [gain.data_ptr() for gain, _ in scales] + [packed.data_ptr()]
        if pointers is not None:
            assert pointers == current
        pointers = current
    assert not any(k.endswith(('.gain', '_gain', 'padded_router_w1')) for k in model.state_dict())


def test_reloads_bf16_convolution_from_checkpoint(tmp_path):
    model = make_model(make_config())
    weights = checkpoint_weights(model)
    name = 'model.encoder.layers.0.attention.conv1d.weight'
    conv = model.model.encoder.layers[0].attention
    for step, dtype in enumerate((torch.bfloat16, torch.bfloat16, torch.float32, torch.bfloat16)):
        weights[name] = torch.full_like(weights[name], 0.125 + step, dtype=dtype)
        save_file(weights, tmp_path / 'model.safetensors')
        load_model_weights(model, str(tmp_path))
        assert dict(model.named_parameters())[name] is conv.conv1d.weight
        assert conv.conv1d.weight.dtype == dtype
        assert torch.equal(conv.convolution_weight, weights[name].bfloat16())
        assert dict(conv.named_buffers())['convolution_weight'] is conv.convolution_weight
        assert 'convolution_weight' not in conv.state_dict()


@pytest.mark.parametrize('label', ['megatron', 'xtuner', 'unknown'])
def test_training_metadata_is_inert(label):
    plain = make_model(make_config(), device='meta')
    tagged = make_model(make_config(numerical_reference=label), device='meta')
    assert plain._weight_targets == tagged._weight_targets
    assert type(plain.rotary) is type(tagged.rotary)
    assert AutoModelConfigBuilder.build(tagged.config).prefix_caching_unsupported_reason is None


@pytest.mark.parametrize('updates', [
    {},
    dict(rope_parameters=dict(rope_type='default')),
    dict(rope_scaling=dict(rope_type='default'), rotary_base=500000.),
    dict(rope_theta=10000000., partial_rotary_factor=0.25),
])
def test_default_rope_checkpoint(updates):
    config = make_config(**({'rope_parameters': None, 'max_position_embeddings': 8192} | updates))
    params = copy.deepcopy(config.rope_parameters)
    assert AutoModelConfigBuilder.build(config).max_supported_session_len == 8192
    model = make_model(config)
    expected = 1.0 / (config.rotary_base**(torch.arange(0, 64, 2).float() / 64))
    torch.testing.assert_close(model.rotary.inv_freq, expected, rtol=0, atol=0)
    assert model.rotary.mscale == 1.0
    assert config.rope_parameters == params


def test_default_rope_without_hf_parameters():
    # Remote checkpoint configs may only expose the original NCP fields.
    config = make_config(rope_parameters=None, max_position_embeddings=8192)
    del config.rope_parameters
    model = make_model(config)
    expected = 1.0 / (config.rotary_base**(torch.arange(0, 64, 2).float() / 64))
    torch.testing.assert_close(model.rotary.inv_freq, expected, rtol=0, atol=0)
    assert model.rotary.mscale == 1.0


@pytest.mark.parametrize('updates', [
    dict(rope_theta=10000.),
    dict(partial_rotary_factor=1.0),
    dict(mla_rotary_percent=0.5),
    dict(rotary_base=1.0),
    dict(rope_parameters=dict(rope_type='default', factor=32.0)),
    dict(rope_parameters=dict(rope_type='linear', factor=2.0)),
])
def test_invalid_default_rope(updates):
    with pytest.raises(ValueError):
        config = make_config(**({'rope_parameters': None, 'max_position_embeddings': 8192} | updates))
        AutoModelConfigBuilder.build(config)


def test_extended_window_requires_yarn():
    assert AutoModelConfigBuilder.build(make_config()).max_supported_session_len == 262144
    with pytest.raises(ValueError, match='YaRN'):
        AutoModelConfigBuilder.build(make_config(rope_parameters=None))


def test_reloads_gdn_masters_and_static_gains_in_place():
    model = make_model(make_config())
    gdn = model.model.encoder.layers[0].attention
    mla = model.model.encoder.layers[3].attention
    concept_route = model.model.decoder.concept_routes[0]
    finals = (model.model.encoder.final_norm, model.model.predictor.final_norm, model.model.decoder.final_norm)
    pointers = None
    for seed in (101, 202):
        weights = checkpoint_weights(model, seed=seed)
        for suffix in ('.conv1d.weight', '.attention.A_log', '.attention.dt_bias'):
            for key in list(weights):
                if key.endswith(suffix):
                    weights[key] = weights[key].float()
        model.load_weights(weights.items())
        model.update_weights()
        assert torch.equal(gdn.convolution_weight, gdn.conv1d.weight.to(dtype=gdn.in_proj.weight.dtype))
        assert torch.equal(gdn.neg_exp_a_log, -gdn.A_log.float().exp())
        assert torch.equal(concept_route.norm.gain, concept_route.norm.weight + 1.0)
        assert torch.equal(mla.q_norm.gain, mla.q_norm.weight + 1.0)
        assert torch.equal(mla.kv_norm.gain, mla.kv_norm.weight + 1.0)
        for norm in finals:
            assert torch.equal(norm.gain, norm.weight + 1.0)
        current = [
            gdn.conv1d.weight.data_ptr(),
            gdn.A_log.data_ptr(),
            gdn.dt_bias.data_ptr(),
            gdn.convolution_weight.data_ptr(),
            gdn.neg_exp_a_log.data_ptr(),
            concept_route.norm.gain.data_ptr(),
            mla.q_norm.gain.data_ptr(),
            mla.kv_norm.gain.data_ptr(),
            *[norm.gain.data_ptr() for norm in finals],
        ]
        if pointers is not None:
            assert current == pointers
        pointers = current
    assert not any(k.endswith(('.gain', 'neg_exp_a_log', 'convolution_weight')) for k in model.state_dict())


def test_check_ncp_runtime_warns_for_missing_hopper_optional_deps(monkeypatch, caplog):
    import importlib.util
    import logging

    from lmdeploy.pytorch.configurations import ncp as ncp_cfg

    required = {'fla', 'flash_attn_interface'}
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: object() if name in required else None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)

    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device=None: (9, 0))
    # lmdeploy's logger has propagate=False by default; enable propagation
    # on the test's logger so caplog can capture the warning records.
    monkeypatch.setattr(logging.getLogger('lmdeploy'), 'propagate', True)
    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        ncp_cfg.check_ncp_runtime('cuda:0')
    text = caplog.text
    assert 'ncp_flash_mla' in text
    assert 'cutlass.cute' in text

    caplog.clear()
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device=None: (8, 0))
    with caplog.at_level(logging.WARNING, logger='lmdeploy'):
        ncp_cfg.check_ncp_runtime('cuda:0')
    assert caplog.text == ''


def test_mla_projection_forwards_compact_methods_and_defaults():
    from lmdeploy.pytorch.backends.mla_projection import MLAProjectionImpl
    from lmdeploy.pytorch.nn.mla_projection import MLAProjection

    calls = []

    class _MinimalImpl(MLAProjectionImpl):

        def forward(self, query, key, positions, inv_freq, factor, weights):
            raise AssertionError('unused')

        def project_output(self, hidden, weight, *, decoding=False):
            raise AssertionError('unused')

    class _CompactImpl(_MinimalImpl):

        def supports_compact(self, dtype, config) -> bool:
            calls.append(('supports', dtype, config))
            return True

        def prepare_compact_plan(self, metadata, page_size, history, lengths):
            calls.append(('prepare', metadata, page_size, history, lengths))
            return 'plan-token'

        def forward_compact(self, query, key, positions, inv_freq, factor, weights, content_key_weight, pages, scales,
                            metadata, history_lengths, query_lengths, compact_plan=None):
            calls.append(('forward', compact_plan))
            return 'compact-out'

    minimal = object.__new__(MLAProjection)
    minimal.impl = _MinimalImpl()
    assert minimal.supports_compact(torch.bfloat16, None) is False
    assert minimal.prepare_compact_plan(None, 64, (), ()) is None
    with pytest.raises(NotImplementedError):
        minimal.forward_compact(None, None, None, None, 1.0, None, None, None, None, None, (), ())

    compact = object.__new__(MLAProjection)
    compact.impl = _CompactImpl()
    assert compact.supports_compact(torch.bfloat16, 'cfg') is True
    assert compact.prepare_compact_plan('meta', 64, (1,), (2,)) == 'plan-token'
    assert compact.forward_compact(
        None, None, None, None, 1.0, None, None, None, None, None, (), (), compact_plan='p') == 'compact-out'
    assert calls == [
        ('supports', torch.bfloat16, 'cfg'),
        ('prepare', 'meta', 64, (1,), (2,)),
        ('forward', 'p'),
    ]


def test_piecewise_cuda_graph_enable_is_idempotent():
    model = make_model(make_config(), device='meta')
    for layer in model.model.encoder.layers:
        attn = layer.attention
        assert attn._attention_forward is type(attn)._forward
        attn.enable_piecewise_cuda_graph()
        first = attn._attention_forward
        assert first is not type(attn)._forward
        attn.enable_piecewise_cuda_graph()
        assert attn._attention_forward is first


@pytest.mark.parametrize('layer_id', [0, 3], ids=['gdn', 'mla'])
def test_piecewise_attention_copy_uses_own_projection(layer_id, monkeypatch):
    layer = make_model().model.encoder.layers[layer_id].attention
    layer.enable_piecewise_cuda_graph()
    clone = copy.deepcopy(layer)

    # Stop at the device projection and inspect the actual weight forwarded by each layer.
    projection = Mock(side_effect=StopIteration)
    if isinstance(layer, NCPGatedDeltaNet):
        monkeypatch.setattr(type(layer.gdn.impl), 'forward', projection)
        args = (None, None, None, None, SimpleNamespace(layer=lambda *_: None), None)
        original_weight, copied_weight = layer.in_proj.weight, clone.in_proj.weight
    else:
        monkeypatch.setattr(NCPMLAttention, '_get_attention', lambda *_: None)
        monkeypatch.setattr(type(layer.mla_projection.impl), 'forward', projection)
        x = torch.zeros(1, layer.config.hidden_size)
        args = (x, x, SimpleNamespace(positions=torch.tensor([0]), inv_freq=None, attention_factor=1.), None)
        original_weight, copied_weight = layer.q_down.weight, clone.q_down.weight

    original_weight.fill_(1)
    copied_weight.fill_(2)
    for instance, expected in ((layer, original_weight), (clone, copied_weight), (layer, original_weight)):
        with pytest.raises(StopIteration):
            instance(*args)
        if isinstance(layer, NCPGatedDeltaNet):
            actual = projection.call_args.args[3].projection
        else:
            actual = projection.call_args.args[-1].q_down
        assert actual is expected
