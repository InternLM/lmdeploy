# Copyright (c) OpenMMLab. All rights reserved.
"""Check zero-centered norm loading and task-specific Qwen3.5 selection."""
import importlib
import sys
from types import ModuleType

import pytest
import torch
from transformers import Qwen3_5Config, Qwen3_5TextConfig, Qwen3NextConfig

from lmdeploy.pytorch.config import DistConfig, ModelConfig, QuantizationConfig
from lmdeploy.pytorch.devices import DeviceContext, get_device_manager
from lmdeploy.pytorch.model_inputs import BuildModelContext, StepContextManager
from lmdeploy.pytorch.models.intern_decision import InternDecisionForConditionalGeneration
from lmdeploy.pytorch.models.patch import build_model_context, build_model_from_hf_config, build_patched_model
from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from lmdeploy.pytorch.nn import RMSNorm, RMSNormGated

_TINY_TEXT = dict(
    hidden_size=128, intermediate_size=256, vocab_size=128,
    num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
    head_dim=64, linear_key_head_dim=32, linear_value_head_dim=32,
    linear_num_key_heads=2, linear_num_value_heads=2,
    layer_types=['linear_attention', 'full_attention'],
    num_experts=2, num_experts_per_tok=1, moe_intermediate_size=64,
    shared_expert_intermediate_size=64,
)


def _tiny_config():
    text_config = Qwen3_5TextConfig(**_TINY_TEXT, num_meta_moe_blocks=1, num_blocks=1, mtp_num_hidden_layers=1)
    return Qwen3_5Config(architectures=['Qwen3_5ForConditionalGeneration'], text_config=text_config.to_dict())


@pytest.mark.parametrize('model_path', [
    'intern_decision.InternDecisionForConditionalGeneration',
    'qwen3_5.Qwen3_5ForConditionalGeneration',
    'qwen3_5_moe.Qwen3_5MoeForConditionalGeneration',
    'meta_moe.MetaMoeForConditionalGeneration',
    'interns2_mobius.InternS2MobiusForConditionalGeneration',
    'qwen3_5_mtp.Qwen3_5MTPModel',
    'qwen3_next.Qwen3NextForCausalLM',
])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('checkpoint_dtype', [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_offset_weight_norm_loading(model_path, dtype, checkpoint_dtype):
    module_name, class_name = model_path.split('.')
    model_class = getattr(importlib.import_module(f'lmdeploy.pytorch.models.{module_name}'), class_name)
    config = Qwen3NextConfig(**_TINY_TEXT) if module_name == 'qwen3_next' else _tiny_config()
    context = BuildModelContext(language_model_only=True)
    with build_model_context(context):
        model = model_class(config, StepContextManager(context), dtype=dtype, device='cpu')

    norms = {name: module for name, module in model.named_modules() if isinstance(module, RMSNorm)}
    assert norms
    weights = []
    expected = {}
    for name, norm in norms.items():
        # Zero-centered scales are stored in FP32 regardless of the model dtype.
        assert norm.weight.dtype == torch.float32, name
        # This offset loses low bits when +1 is evaluated or stored in BF16/FP16.
        offset = torch.full(norm.weight.shape, 0.24609375, dtype=checkpoint_dtype)
        offset[0] = -1.0
        offset[1] = 0.0001
        offset[-1] = 0.0
        expected[name] = offset.float() + 1
        checkpoint_name = f'{name}.weight'
        if module_name == 'qwen3_5_mtp':
            checkpoint_name = checkpoint_name.replace('model.', 'mtp.', 1)
        weights.append((checkpoint_name, offset))

    # Gated norms use direct scales; they must not inherit the +1 convention.
    gated = {name: module for name, module in model.named_modules()
             if name.endswith('linear_attn.norm')}
    assert bool(gated) == (module_name != 'qwen3_5_mtp')
    for name, norm in gated.items():
        assert isinstance(norm, RMSNormGated)
        assert norm.weight.dtype == dtype
        weights.append((f'{name}.weight', torch.full_like(norm.weight, 0.25)))
    model.load_weights(weights)
    for name, norm in norms.items():
        torch.testing.assert_close(norm.weight, expected[name], rtol=0, atol=0, msg=name)
    for norm in gated.values():
        torch.testing.assert_close(norm.weight, torch.full_like(norm.weight, 0.25), rtol=0, atol=0)


@torch.inference_mode()
def test_gdn_decay_tracks_reloaded_weights():
    context = BuildModelContext(language_model_only=True)
    with build_model_context(context):
        model = Qwen3_5ForConditionalGeneration(_tiny_config(), StepContextManager(context),
                                                dtype=torch.bfloat16, device='cpu')
    gdn = model.model.language_model.layers[0].linear_attn
    prefix = 'model.language_model.layers.0.linear_attn.'
    model.load_weights([(prefix + 'A_log', torch.zeros_like(gdn.A_log))])
    decay = gdn.get_A_log_exp()
    for value in (0., 1.):
        a_log = torch.full_like(gdn.A_log, value)
        model.load_weights([(prefix + 'A_log', a_log)])
        assert gdn.get_A_log_exp() is decay
        torch.testing.assert_close(decay, -a_log.float().exp())

    dt_bias = torch.zeros_like(gdn.dt_bias)
    model.load_weights([(prefix + 'dt_bias', dt_bias)])
    torch.testing.assert_close(gdn.dt_bias, dt_bias)
    assert gdn.get_A_log_exp() is decay


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graph replay requires CUDA')
@torch.inference_mode()
def test_gdn_decay_graph_replay_reads_reloaded_weights():
    context = BuildModelContext(language_model_only=True)
    with build_model_context(context), get_device_manager().context(DeviceContext('cuda')):
        model = Qwen3_5ForConditionalGeneration(_tiny_config(), StepContextManager(context),
                                                dtype=torch.bfloat16, device='cuda')
    gdn = model.model.language_model.layers[0].linear_attn
    prefix = 'model.language_model.layers.0.linear_attn.'
    a_log = torch.zeros_like(gdn.A_log)
    model.load_weights([(prefix + 'A_log', a_log)])
    decay = gdn.get_A_log_exp()

    # A captured step reads the cached decay where it was allocated. Warm up
    # on a side stream and capture, as the graph runner does.
    x = torch.randn(4, decay.numel(), device='cuda')
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            out = x * gdn.get_A_log_exp()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = x * gdn.get_A_log_exp()
    graph.replay()
    torch.testing.assert_close(out, x * decay)

    a_log = torch.full_like(gdn.A_log, 1.)
    model.load_weights([(prefix + 'A_log', a_log)])
    graph.replay()
    torch.testing.assert_close(out, x * (-a_log.float().exp()))
    torch.testing.assert_close(gdn.get_A_log_exp(), -a_log.float().exp())


@pytest.mark.parametrize('key', [None, 'sage_decision_attention', 'intern_decision_attention'])
def test_decision_full_attention_policy(key):
    config = _tiny_config()
    config.text_config._intern_decision_causal = key is not None
    if key:
        setattr(config, key, dict(mode='noncausal_full_attention', full_attention_layers=1))
    context = BuildModelContext(language_model_only=True)
    with build_model_context(context):
        model = InternDecisionForConditionalGeneration(config, StepContextManager(context),
                                                      dtype=torch.bfloat16, device='cpu')
    linear, full = model.model.language_model.layers
    assert linear.layer_type == 'linear_attention'
    assert full.self_attn.attn_fwd.impl.causal is (key is None)
    assert config.text_config._intern_decision_causal is (key is not None)


def test_ascend_qwen3_5_norms_keep_model_dtype(monkeypatch):
    if 'torch_npu' not in sys.modules:
        monkeypatch.setitem(sys.modules, 'torch_npu', ModuleType('torch_npu'))
    config = _tiny_config()
    # Full-attention layers exercise Q/K norms without importing NPU GatedDelta kernels.
    config.text_config.layer_types = ['full_attention'] * config.text_config.num_hidden_layers
    ctx = BuildModelContext(language_model_only=True)
    with build_model_context(ctx), get_device_manager().context(DeviceContext('ascend')):
        model = Qwen3_5ForConditionalGeneration(config, StepContextManager(ctx), dtype=torch.bfloat16, device='cpu')

    norms = [module for module in model.modules() if isinstance(module, RMSNorm)]
    assert norms
    for norm in norms:
        assert norm.weight.dtype == torch.bfloat16


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
@pytest.mark.parametrize('checkpoint_dtype', [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_decision_mixed_checkpoint_and_repeated_shards(dtype, checkpoint_dtype):
    context = BuildModelContext()
    config = _tiny_config()
    config.vision_config.depth = 0
    with build_model_context(context):
        model = InternDecisionForConditionalGeneration(config, StepContextManager(context), dtype=dtype, device='cpu')
    params = dict(model.named_parameters())
    target_names = {
        'model.language_model.norm.weight',
        *(f'model.language_model.layers.{i}.{kind}.weight' for i in range(2)
          for kind in ('input_layernorm', 'post_attention_layernorm')),
        *(f'model.language_model.layers.1.self_attn.{kind}_norm.weight' for kind in ('q', 'k')),
    }
    assert model._fp32_norm_weights == target_names
    untouched = ['model.language_model.layers.0.linear_attn.norm.weight', 'model.visual.merger.norm.weight',
                 'model.language_model.embed_tokens.weight', 'lm_head.weight']
    for name in untouched:
        assert params[name].dtype == dtype

    # Reloading the same shard must not add +1 to already folded parameters.
    offset = torch.tensor(1 / 256, dtype=checkpoint_dtype)
    for _ in range(2):
        for name in sorted(target_names | set(untouched)):
            weight = torch.full(params[name].shape, offset, dtype=checkpoint_dtype)
            model.load_weights(iter([(name, weight)]))
            expected = offset.float() + 1 if name in target_names else offset.to(dtype)
            torch.testing.assert_close(params[name], torch.full_like(params[name], expected), rtol=0, atol=0)


@pytest.mark.parametrize('enabled', [False, True])
def test_task_marker_survives_model_config_and_pickle(tmp_path, enabled):
    import pickle

    config = _tiny_config()
    config.save_pretrained(tmp_path)
    overrides = {'_lmdeploy_task': 'intern-decision'} if enabled else None
    model_config = ModelConfig.from_pretrained(str(tmp_path), dtype='bfloat16', dist_config=DistConfig(),
                                                hf_overrides=overrides, device_type='cpu')
    model_config = pickle.loads(pickle.dumps(model_config))
    model = build_patched_model(model_config, device=torch.device('cpu'),
                                 build_model_ctx=BuildModelContext(language_model_only=True))
    expected_class = InternDecisionForConditionalGeneration if enabled else Qwen3_5ForConditionalGeneration
    assert type(model) is expected_class
    # Text norms stay FP32 either way; only the task marker decides the class.
    assert model.model.language_model.norm.weight.dtype == torch.float32
    # A following ordinary build must not inherit a process-global mapping.
    ordinary = build_model_from_hf_config(config, dtype=torch.bfloat16, device=torch.device('cpu'),
                                          build_model_ctx=BuildModelContext(language_model_only=True))
    assert type(ordinary) is Qwen3_5ForConditionalGeneration


@pytest.mark.parametrize('mapping', ['architecture', 'auto_map', 'custom_map'])
def test_task_rejects_actual_derived_model(mapping, monkeypatch):
    from lmdeploy.pytorch.models.module_map import CUSTOM_MODULE_MAP

    config = _tiny_config()
    config._lmdeploy_task = 'intern-decision'
    if mapping == 'architecture':
        config.architectures = ['Qwen3_5MoeForConditionalGeneration']
    elif mapping == 'auto_map':
        config.auto_map = {'AutoModelForCausalLM': 'custom.Qwen3_5MoeForConditionalGeneration'}
    else:
        monkeypatch.setitem(CUSTOM_MODULE_MAP, 'Qwen3_5ForConditionalGeneration',
                            'lmdeploy.pytorch.models.qwen3_5_moe.Qwen3_5MoeForConditionalGeneration')
    with pytest.raises(ValueError, match='dense Qwen3.5 model implementation'):
        build_model_from_hf_config(config, dtype=torch.bfloat16, device=torch.device('cpu'))


@pytest.mark.parametrize('source', ['config', 'build_context'])
def test_decision_rejects_quantization_before_constructing_layers(source, monkeypatch):
    config = _tiny_config()
    context = BuildModelContext()
    if source == 'config':
        config.text_config.quantization_config = {'quant_method': 'fp8'}
    else:
        context.quant_config = QuantizationConfig(quant_method='fp8')

    def unexpected_build(*args, **kwargs):
        pytest.fail('Quantized decision models must fail before building layers')

    monkeypatch.setattr(Qwen3_5ForConditionalGeneration, '__init__', unexpected_build)
    with build_model_context(context), pytest.raises(ValueError, match='unquantized dense Qwen3.5'):
        InternDecisionForConditionalGeneration(config, None, dtype=torch.bfloat16, device='cpu')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA RMSNorm arithmetic')
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
@pytest.mark.parametrize('with_residual', [False, True])
@torch.inference_mode()
def test_fp32_scale_matches_reference(dtype, with_residual):
    from lmdeploy.pytorch.kernels.cuda import rms_norm

    torch.manual_seed(113)
    x = torch.randn(8, 128, dtype=dtype, device='cuda')
    residual = torch.randn_like(x) if with_residual else None
    offset = torch.full((128,), 0.24609375, dtype=dtype, device='cuda')
    scale = offset.float() + 1
    combined = x + residual if residual is not None else x
    normalized = combined.float() * torch.rsqrt(combined.float().square().mean(-1, keepdim=True) + 1e-6)
    expected = (normalized * scale).to(dtype)
    actual = rms_norm(x, scale, residual=residual)
    if residual is not None:
        actual, actual_residual = actual
        torch.testing.assert_close(actual_residual, combined, rtol=0, atol=0)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    rounded = rms_norm(x, (offset + 1).to(dtype), residual=residual)
    if residual is not None:
        rounded = rounded[0]
    if dtype == torch.bfloat16:
        assert not torch.equal(rounded, expected)
