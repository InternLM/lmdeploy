# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from lmdeploy.pytorch.config import DistConfig, ModelConfig


def qwen_config():
    text = SimpleNamespace(
        architectures=['Qwen3_5MoeForCausalLM'], bos_token_id=1, eos_token_id=2,
        hidden_size=2048, num_attention_heads=16, num_key_value_heads=2,
        num_hidden_layers=4, vocab_size=248320,
        layer_types=['linear_attention'] * 3 + ['full_attention'],
        linear_key_head_dim=128, linear_value_head_dim=128,
        linear_num_value_heads=32, linear_num_key_heads=16,
        linear_conv_kernel_dim=4, torch_dtype='bfloat16')
    return SimpleNamespace(model_type='qwen3_5_moe', text_config=text,
                           architectures=['Qwen3_5MoeForConditionalGeneration'], torch_dtype='bfloat16')


@pytest.fixture
def cpu_bf16(monkeypatch):
    import lmdeploy.pytorch.config as config
    import lmdeploy.pytorch.configurations.qwen3_5 as builder
    monkeypatch.setattr(config, 'is_bf16_supported', lambda _: True)
    monkeypatch.setattr(builder, 'is_bf16_supported', lambda _: True)
    monkeypatch.setattr(torch.cuda, 'init', lambda: pytest.fail('Config test must not initialize CUDA'))
    return builder


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('explicit_fp32', [False, True])
@pytest.mark.parametrize('spec', [0, 3])
@pytest.mark.parametrize('tp', [1, 4])
def test_qwen_bi_preserves_recurrent_checkpoint_precision(cpu_bf16, monkeypatch, enabled, explicit_fp32, spec, tp):
    cuda_initialized = torch.cuda.is_initialized()
    monkeypatch.setattr(cpu_bf16._envs, 'fp32_mamba_ssm_dtype', explicit_fp32)
    config = ModelConfig.from_hf_config(
        qwen_config(), dtype='bfloat16', device_type='cuda', dist_config=DistConfig(tp=tp),
        num_spec_tokens=spec, enable_batch_invariant=enabled)
    recurrent_dtype = torch.float32 if enabled or explicit_fp32 else torch.bfloat16
    assert config.dtype == torch.bfloat16
    assert config.states_shapes[0][1] == torch.bfloat16
    assert config.states_shapes[1][1] == recurrent_dtype
    assert [s.name for s in config.state_cache_specs] == ['state_0', 'state_1']
    assert [s.dtype for s in config.state_cache_specs] == [torch.bfloat16, recurrent_dtype]
    assert config.state_cache_specs[1].shape == config.states_shapes[1][0]
    assert torch.cuda.is_initialized() == cuda_initialized


def test_pretrained_forwards_existing_bi_flag_to_builder(cpu_bf16, monkeypatch):
    cuda_initialized = torch.cuda.is_initialized()
    import lmdeploy.pytorch.transformers as transformers
    monkeypatch.setattr(transformers, 'config_from_pretrained', lambda *a, **k: qwen_config())
    monkeypatch.setattr(cpu_bf16._envs, 'fp32_mamba_ssm_dtype', False)
    config = ModelConfig.from_pretrained(
        'unused-cpu-model', device_type='cuda', dtype='bfloat16', dist_config=DistConfig(tp=4),
        enable_batch_invariant=True)
    assert config.states_shapes[1][1] == torch.float32
    assert torch.cuda.is_initialized() == cuda_initialized


@pytest.mark.parametrize('enabled', [False, True])
def test_executor_passes_bi_before_model_cache_allocation(cpu_bf16, monkeypatch, enabled):
    cuda_initialized = torch.cuda.is_initialized()
    from lmdeploy.pytorch.engine.executor import build_executor
    captured = {}
    class StopBeforeAllocation(Exception):
        pass
    def capture(*args, **kwargs):
        captured.update(kwargs)
        raise StopBeforeAllocation
    monkeypatch.setattr(ModelConfig, 'from_pretrained', capture)
    cache = SimpleNamespace(enable_replayssm=False, block_size=128, replayssm_buffer_len=16)
    backend = SimpleNamespace(enable_batch_invariant=enabled)
    dist = SimpleNamespace(dp=1, world_size=4)
    misc = SimpleNamespace(hf_overrides=None, model_format=None)
    with pytest.raises(StopBeforeAllocation):
        build_executor('unused-cpu-model', cache, backend, dist, misc)
    assert captured['enable_batch_invariant'] is enabled
    assert torch.cuda.is_initialized() == cuda_initialized
